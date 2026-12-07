"""GPU-vectorized multi-window 3D ray-tracing ultrasound physics simulator.

Simulates physically grounded B-mode 3D ultrasound volumes (and sparse 2D sweeps/slices)
directly from 12-class canonical acoustic brain tissue maps + structural MRI gradients:

  1. Coupled Acoustic Tissue Properties (domain-randomized around physical literature values):
       - Acoustic impedance Z (MRayl) -> exact Fresnel reflection R = ((Z2 - Z1)/(Z2 + Z1))^2
       - Frequency-dependent attenuation alpha (dB/cm/MHz) -> Beer-Lambert two-way transmission
         T(r) = exp(-2 * f * integral(alpha dr)) * prod(1 - R)^2
       - Ultra-low attenuation in CSF + Time-Gain Compensation (TGC) -> automatic genuine
         posterior acoustic enhancement behind ventricles!
       - High impedance & attenuation in skull/clots/shunts -> automatic genuine distal
         acoustic shadowing!
  2. Spherical Frustum Ray Marching across 4 Clinical Acoustic Windows:
       - Window 0: Craniotomy / Intraoperative / Sonolucent Cranioplasty (matches ReMIND/RESECT)
       - Window 1: Neonatal Transfontanellar Cranial US (anterior/posterior fontanelle cone)
       - Window 2: Adult Transcranial Temporal Window (1.5-2.5 MHz, strong bone attenuation & blur)
       - Window 3: Fetal Thin-Skull / Wide Sweep (near-field reverberation + proximal shadow)
  3. Anisotropic Depth-Dependent PSF-Convolved Complex Speckle:
       - Genuine correlated Rayleigh/Gamma envelope speckle (NOT iid Gaussian pixel noise!)
       - Depth-dependent lateral beam spreading + dynamic-range log compression.
  4. Multi-Geometry Acquisition Modes:
       - Native 3D frustum volume
       - Sparse 2D fan sweep (simulating freehand 2D sweeps embedded in 3D canonical space)
       - Sparse multi-plane 2D views (coronal/sagittal/axial slabs)
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

WINDOW_NAMES = ("craniotomy", "transfontanellar", "temporal_tcs", "fetal_thin_skull")

# Nominal acoustic properties per class (0..12):
# 0:Air, 1:LV-L, 2:LV-R, 3:V3, 4:V4, 5:Choroid/IVH/Mass, 6:Thalami, 7:BS+CB,
# 8:WM, 9:GM, 10:Falx/Tentorium/Sulcal, 11:Skull, 12:Non-Vent Anechoic Fluid (Cavity/Cyst)
_NOMINAL_Z = (0.0004, 1.49, 1.49, 1.49, 1.49, 1.67, 1.56, 1.60, 1.57, 1.61, 1.78, 6.20, 1.49)
_NOMINAL_ALPHA = (0.05, 0.002, 0.002, 0.002, 0.002, 0.45, 0.58, 0.68, 0.62, 0.56, 0.40, 13.5, 0.003)
_NOMINAL_SCATTER = (0.00, 0.015, 0.015, 0.015, 0.015, 0.88, 0.34, 0.48, 0.38, 0.46, 0.85, 0.95, 0.020)


def _orthonormal_basis(axis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Given unit vector `axis` [B, 3], construct orthonormal vectors (u, v) perpendicular to it."""
    B = axis.shape[0]
    ref = torch.tensor([0.0, 0.0, 1.0], device=axis.device, dtype=axis.dtype).view(1, 3).expand(B, 3)
    alt = torch.tensor([1.0, 0.0, 0.0], device=axis.device, dtype=axis.dtype).view(1, 3).expand(B, 3)
    use_alt = axis[:, 2].abs() > 0.85
    ref = torch.where(use_alt.unsqueeze(-1), alt, ref)
    u = torch.cross(axis, ref, dim=-1)
    u = F.normalize(u, dim=-1, eps=1e-6)
    v = torch.cross(axis, u, dim=-1)
    v = F.normalize(v, dim=-1, eps=1e-6)
    return u, v


def _convolve_polar_psf(field_re: torch.Tensor, field_im: torch.Tensor, blur_lat: float) -> torch.Tensor:
    """Convolve complex 3D scatterer field [B, 1, R, El, Az] with anisotropic ultrasound PSF
    and return envelope magnitude |E| (genuine spatially correlated Rayleigh speckle)."""
    device = field_re.device
    dtype = field_re.dtype

    # Tight axial PSF (along R), wider lateral/elevation PSF (along El, Az)
    kr_rad = 1
    kl_rad = max(1, min(3, int(round(1.5 * blur_lat))))

    cr = torch.arange(-kr_rad, kr_rad + 1, device=device, dtype=dtype)
    kr = torch.exp(-0.5 * (cr / 0.85) ** 2)
    kr = (kr / kr.sum()).view(1, 1, -1, 1, 1)

    cl = torch.arange(-kl_rad, kl_rad + 1, device=device, dtype=dtype)
    kl = torch.exp(-0.5 * (cl / max(blur_lat, 0.5)) ** 2)
    kl = kl / kl.sum()
    kel = kl.view(1, 1, 1, -1, 1)
    kaz = kl.view(1, 1, 1, 1, -1)

    def _filt(x: torch.Tensor) -> torch.Tensor:
        x = F.conv3d(x, kr, padding=(kr_rad, 0, 0))
        x = F.conv3d(x, kel, padding=(0, kl_rad, 0))
        x = F.conv3d(x, kaz, padding=(0, 0, kl_rad))
        return x

    re_f = _filt(field_re)
    im_f = _filt(field_im)
    return torch.sqrt(re_f * re_f + im_f * im_f + 1e-8)


@torch.no_grad()
def simulate_ultrasound_batch(
    mri: torch.Tensor,
    acoustic_seg: torch.Tensor,
    voxel_mm: torch.Tensor,
    window_ids: torch.Tensor | None = None,
    n_r: int = 96,
    n_el: int = 64,
    n_az: int = 64,
    p_sparse_sweep: float = 0.25,
    p_craniotomy_window: float = 0.40,
) -> dict[str, torch.Tensor]:
    """Render physically realistic 3D B-mode ultrasound volumes from canonical 3D brain MRIs.

    Args:
        mri:          [B, 1, D, H, W] float32 in [0, 1] (provides fine parenchymal/sulcal micro-structure)
        acoustic_seg: [B, D, H, W] long in {0..11}
        voxel_mm:     [B] float32 physical voxel size in mm
        window_ids:   optional [B] long in {0, 1, 2, 3} selecting acoustic window per sample

    Returns dict with:
        `us_vol`:     [B, 1, D, H, W] float32 simulated B-mode ultrasound in [0, 1]
        `fov_mask`:   [B, 1, D, H, W] float32 acoustic transmission/visibility confidence in [0, 1]
        `window_id`:  [B] long acoustic window ID used
        `freq_mhz`:   [B] float32 simulated probe center frequency
    """
    device = mri.device
    B, _, D, H, W = mri.shape
    dtype = torch.float32
    mri = mri.float()

    # Sample acoustic window mix if not forced
    if window_ids is None:
        u = torch.rand(B, device=device)
        # Balanced general-purpose coverage: 40% craniotomy/sonolucent, 25% transfontanellar,
        # 20% adult temporal bone window, 15% fetal thin-skull
        window_ids = torch.zeros(B, dtype=torch.long, device=device)
        t1 = p_craniotomy_window
        t2 = t1 + (1.0 - t1) * 0.42
        t3 = t2 + (1.0 - t1) * 0.33
        window_ids[u >= t1] = 1
        window_ids[u >= t2] = 2
        window_ids[u >= t3] = 3

    # 1. Domain-randomized acoustic lookup tables [B, 13]
    n_cls = len(_NOMINAL_Z)
    base_z = torch.tensor(_NOMINAL_Z, device=device, dtype=dtype).unsqueeze(0).expand(B, -1)
    base_a = torch.tensor(_NOMINAL_ALPHA, device=device, dtype=dtype).unsqueeze(0).expand(B, -1)
    base_s = torch.tensor(_NOMINAL_SCATTER, device=device, dtype=dtype).unsqueeze(0).expand(B, -1)

    z_lut = base_z * (0.94 + 0.12 * torch.rand(B, n_cls, device=device))
    # Keep CSF & non-ventricular cavity impedance strictly ~1.49 and low scatter
    z_lut[:, 1:5] = 1.49
    z_lut[:, 12] = 1.49
    a_lut = base_a * (0.75 + 0.55 * torch.rand(B, n_cls, device=device))
    a_lut[:, 1:5] = 0.002 + 0.003 * torch.rand(B, 4, device=device)
    a_lut[:, 12] = 0.002 + 0.006 * torch.rand(B, device=device)
    s_lut = (base_s * (0.70 + 0.65 * torch.rand(B, n_cls, device=device))).clamp(0.0, 1.2)
    # Tiny intraventricular/cavity reverberation/clutter floor in fluid
    s_lut[:, 1:5] = 0.005 + 0.045 * torch.rand(B, 4, device=device)
    s_lut[:, 12] = 0.008 + 0.060 * torch.rand(B, device=device)

    # Modify skull acoustic transparency per window:
    # Craniotomy/transfontanellar remove skull along entry aperture; fetal has thin translucent skull;
    # adult temporal has attenuated squamous bone window.
    skull_atten_scale = torch.ones(B, device=device)
    for b in range(B):
        wid = int(window_ids[b].item())
        if wid == 0:  # craniotomy / sonolucent implant
            skull_atten_scale[b] = float(torch.empty(1).uniform_(0.03, 0.15).item())
        elif wid == 1:  # transfontanellar (open entry, intact far-field skull base)
            skull_atten_scale[b] = float(torch.empty(1).uniform_(0.45, 0.85).item())
        elif wid == 2:  # adult temporal bone window (strong attenuation & phase aberration!)
            skull_atten_scale[b] = float(torch.empty(1).uniform_(0.35, 0.75).item())
        else:  # fetal thin skull
            skull_atten_scale[b] = float(torch.empty(1).uniform_(0.12, 0.30).item())
    a_lut[:, 11] = a_lut[:, 11] * skull_atten_scale

    # Gather 3D acoustic parameter volumes [B, 1, D, H, W]
    seg_flat = acoustic_seg.clamp(0, n_cls - 1).view(B, -1)
    Z_vol = torch.gather(z_lut, 1, seg_flat).view(B, 1, D, H, W)
    A_vol = torch.gather(a_lut, 1, seg_flat).view(B, 1, D, H, W)
    S_vol = torch.gather(s_lut, 1, seg_flat).view(B, 1, D, H, W)

    # Inject fine parenchymal/sulcal MRI texture into acoustic impedance & scatter (without touching CSF lumen!)
    is_parenchyma = ((acoustic_seg >= 6) & (acoustic_seg <= 10)).unsqueeze(1).float()
    mri_centered = (mri - 0.5) * is_parenchyma
    Z_vol = Z_vol + 0.045 * mri_centered
    S_vol = (S_vol + 0.18 * mri_centered.abs()).clamp(0.0, 1.5)

    # 2. Sample virtual probe origin p0, aim axis d0, sector half-angles, max depth, and frequency
    # Coordinates in normalized cube [-1, 1]^3 where (x, y, z) = (D=L->R, H=P->A, W=I->S)
    p0 = torch.zeros(B, 3, device=device)
    target = torch.zeros(B, 3, device=device)
    half_el = torch.zeros(B, device=device)
    half_az = torch.zeros(B, device=device)
    freq_mhz = torch.zeros(B, device=device)
    r_max_norm = torch.zeros(B, device=device)

    for b in range(B):
        wid = int(window_ids[b].item())
        if wid == 0:
            # Craniotomy / Intraoperative / Sonolucent: random cortical surface entry on superior/lateral dome
            theta = float(torch.empty(1).uniform_(0.0, 2.0 * math.pi).item())
            phi = float(torch.empty(1).uniform_(0.15, 1.35).item())  # upper hemisphere / lateral
            rad = float(torch.empty(1).uniform_(0.78, 1.02).item())
            p0[b] = torch.tensor(
                [rad * math.sin(phi) * math.cos(theta), rad * math.sin(phi) * math.sin(theta), rad * math.cos(phi)],
                device=device,
            )
            # Aim near center / ventricles with realistic surgical offset (causes partial FOV!)
            target[b] = torch.empty(3, device=device).uniform_(-0.28, 0.28)
            half_el[b] = float(torch.empty(1).uniform_(22.0, 40.0).item()) * math.pi / 180.0
            half_az[b] = float(torch.empty(1).uniform_(22.0, 40.0).item()) * math.pi / 180.0
            freq_mhz[b] = float(torch.empty(1).uniform_(3.5, 7.5).item())
            r_max_norm[b] = float(torch.empty(1).uniform_(1.10, 1.85).item())
        elif wid == 1:
            # Neonatal transfontanellar: anterior fontanelle near superior-anterior vertex
            p0[b] = torch.tensor(
                [
                    float(torch.empty(1).uniform_(-0.10, 0.10).item()),
                    float(torch.empty(1).uniform_(0.05, 0.30).item()),
                    float(torch.empty(1).uniform_(0.88, 1.05).item()),
                ],
                device=device,
            )
            target[b] = torch.tensor(
                [
                    float(torch.empty(1).uniform_(-0.12, 0.12).item()),
                    float(torch.empty(1).uniform_(-0.18, 0.18).item()),
                    float(torch.empty(1).uniform_(-0.25, 0.05).item()),
                ],
                device=device,
            )
            half_el[b] = float(torch.empty(1).uniform_(30.0, 44.0).item()) * math.pi / 180.0
            half_az[b] = float(torch.empty(1).uniform_(30.0, 44.0).item()) * math.pi / 180.0
            freq_mhz[b] = float(torch.empty(1).uniform_(4.5, 8.5).item())
            r_max_norm[b] = float(torch.empty(1).uniform_(1.55, 2.05).item())
        elif wid == 2:
            # Adult Transcranial Temporal Bone Window (TCS): left or right squamous temporal bone
            side = -1.0 if float(torch.rand(1).item()) < 0.5 else 1.0
            p0[b] = torch.tensor(
                [
                    side * float(torch.empty(1).uniform_(0.90, 1.04).item()),
                    float(torch.empty(1).uniform_(-0.15, 0.15).item()),
                    float(torch.empty(1).uniform_(-0.18, 0.08).item()),
                ],
                device=device,
            )
            target[b] = torch.tensor(
                [
                    -side * 0.15,
                    float(torch.empty(1).uniform_(-0.12, 0.12).item()),
                    float(torch.empty(1).uniform_(-0.08, 0.15).item()),
                ],
                device=device,
            )
            half_el[b] = float(torch.empty(1).uniform_(22.0, 35.0).item()) * math.pi / 180.0
            half_az[b] = float(torch.empty(1).uniform_(24.0, 38.0).item()) * math.pi / 180.0
            freq_mhz[b] = float(torch.empty(1).uniform_(1.5, 2.8).item())
            r_max_norm[b] = float(torch.empty(1).uniform_(1.65, 2.15).item())
        else:
            # Fetal thin-skull sweep (lateral-parietal approach, moderate near-field shadow)
            side = -1.0 if float(torch.rand(1).item()) < 0.5 else 1.0
            p0[b] = torch.tensor(
                [
                    side * float(torch.empty(1).uniform_(0.85, 1.05).item()),
                    float(torch.empty(1).uniform_(-0.20, 0.20).item()),
                    float(torch.empty(1).uniform_(0.10, 0.45).item()),
                ],
                device=device,
            )
            target[b] = torch.empty(3, device=device).uniform_(-0.15, 0.15)
            half_el[b] = float(torch.empty(1).uniform_(30.0, 44.0).item()) * math.pi / 180.0
            half_az[b] = float(torch.empty(1).uniform_(30.0, 44.0).item()) * math.pi / 180.0
            freq_mhz[b] = float(torch.empty(1).uniform_(3.5, 6.5).item())
            r_max_norm[b] = float(torch.empty(1).uniform_(1.65, 2.10).item())

    axis = F.normalize(target - p0, dim=-1, eps=1e-6)  # [B, 3]
    u_vec, v_vec = _orthonormal_basis(axis)  # [B, 3], [B, 3]

    # 3. Build 3D spherical ray-marching grid [B, n_r, n_el, n_az]
    r_lin = torch.linspace(0.04, 1.0, n_r, device=device).view(1, n_r, 1, 1) * r_max_norm.view(B, 1, 1, 1)
    el_lin = torch.linspace(-1.0, 1.0, n_el, device=device).view(1, 1, n_el, 1) * half_el.view(B, 1, 1, 1)
    az_lin = torch.linspace(-1.0, 1.0, n_az, device=device).view(1, 1, 1, n_az) * half_az.view(B, 1, 1, 1)

    cos_el = torch.cos(el_lin)
    sin_el = torch.sin(el_lin)
    cos_az = torch.cos(az_lin)
    sin_az = torch.sin(az_lin)

    # Unit ray direction in normalized RAS cube (D, H, W)
    # dir = cos_el*cos_az * axis + sin_el * u_vec + cos_el*sin_az * v_vec
    ray_dir = (
        (cos_el * cos_az).unsqueeze(-1) * axis.view(B, 1, 1, 1, 3)
        + sin_el.unsqueeze(-1) * u_vec.view(B, 1, 1, 1, 3)
        + (cos_el * sin_az).unsqueeze(-1) * v_vec.view(B, 1, 1, 1, 3)
    )  # [B, 1, n_el, n_az, 3]

    pts_dhw = p0.view(B, 1, 1, 1, 3) + r_lin.unsqueeze(-1) * ray_dir  # [B, n_r, n_el, n_az, 3]
    # grid_sample expects (W, H, D) ordering!
    pts_whd = pts_dhw[..., [2, 1, 0]]

    # Sample Z, alpha, scatter along every ray in one fused GPU op
    zas = torch.cat([Z_vol, A_vol, S_vol], dim=1)  # [B, 3, D, H, W]
    zas_polar = F.grid_sample(zas, pts_whd, mode="bilinear", padding_mode="border", align_corners=True)
    Z_p = zas_polar[:, 0:1].clamp(min=1e-4)  # [B, 1, n_r, n_el, n_az]
    A_p = zas_polar[:, 1:2].clamp(min=0.0)
    S_p = zas_polar[:, 2:3].clamp(min=0.0)

    # Zero out skull attenuation in the first 12% of ray length for craniotomy & transfontanellar
    # (the probe sits directly over the open acoustic window / fontanelle!)
    near_entry = torch.linspace(0.0, 1.0, n_r, device=device).view(1, 1, n_r, 1, 1) < 0.14
    open_entry_mask = ((window_ids == 0) | (window_ids == 1)).view(B, 1, 1, 1, 1) & near_entry
    A_p = torch.where(open_entry_mask, A_p.clamp(max=0.65), A_p)

    # 4. Exact Coupled Fresnel Reflection + Two-Way Beer-Lambert Attenuation along radial axis R
    Z_next = torch.cat([Z_p[:, :, 1:, :, :], Z_p[:, :, -1:, :, :]], dim=2)
    refl = ((Z_next - Z_p) / (Z_next + Z_p + 1e-6)) ** 2  # Fresnel intensity reflection R(r) in [0, 1]

    # Physical radial step dr in cm: normalized span 2.0 corresponds to D * voxel_mm mm = D * voxel_mm / 10 cm
    cube_cm = (float(D) * voxel_mm) / 10.0  # [B]
    dr_cm = (r_max_norm / float(n_r)) * (0.5 * cube_cm)  # [B]
    # Convert dB to Nepers: 1 dB = ln(10)/10 = 0.23026 in intensity -> round-trip 2 * alpha * f * dr
    neper_step = 0.2302585 * 2.0 * freq_mhz.view(B, 1, 1, 1, 1) * dr_cm.view(B, 1, 1, 1, 1) * A_p
    cum_atten = torch.cumsum(neper_step, dim=2)
    # Also lose transmitted energy at strong specular reflectors (e.g., skull, falx)
    cum_refl_loss = torch.cumsum(-torch.log((1.0 - refl.clamp(max=0.92)) ** 2), dim=2)
    trans = torch.exp(-(cum_atten + 0.65 * cum_refl_loss).clamp(max=20.0))  # [B, 1, n_r, n_el, n_az]

    # Time-Gain Compensation (TGC): compensates typical brain parenchymal attenuation (~0.55 dB/cm/MHz)
    # Because CSF has alpha ≈ 0.002 << 0.55, TGC naturally produces authentic POSTERIOR ACOUSTIC ENHANCEMENT!
    tgc_alpha = (0.42 + 0.26 * torch.rand(B, device=device)).view(B, 1, 1, 1, 1)
    r_depth_cm = (r_lin.unsqueeze(1) * 0.5 * cube_cm.view(B, 1, 1, 1, 1))
    tgc_gain = torch.exp((0.2302585 * 2.0 * freq_mhz.view(B, 1, 1, 1, 1) * tgc_alpha * r_depth_cm).clamp(max=12.0))
    eff_energy = (trans * tgc_gain).clamp(0.0, 2.5)

    # 5. Correlated Complex Speckle Field + Directional Specular Reflection
    # Per-sample continuous PSF grain mixing (covers 1.5 MHz low-freq TCS through 10 MHz neonatal probes!)
    speckle_re = torch.randn(B, 1, n_r, n_el, n_az, device=device)
    speckle_im = torch.randn(B, 1, n_r, n_el, n_az, device=device)
    env_fine = _convolve_polar_psf(speckle_re, speckle_im, blur_lat=0.75)
    env_med = _convolve_polar_psf(speckle_re, speckle_im, blur_lat=1.25)
    env_coarse = _convolve_polar_psf(speckle_re, speckle_im, blur_lat=2.05)

    is_tcs = (window_ids == 2).float()
    # Random per-sample grain blend weight in [0, 1] (shifted coarser for temporal bone TCS)
    grain_u = (torch.rand(B, device=device) * (1.0 - 0.35 * is_tcs) + 0.50 * is_tcs).clamp(0.0, 1.0)
    w_f = (1.0 - 2.0 * grain_u).clamp(0.0, 1.0).view(B, 1, 1, 1, 1)
    w_c = (2.0 * grain_u - 1.0).clamp(0.0, 1.0).view(B, 1, 1, 1, 1)
    w_m = (1.0 - w_f - w_c).clamp(0.0, 1.0)
    speckle_env = w_f * env_fine + w_m * env_med + w_c * env_coarse

    # Random angular acoustic coupling dropout wedges (simulating partial probe contact / bone edges)
    do_drop = torch.rand(B, device=device) < 0.30
    if do_drop.any():
        az_idx = torch.linspace(-1.0, 1.0, n_az, device=device).view(1, 1, 1, n_az)
        for b in torch.where(do_drop)[0].tolist():
            c_az = float(torch.empty(1).uniform_(-0.9, 0.9).item())
            w_az = float(torch.empty(1).uniform_(0.08, 0.25).item())
            drop_atten = 1.0 - 0.85 * torch.exp(-0.5 * ((az_idx - c_az) / w_az) ** 2)
            eff_energy[b] = eff_energy[b] * drop_atten

    # Depth-dependent near-field reverberation / clutter (especially fetal & temporal)
    reverb_strength = (0.04 + 0.14 * torch.rand(B, device=device)).view(B, 1, 1, 1, 1)
    r_frac = torch.linspace(0.0, 1.0, n_r, device=device).view(1, 1, n_r, 1, 1)
    reverb = reverb_strength * torch.exp(-r_frac / 0.16) * (0.4 + 0.6 * speckle_env)

    # Combine volumetric backscatter + directional specular boundary echo + thermal noise
    spec_weight = (2.8 + 3.2 * torch.rand(B, device=device)).view(B, 1, 1, 1, 1)
    echo_amp = torch.sqrt(eff_energy + 1e-6) * (S_p * speckle_env + spec_weight * torch.sqrt(refl + 1e-8)) + reverb
    echo_amp = echo_amp + (0.015 + 0.03 * torch.rand(B, 1, 1, 1, 1, device=device)) * torch.rand_like(echo_amp)

    # Dynamic-range log compression (classic B-mode display mapping)
    log_gain = (8.0 + 28.0 * torch.rand(B, 1, 1, 1, 1, device=device))
    bmode_polar = torch.log1p(log_gain * echo_amp) / torch.log1p(log_gain * 2.5)
    # Random brightness/contrast gamma jitter
    gamma = (0.75 + 0.55 * torch.rand(B, 1, 1, 1, 1, device=device))
    bmode_polar = bmode_polar.clamp(0.0, 1.0).pow(gamma)

    # Acoustic visibility / confidence map in polar space (1 where beam reached with clean energy, 0 in deep shadow)
    vis_polar = torch.sigmoid(3.0 * (torch.log(eff_energy.clamp(min=1e-4)) + 2.2))

    # Optional sparse 2D freehand sweep / multi-slice dropout in elevation axis (El)
    if p_sparse_sweep > 0.0:
        do_sparse = torch.rand(B, device=device) < p_sparse_sweep
        if do_sparse.any():
            for b in torch.where(do_sparse)[0].tolist():
                n_keep = int(torch.randint(4, 18, (1,)).item())
                keep_idx = torch.linspace(2, n_el - 3, n_keep, device=device).long()
                smask = torch.zeros(n_el, device=device)
                # Each 2D slice has ~2-bin elevation thickness
                for ki in keep_idx.tolist():
                    smask[max(0, ki - 1) : min(n_el, ki + 2)] = 1.0
                smask = smask.view(1, 1, n_el, 1)
                bmode_polar[b] = bmode_polar[b] * smask
                vis_polar[b] = vis_polar[b] * smask

    # 6. Exact Inverse Spherical Mapping: Polar Frustum -> Canonical 3D Cartesian Grid [B, 1, D, H, W]
    gd = torch.linspace(-1.0, 1.0, D, device=device)
    gh = torch.linspace(-1.0, 1.0, H, device=device)
    gw = torch.linspace(-1.0, 1.0, W, device=device)
    cd, ch, cw = torch.meshgrid(gd, gh, gw, indexing="ij")
    cart_dhw = torch.stack([cd, ch, cw], dim=-1).unsqueeze(0).expand(B, -1, -1, -1, -1)  # [B, D, H, W, 3]

    rel = cart_dhw - p0.view(B, 1, 1, 1, 3)  # vector from probe origin to every voxel
    proj_axis = (rel * axis.view(B, 1, 1, 1, 3)).sum(dim=-1)
    proj_u = (rel * u_vec.view(B, 1, 1, 1, 3)).sum(dim=-1)
    proj_v = (rel * v_vec.view(B, 1, 1, 1, 3)).sum(dim=-1)

    r_vox = torch.sqrt(proj_axis ** 2 + proj_u ** 2 + proj_v ** 2 + 1e-8)
    el_vox = torch.asin((proj_u / r_vox).clamp(-0.9999, 0.9999))
    az_vox = torch.atan2(proj_v, proj_axis.clamp(min=1e-6))

    # Normalize into [-1, 1] matching polar grid (n_r, n_el, n_az) -> grid_sample wants (az, el, r)
    r_min = 0.04 * r_max_norm.view(B, 1, 1, 1)
    r_max = r_max_norm.view(B, 1, 1, 1)
    r_norm = 2.0 * (r_vox - r_min) / (r_max - r_min + 1e-6) - 1.0
    el_norm = el_vox / half_el.view(B, 1, 1, 1)
    az_norm = az_vox / half_az.view(B, 1, 1, 1)

    in_frustum = (
        (proj_axis > 0.0)
        & (r_norm >= -1.0)
        & (r_norm <= 1.0)
        & (el_norm >= -1.0)
        & (el_norm <= 1.0)
        & (az_norm >= -1.0)
        & (az_norm <= 1.0)
    ).unsqueeze(1).float()

    inv_grid = torch.stack([az_norm, el_norm, r_norm], dim=-1)  # [B, D, H, W, 3]
    bv_polar = torch.cat([bmode_polar, vis_polar], dim=1)  # [B, 2, n_r, n_el, n_az]
    bv_cart = F.grid_sample(bv_polar, inv_grid, mode="bilinear", padding_mode="zeros", align_corners=True)

    us_vol = (bv_cart[:, 0:1] * in_frustum).clamp(0.0, 1.0)
    fov_mask = (bv_cart[:, 1:2] * in_frustum).clamp(0.0, 1.0)

    # Zero out outside-head air in simulated US cleanly while keeping realistic near-field gel/skin noise inside frustum
    in_head = (acoustic_seg > 0).unsqueeze(1).float()
    us_vol = us_vol * (0.15 + 0.85 * in_head) * in_frustum

    return {
        "us_vol": us_vol,
        "fov_mask": fov_mask,
        "window_id": window_ids,
        "freq_mhz": freq_mhz,
    }
