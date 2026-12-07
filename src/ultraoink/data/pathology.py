"""GPU-accelerated procedural brain pathology & lifespan morphology augmentation.

Synthesizes anatomically valid ventricular morphologies across the full human lifespan
and clinical pathology spectrum directly on 3D canonical volumes:
  - Continuous smooth diffeomorphic ventricular dilation & contraction (slit 2 mL -> hydrocephalus 350+ mL),
    including asymmetric unilateral lateral ventricle dilation and isolated 3rd/4th ventricle ballooning.
  - Intraventricular hemorrhage (IVH): hyperechoic intraventricular blood clots that remain inside
    the ventricular lumen mask (preventing CSF-darkness shortcut failure in clinical IVH/PHVD!).
  - Ventricular shunt catheter reflectors (linear hyperechoic rods passing through parenchyma into LV).
  - Smooth midline shift / hemispheric mass effect.
  - Pan-lifespan head-scale randomization (fetal/neonatal/pediatric/adult voxel_mm scaling).
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def _smooth_field_3d(field: torch.Tensor, sigma_vox: float = 4.0) -> torch.Tensor:
    """Separable 3D Gaussian smoothing for smooth diffeomorphic warp fields [B, 3, D, H, W]."""
    radius = max(2, int(round(2.5 * sigma_vox)))
    coords = torch.arange(-radius, radius + 1, device=field.device, dtype=field.dtype)
    k1d = torch.exp(-0.5 * (coords / sigma_vox) ** 2)
    k1d = k1d / k1d.sum()
    C = field.shape[1]
    kx = k1d.view(1, 1, -1, 1, 1).expand(C, 1, -1, 1, 1)
    ky = k1d.view(1, 1, 1, -1, 1).expand(C, 1, 1, -1, 1)
    kz = k1d.view(1, 1, 1, 1, -1).expand(C, 1, 1, 1, -1)
    out = F.conv3d(field, kx, padding=(radius, 0, 0), groups=C)
    out = F.conv3d(out, ky, padding=(0, radius, 0), groups=C)
    out = F.conv3d(out, kz, padding=(0, 0, radius), groups=C)
    return out


@torch.no_grad()
def apply_procedural_pathology_batch(
    mri: torch.Tensor,
    acoustic_seg: torch.Tensor,
    vent_seg: torch.Tensor,
    anchors: torch.Tensor,
    voxel_mm: torch.Tensor,
    p_hydrocephalus: float = 0.55,
    p_ivh_clot: float = 0.25,
    p_midline_shift: float = 0.25,
    p_lifespan_scale: float = 0.45,
    p_flip_lr: float = 0.50,
    p_cavity: float = 0.25,
    max_rot_deg: float = 24.0,
    max_shift_frac: float = 0.14,
    zoom_range: tuple[float, float] = (0.92, 1.08),
    skull_hu: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Apply fast batched GPU 3D anatomical & pathology augmentations.

    Args:
        mri:          [B, 1, D, H, W] float32 in [0, 1]
        acoustic_seg: [B, D, H, W] long in {0..11}
        vent_seg:     [B, D, H, W] long in {0..4}
        anchors:      [B, 3, D, H, W] float32 in {0, 1}
        voxel_mm:     [B] float32 physical voxel size in mm
    """
    device = mri.device
    B, _, D, H, W = mri.shape

    # 1. Exact L/R anatomical flip (swapping LV-L <-> LV-R so chirality stays physically exact!)
    if p_flip_lr > 0.0:
        do_flip = torch.rand(B, device=device) < p_flip_lr
        if do_flip.any():
            mri = mri.clone()
            acoustic_seg = acoustic_seg.clone()
            vent_seg = vent_seg.clone()
            anchors = anchors.clone()
            if skull_hu is not None:
                skull_hu = skull_hu.clone()
            for b in torch.where(do_flip)[0].tolist():
                # In RAS+ canonical orientation, axis D (dim 0 of spatial D,H,W) is Left->Right!
                mri[b] = torch.flip(mri[b], dims=[1])
                anchors[b] = torch.flip(anchors[b], dims=[1])
                if skull_hu is not None:
                    skull_hu[b] = torch.flip(skull_hu[b], dims=[1])
                v = torch.flip(vent_seg[b], dims=[0])
                v_swapped = v.clone()
                v_swapped[v == 1] = 2
                v_swapped[v == 2] = 1
                vent_seg[b] = v_swapped

                a = torch.flip(acoustic_seg[b], dims=[0])
                a_swapped = a.clone()
                a_swapped[a == 1] = 2
                a_swapped[a == 2] = 1
                acoustic_seg[b] = a_swapped

    # 2. Build base normalized grid [-1, 1]^3 in (z, y, x) order for F.grid_sample
    # grid_sample expects last dim (w, h, d) matching (W, H, D)
    gd = torch.linspace(-1.0, 1.0, D, device=device)
    gh = torch.linspace(-1.0, 1.0, H, device=device)
    gw = torch.linspace(-1.0, 1.0, W, device=device)
    zz, yy, xx = torch.meshgrid(gd, gh, gw, indexing="ij")
    base_grid = torch.stack([xx, yy, zz], dim=-1).unsqueeze(0).expand(B, -1, -1, -1, -1)  # [B, D, H, W, 3]

    # 3. 3D rigid rotation + mild anisotropic stretch
    angles = (torch.rand(B, 3, device=device) * 2.0 - 1.0) * (max_rot_deg * math.pi / 180.0)
    cx, sx = torch.cos(angles[:, 0]), torch.sin(angles[:, 0])
    cy, sy = torch.cos(angles[:, 1]), torch.sin(angles[:, 1])
    cz, sz = torch.cos(angles[:, 2]), torch.sin(angles[:, 2])

    R = torch.zeros(B, 3, 3, device=device)
    R[:, 0, 0] = cy * cz
    R[:, 0, 1] = sx * sy * cz - cx * sz
    R[:, 0, 2] = cx * sy * cz + sx * sz
    R[:, 1, 0] = cy * sz
    R[:, 1, 1] = sx * sy * sz + cx * cz
    R[:, 1, 2] = cx * sy * sz - sx * cz
    R[:, 2, 0] = -sy
    R[:, 2, 1] = sx * cy
    R[:, 2, 2] = cx * cy

    # Random isotropic zoom (wider range in v0.7 kills canonical head-size/center shortcuts!)
    z_lo, z_hi = float(zoom_range[0]), float(zoom_range[1])
    zoom_factor = z_lo + (z_hi - z_lo) * torch.rand(B, device=device)
    voxel_mm_out = voxel_mm * zoom_factor
    R = R * zoom_factor.view(B, 1, 1)

    grid = torch.einsum("bdhwi,bji->bdhwj", base_grid, R)
    # 3D random spatial translation (breaks box-center shortcut for off-center real 3D US crops/sweeps!)
    if max_shift_frac > 0.0:
        shift = (torch.rand(B, 3, device=device) * 2.0 - 1.0) * max_shift_frac
        grid = grid + shift.view(B, 1, 1, 1, 3)

    # 4. Smooth diffeomorphic ventricular dilation / contraction (Hydrocephalus <-> Slit ventricles!)
    # Pulling sampling coords *inward* toward ventricle centroids expands the ventricles smoothly,
    # pushing sampling coords *outward* shrinks them (slit ventricles).
    disp = torch.zeros(B, 3, D, H, W, device=device)
    do_hydro = torch.rand(B, device=device) < p_hydrocephalus
    if do_hydro.any():
        # Base coordinates in [-1, 1] matching grid_sample (w, h, d)
        coords_whd = base_grid.permute(0, 4, 1, 2, 3)  # [B, 3, D, H, W]
        for b in torch.where(do_hydro)[0].tolist():
            vmask = vent_seg[b] > 0
            if vmask.sum() < 10:
                continue
            # Randomly pick global dilation, asymmetric L/R dilation, V3-focused dilation, or slit contraction
            mode = float(torch.rand(1, device=device).item())
            if mode < 0.22:
                # Slit ventricle contraction (neonatal/young/post-shunt)
                strength_l = -float(torch.empty(1).uniform_(0.08, 0.24).item())
                strength_r = strength_l * float(torch.empty(1).uniform_(0.8, 1.2).item())
                strength_v3 = strength_l * float(torch.empty(1).uniform_(0.6, 1.3).item())
            elif mode < 0.65:
                # Symmetric moderate-to-severe hydrocephalus dilation
                s = float(torch.empty(1).uniform_(0.12, 0.55).item())
                strength_l = s * float(torch.empty(1).uniform_(0.85, 1.15).item())
                strength_r = s * float(torch.empty(1).uniform_(0.85, 1.15).item())
                strength_v3 = s * float(torch.empty(1).uniform_(0.7, 1.4).item())
            else:
                # Asymmetric / trapped-horn / communicating hydrocephalus
                strength_l = float(torch.empty(1).uniform_(-0.08, 0.55).item())
                strength_r = float(torch.empty(1).uniform_(-0.08, 0.55).item())
                strength_v3 = float(torch.empty(1).uniform_(0.05, 0.50).item())

            for cls_id, strength, rad in ((1, strength_l, 0.34), (2, strength_r, 0.34), (3, strength_v3, 0.22)):
                cmask = vent_seg[b] == cls_id
                if cmask.sum() < 5 or abs(strength) < 1e-3:
                    continue
                # Compute centroid in normalized (w, h, d)
                pts = coords_whd[b, :, cmask]  # [3, N]
                centroid = pts.mean(dim=1).view(3, 1, 1, 1)
                delta = coords_whd[b] - centroid  # points outward from centroid
                dist2 = (delta ** 2).sum(dim=0, keepdim=True)
                # Gaussian-localized radial pull (negative delta = pull inward -> expands ventricle!)
                weight = torch.exp(-dist2 / (2.0 * rad * rad))
                disp[b] += (-strength) * delta * weight

    # 5. Smooth hemispheric midline shift (mass effect)
    do_shift = torch.rand(B, device=device) < p_midline_shift
    if do_shift.any():
        for b in torch.where(do_shift)[0].tolist():
            # Axis D is index 2 in grid_sample's (w, h, d) ordering
            shift_amt = float(torch.empty(1).uniform_(-0.14, 0.14).item())
            # Localized near brain interior so skull stays intact
            r2 = (base_grid[b, ..., 0] ** 2 + base_grid[b, ..., 1] ** 2 + base_grid[b, ..., 2] ** 2)
            env = torch.exp(-r2 / 0.45)
            disp[b, 2] += shift_amt * env

    if do_hydro.any() or do_shift.any():
        disp = _smooth_field_3d(disp, sigma_vox=2.5)
        grid = grid + disp.permute(0, 2, 3, 4, 1)

    # Apply warp simultaneously to MRI (bilinear), optional skull_hu (bilinear), labels (nearest), and anchors (nearest)
    mri_w = F.grid_sample(mri, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    skull_w = (
        F.grid_sample(skull_hu, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        if skull_hu is not None
        else None
    )
    acoustic_w = F.grid_sample(
        acoustic_seg.unsqueeze(1).float(), grid, mode="nearest", padding_mode="zeros", align_corners=True
    ).squeeze(1).long()
    vent_w = F.grid_sample(
        vent_seg.unsqueeze(1).float(), grid, mode="nearest", padding_mode="zeros", align_corners=True
    ).squeeze(1).long()
    anchors_w = F.grid_sample(anchors, grid, mode="nearest", padding_mode="zeros", align_corners=True)

    # 6. Synthetic Intraventricular Hemorrhage (IVH) clots inside ventricles:
    # Marked as acoustic class 5 (hyperechoic intraventricular clot/choroid) while PRESERVING
    # vent_w as ventricular lumen! This teaches the model never to ignore blood-filled ventricles.
    ivh_mask = torch.zeros(B, D, H, W, dtype=torch.bool, device=device)
    do_ivh = torch.rand(B, device=device) < p_ivh_clot
    if do_ivh.any():
        coords_d = torch.linspace(-1.0, 1.0, D, device=device).view(D, 1, 1)
        coords_h = torch.linspace(-1.0, 1.0, H, device=device).view(1, H, 1)
        coords_w = torch.linspace(-1.0, 1.0, W, device=device).view(1, 1, W)
        for b in torch.where(do_ivh)[0].tolist():
            vmask = vent_w[b] > 0
            idx_v = torch.nonzero(vmask, as_tuple=False)
            if idx_v.shape[0] < 15:
                continue
            n_clots = int(torch.randint(1, 3, (1,)).item())
            for _ in range(n_clots):
                pick = idx_v[int(torch.randint(0, idx_v.shape[0], (1,)).item())]
                c_d = -1.0 + 2.0 * float(pick[0]) / max(D - 1, 1)
                c_h = -1.0 + 2.0 * float(pick[1]) / max(H - 1, 1)
                c_w = -1.0 + 2.0 * float(pick[2]) / max(W - 1, 1)
                rad = float(torch.empty(1).uniform_(0.06, 0.20).item())
                blob = ((coords_d - c_d) ** 2 + (coords_h - c_h) ** 2 + (coords_w - c_w) ** 2) <= rad * rad
                clot = blob & vmask
                ivh_mask[b] |= clot
                acoustic_w[b, clot] = 5  # hyperechoic clot inside ventricle!

    # 6b. Synthetic non-ventricular fluid cavities (surgical resection cavities / arachnoid cysts)
    # and focal echogenic parenchymal masses (gliomas/edema):
    # Acoustic class 12 = true anechoic fluid (identical Z/alpha to CSF) with vent_seg == 0!
    # Prevents false-positive ventricle predictions on post-resection saline cavities (e.g., ReMIND/RESECT).
    if p_cavity > 0.0:
        do_cav = torch.rand(B, device=device) < p_cavity
        if do_cav.any():
            coords_d = torch.linspace(-1.0, 1.0, D, device=device).view(D, 1, 1)
            coords_h = torch.linspace(-1.0, 1.0, H, device=device).view(1, H, 1)
            coords_w = torch.linspace(-1.0, 1.0, W, device=device).view(1, 1, W)
            for b in torch.where(do_cav)[0].tolist():
                par_mask = (acoustic_w[b] == 8) | (acoustic_w[b] == 9)
                idx_p = torch.nonzero(par_mask, as_tuple=False)
                if idx_p.shape[0] < 40:
                    continue
                pick = idx_p[int(torch.randint(0, idx_p.shape[0], (1,)).item())]
                c_d = -1.0 + 2.0 * float(pick[0]) / max(D - 1, 1)
                c_h = -1.0 + 2.0 * float(pick[1]) / max(H - 1, 1)
                c_w = -1.0 + 2.0 * float(pick[2]) / max(W - 1, 1)
                rad_d = float(torch.empty(1).uniform_(0.10, 0.28).item())
                rad_h = float(torch.empty(1).uniform_(0.10, 0.28).item())
                rad_w = float(torch.empty(1).uniform_(0.10, 0.28).item())
                ell = (
                    ((coords_d - c_d) / rad_d) ** 2
                    + ((coords_h - c_h) / rad_h) ** 2
                    + ((coords_w - c_w) / rad_w) ** 2
                ) <= 1.0
                lesion = ell & par_mask & (vent_w[b] == 0)
                if float(torch.rand(1).item()) < 0.70:
                    # Anechoic surgical resection cavity / cyst (dark fluid, NOT a ventricle!)
                    acoustic_w[b, lesion] = 12
                else:
                    # Mildly hyperechoic focal parenchymal mass (glioma / hemorrhage)
                    acoustic_w[b, lesion] = 5

    # 7. Pan-lifespan head-size scaling (fetal 0.55x -> neonatal 0.68x -> pediatric 0.85x -> adult 1.0x)
    # Changes physical voxel_mm while keeping the canonical intracranial box normalized.
    if p_lifespan_scale > 0.0:
        do_life = torch.rand(B, device=device) < p_lifespan_scale
        if do_life.any():
            life_scale = torch.ones(B, device=device)
            # Sample realistic head diameter ratios spanning fetal/neonatal/pediatric/adult
            u = torch.empty(int(do_life.sum().item()), device=device).uniform_(0.52, 1.08)
            life_scale[do_life] = u
            voxel_mm_out = voxel_mm_out * life_scale

    # Compute exact post-warp ground-truth individual ventricle volumes in mL
    scale_ml = (voxel_mm_out ** 3) / 1000.0  # [B]
    vols = torch.stack(
        [
            (vent_w == 1).flatten(1).sum(dim=1).float() * scale_ml,
            (vent_w == 2).flatten(1).sum(dim=1).float() * scale_ml,
            (vent_w == 3).flatten(1).sum(dim=1).float() * scale_ml,
            (vent_w == 4).flatten(1).sum(dim=1).float() * scale_ml,
        ],
        dim=1,
    )
    total_vol = vols.sum(dim=1, keepdim=True)
    volumes_ml = torch.cat([vols, total_vol], dim=1)  # [B, 5]

    # Exact post-warp 3rd-ventricle transverse width (mm) along RAS Left-Right axis (dim 0 of D,H,W)
    v3_width_mm = torch.zeros(B, device=device)
    d_idx = torch.arange(D, device=device, dtype=torch.float32).view(D, 1, 1)
    for b in range(B):
        v3m = vent_w[b] == 3
        if v3m.any():
            # Per (H, W) column, measure max - min L-R extent of V3
            has_col = v3m.any(dim=0)  # [H, W]
            hi = torch.where(v3m, d_idx, torch.full_like(d_idx, -1.0)).amax(dim=0)
            lo = torch.where(v3m, d_idx, torch.full_like(d_idx, float(D + 1))).amin(dim=0)
            spans = (hi[has_col] - lo[has_col] + 1.0) * voxel_mm_out[b]
            v3_width_mm[b] = torch.quantile(spans, 0.95) if spans.numel() > 1 else spans.max()

    out = {
        "mri": mri_w,
        "acoustic_seg": acoustic_w,
        "vent_seg": vent_w,
        "anchors": anchors_w,
        "ivh_mask": ivh_mask,
        "voxel_mm": voxel_mm_out,
        "volumes_ml": volumes_ml,
        "v3_width_mm": v3_width_mm,
    }
    if skull_w is not None:
        out["skull_hu"] = skull_w
    return out


@torch.no_grad()
def apply_local_fov_crop_batch(
    us_vol: torch.Tensor,
    fov_mask: torch.Tensor,
    vent_seg: torch.Tensor,
    anchors: torch.Tensor,
    voxel_mm: torch.Tensor,
    vis_mask: torch.Tensor | None = None,
    p_crop: float = 0.35,
    min_frac: float = 0.56,
    max_frac: float = 0.88,
) -> dict[str, torch.Tensor]:
    """Randomly crop simulated 3D ultrasound into a tighter probe-centered local sub-box
    (mimicking real clinical cropped 3D US like ReMIND2Reg's 128mm FOV or POCUS cones),
    resampling cleanly back to [D, H, W] and scaling `voxel_mm` accurately.

    Note: Caller keeps TRUE WHOLE-BRAIN `volumes_ml` and `v3_width_mm` as volumetric targets
    so the model learns to infer MRI-level whole-brain ventricle volumes from local crops!
    """
    device = us_vol.device
    B, _, D, H, W = us_vol.shape
    vis_in = vis_mask if vis_mask is not None else fov_mask
    if p_crop <= 0.0:
        return {
            "us_vol": us_vol,
            "fov_mask": fov_mask,
            "vis_mask": vis_in,
            "vent_seg": vent_seg,
            "anchors": anchors,
            "voxel_mm": voxel_mm,
        }

    do_crop = torch.rand(B, device=device) < p_crop
    if not do_crop.any():
        return {
            "us_vol": us_vol,
            "fov_mask": fov_mask,
            "vis_mask": vis_in,
            "vent_seg": vent_seg,
            "anchors": anchors,
            "voxel_mm": voxel_mm,
        }

    us_out = us_vol.clone()
    fov_out = fov_mask.clone()
    vis_out = vis_in.clone()
    vent_out = vent_seg.clone()
    anc_out = anchors.clone()
    vox_out = voxel_mm.clone()

    gd = torch.linspace(-1.0, 1.0, D, device=device)
    gh = torch.linspace(-1.0, 1.0, H, device=device)
    gw = torch.linspace(-1.0, 1.0, W, device=device)
    zz, yy, xx = torch.meshgrid(gd, gh, gw, indexing="ij")
    base = torch.stack([xx, yy, zz], dim=-1)  # [D, H, W, 3] in (w, h, d)

    for b in torch.where(do_crop)[0].tolist():
        frac = float(torch.empty(1).uniform_(min_frac, max_frac).item())
        # Anchor crop center near active ultrasound frustum centroid (+ small jitter)
        vis_idx = torch.nonzero(fov_mask[b, 0] > 0.25, as_tuple=False)
        if vis_idx.shape[0] > 32:
            c_dhw = vis_idx.float().mean(dim=0)
            c_norm_dhw = -1.0 + 2.0 * c_dhw / torch.tensor([D - 1, H - 1, W - 1], device=device)
            center_whd = c_norm_dhw[[2, 1, 0]] + torch.empty(3, device=device).uniform_(-0.12, 0.12)
        else:
            center_whd = torch.empty(3, device=device).uniform_(-0.20, 0.20)
        # Keep crop box inside [-1, 1]^3
        lim = max(0.0, 1.0 - frac)
        center_whd = center_whd.clamp(-lim, lim)
        g = (center_whd.view(1, 1, 1, 3) + frac * base).unsqueeze(0)

        us_out[b : b + 1] = F.grid_sample(us_vol[b : b + 1], g, mode="bilinear", padding_mode="zeros", align_corners=True)
        fov_out[b : b + 1] = (
            F.grid_sample(fov_mask[b : b + 1], g, mode="nearest", padding_mode="zeros", align_corners=True) > 0.5
        ).float()
        vis_out[b : b + 1] = F.grid_sample(vis_in[b : b + 1], g, mode="bilinear", padding_mode="zeros", align_corners=True)
        vent_out[b : b + 1] = F.grid_sample(
            vent_seg[b : b + 1].unsqueeze(1).float(), g, mode="nearest", padding_mode="zeros", align_corners=True
        ).squeeze(1).long()
        anc_out[b : b + 1] = F.grid_sample(anchors[b : b + 1], g, mode="nearest", padding_mode="zeros", align_corners=True)
        vox_out[b] = voxel_mm[b] * frac

    return {
        "us_vol": us_out,
        "fov_mask": fov_out,
        "vis_mask": vis_out,
        "vent_seg": vent_out,
        "anchors": anc_out,
        "voxel_mm": vox_out,
    }
