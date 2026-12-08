"""Multi-task volumetric loss for UltraOink3D.

Combines:
  1. Class-weighted Soft Dice + Cross-Entropy on full 3D ventricles (extra emphasis on
     small, clinically critical 3rd & 4th ventricles!).
  2. Acoustically-visible ventricle segmentation loss (masked to `fov_mask > 0.15`).
  3. Anatomical landmark auxiliary BCE+Dice (`Thalami`, `Brainstem+Cerebellum`, `Falx`).
  4. Heteroscedastic Gaussian NLL in log-volume space `log(V + 0.1)` (calibrated mL + uncertainty!)
     plus direct soft-mask volume Huber consistency so masks and scalar mL stay locked together.
  5. 3rd-ventricle maximum transverse width (`v3_width_mm`) SmoothL1 loss.
  6. Optional BrainID cross-modal feature distillation (aligns US bottleneck features directly
     to the exact same brain's stop-grad MRI bottleneck features!).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Class weights prioritizing small/clinically critical V3 (3rd ventricle) & V4 (4th ventricle)
VENT_CE_WEIGHTS = (0.25, 1.5, 1.5, 4.5, 3.8)
VENT_DICE_WEIGHTS = (1.0, 1.0, 2.5, 2.4)  # classes 1..4: LV-L, LV-R, V3, V4
VOL_NLL_WEIGHTS = (1.0, 1.0, 2.0, 1.6, 1.6)  # LV-L, LV-R, V3, V4, Total


def sigreg_epps_pulley_loss(
    x: torch.Tensor,
    sketch_dim: int = 64,
    n_knots: int = 17,
    max_samples: int = 2048,
) -> torch.Tensor:
    """LeJEPA SIGReg (Sketched Isotropic Gaussian Regularization via Epps-Pulley CF test).

    Balestriero & LeCun ("LeJEPA: Provable and Scalable Self-Supervised Learning Without
    the Heuristics"): projects embeddings `x` [N, C] onto `sketch_dim` random 1D unit slices
    and matches their Empirical Characteristic Function to N(0, 1) (`exp(-0.5 * t^2)`),
    provably eliminating JEPA representation collapse in O(N) time with real-valued trig ops
    (safe under bf16 autocast and torch.compile).
    """
    xf = x.float()
    if xf.ndim > 2:
        # [B, C, ...] -> [N, C]
        xf = xf.permute(0, *range(2, xf.ndim), 1).reshape(-1, xf.shape[1])
    N, C = xf.shape
    if N < 8:
        return xf.new_zeros(())
    if N > max_samples:
        idx = torch.randperm(N, device=xf.device)[:max_samples]
        xf = xf[idx]
        N = max_samples

    # Random unit projection slices A: [C, M]
    A = torch.randn(C, sketch_dim, device=xf.device, dtype=torch.float32)
    A = A / A.norm(p=2, dim=0, keepdim=True).clamp(min=1e-6)
    proj = xf @ A  # [N, M]

    # Symmetric quadrature knots t in [-5, 5] and standard-normal CF exp(-0.5 * t^2)
    t = torch.linspace(-5.0, 5.0, n_knots, device=xf.device, dtype=torch.float32)
    exp_f = torch.exp(-0.5 * (t ** 2))  # [T]
    args = proj.unsqueeze(-1) * t.view(1, 1, -1)  # [N, M, T]
    ecf_re = torch.cos(args).mean(dim=0)  # [M, T]
    ecf_im = torch.sin(args).mean(dim=0)  # [M, T]

    diff_sq = (ecf_re - exp_f.unsqueeze(0)).pow(2) + ecf_im.pow(2)
    weighted = diff_sq * exp_f.unsqueeze(0)  # [M, T]
    return torch.trapz(weighted, t, dim=-1).mean()


def vicreg_vc_loss(x: torch.Tensor, gamma: float = 1.0, max_samples: int = 2048) -> torch.Tensor:
    """VICReg Variance + Off-Diagonal Covariance regularization (VCReg) on [N, C] embeddings."""
    xf = x.float()
    if xf.ndim > 2:
        xf = xf.permute(0, *range(2, xf.ndim), 1).reshape(-1, xf.shape[1])
    N, C = xf.shape
    if N < 8:
        return xf.new_zeros(())
    if N > max_samples:
        idx = torch.randperm(N, device=xf.device)[:max_samples]
        xf = xf[idx]
        N = max_samples
    xc = xf - xf.mean(dim=0, keepdim=True)
    std = torch.sqrt(xc.var(dim=0, unbiased=False) + 1e-4)
    l_var = F.relu(gamma - std).mean()
    cov = (xc.T @ xc) / float(max(N - 1, 1))
    off_diag = cov - torch.diag(torch.diag(cov))
    l_cov = off_diag.pow(2).sum() / float(C)
    return l_var + 0.04 * l_cov


def compute_latent_reg_loss(
    x: torch.Tensor,
    mode: str = "sigreg",
    mask: torch.Tensor | None = None,
    max_samples: int = 1024,
) -> torch.Tensor:
    """Unified JEPA / SegReg latent regularizer supporting LeJEPA SIGReg, VICReg (VCReg), or both.

    When `mask` ([B, 1, D, H, W]) is provided for intermediate U-Net decoder feature maps (`SegReg`),
    restricts token sampling to the illuminated ultrasound FOV so fine boundary features stay isotropic
    and non-collapsed without background dilution.
    """
    if mode == "none":
        return x.new_zeros((), dtype=torch.float32)
    xf = x.float()
    if xf.ndim > 2:
        if mask is not None:
            m = F.interpolate((mask > 0.15).float(), size=xf.shape[2:], mode="area") > 0.25
            tok = xf.permute(0, *range(2, xf.ndim), 1)[m[:, 0]]
            if tok.shape[0] < 16:
                tok = xf.permute(0, *range(2, xf.ndim), 1).reshape(-1, xf.shape[1])
        else:
            tok = xf.permute(0, *range(2, xf.ndim), 1).reshape(-1, xf.shape[1])
    else:
        tok = xf
    if mode == "sigreg":
        return sigreg_epps_pulley_loss(tok, sketch_dim=64, max_samples=max_samples)
    if mode == "vcreg":
        return vicreg_vc_loss(tok, max_samples=max_samples)
    if mode == "both":
        return 0.65 * sigreg_epps_pulley_loss(tok, sketch_dim=64, max_samples=max_samples) + 0.35 * vicreg_vc_loss(
            tok, max_samples=max_samples
        )
    raise ValueError(f"Unknown jepa_reg mode: {mode}")


def weighted_multiclass_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_weights: tuple[float, ...] = VENT_DICE_WEIGHTS,
    mask: torch.Tensor | None = None,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Weighted foreground multiclass soft Dice loss over classes 1..C-1."""
    probs = F.softmax(logits.float(), dim=1)
    C = probs.shape[1]
    w_tot = 0.0
    loss_acc = logits.new_zeros((), dtype=torch.float32)

    if mask is not None:
        m = mask.float()  # [B, 1, D, H, W]
    else:
        m = None

    for c in range(1, C):
        p_c = probs[:, c]
        t_c = (target == c).float()
        if m is not None:
            p_c = p_c * m[:, 0]
            t_c = t_c * m[:, 0]
        inter = (p_c * t_c).flatten(1).sum(dim=1)
        denom = p_c.flatten(1).sum(dim=1) + t_c.flatten(1).sum(dim=1)
        # Only penalize classes present (or predicted) to avoid noisy empty-mask gradients in partial FOV
        valid = (denom > 1.0).float()
        dice = (2.0 * inter + eps) / (denom + eps)
        w = class_weights[c - 1]
        if valid.sum() > 0:
            loss_acc = loss_acc + w * (((1.0 - dice) * valid).sum() / valid.sum())
            w_tot += w
    return loss_acc / max(w_tot, 1.0)


def compute_ultraoink_loss(
    out: dict[str, torch.Tensor],
    vent_seg: torch.Tensor,
    fov_mask: torch.Tensor,
    volumes_ml: torch.Tensor,
    v3_width_mm: torch.Tensor,
    anchors: torch.Tensor | None = None,
    mri_teacher_feat: torch.Tensor | None = None,
    in_box_volumes_ml: torch.Tensor | None = None,
    w_full_seg: float = 1.0,
    w_vis_seg: float = 0.35,
    w_aux: float = 0.25,
    w_vol_nll: float = 0.35,
    w_seg_vol: float = 0.25,
    w_v3_width: float = 0.15,
    w_distill: float = 0.30,
    w_deep_sup: float = 0.25,
    v3_boost: float = 1.0,
    jepa_reg: str = "sigreg",
    w_segreg_ms: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    device = vent_seg.device
    ce_weights = list(VENT_CE_WEIGHTS)
    dice_weights = list(VENT_DICE_WEIGHTS)
    vol_weights = list(VOL_NLL_WEIGHTS)
    if v3_boost != 1.0:
        ce_weights[3] = ce_weights[3] * float(v3_boost)
        dice_weights[2] = dice_weights[2] * float(v3_boost)
        vol_weights[2] = vol_weights[2] * float(v3_boost)
        w_v3_width = w_v3_width * float(v3_boost)

    ce_w = torch.tensor(ce_weights, device=device, dtype=torch.float32)
    dice_w_t = tuple(dice_weights)

    # 1. Full 3D ventricle completion loss
    loss_full_ce = F.cross_entropy(out["full_logits"].float(), vent_seg, weight=ce_w)
    loss_full_dice = weighted_multiclass_dice_loss(out["full_logits"], vent_seg, class_weights=dice_w_t)
    loss_full = loss_full_dice + 0.5 * loss_full_ce

    # 1b. Optional multi-scale deep supervision (nnU-Net style auxiliary decoder heads)
    loss_ds = vent_seg.new_zeros((), dtype=torch.float32)
    if w_deep_sup > 0.0:
        for key, scale_w in (("ds1_logits", 0.65), ("ds2_logits", 0.35)):
            dsl = out.get(key)
            if dsl is not None:
                tgt_ds = F.interpolate(
                    vent_seg.unsqueeze(1).float(), size=dsl.shape[2:], mode="nearest"
                ).squeeze(1).long()
                l_ce = F.cross_entropy(dsl.float(), tgt_ds, weight=ce_w)
                l_dc = weighted_multiclass_dice_loss(dsl, tgt_ds, class_weights=dice_w_t)
                loss_ds = loss_ds + scale_w * (l_dc + 0.5 * l_ce)

    # 2. Visible-only ventricle loss (masked to acoustically illuminated region)
    # Supervise BOTH `vis_logits` AND `full_logits` strictly inside the ultrasound cone, add a
    # recall-boosted foreground Tversky term (beta=0.68 -> penalizes missing dark CSF at cone edges!),
    # AND explicitly suppress any out-of-cone foreground hallucination in `vis_logits`!
    vis_region = (fov_mask > 0.15)
    vis_target = torch.where(vis_region[:, 0], vent_seg, torch.zeros_like(vent_seg))
    loss_vis_dice = weighted_multiclass_dice_loss(
        out["vis_logits"], vis_target, class_weights=dice_w_t, mask=vis_region
    )
    loss_vis_ce_vox = F.cross_entropy(out["vis_logits"].float(), vis_target, weight=ce_w, reduction="none")
    vis_denom = vis_region[:, 0].float().sum().clamp(min=1.0)
    loss_vis_ce = (loss_vis_ce_vox * vis_region[:, 0].float()).sum() / vis_denom
    # Explicitly force `vis_logits` to predict background (class 0) OUTSIDE the ultrasound cone!
    # Normalize out-of-cone false positives by the in-cone foreground volume (not 820k total BG voxels!)
    # so leaking 2,000 voxels outside the cone produces a ~1.1 penalty instead of a diluted 0.002!
    out_region = (~vis_region[:, 0]).float()
    vis_p = F.softmax(out["vis_logits"].float(), dim=1)
    out_fp = ((1.0 - vis_p[:, 0]) * out_region).flatten(1).sum(dim=1)
    in_fg_ref = (vis_target > 0).float().flatten(1).sum(dim=1).clamp(min=32.0)
    loss_vis_out_bg = torch.log1p(out_fp / in_fg_ref).mean()

    loss_full_in_dice = weighted_multiclass_dice_loss(
        out["full_logits"], vis_target, class_weights=dice_w_t, mask=vis_region
    )
    loss_full_in_ce = (
        F.cross_entropy(out["full_logits"].float(), vis_target, weight=ce_w, reduction="none") * vis_region[:, 0].float()
    ).sum() / vis_denom

    # Recall-boosted foreground Tversky inside the cone (alpha=0.32 FP, beta=0.68 FN) on BOTH
    # `full_logits` and `vis_logits` so narrow cone-edge ventricles (Case4/Case7/Case13) are not dropped!
    full_p = F.softmax(out["full_logits"].float(), dim=1)
    t_fg_in = (vis_target > 0).float()
    has_fg = (t_fg_in.flatten(1).sum(dim=1) > 4.0).float()
    if has_fg.sum() > 0:
        p_full_in = (1.0 - full_p[:, 0]) * vis_region[:, 0].float()
        tp_f = (p_full_in * t_fg_in).flatten(1).sum(dim=1)
        fp_f = (p_full_in * (1.0 - t_fg_in)).flatten(1).sum(dim=1)
        fn_f = ((1.0 - p_full_in) * t_fg_in).flatten(1).sum(dim=1)
        tv_f = (tp_f + 1e-4) / (tp_f + 0.32 * fp_f + 0.68 * fn_f + 1e-4)

        p_vis_in = (1.0 - vis_p[:, 0]) * vis_region[:, 0].float()
        tp_v = (p_vis_in * t_fg_in).flatten(1).sum(dim=1)
        fp_v = (p_vis_in * (1.0 - t_fg_in)).flatten(1).sum(dim=1)
        fn_v = ((1.0 - p_vis_in) * t_fg_in).flatten(1).sum(dim=1)
        tv_v = (tp_v + 1e-4) / (tp_v + 0.32 * fp_v + 0.68 * fn_v + 1e-4)

        loss_in_tversky = (
            ((1.0 - 0.5 * (tv_f + tv_v)) * has_fg).sum() / has_fg.sum().clamp(min=1.0)
        )
    else:
        loss_in_tversky = loss_vis_dice.new_zeros(())

    loss_vis = (
        0.40 * (loss_vis_dice + 0.5 * loss_vis_ce)
        + 0.40 * (loss_full_in_dice + 0.5 * loss_full_in_ce)
        + 0.25 * loss_in_tversky
        + 0.35 * loss_vis_out_bg
    )

    # 3. Auxiliary anatomical anchor loss (Thalami framing V3, BS+CB framing V4, Falx)
    loss_aux = vent_seg.new_zeros((), dtype=torch.float32)
    if anchors is not None and out["aux_logits"] is not None and w_aux > 0.0:
        aux_l = out["aux_logits"].float()
        aux_t = anchors.float()
        bce = F.binary_cross_entropy_with_logits(aux_l, aux_t)
        p_aux = torch.sigmoid(aux_l)
        inter = (p_aux * aux_t).flatten(2).sum(dim=2)
        denom = p_aux.flatten(2).sum(dim=2) + aux_t.flatten(2).sum(dim=2)
        dice_aux = 1.0 - ((2.0 * inter + 1e-4) / (denom + 1e-4)).mean()
        loss_aux = bce + dice_aux

    # 4. Calibrated Heteroscedastic Gaussian NLL in log-volume space log(V + 0.1) on WHOLE-BRAIN MRI volumes
    log_true = torch.log(volumes_ml.float().clamp(min=0.0) + 0.1)  # [B, 5]
    log_mean = out["log_vol_mean"].float()
    log_var = out["log_vol_logvar"].float()
    vol_w = torch.tensor(vol_weights, device=device, dtype=torch.float32).unsqueeze(0)

    sq_err = (log_mean - log_true) ** 2
    nll_per = 0.5 * (torch.exp(-log_var) * sq_err + log_var)
    loss_vol_nll = (nll_per * vol_w).sum(dim=1).mean() / vol_w.sum()

    # Direct soft-mask integrated log-volume Huber loss (matches in-box volumes under local crop!)
    seg_ref = in_box_volumes_ml if in_box_volumes_ml is not None else volumes_ml
    log_seg_ref = torch.log(seg_ref.float().clamp(min=0.0) + 0.1)
    log_seg = torch.log(out["seg_vol_ml"].float().clamp(min=0.0) + 0.1)
    loss_seg_vol = (F.smooth_l1_loss(log_seg, log_seg_ref, beta=0.1, reduction="none") * vol_w).sum(dim=1).mean() / vol_w.sum()

    # 5. 3rd-Ventricle transverse width (mm) loss
    loss_v3_w = F.smooth_l1_loss(out["v3_width_mm"].float(), v3_width_mm.float(), beta=0.5)

    # 6. Cross-modal Spatial Brain-JEPA Latent Alignment (US student -> stop-grad MRI/CT teacher tokens)
    # Uses `jepa_pred_feat` when available to predict BOTH in-FOV and masked out-of-FOV MRI/CT spatial
    # bottleneck tokens, plus mild VICReg variance preservation to prevent template collapse!
    loss_distill = vent_seg.new_zeros((), dtype=torch.float32)
    if mri_teacher_feat is not None and w_distill > 0.0:
        f_stu = out.get("jepa_pred_feat", out["brainid_feat"]).float()
        f_tch = mri_teacher_feat.detach().float()
        f_stu_n = F.normalize(f_stu, dim=1)
        f_tch_n = F.normalize(f_tch, dim=1)
        # Split into in-FOV vs out-of-FOV bottleneck regions for genuine masked-latent JEPA prediction!
        fov_bot = F.interpolate(fov_mask.float(), size=f_stu.shape[2:], mode="area").clamp(0.0, 1.0)
        cos_map = 1.0 - (f_stu_n * f_tch_n).sum(dim=1, keepdim=True)
        sl1_map = F.smooth_l1_loss(f_stu_n, f_tch_n, beta=0.2, reduction="none").mean(dim=1, keepdim=True)
        per_tok = cos_map + sl1_map
        # Weight visible tokens strongly (pixel grounding) + masked out-of-FOV tokens (anatomical completion)
        w_tok = 0.6 + 1.4 * fov_bot
        loss_jepa = (per_tok * w_tok).sum() / w_tok.sum().clamp(min=1.0)
        # LeJEPA SIGReg / VICReg (VCReg) bottleneck regularization: provably prevents collapse!
        loss_reg = compute_latent_reg_loss(out["brainid_feat"], mode=jepa_reg, max_samples=2048)
        loss_distill = loss_jepa + 0.12 * loss_reg

    # 6b. Multi-Scale SegReg (Vaish et al. 2026): regularize intermediate U-Net decoder feature maps
    # (`dec2_feat`, `dec1_feat`) inside the acoustically illuminated FOV for cross-domain US robustness!
    loss_segreg_ms = vent_seg.new_zeros((), dtype=torch.float32)
    if w_segreg_ms > 0.0 and jepa_reg != "none":
        ms_terms = []
        for k_ms in ("dec2_feat", "dec1_feat"):
            fm = out.get(k_ms)
            if fm is not None:
                ms_terms.append(compute_latent_reg_loss(fm, mode=jepa_reg, mask=fov_mask, max_samples=1024))
        if ms_terms:
            loss_segreg_ms = sum(ms_terms) / float(len(ms_terms))

    total = (
        w_full_seg * loss_full
        + w_deep_sup * loss_ds
        + w_vis_seg * loss_vis
        + w_aux * loss_aux
        + w_vol_nll * loss_vol_nll
        + w_seg_vol * loss_seg_vol
        + w_v3_width * loss_v3_w
        + w_distill * loss_distill
        + w_segreg_ms * loss_segreg_ms
    )

    stats = {
        "loss": float(total.detach().item()),
        "l_full": float(loss_full.detach().item()),
        "l_ds": float(loss_ds.detach().item()),
        "l_vis": float(loss_vis.detach().item()),
        "l_aux": float(loss_aux.detach().item()),
        "l_vol_nll": float(loss_vol_nll.detach().item()),
        "l_seg_vol": float(loss_seg_vol.detach().item()),
        "l_v3w": float(loss_v3_w.detach().item()),
        "l_kd": float(loss_distill.detach().item()),
    }
    return total, stats


def compute_fetal_2d_lv_loss(
    out: dict[str, torch.Tensor],
    brain_2d: torch.Tensor,
    lv_2d: torch.Tensor,
    slice_z: torch.Tensor,
    pos_weight: float = 2.5,
    eps: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Supervise 2D fetal trans-ventricular lateral-ventricle segmentation strictly on the
    illuminated 2D axial plane without corrupting unmeasured 3D V3/V4/total-volume heads.

    Treats lateral ventricle foreground as union `P(LV-L) + P(LV-R)` across `full_logits`
    and `vis_logits`, evaluated strictly within the 2D `brain_2d` mask at `z = slice_z`.
    """
    B = brain_2d.shape[0]
    b_idx = torch.arange(B, device=brain_2d.device)

    def _plane_loss(logits_3d: torch.Tensor) -> torch.Tensor:
        # logits_3d: [B, 5, D, H, W] -> gather axial slice z along last dim W -> [B, 5, D, H]
        plane = logits_3d[b_idx, :, :, :, slice_z].float()
        probs = F.softmax(plane, dim=1)
        p_lv = (probs[:, 1] + probs[:, 2]).clamp(1e-5, 1.0 - 1e-5)

        m = brain_2d.float()
        t = lv_2d.float() * m
        pm = p_lv * m
        inter = (pm * t).flatten(1).sum(dim=1)
        denom = pm.flatten(1).sum(dim=1) + t.flatten(1).sum(dim=1)
        dice_loss = (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()

        bce_map = -(pos_weight * t * torch.log(p_lv) + (1.0 - t) * torch.log(1.0 - p_lv))
        bce_loss = (bce_map * m).sum() / m.sum().clamp(min=1.0)
        return dice_loss + 0.5 * bce_loss

    loss_full = _plane_loss(out["full_logits"])
    loss_vis = _plane_loss(out["vis_logits"])
    total = loss_full + 0.5 * loss_vis
    stats = {
        "loss": float(total.detach().item()),
        "l_full": float(loss_full.detach().item()),
        "l_vis": float(loss_vis.detach().item()),
        "l_ds": 0.0,
        "l_aux": 0.0,
        "l_vol_nll": 0.0,
        "l_seg_vol": 0.0,
        "l_v3w": 0.0,
        "l_kd": 0.0,
    }
    return total, stats


def compute_us_jepa_loss(
    out_student: dict[str, torch.Tensor],
    out_teacher: dict[str, torch.Tensor],
    fov_clean: torch.Tensor,
    fov_masked: torch.Tensor,
    temp: float = 1.5,
    jepa_reg: str = "sigreg",
    w_segreg_ms: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Pure-Latent Self-Supervised US-JEPA (SALT/LeJEPA-style) objective on unlabeled real 3D US.

    Teacher (EMA/clean real US) provides target bottleneck spatial tokens ONLY — NO ungrounded
    pseudo-label logit KL or scalar volume self-distillation (which Wave 7B ablation proved
    can trigger background-logit collapse and exponential volume runaway without voxel anchors!).
    Student sees cone-masked + gain/speckle-perturbed real US and predicts teacher's bottleneck
    latent tokens in the masked-out region while `SIGReg`/`VCReg` + optional multi-scale `SegReg`
    enforce non-collapsed, isotropic features.
    """
    f_s = F.normalize(out_student.get("jepa_pred_feat", out_student["brainid_feat"]).float(), dim=1)
    f_t = F.normalize(out_teacher["brainid_feat"].detach().float(), dim=1)

    fov_c_bot = F.interpolate((fov_clean > 0.5).float(), size=f_s.shape[2:], mode="area")
    fov_m_bot = F.interpolate((fov_masked > 0.5).float(), size=f_s.shape[2:], mode="area")
    # Focus JEPA prediction on regions visible to teacher (especially newly masked-out cone voxels!)
    masked_region = (fov_c_bot * (1.0 - fov_m_bot)).clamp(0.0, 1.0)
    w_bot = 0.25 * fov_c_bot + 1.5 * masked_region
    cos_err = 1.0 - (f_s * f_t).sum(dim=1, keepdim=True)
    sl1_err = F.smooth_l1_loss(f_s, f_t, beta=0.2, reduction="none").mean(dim=1, keepdim=True)
    l_jepa = ((cos_err + sl1_err) * w_bot).sum() / w_bot.sum().clamp(min=1.0)

    # Pure latent anti-collapse regularization (LeJEPA SIGReg / VICReg VCReg + optional Multi-Scale SegReg)
    l_sigreg = compute_latent_reg_loss(out_student["brainid_feat"], mode=jepa_reg, max_samples=2048)
    l_ms = l_sigreg.new_zeros(())
    if w_segreg_ms > 0.0 and jepa_reg != "none":
        ms_t = [
            compute_latent_reg_loss(out_student[k], mode=jepa_reg, mask=fov_masked, max_samples=1024)
            for k in ("dec2_feat", "dec1_feat")
            if out_student.get(k) is not None
        ]
        if ms_t:
            l_ms = sum(ms_t) / float(len(ms_t))

    total = l_jepa + 0.12 * l_sigreg + w_segreg_ms * l_ms
    return total, {
        "loss": float(total.detach().item()),
        "l_jepa": float(l_jepa.detach().item()),
        "l_cons": 0.0,
        "l_vol": 0.0,
        "l_sigreg": float(l_sigreg.detach().item()),
    }
