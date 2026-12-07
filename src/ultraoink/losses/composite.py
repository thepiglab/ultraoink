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
) -> tuple[torch.Tensor, dict[str, float]]:
    device = vent_seg.device
    ce_w = torch.tensor(VENT_CE_WEIGHTS, device=device, dtype=torch.float32)

    # 1. Full 3D ventricle completion loss
    loss_full_ce = F.cross_entropy(out["full_logits"].float(), vent_seg, weight=ce_w)
    loss_full_dice = weighted_multiclass_dice_loss(out["full_logits"], vent_seg)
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
                l_dc = weighted_multiclass_dice_loss(dsl, tgt_ds)
                loss_ds = loss_ds + scale_w * (l_dc + 0.5 * l_ce)

    # 2. Visible-only ventricle loss (masked to acoustically illuminated region)
    vis_region = (fov_mask > 0.15)
    vis_target = torch.where(vis_region[:, 0], vent_seg, torch.zeros_like(vent_seg))
    loss_vis_dice = weighted_multiclass_dice_loss(out["vis_logits"], vis_target, mask=vis_region)
    loss_vis_ce_vox = F.cross_entropy(out["vis_logits"].float(), vis_target, weight=ce_w, reduction="none")
    vis_denom = vis_region[:, 0].float().sum().clamp(min=1.0)
    loss_vis_ce = (loss_vis_ce_vox * vis_region[:, 0].float()).sum() / vis_denom
    loss_vis = loss_vis_dice + 0.5 * loss_vis_ce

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
    vol_w = torch.tensor(VOL_NLL_WEIGHTS, device=device, dtype=torch.float32).unsqueeze(0)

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

    # 6. Cross-modal BrainID feature distillation (US student -> stop-grad MRI teacher)
    loss_distill = vent_seg.new_zeros((), dtype=torch.float32)
    if mri_teacher_feat is not None and w_distill > 0.0:
        f_stu = out["brainid_feat"].float()
        f_tch = mri_teacher_feat.detach().float()
        cos = 1.0 - F.cosine_similarity(f_stu, f_tch, dim=1).mean()
        sl1 = F.smooth_l1_loss(F.normalize(f_stu, dim=1), F.normalize(f_tch, dim=1), beta=0.2)
        loss_distill = cos + sl1

    total = (
        w_full_seg * loss_full
        + w_deep_sup * loss_ds
        + w_vis_seg * loss_vis
        + w_aux * loss_aux
        + w_vol_nll * loss_vol_nll
        + w_seg_vol * loss_seg_vol
        + w_v3_width * loss_v3_w
        + w_distill * loss_distill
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
