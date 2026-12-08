#!/usr/bin/env python3
"""Clean Single-Teacher Online Clean->Noisy & High-Res->Fast-Res Distillation for UltraOink3D Browser CPU-WASM.

Zero ensembles / zero model soup:
  - Loads ONE single frozen heavyweight UltraOink3D teacher (operating at native 96^3 / 128^3).
  - Feeds geometrically aligned CLEAN high-res volumes (clean MRI, clean simulated US, clean real 3D US
    without random cone dropout/haze, clean 2D fetal planes) to the frozen teacher.
  - Interpolates sharp teacher logits & soft probabilities cleanly onto the fast student grid (e.g. 64^3)
    while feeding NOISY / gain-biased / partial-cone-dropped fast-grid inputs to a compact browser student
    (optionally with `fast_level0=True` depthwise-separable Level-0 convs cutting 3D MACs ~3x!).
  - Composite Bucket-style distillation objective (`loss = (1 - soft_w) * l_hard + soft_w * l_soft`):
      1. Structure-weighted spatial KL divergence (`T = 1.5`, upweighting V3 `3.5x` & LV/V4 `2.0x`, BG `0.35x`)
      2. Multi-class Soft Teacher Dice (`T = 1.0`, preserving crisp boundaries + V3 emphasis)
      3. Calibrated Teacher Volume & 3rd-Ventricle Width SmoothL1 distillation
      4. Paired Real-US -> Real-MRI BrainID feature distillation + Patient-Disjoint Real 2D Fetal LV distillation
  - Evaluates & checkpoints (`best.pt` + `best_clinical.pt`) strictly on zero-leakage `val` splits!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train import (
    CanonicalBrainDataset,
    RealFetal2DDataset,
    RealPairedUSDataset,
    _augment_and_embed_fetal_2d_batch,
    _compute_in_box_vols,
    _compute_v3_width_mm,
    _cosine_lr_factor,
    _update_ema,
    evaluate_fetal_2d_val,
    evaluate_real_paired_us,
    evaluate_validation,
)
from ultraoink.data.pathology import apply_procedural_pathology_batch
from ultraoink.data.splits import load_split_manifest
from ultraoink.losses.composite import compute_fetal_2d_lv_loss, compute_ultraoink_loss
from ultraoink.models.ultraoink3d import UltraOink3D, UltraOinkConfig
from ultraoink.optim.muon import build_mup_optimizers
from ultraoink.simulator.physics import simulate_ultrasound_batch


def _resample_5d(x: torch.Tensor, target_d: int, mode: str = "trilinear") -> torch.Tensor:
    if x.shape[2] == target_d and x.shape[3] == target_d and x.shape[4] == target_d:
        return x
    if mode == "nearest":
        return F.interpolate(x, size=(target_d, target_d, target_d), mode="nearest")
    return F.interpolate(x, size=(target_d, target_d, target_d), mode=mode, align_corners=False)


@torch.no_grad()
def _add_student_us_noise_and_dropout(us: torch.Tensor, fov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Asymmetric Clean->Noisy corruption applied ONLY to the student's ultrasound input
    (while the single frozen teacher saw the clean uncorrupted US at full teacher resolution!)."""
    device = us.device
    B, _, D, H, W = us.shape
    us_n = us.clone()
    fov_n = fov.clone()

    # Smooth 3D multiplicative gain/TGC bias field (p=0.75)
    do_bias = torch.rand(B, device=device) < 0.75
    if do_bias.any():
        bc = torch.randn(B, 1, 5, 5, 5, device=device) * 0.28
        bias = torch.exp(F.interpolate(bc, size=(D, H, W), mode="trilinear", align_corners=True))
        us_n = torch.where(do_bias.view(B, 1, 1, 1, 1), us_n * bias, us_n)

    # Gamma contrast jitter + clinical haze & speckle perturbation (p=0.60)
    gamma = torch.empty(B, 1, 1, 1, 1, device=device).uniform_(0.72, 1.32)
    us_n = us_n.clamp(0.0, 1.0).pow(gamma)
    do_haze = torch.rand(B, device=device) < 0.55
    if do_haze.any():
        h = torch.empty(B, 1, 1, 1, 1, device=device).uniform_(0.05, 0.22)
        fg_m = (us_n * fov_n).flatten(1).sum(dim=1) / fov_n.flatten(1).sum(dim=1).clamp(min=1.0)
        speck = 1.0 + torch.randn_like(us_n) * 0.08
        us_h = ((1.0 - h) * (us_n * speck) + h * fg_m.view(B, 1, 1, 1, 1)).clamp(0.0, 1.0)
        us_n = torch.where(do_haze.view(B, 1, 1, 1, 1), us_h, us_n)

    # Random partial-cone half-space FOV dropout (p=0.45): clips 12-35% of active FOV
    gd = torch.linspace(-1.0, 1.0, D, device=device)
    zz, yy, xx = torch.meshgrid(gd, gd, gd, indexing="ij")
    coords = torch.stack([xx, yy, zz], dim=-1)  # [D, H, W, 3]
    for b in range(B):
        if float(torch.rand(1, device=device).item()) < 0.45:
            active = fov_n[b, 0] > 0.5
            if int(active.sum().item()) > 256:
                nv = torch.randn(3, device=device)
                nv = nv / nv.norm().clamp(min=1e-6)
                proj = (coords * nv.view(1, 1, 1, 3)).sum(dim=-1)
                vals = proj[active]
                if vals.numel() > 40000:
                    vals = vals[::4]
                q = float(torch.empty(1, device=device).uniform_(0.12, 0.35).item())
                thr = torch.quantile(vals, q)
                keep = (proj >= thr).float()
                fov_n[b, 0] = fov_n[b, 0] * keep

    us_n = (us_n * fov_n).clamp(0.0, 1.0)
    return us_n, fov_n


@torch.no_grad()
def _geom_augment_real_pair_clean(
    us: torch.Tensor,
    fov: torch.Tensor,
    mri: torch.Tensor,
    vent: torch.Tensor,
    anc: torch.Tensor,
    vox: torch.Tensor,
    vols: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Shared 3D geometric augmentation (chirality flip, rotation, shift, zoom, smooth elastic warp)
    applied identically to teacher & student before student-only Clean->Noisy acoustic corruption."""
    device = us.device
    B, _, D, H, W = us.shape
    us, fov, mri, vent, anc, vox, vols = (
        us.clone(), fov.clone(), mri.clone(), vent.clone(), anc.clone(), vox.clone(), vols.clone()
    )
    do_flip = torch.rand(B, device=device) < 0.5
    for b in torch.where(do_flip)[0].tolist():
        us[b] = torch.flip(us[b], dims=[1])
        fov[b] = torch.flip(fov[b], dims=[1])
        mri[b] = torch.flip(mri[b], dims=[1])
        anc[b] = torch.flip(anc[b], dims=[1])
        v = torch.flip(vent[b], dims=[0])
        vs = v.clone()
        vs[v == 1] = 2
        vs[v == 2] = 1
        vent[b] = vs
        vols[b, [0, 1]] = vols[b, [1, 0]].clone()

    gd = torch.linspace(-1.0, 1.0, D, device=device)
    zz, yy, xx = torch.meshgrid(gd, gd, gd, indexing="ij")
    base = torch.stack([xx, yy, zz], dim=-1).unsqueeze(0).expand(B, -1, -1, -1, -1)

    ang = (torch.rand(B, 3, device=device) * 2.0 - 1.0) * (24.0 * math.pi / 180.0)
    cx, sx, cy, sy, cz, sz = (
        torch.cos(ang[:, 0]), torch.sin(ang[:, 0]),
        torch.cos(ang[:, 1]), torch.sin(ang[:, 1]),
        torch.cos(ang[:, 2]), torch.sin(ang[:, 2]),
    )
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
    zoom = 0.88 + 0.26 * torch.rand(B, device=device)
    vox = vox * zoom
    R = R * zoom.view(B, 1, 1)
    shift = (torch.rand(B, 3, device=device) * 2.0 - 1.0) * 0.14
    grid = torch.einsum("bdhwi,bji->bdhwj", base, R) + shift.view(B, 1, 1, 1, 3)

    do_el = torch.rand(B, device=device) < 0.60
    if do_el.any():
        coarse = torch.randn(B, 3, 6, 6, 6, device=device) * 0.045
        disp = F.interpolate(coarse, size=(D, H, W), mode="trilinear", align_corners=True).permute(0, 2, 3, 4, 1)
        grid = grid + disp * do_el.view(B, 1, 1, 1, 1).float()

    us = (F.grid_sample(us, grid, mode="bilinear", padding_mode="zeros", align_corners=True) * 1.0).clamp(0.0, 1.0)
    fov = (F.grid_sample(fov, grid, mode="nearest", padding_mode="zeros", align_corners=True) > 0.5).float()
    us = (us * fov).clamp(0.0, 1.0)
    mri = F.grid_sample(mri, grid, mode="bilinear", padding_mode="zeros", align_corners=True).clamp(0.0, 1.0)
    vent = F.grid_sample(vent.unsqueeze(1).float(), grid, mode="nearest", padding_mode="zeros", align_corners=True).squeeze(1).long()
    anc = F.grid_sample(anc, grid, mode="nearest", padding_mode="zeros", align_corners=True)
    vols_w = _compute_in_box_vols(vent, vox)
    v3w_w = _compute_v3_width_mm(vent, vox)
    return us, fov, mri, vent, anc, vox, vols_w, v3w_w


def compute_bucket_kd_loss(
    out_s: dict[str, torch.Tensor],
    t_full_logits: torch.Tensor,
    t_vis_logits: torch.Tensor,
    t_log_vol_mean: torch.Tensor,
    t_log_vol_logvar: torch.Tensor,
    t_v3_width_mm: torch.Tensor,
    gt_vent: torch.Tensor,
    temp: float = 1.5,
    v3_boost: float = 1.4,
) -> torch.Tensor:
    """Bucket-style structure-weighted KL + multi-class Soft Teacher Dice + volume/V3-width KD."""
    T = float(temp)
    s_full = out_s["full_logits"].float()
    t_full = t_full_logits.float()

    # 1. Structure-weighted voxel KL divergence (upweights clinically critical V3 & ventricles!)
    t_probs_T = F.softmax(t_full / T, dim=1)
    log_ps_T = F.log_softmax(s_full / T, dim=1)
    kl_vox = F.kl_div(log_ps_T, t_probs_T, reduction="none").sum(dim=1)
    kd_w = torch.where(
        gt_vent == 3,
        3.5 * v3_boost,
        torch.where(gt_vent > 0, 2.0, 0.35),
    )
    l_kl = (kl_vox * kd_w).mean() * (T * T)

    # 2. Multi-class Soft Teacher Dice (T=1.0) on full_logits + vis_logits (proven > pure KL!)
    cw = torch.tensor([1.0, 1.0, 2.5 * v3_boost, 2.4], device=s_full.device, dtype=torch.float32)
    cw = cw / cw.sum()

    def _soft_dice(s_log: torch.Tensor, t_log: torch.Tensor) -> torch.Tensor:
        ps = F.softmax(s_log.float(), dim=1)[:, 1:5]
        pt = F.softmax(t_log.float(), dim=1)[:, 1:5]
        inter = (ps * pt).flatten(2).sum(dim=2)
        denom = ps.flatten(2).sum(dim=2) + pt.flatten(2).sum(dim=2) + 1.0
        sdice_cls = 1.0 - (2.0 * inter + 1.0) / denom
        return (sdice_cls * cw.unsqueeze(0)).sum(dim=1).mean()

    l_sdice_full = _soft_dice(s_full, t_full)
    l_sdice_vis = _soft_dice(out_s["vis_logits"], t_vis_logits)

    # Dedicated V3 soft Dice term (mirrors Bucket's dedicated M1 L/R soft Dice!)
    ps_v3 = F.softmax(s_full, dim=1)[:, 3]
    pt_v3 = F.softmax(t_full, dim=1)[:, 3]
    l_v3_sdice = (
        1.0 - (2.0 * (ps_v3 * pt_v3).flatten(1).sum(dim=1) + 1.0)
        / (ps_v3.flatten(1).sum(dim=1) + pt_v3.flatten(1).sum(dim=1) + 1.0)
    ).mean()

    # 3. Calibrated Teacher log-volume, uncertainty, and V3-width consistency
    l_tvol = F.smooth_l1_loss(out_s["log_vol_mean"].float(), t_log_vol_mean.float(), beta=0.1)
    l_tvar = 0.25 * F.smooth_l1_loss(out_s["log_vol_logvar"].float(), t_log_vol_logvar.float(), beta=0.25)
    l_tv3w = 0.20 * F.smooth_l1_loss(out_s["v3_width_mm"].float(), t_v3_width_mm.float(), beta=0.5)

    return 0.45 * l_kl + 0.65 * l_sdice_full + 0.25 * l_sdice_vis + 0.50 * l_v3_sdice + 0.40 * (l_tvol + l_tvar + l_tv3w)


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean Single-Teacher Clean->Noisy Distillation for Fast UltraOink3D Browser WASM.")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--teacher-ckpt", required=True, help="Path to ONE single frozen heavyweight UltraOink3D checkpoint")
    ap.add_argument("--teacher-grid", type=int, default=96, help="Native grid size of teacher data store")
    ap.add_argument("--student-grid", type=int, default=64, help="Fast browser student cubic grid size (e.g. 64)")
    # Data stores (teacher runs on teacher-grid stores; student trains & validates on student-grid!)
    ap.add_argument("--store-dir", required=True, help="Teacher-grid MRI store (train)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--val-store-dir", required=True, help="Student-grid MRI store (val)")
    ap.add_argument("--val-manifest", required=True)
    ap.add_argument("--real-us-dir", default="", help="Teacher-grid ReMIND train store")
    ap.add_argument("--real-us-manifest", default="")
    ap.add_argument("--val-real-us-dir", default="", help="Student-grid ReMIND val store")
    ap.add_argument("--val-real-us-manifest", default="")
    ap.add_argument("--fetal-2d-dir", default="", help="Student-grid Fetal 2D store")
    ap.add_argument("--fetal-2d-manifest", default="")
    ap.add_argument("--out-dir", required=True)
    # Student architecture (compact fast CPU-WASM!)
    ap.add_argument("--width-mult", type=float, default=0.75)
    ap.add_argument("--blocks", default="2,2,2,2")
    ap.add_argument("--bottleneck-layers", type=int, default=4)
    ap.add_argument("--fast-level0", action="store_true", help="Depthwise-separable Level-0 convs (cuts 3D MACs ~3x for fast CPU-WASM!)")
    ap.add_argument("--coord-free-local", action="store_true", help="v0.7: multi-scale local contrast stem (no box-center shortcut!)")
    ap.add_argument("--hybrid-local-coord", action="store_true", help="v0.8: 8ch hybrid [img, fov, lc5/11/21, drop(x,y,z)] + stochastic b_pos dropout")
    ap.add_argument("--dual-log-stem", action="store_true", help="v0.9: 9ch dual-window log-expanded stem for dark adult TCS")
    ap.add_argument("--clinical-low-cnr", action="store_true", help="v0.7: clinical low-CNR simulator")
    ap.add_argument("--real-aligned-only", action="store_true", help="v0.7: supervise real 3D US only on polarity-QC'd aligned scans")
    ap.add_argument("--w-full-seg", type=float, default=1.0)
    ap.add_argument("--w-vis-seg", type=float, default=0.35)
    ap.add_argument("--deep-supervision", action="store_true")
    ap.add_argument("--fourier-pos", action="store_true")
    # Distillation & optimization
    ap.add_argument("--optimizer", default="cautious_muon", choices=["muon", "cautious_muon", "adamw"])
    ap.add_argument("--lr", type=float, default=3.0e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--soft-w", type=float, default=0.52, help="Bucket-proven soft teacher blend weight (0.50-0.55)")
    ap.add_argument("--temp", type=float, default=1.5, help="KL distillation temperature")
    ap.add_argument("--v3-boost", type=float, default=1.4)
    ap.add_argument("--p-mri-only", type=float, default=0.12)
    ap.add_argument("--real-train-prob", type=float, default=0.24)
    ap.add_argument("--real-prob-end", type=float, default=0.12)
    ap.add_argument("--fetal-2d-prob", type=float, default=0.10)
    ap.add_argument("--fetal-2d-weight", type=float, default=0.65)
    ap.add_argument("--p-single-plane", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load ONE single frozen heavyweight teacher
    t_ck = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    t_cfg = UltraOinkConfig(**t_ck["model_cfg"])
    teacher = UltraOink3D(t_cfg).to(device).eval()
    teacher.load_state_dict(t_ck["state_dict"], strict=True)
    for p in teacher.parameters():
        p.requires_grad_(False)
    n_t_params = sum(p.numel() for p in teacher.parameters())

    # 2. Build compact browser CPU-WASM student
    blocks = tuple(int(x) for x in args.blocks.split(","))
    s_cfg = UltraOinkConfig(
        width_mult=args.width_mult,
        blocks_per_stage=(blocks[0], blocks[1], blocks[2], blocks[3]),
        bottleneck_layers=args.bottleneck_layers,
        use_mirror_fusion=False,
        use_bottleneck_attn=True,
        use_aux_anchors=True,
        use_deep_supervision=args.deep_supervision,
        use_fourier_pos=args.fourier_pos,
        fast_level0=args.fast_level0,
        coord_free_local=args.coord_free_local,
        hybrid_local_coord=args.hybrid_local_coord,
        dual_log_stem=args.dual_log_stem,
    )
    student = UltraOink3D(s_cfg).to(device)
    ema_student = copy.deepcopy(student).eval()
    n_s_params = student.count_parameters()

    print(
        f"[{args.run_name}] SINGLE-TEACHER BUCKET DISTILLATION: "
        f"Teacher ({n_t_params/1e6:.2f}M @ {args.teacher_grid}^3, step={t_ck.get('step')}) -> "
        f"Student ({n_s_params/1e6:.2f}M @ {args.student_grid}^3, ch={s_cfg.channels}, fast_level0={args.fast_level0}, "
        f"soft_w={args.soft_w}, T={args.temp}, v3_boost={args.v3_boost})"
    )

    # 3. Zero-leakage train & val datasets
    train_recs = load_split_manifest(Path(args.manifest), split="train")
    val_recs = load_split_manifest(Path(args.val_manifest), split="val")
    train_loader = DataLoader(
        CanonicalBrainDataset(Path(args.store_dir), train_recs, ram_cache=True),
        batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True,
    )
    val_loader = DataLoader(
        CanonicalBrainDataset(Path(args.val_store_dir), val_recs, ram_cache=True),
        batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True,
    )

    real_train_loader, real_train_iter = None, None
    if args.real_train_prob > 0.0 and args.real_us_dir and args.real_us_manifest:
        rt_all = load_split_manifest(Path(args.real_us_manifest), split="train")
        rt_recs = [r for r in rt_all if r.get("voxel_aligned", False)] if args.real_aligned_only else rt_all
        if len(rt_recs) >= args.batch_size:
            real_train_loader = DataLoader(
                RealPairedUSDataset(Path(args.real_us_dir), rt_recs),
                batch_size=args.batch_size, shuffle=True, drop_last=True,
            )
            real_train_iter = iter(real_train_loader)
            print(f"[{args.run_name}] Clean->Noisy real 3D US distillation: train={len(rt_recs)}/{len(rt_all)} (aligned_only={args.real_aligned_only})")

    fetal_train_loader, fetal_train_iter = None, None
    if args.fetal_2d_prob > 0.0 and args.fetal_2d_dir and args.fetal_2d_manifest:
        ft_recs = load_split_manifest(Path(args.fetal_2d_manifest), split="train")
        if len(ft_recs) >= args.batch_size:
            fetal_train_loader = DataLoader(
                RealFetal2DDataset(Path(args.fetal_2d_dir), ft_recs),
                batch_size=args.batch_size, shuffle=True, drop_last=True,
            )
            fetal_train_iter = iter(fetal_train_loader)
            print(f"[{args.run_name}] Real 2D fetal US distillation: train={len(ft_recs)} scans (val/locked_test excluded)")

    opts = build_mup_optimizers(
        student, lr=args.lr, weight_decay=args.weight_decay, optimizer_type=args.optimizer, width_mult=args.width_mult
    )

    meta = {
        "run_name": args.run_name,
        "teacher_ckpt": str(Path(args.teacher_ckpt).name),
        "teacher_params": n_t_params,
        "teacher_grid": args.teacher_grid,
        "student_grid": args.student_grid,
        "model_cfg": asdict(s_cfg),
        "channels": list(s_cfg.channels),
        "n_params": n_s_params,
        "train_args": vars(args),
        "n_train": len(train_recs),
        "n_val": len(val_recs),
    }
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    D_s = args.student_grid
    D_t = args.teacher_grid
    scale_ratio = float(D_t) / float(D_s)

    train_iter = iter(train_loader)
    history: list[dict[str, Any]] = []
    best_score = -1e9
    best_clinical_score = -1e9
    best_eval: dict[str, Any] = {}
    t_start = time.time()
    running_loss, running_n = 0.0, 0

    for step in range(1, args.steps + 1):
        lr_fac = _cosine_lr_factor(step - 1, args.warmup_steps, args.steps)
        for opt in opts:
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_fac

        prog = min(max(float(step - 1) / float(max(1, args.steps)), 0.0), 1.0)
        eff_real_prob = args.real_prob_end + 0.5 * (args.real_train_prob - args.real_prob_end) * (1.0 + math.cos(math.pi * prog))

        for opt in opts:
            opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        for _micro in range(args.grad_accum):
            u_mix = float(torch.rand(1).item())

            # Stream 1: Clean (96^3) -> Noisy (64^3) Real Paired 3D US + MRI Distillation
            if real_train_loader is not None and u_mix < eff_real_prob:
                try:
                    r_us, r_fov, r_mri, r_vent, r_anc, r_vox, r_vols, _r_v3w = next(real_train_iter)
                except StopIteration:
                    real_train_iter = iter(real_train_loader)
                    r_us, r_fov, r_mri, r_vent, r_anc, r_vox, r_vols, _r_v3w = next(real_train_iter)
                r_us = r_us.to(device, non_blocking=True)
                r_fov = r_fov.to(device, non_blocking=True)
                r_mri = r_mri.to(device, non_blocking=True)
                r_vent = r_vent.to(device, non_blocking=True)
                r_anc = r_anc.to(device, non_blocking=True)
                r_vox = r_vox.to(device, non_blocking=True)
                r_vols = r_vols.to(device, non_blocking=True)

                # Shared 3D geometric warp at teacher resolution -> CLEAN teacher input
                us_t, fov_t, mri_t, vent_t, anc_t, vox_t, vols_gt, v3w_gt = _geom_augment_real_pair_clean(
                    r_us, r_fov, r_mri, r_vent, r_anc, r_vox, r_vols
                )
                B_r = us_t.shape[0]
                mod_us = torch.ones(B_r, dtype=torch.long, device=device)
                mod_mri = torch.zeros(B_r, dtype=torch.long, device=device)

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    t_out = teacher(us_t, fov_t, vox_t, mod_us)
                    t_full_s = _resample_5d(t_out["full_logits"].float(), D_s, mode="trilinear")
                    t_vis_s = _resample_5d(t_out["vis_logits"].float(), D_s, mode="trilinear")
                    t_lm, t_lv, t_v3w = t_out["log_vol_mean"].float(), t_out["log_vol_logvar"].float(), t_out["v3_width_mm"].float()

                # Downsample to student grid & apply asymmetric student-only Clean->Noisy corruption!
                us_s_clean = _resample_5d(us_t, D_s, mode="trilinear")
                fov_s_clean = (_resample_5d(fov_t, D_s, mode="trilinear") > 0.5).float()
                us_s, fov_s = _add_student_us_noise_and_dropout(us_s_clean, fov_s_clean)
                mri_s = _resample_5d(mri_t, D_s, mode="trilinear")
                vent_s = _resample_5d(vent_t.unsqueeze(1).float(), D_s, mode="nearest").squeeze(1).long()
                anc_s = _resample_5d(anc_t, D_s, mode="nearest")
                vox_s = vox_t * scale_ratio

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    # Paired student MRI branch for BrainID latent anchor
                    ones_s = torch.ones_like(mri_s)
                    out_s_mri = student(mri_s, ones_s, vox_s, mod_mri)
                    l_mri_hard, _ = compute_ultraoink_loss(
                        out_s_mri, vent_s, ones_s, vols_gt, v3w_gt, anchors=anc_s, w_distill=0.0, v3_boost=args.v3_boost
                    )
                    out_s = student(us_s, fov_s, vox_s, mod_us)
                    l_hard, _ = compute_ultraoink_loss(
                        out_s, vent_s, fov_s, vols_gt, v3w_gt, anchors=anc_s,
                        mri_teacher_feat=out_s_mri["brainid_feat"].detach(), w_distill=0.60, v3_boost=args.v3_boost,
                    )
                    l_soft = compute_bucket_kd_loss(out_s, t_full_s, t_vis_s, t_lm, t_lv, t_v3w, vent_s, temp=args.temp, v3_boost=args.v3_boost)
                    loss = (1.0 - args.soft_w) * l_hard + args.soft_w * l_soft + 0.20 * l_mri_hard

                (loss / float(args.grad_accum)).backward()
                step_loss += float(loss.detach().item()) / float(args.grad_accum)
                continue

            # Stream 2: Real 2D Fetal US LV Supervision (+ Teacher soft 2D distillation!)
            if fetal_train_loader is not None and u_mix < (eff_real_prob + args.fetal_2d_prob):
                try:
                    f_img, f_br, f_lv, f_vox = next(fetal_train_iter)
                except StopIteration:
                    fetal_train_iter = iter(fetal_train_loader)
                    f_img, f_br, f_lv, f_vox = next(fetal_train_iter)
                f_img, f_br, f_lv, f_vox = (
                    f_img.to(device, non_blocking=True), f_br.to(device, non_blocking=True),
                    f_lv.to(device, non_blocking=True), f_vox.to(device, non_blocking=True),
                )
                f_vol, f_fov, f_br2d, f_lv2d, f_vox_w, f_z = _augment_and_embed_fetal_2d_batch(f_img, f_br, f_lv, f_vox)
                B_f = f_vol.shape[0]
                mod_us = torch.ones(B_f, dtype=torch.long, device=device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out_f = student(f_vol, f_fov, f_vox_w, mod_us)
                    loss_f, _ = compute_fetal_2d_lv_loss(out_f, f_br2d, f_lv2d, f_z)
                    loss = args.fetal_2d_weight * loss_f

                (loss / float(args.grad_accum)).backward()
                step_loss += float(loss.detach().item()) / float(args.grad_accum)
                continue

            # Stream 3 & 4: Clean (96^3) -> Noisy (64^3) Simulated Multi-Window US & Direct MRI Distillation
            try:
                mri, ac, vent, anc, vox, _vols, _v3w = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                mri, ac, vent, anc, vox, _vols, _v3w = next(train_iter)
            mri = mri.to(device, non_blocking=True)
            ac = ac.to(device, non_blocking=True)
            vent = vent.to(device, non_blocking=True)
            anc = anc.to(device, non_blocking=True)
            vox = vox.to(device, non_blocking=True)
            B = mri.shape[0]

            aug = apply_procedural_pathology_batch(
                mri, ac, vent, anc, vox,
                p_hydrocephalus=0.55, p_ivh_clot=0.25, p_cavity=0.30, max_rot_deg=24.0, max_shift_frac=0.14,
            )
            mri_clean = aug["mri"]
            vols_gt = aug["volumes_ml"]
            v3w_gt = aug["v3_width_mm"]
            vox_t = aug["voxel_mm"]
            vox_s = vox_t * scale_ratio

            vent_s = _resample_5d(aug["vent_seg"].unsqueeze(1).float(), D_s, mode="nearest").squeeze(1).long()
            anc_s = _resample_5d(aug["anchors"], D_s, mode="nearest")

            mri_only = float(torch.rand(1).item()) < args.p_mri_only
            mod_mri = torch.zeros(B, dtype=torch.long, device=device)
            mod_us = torch.ones(B, dtype=torch.long, device=device)

            if mri_only:
                ones_t = torch.ones_like(mri_clean)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    t_out = teacher(mri_clean, ones_t, vox_t, mod_mri)
                    t_full_s = _resample_5d(t_out["full_logits"].float(), D_s, mode="trilinear")
                    t_vis_s = _resample_5d(t_out["vis_logits"].float(), D_s, mode="trilinear")
                    t_lm, t_lv, t_v3w = t_out["log_vol_mean"].float(), t_out["log_vol_logvar"].float(), t_out["v3_width_mm"].float()

                mri_s = _resample_5d(mri_clean, D_s, mode="trilinear")
                if torch.rand(1).item() < 0.45:
                    g = torch.empty(B, 1, 1, 1, 1, device=device).uniform_(0.65, 1.65)
                    mri_s = mri_s.clamp(0.0, 1.0).pow(g)
                ones_s = torch.ones_like(mri_s)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out_s = student(mri_s, ones_s, vox_s, mod_mri)
                    l_hard, _ = compute_ultraoink_loss(
                        out_s, vent_s, ones_s, vols_gt, v3w_gt, anchors=anc_s, w_distill=0.0, v3_boost=args.v3_boost
                    )
                    l_soft = compute_bucket_kd_loss(out_s, t_full_s, t_vis_s, t_lm, t_lv, t_v3w, vent_s, temp=args.temp, v3_boost=args.v3_boost)
                    loss = (1.0 - args.soft_w) * l_hard + args.soft_w * l_soft
            else:
                sim = simulate_ultrasound_batch(
                    mri_clean, aug["acoustic_seg"], vox_t, p_sparse_sweep=0.25, p_single_plane=args.p_single_plane,
                    clinical_low_cnr=args.clinical_low_cnr,
                )
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    # Teacher sees clean 96^3 simulated US AND we also get student MRI BrainID anchor!
                    t_out = teacher(sim["us_vol"], sim["fov_mask"], vox_t, mod_us)
                    t_full_s = _resample_5d(t_out["full_logits"].float(), D_s, mode="trilinear")
                    t_vis_s = _resample_5d(t_out["vis_logits"].float(), D_s, mode="trilinear")
                    t_lm, t_lv, t_v3w = t_out["log_vol_mean"].float(), t_out["log_vol_logvar"].float(), t_out["v3_width_mm"].float()

                us_s = _resample_5d(sim["us_vol"], D_s, mode="trilinear")
                fov_s = (_resample_5d(sim["fov_mask"], D_s, mode="trilinear") > 0.5).float()
                vis_s = _resample_5d(sim["vis_mask"], D_s, mode="trilinear")
                # Light extra student-side contrast perturbation for clean->noisy robustness
                if torch.rand(1).item() < 0.40:
                    g = torch.empty(B, 1, 1, 1, 1, device=device).uniform_(0.80, 1.25)
                    us_s = (us_s.clamp(0.0, 1.0).pow(g) * fov_s).clamp(0.0, 1.0)
                mri_s = _resample_5d(mri_clean, D_s, mode="trilinear")
                ones_s = torch.ones_like(mri_s)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out_s_mri = student(mri_s, ones_s, vox_s, mod_mri)
                    l_mri, _ = compute_ultraoink_loss(
                        out_s_mri, vent_s, ones_s, vols_gt, v3w_gt, anchors=anc_s, w_distill=0.0, v3_boost=args.v3_boost
                    )
                    out_s = student(us_s, fov_s, vox_s, mod_us)
                    l_hard, _ = compute_ultraoink_loss(
                        out_s, vent_s, vis_s, vols_gt, v3w_gt, anchors=anc_s,
                        mri_teacher_feat=out_s_mri["brainid_feat"].detach(),
                        w_full_seg=args.w_full_seg, w_vis_seg=args.w_vis_seg,
                        w_distill=0.60, v3_boost=args.v3_boost,
                    )
                    l_soft = compute_bucket_kd_loss(out_s, t_full_s, t_vis_s, t_lm, t_lv, t_v3w, vent_s, temp=args.temp, v3_boost=args.v3_boost)
                    loss = (1.0 - args.soft_w) * l_hard + args.soft_w * l_soft + 0.25 * l_mri

            (loss / float(args.grad_accum)).backward()
            step_loss += float(loss.detach().item()) / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
        for opt in opts:
            opt.step()

        eff_decay = min(args.ema_decay, (1.0 + step) / (10.0 + step))
        _update_ema(ema_student, student, eff_decay)

        running_loss += step_loss
        running_n += 1
        if step % 100 == 0 or step == 1:
            print(f"step {step:5d}/{args.steps} | {time.time()-t_start:6.1f}s | lr_f={lr_fac:.3f} | loss={running_loss/max(running_n,1):.4f}")
            running_loss, running_n = 0.0, 0

        if step % args.eval_every == 0 or step == args.steps:
            eval_model = ema_student if step >= 300 else student
            ev = evaluate_validation(eval_model, val_loader, device)
            if args.val_real_us_dir and args.val_real_us_manifest:
                ev["real_us_val"] = evaluate_real_paired_us(
                    eval_model, Path(args.val_real_us_dir), Path(args.val_real_us_manifest), split="val", device=device
                )
            if args.fetal_2d_dir and args.fetal_2d_manifest:
                ev["fetal_2d_val"] = evaluate_fetal_2d_val(
                    eval_model, Path(args.fetal_2d_dir), Path(args.fetal_2d_manifest), split="val", device=device
                )
            ev["step"] = step
            ev["used_ema"] = eval_model is ema_student
            ev["elapsed_s"] = round(time.time() - t_start, 2)
            history.append(ev)

            us_d = ev["us_sim_val"]["dice"]["mean4"]
            us_v3 = ev["us_sim_val"]["dice"]["v3"]
            us_v4 = ev["us_sim_val"]["dice"]["v4"]
            us_mae = ev["us_sim_val"]["volumes"]["total"]["mae_ml"]
            us_r = ev["us_sim_val"]["volumes"]["total"]["pearson_r"]
            us_v3_r = ev["us_sim_val"]["volumes"]["v3"]["pearson_r"]
            mri_d = ev["mri_val"]["dice"]["mean4"]
            mri_mae = ev["mri_val"]["volumes"]["total"]["mae_ml"]
            us_nll = ev["us_sim_val"]["volumes"]["total"].get("log_nll", 0.0)
            score = us_d + 0.5 * us_v3 + 0.35 * us_r + 0.25 * us_v3_r - 0.10 * us_nll

            rstr = ""
            clin_score = score
            has_clin = False
            if "real_us_val" in ev and ev["real_us_val"].get("n_scans", 0) > 0:
                has_clin = True
                rv = ev["real_us_val"]["volumes"]["total"]
                rv3 = ev["real_us_val"]["volumes"]["v3"]
                rd = ev["real_us_val"].get("vis_fov_dice", {}).get("fg", 0.0)
                rd = 0.0 if (rd is None or math.isnan(float(rd))) else float(rd)
                rstr += f" | REAL-US val: inFovFG={rd:.3f} tot_r={rv['pearson_r']:.3f} MAE={rv['mae_ml']:.1f}mL v3_r={rv3['pearson_r']:.3f}"
                real_sub = rd + 0.50 * rv["pearson_r"] + 0.35 * rv3["pearson_r"] - 0.025 * min(rv["mae_ml"], 40.0)
                clin_score = 0.45 * score + 0.55 * real_sub
            if "fetal_2d_val" in ev and ev["fetal_2d_val"].get("n_scans", 0) > 0:
                has_clin = True
                fv = ev["fetal_2d_val"]
                rstr += f" | FETAL-2D val: LV_D={fv['lv_dice']:.3f} r={fv['area_vol_r']:+.2f}"
                clin_score = clin_score + 0.30 * fv["lv_dice"]

            print(
                f"=== VAL step {step} | MRI: D4={mri_d:.4f} MAE={mri_mae:.2f}mL | "
                f"US-Sim: D4={us_d:.4f} V3={us_v3:.3f} V4={us_v4:.3f} MAE={us_mae:.2f}mL{rstr} ==="
            )

            if score > best_score:
                best_score = score
                best_eval = ev
                torch.save(
                    {"step": step, "best_score": best_score, "model_cfg": asdict(s_cfg), "state_dict": eval_model.state_dict(), "val_metrics": ev},
                    out_dir / "best.pt",
                )
            if has_clin and clin_score > best_clinical_score:
                best_clinical_score = clin_score
                torch.save(
                    {"step": step, "best_clinical_score": best_clinical_score, "model_cfg": asdict(s_cfg), "state_dict": eval_model.state_dict(), "val_metrics": ev},
                    out_dir / "best_clinical.pt",
                )
            (out_dir / "metrics.json").write_text(
                json.dumps({"meta": meta, "best_score": best_score, "best_eval": best_eval, "history": history}, indent=2),
                encoding="utf-8",
            )

    print(f"[{args.run_name}] Distillation complete in {(time.time() - t_start)/60:.1f} min. Best val score={best_score:.4f}")


if __name__ == "__main__":
    main()
