#!/usr/bin/env python3
"""Rigidly register & polarity-QC paired intra-op 3D US -> pre-op MRI (ReMIND2Reg).

Solves the surgical brain-shift / registration offset bug discovered during our v0.6 audit:
  - Optimizes a 6-DOF 3D rigid transform (rotation + translation, bounded <= 18 mm / <= 12 deg)
    aligning US onto MRI using Normalized Gradient Field (NGF) + CSF-anechoic contrast inside
    the ultrasound frustum.
  - Enforces a strict physical CSF Polarity QC gate:
      `voxel_aligned = (median(us[brain & fov]) - median(us[vent & fov]) > 0.03) and (vent_fov_frac >= 0.08)`
  - Scans that fail polarity/alignment QC (e.g. post-resection collapsed/blood-filled ventricles)
    keep `voxel_aligned = False` so training NEVER poisons pixel-level segmentation loss on them
    (while still allowing them as unlabeled real-US volumes for self-supervised US-JEPA!).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _grad_3d(x: torch.Tensor) -> torch.Tensor:
    """Normalized 3D spatial gradient field [B, 3, D, H, W] for modality-invariant NGF registration."""
    gx = F.pad(x[:, :, 1:, :, :] - x[:, :, :-1, :, :], (0, 0, 0, 0, 0, 1))
    gy = F.pad(x[:, :, :, 1:, :] - x[:, :, :, :-1, :], (0, 0, 0, 1, 0, 0))
    gz = F.pad(x[:, :, :, :, 1:] - x[:, :, :, :, :-1], (0, 1, 0, 0, 0, 0))
    g = torch.cat([gx, gy, gz], dim=1)
    norm = torch.sqrt((g * g).sum(dim=1, keepdim=True) + 0.02 ** 2)
    return g / norm


def _build_rigid_theta(rot_rad: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    """Build [1, 3, 4] affine_grid matrix from 3 Euler angles + 3 normalized translations."""
    rx, ry, rz = rot_rad[0], rot_rad[1], rot_rad[2]
    cx, sx = torch.cos(rx), torch.sin(rx)
    cy, sy = torch.cos(ry), torch.sin(ry)
    cz, sz = torch.cos(rz), torch.sin(rz)
    zero = torch.zeros_like(rx)
    one = torch.ones_like(rx)
    Rx = torch.stack([torch.stack([one, zero, zero]), torch.stack([zero, cx, -sx]), torch.stack([zero, sx, cx])])
    Ry = torch.stack([torch.stack([cy, zero, sy]), torch.stack([zero, one, zero]), torch.stack([-sy, zero, cy])])
    Rz = torch.stack([torch.stack([cz, -sz, zero]), torch.stack([sz, cz, zero]), torch.stack([zero, zero, one])])
    R = Rz @ Ry @ Rx
    return torch.cat([R, trans.view(3, 1)], dim=1).unsqueeze(0)


def _csf_contrast(us: np.ndarray, vent: np.ndarray, fov: np.ndarray) -> tuple[float, float]:
    vm = vent > 0
    fm = fov > 0.5
    vfov = float(np.count_nonzero(vm & fm)) / max(int(np.count_nonzero(vm)), 1)
    in_v = vm & fm
    in_b = (~vm) & fm
    if int(in_v.sum()) < 20 or int(in_b.sum()) < 50:
        return float("nan"), vfov
    return float(np.median(us[in_b]) - np.median(us[in_v])), vfov


def register_one(
    us_np: np.ndarray,
    fov_np: np.ndarray,
    mri_np: np.ndarray,
    vent_np: np.ndarray,
    device: torch.device,
    vox_mm: float,
    steps: int = 80,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Optimize rigid 6-DOF warp of US -> MRI space using coarse-to-fine NGF + anechoic CSF alignment."""
    D = us_np.shape[0]
    us_t = torch.from_numpy(us_np.astype(np.float32))[None, None].to(device)
    fov_t = torch.from_numpy((fov_np > 0.5).astype(np.float32))[None, None].to(device)
    mri_t = torch.from_numpy(mri_np.astype(np.float32))[None, None].to(device)
    vent_t = torch.from_numpy((vent_np > 0).astype(np.float32))[None, None].to(device)

    # Downsample to 48^3 for smooth, fast, local-minima-resistant rigid optimization
    us_lo = F.interpolate(us_t, size=(48, 48, 48), mode="trilinear", align_corners=False)
    fov_lo = F.interpolate(fov_t, size=(48, 48, 48), mode="trilinear", align_corners=False)
    mri_lo = F.interpolate(mri_t, size=(48, 48, 48), mode="trilinear", align_corners=False)
    vent_lo = F.interpolate(vent_t, size=(48, 48, 48), mode="trilinear", align_corners=False)
    g_mri = _grad_3d(mri_lo).detach()

    max_trans = min(0.22, (16.0 / max(D * vox_mm * 0.5, 1.0)))  # <= 16 mm shift
    max_rot = math.radians(12.0)

    rot_raw = torch.zeros(3, device=device, requires_grad=True)
    trans_raw = torch.zeros(3, device=device, requires_grad=True)
    opt = torch.optim.Adam([rot_raw, trans_raw], lr=0.04)

    for _ in range(steps):
        opt.zero_grad()
        rot = max_rot * torch.tanh(rot_raw)
        trans = max_trans * torch.tanh(trans_raw)
        theta = _build_rigid_theta(rot, trans)
        grid = F.affine_grid(theta, us_lo.shape, align_corners=False)
        us_w = F.grid_sample(us_lo, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        fov_w = F.grid_sample(fov_lo, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        w = (fov_w > 0.6).float()
        w_sum = w.sum().clamp(min=1.0)

        # 1. Modality-invariant Normalized Gradient Field alignment (squared cosine of 3D gradients)
        g_us = _grad_3d(us_w)
        ngf_cos = (g_us * g_mri).sum(dim=1, keepdim=True)
        loss_ngf = 1.0 - ((ngf_cos * ngf_cos) * w).sum() / w_sum

        # 2. Physical CSF anechoic pull: dark US voxels inside FOV should align with MRI ventricles
        in_v = w * vent_lo
        in_b = w * (1.0 - vent_lo)
        if float(in_v.sum().item()) > 12.0:
            mean_v = (us_w * in_v).sum() / in_v.sum().clamp(min=1.0)
            mean_b = (us_w * in_b).sum() / in_b.sum().clamp(min=1.0)
            loss_csf = (mean_v - mean_b)  # encourage mean_v < mean_b
        else:
            loss_csf = us_w.new_zeros(())

        # Mild regularization toward identity so we don't drift on featureless scans
        loss_reg = 0.05 * (rot_raw.pow(2).mean() + trans_raw.pow(2).mean())
        loss = loss_ngf + 0.65 * loss_csf + loss_reg
        loss.backward()
        opt.step()

    with torch.no_grad():
        rot = max_rot * torch.tanh(rot_raw)
        trans = max_trans * torch.tanh(trans_raw)
        theta = _build_rigid_theta(rot, trans)
        grid = F.affine_grid(theta, us_t.shape, align_corners=False)
        us_reg = F.grid_sample(us_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0].cpu().numpy()
        fov_reg = (F.grid_sample(fov_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0] > 0.5).float().cpu().numpy()
        shift_mm = float(trans.norm().item() * (D * vox_mm * 0.5))
        rot_deg = float(math.degrees(rot.norm().item()))
    return us_reg, fov_reg, shift_mm, rot_deg


def main() -> None:
    ap = argparse.ArgumentParser(description="Rigidly register & polarity-QC ReMIND2Reg US->MRI store.")
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--in-manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--min-csf-contrast", type=float, default=0.03)
    ap.add_argument("--min-vent-fov", type=float, default=0.08)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    manifest = json.loads(Path(args.in_manifest).read_text(encoding="utf-8"))
    recs = manifest["records"]

    improved = 0
    aligned_cnt = 0
    new_recs = []

    for r in recs:
        z = dict(np.load(in_dir / r["npz_rel"]))
        us0 = z["us"].astype(np.float32)
        fov0 = z["fov_mask"].astype(np.float32)
        mri = z["mri"].astype(np.float32)
        vent = z["vent_seg"]
        vox_mm = float(z["voxel_mm"])

        c_before, vfov_before = _csf_contrast(us0, vent, fov0)
        us_reg, fov_reg, shift_mm, rot_deg = register_one(us0, fov0, mri, vent, device, vox_mm, steps=args.steps)
        c_after, vfov_after = _csf_contrast(us_reg, vent, fov_reg)

        # Accept rigid registration ONLY if it genuinely improves (or maintains) CSF contrast without losing FOV
        use_reg = (
            (not np.isnan(c_after))
            and (np.isnan(c_before) or c_after > c_before + 0.005)
            and (vfov_after >= 0.75 * vfov_before)
        )
        if use_reg:
            us_fin, fov_fin, c_fin, vfov_fin = us_reg, fov_reg, c_after, vfov_after
            improved += 1
        else:
            us_fin, fov_fin, c_fin, vfov_fin = us0, fov0, c_before, vfov_before

        voxel_aligned = bool(
            (not np.isnan(c_fin)) and (c_fin >= args.min_csf_contrast) and (vfov_fin >= args.min_vent_fov)
        )
        if voxel_aligned:
            aligned_cnt += 1

        out_npz = out_dir / r["npz_rel"]
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        z["us"] = us_fin.astype(np.float16)
        z["fov_mask"] = fov_fin.astype(np.float16)
        np.savez_compressed(out_npz, **z)

        r2 = dict(r)
        r2["vent_fov_frac"] = round(float(vfov_fin), 4)
        r2["csf_contrast_before"] = None if np.isnan(c_before) else round(c_before, 4)
        r2["csf_contrast"] = None if np.isnan(c_fin) else round(c_fin, 4)
        r2["reg_applied"] = bool(use_reg)
        r2["reg_shift_mm"] = round(shift_mm, 2) if use_reg else 0.0
        r2["reg_rot_deg"] = round(rot_deg, 2) if use_reg else 0.0
        r2["voxel_aligned"] = voxel_aligned
        new_recs.append(r2)

    out_man = dict(manifest)
    out_man["records"] = new_recs
    out_man["qc_summary"] = {
        "n_total": len(new_recs),
        "n_reg_improved": improved,
        "n_voxel_aligned": aligned_cnt,
        "min_csf_contrast": args.min_csf_contrast,
        "min_vent_fov": args.min_vent_fov,
    }
    out_mpath = out_dir / Path(args.in_manifest).name
    out_mpath.write_text(json.dumps(out_man, indent=2), encoding="utf-8")
    print(
        f"ReMIND QC complete ({len(new_recs)} scans): reg_improved={improved}, "
        f"voxel_aligned={aligned_cnt}/{len(new_recs)} ({100.0*aligned_cnt/max(len(new_recs),1):.1f}%) -> {out_mpath}"
    )


if __name__ == "__main__":
    main()
