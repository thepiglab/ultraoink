#!/usr/bin/env python3
"""Unified single-model training & zero-leakage validation engine for UltraOink3D.

Trains one single UltraOink3D model across:
  - Real 3D brain MRI volumes (modality_id=0, full FOV -> MRI-grade individual ventricle volumetry)
  - On-the-fly GPU physics-simulated multi-window 3D/sweep ultrasound (modality_id=1) paired
    with exact post-warp MRI ground-truth masks, volumes (mL), 3rd-ventricle widths (mm),
    optional arbitrary local probe-FOV cropping (mimicking clinical 110-160mm 3D US crops),
    synthetic surgical resection cavities / IVH clots, and BrainID cross-modal MRI->US
    feature distillation.

Strict Zero-Leakage Protocol:
  - Training reads strictly `split == 'train'`.
  - Validation & checkpoint selection read strictly `split == 'val'` (synthetic multi-window US + MRI)
    and optional real paired `remind_val` (zero-shot real 3D ultrasound -> MRI volume benchmark).
  - `locked_test` is NEVER loaded during training.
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
from torch.utils.data import DataLoader, Dataset

from ultraoink.data.pathology import apply_local_fov_crop_batch, apply_procedural_pathology_batch
from ultraoink.data.splits import load_split_manifest
from ultraoink.eval.metrics import (
    compute_dice_per_class,
    compute_honest_infov_dice,
    summarize_volume_predictions,
)
from ultraoink.losses.composite import (
    compute_fetal_2d_lv_loss,
    compute_ultraoink_loss,
    compute_us_jepa_loss,
)
from ultraoink.models.ultraoink3d import UltraOink3D, UltraOinkConfig
from ultraoink.optim.muon import build_mup_optimizers
from ultraoink.simulator.physics import WINDOW_NAMES, simulate_ultrasound_batch


class CanonicalBrainDataset(Dataset):
    """Loads pre-canonicalized 3D brain `.npz` volumes with optional in-RAM caching."""

    def __init__(self, store_dir: Path, records: list[dict[str, Any]], ram_cache: bool = True) -> None:
        self.store_dir = store_dir
        self.records = records
        self.ram_cache = ram_cache
        self._cache: dict[int, tuple[np.ndarray, ...]] = {}
        if ram_cache:
            for i in range(len(records)):
                self._cache[i] = self._read_disk(i)

    def _read_disk(self, idx: int) -> tuple[np.ndarray, ...]:
        z = np.load(self.store_dir / self.records[idx]["npz_rel"])
        return (
            z["mri"].astype(np.float16),
            z["acoustic_seg"].astype(np.uint8),
            z["vent_seg"].astype(np.uint8),
            z["anchors"].astype(np.uint8),
            np.float32(z["voxel_mm"]),
            z["volumes_ml"].astype(np.float32),
            np.float32(z["v3_width_mm"]),
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        mri, ac, vent, anc, vox, vols, v3w = self._cache[idx] if self.ram_cache else self._read_disk(idx)
        return (
            torch.from_numpy(mri.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(ac.astype(np.int64)),
            torch.from_numpy(vent.astype(np.int64)),
            torch.from_numpy(anc.astype(np.float32)),
            torch.tensor(float(vox), dtype=torch.float32),
            torch.from_numpy(vols.astype(np.float32)),
            torch.tensor(float(v3w), dtype=torch.float32),
        )


class RealPairedUSDataset(Dataset):
    """Loads strictly `split == 'train'` real paired 3D US + MRI volumes for mixed-domain adaptation."""

    def __init__(self, real_dir: Path, records: list[dict[str, Any]]) -> None:
        self.items = []
        for r in records:
            z = np.load(real_dir / r["npz_rel"])
            self.items.append(
                (
                    z["us"].astype(np.float16),
                    z["fov_mask"].astype(np.float16),
                    z["mri"].astype(np.float16),
                    z["vent_seg"].astype(np.uint8),
                    z["anchors"].astype(np.uint8),
                    np.float32(z["voxel_mm"]),
                    z["volumes_ml"].astype(np.float32),
                    np.float32(z["v3_width_mm"]),
                )
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        us, fov, mri, vent, anc, vox, vols, v3w = self.items[idx]
        return (
            torch.from_numpy(us.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(fov.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(mri.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(vent.astype(np.int64)),
            torch.from_numpy(anc.astype(np.float32)),
            torch.tensor(float(vox), dtype=torch.float32),
            torch.from_numpy(vols.astype(np.float32)),
            torch.tensor(float(v3w), dtype=torch.float32),
        )


class CTSkullBrainDataset(Dataset):
    """Loads Brain CT + real patient skull-HU `.npz` volumes (`ct_store_*`) for unified
    MRI/CT/US foundation training and real-temporal-bone Transcranial US physics simulation."""

    def __init__(self, store_dir: Path, records: list[dict[str, Any]], ram_cache: bool = True) -> None:
        self.store_dir = store_dir
        self.records = records
        self.ram_cache = ram_cache
        self._cache: dict[int, tuple[np.ndarray, ...]] = {}
        if ram_cache:
            for i in range(len(records)):
                self._cache[i] = self._read_disk(i)

    def _read_disk(self, idx: int) -> tuple[np.ndarray, ...]:
        z = np.load(self.store_dir / self.records[idx]["npz_rel"])
        return (
            z["ct"].astype(np.float16),
            z["skull_hu"].astype(np.float16),
            z["acoustic_seg"].astype(np.uint8),
            z["vent_seg"].astype(np.uint8),
            z["anchors"].astype(np.uint8),
            np.float32(z["voxel_mm"]),
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        ct, skull, ac, vent, anc, vox = self._cache[idx] if self.ram_cache else self._read_disk(idx)
        return (
            torch.from_numpy(ct.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(skull.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(ac.astype(np.int64)),
            torch.from_numpy(vent.astype(np.int64)),
            torch.from_numpy(anc.astype(np.float32)),
            torch.tensor(float(vox), dtype=torch.float32),
        )


class UnlabeledRealUSDataset(Dataset):
    """Loads unlabeled real 3D ultrasound volumes (e.g., all train ReMIND + neonatal 3D US)
    for self-supervised US-JEPA (SALT) latent-prediction training without misaligned masks."""

    def __init__(self, items: list[tuple[np.ndarray, np.ndarray, np.float32]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        us, fov, vox = self.items[idx]
        return (
            torch.from_numpy(us.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(fov.astype(np.float32)).unsqueeze(0),
            torch.tensor(float(vox), dtype=torch.float32),
        )


@torch.no_grad()
def _mask_and_perturb_real_us(us: torch.Tensor, fov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Asymmetric US-JEPA student corruption: masks 25-45% of active real US cone + adds
    multiplicative gain bias, gamma jitter, and speckle/haze perturbation."""
    device = us.device
    B, _, D, H, W = us.shape
    us_s = us.clone()
    fov_s = fov.clone()

    # Smooth 3D gain/TGC bias + contrast gamma + light haze
    bc = torch.randn(B, 1, 5, 5, 5, device=device) * 0.30
    bias = torch.exp(F.interpolate(bc, size=(D, H, W), mode="trilinear", align_corners=True))
    gamma = torch.empty(B, 1, 1, 1, 1, device=device).uniform_(0.70, 1.35)
    us_s = (us_s * bias).clamp(0.0, 1.0).pow(gamma)
    speck = 1.0 + torch.randn_like(us_s) * 0.08
    us_s = (us_s * speck).clamp(0.0, 1.0)

    # Half-space + random 3D block masking of 25-45% of active US cone for true 3D US-JEPA!
    gd = torch.linspace(-1.0, 1.0, D, device=device)
    zz, yy, xx = torch.meshgrid(gd, gd, gd, indexing="ij")
    coords = torch.stack([xx, yy, zz], dim=-1)
    for b in range(B):
        active = fov_s[b, 0] > 0.5
        if int(active.sum().item()) > 256:
            nv = torch.randn(3, device=device)
            nv = nv / nv.norm().clamp(min=1e-6)
            proj = (coords * nv.view(1, 1, 1, 3)).sum(dim=-1)
            vals = proj[active]
            if vals.numel() > 40000:
                vals = vals[::4]
            q = float(torch.empty(1, device=device).uniform_(0.22, 0.45).item())
            thr = torch.quantile(vals, q)
            fov_s[b, 0] = fov_s[b, 0] * (proj >= thr).float()
    us_s = (us_s * fov_s).clamp(0.0, 1.0)
    return us_s, fov_s


class RealFetal2DDataset(Dataset):
    """Loads strictly `split == 'train'` patient-disjoint real 2D fetal trans-ventricular US planes."""

    def __init__(self, fetal_dir: Path, records: list[dict[str, Any]]) -> None:
        self.items = []
        for r in records:
            z = np.load(fetal_dir / r["npz_rel"])
            self.items.append(
                (
                    z["img"].astype(np.float16),
                    z["brain_mask"].astype(np.uint8),
                    z["lv_mask"].astype(np.uint8),
                    np.float32(z["voxel_mm"]),
                )
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        img, br, lv, vox = self.items[idx]
        return (
            torch.from_numpy(img.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(br.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(lv.astype(np.float32)).unsqueeze(0),
            torch.tensor(float(vox), dtype=torch.float32),
        )


@torch.no_grad()
def _compute_v3_width_mm(vent_seg: torch.Tensor, voxel_mm: torch.Tensor) -> torch.Tensor:
    """Exact 95th-percentile 3rd-ventricle L-R transverse width (mm) along RAS dim 0."""
    B, D = vent_seg.shape[0], vent_seg.shape[1]
    device = vent_seg.device
    v3_width_mm = torch.zeros(B, device=device, dtype=torch.float32)
    d_idx = torch.arange(D, device=device, dtype=torch.float32).view(D, 1, 1)
    for b in range(B):
        v3m = vent_seg[b] == 3
        if v3m.any():
            has_col = v3m.any(dim=0)
            hi = torch.where(v3m, d_idx, torch.full_like(d_idx, -1.0)).amax(dim=0)
            lo = torch.where(v3m, d_idx, torch.full_like(d_idx, float(D + 1))).amin(dim=0)
            spans = (hi[has_col] - lo[has_col] + 1.0) * voxel_mm[b]
            v3_width_mm[b] = torch.quantile(spans, 0.95) if spans.numel() > 1 else spans.max()
    return v3_width_mm


@torch.no_grad()
def _augment_and_embed_fetal_2d_batch(
    img: torch.Tensor,
    brain: torch.Tensor,
    lv: torch.Tensor,
    vox: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Augment 2D fetal trans-ventricular planes and embed as thin 3-voxel axial slabs in 3D."""
    device = img.device
    B, _, D, H = img.shape
    # Random 2D H/V flips
    for b in range(B):
        if float(torch.rand(1, device=device).item()) < 0.5:
            img[b] = torch.flip(img[b], dims=[1])
            brain[b] = torch.flip(brain[b], dims=[1])
            lv[b] = torch.flip(lv[b], dims=[1])
        if float(torch.rand(1, device=device).item()) < 0.5:
            img[b] = torch.flip(img[b], dims=[2])
            brain[b] = torch.flip(brain[b], dims=[2])
            lv[b] = torch.flip(lv[b], dims=[2])

    # 2D affine rotation (±25 deg), zoom (0.88-1.14), shift (±12%)
    ang = (torch.rand(B, device=device) * 2.0 - 1.0) * (25.0 * math.pi / 180.0)
    zoom = 0.88 + 0.26 * torch.rand(B, device=device)
    tx = (torch.rand(B, device=device) * 2.0 - 1.0) * 0.12
    ty = (torch.rand(B, device=device) * 2.0 - 1.0) * 0.12
    ca, sa = torch.cos(ang) * zoom, torch.sin(ang) * zoom
    theta = torch.zeros(B, 2, 3, device=device)
    theta[:, 0, 0] = ca
    theta[:, 0, 1] = -sa
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sa
    theta[:, 1, 1] = ca
    theta[:, 1, 2] = ty
    grid2d = F.affine_grid(theta, size=(B, 1, D, H), align_corners=True)

    img_w = F.grid_sample(img, grid2d, mode="bilinear", padding_mode="zeros", align_corners=True)
    br_w = (F.grid_sample(brain, grid2d, mode="nearest", padding_mode="zeros", align_corners=True) > 0.5).float()
    lv_w = (F.grid_sample(lv, grid2d, mode="nearest", padding_mode="zeros", align_corners=True) > 0.5).float() * br_w
    vox_w = vox * zoom

    # Smooth 2D multiplicative gain bias + gamma
    bias2d = torch.exp(F.interpolate(torch.randn(B, 1, 5, 5, device=device) * 0.25, size=(D, H), mode="bilinear", align_corners=True))
    gamma = torch.empty(B, 1, 1, 1, device=device).uniform_(0.75, 1.30)
    img_w = ((img_w.clamp(0.0, 1.0).pow(gamma) * bias2d) * br_w).clamp(0.0, 1.0)

    # Embed as 3-voxel thin axial slab at randomized central slice_z in [D//2 - 6, D//2 + 6]
    vol = torch.zeros(B, 1, D, H, D, device=device, dtype=torch.float32)
    fov = torch.zeros(B, 1, D, H, D, device=device, dtype=torch.float32)
    margin = max(2, min(6, D // 16))
    slice_z = torch.randint(D // 2 - margin, D // 2 + margin + 1, (B,), device=device)
    for b in range(B):
        cz = int(slice_z[b].item())
        for dz in (-1, 0, 1):
            vol[b, 0, :, :, cz + dz] = img_w[b, 0]
            fov[b, 0, :, :, cz + dz] = br_w[b, 0]

    return vol, fov, br_w[:, 0], lv_w[:, 0], vox_w, slice_z


@torch.no_grad()
def _augment_real_us_batch(
    us: torch.Tensor,
    fov: torch.Tensor,
    mri: torch.Tensor,
    vent: torch.Tensor,
    anc: torch.Tensor,
    vox: torch.Tensor,
    vols: torch.Tensor,
    v3w: torch.Tensor,
    heavy_aug: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Exact physical 3D augmentation (L/R chirality flip, rotation, translation, zoom, elastic warp,
    gain bias, speckle/haze, partial-cone dropout) for paired real 3D US + MRI."""
    device = us.device
    B, _, D, H, W = us.shape
    us, fov, mri, vent, anc, vox, vols, v3w = (
        us.clone(), fov.clone(), mri.clone(), vent.clone(), anc.clone(), vox.clone(), vols.clone(), v3w.clone()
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
    gh = torch.linspace(-1.0, 1.0, H, device=device)
    gw = torch.linspace(-1.0, 1.0, W, device=device)
    zz, yy, xx = torch.meshgrid(gd, gh, gw, indexing="ij")
    base = torch.stack([xx, yy, zz], dim=-1).unsqueeze(0).expand(B, -1, -1, -1, -1)

    max_deg = 24.0 if heavy_aug else 20.0
    ang = (torch.rand(B, 3, device=device) * 2.0 - 1.0) * (max_deg * math.pi / 180.0)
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
    zoom = (0.88 + 0.26 * torch.rand(B, device=device)) if heavy_aug else (0.92 + 0.16 * torch.rand(B, device=device))
    vox = vox * zoom
    R = R * zoom.view(B, 1, 1)
    max_shift = 0.14 if heavy_aug else 0.12
    shift = (torch.rand(B, 3, device=device) * 2.0 - 1.0) * max_shift
    grid = torch.einsum("bdhwi,bji->bdhwj", base, R) + shift.view(B, 1, 1, 1, 3)

    if heavy_aug:
        # Smooth low-frequency 3D elastic deformation applied identically to US, FOV, MRI, vent, anchors
        do_el = torch.rand(B, device=device) < 0.60
        if do_el.any():
            coarse = torch.randn(B, 3, 6, 6, 6, device=device) * 0.045
            disp = F.interpolate(coarse, size=(D, H, W), mode="trilinear", align_corners=True).permute(0, 2, 3, 4, 1)
            grid = grid + disp * do_el.view(B, 1, 1, 1, 1).float()

    us = F.grid_sample(us, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    fov = (F.grid_sample(fov, grid, mode="nearest", padding_mode="zeros", align_corners=True) > 0.5).float()
    mri = F.grid_sample(mri, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    vent = F.grid_sample(vent.unsqueeze(1).float(), grid, mode="nearest", padding_mode="zeros", align_corners=True).squeeze(1).long()
    anc = F.grid_sample(anc, grid, mode="nearest", padding_mode="zeros", align_corners=True)

    # Intensity, 3D gain/TGC bias, speckle/haze, and partial-cone FOV dropout
    gamma = torch.empty(B, 1, 1, 1, 1, device=device).uniform_(0.70, 1.35)
    us = us.clamp(0.0, 1.0).pow(gamma)
    if heavy_aug:
        # Smooth 3D multiplicative gain/TGC bias field (p=0.75)
        do_bias = torch.rand(B, device=device) < 0.75
        if do_bias.any():
            b_coarse = torch.randn(B, 1, 5, 5, 5, device=device) * 0.28
            bias = torch.exp(F.interpolate(b_coarse, size=(D, H, W), mode="trilinear", align_corners=True))
            us = torch.where(do_bias.view(B, 1, 1, 1, 1), us * bias, us)
        # Multiplicative speckle perturbation + clinical low-CNR haze (p=0.50)
        do_haze = torch.rand(B, device=device) < 0.50
        if do_haze.any():
            h = torch.empty(B, 1, 1, 1, 1, device=device).uniform_(0.05, 0.24)
            fg_mean = (us * fov).flatten(1).sum(dim=1) / fov.flatten(1).sum(dim=1).clamp(min=1.0)
            speck = 1.0 + torch.randn_like(us) * 0.08
            us_h = ((1.0 - h) * (us * speck) + h * fg_mean.view(B, 1, 1, 1, 1)).clamp(0.0, 1.0)
            us = torch.where(do_haze.view(B, 1, 1, 1, 1), us_h, us)
        # Random partial-cone half-space FOV dropout (p=0.50): clips 12-38% of active FOV
        # so the model cannot memorize a fixed probe frustum and learns true 3D completion!
        for b in range(B):
            if float(torch.rand(1, device=device).item()) < 0.50:
                active = fov[b, 0] > 0.5
                n_act = int(active.sum().item())
                if n_act > 512:
                    nvec = torch.randn(3, device=device)
                    nvec = nvec / nvec.norm().clamp(min=1e-6)
                    proj = (base[b] * nvec.view(1, 1, 1, 3)).sum(dim=-1)
                    vals = proj[active]
                    if vals.numel() > 50000:
                        vals = vals[::4]
                    q = float(torch.empty(1, device=device).uniform_(0.12, 0.38).item())
                    thr = torch.quantile(vals, q)
                    keep = (proj >= thr).float()
                    fov[b, 0] = fov[b, 0] * keep

    us = (us * fov).clamp(0.0, 1.0)
    vols_w = _compute_in_box_vols(vent, vox)
    v3w_w = _compute_v3_width_mm(vent, vox) if heavy_aug else (v3w * zoom)
    return us, fov, mri, vent, anc, vox, vols_w, v3w_w


def _cosine_lr_factor(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def _compute_in_box_vols(vent_seg: torch.Tensor, voxel_mm: torch.Tensor) -> torch.Tensor:
    scale_ml = (voxel_mm.float() ** 3) / 1000.0
    vols = torch.stack(
        [
            (vent_seg == 1).flatten(1).sum(dim=1).float() * scale_ml,
            (vent_seg == 2).flatten(1).sum(dim=1).float() * scale_ml,
            (vent_seg == 3).flatten(1).sum(dim=1).float() * scale_ml,
            (vent_seg == 4).flatten(1).sum(dim=1).float() * scale_ml,
        ],
        dim=1,
    )
    return torch.cat([vols, vols.sum(dim=1, keepdim=True)], dim=1)


@torch.no_grad()
def _update_ema(ema_model: UltraOink3D, model: UltraOink3D, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.lerp_(p.detach(), 1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


@torch.no_grad()
def evaluate_validation(
    model: UltraOink3D,
    val_loader: DataLoader,
    device: torch.device,
    eval_seed: int = 202699,
) -> dict[str, Any]:
    """Deterministic validation across BOTH MRI mode and all 4 simulated ultrasound windows."""
    model.eval()
    rng_state = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(eval_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(eval_seed)

    results: dict[str, Any] = {}
    mri_tv, mri_pv, mri_lm, mri_lv, mri_tw, mri_pw, mri_dice = [], [], [], [], [], [], []
    us_tv, us_pv, us_lm, us_lv, us_tw, us_pw, us_dice = [], [], [], [], [], [], []
    per_win: dict[int, dict[str, list]] = {w: {"tv": [], "pv": [], "dice": []} for w in range(4)}

    sample_idx = 0
    for mri, ac, vent, _anc, vox, vols, v3w in val_loader:
        B = mri.shape[0]
        mri = mri.to(device, non_blocking=True)
        ac = ac.to(device, non_blocking=True)
        vent = vent.to(device, non_blocking=True)
        vox = vox.to(device, non_blocking=True)
        vols = vols.to(device, non_blocking=True)
        v3w = v3w.to(device, non_blocking=True)

        ones_fov = torch.ones_like(mri)
        mod_mri = torch.zeros(B, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out_mri = model(mri, ones_fov, vox, mod_mri)

        pred_cls_mri = out_mri["full_logits"].argmax(dim=1).cpu().numpy()
        true_cls_np = vent.cpu().numpy()
        for b in range(B):
            mri_dice.append(compute_dice_per_class(pred_cls_mri[b], true_cls_np[b]))
        mri_tv.append(vols.cpu().numpy())
        mri_pv.append(out_mri["pred_vol_ml"].cpu().numpy())
        mri_lm.append(out_mri["log_vol_mean"].cpu().numpy())
        mri_lv.append(out_mri["log_vol_logvar"].cpu().numpy())
        mri_tw.append(v3w.cpu().numpy())
        mri_pw.append(out_mri["v3_width_mm"].cpu().numpy())

        wids = torch.tensor([(sample_idx + b) % 4 for b in range(B)], dtype=torch.long, device=device)
        sim = simulate_ultrasound_batch(mri, ac, vox, window_ids=wids, p_sparse_sweep=0.0)
        mod_us = torch.ones(B, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out_us = model(sim["us_vol"], sim["fov_mask"], vox, mod_us)

        pred_cls_us = out_us["full_logits"].argmax(dim=1).cpu().numpy()
        pv_us_np = out_us["pred_vol_ml"].cpu().numpy()
        tv_np = vols.cpu().numpy()
        for b in range(B):
            drec = compute_dice_per_class(pred_cls_us[b], true_cls_np[b])
            us_dice.append(drec)
            wi = int(wids[b].item())
            per_win[wi]["tv"].append(tv_np[b])
            per_win[wi]["pv"].append(pv_us_np[b])
            per_win[wi]["dice"].append(drec)
        us_tv.append(tv_np)
        us_pv.append(pv_us_np)
        us_lm.append(out_us["log_vol_mean"].cpu().numpy())
        us_lv.append(out_us["log_vol_logvar"].cpu().numpy())
        us_tw.append(v3w.cpu().numpy())
        us_pw.append(out_us["v3_width_mm"].cpu().numpy())
        sample_idx += B

    results["mri_val"] = summarize_volume_predictions(
        np.concatenate(mri_tv),
        np.concatenate(mri_pv),
        np.concatenate(mri_lm),
        np.concatenate(mri_lv),
        np.concatenate(mri_tw),
        np.concatenate(mri_pw),
        mri_dice,
    )
    results["us_sim_val"] = summarize_volume_predictions(
        np.concatenate(us_tv),
        np.concatenate(us_pv),
        np.concatenate(us_lm),
        np.concatenate(us_lv),
        np.concatenate(us_tw),
        np.concatenate(us_pw),
        us_dice,
    )
    results["us_sim_by_window"] = {}
    for wi, wname in enumerate(WINDOW_NAMES):
        if per_win[wi]["tv"]:
            results["us_sim_by_window"][wname] = summarize_volume_predictions(
                np.stack(per_win[wi]["tv"]),
                np.stack(per_win[wi]["pv"]),
                dice_records=per_win[wi]["dice"],
            )

    torch.random.set_rng_state(rng_state)
    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng, device)
    model.train()
    return results


@torch.no_grad()
def evaluate_real_paired_us(
    model: UltraOink3D,
    real_us_dir: Path,
    real_manifest_path: Path,
    split: str,
    device: torch.device,
    allow_locked_test: bool = False,
) -> dict[str, Any]:
    """Evaluate zero-shot real 3D ultrasound -> MRI ventricle volume accuracy."""
    recs = load_split_manifest(real_manifest_path, split=split, allow_locked_test=allow_locked_test)
    if not recs:
        return {"n_scans": 0}
    model.eval()
    tvs, pvs, lms, lvs, tws, pws, dices, vis_dices = [], [], [], [], [], [], [], []
    for r in recs:
        z = np.load(real_us_dir / r["npz_rel"])
        us = torch.from_numpy(z["us"].astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
        fov = torch.from_numpy(z["fov_mask"].astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
        vox = torch.tensor([float(z["voxel_mm"])], dtype=torch.float32, device=device)
        mod_us = torch.ones(1, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(us, fov, vox, mod_us)
        tvs.append(z["volumes_ml"].astype(np.float32))
        pvs.append(out["pred_vol_ml"][0].cpu().numpy())
        lms.append(out["log_vol_mean"][0].cpu().numpy())
        lvs.append(out["log_vol_logvar"][0].cpu().numpy())
        tws.append(float(z["v3_width_mm"]))
        pws.append(float(out["v3_width_mm"][0].item()))
        if "vent_seg" in z:
            pred_cls = out["full_logits"][0].argmax(dim=0).cpu().numpy()
            true_cls = z["vent_seg"]
            dices.append(compute_dice_per_class(pred_cls, true_cls))
            vis_dices.append(compute_honest_infov_dice(pred_cls, true_cls, z["fov_mask"]))
    model.train()
    res = summarize_volume_predictions(
        np.stack(tvs),
        np.stack(pvs),
        np.stack(lms),
        np.stack(lvs),
        np.array(tws, dtype=np.float32),
        np.array(pws, dtype=np.float32),
        dices if dices else None,
    )
    if vis_dices:
        vf: dict[str, float] = {}
        for k in ("lv_left", "lv_right", "v3", "v4", "mean_present", "fg"):
            vals = [r[k] for r in vis_dices if k in r and not math.isnan(float(r[k]))]
            vf[k] = float(np.mean(vals)) if vals else float("nan")
        vf["mean4"] = vf["mean_present"]
        res["vis_fov_dice"] = vf
    return res


@torch.no_grad()
def evaluate_fetal_2d_val(
    model: UltraOink3D,
    fetal_dir: Path,
    fetal_manifest_path: Path,
    split: str,
    device: torch.device,
    allow_locked_test: bool = False,
) -> dict[str, Any]:
    """Evaluate zero-leakage patient-disjoint 2D fetal trans-ventricular LV Dice & Area-vs-Vol r."""
    recs = load_split_manifest(fetal_manifest_path, split=split, allow_locked_test=allow_locked_test)
    if not recs:
        return {"n_scans": 0}
    model.eval()
    dices, vis_dices, pred_vols, lv_areas = [], [], [], []
    for r in recs:
        z = np.load(fetal_dir / r["npz_rel"])
        img = z["img"].astype(np.float32)
        br = z["brain_mask"] > 0
        lv = z["lv_mask"] > 0
        G = img.shape[0]
        vol = np.zeros((G, G, G), dtype=np.float32)
        fov = np.zeros((G, G, G), dtype=np.float32)
        mid_z = G // 2
        for dz in (-1, 0, 1):
            vol[:, :, mid_z + dz] = img
            fov[:, :, mid_z + dz] = br.astype(np.float32)
        us_t = torch.from_numpy(vol).view(1, 1, G, G, G).to(device, dtype=torch.float32)
        fov_t = torch.from_numpy(fov).view(1, 1, G, G, G).to(device, dtype=torch.float32)
        vox_t = torch.tensor([float(z["voxel_mm"])], dtype=torch.float32, device=device)
        mod_t = torch.ones(1, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(us_t, fov_t, vox_t, mod_t)
        pcls = out["full_logits"][0].argmax(dim=0)[:, :, mid_z].cpu().numpy()
        plv = ((pcls == 1) | (pcls == 2)) & br
        inter = int((plv & lv).sum())
        denom = int(plv.sum()) + int(lv.sum())
        dices.append((2.0 * inter / denom) if denom > 0 else 0.0)
        vcls = out["vis_logits"][0].argmax(dim=0)[:, :, mid_z].cpu().numpy()
        vlv = ((vcls == 1) | (vcls == 2)) & br
        vi = int((vlv & lv).sum())
        vd = int(vlv.sum()) + int(lv.sum())
        vis_dices.append((2.0 * vi / vd) if vd > 0 else 0.0)
        pred_vols.append(float(out["pred_vol_ml"][0, 4].float().item()))
        lv_areas.append(float(z["lv_area_mm2"]))
    model.train()
    corr = float(np.corrcoef(lv_areas, pred_vols)[0, 1]) if len(dices) >= 5 and np.std(pred_vols) > 1e-6 else 0.0
    return {
        "n_scans": len(dices),
        "lv_dice": float(np.mean(dices)),
        "vis_lv_dice": float(np.mean(vis_dices)),
        "area_vol_r": corr,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train single-model UltraOink3D foundation model.")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--store-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--real-us-dir", default="")
    ap.add_argument("--real-us-manifest", default="")
    # Architecture / muP
    ap.add_argument("--width-mult", type=float, default=1.0)
    ap.add_argument("--blocks", default="2,2,2,2")
    ap.add_argument("--bottleneck-layers", type=int, default=4)
    ap.add_argument("--use-mirror", action="store_true", help="Enable bilateral mirror fusion (off by default in v0.2)")
    ap.add_argument("--no-attn", action="store_true")
    ap.add_argument("--no-aux", action="store_true")
    ap.add_argument("--deep-supervision", action="store_true")
    ap.add_argument("--large-kernel", action="store_true")
    ap.add_argument("--fourier-pos", action="store_true")
    ap.add_argument("--fast-level0", action="store_true", help="Depthwise-separable Level-0 convs (~3x faster CPU-WASM!)")
    ap.add_argument("--coord-free-local", action="store_true", help="v0.7: replace stem (x,y,z) coords with multi-scale local contrast + Brain-JEPA predictor")
    ap.add_argument("--hybrid-local-coord", action="store_true", help="v0.8: 8ch hybrid [img, fov, lc5/11/21, drop(x,y,z)] + stochastic b_pos dropout")
    ap.add_argument("--dual-log-stem", action="store_true", help="v0.9: 9ch dual-window log-expanded stem [img, log_img, fov, lc(log), drop(x,y,z)] for dark adult TCS")
    ap.add_argument("--coord-drop-prob", type=float, default=0.50, help="v0.8: stem coordinate dropout probability during training")
    ap.add_argument("--bpos-drop-prob", type=float, default=0.35, help="v0.8: bottleneck positional encoding dropout probability during training")
    # Optimization
    ap.add_argument("--optimizer", default="muon", choices=["muon", "cautious_muon", "normuon", "adamw"])
    ap.add_argument("--lr", type=float, default=3.0e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--warmup-steps", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--ema-decay", type=float, default=0.995, help="Single-model EMA weight decay (0 disables)")
    # Cross-modal & physics knobs
    ap.add_argument("--p-mri-only", type=float, default=0.18)
    ap.add_argument("--w-distill", type=float, default=0.45)
    ap.add_argument("--kd-warmup-steps", type=int, default=400)
    ap.add_argument("--p-hydrocephalus", type=float, default=0.55)
    ap.add_argument("--p-ivh-clot", type=float, default=0.25)
    ap.add_argument("--p-cavity", type=float, default=0.25)
    ap.add_argument("--p-local-crop", type=float, default=0.0)
    ap.add_argument("--p-sparse-sweep", type=float, default=0.25)
    ap.add_argument("--p-single-plane", type=float, default=0.0, help="Prob of 1-3 clinical 2D planes embedded in 3D")
    ap.add_argument("--max-rot-deg", type=float, default=24.0)
    ap.add_argument("--max-shift-frac", type=float, default=0.14)
    ap.add_argument("--real-train-prob", type=float, default=0.0, help="Prob of mixing real paired US `train` split only (0=pure Sim2Real)")
    ap.add_argument("--real-prob-end", type=float, default=-1.0, help="If >=0, cosine-decay real_train_prob down to this value")
    ap.add_argument("--real-heavy-aug", action="store_true", help="Enable v0.5 elastic/bias/haze/partial-cone dropout aug on real 3D US")
    ap.add_argument("--real-distill", action="store_true", help="Enable v0.5 paired real-US -> real-MRI BrainID feature distillation")
    ap.add_argument("--fetal-2d-dir", default="", help="Zero-leakage pre-built 2D fetal trans-ventricular US store dir")
    ap.add_argument("--fetal-2d-manifest", default="", help="Zero-leakage manifest_fetal_2d_*.json")
    ap.add_argument("--fetal-2d-prob", type=float, default=0.0, help="Prob of mixing real 2D fetal LV `train` split batches")
    ap.add_argument("--fetal-2d-weight", type=float, default=0.45, help="Loss weight on 2D fetal LV supervision batches")
    ap.add_argument("--v3-boost", type=float, default=1.0, help="Extra loss multiplier on clinically critical 3rd ventricle (V3)")
    # v0.7 Real-US fidelity, CT+Real-Skull, and Self-Supervised US-JEPA flags
    ap.add_argument("--clinical-low-cnr", action="store_true", help="v0.7: real-US low-CNR simulator + ependymal walls + tumor/edema decoys")
    ap.add_argument("--wide-zoom", action="store_true", help="v0.7: wide random zoom [0.78, 1.24] destroying canonical box-center shortcuts")
    ap.add_argument("--w-full-seg", type=float, default=1.0, help="Full-brain completion seg loss weight")
    ap.add_argument("--w-vis-seg", type=float, default=0.35, help="In-FOV visible-only seg loss weight (use 2.0 in v0.7!)")
    ap.add_argument("--p-craniotomy", type=float, default=0.40, help="Craniotomy window prob (use 0.25 in v0.7 for wider clinical mix)")
    ap.add_argument("--p-tcs", type=float, default=0.0, help="Explicit adult temporal-bone transcranial US (wid=2) probability (0=default mix)")
    ap.add_argument("--jepa-reg", default="sigreg", choices=["sigreg", "vcreg", "both", "none"], help="JEPA latent regularizer: LeJEPA SIGReg, VICReg (VCReg), both, or none")
    ap.add_argument("--w-segreg-ms", type=float, default=0.0, help="Multi-scale SegReg weight on intermediate U-Net decoder feature maps (e.g. 0.08)")
    ap.add_argument("--real-aligned-only", action="store_true", help="v0.7: supervise voxel loss ONLY on polarity-QC'd aligned real 3D US")
    ap.add_argument("--us-jepa-prob", type=float, default=0.0, help="v0.7: self-supervised US-JEPA (SALT) prob on ALL unlabeled real 3D US")
    ap.add_argument("--us-jepa-weight", type=float, default=0.35, help="Loss weight on self-supervised US-JEPA steps")
    ap.add_argument("--ct-store-dir", default="", help="v0.7: optional Brain CT + real patient skull-HU store dir")
    ap.add_argument("--ct-manifest", default="", help="v0.7: zero-leakage manifest_ct_*.json")
    ap.add_argument("--ct-prob", type=float, default=0.0, help="v0.7: prob of sampling Brain CT + real-CT-skull TCS batches")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    store_dir = Path(args.store_dir)
    manifest_path = Path(args.manifest)
    train_recs = load_split_manifest(manifest_path, split="train")
    val_recs = load_split_manifest(manifest_path, split="val")
    print(f"[{args.run_name}] Zero-leakage loaded: train={len(train_recs)}, val={len(val_recs)} (locked_test quarantined)")

    train_ds = CanonicalBrainDataset(store_dir, train_recs, ram_cache=True)
    val_ds = CanonicalBrainDataset(store_dir, val_recs, ram_cache=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    real_train_iter = None
    real_train_loader = None
    us_jepa_iter = None
    us_jepa_loader = None
    if args.real_us_dir and args.real_us_manifest:
        real_all_train = load_split_manifest(Path(args.real_us_manifest), split="train")
        if args.real_train_prob > 0.0:
            real_sup_recs = (
                [r for r in real_all_train if r.get("voxel_aligned", False)]
                if args.real_aligned_only
                else real_all_train
            )
            if len(real_sup_recs) >= args.batch_size:
                real_train_ds = RealPairedUSDataset(Path(args.real_us_dir), real_sup_recs)
                real_train_loader = DataLoader(real_train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
                real_train_iter = iter(real_train_loader)
                print(
                    f"[{args.run_name}] Real 3D US supervised enabled: train={len(real_sup_recs)}/{len(real_all_train)} "
                    f"(aligned_only={args.real_aligned_only}, p={args.real_train_prob}->{args.real_prob_end if args.real_prob_end >= 0 else args.real_train_prob}, "
                    f"heavy_aug={args.real_heavy_aug}, distill={args.real_distill})"
                )
        if args.us_jepa_prob > 0.0 and len(real_all_train) >= args.batch_size:
            unlab_items = []
            for r in real_all_train:
                z = np.load(Path(args.real_us_dir) / r["npz_rel"])
                unlab_items.append((z["us"].astype(np.float16), z["fov_mask"].astype(np.float16), np.float32(z["voxel_mm"])))
            us_jepa_ds = UnlabeledRealUSDataset(unlab_items)
            us_jepa_loader = DataLoader(us_jepa_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
            us_jepa_iter = iter(us_jepa_loader)
            print(f"[{args.run_name}] Self-supervised US-JEPA (SALT) enabled: {len(unlab_items)} real 3D US (p={args.us_jepa_prob}, w={args.us_jepa_weight})")

    ct_train_iter = None
    ct_train_loader = None
    if args.ct_prob > 0.0 and args.ct_store_dir and args.ct_manifest:
        ct_recs = load_split_manifest(Path(args.ct_manifest), split="train")
        if len(ct_recs) >= args.batch_size:
            ct_ds = CTSkullBrainDataset(Path(args.ct_store_dir), ct_recs, ram_cache=True)
            ct_train_loader = DataLoader(ct_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=1, pin_memory=True)
            ct_train_iter = iter(ct_train_loader)
            print(f"[{args.run_name}] Brain CT + Real-Skull TCS store enabled: train={len(ct_recs)} CTs (p={args.ct_prob})")

    fetal_train_iter = None
    fetal_train_loader = None
    if args.fetal_2d_prob > 0.0 and args.fetal_2d_dir and args.fetal_2d_manifest:
        fetal_train_recs = load_split_manifest(Path(args.fetal_2d_manifest), split="train")
        if len(fetal_train_recs) >= args.batch_size:
            fetal_train_ds = RealFetal2DDataset(Path(args.fetal_2d_dir), fetal_train_recs)
            fetal_train_loader = DataLoader(fetal_train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
            fetal_train_iter = iter(fetal_train_loader)
            print(
                f"[{args.run_name}] Real 2D fetal US enabled: train={len(fetal_train_recs)} scans "
                f"(p={args.fetal_2d_prob}, w={args.fetal_2d_weight}; val/locked_test strictly excluded)"
            )

    blocks = tuple(int(x) for x in args.blocks.split(","))
    cfg = UltraOinkConfig(
        width_mult=args.width_mult,
        blocks_per_stage=(blocks[0], blocks[1], blocks[2], blocks[3]),
        bottleneck_layers=args.bottleneck_layers,
        use_mirror_fusion=args.use_mirror,
        use_bottleneck_attn=not args.no_attn,
        use_aux_anchors=not args.no_aux,
        use_deep_supervision=args.deep_supervision,
        use_large_kernel=args.large_kernel,
        use_fourier_pos=args.fourier_pos,
        fast_level0=args.fast_level0,
        coord_free_local=args.coord_free_local,
        hybrid_local_coord=args.hybrid_local_coord,
        dual_log_stem=args.dual_log_stem,
        coord_drop_prob=args.coord_drop_prob,
        bpos_drop_prob=args.bpos_drop_prob,
    )
    model = UltraOink3D(cfg).to(device)
    ema_model = copy.deepcopy(model).eval() if args.ema_decay > 0.0 else None
    n_params = model.count_parameters()
    eff_bs = args.batch_size * args.grad_accum
    print(
        f"[{args.run_name}] UltraOink3D channels={cfg.channels} params={n_params:,} ({n_params/1e6:.2f}M) "
        f"opt={args.optimizer} lr={args.lr} wm={args.width_mult} eff_bs={eff_bs} ema={args.ema_decay} "
        f"ds={args.deep_supervision} lk={args.large_kernel} fp={args.fourier_pos} crop={args.p_local_crop}"
    )

    model_run = torch.compile(model) if (args.compile and device.type == "cuda") else model

    opts = build_mup_optimizers(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer_type=args.optimizer,
        width_mult=args.width_mult,
    )

    meta = {
        "run_name": args.run_name,
        "model_cfg": asdict(cfg),
        "channels": list(cfg.channels),
        "n_params": n_params,
        "train_args": vars(args),
        "n_train": len(train_recs),
        "n_val": len(val_recs),
    }
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    history: list[dict[str, Any]] = []
    best_score = -1e9
    best_clinical_score = -1e9
    best_eval: dict[str, Any] = {}
    t_start = time.time()
    train_iter = iter(train_loader)
    running: dict[str, float] = {}
    running_n = 0

    for step in range(1, args.steps + 1):
        lr_fac = _cosine_lr_factor(step - 1, args.warmup_steps, args.steps)
        for opt in opts:
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_fac

        # Smooth BrainID KD warmup so US branch distills from converged MRI representations
        kd_scale = min(1.0, float(step) / float(max(1, args.kd_warmup_steps))) if args.kd_warmup_steps > 0 else 1.0
        eff_w_distill = args.w_distill * kd_scale

        # Optional cosine decay on real_train_prob to prevent late low-LR memorization on small real cohorts
        if args.real_prob_end >= 0.0 and args.real_train_prob > 0.0:
            prog_r = min(max(float(step - 1) / float(max(1, args.steps)), 0.0), 1.0)
            eff_real_prob = args.real_prob_end + 0.5 * (args.real_train_prob - args.real_prob_end) * (1.0 + math.cos(math.pi * prog_r))
        else:
            eff_real_prob = args.real_train_prob

        for opt in opts:
            opt.zero_grad(set_to_none=True)

        step_stats: dict[str, float] = {}
        for _micro in range(args.grad_accum):
            u_mix = float(torch.rand(1).item())
            if real_train_loader is not None and u_mix < eff_real_prob:
                try:
                    r_us, r_fov, r_mri, r_vent, r_anc, r_vox, r_vols, r_v3w = next(real_train_iter)
                except StopIteration:
                    real_train_iter = iter(real_train_loader)
                    r_us, r_fov, r_mri, r_vent, r_anc, r_vox, r_vols, r_v3w = next(real_train_iter)
                r_us = r_us.to(device, non_blocking=True)
                r_fov = r_fov.to(device, non_blocking=True)
                r_mri = r_mri.to(device, non_blocking=True)
                r_vent = r_vent.to(device, non_blocking=True)
                r_anc = r_anc.to(device, non_blocking=True)
                r_vox = r_vox.to(device, non_blocking=True)
                r_vols = r_vols.to(device, non_blocking=True)
                r_v3w = r_v3w.to(device, non_blocking=True)
                r_us, r_fov, r_mri, r_vent, r_anc, r_vox, r_vols, r_v3w = _augment_real_us_batch(
                    r_us, r_fov, r_mri, r_vent, r_anc, r_vox, r_vols, r_v3w, heavy_aug=args.real_heavy_aug
                )
                B_r = r_us.shape[0]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    r_mri_feat = None
                    loss_r_mri = r_us.new_zeros(())
                    if args.real_distill and eff_w_distill > 0.0:
                        r_mri_aug = r_mri
                        if torch.rand(1).item() < 0.40:
                            rg = torch.empty(B_r, 1, 1, 1, 1, device=device).uniform_(0.7, 1.5)
                            r_mri_aug = r_mri_aug.clamp(0.0, 1.0).pow(rg)
                        ones_r = torch.ones_like(r_mri_aug)
                        out_rm = model_run(r_mri_aug, ones_r, r_vox, torch.zeros(B_r, dtype=torch.long, device=device))
                        loss_r_mri, _ = compute_ultraoink_loss(
                            out_rm,
                            r_vent,
                            ones_r,
                            r_vols,
                            r_v3w,
                            anchors=r_anc,
                            w_distill=0.0,
                            v3_boost=args.v3_boost,
                        )
                        r_mri_feat = out_rm["brainid_feat"].detach()

                    out_r = model_run(r_us, r_fov, r_vox, torch.ones(B_r, dtype=torch.long, device=device))
                    loss_r, st = compute_ultraoink_loss(
                        out_r,
                        r_vent,
                        r_fov,
                        r_vols,
                        r_v3w,
                        anchors=r_anc,
                        mri_teacher_feat=r_mri_feat,
                        w_full_seg=args.w_full_seg,
                        w_vis_seg=args.w_vis_seg,
                        w_distill=eff_w_distill if r_mri_feat is not None else 0.0,
                        v3_boost=args.v3_boost,
                        jepa_reg=args.jepa_reg,
                        w_segreg_ms=args.w_segreg_ms,
                    )
                    loss = loss_r + 0.25 * loss_r_mri
                (loss / float(args.grad_accum)).backward()
                for k, v in st.items():
                    step_stats[k] = step_stats.get(k, 0.0) + v / float(args.grad_accum)
                continue

            if us_jepa_loader is not None and ema_model is not None and step >= 200 and u_mix < (eff_real_prob + args.us_jepa_prob):
                try:
                    j_us, j_fov, j_vox = next(us_jepa_iter)
                except StopIteration:
                    us_jepa_iter = iter(us_jepa_loader)
                    j_us, j_fov, j_vox = next(us_jepa_iter)
                j_us = j_us.to(device, non_blocking=True)
                j_fov = j_fov.to(device, non_blocking=True)
                j_vox = j_vox.to(device, non_blocking=True)
                # Random 3D chirality flip shared by teacher & student
                if float(torch.rand(1).item()) < 0.5:
                    j_us = torch.flip(j_us, dims=[2])
                    j_fov = torch.flip(j_fov, dims=[2])
                j_us_s, j_fov_s = _mask_and_perturb_real_us(j_us, j_fov)
                mod_us_j = torch.ones(j_us.shape[0], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    with torch.no_grad():
                        out_jt = ema_model(j_us, j_fov, j_vox, mod_us_j)
                    out_js = model_run(j_us_s, j_fov_s, j_vox, mod_us_j)
                    loss_j, st_j = compute_us_jepa_loss(
                        out_js,
                        out_jt,
                        j_fov,
                        j_fov_s,
                        jepa_reg=args.jepa_reg,
                        w_segreg_ms=args.w_segreg_ms,
                    )
                    loss = args.us_jepa_weight * loss_j
                (loss / float(args.grad_accum)).backward()
                step_stats["loss"] = step_stats.get("loss", 0.0) + float(loss.detach().item()) / float(args.grad_accum)
                step_stats["l_kd"] = step_stats.get("l_kd", 0.0) + st_j["l_jepa"] / float(args.grad_accum)
                continue

            if fetal_train_loader is not None and u_mix < (eff_real_prob + args.us_jepa_prob + args.fetal_2d_prob):
                try:
                    f_img, f_br, f_lv, f_vox = next(fetal_train_iter)
                except StopIteration:
                    fetal_train_iter = iter(fetal_train_loader)
                    f_img, f_br, f_lv, f_vox = next(fetal_train_iter)
                f_img = f_img.to(device, non_blocking=True)
                f_br = f_br.to(device, non_blocking=True)
                f_lv = f_lv.to(device, non_blocking=True)
                f_vox = f_vox.to(device, non_blocking=True)
                f_vol, f_fov, f_br2d, f_lv2d, f_vox_w, f_z = _augment_and_embed_fetal_2d_batch(f_img, f_br, f_lv, f_vox)
                B_f = f_vol.shape[0]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out_f = model_run(f_vol, f_fov, f_vox_w, torch.ones(B_f, dtype=torch.long, device=device))
                    loss_f, st = compute_fetal_2d_lv_loss(out_f, f_br2d, f_lv2d, f_z)
                    loss = args.fetal_2d_weight * loss_f
                (loss / float(args.grad_accum)).backward()
                for k, v in st.items():
                    step_stats[k] = step_stats.get(k, 0.0) + v / float(args.grad_accum)
                continue

            use_ct_batch = ct_train_loader is not None and float(torch.rand(1).item()) < args.ct_prob
            if use_ct_batch:
                try:
                    mri, skull_hu, ac, vent, anc, vox = next(ct_train_iter)
                except StopIteration:
                    ct_train_iter = iter(ct_train_loader)
                    mri, skull_hu, ac, vent, anc, vox = next(ct_train_iter)
                mri = mri.to(device, non_blocking=True)
                skull_hu = skull_hu.to(device, non_blocking=True)
                ac = ac.to(device, non_blocking=True)
                vent = vent.to(device, non_blocking=True)
                anc = anc.to(device, non_blocking=True)
                vox = vox.to(device, non_blocking=True)
                base_mod_id = 2  # Real Brain CT modality!
            else:
                try:
                    mri, ac, vent, anc, vox, _vols, _v3w = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    mri, ac, vent, anc, vox, _vols, _v3w = next(train_iter)
                mri = mri.to(device, non_blocking=True)
                skull_hu = None
                ac = ac.to(device, non_blocking=True)
                vent = vent.to(device, non_blocking=True)
                anc = anc.to(device, non_blocking=True)
                vox = vox.to(device, non_blocking=True)
                base_mod_id = 0  # MRI modality
            B = mri.shape[0]

            aug = apply_procedural_pathology_batch(
                mri,
                ac,
                vent,
                anc,
                vox,
                p_hydrocephalus=args.p_hydrocephalus,
                p_ivh_clot=args.p_ivh_clot,
                p_cavity=args.p_cavity,
                max_rot_deg=args.max_rot_deg,
                max_shift_frac=args.max_shift_frac,
                zoom_range=(0.78, 1.24) if args.wide_zoom else (0.92, 1.08),
                skull_hu=skull_hu,
            )

            mri_aug = aug["mri"]
            if base_mod_id == 0 and torch.rand(1).item() < 0.35:
                gamma = torch.empty(B, 1, 1, 1, 1, device=device).uniform_(0.6, 1.7)
                mri_aug = mri_aug.clamp(0.0, 1.0).pow(gamma)
                if torch.rand(1).item() < 0.25:
                    mri_aug = (1.0 - mri_aug) * (aug["acoustic_seg"] > 0).unsqueeze(1).float()
            elif base_mod_id == 2 and torch.rand(1).item() < 0.40:
                # Realistic CT window/level jitter (preserving dark CSF vs parenchyma & bright skull!)
                ct_g = torch.empty(B, 1, 1, 1, 1, device=device).uniform_(0.80, 1.25)
                mri_aug = mri_aug.clamp(0.0, 1.0).pow(ct_g)

            mri_only = float(torch.rand(1).item()) < args.p_mri_only
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if mri_only:
                    fov = torch.ones_like(mri_aug)
                    mod_id = torch.full((B,), base_mod_id, dtype=torch.long, device=device)
                    out = model_run(mri_aug, fov, aug["voxel_mm"], mod_id)
                    loss, st = compute_ultraoink_loss(
                        out,
                        aug["vent_seg"],
                        fov,
                        aug["volumes_ml"],
                        aug["v3_width_mm"],
                        anchors=aug["anchors"],
                        w_distill=0.0,
                        v3_boost=args.v3_boost,
                    )
                else:
                    fov_mri = torch.ones_like(mri_aug)
                    mod_mri = torch.full((B,), base_mod_id, dtype=torch.long, device=device)
                    if eff_w_distill > 0.0:
                        out_mri = model_run(mri_aug, fov_mri, aug["voxel_mm"], mod_mri)
                        loss_mri, _ = compute_ultraoink_loss(
                            out_mri,
                            aug["vent_seg"],
                            fov_mri,
                            aug["volumes_ml"],
                            aug["v3_width_mm"],
                            anchors=aug["anchors"],
                            w_distill=0.0,
                            v3_boost=args.v3_boost,
                        )
                        mri_feat = out_mri["brainid_feat"].detach()
                    else:
                        loss_mri = mri_aug.new_zeros(())
                        mri_feat = None

                    sim = simulate_ultrasound_batch(
                        aug["mri"],
                        aug["acoustic_seg"],
                        aug["voxel_mm"],
                        p_sparse_sweep=args.p_sparse_sweep,
                        p_single_plane=args.p_single_plane,
                        p_craniotomy_window=args.p_craniotomy,
                        p_tcs_window=args.p_tcs,
                        skull_hu=aug.get("skull_hu"),
                        clinical_low_cnr=args.clinical_low_cnr,
                    )
                    # Optional local probe-centered FOV cropping (note: disable spatial KD on cropped samples!)
                    if args.p_local_crop > 0.0 and float(torch.rand(1).item()) < args.p_local_crop:
                        cr = apply_local_fov_crop_batch(
                            sim["us_vol"],
                            sim["fov_mask"],
                            aug["vent_seg"],
                            aug["anchors"],
                            aug["voxel_mm"],
                            vis_mask=sim["vis_mask"],
                            p_crop=1.0,
                        )
                        us_in, fov_in, vis_in, vent_in, anc_in, vox_in = (
                            cr["us_vol"],
                            cr["fov_mask"],
                            cr["vis_mask"],
                            cr["vent_seg"],
                            cr["anchors"],
                            cr["voxel_mm"],
                        )
                        in_box_vols = _compute_in_box_vols(vent_in, vox_in)
                        kd_feat_use = None  # cropped grid doesn't share pixel coordinates with uncropped MRI
                    else:
                        us_in, fov_in, vis_in, vent_in, anc_in, vox_in = (
                            sim["us_vol"],
                            sim["fov_mask"],
                            sim["vis_mask"],
                            aug["vent_seg"],
                            aug["anchors"],
                            aug["voxel_mm"],
                        )
                        in_box_vols = aug["volumes_ml"]
                        kd_feat_use = mri_feat

                    mod_us = torch.ones(B, dtype=torch.long, device=device)
                    out_us = model_run(us_in, fov_in, vox_in, mod_us)
                    loss_us, st = compute_ultraoink_loss(
                        out_us,
                        vent_in,
                        vis_in,  # supervise visible-only head strictly on acoustically illuminated region
                        aug["volumes_ml"],  # ALWAYS predict true WHOLE-BRAIN MRI volumes!
                        aug["v3_width_mm"],
                        anchors=anc_in,
                        mri_teacher_feat=kd_feat_use,
                        in_box_volumes_ml=in_box_vols,
                        w_full_seg=args.w_full_seg,
                        w_vis_seg=args.w_vis_seg,
                        w_distill=eff_w_distill,
                        v3_boost=args.v3_boost,
                        jepa_reg=args.jepa_reg,
                        w_segreg_ms=args.w_segreg_ms,
                    )
                    loss = loss_us + 0.35 * loss_mri

            (loss / float(args.grad_accum)).backward()
            for k, v in st.items():
                step_stats[k] = step_stats.get(k, 0.0) + v / float(args.grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        for opt in opts:
            opt.step()

        if ema_model is not None:
            # Ramp EMA decay cleanly during early steps so EMA doesn't lag random init
            eff_decay = min(args.ema_decay, (1.0 + step) / (10.0 + step))
            _update_ema(ema_model, model, eff_decay)

        for k, v in step_stats.items():
            running[k] = running.get(k, 0.0) + v
        running_n += 1

        if step % 100 == 0 or step == 1:
            avg = {k: v / max(running_n, 1) for k, v in running.items()}
            elapsed = time.time() - t_start
            print(
                f"step {step:5d}/{args.steps} | {elapsed:6.1f}s | lr_f={lr_fac:.3f} | "
                f"loss={avg['loss']:.4f} full={avg['l_full']:.3f} ds={avg.get('l_ds',0):.3f} "
                f"nll={avg['l_vol_nll']:.3f} v3w={avg['l_v3w']:.3f} kd={avg['l_kd']:.3f}"
            )
            running.clear()
            running_n = 0

        if step % args.eval_every == 0 or step == args.steps:
            eval_model = ema_model if (ema_model is not None and step >= 300) else model
            ev = evaluate_validation(eval_model, val_loader, device)
            if args.real_us_dir and args.real_us_manifest:
                ev["real_us_val"] = evaluate_real_paired_us(
                    eval_model,
                    Path(args.real_us_dir),
                    Path(args.real_us_manifest),
                    split="val",
                    device=device,
                )
            if args.fetal_2d_dir and args.fetal_2d_manifest:
                ev["fetal_2d_val"] = evaluate_fetal_2d_val(
                    eval_model,
                    Path(args.fetal_2d_dir),
                    Path(args.fetal_2d_manifest),
                    split="val",
                    device=device,
                )
            ev["step"] = step
            ev["used_ema"] = eval_model is ema_model
            ev["elapsed_s"] = round(time.time() - t_start, 2)
            history.append(ev)

            us_d = ev["us_sim_val"]["dice"]["mean4"]
            us_v3_d = ev["us_sim_val"]["dice"]["v3"]
            us_v4_d = ev["us_sim_val"]["dice"]["v4"]
            us_tot_mae = ev["us_sim_val"]["volumes"]["total"]["mae_ml"]
            us_tot_r = ev["us_sim_val"]["volumes"]["total"]["pearson_r"]
            us_v3_r = ev["us_sim_val"]["volumes"]["v3"]["pearson_r"]
            mri_d = ev["mri_val"]["dice"]["mean4"]
            mri_mae = ev["mri_val"]["volumes"]["total"]["mae_ml"]
            us_nll = ev["us_sim_val"]["volumes"]["total"].get("log_nll", 0.0)

            score = us_d + 0.5 * us_v3_d + 0.35 * us_tot_r + 0.25 * us_v3_r - 0.10 * us_nll

            real_str = ""
            clin_score = score
            has_clinical_val = False
            if "real_us_val" in ev and ev["real_us_val"].get("n_scans", 0) > 0:
                has_clinical_val = True
                rv = ev["real_us_val"]["volumes"]["total"]
                rv3 = ev["real_us_val"]["volumes"]["v3"]
                rd = ev["real_us_val"].get("vis_fov_dice", {}).get("fg", 0.0)
                rd = 0.0 if (rd is None or math.isnan(float(rd))) else float(rd)
                rc = ev["real_us_val"].get("vis_fov_dice", {}).get("mean_present", 0.0)
                rc = 0.0 if (rc is None or math.isnan(float(rc))) else float(rc)
                real_str = f" | REAL-US val: inFovFG={rd:.3f} Cls={rc:.3f} tot_r={rv['pearson_r']:.3f} MAE={rv['mae_ml']:.1f}mL v3_r={rv3['pearson_r']:.3f}"
                real_sub = rd + 0.50 * rv["pearson_r"] + 0.35 * rv3["pearson_r"] - 0.025 * min(rv["mae_ml"], 40.0)
                clin_score = 0.45 * score + 0.55 * real_sub
            if "fetal_2d_val" in ev and ev["fetal_2d_val"].get("n_scans", 0) > 0:
                has_clinical_val = True
                fv = ev["fetal_2d_val"]
                real_str += f" | FETAL-2D val: LV_D={fv['lv_dice']:.3f} r={fv['area_vol_r']:+.2f}"
                clin_score = clin_score + 0.30 * fv["lv_dice"]

            print(
                f"=== VAL step {step} ({'EMA' if ev['used_ema'] else 'RAW'}) | MRI: D4={mri_d:.4f} MAE={mri_mae:.2f}mL | "
                f"US-Sim: D4={us_d:.4f} V3={us_v3_d:.3f} V4={us_v4_d:.3f} tot_r={us_tot_r:.4f} MAE={us_tot_mae:.2f}mL v3_r={us_v3_r:.4f} "
                f"| score={score:.4f}{real_str} ==="
            )

            if score > best_score:
                best_score = score
                best_eval = ev
                torch.save(
                    {
                        "step": step,
                        "best_score": best_score,
                        "model_cfg": asdict(cfg),
                        "state_dict": eval_model.state_dict(),
                        "val_metrics": ev,
                    },
                    out_dir / "best.pt",
                )

            if has_clinical_val and clin_score > best_clinical_score:
                best_clinical_score = clin_score
                torch.save(
                    {
                        "step": step,
                        "best_clinical_score": best_clinical_score,
                        "model_cfg": asdict(cfg),
                        "state_dict": eval_model.state_dict(),
                        "val_metrics": ev,
                    },
                    out_dir / "best_clinical.pt",
                )

            with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
                json.dump({"meta": meta, "best_score": best_score, "best_eval": best_eval, "history": history}, f, indent=2)

    print(f"[{args.run_name}] Training complete in {(time.time() - t_start)/60:.1f} min. Best val score={best_score:.4f}")


if __name__ == "__main__":
    main()
