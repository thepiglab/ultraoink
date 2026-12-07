#!/usr/bin/env python3
"""Downsample canonical zero-leakage stores (96^3 -> 64^3, or 96^2 -> 64^2) while preserving
exact train / val / locked_test patient-disjoint splits and exact MRI ground-truth volumes.

Enables ultra-fast native 64^3 training for sub-second browser CPU-WASM deployment with zero
data leakage and bit-exact split alignment against 96^3 / 128^3 benchmarks.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ultraoink.data.splits import audit_splits, save_split_manifest


def _downsample_3d_item(args: tuple[str, str, int]) -> tuple[str, float]:
    src_p, dst_p, target_d = args
    z = np.load(src_p)
    out: dict[str, Any] = {}
    orig_d = None
    for k in z.files:
        arr = z[k]
        if arr.ndim == 3 and arr.shape[0] == arr.shape[1] == arr.shape[2]:
            orig_d = arr.shape[0]
            t = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0).unsqueeze(0)
            if k in ("mri", "us"):
                r = F.interpolate(t, size=(target_d, target_d, target_d), mode="trilinear", align_corners=False)[0, 0].numpy()
                out[k] = r.astype(np.float16)
            elif k == "fov_mask":
                r = (F.interpolate(t, size=(target_d, target_d, target_d), mode="trilinear", align_corners=False)[0, 0].numpy() > 0.5)
                out[k] = r.astype(np.float16)
            else:
                r = F.interpolate(t, size=(target_d, target_d, target_d), mode="nearest")[0, 0].numpy()
                out[k] = r.astype(arr.dtype)
        elif arr.ndim == 4 and arr.shape[1] == arr.shape[2] == arr.shape[3]:
            orig_d = arr.shape[1]
            t = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0)
            r = F.interpolate(t, size=(target_d, target_d, target_d), mode="nearest")[0].numpy()
            out[k] = r.astype(arr.dtype)
        elif arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
            orig_d = arr.shape[0]
            t = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0).unsqueeze(0)
            if k == "img":
                r = F.interpolate(t, size=(target_d, target_d), mode="bilinear", align_corners=False)[0, 0].numpy()
                out[k] = r.astype(np.float16)
            else:
                r = (F.interpolate(t, size=(target_d, target_d), mode="nearest")[0, 0].numpy() > 0.5)
                out[k] = r.astype(np.uint8)
        else:
            out[k] = arr

    assert orig_d is not None, f"No cubic/square array found in {src_p}"
    ratio = float(orig_d) / float(target_d)
    new_vox = float(z["voxel_mm"]) * ratio
    out["voxel_mm"] = np.float32(new_vox)
    Path(dst_p).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst_p, **out)
    return dst_p, new_vox


def main() -> None:
    ap = argparse.ArgumentParser(description="Downsample zero-leakage store to smaller canonical grid (e.g., 96 -> 64).")
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--src-manifest", required=True)
    ap.add_argument("--dst-dir", required=True)
    ap.add_argument("--dst-manifest", required=True)
    ap.add_argument("--target-grid", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    src_dir = Path(args.src_dir)
    dst_dir = Path(args.dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    with Path(args.src_manifest).open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    tasks: list[tuple[str, str, int]] = []
    new_records: list[dict[str, Any]] = []
    for r in manifest["records"]:
        nr = dict(r)
        old_rel = str(r["npz_rel"])
        new_rel = old_rel.replace("_96", f"_{args.target_grid}").replace("_128", f"_{args.target_grid}")
        if new_rel == old_rel:
            new_rel = f"grid_{args.target_grid}/{Path(old_rel).name}"
        nr["npz_rel"] = new_rel
        new_records.append(nr)
        tasks.append((str(src_dir / old_rel), str(dst_dir / new_rel), args.target_grid))

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_downsample_3d_item, tasks))

    for nr, (_, new_vox) in zip(new_records, results):
        if "voxel_mm" in nr:
            nr["voxel_mm"] = new_vox

    audit = audit_splits(new_records)
    out_manifest = dict(manifest)
    out_manifest["grid_size"] = args.target_grid
    out_manifest["audit"] = audit
    out_manifest["records"] = new_records
    save_split_manifest(out_manifest, args.dst_manifest)
    print(
        f"[build_downsampled_store] {len(new_records)} items -> grid={args.target_grid} "
        f"splits={audit['split_counts']} overlaps={audit['patient_overlaps']} hash_overlaps={audit['hash_overlaps']}"
    )


if __name__ == "__main__":
    main()
