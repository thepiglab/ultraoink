#!/usr/bin/env python3
"""Prepare a zero-leakage, patient-disjoint 2D Fetal Trans-Ventricular Ultrasound store.

Reads pixel-calibrated 2D fetal brain ultrasound PNGs, segmentation masks (Brain/CSP/LV),
and pixel-spacing CSV, groups all images by canonical `PatientXXXXX` ID plus perceptual
content hash via Union-Find, stratifies by lateral-ventricle area quartile into
`train / val / locked_test`, and writes canonical (D, D) `.npz` files + split manifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from ultraoink.data.splits import build_zero_leakage_splits, save_split_manifest

_PATIENT_RE = re.compile(r"(Patient\d+)", re.IGNORECASE)


def _extract_patient_id(filename: str) -> str:
    m = _PATIENT_RE.search(filename)
    if m:
        return m.group(1)
    return Path(filename).stem


def _perceptual_hash_2d(img_norm: np.ndarray) -> str:
    small = ndimage.zoom(img_norm.astype(np.float32), (32.0 / img_norm.shape[0], 32.0 / img_norm.shape[1]), order=1)
    q = np.clip(np.round(small * 15.0), 0, 15).astype(np.uint8)
    return hashlib.sha256(q.tobytes()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build patient-disjoint canonical 2D fetal US store.")
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--mask-zip", required=True)
    ap.add_argument("--pixel-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-manifest", required=True)
    ap.add_argument("--grid-size", type=int, default=96)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    vols_dir = out_dir / f"planes_{args.grid_size}"
    vols_dir.mkdir(parents=True, exist_ok=True)

    px_mm: dict[str, float] = {}
    with open(args.pixel_csv, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            vals = list(row.values())
            if len(vals) >= 2:
                try:
                    px_mm[vals[0].strip()] = float(vals[1])
                except ValueError:
                    pass

    img_by_name = {p.name: p for p in Path(args.img_dir).rglob("*.png")}
    D = args.grid_size
    records: list[dict[str, Any]] = []
    skipped = 0

    with zipfile.ZipFile(args.mask_zip, "r") as zf:
        members = [m for m in sorted(zf.namelist()) if m.startswith("SegmentationClass/") and m.endswith(".png")]
        for m in members:
            fname = Path(m).name
            if fname not in img_by_name or fname not in px_mm:
                skipped += 1
                continue
            mask_rgb = np.array(Image.open(io.BytesIO(zf.read(m))).convert("RGB"))
            # Labelmap: Brain=(255,0,0), CSP=(0,255,0), LV=(0,0,255)
            lv_gt = (mask_rgb[..., 2] > 180) & (mask_rgb[..., 0] < 80)
            csp_gt = (mask_rgb[..., 1] > 180) & (mask_rgb[..., 0] < 80)
            brain_gt = (mask_rgb[..., 0] > 180) | lv_gt | csp_gt
            if int(lv_gt.sum()) < 20 or int(brain_gt.sum()) < 200:
                skipped += 1
                continue

            img_g = np.array(Image.open(img_by_name[fname]).convert("L"), dtype=np.float32)
            if img_g.shape != lv_gt.shape:
                img_g = np.array(
                    Image.fromarray(img_g).resize((lv_gt.shape[1], lv_gt.shape[0]), Image.BILINEAR),
                    dtype=np.float32,
                )

            ps = float(px_mm[fname])
            ys, xs = np.where(brain_gt)
            span_mm = max((ys.max() - ys.min() + 1) * ps, (xs.max() - xs.min() + 1) * ps) + 12.0
            vox_mm = float(span_mm / float(D))

            cy, cx = 0.5 * (ys.min() + ys.max()), 0.5 * (xs.min() + xs.max())
            half_px = 0.5 * span_mm / ps
            gy = np.linspace(cy - half_px, cy + half_px, D)
            gx = np.linspace(cx - half_px, cx + half_px, D)
            yy, xx = np.meshgrid(gy, gx, indexing="ij")

            img_2d = ndimage.map_coordinates(img_g, [yy, xx], order=1, mode="constant", cval=0.0)
            lv_2d = (ndimage.map_coordinates(lv_gt.astype(np.float32), [yy, xx], order=0, mode="constant", cval=0.0) > 0.5)
            csp_2d = (ndimage.map_coordinates(csp_gt.astype(np.float32), [yy, xx], order=0, mode="constant", cval=0.0) > 0.5)
            br_2d = (ndimage.map_coordinates(brain_gt.astype(np.float32), [yy, xx], order=0, mode="constant", cval=0.0) > 0.5)

            fg = img_2d[br_2d]
            if fg.size < 32 or int(lv_2d.sum()) < 4:
                skipped += 1
                continue

            p1, p99 = np.percentile(fg, [1.0, 99.5])
            img_norm = np.clip((img_2d - float(p1)) / max(float(p99 - p1), 1e-5), 0.0, 1.0) * br_2d.astype(np.float32)

            stem = Path(fname).stem
            rel = f"planes_{D}/{stem}.npz"
            lv_area_mm2 = float(lv_gt.sum() * ps * ps)
            np.savez_compressed(
                out_dir / rel,
                img=img_norm.astype(np.float16),
                brain_mask=br_2d.astype(np.uint8),
                lv_mask=lv_2d.astype(np.uint8),
                csp_mask=csp_2d.astype(np.uint8),
                voxel_mm=np.float32(vox_mm),
                lv_area_mm2=np.float32(lv_area_mm2),
            )
            records.append(
                {
                    "sample_id": f"fetal_tv_{stem}",
                    "cohort": "fetal_biometry_tv",
                    "patient_id": _extract_patient_id(fname),
                    "anatomy_hash": _perceptual_hash_2d(img_norm),
                    "total_vent_ml": lv_area_mm2,  # used strictly for balanced area-quartile stratification
                    "lv_area_mm2": lv_area_mm2,
                    "voxel_mm": vox_mm,
                    "npz_rel": rel,
                }
            )

    manifest = build_zero_leakage_splits(
        records,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
    )
    save_split_manifest(manifest, args.out_manifest)
    aud = manifest["audit"]
    print(
        f"[prepare_fetal_2d_store] grid={D} saved={len(records)} skipped={skipped} "
        f"dup_hash_merges={manifest['duplicate_hash_merges']} splits={aud['split_counts']} "
        f"overlaps={aud['patient_overlaps']} hash_overlaps={aud['hash_overlaps']}"
    )


if __name__ == "__main__":
    main()
