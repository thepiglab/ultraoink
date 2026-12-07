#!/usr/bin/env python3
"""Prepare canonical 3D Brain CT + Real Patient Skull-HU store for UltraOink v0.7.

Ingests clinical head CT NIfTI volumes paired with FreeSurfer/SynthSeg segmentations
(supporting acute emergency head CT cohorts such as CQ500 / MBHSeg25 / SynthRAD2025):
  - `ct`:           float16 [D,D,D] brain-windowed CT ([0..80 HU] -> [0, 1]) for unified
                    3-modality (MRI/US/CT) foundation training
  - `skull_hu`:     float16 [D,D,D] real patient skull bone density ([200..1600 HU] -> [0, 1]),
                    giving exact patient-specific thin temporal bone windows vs thick calvarium
                    for physically accurate Adult Transcranial Ultrasound (TCS) ray-tracing!
  - `vent_seg`:     uint8 [D,D,D] in {0..4} (LV-L, LV-R, V3, V4)
  - `acoustic_seg`: uint8 [D,D,D] in {0..11}
  - `anchors`:      uint8 [3,D,D,D] (Thalami, BS+CB, Falx)
  - `voxel_mm`, `volumes_ml`, `v3_width_mm`, `brain_vol_ml`, `vbr_pct`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy import ndimage

from ultraoink.data.labels import (
    build_acoustic_and_target_maps,
    canonicalize_to_ras_grid,
    compute_exact_volumes_ml,
)
from ultraoink.data.splits import build_zero_leakage_splits, save_split_manifest


def _stem_id(name: str) -> str:
    s = name
    for suf in (".nii.gz", ".nii", "_synthseg", "_ct", "_mr", "_t1"):
        if s.lower().endswith(suf):
            s = s[: -len(suf)]
    # Normalize trailing _synthseg / _ct even if chained
    s = re.sub(r"(_synthseg|_ct|_mr|_t1)+$", "", s, flags=re.IGNORECASE)
    return s


def _normalize_ct_brain_and_skull(hu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw CT Hounsfield Units into:
      - brain_ct in [0, 1] using dual soft-tissue/CSF emphasis (0..80 HU -> 0..0.85, bone -> 0.85..1.0)
      - skull_hu in [0, 1] encoding real bone density ([200..1600 HU]) for transcranial ray-tracing.
    """
    brain = np.clip((hu - (-10.0)) / 95.0, 0.0, 1.0) * 0.85
    bone_hi = np.clip((hu - 85.0) / 1000.0, 0.0, 1.0) * 0.15
    ct_norm = np.clip(brain + bone_hi, 0.0, 1.0).astype(np.float32)
    skull_norm = np.clip((hu - 200.0) / 1400.0, 0.0, 1.0).astype(np.float32)
    return ct_norm, skull_norm


def _process_cohort(
    cohort: str,
    ct_dir: Path,
    seg_dir: Path,
    out_dir: Path,
    grid_size: int,
    ct_pattern: str = "*.nii*",
    max_cases: int = 0,
) -> list[dict[str, Any]]:
    seg_by_id: dict[str, Path] = {}
    for p in sorted(seg_dir.rglob("*.nii*")):
        seg_by_id[_stem_id(p.name)] = p

    ct_files: list[tuple[str, Path]] = []
    for p in sorted(ct_dir.rglob(ct_pattern)):
        n = p.name.lower()
        if "seg" in n or "mask" in n or "_mr." in n:
            continue
        cid = _stem_id(p.name)
        if cid in seg_by_id:
            ct_files.append((cid, p))

    if max_cases > 0:
        ct_files = ct_files[:max_cases]
    print(f"[{cohort}] Matched {len(ct_files)} CT+SynthSeg pairs (segs={len(seg_by_id)})")

    vols_dir = out_dir / f"vols_{grid_size}"
    vols_dir.mkdir(parents=True, exist_ok=True)
    D = grid_size
    records: list[dict[str, Any]] = []

    for cid, ct_path in ct_files:
        try:
            ct_img = nib.load(ct_path)
            seg_img = nib.load(seg_by_id[cid])
            if ct_img.shape[:3] != seg_img.shape[:3] or not np.allclose(ct_img.affine, seg_img.affine, atol=1e-2):
                ct_in_seg = resample_from_to(ct_img, (seg_img.shape[:3], seg_img.affine), order=1, cval=-1000.0)
            else:
                ct_in_seg = ct_img
            hu_data = np.asarray(ct_in_seg.dataobj, dtype=np.float32)
            seg_data = np.asarray(seg_img.dataobj, dtype=np.int32)
            if hu_data.ndim == 4:
                hu_data = hu_data[..., 0]
            if seg_data.ndim == 4:
                seg_data = seg_data[..., 0]

            # Sanity-check HU range (real CT has air around -1000 HU and skull > +300 HU)
            if float(np.percentile(hu_data, 99.5)) < 150.0:
                print(f"  SKIP {cid}: not HU CT (p99.5={float(np.percentile(hu_data, 99.5)):.1f})")
                continue

            canon = canonicalize_to_ras_grid(
                hu_data, seg_data, seg_img.affine, out_shape=(D, D, D), pad_mm=14.0
            )
            # Re-sample raw HU onto exact same canonical cube without MRI p1..p99 clamping!
            hu_ras = nib.as_closest_canonical(nib.Nifti1Image(hu_data, seg_img.affine))
            hu_arr = np.asarray(hu_ras.dataobj, dtype=np.float32)
            zooms = np.linalg.norm(hu_ras.affine[:3, :3], axis=0)
            vox_mm = float(canon["voxel_mm"])
            cube_lo = canon["cube_lo_mm"]
            grid_1d = (np.arange(D, dtype=np.float64) + 0.5) * vox_mm
            gx, gy, gz = np.meshgrid(
                (cube_lo[0] + grid_1d) / zooms[0],
                (cube_lo[1] + grid_1d) / zooms[1],
                (cube_lo[2] + grid_1d) / zooms[2],
                indexing="ij",
            )
            hu_iso = ndimage.map_coordinates(
                hu_arr, np.stack([gx, gy, gz], axis=0), order=1, mode="constant", cval=-1000.0
            ).astype(np.float32)

            ct_norm, skull_hu = _normalize_ct_brain_and_skull(hu_iso)
            maps = build_acoustic_and_target_maps(canon["fs_seg"])
            vols = compute_exact_volumes_ml(maps["vent_seg"], vox_mm)
            tot_ml = float(vols[4])
            if tot_ml < 1.5 or tot_ml > 350.0:
                continue

            brain_vox = int(np.count_nonzero(canon["fs_seg"] > 0))
            brain_vol_ml = float(brain_vox * (vox_mm ** 3) / 1000.0)
            if brain_vol_ml < 400.0:
                continue
            vbr_pct = float(100.0 * tot_ml / max(brain_vol_ml, 1.0))

            # Replace synthetic skull shell in acoustic_seg with REAL CT bone voxels where skull_hu > 0.12!
            ac_seg = maps["acoustic_seg"].copy()
            real_bone = (skull_hu > 0.12) & (maps["vent_seg"] == 0) & (canon["fs_seg"] == 0)
            ac_seg[real_bone] = 11

            v3m = maps["vent_seg"] == 3
            if np.any(v3m):
                v3_spans = []
                for h in range(D):
                    for w in range(D):
                        xs = np.where(v3m[:, h, w])[0]
                        if xs.size > 0:
                            v3_spans.append((int(xs[-1] - xs[0]) + 1) * vox_mm)
                v3_width_mm = float(np.percentile(v3_spans, 95))
            else:
                v3_width_mm = 0.0

            sample_id = f"{cohort}__{cid}"
            npz_rel = f"vols_{D}/{sample_id}.npz"
            np.savez_compressed(
                out_dir / npz_rel,
                mri=ct_norm.astype(np.float16),  # stored under `mri` key for seamless loader compatibility
                ct=ct_norm.astype(np.float16),
                skull_hu=skull_hu.astype(np.float16),
                acoustic_seg=ac_seg,
                vent_seg=maps["vent_seg"],
                anchors=maps["anchor_masks"],
                voxel_mm=np.float32(vox_mm),
                volumes_ml=vols.astype(np.float32),
                v3_width_mm=np.float32(v3_width_mm),
                brain_vol_ml=np.float32(brain_vol_ml),
                vbr_pct=np.float32(vbr_pct),
                modality_id=np.int64(2),
            )
            ahash = hashlib.sha256(maps["vent_seg"][::4, ::4, ::4].tobytes()).hexdigest()[:16]
            records.append(
                {
                    "sample_id": sample_id,
                    "cohort": cohort,
                    "patient_id": f"{cohort}_{cid}",
                    "anatomy_hash": ahash,
                    "npz_rel": npz_rel,
                    "modality_id": 2,
                    "lv_left_ml": float(vols[0]),
                    "lv_right_ml": float(vols[1]),
                    "v3_ml": float(vols[2]),
                    "v4_ml": float(vols[3]),
                    "total_vent_ml": tot_ml,
                    "brain_vol_ml": round(brain_vol_ml, 1),
                    "vbr_pct": round(vbr_pct, 3),
                    "v3_width_mm": round(v3_width_mm, 2),
                }
            )
        except Exception as e:
            print(f"  WARN {cohort}/{cid}: {e}")
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Brain CT + Real Skull-HU store for UltraOink v0.7.")
    ap.add_argument(
        "--source",
        action="append",
        required=True,
        help="Repeatable spec `cohort:ct_dir:seg_dir` (e.g. cq500:/path/ct:/path/seg)",
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grid-size", type=int, default=96)
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_recs: list[dict[str, Any]] = []
    for spec in args.source:
        cohort, ct_d, seg_d = spec.split(":", 2)
        recs = _process_cohort(cohort, Path(ct_d), Path(seg_d), out_dir, args.grid_size)
        all_recs.extend(recs)
        print(f"  -> {cohort}: kept {len(recs)} valid CT volumes")

    manifest = build_zero_leakage_splits(all_recs, val_frac=0.12, test_frac=0.12, seed=args.seed)
    mpath = out_dir / f"manifest_ct_{args.grid_size}.json"
    save_split_manifest(manifest, mpath)
    vols = [r["total_vent_ml"] for r in all_recs]
    if vols:
        print(
            f"Saved CT store ({len(all_recs)} vols) -> {mpath} | "
            f"Vent vol range: {min(vols):.1f}..{max(vols):.1f} mL (median={np.median(vols):.1f}, "
            f"<10mL={sum(v<10 for v in vols)}, >35mL={sum(v>35 for v in vols)})"
        )
    print(json.dumps(manifest["audit"], indent=2))


if __name__ == "__main__":
    main()
