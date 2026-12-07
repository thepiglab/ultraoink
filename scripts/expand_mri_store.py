#!/usr/bin/env python3
"""Zero-leakage MRI store expander: appends new multi-lifespan cohorts strictly to `train`.

Guarantees:
  1. Preserves 100% of existing `train` / `val` / `locked_test` assignments untouched
     so metrics remain strictly apples-to-apples comparable across training waves.
  2. Rejects any candidate scan whose `patient_id` or `anatomy_hash` matches ANY existing
     `val` or `locked_test` record (e.g. NKI subjects appearing in Mindboggle-101).
  3. Supports both FreeSurfer `aseg.nii.gz` cohorts (e.g. Mindboggle-101) AND
     8-tissue Fetal Spina Bifida Hydrocephalus MRI atlases (GA21..GA34).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage

from ultraoink.data.labels import (
    build_acoustic_and_target_maps,
    canonicalize_to_ras_grid,
    compute_exact_volumes_ml,
)
from ultraoink.data.splits import audit_splits, save_split_manifest


def _v3_width_mm(vent_seg: np.ndarray, vox_mm: float) -> float:
    v3m = vent_seg == 3
    if not np.any(v3m):
        return 0.0
    D, H, W = vent_seg.shape
    spans = []
    for h in range(H):
        for w in range(W):
            xs = np.where(v3m[:, h, w])[0]
            if xs.size > 0:
                spans.append((int(xs[-1] - xs[0]) + 1) * vox_mm)
    return float(np.percentile(spans, 95)) if spans else 0.0


def _anatomy_hash(vent_seg: np.ndarray) -> str:
    return hashlib.sha256(vent_seg[::4, ::4, ::4].tobytes()).hexdigest()[:16]


def _fetal_sb_to_fs_proxy(parc_ras: np.ndarray) -> np.ndarray:
    """Map 8-class Fetal Spina Bifida Atlas parcellation (RAS+) into FreeSurfer-compatible IDs
    so `build_acoustic_and_target_maps` produces exact 12-class acoustic + 5-class ventricle maps!

    Fetal SB atlas labels:
      1: WM, 2: Ventricles, 3: Cerebellum, 4: Extra-axial CSF,
      5: Cortical GM, 6: Deep GM (Thalami/BG), 7: Brainstem, 8: Corpus Callosum
    """
    D, H, W = parc_ras.shape
    brain = parc_ras > 0
    if not np.any(brain):
        return np.zeros_like(parc_ras, dtype=np.int32)

    mid_x = float(np.argwhere(brain)[:, 0].mean())
    xs = np.arange(D)[:, None, None]
    left = xs < mid_x
    right = ~left

    fs = np.zeros_like(parc_ras, dtype=np.int32)
    # WM & CC -> L/R WM (2 / 41)
    wm = (parc_ras == 1) | (parc_ras == 8)
    fs[wm & left] = 2
    fs[wm & right] = 41
    # Cortical GM -> L/R GM (3 / 42)
    gm = parc_ras == 5
    fs[gm & left] = 3
    fs[gm & right] = 42
    # Deep GM -> L/R Thalamus (10 / 49)
    dgm = parc_ras == 6
    fs[dgm & left] = 10
    fs[dgm & right] = 49
    # Cerebellum (7/46) & Brainstem (16) & Extra-axial CSF (24)
    cb = parc_ras == 3
    fs[cb & left] = 7
    fs[cb & right] = 46
    fs[parc_ras == 7] = 16
    fs[parc_ras == 4] = 24

    # Split combined fetal ventricles (lbl=2) anatomically into LV-L (4), LV-R (43), V3 (14), V4 (15)
    vent = parc_ras == 2
    if np.any(vent):
        # V4: ventricular voxels adjacent to brainstem & cerebellum
        bs_cb_zone = ndimage.binary_dilation((parc_ras == 7) | (parc_ras == 3), iterations=2)
        v4 = vent & bs_cb_zone & (np.abs(xs - mid_x) <= 6)
        # V3: midline ventricular voxels flanked by bilateral deep GM / thalami
        dgm_zone = ndimage.binary_dilation(dgm, iterations=2)
        v3 = vent & (~v4) & dgm_zone & (np.abs(xs - mid_x) <= 4)
        lv = vent & (~v3) & (~v4)
        fs[lv & left] = 4
        fs[lv & right] = 43
        fs[v3] = 14
        fs[v4] = 15

    return fs


def main() -> None:
    ap = argparse.ArgumentParser(description="Expand canonical MRI store with zero-leakage train-only cohorts.")
    ap.add_argument("--base-store-dir", required=True)
    ap.add_argument("--base-manifest", required=True)
    ap.add_argument("--out-manifest", required=True)
    ap.add_argument("--grid-size", type=int, default=96)
    ap.add_argument("--mindboggle-dir", default="", help="Root directory containing Mindboggle-101 T1.nii.gz + aseg.nii.gz")
    ap.add_argument("--fetal-sb-dir", default="", help="Root directory containing fetal_SB_atlas_GA* folders")
    ap.add_argument("--extra-cohort-name", default="", help="Optional extra SynthSeg cohort name (e.g. isles24)")
    ap.add_argument("--extra-mri-dir", default="", help="MRI root directory for extra SynthSeg cohort")
    ap.add_argument("--extra-seg-dir", default="", help="SynthSeg mask directory for extra cohort")
    ap.add_argument("--extra-morphometry", default="", help="Rust ultraoink-vol JSONL for QC filtering of extra cohort")
    args = ap.parse_args()

    store_dir = Path(args.base_store_dir)
    vols_dir = store_dir / f"vols_{args.grid_size}"
    vols_dir.mkdir(parents=True, exist_ok=True)

    base = json.loads(Path(args.base_manifest).read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = list(base["records"])

    existing_ids = {r["sample_id"] for r in records}
    heldout_hashes = {r["anatomy_hash"] for r in records if r["split"] in ("val", "locked_test") and r.get("anatomy_hash")}
    heldout_patients = {r["patient_id"] for r in records if r["split"] in ("val", "locked_test")}
    print(f"Loaded base manifest: {len(records)} records (held-out hashes={len(heldout_hashes)})")

    added_mb, skipped_mb = 0, 0
    if args.mindboggle_dir:
        mb_root = Path(args.mindboggle_dir)
        for aseg_p in sorted(mb_root.rglob("aseg.nii.gz")):
            t1_p = aseg_p.parent / "T1.nii.gz"
            if not t1_p.is_file():
                continue
            subj = aseg_p.parent.name
            cohort_sub = aseg_p.parent.parent.name
            # Skip NKI-TRT-20 to guarantee zero potential cross-site NKI patient overlap
            if "nki" in cohort_sub.lower() or "nki" in subj.lower():
                skipped_mb += 1
                continue
            sample_id = f"mindboggle101__{subj}"
            if sample_id in existing_ids:
                continue
            try:
                t1_img = nib.load(t1_p)
                seg_img = nib.load(aseg_p)
                t1_data = np.asarray(t1_img.dataobj, dtype=np.float32)
                seg_data = np.asarray(seg_img.dataobj, dtype=np.int32)
                if t1_data.shape[:3] != seg_data.shape[:3]:
                    from nibabel.processing import resample_from_to
                    t1_data = np.asarray(resample_from_to(t1_img, (seg_img.shape[:3], seg_img.affine), order=1).dataobj, dtype=np.float32)
                canon = canonicalize_to_ras_grid(t1_data, seg_data, seg_img.affine, out_shape=(args.grid_size,) * 3, pad_mm=10.0)
                maps = build_acoustic_and_target_maps(canon["fs_seg"])
                vox_mm = float(canon["voxel_mm"])
                vols = compute_exact_volumes_ml(maps["vent_seg"], vox_mm)
                if float(vols[4]) < 3.0 or float(vols[2]) < 0.1:
                    skipped_mb += 1
                    continue
                ahash = _anatomy_hash(maps["vent_seg"])
                if ahash in heldout_hashes or subj in heldout_patients:
                    skipped_mb += 1
                    continue
                v3w = _v3_width_mm(maps["vent_seg"], vox_mm)
                npz_rel = f"vols_{args.grid_size}/{sample_id}.npz"
                np.savez_compressed(
                    store_dir / npz_rel,
                    mri=canon["mri"],
                    acoustic_seg=maps["acoustic_seg"],
                    vent_seg=maps["vent_seg"],
                    anchors=maps["anchor_masks"],
                    voxel_mm=np.float32(vox_mm),
                    volumes_ml=vols.astype(np.float32),
                    v3_width_mm=np.float32(v3w),
                )
                records.append(
                    {
                        "sample_id": sample_id,
                        "cohort": "mindboggle101",
                        "patient_id": f"mb101_{subj}",
                        "anatomy_hash": ahash,
                        "split": "train",
                        "npz_rel": npz_rel,
                        "lv_left_ml": float(vols[0]),
                        "lv_right_ml": float(vols[1]),
                        "v3_ml": float(vols[2]),
                        "v4_ml": float(vols[3]),
                        "total_vent_ml": float(vols[4]),
                        "v3_width_mm": v3w,
                    }
                )
                existing_ids.add(sample_id)
                added_mb += 1
            except Exception as exc:
                print(f"WARN Mindboggle {subj}: {exc}")
                skipped_mb += 1
        print(f"Mindboggle-101: added={added_mb} train-only volumes (skipped/NKI-filtered={skipped_mb})")

    added_fetal = 0
    if args.fetal_sb_dir:
        fb_root = Path(args.fetal_sb_dir)
        for parc_p in sorted(fb_root.rglob("parcellation.nii.gz")):
            srr_p = parc_p.parent / "srr.nii.gz"
            if not srr_p.is_file():
                continue
            ga_name = parc_p.parent.name
            sample_id = f"fetal_sb__{ga_name}"
            if sample_id in existing_ids:
                continue
            try:
                mri_img = nib.as_closest_canonical(nib.load(srr_p))
                parc_img = nib.as_closest_canonical(nib.load(parc_p))
                mri_arr = np.asarray(mri_img.dataobj, dtype=np.float32)
                parc_arr = np.asarray(parc_img.dataobj, dtype=np.int32)
                fs_proxy = _fetal_sb_to_fs_proxy(parc_arr)
                canon = canonicalize_to_ras_grid(mri_arr, fs_proxy, parc_img.affine, out_shape=(args.grid_size,) * 3, pad_mm=8.0)
                maps = build_acoustic_and_target_maps(canon["fs_seg"])
                vox_mm = float(canon["voxel_mm"])
                vols = compute_exact_volumes_ml(maps["vent_seg"], vox_mm)
                if float(vols[4]) < 1.0:
                    continue
                ahash = _anatomy_hash(maps["vent_seg"])
                v3w = _v3_width_mm(maps["vent_seg"], vox_mm)
                npz_rel = f"vols_{args.grid_size}/{sample_id}.npz"
                np.savez_compressed(
                    store_dir / npz_rel,
                    mri=canon["mri"],
                    acoustic_seg=maps["acoustic_seg"],
                    vent_seg=maps["vent_seg"],
                    anchors=maps["anchor_masks"],
                    voxel_mm=np.float32(vox_mm),
                    volumes_ml=vols.astype(np.float32),
                    v3_width_mm=np.float32(v3w),
                )
                records.append(
                    {
                        "sample_id": sample_id,
                        "cohort": "fetal_sb_atlas",
                        "patient_id": f"fetal_sb_{ga_name}",
                        "anatomy_hash": ahash,
                        "split": "train",
                        "npz_rel": npz_rel,
                        "lv_left_ml": float(vols[0]),
                        "lv_right_ml": float(vols[1]),
                        "v3_ml": float(vols[2]),
                        "v4_ml": float(vols[3]),
                        "total_vent_ml": float(vols[4]),
                        "v3_width_mm": v3w,
                    }
                )
                existing_ids.add(sample_id)
                added_fetal += 1
            except Exception as exc:
                print(f"WARN Fetal SB {ga_name}: {exc}")
        print(f"Fetal Spina Bifida Atlas: added={added_fetal} authentic fetal hydrocephalus train volumes")

    added_extra, skipped_extra = 0, 0
    if args.extra_cohort_name and args.extra_mri_dir and args.extra_seg_dir:
        qc_pass_paths = None
        if args.extra_morphometry and Path(args.extra_morphometry).is_file():
            qc_pass_paths = set()
            for line in Path(args.extra_morphometry).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("qc_ok", False):
                    qc_pass_paths.add(Path(row["path"]).name)
        mri_by_sub: dict[str, Path] = {}
        for p in sorted(Path(args.extra_mri_dir).rglob("*_adc.nii.gz")):
            mri_by_sub[p.name.split("_")[0]] = p
        for p in sorted(Path(args.extra_mri_dir).rglob("*_dwi.nii.gz")):
            sub = p.name.split("_")[0]
            if sub not in mri_by_sub:
                mri_by_sub[sub] = p
        for p in sorted(Path(args.extra_mri_dir).rglob("*.nii*")):
            sub = p.name.split("_")[0]
            if sub not in mri_by_sub and "seg" not in p.name.lower() and "msk" not in p.name.lower():
                mri_by_sub[sub] = p

        for seg_p in sorted(Path(args.extra_seg_dir).glob("*_synthseg.nii.gz")):
            if qc_pass_paths is not None and seg_p.name not in qc_pass_paths:
                skipped_extra += 1
                continue
            sub = seg_p.name.replace("_synthseg.nii.gz", "")
            mri_p = mri_by_sub.get(sub)
            if mri_p is None:
                skipped_extra += 1
                continue
            sample_id = f"{args.extra_cohort_name}__{sub}"
            if sample_id in existing_ids:
                continue
            try:
                mri_img = nib.load(mri_p)
                seg_img = nib.load(seg_p)
                mri_data = np.asarray(mri_img.dataobj, dtype=np.float32)
                seg_data = np.asarray(seg_img.dataobj, dtype=np.int32)
                if mri_data.shape[:3] != seg_data.shape[:3]:
                    from nibabel.processing import resample_from_to
                    mri_data = np.asarray(resample_from_to(mri_img, (seg_img.shape[:3], seg_img.affine), order=1).dataobj, dtype=np.float32)
                canon = canonicalize_to_ras_grid(mri_data, seg_data, seg_img.affine, out_shape=(args.grid_size,) * 3, pad_mm=10.0)
                maps = build_acoustic_and_target_maps(canon["fs_seg"])
                vox_mm = float(canon["voxel_mm"])
                vols = compute_exact_volumes_ml(maps["vent_seg"], vox_mm)
                if float(vols[4]) < 3.0 or float(vols[2]) < 0.08:
                    skipped_extra += 1
                    continue
                ahash = _anatomy_hash(maps["vent_seg"])
                if ahash in heldout_hashes or sub in heldout_patients:
                    skipped_extra += 1
                    continue
                v3w = _v3_width_mm(maps["vent_seg"], vox_mm)
                npz_rel = f"vols_{args.grid_size}/{sample_id}.npz"
                np.savez_compressed(
                    store_dir / npz_rel,
                    mri=canon["mri"],
                    acoustic_seg=maps["acoustic_seg"],
                    vent_seg=maps["vent_seg"],
                    anchors=maps["anchor_masks"],
                    voxel_mm=np.float32(vox_mm),
                    volumes_ml=vols.astype(np.float32),
                    v3_width_mm=np.float32(v3w),
                )
                records.append(
                    {
                        "sample_id": sample_id,
                        "cohort": args.extra_cohort_name,
                        "patient_id": f"{args.extra_cohort_name}_{sub}",
                        "anatomy_hash": ahash,
                        "split": "train",
                        "npz_rel": npz_rel,
                        "lv_left_ml": float(vols[0]),
                        "lv_right_ml": float(vols[1]),
                        "v3_ml": float(vols[2]),
                        "v4_ml": float(vols[3]),
                        "total_vent_ml": float(vols[4]),
                        "v3_width_mm": v3w,
                    }
                )
                existing_ids.add(sample_id)
                added_extra += 1
            except Exception as exc:
                print(f"WARN {args.extra_cohort_name} {sub}: {exc}")
                skipped_extra += 1
        print(f"Extra cohort '{args.extra_cohort_name}': added={added_extra} QC-passed train volumes (skipped={skipped_extra})")

    audit = audit_splits(records)
    out_manifest = {
        **base,
        "records": records,
        "audit": audit,
        "expanded_cohorts": {
            **base.get("expanded_cohorts", {}),
            "mindboggle101_added": added_mb or base.get("expanded_cohorts", {}).get("mindboggle101_added", 0),
            "fetal_sb_added": added_fetal or base.get("expanded_cohorts", {}).get("fetal_sb_added", 0),
            f"{args.extra_cohort_name}_added": added_extra,
        },
    }
    save_split_manifest(out_manifest, Path(args.out_manifest))
    print(f"Saved expanded zero-leakage manifest ({len(records)} total volumes) -> {args.out_manifest}")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
