#!/usr/bin/env python3
"""Prepare canonical isotropic 3D MRI + 12-class acoustic store with zero-leakage splits.

Reads Rust `ultraoink-vol` morphometry JSONL + cohort MRI/SynthSeg directory map,
builds a cryptographically audited patient-disjoint & anatomy-hash-deduplicated
train / val / locked_test split manifest, and saves compact canonical `.npz` files.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from ultraoink.data.labels import (
    build_acoustic_and_target_maps,
    canonicalize_to_ras_grid,
    compute_exact_volumes_ml,
)
from ultraoink.data.splits import build_zero_leakage_splits, save_split_manifest


def _extract_patient_id(cohort: str, stem: str) -> str:
    """Canonicalize per-cohort patient ID so repeat sessions/modalities stay grouped."""
    s = stem
    for suf in ("_synthseg", "_seg", "_T1w", "-T1", "_T1", "_t1w", "_mr", "_mri", "_dwi", "_adc"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    if cohort == "ixi":
        m = re.match(r"^(IXI\d+)", s)
        return m.group(1) if m else s
    if cohort == "nki":
        m = re.match(r"^(A\d+)", s)
        return m.group(1) if m else s
    if cohort == "sunyatsen":
        # e.g., pituitary-tumor__sub-20
        return s
    if cohort == "synthrad2023":
        # e.g., 1BA001, 1BB179, 1BC017
        return s.split("_")[0]
    if cohort.startswith("remind"):
        m = re.search(r"(\d{3,4})", s)
        return f"remind_{m.group(1)}" if m else s
    if cohort.startswith("resect"):
        m = re.search(r"(Case\d+)", s, re.IGNORECASE)
        return m.group(1).lower() if m else s
    return s


def _match_mri_for_seg(seg_path: Path, mri_index: dict[str, Path], cohort: str) -> Path | None:
    stem = seg_path.name
    for ext in (".nii.gz", ".nii"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
    base = stem[:-9] if stem.endswith("_synthseg") else stem

    # Direct stem match
    if base in mri_index:
        return mri_index[base]
    # Try common MRI suffixes
    for cand in (base + "_T1w", base + "_mr", base + "_t1", base + "-T1"):
        if cand in mri_index:
            return mri_index[cand]
    # Sun Yat-sen convention: "<group>__<sub-XX>" -> "<group>/<sub-XX>/...T1..."
    if "__" in base:
        grp, sub = base.split("__", 1)
        for p in mri_index.values():
            parts = p.parts
            if grp in parts and sub in parts:
                return p
    # SynthRAD2023 convention: "<id>/mr.nii.gz"
    for p in mri_index.values():
        if p.parent.name == base and ("mr" in p.name.lower() or "t1" in p.name.lower()):
            return p
    return None


def _index_mri_dir(mri_dir: Path, cohort: str) -> dict[str, Path]:
    idx: dict[str, Path] = {}
    for p in sorted(mri_dir.rglob("*.nii*")):
        name = p.name.lower()
        # Skip CTs, masks, or segmentations inside mixed directories
        if any(bad in name for bad in ("ct.", "_ct_", "ct_", "mask", "synthseg", "label", "seg.")):
            continue
        stem = p.name
        for ext in (".nii.gz", ".nii"):
            if stem.endswith(ext):
                stem = stem[: -len(ext)]
        idx[stem] = p
        if cohort == "synthrad2023" and p.name.startswith("mr."):
            idx[p.parent.name] = p
        if cohort == "sunyatsen":
            # Keep full relative key for unambiguous lookup
            idx[str(p.relative_to(mri_dir))] = p
    return idx


def _process_one(task: dict[str, Any]) -> dict[str, Any]:
    out_npz = Path(task["npz_path"])
    if out_npz.exists() and not task["overwrite"]:
        z = np.load(out_npz)
        return {
            **task["meta"],
            "npz_rel": task["npz_rel"],
            "canon_voxel_mm": float(z["voxel_mm"]),
            "canon_volumes_ml": z["volumes_ml"].tolist(),
            "status": "cached",
        }

    mri_img = nib.load(task["mri_path"])
    seg_img = nib.load(task["seg_path"])
    mri_data = np.asarray(mri_img.dataobj, dtype=np.float32)
    seg_data = np.asarray(seg_img.dataobj, dtype=np.int32)
    if mri_data.ndim == 4:
        mri_data = mri_data[..., 0]

    # Use seg affine if shapes match; otherwise resample MRI onto seg grid first
    if mri_data.shape != seg_data.shape:
        from nibabel.processing import resample_from_to

        mri_res = resample_from_to(mri_img, (seg_img.shape[:3], seg_img.affine), order=1)
        mri_data = np.asarray(mri_res.dataobj, dtype=np.float32)

    canon = canonicalize_to_ras_grid(
        mri_data,
        seg_data,
        seg_img.affine,
        out_shape=(task["grid_size"], task["grid_size"], task["grid_size"]),
        pad_mm=10.0,
    )
    maps = build_acoustic_and_target_maps(canon["fs_seg"])
    canon_vols = compute_exact_volumes_ml(maps["vent_seg"], float(canon["voxel_mm"]))

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        mri=canon["mri"],  # float16 [D,H,W]
        acoustic_seg=maps["acoustic_seg"],  # uint8 [D,H,W]
        vent_seg=maps["vent_seg"],  # uint8 [D,H,W]
        anchors=maps["anchor_masks"],  # uint8 [3,D,H,W]
        voxel_mm=np.float32(canon["voxel_mm"]),
        volumes_ml=canon_vols.astype(np.float32),
        native_volumes_ml=np.array(
            [
                task["meta"]["lv_left_ml"],
                task["meta"]["lv_right_ml"],
                task["meta"]["v3_ml"],
                task["meta"]["v4_ml"],
                task["meta"]["total_vent_ml"],
            ],
            dtype=np.float32,
        ),
        v3_width_mm=np.float32(task["meta"]["v3_width_mm"]),
    )

    return {
        **task["meta"],
        "npz_rel": task["npz_rel"],
        "canon_voxel_mm": float(canon["voxel_mm"]),
        "canon_volumes_ml": canon_vols.tolist(),
        "status": "built",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build canonical 3D MRI + acoustic store with zero-leakage splits.")
    ap.add_argument("--cohorts-json", required=True, help="JSON mapping cohort -> {mri_dir, seg_dir}")
    ap.add_argument("--rust-metrics", required=True, help="JSONL produced by ultraoink-vol")
    ap.add_argument("--out-dir", required=True, help="Output store directory")
    ap.add_argument("--grid-size", type=int, default=96, help="Isotropic cubic grid size (default 96)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    vols_dir = out_dir / f"vols_{args.grid_size}"
    vols_dir.mkdir(parents=True, exist_ok=True)

    with open(args.cohorts_json, "r", encoding="utf-8") as f:
        cohorts_cfg: dict[str, dict[str, str]] = json.load(f)

    # Index MRIs per cohort and map seg dirs
    mri_indexes: dict[str, dict[str, Path]] = {}
    seg_roots: dict[str, Path] = {}
    for coh, cfg in cohorts_cfg.items():
        mri_indexes[coh] = _index_mri_dir(Path(cfg["mri_dir"]), coh)
        seg_roots[coh] = Path(cfg["seg_dir"]).resolve()
        print(f"Indexed cohort '{coh}': {len(mri_indexes[coh])} candidate MRIs")

    # Load Rust morphometry JSONL
    tasks: list[dict[str, Any]] = []
    skipped_qc = 0
    skipped_nomri = 0
    with open(args.rust_metrics, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            if not m.get("qc_ok", False):
                skipped_qc += 1
                continue
            seg_p = Path(m["path"]).resolve()
            # Match cohort by seg_root prefix
            cohort = None
            for coh, sroot in seg_roots.items():
                try:
                    seg_p.relative_to(sroot)
                    cohort = coh
                    break
                except ValueError:
                    continue
            if cohort is None:
                continue

            mri_p = _match_mri_for_seg(seg_p, mri_indexes[cohort], cohort)
            if mri_p is None:
                skipped_nomri += 1
                continue

            stem = seg_p.name
            for ext in (".nii.gz", ".nii"):
                if stem.endswith(ext):
                    stem = stem[: -len(ext)]
            pid = _extract_patient_id(cohort, stem)
            sample_id = f"{cohort}__{stem}"
            npz_rel = f"vols_{args.grid_size}/{cohort}/{sample_id}.npz"
            tasks.append(
                {
                    "mri_path": str(mri_p),
                    "seg_path": str(seg_p),
                    "npz_path": str(out_dir / npz_rel),
                    "npz_rel": npz_rel,
                    "grid_size": args.grid_size,
                    "overwrite": args.overwrite,
                    "meta": {
                        "sample_id": sample_id,
                        "cohort": cohort,
                        "patient_id": pid,
                        "anatomy_hash": m["anatomy_hash"],
                        "lv_left_ml": float(m["lv_left_ml"]),
                        "lv_right_ml": float(m["lv_right_ml"]),
                        "v3_ml": float(m["v3_ml"]),
                        "v4_ml": float(m["v4_ml"]),
                        "total_vent_ml": float(m["total_vent_ml"]),
                        "icv_ml": float(m["icv_ml"]),
                        "v3_width_mm": float(m["v3_width_mm"]),
                        "evans_index_proxy": float(m["evans_index_proxy"]),
                    },
                }
            )

    print(
        f"Matched {len(tasks)} QC-passed MRI+SynthSeg pairs "
        f"(skipped_qc={skipped_qc}, skipped_no_mri={skipped_nomri}). Converting..."
    )

    records: list[dict[str, Any]] = []
    errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_process_one, t): t["meta"]["sample_id"] for t in tasks}
        for i, fut in enumerate(as_completed(futs), start=1):
            sid = futs[fut]
            try:
                rec = fut.result()
                records.append(rec)
            except Exception as exc:
                errors += 1
                print(f"ERROR {sid}: {exc}")
            if i % 100 == 0 or i == len(tasks):
                print(f"Progress: {i}/{len(tasks)} (ok={len(records)}, err={errors})")

    records.sort(key=lambda r: r["sample_id"])
    manifest = build_zero_leakage_splits(
        records,
        val_frac=0.125,
        test_frac=0.125,
        seed=args.seed,
    )
    manifest_path = out_dir / f"manifest_{args.grid_size}.json"
    save_split_manifest(manifest, manifest_path)
    print(f"Saved zero-leakage manifest to {manifest_path}")
    print(json.dumps(manifest["audit"], indent=2))


if __name__ == "__main__":
    main()
