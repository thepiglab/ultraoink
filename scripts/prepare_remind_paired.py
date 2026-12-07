#!/usr/bin/env python3
"""Prepare real paired 3D brain MRI + 3D ultrasound volumes (ReMIND2Reg / RESECT) in canonical space.

Maps each real 3D ultrasound sweep directly into the exact canonical isotropic RAS+ intracranial
box defined by its paired pre-operative MRI + SynthSeg mask, preserving:
  - exact physical `voxel_mm`
  - exact real 3D ultrasound `fov_mask` (nonzero acoustic frustum)
  - exact MRI gold-standard 4-ventricle mask & physical volumes (mL) + 3rd ventricle width (mm)
  - zero-leakage patient-disjoint splits (`train` / `val` / `locked_test`).
"""

from __future__ import annotations

import argparse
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


def _canonical_case_id(name: str) -> str:
    # Handle ReMIND2Reg_0051_0000.nii.gz -> 0051, Case12-US-before.nii.gz -> Case12
    m = re.search(r"ReMIND2Reg_(\d{3,4})", name, re.IGNORECASE)
    if m:
        return m.group(1)
    m_case = re.search(r"Case[_-]?(\d{1,4})", name, re.IGNORECASE)
    if m_case:
        return f"case{int(m_case.group(1)):03d}"
    m2 = re.search(r"(\d{3,4})", name)
    return m2.group(1) if m2 else name


def _is_remind2reg_us(name: str) -> bool:
    return bool(re.search(r"ReMIND2Reg_\d+_0000\.nii", name, re.IGNORECASE))


def _is_remind2reg_mri(name: str) -> bool:
    return bool(re.search(r"ReMIND2Reg_\d+_000[12]\.nii", name, re.IGNORECASE))


def _normalize_us(us: np.ndarray, fov: np.ndarray) -> np.ndarray:
    fg = us[fov > 0.5]
    if fg.size < 16:
        return np.zeros_like(us, dtype=np.float32)
    p1, p99 = np.percentile(fg, [1.0, 99.5])
    denom = max(float(p99 - p1), 1e-5)
    out = np.clip((us - float(p1)) / denom, 0.0, 1.0)
    return (out * (fov > 0.5)).astype(np.float32)


def _parse_mni_tag_landmarks(tag_path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Parse an MNI `.tag` 2-volume landmark file into (pts_vol1 [N,3], pts_vol2 [N,3]) in world mm."""
    if not tag_path.is_file():
        return None
    pts1, pts2 = [], []
    for line in tag_path.read_text(errors="ignore").splitlines():
        if '"' not in line:
            continue
        nums = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", line)
        if len(nums) >= 6:
            vals = [float(x) for x in nums[:6]]
            pts1.append(vals[:3])
            pts2.append(vals[3:6])
    if len(pts1) < 4:
        return None
    return np.asarray(pts1, dtype=np.float64), np.asarray(pts2, dtype=np.float64)


def _fit_rigid_kabsch(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Solve 4x4 rigid transform T such that (T @ [src, 1]^T)[:3] ~= dst."""
    cs = src.mean(axis=0)
    cd = dst.mean(axis=0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = cd - R @ cs
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _apply_resect_landmarks_if_available(
    us_img: nib.Nifti1Image,
    mri_img: nib.Nifti1Image,
    us_path: Path,
) -> tuple[nib.Nifti1Image, float, float]:
    """If an expert MNI `*-MRI-beforeUS.tag` landmark file sits beside `us_path`, rigidly
    align the ultrasound world affine into MRI world space and return (aligned_us, tre_before, tre_after)."""
    case_dir = us_path.parent.parent
    tag_cands = sorted((case_dir / "Landmarks").glob("*MRI-beforeUS*.tag"))
    if not tag_cands:
        return us_img, float("nan"), float("nan")
    parsed = _parse_mni_tag_landmarks(tag_cands[0])
    if parsed is None:
        return us_img, float("nan"), float("nan")
    p_mri, p_us = parsed
    # Verify volume-1 vs volume-2 ordering by checking which point cloud lies inside US bounding box
    us_corners = np.array(
        [[i, j, k, 1.0] for i in (0, us_img.shape[0] - 1) for j in (0, us_img.shape[1] - 1) for k in (0, us_img.shape[2] - 1)],
        dtype=np.float64,
    )
    us_world = (us_img.affine @ us_corners.T)[:3].T
    us_lo, us_hi = us_world.min(axis=0) - 5.0, us_world.max(axis=0) + 5.0
    in1 = int(np.all((p_mri >= us_lo) & (p_mri <= us_hi), axis=1).sum())
    in2 = int(np.all((p_us >= us_lo) & (p_us <= us_hi), axis=1).sum())
    if in1 > in2:
        p_mri, p_us = p_us, p_mri

    tre_before = float(np.linalg.norm(p_mri - p_us, axis=1).mean())
    T = _fit_rigid_kabsch(p_us, p_mri)
    p_aligned = (T[:3, :3] @ p_us.T).T + T[:3, 3]
    tre_after = float(np.linalg.norm(p_mri - p_aligned, axis=1).mean())
    new_affine = T @ us_img.affine.astype(np.float64)
    aligned_us = nib.Nifti1Image(np.asarray(us_img.dataobj, dtype=np.float32), new_affine)
    return aligned_us, tre_before, tre_after


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare paired real 3D ultrasound + MRI ventricle benchmark.")
    ap.add_argument("--us-dir", required=True, help="Directory containing 3D ultrasound NIfTI files")
    ap.add_argument("--mri-dir", required=True, help="Directory containing paired pre-op MRI NIfTI files")
    ap.add_argument("--seg-dir", required=True, help="Directory containing SynthSeg masks for paired MRIs")
    ap.add_argument("--cohort", default="remind2reg")
    ap.add_argument("--us-substring", default="", help="Optional case-insensitive substring filter for US files (e.g. 'us-before')")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grid-size", type=int, default=96)
    ap.add_argument("--external-locked-test", action="store_true", help="Reserve 100% of this cohort as locked_test")
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    vols_dir = out_dir / f"vols_{args.grid_size}"
    vols_dir.mkdir(parents=True, exist_ok=True)

    # Index segs, MRIs, and US volumes by canonical numeric/case ID
    seg_by_id: dict[str, Path] = {}
    for p in sorted(Path(args.seg_dir).rglob("*.nii*")):
        seg_by_id[_canonical_case_id(p.name)] = p

    mri_by_id: dict[str, Path] = {}
    for p in sorted(Path(args.mri_dir).rglob("*.nii*")):
        n = p.name.lower()
        if "seg" in n or "mask" in n:
            continue
        if _is_remind2reg_mri(p.name):
            cid = _canonical_case_id(p.name)
            # Prefer _0001 (ceT1) over _0002 (T2)
            if cid not in mri_by_id or "_0001." in n:
                mri_by_id[cid] = p
        elif "us" not in n and not _is_remind2reg_us(p.name):
            cid = _canonical_case_id(p.name)
            if cid not in mri_by_id or "t1" in n:
                mri_by_id[cid] = p

    us_files: list[tuple[str, Path]] = []
    us_sub = args.us_substring.lower().strip()
    for p in sorted(Path(args.us_dir).rglob("*.nii*")):
        n = p.name.lower()
        if "seg" in n or "mask" in n:
            continue
        if us_sub:
            if us_sub in n:
                us_files.append((_canonical_case_id(p.name), p))
        elif _is_remind2reg_us(p.name) or "us" in n or "ultrasound" in str(p).lower():
            us_files.append((_canonical_case_id(p.name), p))

    print(f"[{args.cohort}] Found segs={len(seg_by_id)}, mris={len(mri_by_id)}, us={len(us_files)}")

    records: list[dict[str, Any]] = []
    for cid, us_path in us_files:
        if cid not in seg_by_id or cid not in mri_by_id:
            continue
        seg_img = nib.load(seg_by_id[cid])
        mri_img = nib.load(mri_by_id[cid])
        us_img = nib.load(us_path)
        us_img, tre_before, tre_after = _apply_resect_landmarks_if_available(us_img, mri_img, us_path)
        if not np.isnan(tre_before):
            print(f"  [{cid}] Landmark rigid align: TRE {tre_before:.2f} mm -> {tre_after:.2f} mm")

        # Resample real 3D US directly onto the paired MRI SynthSeg world space via world affines
        us_in_seg = resample_from_to(us_img, (seg_img.shape[:3], seg_img.affine), order=1, cval=0.0)
        us_data = np.asarray(us_in_seg.dataobj, dtype=np.float32)
        seg_data = np.asarray(seg_img.dataobj, dtype=np.int32)
        mri_in_seg = (
            mri_img
            if mri_img.shape[:3] == seg_img.shape[:3]
            else resample_from_to(mri_img, (seg_img.shape[:3], seg_img.affine), order=1, cval=0.0)
        )
        mri_data = np.asarray(mri_in_seg.dataobj, dtype=np.float32)

        # Canonicalize MRI + seg, and apply exact same RAS canonical cube to US!
        canon_mri = canonicalize_to_ras_grid(
            mri_data, seg_data, seg_img.affine, out_shape=(args.grid_size,) * 3, pad_mm=10.0
        )
        canon_us = canonicalize_to_ras_grid(
            us_data, seg_data, seg_img.affine, out_shape=(args.grid_size,) * 3, pad_mm=10.0
        )

        # Re-normalize US strictly over its nonzero frustum (before canonicalize_to_ras_grid brain norm)
        us_ras = nib.as_closest_canonical(nib.Nifti1Image(us_data, seg_img.affine))
        seg_ras = nib.as_closest_canonical(nib.Nifti1Image(seg_data.astype(np.int32), seg_img.affine))
        us_arr = np.asarray(us_ras.dataobj, dtype=np.float32)
        seg_arr = np.asarray(seg_ras.dataobj, dtype=np.int32)
        zooms = np.linalg.norm(seg_ras.affine[:3, :3], axis=0)
        D = args.grid_size
        vox_mm = float(canon_mri["voxel_mm"])
        cube_lo = canon_mri["cube_lo_mm"]
        grid_1d = (np.arange(D, dtype=np.float64) + 0.5) * vox_mm
        gx, gy, gz = np.meshgrid(
            (cube_lo[0] + grid_1d) / zooms[0],
            (cube_lo[1] + grid_1d) / zooms[1],
            (cube_lo[2] + grid_1d) / zooms[2],
            indexing="ij",
        )
        coords = np.stack([gx, gy, gz], axis=0)
        us_raw_iso = ndimage.map_coordinates(us_arr, coords, order=1, mode="constant", cval=0.0).astype(np.float32)
        fov_mask = (us_raw_iso > 1e-4).astype(np.float32)
        fov_cov = float(fov_mask.mean())
        if fov_cov < 0.01:
            print(f"SKIP {us_path.name}: tiny US overlap in MRI space ({fov_cov:.4f})")
            continue

        us_norm = _normalize_us(us_raw_iso, fov_mask)
        maps = build_acoustic_and_target_maps(canon_mri["fs_seg"])
        vols = compute_exact_volumes_ml(maps["vent_seg"], vox_mm)
        if float(vols[4]) < 2.0:
            print(f"SKIP {us_path.name}: SynthSeg failed / missed ventricles in cropped MRI (tot={float(vols[4]):.2f} mL)")
            continue

        # Compute 3rd ventricle width in canonical RAS space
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

        # Check what fraction of total ventricles falls inside the real US FOV + physical CSF contrast QC
        vent_mask = maps["vent_seg"] > 0
        fov_bool = fov_mask > 0.5
        vent_fov_frac = float((vent_mask & fov_bool).sum() / max(int(vent_mask.sum()), 1))
        in_v = vent_mask & fov_bool
        in_bg = (~vent_mask) & fov_bool
        if int(in_v.sum()) >= 20 and int(in_bg.sum()) >= 50:
            csf_contrast = float(np.median(us_norm[in_bg]) - np.median(us_norm[in_v]))
        else:
            csf_contrast = float("nan")
        voxel_aligned = bool((not np.isnan(csf_contrast)) and (csf_contrast > 0.03) and (vent_fov_frac >= 0.05))

        stem = us_path.name.replace(".nii.gz", "").replace(".nii", "")
        sample_id = f"{args.cohort}__{cid}__{stem}"
        npz_rel = f"vols_{args.grid_size}/{sample_id}.npz"
        np.savez_compressed(
            out_dir / npz_rel,
            us=us_norm.astype(np.float16),
            fov_mask=fov_mask.astype(np.float16),
            mri=canon_mri["mri"],
            acoustic_seg=maps["acoustic_seg"],
            vent_seg=maps["vent_seg"],
            anchors=maps["anchor_masks"],
            voxel_mm=np.float32(vox_mm),
            volumes_ml=vols.astype(np.float32),
            v3_width_mm=np.float32(v3_width_mm),
        )

        # Hash ventricular geometry for duplicate safety check
        import hashlib
        ahash = hashlib.sha256(maps["vent_seg"][::4, ::4, ::4].tobytes()).hexdigest()[:16]

        records.append(
            {
                "sample_id": sample_id,
                "cohort": args.cohort,
                "patient_id": f"{args.cohort}_{cid}",
                "anatomy_hash": ahash,
                "npz_rel": npz_rel,
                "lv_left_ml": float(vols[0]),
                "lv_right_ml": float(vols[1]),
                "v3_ml": float(vols[2]),
                "v4_ml": float(vols[3]),
                "total_vent_ml": float(vols[4]),
                "v3_width_mm": v3_width_mm,
                "fov_cov": fov_cov,
                "vent_fov_frac": vent_fov_frac,
                "csf_contrast": None if np.isnan(csf_contrast) else round(csf_contrast, 4),
                "voxel_aligned": voxel_aligned,
                "tre_before_mm": None if np.isnan(tre_before) else round(tre_before, 2),
                "tre_after_mm": None if np.isnan(tre_after) else round(tre_after, 2),
            }
        )

    ext = {args.cohort} if args.external_locked_test else set()
    # For real paired data: 40% adapt_train (reserved/optional), 30% val (zero-shot dev), 30% locked_test
    manifest = build_zero_leakage_splits(
        records,
        val_frac=0.30,
        test_frac=0.30,
        seed=args.seed,
        external_test_cohorts=ext,
    )
    mpath = out_dir / f"manifest_{args.cohort}_{args.grid_size}.json"
    save_split_manifest(manifest, mpath)
    print(f"Saved paired real-US manifest ({len(records)} volumes) -> {mpath}")
    print(json.dumps(manifest["audit"], indent=2))


if __name__ == "__main__":
    main()
