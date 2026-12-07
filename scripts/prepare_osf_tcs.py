#!/usr/bin/env python3
"""Download and prepare the OSF zdcjb Adult Transcranial Ultrasound (TCS) + MRI dataset.

Reference: Alizadeh, Collins, Kersten-Oertel, Xiao (Medical Physics 2025, doi:10.1002/mp.17666).
License: CC BY-NC-SA 4.0 (research training/evaluation only; excluded from CC-BY public Space demos).

Provides 8 healthy adult subjects with BOTH Left and Right 15 cm transcranial ultrasound volumes
(16 real adult 3D TCS volumes!) manually co-registered to T1w MRI via provided 4x4 alignment matrices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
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


def _osf_list(url: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    cur: str | None = url
    while cur:
        with urllib.request.urlopen(cur, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items.extend(data.get("data", []))
        cur = data.get("links", {}).get("next")
    return items


def download_osf_zdcjb_nifti(raw_dir: Path) -> None:
    """Download MRI-TCS Volumes/NIFTI/* from public OSF project `zdcjb`."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    root_items = _osf_list("https://api.osf.io/v2/nodes/zdcjb/files/osfstorage/")
    mri_tcs_folder = next((x for x in root_items if x["attributes"]["name"] == "MRI-TCS Volumes"), None)
    if mri_tcs_folder is None:
        raise RuntimeError("Could not locate 'MRI-TCS Volumes' folder in OSF zdcjb.")
    sub_items = _osf_list(mri_tcs_folder["relationships"]["files"]["links"]["related"]["href"])
    nifti_folder = next((x for x in sub_items if x["attributes"]["name"] == "NIFTI"), None)
    if nifti_folder is None:
        raise RuntimeError("Could not locate 'NIFTI' subfolder in OSF zdcjb.")

    subj_folders = _osf_list(nifti_folder["relationships"]["files"]["links"]["related"]["href"])
    for sf in subj_folders:
        if sf["attributes"]["kind"] != "folder":
            continue
        sname = sf["attributes"]["name"]
        sdir = raw_dir / sname
        sdir.mkdir(parents=True, exist_ok=True)
        files = _osf_list(sf["relationships"]["files"]["links"]["related"]["href"])
        for f in files:
            if f["attributes"]["kind"] != "file":
                continue
            fname = f["attributes"]["name"]
            dst = sdir / fname
            expected_sz = int(f["attributes"].get("size") or 0)
            if dst.is_file() and (expected_sz == 0 or dst.stat().st_size == expected_sz):
                continue
            dl_url = f["links"]["download"]
            print(f"  Downloading {sname}/{fname} ({expected_sz / 1e6:.2f} MB)...")
            urllib.request.urlretrieve(dl_url, dst)
    print(f"OSF zdcjb download complete -> {raw_dir}")


def _parse_4x4_matrix(mat_path: Path) -> np.ndarray:
    """Parse a 4x4 affine/rigid transform from text/xfm/mat file."""
    txt = mat_path.read_text(errors="ignore")
    nums = [float(x) for x in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", txt)]
    if len(nums) >= 16:
        return np.array(nums[-16:], dtype=np.float64).reshape(4, 4)
    if len(nums) >= 12:
        M = np.eye(4, dtype=np.float64)
        M[:3, :4] = np.array(nums[-12:], dtype=np.float64).reshape(3, 4)
        return M
    raise ValueError(f"Could not parse 4x4 matrix from {mat_path} (found {len(nums)} floats)")


def _normalize_us(us: np.ndarray, fov: np.ndarray) -> np.ndarray:
    fg = us[fov > 0.5]
    if fg.size < 16:
        return np.zeros_like(us, dtype=np.float32)
    p1, p99 = np.percentile(fg, [1.0, 99.5])
    return (np.clip((us - float(p1)) / max(float(p99 - p1), 1e-5), 0.0, 1.0) * (fov > 0.5)).astype(np.float32)


def _pick_best_transform_direction(
    us_img: nib.Nifti1Image,
    seg_img: nib.Nifti1Image,
    M: np.ndarray,
) -> tuple[nib.Nifti1Image, str]:
    """Automatically verify whether `M` maps US->MRI (`M @ A_us`), MRI->US (`inv(M) @ A_us`),
    or if US is already aligned (`A_us`) by maximizing brain overlap inside the US frustum."""
    brain_mask = np.asarray(seg_img.dataobj, dtype=np.int32) > 0
    us_arr = np.asarray(us_img.dataobj, dtype=np.float32)
    A_us = us_img.affine.astype(np.float64)

    cands = [
        ("M@A_us", M @ A_us),
        ("invM@A_us", np.linalg.inv(M) @ A_us),
        ("identity", A_us),
    ]
    best = None
    for tag, aff in cands:
        cand_img = nib.Nifti1Image(us_arr, aff)
        res = resample_from_to(cand_img, (seg_img.shape[:3], seg_img.affine), order=1, cval=0.0)
        fov = np.asarray(res.dataobj, dtype=np.float32) > 1e-4
        # Prefer high brain overlap AND non-degenerate US coverage inside intracranial vault
        ov = float(np.count_nonzero(fov & brain_mask)) / max(int(brain_mask.sum()), 1)
        prec = float(np.count_nonzero(fov & brain_mask)) / max(int(fov.sum()), 1)
        score = ov * (0.3 + 0.7 * prec)
        if best is None or score > best[0]:
            best = (score, tag, res)
    assert best is not None
    return best[2], best[1]


def build_osf_tcs_store(raw_dir: Path, seg_dir: Path, out_dir: Path, grid_size: int = 96) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    vols_dir = out_dir / f"vols_{grid_size}"
    vols_dir.mkdir(parents=True, exist_ok=True)
    D = grid_size

    records: list[dict[str, Any]] = []
    for sdir in sorted(raw_dir.glob("subj-*")):
        sname = sdir.name
        mri_cands = sorted(sdir.glob("*mri*.nii*"))
        seg_cands = sorted(seg_dir.glob(f"*{sname}*.nii*"))
        if not mri_cands or not seg_cands:
            print(f"  SKIP {sname}: missing MRI ({len(mri_cands)}) or SynthSeg ({len(seg_cands)})")
            continue
        mri_img = nib.load(mri_cands[0])
        seg_img = nib.load(seg_cands[0])
        seg_data = np.asarray(seg_img.dataobj, dtype=np.int32)
        mri_in_seg = (
            mri_img
            if mri_img.shape[:3] == seg_img.shape[:3]
            else resample_from_to(mri_img, (seg_img.shape[:3], seg_img.affine), order=1, cval=0.0)
        )
        mri_data = np.asarray(mri_in_seg.dataobj, dtype=np.float32)
        canon_mri = canonicalize_to_ras_grid(mri_data, seg_data, seg_img.affine, out_shape=(D, D, D), pad_mm=10.0)
        maps = build_acoustic_and_target_maps(canon_mri["fs_seg"])
        vox_mm = float(canon_mri["voxel_mm"])
        vols = compute_exact_volumes_ml(maps["vent_seg"], vox_mm)

        # Compute V3 transverse width
        v3m = maps["vent_seg"] == 3
        if np.any(v3m):
            v3_spans = [
                (int(xs[-1] - xs[0]) + 1) * vox_mm
                for h in range(D)
                for w in range(D)
                if (xs := np.where(v3m[:, h, w])[0]).size > 0
            ]
            v3_width_mm = float(np.percentile(v3_spans, 95))
        else:
            v3_width_mm = 0.0

        for side in ("Left", "Right"):
            us_cands = sorted(sdir.glob(f"*US-{side}*.nii*")) + sorted(sdir.glob(f"*us-{side.lower()}*.nii*"))
            mat_cands = sorted(sdir.glob(f"*transf*{side.lower()}*")) + sorted(sdir.glob(f"*transf*{side}*"))
            if not us_cands:
                continue
            us_img = nib.load(us_cands[0])
            if mat_cands:
                M = _parse_4x4_matrix(mat_cands[0])
                us_in_seg, dir_tag = _pick_best_transform_direction(us_img, seg_img, M)
            else:
                us_in_seg = resample_from_to(us_img, (seg_img.shape[:3], seg_img.affine), order=1, cval=0.0)
                dir_tag = "raw"

            us_data = np.asarray(us_in_seg.dataobj, dtype=np.float32)
            us_ras = nib.as_closest_canonical(nib.Nifti1Image(us_data, seg_img.affine))
            us_arr = np.asarray(us_ras.dataobj, dtype=np.float32)
            zooms = np.linalg.norm(us_ras.affine[:3, :3], axis=0)
            cube_lo = canon_mri["cube_lo_mm"]
            grid_1d = (np.arange(D, dtype=np.float64) + 0.5) * vox_mm
            gx, gy, gz = np.meshgrid(
                (cube_lo[0] + grid_1d) / zooms[0],
                (cube_lo[1] + grid_1d) / zooms[1],
                (cube_lo[2] + grid_1d) / zooms[2],
                indexing="ij",
            )
            us_raw_iso = ndimage.map_coordinates(
                us_arr, np.stack([gx, gy, gz], axis=0), order=1, mode="constant", cval=0.0
            ).astype(np.float32)
            fov_mask = (us_raw_iso > 1e-4).astype(np.float32)
            fov_cov = float(fov_mask.mean())
            if fov_cov < 0.01:
                print(f"  SKIP {sname}/{side}: tiny overlap ({fov_cov:.4f})")
                continue
            us_norm = _normalize_us(us_raw_iso, fov_mask)
            vent_mask = maps["vent_seg"] > 0
            fov_bool = fov_mask > 0.5
            vent_fov_frac = float((vent_mask & fov_bool).sum() / max(int(vent_mask.sum()), 1))
            in_v = vent_mask & fov_bool
            in_bg = (~vent_mask) & fov_bool
            csf_contrast = (
                float(np.median(us_norm[in_bg]) - np.median(us_norm[in_v]))
                if int(in_v.sum()) >= 20 and int(in_bg.sum()) >= 50
                else float("nan")
            )
            print(
                f"  [{sname} {side:5s}] dir={dir_tag:9s} fov={100*fov_cov:4.1f}% vent_fov={100*vent_fov_frac:4.1f}% "
                f"tot={vols[4]:5.1f}mL V3w={v3_width_mm:4.1f}mm csf_contrast={csf_contrast:+.3f}"
            )

            sample_id = f"osf_tcs__{sname}__{side.lower()}"
            npz_rel = f"vols_{D}/{sample_id}.npz"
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
            ahash = hashlib.sha256(maps["vent_seg"][::4, ::4, ::4].tobytes()).hexdigest()[:16]
            records.append(
                {
                    "sample_id": sample_id,
                    "cohort": "osf_tcs",
                    "license": "CC-BY-NC-SA-4.0",
                    "patient_id": f"osf_tcs_{sname}",
                    "anatomy_hash": ahash,
                    "npz_rel": npz_rel,
                    "side": side.lower(),
                    "lv_left_ml": float(vols[0]),
                    "lv_right_ml": float(vols[1]),
                    "v3_ml": float(vols[2]),
                    "v4_ml": float(vols[3]),
                    "total_vent_ml": float(vols[4]),
                    "v3_width_mm": round(v3_width_mm, 2),
                    "fov_cov": round(fov_cov, 4),
                    "vent_fov_frac": round(vent_fov_frac, 4),
                    "csf_contrast": None if np.isnan(csf_contrast) else round(csf_contrast, 4),
                    "voxel_aligned": bool((not np.isnan(csf_contrast)) and (csf_contrast > 0.02) and (vent_fov_frac >= 0.05)),
                }
            )

    # Keep 100% of OSF zdcjb as external transcranial validation/benchmark (split=val or locked_test)
    manifest = build_zero_leakage_splits(
        records, val_frac=0.0, test_frac=1.0, seed=20261207, external_test_cohorts={"osf_tcs"}
    )
    mpath = out_dir / f"manifest_osf_tcs_{D}.json"
    save_split_manifest(manifest, mpath)
    print(f"Saved OSF Adult Transcranial US store ({len(records)} volumes) -> {mpath}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--seg-dir", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--grid-size", type=int, default=96)
    ap.add_argument("--download-only", action="store_true")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    download_osf_zdcjb_nifti(raw_dir)
    if args.download_only:
        return
    if not args.seg_dir or not args.out_dir:
        raise SystemExit("Provide --seg-dir and --out-dir unless --download-only is set.")
    build_osf_tcs_store(raw_dir, Path(args.seg_dir), Path(args.out_dir), grid_size=args.grid_size)


if __name__ == "__main__":
    main()
