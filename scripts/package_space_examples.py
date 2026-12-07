#!/usr/bin/env python3
"""Package a permissively licensed (CC BY 4.0 / CC0 1.0), zero-leakage demo bundle for a Hugging Face Space.

Strictly selects ONLY `locked_test` or 100% unseen external cohorts spanning the full human lifespan
and pathology spectrum (5.8 mL slit ventricles -> 112.3 mL hydrocephalus):
  1. RESECT (CC BY 4.0, unseen Norwegian hospital pre-resection 3D iUS + paired MRI)
  2. ReMIND2Reg locked_test (CC BY 4.0, unseen Boston 3D iUS + paired MRI)
  3. Neonatal 3D Cranial US (CC BY 4.0, Zenodo 19593033, premature newborn longitudinal 3D .nrrd)
  4. Fetal Biometry 2D US locked_test (CC BY 4.0, Zenodo 8265464, pixel-calibrated 2D Trans-ventricular)
  5. Fetal Spina Bifida 3D MRI Atlas (CC0 1.0, GA25 & GA31 fetal hydrocephalus MRI)

Saves compact browser-friendly `.bin.gz` (float16 image + uint8 fov_mask + optional uint8 gt_seg)
alongside `examples_manifest.json` and `ATTRIBUTION.md` with exact DOIs and license notices.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage

from ultraoink.data.splits import load_split_manifest


def _write_gz_f16(arr: np.ndarray, path: Path) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = arr.astype("<f2").tobytes()
    with gzip.open(path, "wb", compresslevel=6) as f:
        f.write(raw)
    return round(path.stat().st_size / 1e6, 3)


def _write_gz_u8(arr: np.ndarray, path: Path) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = arr.astype(np.uint8).tobytes()
    with gzip.open(path, "wb", compresslevel=6) as f:
        f.write(raw)
    return round(path.stat().st_size / 1e6, 3)


def _pick_by_ids(recs: list[dict[str, Any]], substrings: list[str]) -> list[dict[str, Any]]:
    chosen = []
    for sub in substrings:
        hit = next((r for r in recs if sub in r.get("sample_id", "")), None)
        if hit is not None:
            chosen.append(hit)
    return chosen


def _canonicalize_nifti_mri(nii_path: Path, grid_size: int) -> tuple[np.ndarray, float]:
    img = nib.as_closest_canonical(nib.load(str(nii_path)))
    data = np.nan_to_num(img.get_fdata(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    pixdim = np.array(img.header.get_zooms()[:3], dtype=np.float32)
    fg = data > 0
    if fg.any():
        coords = np.where(fg)
        lo = np.array([c.min() for c in coords], dtype=np.float32)
        hi = np.array([c.max() for c in coords], dtype=np.float32)
    else:
        lo = np.zeros(3, dtype=np.float32)
        hi = np.array(data.shape, dtype=np.float32) - 1.0
    span_mm = float(np.max((hi - lo + 1.0) * pixdim)) + 12.0
    vox_mm = span_mm / float(grid_size)
    ctr = 0.5 * (lo + hi)
    grid_1d = np.linspace(-0.5 * (grid_size - 1), 0.5 * (grid_size - 1), grid_size, dtype=np.float32)
    gx, gy, gz = np.meshgrid(
        ctr[0] + grid_1d * (vox_mm / pixdim[0]),
        ctr[1] + grid_1d * (vox_mm / pixdim[1]),
        ctr[2] + grid_1d * (vox_mm / pixdim[2]),
        indexing="ij",
    )
    res = ndimage.map_coordinates(data, [gx, gy, gz], order=1, mode="constant", cval=0.0)
    vals = res[res > 1e-5]
    if vals.size > 32:
        p1, p99 = np.percentile(vals, [1.0, 99.5])
        res = np.clip((res - float(p1)) / max(float(p99 - p1), 1e-5), 0.0, 1.0) * (res > 1e-5)
    return res.astype(np.float32), float(vox_mm)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build permissive CC-BY/CC0 HF Space demo example bundle.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grid-size", type=int, default=96)
    ap.add_argument("--resect-dir", required=True)
    ap.add_argument("--resect-manifest", required=True)
    ap.add_argument("--remind-dir", required=True)
    ap.add_argument("--remind-manifest", required=True)
    ap.add_argument("--neonatal-dir", required=True)
    ap.add_argument("--fetal-2d-dir", required=True)
    ap.add_argument("--fetal-2d-manifest", required=True)
    ap.add_argument("--fetal-sb-dir", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ex_dir = out_dir / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    D = args.grid_size
    entries: list[dict[str, Any]] = []

    # 1. RESECT (CC BY 4.0, 100% unseen external Norwegian hospital)
    resect_recs = load_split_manifest(args.resect_manifest, split="locked_test", allow_locked_test=True)
    for r, tag in zip(
        _pick_by_ids(resect_recs, ["case012", "case017", "case026"]),
        [
            "Normal adult ventricles (32% US cone FOV)",
            "Mild ventriculomegaly (22% US cone FOV)",
            "Severe hydrocephalus (only 8% US cone FOV — whole-brain completion!)",
        ],
    ):
        z = np.load(Path(args.resect_dir) / r["npz_rel"])
        sid = r["sample_id"].split("__")[-1]
        sub = ex_dir / f"resect_{sid}"
        img_mb = _write_gz_f16(z["us"], sub / "us_f16.bin.gz")
        fov_mb = _write_gz_u8((z["fov_mask"] > 0.5).astype(np.uint8), sub / "fov_u8.bin.gz")
        mri_mb = _write_gz_f16(z["mri"], sub / "mri_f16.bin.gz")
        seg_mb = _write_gz_u8(z["vent_seg"], sub / "gt_vent_u8.bin.gz")
        entries.append(
            {
                "id": f"resect_{sid}",
                "title": f"Adult 3D Surgical US — RESECT {sid} ({tag})",
                "category": "adult_3d_us_external",
                "modality": "ultrasound",
                "modality_id": 1,
                "has_paired_mri": True,
                "dataset": "RESECT (St. Olavs University Hospital, Norway)",
                "license": "CC BY 4.0",
                "doi": "10.11582/2017.00004",
                "split": "external_locked_test",
                "grid_size": D,
                "voxel_mm": float(z["voxel_mm"]),
                "vent_fov_frac": float(r.get("vent_fov_frac", 0.0)),
                "gt_volumes_ml": [round(float(x), 2) for x in z["volumes_ml"]],
                "gt_v3_width_mm": round(float(z["v3_width_mm"]), 2),
                "files": {
                    "us_f16_gz": f"examples/resect_{sid}/us_f16.bin.gz",
                    "fov_u8_gz": f"examples/resect_{sid}/fov_u8.bin.gz",
                    "mri_f16_gz": f"examples/resect_{sid}/mri_f16.bin.gz",
                    "gt_vent_u8_gz": f"examples/resect_{sid}/gt_vent_u8.bin.gz",
                },
                "total_mb": round(img_mb + fov_mb + mri_mb + seg_mb, 3),
            }
        )

    # 2. ReMIND2Reg locked_test (CC BY 4.0, unseen Boston patients spanning 5.8 -> 112.3 mL)
    remind_recs = load_split_manifest(args.remind_manifest, split="locked_test", allow_locked_test=True)
    for r, tag in zip(
        _pick_by_ids(remind_recs, ["0014", "0030", "0060"]),
        [
            "Slit / compressed ventricles (5.8 mL mass effect)",
            "Normal-moderate adult ventricles (22.0 mL)",
            "Severe adult hydrocephalus (112.3 mL)",
        ],
    ):
        z = np.load(Path(args.remind_dir) / r["npz_rel"])
        sid = r["sample_id"].split("__")[1]
        sub = ex_dir / f"remind_{sid}"
        img_mb = _write_gz_f16(z["us"], sub / "us_f16.bin.gz")
        fov_mb = _write_gz_u8((z["fov_mask"] > 0.5).astype(np.uint8), sub / "fov_u8.bin.gz")
        mri_mb = _write_gz_f16(z["mri"], sub / "mri_f16.bin.gz")
        seg_mb = _write_gz_u8(z["vent_seg"], sub / "gt_vent_u8.bin.gz")
        entries.append(
            {
                "id": f"remind_{sid}",
                "title": f"Adult 3D Surgical US — ReMIND #{sid} ({tag})",
                "category": "adult_3d_us_locked_test",
                "modality": "ultrasound",
                "modality_id": 1,
                "has_paired_mri": True,
                "dataset": "ReMIND (Brigham & Women's Hospital / TCIA)",
                "license": "CC BY 4.0",
                "doi": "10.1038/s41597-024-03295-z",
                "split": "locked_test",
                "grid_size": D,
                "voxel_mm": float(z["voxel_mm"]),
                "vent_fov_frac": float(r.get("vent_fov_frac", 0.0)),
                "gt_volumes_ml": [round(float(x), 2) for x in z["volumes_ml"]],
                "gt_v3_width_mm": round(float(z["v3_width_mm"]), 2),
                "files": {
                    "us_f16_gz": f"examples/remind_{sid}/us_f16.bin.gz",
                    "fov_u8_gz": f"examples/remind_{sid}/fov_u8.bin.gz",
                    "mri_f16_gz": f"examples/remind_{sid}/mri_f16.bin.gz",
                    "gt_vent_u8_gz": f"examples/remind_{sid}/gt_vent_u8.bin.gz",
                },
                "total_mb": round(img_mb + fov_mb + mri_mb + seg_mb, 3),
            }
        )

    # 3. Real Neonatal 3D Transfontanellar US (CC BY 4.0, Zenodo 19593033 — raw .nrrd for Rust-WASM demo!)
    neo_dir = Path(args.neonatal_dir)
    for fname, title in [
        ("1_2013_11_08.nrrd", "Premature Newborn 3D Cranial US — Patient 1 Day 0 (baseline)"),
        ("1_2013_11_15.nrrd", "Premature Newborn 3D Cranial US — Patient 1 Day +7 (progressive hydrocephalus)"),
        ("4075542_2015_10_04.nrrd", "Premature Newborn 3D Cranial US — Patient 2"),
    ]:
        src = neo_dir / fname
        if src.is_file():
            dst = ex_dir / "neonatal_3d" / fname
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            entries.append(
                {
                    "id": f"neonatal_{src.stem}",
                    "title": title,
                    "category": "neonatal_3d_us_zero_shot",
                    "modality": "ultrasound",
                    "modality_id": 1,
                    "has_paired_mri": False,
                    "dataset": "3D Neonatal Transfontanellar Ultrasound (Zenodo 19593033)",
                    "license": "CC BY 4.0",
                    "doi": "10.5281/zenodo.19593033",
                    "split": "external_zero_shot",
                    "grid_size": D,
                    "files": {"raw_nrrd": f"examples/neonatal_3d/{fname}"},
                    "total_mb": round(dst.stat().st_size / 1e6, 3),
                }
            )

    # 4. Real 2D Fetal Trans-Ventricular US locked_test (CC BY 4.0, Zenodo 8265464)
    fet_recs = load_split_manifest(args.fetal_2d_manifest, split="locked_test", allow_locked_test=True)
    for r, tag in zip(
        _pick_by_ids(fet_recs, ["Patient00811", "Patient00826", "Patient00742"]),
        ["Small/normal fetal LV (6.5 mm²)", "Moderate fetal LV (51.7 mm²)", "Enlarged fetal LV (191.6 mm²)"],
    ):
        z = np.load(Path(args.fetal_2d_dir) / r["npz_rel"])
        sid = r["sample_id"]
        sub = ex_dir / sid
        img_mb = _write_gz_f16(z["img"], sub / "plane_f16.bin.gz")
        br_mb = _write_gz_u8(z["brain_mask"], sub / "brain_u8.bin.gz")
        lv_mb = _write_gz_u8(z["lv_mask"], sub / "gt_lv_u8.bin.gz")
        entries.append(
            {
                "id": sid,
                "title": f"Fetal 2D Trans-Ventricular US — {tag}",
                "category": "fetal_2d_us_locked_test",
                "modality": "ultrasound_2d",
                "modality_id": 1,
                "has_paired_mri": False,
                "dataset": "Fetal Head Biometry Ultrasound (Zenodo 8265464)",
                "license": "CC BY 4.0",
                "doi": "10.5281/zenodo.8265464",
                "split": "locked_test",
                "grid_size": D,
                "voxel_mm": float(z["voxel_mm"]),
                "gt_lv_area_mm2": round(float(z["lv_area_mm2"]), 2),
                "files": {
                    "plane_f16_gz": f"examples/{sid}/plane_f16.bin.gz",
                    "brain_u8_gz": f"examples/{sid}/brain_u8.bin.gz",
                    "gt_lv_u8_gz": f"examples/{sid}/gt_lv_u8.bin.gz",
                },
                "total_mb": round(img_mb + br_mb + lv_mb, 3),
            }
        )

    # 5. Fetal Spina Bifida 3D MRI Atlas (CC0 1.0 Public Domain)
    if args.fetal_sb_dir and Path(args.fetal_sb_dir).is_dir():
        sb_root = Path(args.fetal_sb_dir)
        for folder, label in [
            ("fetal_SB_atlas_GA25_notoperated", "Fetal Spina Bifida Hydrocephalus 3D MRI — GA 25w (CC0 Public Domain)"),
            ("fetal_SB_atlas_GA31_operated", "Fetal Spina Bifida Hydrocephalus 3D MRI — GA 31w (CC0 Public Domain)"),
        ]:
            cand_dir = sb_root / folder
            t2_cand = cand_dir / "srr.nii.gz" if (cand_dir / "srr.nii.gz").is_file() else (
                next((p for p in sorted(cand_dir.glob("*.nii*")) if all(x not in p.name.lower() for x in ("mask", "seg", "label", "lmk", "parc"))), None)
                if cand_dir.is_dir() else None
            )
            if t2_cand is not None:
                mri_can, vox_mm = _canonicalize_nifti_mri(t2_cand, D)
                sub = ex_dir / folder
                mri_mb = _write_gz_f16(mri_can, sub / "mri_f16.bin.gz")
                entries.append(
                    {
                        "id": folder,
                        "title": label,
                        "category": "fetal_3d_mri_cc0",
                        "modality": "mri",
                        "modality_id": 0,
                        "has_paired_mri": True,
                        "dataset": "Spatio-temporal Fetal Brain Atlas with Spina Bifida Aperta",
                        "license": "CC0 1.0",
                        "doi": "10.5281/zenodo.5524312",
                        "split": "public_atlas_cc0",
                        "grid_size": D,
                        "voxel_mm": round(vox_mm, 4),
                        "files": {"mri_f16_gz": f"examples/{folder}/mri_f16.bin.gz"},
                        "total_mb": mri_mb,
                    }
                )

    manifest = {
        "bundle_version": "0.5",
        "grid_size": D,
        "n_examples": len(entries),
        "licenses_included": sorted({e["license"] for e in entries}),
        "examples": entries,
    }
    (out_dir / "examples_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    attribution = """# Permissive Demo Examples — Attribution & Licensing

All bundled demonstration examples are drawn exclusively from **unseen external cohorts or quarantined `locked_test` splits** and are distributed under verified permissive open licenses (**CC BY 4.0** or **CC0 1.0**):

1. **RESECT (St. Olavs University Hospital, Norway)** — **CC BY 4.0**
   - Xiao, Y., Fortin, M., Unsgård, G., Rivaz, H., & Reinertsen, I. (2017). *REtroSpective Evaluation of Cerebral Tumors (RESECT): A clinical database of pre-operative MRI and intra-operative ultrasound in low-grade glioma surgeries.* Medical Physics. DOI: `10.11582/2017.00004`.
2. **ReMIND (Brigham & Women's Hospital / TCIA)** — **CC BY 4.0**
   - Juvekar, P., Dorent, R., Kögl, F., et al. (2024). *ReMIND: The Brain Resection Multimodal Imaging Database.* Scientific Data 11, 494. DOI: `10.1038/s41597-024-03295-z`.
3. **3D Neonatal Transfontanellar Ultrasound** — **CC BY 4.0**
   - Cervera Gontard, L. *Dataset of 3D ultrasound neuroimages and Supporting Info.* Zenodo DOI: `10.5281/zenodo.19593033`.
4. **Fetal Head Biometry 2D Ultrasound** — **CC BY 4.0**
   - Alzubaidi, M., et al. (2023). *Large-Scale Annotation Dataset for Fetal Head Biometry in Ultrasound Images.* Zenodo DOI: `10.5281/zenodo.8265464`.
5. **Spatio-temporal Atlas of the Developing Fetal Brain with Spina Bifida Aperta** — **CC0 1.0 Public Domain**
   - Fidon, L., et al. Zenodo DOI: `10.5281/zenodo.5524312`.
"""
    (out_dir / "ATTRIBUTION.md").write_text(attribution, encoding="utf-8")
    tot_mb = sum(e["total_mb"] for e in entries)
    print(f"SPACE_BUNDLE_OK: {len(entries)} examples ({tot_mb:.2f} MB total) -> {out_dir}")


if __name__ == "__main__":
    main()
