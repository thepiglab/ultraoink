#!/usr/bin/env python3
"""Zero-shot clinical evaluation of UltraOink3D on real 2D Fetal Trans-Ventricular Ultrasound.

Embeds pixel-calibrated 2D fetal brain ultrasound planes (with ground-truth Brain + CSP + LV masks
and physical `Pixel in mm`) as a physically scaled thin axial slab inside UltraOink3D's canonical
3D box, measuring zero-shot Lateral Ventricle (LV) 2D overlap & predicted fetal ventricular volumes!
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from ultraoink.models.ultraoink3d import UltraOink3D, UltraOinkConfig


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--img-dir", required=True, help="Directory with Trans-ventricular PNG images")
    ap.add_argument("--mask-zip", required=True, help="Path to Trans-ventricular-segmentation-mask.zip")
    ap.add_argument("--pixel-csv", required=True, help="Path to Trans-ventricular-Pixel-Size.csv")
    ap.add_argument("--grid-size", type=int, default=96)
    ap.add_argument("--max-images", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = UltraOink3D(UltraOinkConfig(**ckpt["model_cfg"])).to(device).eval()
    model.load_state_dict(ckpt["state_dict"], strict=True)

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
    dices, pred_vols, lv_areas_mm2, anechoic_hits = [], [], [], []

    with zipfile.ZipFile(args.mask_zip, "r") as zf:
        members = [m for m in sorted(zf.namelist()) if m.startswith("SegmentationClass/") and m.endswith(".png")]
        for m in members:
            fname = Path(m).name
            if fname not in img_by_name or fname not in px_mm:
                continue
            mask_rgb = np.array(Image.open(io.BytesIO(zf.read(m))).convert("RGB"))
            # Labelmap: Brain=(255,0,0), CSP=(0,255,0), LV=(0,0,255)
            lv_gt = (mask_rgb[..., 2] > 180) & (mask_rgb[..., 0] < 80)
            brain_gt = (mask_rgb[..., 0] > 180) | lv_gt | (mask_rgb[..., 1] > 180)
            if lv_gt.sum() < 20 or brain_gt.sum() < 200:
                continue

            img_g = np.array(Image.open(img_by_name[fname]).convert("L"), dtype=np.float32)
            if img_g.shape != lv_gt.shape:
                img_g = np.array(Image.fromarray(img_g).resize((lv_gt.shape[1], lv_gt.shape[0]), Image.BILINEAR), dtype=np.float32)

            ps = px_mm[fname]
            ys, xs = np.where(brain_gt)
            span_mm = max((ys.max() - ys.min() + 1) * ps, (xs.max() - xs.min() + 1) * ps) + 12.0
            vox_mm = float(span_mm / float(D))

            # Crop centered on fetal head and resize to (D, D)
            cy, cx = 0.5 * (ys.min() + ys.max()), 0.5 * (xs.min() + xs.max())
            half_px = 0.5 * span_mm / ps
            gy = np.linspace(cy - half_px, cy + half_px, D)
            gx = np.linspace(cx - half_px, cx + half_px, D)
            yy, xx = np.meshgrid(gy, gx, indexing="ij")
            img_2d = ndimage.map_coordinates(img_g, [yy, xx], order=1, mode="constant", cval=0.0)
            lv_2d = ndimage.map_coordinates(lv_gt.astype(np.float32), [yy, xx], order=0, mode="constant", cval=0.0) > 0.5
            br_2d = ndimage.map_coordinates(brain_gt.astype(np.float32), [yy, xx], order=0, mode="constant", cval=0.0) > 0.5

            fg = img_2d[br_2d]
            if fg.size < 32:
                continue
            p1, p99 = np.percentile(fg, [1.0, 99.5])
            img_norm = np.clip((img_2d - float(p1)) / max(float(p99 - p1), 1e-5), 0.0, 1.0) * br_2d

            # Embed 2D trans-ventricular axial plane as a 3-voxel thin central axial slab in RAS (D, H, W)
            vol = np.zeros((D, D, D), dtype=np.float32)
            fov = np.zeros((D, D, D), dtype=np.float32)
            mid_z = D // 2
            for dz in (-1, 0, 1):
                vol[:, :, mid_z + dz] = img_norm
                fov[:, :, mid_z + dz] = br_2d.astype(np.float32)

            us_t = torch.from_numpy(vol).view(1, 1, D, D, D).to(device, dtype=torch.float32)
            fov_t = torch.from_numpy(fov).view(1, 1, D, D, D).to(device, dtype=torch.float32)
            vox_t = torch.tensor([vox_mm], dtype=torch.float32, device=device)
            mod_t = torch.ones(1, dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(us_t, fov_t, vox_t, mod_t)

            pred_lv_2d = (out["full_logits"][0].argmax(dim=0)[:, :, mid_z].cpu().numpy() > 0) & br_2d
            inter = int((pred_lv_2d & lv_2d).sum())
            denom = int(pred_lv_2d.sum()) + int(lv_2d.sum())
            dice = (2.0 * inter / denom) if denom > 0 else 0.0
            dices.append(dice)
            pred_vols.append(float(out["pred_vol_ml"][0, 4].float().item()))
            lv_areas_mm2.append(float(lv_gt.sum() * ps * ps))
            if pred_lv_2d.sum() > 3:
                anechoic_hits.append(float(img_norm[pred_lv_2d].mean() < img_norm[br_2d & (~pred_lv_2d)].mean()))
            if len(dices) >= args.max_images:
                break

    res = {
        "ckpt": str(args.ckpt),
        "n_evaluated": len(dices),
        "mean_2d_lv_dice": float(np.mean(dices)) if dices else 0.0,
        "median_2d_lv_dice": float(np.median(dices)) if dices else 0.0,
        "mean_pred_total_vol_ml": float(np.mean(pred_vols)) if pred_vols else 0.0,
        "corr_lv_area_vs_pred_vol": float(np.corrcoef(lv_areas_mm2, pred_vols)[0, 1]) if len(dices) >= 5 else 0.0,
        "anechoic_frac": float(np.mean(anechoic_hits)) if anechoic_hits else 0.0,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Fetal 2D US ({res['n_evaluated']} scans): LV_Dice={res['mean_2d_lv_dice']:.3f} | Area-vs-Vol r={res['corr_lv_area_vs_pred_vol']:+.3f} | pred_vol={res['mean_pred_total_vol_ml']:.1f}mL | anechoic={res['anechoic_frac']:.1%}")


if __name__ == "__main__":
    main()
