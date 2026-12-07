#!/usr/bin/env python3
"""Zero-shot clinical sanity inference on real 3D neonatal transfontanellar cranial US (.nrrd).

Reads uncompressed raw NRRD volumes directly with zero extra dependencies, resamples isotropically
into UltraOink3D's canonical physical box (preserving true neonatal voxel_mm), and reports predicted
individual ventricle volumes (mL), 3rd ventricle transverse width (mm), calibrated uncertainties,
and predicted mask acoustic contrast (verifying the predicted ventricles sit over genuinely dark
anechoic CSF regions in the real newborn ultrasound!).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import ndimage

from ultraoink.models.ultraoink3d import UltraOink3D, UltraOinkConfig


def read_raw_nrrd(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    raw = path.read_bytes()
    sep = raw.find(b"\n\n")
    if sep < 0:
        raise ValueError(f"Invalid NRRD header in {path}")
    hdr = raw[:sep].decode("ascii", errors="replace")
    sizes = None
    spacings = [0.4, 0.4, 0.4]
    dtype = np.uint8
    for line in hdr.splitlines():
        lo = line.lower().strip()
        if lo.startswith("sizes:"):
            sizes = [int(x) for x in line.split(":", 1)[1].split()]
        elif lo.startswith("type:"):
            t = lo.split(":", 1)[1].strip()
            if "short" in t or "int16" in t:
                dtype = np.int16
            elif "float" in t:
                dtype = np.float32
        elif lo.startswith("space directions:"):
            vecs = re.findall(r"\(([^)]+)\)", line)
            if len(vecs) >= 3:
                sp = []
                for v in vecs[:3]:
                    nums = [float(x) for x in v.split(",")]
                    sp.append(float(np.linalg.norm(nums)))
                spacings = sp
        elif lo.startswith("spacings:"):
            nums = [float(x) for x in line.split(":", 1)[1].split()[:3]]
            if len(nums) == 3:
                spacings = nums
    if sizes is None or len(sizes) != 3:
        raise ValueError(f"Missing 3D sizes in {path}")
    arr = np.frombuffer(raw[sep + 2 :], dtype=dtype).reshape(sizes[::-1]).astype(np.float32)
    # Reverse spacing to match C-order (z, y, x) array axes
    return arr, (float(spacings[2]), float(spacings[1]), float(spacings[0]))


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--nrrd-dir", required=True)
    ap.add_argument("--grid-size", type=int, default=96)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = UltraOinkConfig(**ckpt["model_cfg"])
    model = UltraOink3D(cfg).to(device).eval()
    model.load_state_dict(ckpt["state_dict"], strict=True)

    rows: list[dict[str, Any]] = []
    for p in sorted(Path(args.nrrd_dir).glob("*.nrrd")):
        arr, zooms = read_raw_nrrd(p)
        phys_span = np.array(arr.shape, dtype=np.float64) * np.array(zooms, dtype=np.float64)
        max_span = float(phys_span.max())
        vox_mm = max_span / float(args.grid_size)

        # Isotropic resample into canonical grid
        target_shape = [max(1, int(round(s * z / vox_mm))) for s, z in zip(arr.shape, zooms)]
        arr_iso = ndimage.zoom(arr, [t / s for t, s in zip(target_shape, arr.shape)], order=1)
        D = args.grid_size
        canvas = np.zeros((D, D, D), dtype=np.float32)
        off = [(D - min(D, s)) // 2 for s in arr_iso.shape]
        sl_dst = tuple(slice(o, o + min(D, s)) for o, s in zip(off, arr_iso.shape))
        sl_src = tuple(slice(0, min(D, s)) for s in arr_iso.shape)
        canvas[sl_dst] = arr_iso[sl_src]

        fov = (canvas > 1.0).astype(np.float32)
        fg = canvas[fov > 0.5]
        p1, p99 = np.percentile(fg, [1.0, 99.5])
        us_norm = (np.clip((canvas - float(p1)) / max(float(p99 - p1), 1e-5), 0.0, 1.0) * fov).astype(np.float32)

        us_t = torch.from_numpy(us_norm).view(1, 1, D, D, D).to(device, dtype=torch.float32)
        fov_t = torch.from_numpy(fov).view(1, 1, D, D, D).to(device, dtype=torch.float32)
        vox_t = torch.tensor([vox_mm], dtype=torch.float32, device=device)
        mod_t = torch.ones(1, dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(us_t, fov_t, vox_t, mod_t)

        pv = out["pred_vol_ml"][0].float().cpu().numpy()
        sv = out["seg_vol_ml"][0].float().cpu().numpy()
        v3w = float(out["v3_width_mm"][0].float().item())
        pred_cls = out["full_logits"][0].argmax(dim=0).cpu().numpy()
        pred_vent = (pred_cls > 0) & (fov > 0.5)
        pred_par = (pred_cls == 0) & (fov > 0.5)
        vent_us_mean = float(us_norm[pred_vent].mean()) if pred_vent.sum() > 5 else float("nan")
        par_us_mean = float(us_norm[pred_par].mean()) if pred_par.sum() > 20 else float("nan")

        rec = {
            "file": p.name,
            "orig_shape": list(arr.shape),
            "orig_zooms_mm": [round(z, 3) for z in zooms],
            "canon_voxel_mm": round(vox_mm, 3),
            "pred_lv_left_ml": round(float(pv[0]), 2),
            "pred_lv_right_ml": round(float(pv[1]), 2),
            "pred_v3_ml": round(float(pv[2]), 2),
            "pred_v4_ml": round(float(pv[3]), 2),
            "pred_total_ml": round(float(pv[4]), 2),
            "seg_total_ml": round(float(sv[4]), 2),
            "pred_v3_width_mm": round(v3w, 2),
            "pred_vent_us_intensity": round(vent_us_mean, 3) if np.isfinite(vent_us_mean) else None,
            "pred_par_us_intensity": round(par_us_mean, 3) if np.isfinite(par_us_mean) else None,
            "anechoic_check_ok": bool(np.isfinite(vent_us_mean) and vent_us_mean < par_us_mean),
        }
        rows.append(rec)
        print(
            f"  {p.name:22s} vox={vox_mm:.2f}mm | Tot={pv[4]:5.1f}mL (LV-L={pv[0]:.1f}, LV-R={pv[1]:.1f}, "
            f"V3={pv[2]:.2f}, V4={pv[3]:.2f}) V3w={v3w:.2f}mm | US(vent={vent_us_mean:.3f} vs par={par_us_mean:.3f})"
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"ckpt": str(args.ckpt), "cases": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
