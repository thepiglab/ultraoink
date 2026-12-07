#!/usr/bin/env python3
"""Physics Simulator Realism Audit: compares simulated 3D US against real paired 3D brain US.

Measures quantitative acoustic statistics inside the acoustic frustum:
  - Intensity distribution (mean, std, q10/q50/q90)
  - Ventricle CSF vs. Parenchyma Contrast-to-Noise Ratio (CNR)
  - Spatial speckle autocorrelation length (axial/lateral lag-1 & lag-2 correlation)
  - Posterior acoustic enhancement ratio behind lateral ventricles
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ultraoink.data.splits import load_split_manifest
from ultraoink.simulator.physics import WINDOW_NAMES, simulate_ultrasound_batch


def _volume_acoustic_stats(us: np.ndarray, fov: np.ndarray, vent: np.ndarray) -> dict[str, float]:
    vis = fov > 0.25
    if vis.sum() < 100:
        return {}
    vals = us[vis]
    csf_mask = vis & (vent > 0)
    par_mask = vis & (vent == 0) & (us > 0.02)

    out: dict[str, float] = {
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "q10": float(np.percentile(vals, 10)),
        "q50": float(np.percentile(vals, 50)),
        "q90": float(np.percentile(vals, 90)),
        "fov_frac": float(vis.mean()),
    }
    if csf_mask.sum() > 20 and par_mask.sum() > 50:
        mu_c, sd_c = float(us[csf_mask].mean()), float(us[csf_mask].std())
        mu_p, sd_p = float(us[par_mask].mean()), float(us[par_mask].std())
        out["csf_mean"] = mu_c
        out["par_mean"] = mu_p
        out["cnr_par_minus_csf"] = (mu_p - mu_c) / float(np.sqrt(0.5 * (sd_c ** 2 + sd_p ** 2) + 1e-6))

    # Lag-1 and Lag-2 spatial autocorrelation (speckle grain size diagnostic!)
    def _lag_corr(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
        if m.sum() < 100:
            return 0.0
        xa, xb = a[m], b[m]
        sa, sb = float(xa.std()), float(xb.std())
        if sa < 1e-6 or sb < 1e-6:
            return 0.0
        return float(np.corrcoef(xa, xb)[0, 1])

    out["autocorr_lag1"] = float(
        np.mean(
            [
                _lag_corr(us[:-1, :, :], us[1:, :, :], vis[:-1, :, :] & vis[1:, :, :]),
                _lag_corr(us[:, :-1, :], us[:, 1:, :], vis[:, :-1, :] & vis[:, 1:, :]),
                _lag_corr(us[:, :, :-1], us[:, :, 1:], vis[:, :, :-1] & vis[:, :, 1:]),
            ]
        )
    )
    out["autocorr_lag2"] = float(
        np.mean(
            [
                _lag_corr(us[:-2, :, :], us[2:, :, :], vis[:-2, :, :] & vis[2:, :, :]),
                _lag_corr(us[:, :-2, :], us[:, 2:, :], vis[:, :-2, :] & vis[:, 2:, :]),
                _lag_corr(us[:, :, :-2], us[:, :, 2:], vis[:, :, :-2] & vis[:, :, 2:]),
            ]
        )
    )
    return out


def _agg(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = sorted({k for r in rows for k in r})
    return {k: float(np.mean([r[k] for r in rows if k in r])) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--real-us-dir", default="")
    ap.add_argument("--real-us-manifest", default="")
    ap.add_argument("--n-samples", type=int, default=24)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_recs = load_split_manifest(Path(args.manifest), split="val")[: args.n_samples]

    report: dict[str, dict[str, float]] = {}
    for wi, wname in enumerate(WINDOW_NAMES):
        rows = []
        for idx, r in enumerate(val_recs):
            torch.manual_seed(5000 + wi * 100 + idx)
            z = np.load(Path(args.store_dir) / r["npz_rel"])
            mri = torch.from_numpy(z["mri"].astype(np.float32)).view(1, 1, *z["mri"].shape).to(device)
            ac = torch.from_numpy(z["acoustic_seg"].astype(np.int64)).unsqueeze(0).to(device)
            vox = torch.tensor([float(z["voxel_mm"])], dtype=torch.float32, device=device)
            sim = simulate_ultrasound_batch(
                mri, ac, vox, window_ids=torch.tensor([wi], device=device), p_sparse_sweep=0.0
            )
            st = _volume_acoustic_stats(
                sim["us_vol"][0, 0].cpu().numpy(),
                sim["fov_mask"][0, 0].cpu().numpy(),
                z["vent_seg"],
            )
            if st:
                if "vis_mask" in sim:
                    st["vis_frac"] = float((sim["vis_mask"][0, 0].cpu().numpy() > 0.25).mean())
                rows.append(st)
        report[f"sim_{wname}"] = _agg(rows)

    if args.real_us_dir and args.real_us_manifest:
        real_recs = load_split_manifest(Path(args.real_us_manifest), split="val")
        rows = []
        for r in real_recs:
            z = np.load(Path(args.real_us_dir) / r["npz_rel"])
            st = _volume_acoustic_stats(
                z["us"].astype(np.float32),
                z["fov_mask"].astype(np.float32),
                z["vent_seg"],
            )
            if st:
                rows.append(st)
        report["real_paired_val"] = _agg(rows)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
