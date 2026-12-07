#!/usr/bin/env python3
"""Summarize completed UltraOink waves and fit empirical muP parameter scaling laws."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _fit_power_law(params: np.ndarray, err: np.ndarray) -> dict[str, float]:
    """Fit err(N) ≈ L_inf + A * N^(-alpha) via log-linear grid search over asymptote L_inf."""
    best = {"r2": -1e9, "l_inf": 0.0, "a": 0.0, "alpha": 0.0}
    lo_err = float(err.min())
    for l_inf in np.linspace(0.0, max(0.01, lo_err * 0.85), 80):
        y = np.log(np.maximum(err - l_inf, 1e-6))
        x = np.log(params)
        slope, intercept = np.polyfit(x, y, 1)
        alpha = -slope
        if alpha <= 0.01 or alpha > 1.5:
            continue
        pred = l_inf + np.exp(intercept) * (params ** (-alpha))
        ss_res = float(np.sum((err - pred) ** 2))
        ss_tot = float(np.sum((err - err.mean()) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot
        if r2 > best["r2"]:
            best = {"r2": r2, "l_inf": float(l_inf), "a": float(np.exp(intercept)), "alpha": float(alpha)}
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--prefix", default="w2_")
    ap.add_argument("--match-step", type=int, default=0, help="If >0, compare runs at this exact matched step")
    ap.add_argument("--scale-runs", default="w2_scale_w050,w2_scale_w075,w2_muon_lr30_w10,w2_scale_w150,w2_scale_w200,w2_scale_w250")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    rows = []
    for p in sorted(runs_dir.glob(f"{args.prefix}*/metrics.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        meta = d["meta"]
        if args.match_step > 0:
            hist = [h for h in d.get("history", []) if h.get("step") == args.match_step]
            ev = hist[0] if hist else {}
        else:
            ev = d.get("best_eval", {})
        if not ev:
            continue
        us = ev["us_sim_val"]
        mri = ev["mri_val"]
        ru = ev.get("real_us_val", {})
        bw = ev.get("us_sim_by_window", {})
        rows.append(
            {
                "name": meta["run_name"],
                "params_m": meta["n_params"] / 1e6,
                "step": ev.get("step", 0),
                "score": d.get("best_score", 0.0),
                "mri_d4": mri["dice"]["mean4"],
                "mri_mae": mri["volumes"]["total"]["mae_ml"],
                "us_d4": us["dice"]["mean4"],
                "us_v3": us["dice"]["v3"],
                "us_v4": us["dice"]["v4"],
                "us_tot_r": us["volumes"]["total"]["pearson_r"],
                "us_mae": us["volumes"]["total"]["mae_ml"],
                "us_v3_r": us["volumes"]["v3"]["pearson_r"],
                "us_v3w": us["v3_width_mm"]["mae_mm"],
                "us_cov90": us["volumes"]["total"].get("cov90", 0.0),
                "cran": bw.get("craniotomy", {}).get("dice", {}).get("mean4", 0.0),
                "font": bw.get("transfontanellar", {}).get("dice", {}).get("mean4", 0.0),
                "tcs": bw.get("temporal_tcs", {}).get("dice", {}).get("mean4", 0.0),
                "fet": bw.get("fetal_thin_skull", {}).get("dice", {}).get("mean4", 0.0),
                "real_vd4": ru.get("vis_fov_dice", {}).get("mean4", 0.0) if ru.get("n_scans", 0) else 0.0,
                "real_mae": ru.get("volumes", {}).get("total", {}).get("mae_ml", 0.0) if ru.get("n_scans", 0) else 0.0,
                "real_r": ru.get("volumes", {}).get("total", {}).get("pearson_r", 0.0) if ru.get("n_scans", 0) else 0.0,
                "real_v3r": ru.get("volumes", {}).get("v3", {}).get("pearson_r", 0.0) if ru.get("n_scans", 0) else 0.0,
            }
        )

    rows.sort(key=lambda r: r["score"], reverse=True)
    hdr = (
        f"{'Run':24s} {'M':>5s} {'Step':>5s} | {'MRI_D4':>6s} {'mMAE':>5s} | "
        f"{'US_D4':>6s} {'V3':>5s} {'V4':>5s} {'tot_r':>6s} {'MAE':>5s} {'v3_r':>6s} {'v3w':>4s} {'C90':>4s} | "
        f"{'CRAN':>5s} {'FONT':>5s} {'TCS':>5s} {'FET':>5s} | {'rVD4':>5s} {'rMAE':>5s} {'rR':>5s} {'rV3r':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['name']:24s} {r['params_m']:5.1f} {r['step']:5d} | "
            f"{r['mri_d4']:6.4f} {r['mri_mae']:5.2f} | "
            f"{r['us_d4']:6.4f} {r['us_v3']:5.3f} {r['us_v4']:5.3f} {r['us_tot_r']:6.4f} {r['us_mae']:5.2f} "
            f"{r['us_v3_r']:6.4f} {r['us_v3w']:4.2f} {r['us_cov90']:4.2f} | "
            f"{r['cran']:5.3f} {r['font']:5.3f} {r['tcs']:5.3f} {r['fet']:5.3f} | "
            f"{r['real_vd4']:5.3f} {r['real_mae']:5.1f} {r['real_r']:5.2f} {r['real_v3r']:5.2f}"
        )

    # Fit parameter scaling law on equalized-batch scale runs
    s_names = [s.strip() for s in args.scale_runs.split(",") if s.strip()]
    by_name = {r["name"]: r for r in rows}
    s_rows = [by_name[n] for n in s_names if n in by_name]
    if len(s_rows) >= 3:
        ns = np.array([r["params_m"] * 1e6 for r in s_rows], dtype=np.float64)
        errs_dice = np.array([1.0 - r["us_d4"] for r in s_rows], dtype=np.float64)
        errs_mae = np.array([r["us_mae"] for r in s_rows], dtype=np.float64)
        fit_d = _fit_power_law(ns, errs_dice)
        fit_m = _fit_power_law(ns, errs_mae)
        print("\n=== Empirical muP Parameter Scaling Law (Iso-Batch) ===")
        print(f"US Dice Error (1 - D4): L_inf={fit_d['l_inf']:.4f} + {fit_d['a']:.3e} * N^(-{fit_d['alpha']:.3f})  [R2={fit_d['r2']:.4f}]")
        for target_m in (10, 20, 35, 55, 100):
            pred_d4 = 1.0 - (fit_d["l_inf"] + fit_d["a"] * ((target_m * 1e6) ** (-fit_d["alpha"])))
            print(f"  Predicted US_D4 @ {target_m:3d}M params: {pred_d4:.4f}")
        print(f"US Total Vol MAE (mL):  L_inf={fit_m['l_inf']:.3f} + {fit_m['a']:.3e} * N^(-{fit_m['alpha']:.3f})  [R2={fit_m['r2']:.4f}]")


if __name__ == "__main__":
    main()
