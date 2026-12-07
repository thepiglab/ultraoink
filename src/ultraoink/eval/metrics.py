"""Clinical evaluation metrics for individual & total ventricle volumetry.

Tracks:
  - Per-ventricle 3D Dice Similarity Coefficient (LV-L, LV-R, V3, V4, Mean4)
  - Per-ventricle Volume MAE (mL), MAPE (%), Pearson r, Intraclass Correlation (ICC 2,1),
    and Bland-Altman bias +/- 1.96 SD limits of agreement
  - 3rd Ventricle Transverse Width MAE (mm)
  - Uncertainty Calibration: empirical 68% / 90% coverage & correlation(|err|, sigma)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

VENT_NAMES = ("lv_left", "lv_right", "v3", "v4")
VOL_NAMES = ("lv_left", "lv_right", "v3", "v4", "total")


def compute_dice_per_class(pred_cls: np.ndarray, true_cls: np.ndarray) -> dict[str, float]:
    out = {}
    vals = []
    for idx, name in enumerate(VENT_NAMES, start=1):
        p = pred_cls == idx
        t = true_cls == idx
        denom = int(p.sum()) + int(t.sum())
        if denom == 0:
            d = 1.0
        else:
            d = float(2 * np.count_nonzero(p & t)) / float(denom)
        out[name] = d
        vals.append(d)
    out["mean4"] = float(np.mean(vals))
    return out


def _icc_2_1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Two-way random effects, absolute agreement, single-measure ICC(2,1)."""
    n = len(y_true)
    if n < 3:
        return float("nan")
    Y = np.stack([y_true, y_pred], axis=1).astype(np.float64)
    k = 2.0
    grand = Y.mean()
    row_means = Y.mean(axis=1)
    col_means = Y.mean(axis=0)
    ssr = k * np.sum((row_means - grand) ** 2)
    ssc = n * np.sum((col_means - grand) ** 2)
    sse = np.sum((Y - row_means[:, None] - col_means[None, :] + grand) ** 2)
    msr = ssr / max(n - 1, 1)
    msc = ssc / (k - 1.0)
    mse = sse / max((n - 1) * (k - 1), 1)
    denom = msr + (k - 1.0) * mse + k * (msc - mse) / n
    if abs(denom) < 1e-12:
        return 0.0
    return float((msr - mse) / denom)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-9 or sb < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def summarize_volume_predictions(
    true_vols: np.ndarray,
    pred_vols: np.ndarray,
    log_means: np.ndarray | None = None,
    log_logvars: np.ndarray | None = None,
    true_v3w: np.ndarray | None = None,
    pred_v3w: np.ndarray | None = None,
    dice_records: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Aggregate clinical metrics across N evaluated scans."""
    N = true_vols.shape[0]
    summary: dict[str, Any] = {"n_scans": int(N), "volumes": {}}

    for i, name in enumerate(VOL_NAMES):
        yt = true_vols[:, i].astype(np.float64)
        yp = pred_vols[:, i].astype(np.float64)
        diff = yp - yt
        abs_err = np.abs(diff)
        mape = float(np.mean(abs_err / np.maximum(yt, 0.25)) * 100.0)
        bias = float(np.mean(diff))
        sd = float(np.std(diff, ddof=1)) if N > 1 else 0.0

        entry: dict[str, float] = {
            "mae_ml": float(np.mean(abs_err)),
            "median_ae_ml": float(np.median(abs_err)),
            "rmse_ml": float(math.sqrt(float(np.mean(diff ** 2)))),
            "mape_pct": mape,
            "pearson_r": _pearson(yt, yp),
            "icc": _icc_2_1(yt, yp),
            "ba_bias_ml": bias,
            "ba_loa_low_ml": bias - 1.96 * sd,
            "ba_loa_high_ml": bias + 1.96 * sd,
            "mean_true_ml": float(np.mean(yt)),
            "mean_pred_ml": float(np.mean(yp)),
        }

        if log_means is not None and log_logvars is not None:
            lt = np.log(np.maximum(yt, 0.0) + 0.1)
            lm = log_means[:, i].astype(np.float64)
            sigma = np.exp(0.5 * log_logvars[:, i].astype(np.float64))
            z = np.abs(lt - lm) / np.maximum(sigma, 1e-6)
            entry["cov68"] = float(np.mean(z <= 1.0))
            entry["cov90"] = float(np.mean(z <= 1.64485))
            entry["err_sigma_r"] = _pearson(np.abs(lt - lm), sigma)
            entry["log_nll"] = float(np.mean(0.5 * (z ** 2 + log_logvars[:, i])))

        summary["volumes"][name] = entry

    if true_v3w is not None and pred_v3w is not None and len(true_v3w) > 0:
        wdiff = pred_v3w.astype(np.float64) - true_v3w.astype(np.float64)
        summary["v3_width_mm"] = {
            "mae_mm": float(np.mean(np.abs(wdiff))),
            "pearson_r": _pearson(true_v3w, pred_v3w),
            "bias_mm": float(np.mean(wdiff)),
        }

    if dice_records:
        summary["dice"] = {
            k: float(np.mean([r[k] for r in dice_records]))
            for k in (*VENT_NAMES, "mean4")
        }

    return summary
