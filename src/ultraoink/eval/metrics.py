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
    """Compute per-class 3D Dice plus foreground union Dice.

    IMPORTANT: Never returns 1.0 for empty-empty classes when ground truth is absent;
    classes with 0 GT voxels are returned as `nan` so averages are strictly over
    anatomically present structures (preventing partial-FOV metric inflation!).
    """
    out: dict[str, float] = {}
    present_vals: list[float] = []
    for idx, name in enumerate(VENT_NAMES, start=1):
        p = pred_cls == idx
        t = true_cls == idx
        t_sum = int(t.sum())
        p_sum = int(p.sum())
        if t_sum == 0:
            out[name] = float("nan")
        else:
            d = float(2 * np.count_nonzero(p & t)) / float(p_sum + t_sum)
            out[name] = d
            present_vals.append(d)
    out["mean4"] = float(np.mean(present_vals)) if present_vals else float("nan")
    pf = pred_cls > 0
    tf = true_cls > 0
    tf_sum = int(tf.sum())
    if tf_sum == 0:
        out["fg"] = float("nan")
    else:
        out["fg"] = float(2 * np.count_nonzero(pf & tf)) / float(int(pf.sum()) + tf_sum)
    return out


def compute_honest_infov_dice(
    pred_cls: np.ndarray,
    true_cls: np.ndarray,
    fov_mask: np.ndarray,
    min_cls_vox: int = 10,
    min_fg_vox: int = 20,
) -> dict[str, float]:
    """Honest non-empty in-FOV segmentation Dice strictly inside the ultrasound cone.

    Excludes absent classes (`t_in < min_cls_vox`) rather than awarding free 1.0 scores.
    """
    in_fov = fov_mask > 0.5
    p_in = np.where(in_fov, pred_cls, 0)
    t_in = np.where(in_fov, true_cls, 0)
    out: dict[str, float] = {}
    present_vals: list[float] = []
    for idx, name in enumerate(VENT_NAMES, start=1):
        p = p_in == idx
        t = t_in == idx
        t_sum = int(t.sum())
        if t_sum < min_cls_vox:
            out[name] = float("nan")
        else:
            d = float(2 * np.count_nonzero(p & t)) / float(int(p.sum()) + t_sum)
            out[name] = d
            present_vals.append(d)
    out["mean_present"] = float(np.mean(present_vals)) if present_vals else float("nan")
    pf = p_in > 0
    tf = t_in > 0
    tf_sum = int(tf.sum())
    if tf_sum < min_fg_vox:
        out["fg"] = float("nan")
    else:
        out["fg"] = float(2 * np.count_nonzero(pf & tf)) / float(int(pf.sum()) + tf_sum)
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return _pearson(ra, rb)


def _binary_auroc(y_true_bin: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true_bin > 0.5]
    neg = y_score[y_true_bin <= 0.5]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    # Mann-Whitney U exact AUROC
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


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
            "spearman_r": _spearman(yt, yp),
            "icc": _icc_2_1(yt, yp),
            "ba_bias_ml": bias,
            "ba_loa_low_ml": bias - 1.96 * sd,
            "ba_loa_high_ml": bias + 1.96 * sd,
            "mean_true_ml": float(np.mean(yt)),
            "mean_pred_ml": float(np.mean(yp)),
        }
        if name == "total":
            entry["hydrocephalus_auroc_35ml"] = _binary_auroc(yt >= 35.0, yp)
            entry["slit_auroc_10ml"] = _binary_auroc(yt <= 10.0, -yp)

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
        summary["dice"] = {}
        for k in (*VENT_NAMES, "mean4", "fg"):
            vals = [r[k] for r in dice_records if k in r and not math.isnan(float(r[k]))]
            summary["dice"][k] = float(np.mean(vals)) if vals else float("nan")
            summary["dice"][f"n_{k}"] = int(len(vals))

    return summary
