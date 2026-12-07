#!/usr/bin/env python3
"""Evaluate trained UltraOink3D checkpoints zero-shot on real paired 3D US (val) & synthetic multi-window val.

Also fits an empirical width/parameter scaling law across completed runs.
Never touches `locked_test` unless `--allow-locked-test` is explicitly passed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ultraoink.data.splits import load_split_manifest
from ultraoink.eval.metrics import (
    compute_dice_per_class,
    compute_honest_infov_dice,
    summarize_volume_predictions,
)
from ultraoink.models.ultraoink3d import UltraOink3D, UltraOinkConfig


@torch.no_grad()
def eval_ckpt_on_real_us(
    ckpt_path: Path,
    real_us_dir: Path,
    real_manifest: Path,
    split: str,
    device: torch.device,
    allow_locked_test: bool = False,
    tta_flip: bool = False,
) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = UltraOinkConfig(**ckpt["model_cfg"])
    model = UltraOink3D(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    recs = load_split_manifest(real_manifest, split=split, allow_locked_test=allow_locked_test)
    tvs, pvs, seg_pvs, lms, lvs, tws, pws, dices, vis_dices, vis_head_dices = [], [], [], [], [], [], [], [], [], []
    per_case = []

    for r in recs:
        z = np.load(real_us_dir / r["npz_rel"])
        us = torch.from_numpy(z["us"].astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
        fov = torch.from_numpy(z["fov_mask"].astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
        vox = torch.tensor([float(z["voxel_mm"])], dtype=torch.float32, device=device)
        mod_us = torch.ones(1, dtype=torch.long, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(us, fov, vox, mod_us)
            probs = torch.softmax(out["full_logits"].float(), dim=1)
            vis_probs = torch.softmax(out["vis_logits"].float(), dim=1)
            pred_vol = out["pred_vol_ml"].float()
            seg_vol = out["seg_vol_ml"].float()
            log_m = out["log_vol_mean"].float()
            log_v = out["log_vol_logvar"].float()
            v3w = out["v3_width_mm"].float()

            if tta_flip:
                # Exact L/R anatomical mirror TTA (swapping LV-L <-> LV-R channels!)
                out_f = model(torch.flip(us, dims=[2]), torch.flip(fov, dims=[2]), vox, mod_us)
                for p_cur, key in ((probs, "full_logits"), (vis_probs, "vis_logits")):
                    pf = torch.flip(torch.softmax(out_f[key].float(), dim=1), dims=[2])
                    pf_swap = pf.clone()
                    pf_swap[:, 1] = pf[:, 2]
                    pf_swap[:, 2] = pf[:, 1]
                    if key == "full_logits":
                        probs = 0.5 * (probs + pf_swap)
                    else:
                        vis_probs = 0.5 * (vis_probs + pf_swap)

                pv_f = out_f["pred_vol_ml"].float().clone()
                pv_f[:, [0, 1]] = pv_f[:, [1, 0]]
                pred_vol = 0.5 * (pred_vol + pv_f)

                sv_f = out_f["seg_vol_ml"].float().clone()
                sv_f[:, [0, 1]] = sv_f[:, [1, 0]]
                seg_vol = 0.5 * (seg_vol + sv_f)

                lm_f = out_f["log_vol_mean"].float().clone()
                lm_f[:, [0, 1]] = lm_f[:, [1, 0]]
                log_m = 0.5 * (log_m + lm_f)

                lv_f = out_f["log_vol_logvar"].float().clone()
                lv_f[:, [0, 1]] = lv_f[:, [1, 0]]
                log_v = 0.5 * (log_v + lv_f)

                v3w = 0.5 * (v3w + out_f["v3_width_mm"].float())

        pred_cls = probs[0].argmax(dim=0).cpu().numpy()
        vis_cls = vis_probs[0].argmax(dim=0).cpu().numpy()
        true_cls = z["vent_seg"]
        d_full = compute_dice_per_class(pred_cls, true_cls)
        dices.append(d_full)

        # Honest non-empty Dice strictly inside the real ultrasound FOV (no empty-empty 1.0 inflation!)
        d_vis = compute_honest_infov_dice(pred_cls, true_cls, z["fov_mask"])
        d_vh = compute_honest_infov_dice(vis_cls, true_cls, z["fov_mask"])
        vis_dices.append(d_vis)
        vis_head_dices.append(d_vh)

        tv = z["volumes_ml"].astype(np.float32)
        pv = pred_vol[0].cpu().numpy()
        sv = seg_vol[0].cpu().numpy()
        tvs.append(tv)
        pvs.append(pv)
        seg_pvs.append(sv)
        lms.append(log_m[0].cpu().numpy())
        lvs.append(log_v[0].cpu().numpy())
        tws.append(float(z["v3_width_mm"]))
        pws.append(float(v3w[0].item()))

        per_case.append(
            {
                "sample_id": r["sample_id"],
                "vent_fov_frac": float(r.get("vent_fov_frac", 0.0)),
                "true_total_ml": float(tv[4]),
                "pred_total_ml": float(pv[4]),
                "seg_total_ml": float(sv[4]),
                "true_v3_ml": float(tv[2]),
                "pred_v3_ml": float(pv[2]),
                "dice_mean4": float(d_full["mean4"]),
                "dice_fg": float(d_full["fg"]),
                "dice_vis_present": float(d_vis["mean_present"]),
                "dice_vis_fg": float(d_vis["fg"]),
                "dice_vis_head_fg": float(d_vh["fg"]),
            }
        )

    summary = summarize_volume_predictions(
        np.stack(tvs),
        np.stack(pvs),
        np.stack(lms),
        np.stack(lvs),
        np.array(tws, dtype=np.float32),
        np.array(pws, dtype=np.float32),
        dices,
    )
    summary["seg_integrated_volumes"] = summarize_volume_predictions(
        np.stack(tvs), np.stack(seg_pvs)
    )["volumes"]

    def _agg_honest(recs_list: list[dict[str, float]]) -> dict[str, float]:
        agg: dict[str, float] = {}
        for k in ("lv_left", "lv_right", "v3", "v4", "mean_present", "fg"):
            vals = [r[k] for r in recs_list if k in r and not np.isnan(r[k])]
            agg[k] = float(np.mean(vals)) if vals else float("nan")
            agg[f"n_{k}"] = int(len(vals))
        agg["mean4"] = agg["mean_present"]
        return agg

    summary["vis_fov_dice"] = _agg_honest(vis_dices)
    summary["vis_head_fov_dice"] = _agg_honest(vis_head_dices)
    summary["n_params"] = model.count_parameters()
    summary["step"] = int(ckpt.get("step", 0))
    summary["per_case"] = per_case
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--glob", default="w1_*")
    ap.add_argument("--real-us-dir", required=True)
    ap.add_argument("--real-us-manifest", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--allow-locked-test", action="store_true")
    ap.add_argument("--tta-flip", action="store_true")
    ap.add_argument("--ckpt-name", default="best.pt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_all = {}
    for run_dir in sorted(Path(args.runs_dir).glob(args.glob)):
        ckpt = run_dir / args.ckpt_name
        if not ckpt.is_file():
            continue
        res = eval_ckpt_on_real_us(
            ckpt,
            Path(args.real_us_dir),
            Path(args.real_us_manifest),
            split=args.split,
            device=device,
            allow_locked_test=args.allow_locked_test,
            tta_flip=args.tta_flip,
        )
        out_all[run_dir.name] = res
        vt = res["volumes"]["total"]
        v3 = res["volumes"]["v3"]
        print(
            f"{run_dir.name:28s} ({res['n_params']/1e6:5.1f}M) | "
            f"Full D4={res['dice']['mean4']:.3f} FG={res['dice']['fg']:.3f} | "
            f"HonestInFOV FG={res['vis_fov_dice']['fg']:.3f} VisHd={res['vis_head_fov_dice']['fg']:.3f} Cls={res['vis_fov_dice']['mean_present']:.3f} | "
            f"Tot r={vt['pearson_r']:+.3f} rho={vt['spearman_r']:+.3f} MAE={vt['mae_ml']:.2f}mL Med={vt['median_ae_ml']:.2f} HydroAUC={vt.get('hydrocephalus_auroc_35ml', float('nan')):.3f} | "
            f"V3 r={v3['pearson_r']:+.3f} MAE={v3['mae_ml']:.2f}mL"
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"Saved real-US evaluation to {out_p}")


if __name__ == "__main__":
    main()
