#!/usr/bin/env python3
"""Unified single-model training & zero-leakage validation engine for UltraOink3D.

Trains one single UltraOink3D model across:
  - Real 3D brain MRI volumes (modality_id=0, full FOV -> MRI-grade individual ventricle volumetry)
  - On-the-fly GPU physics-simulated multi-window 3D/sweep ultrasound (modality_id=1) paired
    with exact post-warp MRI ground-truth masks, volumes (mL), 3rd-ventricle widths (mm), and
    optional BrainID cross-modal feature distillation from the exact same brain's MRI forward pass!

Strict Zero-Leakage Protocol:
  - Training reads strictly `split == 'train'`.
  - Validation & checkpoint selection read strictly `split == 'val'` (synthetic multi-window US + MRI)
    and optional real paired `remind_val` (zero-shot real 3D ultrasound -> MRI volume benchmark).
  - `locked_test` is NEVER loaded during training.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ultraoink.data.pathology import apply_procedural_pathology_batch
from ultraoink.data.splits import load_split_manifest
from ultraoink.eval.metrics import compute_dice_per_class, summarize_volume_predictions
from ultraoink.losses.composite import compute_ultraoink_loss
from ultraoink.models.ultraoink3d import UltraOink3D, UltraOinkConfig
from ultraoink.optim.muon import build_mup_optimizers
from ultraoink.simulator.physics import WINDOW_NAMES, simulate_ultrasound_batch


class CanonicalBrainDataset(Dataset):
    """Loads pre-canonicalized 3D brain `.npz` volumes with optional in-RAM caching."""

    def __init__(self, store_dir: Path, records: list[dict[str, Any]], ram_cache: bool = True) -> None:
        self.store_dir = store_dir
        self.records = records
        self.ram_cache = ram_cache
        self._cache: dict[int, tuple[np.ndarray, ...]] = {}
        if ram_cache:
            for i in range(len(records)):
                self._cache[i] = self._read_disk(i)

    def _read_disk(self, idx: int) -> tuple[np.ndarray, ...]:
        z = np.load(self.store_dir / self.records[idx]["npz_rel"])
        return (
            z["mri"].astype(np.float16),
            z["acoustic_seg"].astype(np.uint8),
            z["vent_seg"].astype(np.uint8),
            z["anchors"].astype(np.uint8),
            np.float32(z["voxel_mm"]),
            z["volumes_ml"].astype(np.float32),
            np.float32(z["v3_width_mm"]),
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        mri, ac, vent, anc, vox, vols, v3w = self._cache[idx] if self.ram_cache else self._read_disk(idx)
        return (
            torch.from_numpy(mri.astype(np.float32)).unsqueeze(0),
            torch.from_numpy(ac.astype(np.int64)),
            torch.from_numpy(vent.astype(np.int64)),
            torch.from_numpy(anc.astype(np.float32)),
            torch.tensor(float(vox), dtype=torch.float32),
            torch.from_numpy(vols.astype(np.float32)),
            torch.tensor(float(v3w), dtype=torch.float32),
        )


def _cosine_lr_factor(step: int, warmup_steps: int, total_steps: int, min_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def evaluate_validation(
    model: UltraOink3D,
    val_loader: DataLoader,
    device: torch.device,
    eval_seed: int = 202699,
) -> dict[str, Any]:
    """Deterministic validation across BOTH MRI mode and all 4 simulated ultrasound windows."""
    model.eval()
    rng_state = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(eval_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(eval_seed)

    results: dict[str, Any] = {}

    # 1. MRI mode (full FOV = 1.0)
    mri_tv, mri_pv, mri_lm, mri_lv, mri_tw, mri_pw, mri_dice = [], [], [], [], [], [], []
    # 2. Multi-window Ultrasound mode (deterministic cycle across all 4 windows)
    us_tv, us_pv, us_lm, us_lv, us_tw, us_pw, us_dice = [], [], [], [], [], [], []
    per_win: dict[int, dict[str, list]] = {
        w: {"tv": [], "pv": [], "dice": []} for w in range(4)
    }

    sample_idx = 0
    for mri, ac, vent, _anc, vox, vols, v3w in val_loader:
        B = mri.shape[0]
        mri = mri.to(device, non_blocking=True)
        ac = ac.to(device, non_blocking=True)
        vent = vent.to(device, non_blocking=True)
        vox = vox.to(device, non_blocking=True)
        vols = vols.to(device, non_blocking=True)
        v3w = v3w.to(device, non_blocking=True)

        # MRI pass
        ones_fov = torch.ones_like(mri)
        mod_mri = torch.zeros(B, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out_mri = model(mri, ones_fov, vox, mod_mri)

        pred_cls_mri = out_mri["full_logits"].argmax(dim=1).cpu().numpy()
        true_cls_np = vent.cpu().numpy()
        for b in range(B):
            mri_dice.append(compute_dice_per_class(pred_cls_mri[b], true_cls_np[b]))
        mri_tv.append(vols.cpu().numpy())
        mri_pv.append(out_mri["pred_vol_ml"].cpu().numpy())
        mri_lm.append(out_mri["log_vol_mean"].cpu().numpy())
        mri_lv.append(out_mri["log_vol_logvar"].cpu().numpy())
        mri_tw.append(v3w.cpu().numpy())
        mri_pw.append(out_mri["v3_width_mm"].cpu().numpy())

        # Deterministic multi-window US pass
        wids = torch.tensor([(sample_idx + b) % 4 for b in range(B)], dtype=torch.long, device=device)
        sim = simulate_ultrasound_batch(mri, ac, vox, window_ids=wids, p_sparse_sweep=0.0)
        mod_us = torch.ones(B, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out_us = model(sim["us_vol"], sim["fov_mask"], vox, mod_us)

        pred_cls_us = out_us["full_logits"].argmax(dim=1).cpu().numpy()
        pv_us_np = out_us["pred_vol_ml"].cpu().numpy()
        tv_np = vols.cpu().numpy()
        for b in range(B):
            drec = compute_dice_per_class(pred_cls_us[b], true_cls_np[b])
            us_dice.append(drec)
            wi = int(wids[b].item())
            per_win[wi]["tv"].append(tv_np[b])
            per_win[wi]["pv"].append(pv_us_np[b])
            per_win[wi]["dice"].append(drec)
        us_tv.append(tv_np)
        us_pv.append(pv_us_np)
        us_lm.append(out_us["log_vol_mean"].cpu().numpy())
        us_lv.append(out_us["log_vol_logvar"].cpu().numpy())
        us_tw.append(v3w.cpu().numpy())
        us_pw.append(out_us["v3_width_mm"].cpu().numpy())
        sample_idx += B

    results["mri_val"] = summarize_volume_predictions(
        np.concatenate(mri_tv),
        np.concatenate(mri_pv),
        np.concatenate(mri_lm),
        np.concatenate(mri_lv),
        np.concatenate(mri_tw),
        np.concatenate(mri_pw),
        mri_dice,
    )
    results["us_sim_val"] = summarize_volume_predictions(
        np.concatenate(us_tv),
        np.concatenate(us_pv),
        np.concatenate(us_lm),
        np.concatenate(us_lv),
        np.concatenate(us_tw),
        np.concatenate(us_pw),
        us_dice,
    )
    results["us_sim_by_window"] = {}
    for wi, wname in enumerate(WINDOW_NAMES):
        if per_win[wi]["tv"]:
            results["us_sim_by_window"][wname] = summarize_volume_predictions(
                np.stack(per_win[wi]["tv"]),
                np.stack(per_win[wi]["pv"]),
                dice_records=per_win[wi]["dice"],
            )

    torch.random.set_rng_state(rng_state)
    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng, device)
    model.train()
    return results


@torch.no_grad()
def evaluate_real_paired_us(
    model: UltraOink3D,
    real_us_dir: Path,
    real_manifest_path: Path,
    split: str,
    device: torch.device,
    allow_locked_test: bool = False,
) -> dict[str, Any]:
    """Evaluate zero-shot (or adapted) real 3D ultrasound -> MRI ventricle volume accuracy."""
    recs = load_split_manifest(real_manifest_path, split=split, allow_locked_test=allow_locked_test)
    if not recs:
        return {"n_scans": 0}
    model.eval()
    tvs, pvs, lms, lvs, tws, pws, dices = [], [], [], [], [], [], []
    for r in recs:
        z = np.load(real_us_dir / r["npz_rel"])
        us = torch.from_numpy(z["us"].astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
        fov = torch.from_numpy(z["fov_mask"].astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
        vox = torch.tensor([float(z["voxel_mm"])], dtype=torch.float32, device=device)
        mod_us = torch.ones(1, dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(us, fov, vox, mod_us)
        tvs.append(z["volumes_ml"].astype(np.float32))
        pvs.append(out["pred_vol_ml"][0].cpu().numpy())
        lms.append(out["log_vol_mean"][0].cpu().numpy())
        lvs.append(out["log_vol_logvar"][0].cpu().numpy())
        tws.append(float(z["v3_width_mm"]))
        pws.append(float(out["v3_width_mm"][0].item()))
        if "vent_seg" in z:
            pred_cls = out["full_logits"][0].argmax(dim=0).cpu().numpy()
            dices.append(compute_dice_per_class(pred_cls, z["vent_seg"]))
    model.train()
    return summarize_volume_predictions(
        np.stack(tvs),
        np.stack(pvs),
        np.stack(lms),
        np.stack(lvs),
        np.array(tws, dtype=np.float32),
        np.array(pws, dtype=np.float32),
        dices if dices else None,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train single-model UltraOink3D foundation model.")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--store-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--real-us-dir", default="")
    ap.add_argument("--real-us-manifest", default="")
    # Architecture / muP
    ap.add_argument("--width-mult", type=float, default=1.0)
    ap.add_argument("--blocks", default="2,2,2,2")
    ap.add_argument("--bottleneck-layers", type=int, default=2)
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--no-attn", action="store_true")
    ap.add_argument("--no-aux", action="store_true")
    # Optimization
    ap.add_argument("--optimizer", default="muon", choices=["muon", "cautious_muon", "normuon", "adamw"])
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--grad-clip", type=float, default=2.0)
    # Cross-modal & physics knobs
    ap.add_argument("--p-mri-only", type=float, default=0.20, help="Fraction of batches run purely in MRI mode")
    ap.add_argument("--w-distill", type=float, default=0.35, help="BrainID MRI->US latent distillation weight")
    ap.add_argument("--p-hydrocephalus", type=float, default=0.55)
    ap.add_argument("--p-ivh-clot", type=float, default=0.25)
    ap.add_argument("--p-sparse-sweep", type=float, default=0.25)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    store_dir = Path(args.store_dir)
    manifest_path = Path(args.manifest)
    train_recs = load_split_manifest(manifest_path, split="train")
    val_recs = load_split_manifest(manifest_path, split="val")
    print(f"[{args.run_name}] Zero-leakage loaded: train={len(train_recs)}, val={len(val_recs)} (locked_test quarantined)")

    train_ds = CanonicalBrainDataset(store_dir, train_recs, ram_cache=True)
    val_ds = CanonicalBrainDataset(store_dir, val_recs, ram_cache=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    blocks = tuple(int(x) for x in args.blocks.split(","))
    cfg = UltraOinkConfig(
        width_mult=args.width_mult,
        blocks_per_stage=(blocks[0], blocks[1], blocks[2], blocks[3]),
        bottleneck_layers=args.bottleneck_layers,
        use_mirror_fusion=not args.no_mirror,
        use_bottleneck_attn=not args.no_attn,
        use_aux_anchors=not args.no_aux,
    )
    model = UltraOink3D(cfg).to(device)
    n_params = model.count_parameters()
    print(f"[{args.run_name}] UltraOink3D channels={cfg.channels} params={n_params:,} ({n_params/1e6:.2f}M) opt={args.optimizer} lr={args.lr} wm={args.width_mult}")

    if args.compile and device.type == "cuda":
        model_run = torch.compile(model)
    else:
        model_run = model

    opts = build_mup_optimizers(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer_type=args.optimizer,
        width_mult=args.width_mult,
    )

    meta = {
        "run_name": args.run_name,
        "model_cfg": asdict(cfg),
        "channels": list(cfg.channels),
        "n_params": n_params,
        "train_args": vars(args),
        "n_train": len(train_recs),
        "n_val": len(val_recs),
    }
    with (out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    history: list[dict[str, Any]] = []
    best_score = -1e9
    best_eval: dict[str, Any] = {}
    t_start = time.time()
    train_iter = iter(train_loader)
    running: dict[str, float] = {}
    running_n = 0

    for step in range(1, args.steps + 1):
        try:
            mri, ac, vent, anc, vox, _vols, _v3w = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            mri, ac, vent, anc, vox, _vols, _v3w = next(train_iter)

        lr_fac = _cosine_lr_factor(step - 1, args.warmup_steps, args.steps)
        for opt in opts:
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_fac

        mri = mri.to(device, non_blocking=True)
        ac = ac.to(device, non_blocking=True)
        vent = vent.to(device, non_blocking=True)
        anc = anc.to(device, non_blocking=True)
        vox = vox.to(device, non_blocking=True)
        B = mri.shape[0]

        # On-the-fly procedural hydrocephalus / IVH / lifespan pathology warping
        aug = apply_procedural_pathology_batch(
            mri,
            ac,
            vent,
            anc,
            vox,
            p_hydrocephalus=args.p_hydrocephalus,
            p_ivh_clot=args.p_ivh_clot,
        )

        # Modality contrast jitter on MRI (simulates T1/T2/FLAIR contrast diversity!)
        mri_aug = aug["mri"]
        if torch.rand(1).item() < 0.35:
            # Random gamma / inversion to achieve SynthSeg-like MRI contrast invariance
            gamma = torch.empty(B, 1, 1, 1, 1, device=device).uniform_(0.6, 1.7)
            mri_aug = mri_aug.clamp(0.0, 1.0).pow(gamma)
            if torch.rand(1).item() < 0.25:
                mri_aug = (1.0 - mri_aug) * (aug["acoustic_seg"] > 0).unsqueeze(1).float()

        for opt in opts:
            opt.zero_grad(set_to_none=True)

        mri_only = float(torch.rand(1).item()) < args.p_mri_only
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if mri_only:
                fov = torch.ones_like(mri_aug)
                mod_id = torch.zeros(B, dtype=torch.long, device=device)
                out = model_run(mri_aug, fov, aug["voxel_mm"], mod_id)
                loss, st = compute_ultraoink_loss(
                    out,
                    aug["vent_seg"],
                    fov,
                    aug["volumes_ml"],
                    aug["v3_width_mm"],
                    anchors=aug["anchors"],
                    w_distill=0.0,
                )
            else:
                # Joint Cross-Modal Step:
                #   1. Run clean MRI pass (half weight) to train MRI precision + generate stop-grad BrainID teacher features!
                #   2. Render physics-accurate multi-window 3D/sweep US of the EXACT same warped brain!
                #   3. Train US forward pass with full 3D completion + BrainID MRI->US latent distillation!
                fov_mri = torch.ones_like(mri_aug)
                mod_mri = torch.zeros(B, dtype=torch.long, device=device)
                if args.w_distill > 0.0:
                    out_mri = model_run(mri_aug, fov_mri, aug["voxel_mm"], mod_mri)
                    loss_mri, _ = compute_ultraoink_loss(
                        out_mri,
                        aug["vent_seg"],
                        fov_mri,
                        aug["volumes_ml"],
                        aug["v3_width_mm"],
                        anchors=aug["anchors"],
                        w_distill=0.0,
                    )
                    mri_feat = out_mri["brainid_feat"].detach()
                else:
                    loss_mri = mri_aug.new_zeros(())
                    mri_feat = None

                sim = simulate_ultrasound_batch(
                    aug["mri"],
                    aug["acoustic_seg"],
                    aug["voxel_mm"],
                    p_sparse_sweep=args.p_sparse_sweep,
                )
                mod_us = torch.ones(B, dtype=torch.long, device=device)
                out_us = model_run(sim["us_vol"], sim["fov_mask"], aug["voxel_mm"], mod_us)
                loss_us, st = compute_ultraoink_loss(
                    out_us,
                    aug["vent_seg"],
                    sim["fov_mask"],
                    aug["volumes_ml"],
                    aug["v3_width_mm"],
                    anchors=aug["anchors"],
                    mri_teacher_feat=mri_feat,
                    w_distill=args.w_distill,
                )
                loss = loss_us + 0.35 * loss_mri

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        for opt in opts:
            opt.step()

        for k, v in st.items():
            running[k] = running.get(k, 0.0) + v
        running_n += 1

        if step % 50 == 0 or step == 1:
            avg = {k: v / max(running_n, 1) for k, v in running.items()}
            elapsed = time.time() - t_start
            print(
                f"step {step:5d}/{args.steps} | {elapsed:6.1f}s | lr_f={lr_fac:.3f} | "
                f"loss={avg['loss']:.4f} full={avg['l_full']:.3f} nll={avg['l_vol_nll']:.3f} "
                f"v3w={avg['l_v3w']:.3f} kd={avg['l_kd']:.3f}"
            )
            running.clear()
            running_n = 0

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_validation(model, val_loader, device)
            if args.real_us_dir and args.real_us_manifest:
                ev["real_us_val"] = evaluate_real_paired_us(
                    model,
                    Path(args.real_us_dir),
                    Path(args.real_us_manifest),
                    split="val",
                    device=device,
                )
            ev["step"] = step
            ev["elapsed_s"] = round(time.time() - t_start, 2)
            history.append(ev)

            us_d = ev["us_sim_val"]["dice"]["mean4"]
            us_v3_d = ev["us_sim_val"]["dice"]["v3"]
            us_tot_mae = ev["us_sim_val"]["volumes"]["total"]["mae_ml"]
            us_tot_r = ev["us_sim_val"]["volumes"]["total"]["pearson_r"]
            us_v3_r = ev["us_sim_val"]["volumes"]["v3"]["pearson_r"]
            mri_d = ev["mri_val"]["dice"]["mean4"]
            mri_mae = ev["mri_val"]["volumes"]["total"]["mae_ml"]

            # Selection objective strictly on `val`: US mean4 Dice + V3 Dice + volume correlation - log-NLL
            us_nll = ev["us_sim_val"]["volumes"]["total"].get("log_nll", 0.0)
            score = us_d + 0.5 * us_v3_d + 0.35 * us_tot_r + 0.25 * us_v3_r - 0.10 * us_nll

            real_str = ""
            if "real_us_val" in ev and ev["real_us_val"].get("n_scans", 0) > 0:
                rv = ev["real_us_val"]["volumes"]["total"]
                rv3 = ev["real_us_val"]["volumes"]["v3"]
                real_str = f" | REAL-US val: tot_r={rv['pearson_r']:.3f} MAE={rv['mae_ml']:.1f}mL v3_r={rv3['pearson_r']:.3f}"

            print(
                f"=== VAL step {step} | MRI: D4={mri_d:.4f} MAE={mri_mae:.2f}mL | "
                f"US-Sim: D4={us_d:.4f} V3_D={us_v3_d:.4f} tot_r={us_tot_r:.4f} MAE={us_tot_mae:.2f}mL v3_r={us_v3_r:.4f} "
                f"| score={score:.4f}{real_str} ==="
            )

            if score > best_score:
                best_score = score
                best_eval = ev
                torch.save(
                    {
                        "step": step,
                        "best_score": best_score,
                        "model_cfg": asdict(cfg),
                        "state_dict": model.state_dict(),
                        "val_metrics": ev,
                    },
                    out_dir / "best.pt",
                )

            with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
                json.dump({"meta": meta, "best_score": best_score, "best_eval": best_eval, "history": history}, f, indent=2)

    print(f"[{args.run_name}] Training complete in {(time.time() - t_start)/60:.1f} min. Best val score={best_score:.4f}")


if __name__ == "__main__":
    main()
