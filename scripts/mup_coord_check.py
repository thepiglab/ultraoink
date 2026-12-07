#!/usr/bin/env python3
"""muP Coordinate Check & Base-Width Learning Rate Transfer Verifier.

Verifies two mathematical properties of UltraOink3D under Muon + muP:
  1. Coordinate Check: Hidden layer activation RMS and step-1/step-5 activation updates
     remain O(1) across widths (width_mult = 0.5, 1.0, 1.5, 2.0) rather than exploding or vanishing.
  2. Optimal LR Transfer: Short training curves across a log-spaced LR grid peak at the
     same base LR across widths, enabling predictable compute-optimal scale-up.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ultraoink.data.pathology import apply_procedural_pathology_batch
from ultraoink.data.splits import load_split_manifest
from ultraoink.losses.composite import compute_ultraoink_loss
from ultraoink.models.ultraoink3d import UltraOink3D, UltraOinkConfig
from ultraoink.optim.muon import build_mup_optimizers
from ultraoink.simulator.physics import simulate_ultrasound_batch


def _load_fixed_batch(store_dir: Path, manifest_path: Path, batch_size: int, device: torch.device):
    recs = load_split_manifest(manifest_path, split="train")[:batch_size]
    mris, acs, vents, ancs, voxs = [], [], [], [], []
    for r in recs:
        z = np.load(store_dir / r["npz_rel"])
        mris.append(torch.from_numpy(z["mri"].astype(np.float32)).unsqueeze(0))
        acs.append(torch.from_numpy(z["acoustic_seg"].astype(np.int64)))
        vents.append(torch.from_numpy(z["vent_seg"].astype(np.int64)))
        ancs.append(torch.from_numpy(z["anchors"].astype(np.float32)))
        voxs.append(float(z["voxel_mm"]))
    return (
        torch.stack(mris).to(device),
        torch.stack(acs).to(device),
        torch.stack(vents).to(device),
        torch.stack(ancs).to(device),
        torch.tensor(voxs, dtype=torch.float32, device=device),
    )


def run_coord_check(
    store_dir: Path,
    manifest_path: Path,
    widths: list[float],
    lrs: list[float],
    optimizer_type: str,
    steps: int,
    batch_size: int,
    out_json: Path,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    mri0, ac0, vent0, anc0, vox0 = _load_fixed_batch(store_dir, manifest_path, batch_size, device)

    # Generate one fixed deterministic synthetic US mini-dataset of `steps` batches for noise-free LR comparison
    batches = []
    for s in range(steps):
        torch.manual_seed(1000 + s)
        aug = apply_procedural_pathology_batch(mri0, ac0, vent0, anc0, vox0)
        sim = simulate_ultrasound_batch(aug["mri"], aug["acoustic_seg"], aug["voxel_mm"])
        batches.append((sim["us_vol"], sim["fov_mask"], aug["voxel_mm"], aug["vent_seg"], aug["volumes_ml"], aug["v3_width_mm"], aug["anchors"]))

    results = {"optimizer": optimizer_type, "widths": widths, "lrs": lrs, "steps": steps, "runs": []}

    for wm in widths:
        for lr in lrs:
            torch.manual_seed(42)
            cfg = UltraOinkConfig(width_mult=wm)
            model = UltraOink3D(cfg).to(device)
            n_params = model.count_parameters()
            opts = build_mup_optimizers(model, lr=lr, weight_decay=0.01, optimizer_type=optimizer_type, width_mult=wm)

            # Hook encoder/bottleneck/decoder outputs for activation RMS check
            acts: dict[str, float] = {}
            hooks = []
            for tag, mod in [("enc1", model.enc1[-1]), ("enc3", model.enc3[-1]), ("dec0", model.dec0[-1]), ("head", model.head_full)]:
                def _make_hook(t: str):
                    def _hk(_m, _inp, out):
                        acts[t] = float(out.detach().float().pow(2).mean().sqrt().item())
                    return _hk
                hooks.append(mod.register_forward_hook(_make_hook(tag)))

            losses = []
            act_trace = []
            for s in range(steps):
                us_vol, fov_mask, vox, vseg, vols, v3w, anc = batches[s]
                mod_id = torch.ones(us_vol.shape[0], dtype=torch.long, device=device)
                for o in opts:
                    o.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model(us_vol, fov_mask, vox, mod_id)
                    loss, _ = compute_ultraoink_loss(out, vseg, fov_mask, vols, v3w, anchors=anc, w_distill=0.0)
                if not torch.isfinite(loss):
                    losses.append(float("nan"))
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                for o in opts:
                    o.step()
                losses.append(float(loss.item()))
                if s in (0, 4, steps - 1):
                    act_trace.append({"step": s, **acts})

            for h in hooks:
                h.remove()

            final_loss = float(np.mean(losses[-5:])) if len(losses) >= 5 and np.all(np.isfinite(losses[-5:])) else float("nan")
            rec = {
                "width_mult": wm,
                "channels": list(cfg.channels),
                "n_params": n_params,
                "lr": lr,
                "init_loss": losses[0] if losses else float("nan"),
                "final_loss": final_loss,
                "act_trace": act_trace,
            }
            results["runs"].append(rec)
            print(
                f"[{optimizer_type}] w={wm:.2f} ({n_params/1e6:.2f}M) lr={lr:.2e} | "
                f"loss {rec['init_loss']:.3f} -> {rec['final_loss']:.3f} | "
                f"end_rms={act_trace[-1] if act_trace else {}}"
            )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved muP coordinate check to {out_json}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--optimizer", default="muon", choices=["muon", "cautious_muon", "normuon", "adamw"])
    ap.add_argument("--widths", default="0.5,1.0,1.5")
    ap.add_argument("--lrs", default="3e-4,1e-3,3e-3,1e-2")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    run_coord_check(
        store_dir=Path(args.store_dir),
        manifest_path=Path(args.manifest),
        widths=[float(x) for x in args.widths.split(",")],
        lrs=[float(x) for x in args.lrs.split(",")],
        optimizer_type=args.optimizer,
        steps=args.steps,
        batch_size=args.batch_size,
        out_json=Path(args.out),
    )


if __name__ == "__main__":
    main()
