#!/usr/bin/env python3
"""Push best single UltraOink model checkpoint to a PRIVATE Hugging Face Hub repository.

Always defaults to `private=True` and converts PyTorch checkpoints cleanly to `.safetensors`
alongside `config.json`, `metrics.json`, and an auto-generated Model Card (`README.md`).
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import torch
from huggingface_hub import HfApi
from safetensors.torch import save_file


def main() -> None:
    ap = argparse.ArgumentParser(description="Upload UltraOink checkpoint to private Hugging Face repo.")
    ap.add_argument("--run-dir", required=True, help="Directory containing checkpoint, config.json, metrics.json")
    ap.add_argument("--repo-id", required=True, help="Target HF repo ID, e.g. user/ultraoink-3d-24m-muon-v1")
    ap.add_argument("--ckpt-name", default="best.pt", help="Checkpoint filename inside run-dir (e.g. best.pt or best_clinical.pt)")
    ap.add_argument("--public", action="store_true", help="Explicitly make public (default is PRIVATE)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    ckpt = torch.load(run_dir / args.ckpt_name, map_location="cpu", weights_only=False)
    with (run_dir / "config.json").open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    with (run_dir / "metrics.json").open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    # Strip any local filesystem paths from exported metadata
    clean_cfg = {
        "run_name": cfg.get("run_name"),
        "model_cfg": cfg.get("model_cfg"),
        "channels": cfg.get("channels"),
        "n_params": cfg.get("n_params"),
        "n_train": cfg.get("n_train"),
        "n_val": cfg.get("n_val"),
        "optimizer": cfg.get("train_args", {}).get("optimizer"),
        "lr": cfg.get("train_args", {}).get("lr"),
        "width_mult": cfg.get("train_args", {}).get("width_mult"),
        "steps": cfg.get("train_args", {}).get("steps"),
    }

    best_ev = metrics.get("best_eval", {})
    mri_v = best_ev.get("mri_val", {})
    us_v = best_ev.get("us_sim_val", {})

    readme = f"""---
library_name: pytorch
tags:
- medical-imaging
- neuroimaging
- ultrasound
- mri
- brain-ventricles
- 3d-segmentation
---

# `{args.repo_id.split('/')[-1]}`

Universal MRI-to-Ultrasound 3D Brain Ventricle Volumetry Foundation Model (`UltraOink3D`).

## Model Summary
- **Parameters:** {clean_cfg['n_params']:,} (`width_mult={clean_cfg['width_mult']}`, channels `{clean_cfg['channels']}`)
- **Optimizer:** `{clean_cfg['optimizer']}` with spectral $\\mu$P (`lr={clean_cfg['lr']}`, `{clean_cfg['steps']}` steps)
- **Targets:** Individual 3D ventricle masks & physical volumes (mL) for Left Lateral, Right Lateral, **3rd Ventricle**, 4th Ventricle, Total Ventricles, 3rd Ventricle Transverse Width (mm), and calibrated uncertainty ($\\mu \\pm \\sigma$).
- **Single-model architecture** (no ensembles, no model soup).

## Validation Metrics (Zero-Leakage Patient-Disjoint `val`)
- **MRI Mean-4 Dice:** `{mri_v.get('dice', {}).get('mean4', float('nan')):.4f}` | Total Vol MAE: `{mri_v.get('volumes', {}).get('total', {}).get('mae_ml', float('nan')):.2f} mL`
- **Multi-Window US-Sim Mean-4 Dice:** `{us_v.get('dice', {}).get('mean4', float('nan')):.4f}` | **3rd Ventricle Dice:** `{us_v.get('dice', {}).get('v3', float('nan')):.4f}`
- **Multi-Window US-Sim Total Vol:** Pearson $r =$ `{us_v.get('volumes', {}).get('total', {}).get('pearson_r', float('nan')):.4f}`, MAE = `{us_v.get('volumes', {}).get('total', {}).get('mae_ml', float('nan')):.2f} mL`
"""

    api = HfApi()
    private = not args.public
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=private, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # Convert tensors to contiguous bf16/fp32 safetensors
        sd = {k: v.detach().cpu().contiguous() for k, v in ckpt["state_dict"].items()}
        save_file(sd, str(tdp / "model.safetensors"))
        clin_path = run_dir / "best_clinical.pt"
        if args.ckpt_name == "best.pt" and clin_path.is_file():
            clin_ckpt = torch.load(clin_path, map_location="cpu", weights_only=False)
            clin_sd = {k: v.detach().cpu().contiguous() for k, v in clin_ckpt["state_dict"].items()}
            save_file(clin_sd, str(tdp / "model_clinical.safetensors"))
        (tdp / "config.json").write_text(json.dumps(clean_cfg, indent=2), encoding="utf-8")
        (tdp / "metrics.json").write_text(
            json.dumps({"best_score": metrics.get("best_score"), "best_eval": best_ev}, indent=2),
            encoding="utf-8",
        )
        (tdp / "README.md").write_text(readme, encoding="utf-8")
        api.upload_folder(
            folder_path=str(tdp),
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Upload {clean_cfg['run_name']} (step {ckpt.get('step')})",
        )
    print(f"Uploaded private={private} model to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
