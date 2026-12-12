# UltraOink

**Universal MRI + Brain CT → Ultrasound 3D Brain Ventricle Volumetry Foundation Model**

`ultraoink` is a single-model, physics-grounded 3D neuroimaging foundation architecture that estimates **MRI-level individual brain ventricle volumes (mL)**, **3D ventricular segmentations**, **3rd-ventricle transverse width (mm)**, **relative CSF fluid state**, and **calibrated epistemic uncertainty** directly from brain ultrasound — spanning adult intraoperative 3D US, adult intact-skull transcranial 3D US (TCS), neonatal transfontanellar 3D US, and fetal 2D/3D US — as well as brain MRI and acute head CT.

## Key Capabilities & Architecture

1. **Individual Ventricle Volumetry & Fluid-State Triage:**
   - Separately segments and quantifies Left Lateral (`LV-L`), Right Lateral (`LV-R`), **Third Ventricle (`V3`, top clinical priority + transverse width in mm)**, Fourth Ventricle (`V4`), Total Ventricular Volume (mL), calibrated 90% confidence intervals ($\mu \pm \sigma$), and relative CSF state (`<10 mL` slit/compressed, `10–35 mL` normal, `>35 mL` hydrocephalus).
   - Dual segmentation heads: **in-cone visible head (`vis_logits`)** trained with recall-boosted in-cone Tversky (`alpha=0.32, beta=0.68`) plus strict out-of-cone background suppression (`log1p(out_fp / in_fg_ref)`), paired with a **whole-head completion head (`full_logits`)** and differentiable soft-mask volume integration.
2. **Unified 3-Modality Foundation (`MRI` + `Acute Brain CT` + `Ultrasound`):**
   - Incorporates acute clinical head CT alongside pan-lifespan brain MRI, using **real patient CT skull Hounsfield Unit (HU) bone maps (`HU > 200`)** for physically accurate temporal-bone vs. calvarium acoustic attenuation during transcranial ultrasound ray-tracing.
3. **Dual-Window Log-Expanded & Hybrid Local-Contrast Stems (`UltraOink3D`):**
   - **9ch Dual-Window Log-Expanded Stem (`--dual-log-stem`):** `[img, log(1+15·img)/log(16), fov, lc5(log), lc11(log), lc21(log), drop(x,y,z)]` — expands dark intact-skull adult TCS brain interior `[0.00, 0.15]` by `~4×` while keeping bright contralateral skull inner-table reflections anchored at `1.0` (100% standard `Add` + `Log` ONNX/WASM-native).
   - **8ch Hybrid Local-Contrast + Stochastic Coordinate Dropout Stem (`--hybrid-local-coord`):** Multi-scale FOV-masked local contrast (`k=5, 11, 21`) paired with stochastic stem coordinate (`coord_drop_prob`) and bottleneck positional encoding (`bpos_drop_prob`) dropout.
4. **Cross-Modal Spatial `Brain-JEPA` + Pure-Latent `US-JEPA` with `SIGReg` / `VCReg` / `SegReg`:**
   - Predicts frozen clean MRI/CT spatial bottleneck tokens from partial-FOV ultrasound views (inside and outside the acoustic cone) and runs pure-latent self-supervised `US-JEPA` on unlabeled real 3D ultrasound without pixel-MSE speckle collapse.
   - Configurable collapse-prevention regularizers: **LeJEPA `SIGReg`** (Epps-Pulley characteristic-function test on random 1D projections), **VICReg `VCReg`** (variance + covariance decorrelation), and **Multi-Scale `SegReg`** on intermediate U-Net decoder feature maps inside the acoustic FOV.
5. **Physics-Grounded Multi-Window Ray-Tracing US Simulator (`src/ultraoink/simulator/physics.py`):**
   - Differentiable PyTorch ray-tracing across four clinical acoustic windows (craniotomy/off-center edge aiming, neonatal transfontanellar, fetal thin-skull, and adult temporal-bone TCS with deep azimuthal bone-shadow wedges and bright contralateral skull-arc dynamic-range realism), low-CNR clinical clutter, ependymal specular walls, and procedural diffeomorphic hydrocephalus/slit/IVH/midline-shift pathology (`2 mL → 350+ mL`).
6. **Single-Model Scaling with Cautious-Muon + $\mu$P:**
   - Trained from scratch with quintic Newton-Schulz **Cautious-Muon** (`RMSNorm3d`, fixed `head_dim=32`, $\mu$P width transfer, EMA `0.995`) — strictly single-model, zero ensembles, zero model soup.
7. **Fast Browser CPU-WASM & Pure-Rust Runtimes (`crates/`, `space/`, `scripts/export_browser.py`):**
   - **Online Clean→Noisy Browser Distillation (`scripts/distill_to_wasm.py`):** Compresses 3D teacher networks into `4.1M` (`64³`/`96³`) and `9.6M` (`96³`) CPU-WASM students using depthwise-separable Level-0 convolutions (`--fast-level0`), delivering **`~16.5×` faster CPU inference** (`~297 ms` for `4.1M @ 64³`, `~0.9–1.0 s` for `4.1M @ 96³`, `~1.46 s` for `9.6M @ 96³`).
   - **Compact ONNX Export (`scripts/export_browser.py`):** Replaces static 3D coordinate meshgrid constants with 1D broadcast ramps (**saving `10.6 MB`** per exported model), exports FP32 ONNX + stripped FP16 safetensors with bit-exact parity (`vol_diff < 1e-5 mL`), and uses FP32 SIMD execution (`2.5–3.3×` faster on CPU than ORT Dynamic INT8 `Conv3d`).
   - **Pure-Rust Crates:** `crates/ultraoink-vol` (parallel NIfTI voxel morphometry & exact `|det(A)|` volume QC) and `crates/ultraoink-wasm` (client-side NIfTI/NRRD reader & volume analyzer compiled to `wasm32-unknown-unknown` for the static browser app in `space/`).

## Repository Structure

```text
src/ultraoink/
  data/         # 12-class acoustic labels, procedural pathology, zero-leakage splits
  simulator/    # Differentiable 3D ray-tracing US physics simulator & calibration audit
  models/       # UltraOink3D (Dual-Log 9ch, Hybrid 8ch, Coord-Free, fast_level0, JEPA predictor)
  losses/       # Composite seg/Tversky/NLL loss, Brain-JEPA, pure-latent US-JEPA, SIGReg/VCReg/SegReg
  optim/        # Cautious-Muon / Muon + spectral muP parameter scaling
  eval/         # Honest non-empty in-FOV metrics, Spearman rho, Hydrocephalus AUROC, V3 MAE
crates/
  ultraoink-vol/   # Pure-Rust parallel NIfTI ventricle morphometry & QC CLI
  ultraoink-wasm/  # Pure-Rust WebAssembly NIfTI/NRRD parser & prediction analyzer
scripts/        # Data preparation, landmark registration, training, distillation, ONNX export, eval, HF upload
slurm/          # Generic anonymized SLURM templates for any HPC cluster
space/          # Static zero-upload browser UI (HTML/JS/CSS + ONNX Runtime Web WebWorker)
tests/          # Unit tests for models, physics, losses, JEPA/SIGReg/VCReg/SegReg, and metrics
```

## Quick Start

```bash
# 1. Install package (Python >= 3.10, PyTorch >= 2.2)
pip install -e ".[dev]"

# 2. Run unit tests & repository hygiene check
PYTHONPATH=src pytest -q tests/test_core.py
python3 scripts/check_repo_hygiene.py

# 3. Train a v0.9b Dual-Log model (see slurm/train.sbatch.template for HPC usage)
PYTHONPATH=src python3 scripts/train.py \
  --run-name ultraoink_v09b_duallog \
  --store-dir /path/to/mri_store_96 --manifest /path/to/mri_store_96/manifest.json \
  --ct-store-dir /path/to/ct_store_96 --ct-manifest /path/to/ct_store_96/manifest_ct_96.json --ct-prob 0.35 \
  --real-us-dir /path/to/remind_qc_96 --real-us-manifest /path/to/remind_qc_96/manifest_remind2reg_96.json \
  --out-dir /path/to/runs \
  --dual-log-stem --clinical-low-cnr --wide-zoom --deep-supervision --fourier-pos \
  --jepa-reg vcreg --w-segreg-ms 0.08 --p-tcs 0.45 --v3-boost 1.5 \
  --real-aligned-only --real-train-prob 0.10 --real-prob-end 0.06 --us-jepa-prob 0.14 \
  --optimizer cautious_muon --lr 3e-3 --steps 10000

# 4. Distill & export to browser ONNX
PYTHONPATH=src python3 scripts/distill_to_wasm.py \
  --run-name ultraoink_wasm_9m --teacher-ckpt /path/to/best.pt \
  --teacher-grid 96 --student-grid 96 --width-mult 1.0 --fast-level0 --dual-log-stem \
  --store-dir /path/to/mri_store_96 --manifest /path/to/mri_store_96/manifest.json \
  --val-store-dir /path/to/mri_store_96 --val-manifest /path/to/mri_store_96/manifest.json \
  --out-dir /path/to/runs

PYTHONPATH=src python3 scripts/export_browser.py \
  --ckpt /path/to/runs/ultraoink_wasm_9m/best.pt \
  --out-dir /path/to/browser_export --grid-size 96 --skip-fp16
```

## Anonymized HPC Templates

See [slurm/README.md](slurm/README.md) for portable `<PLACEHOLDER>` SLURM templates (`train.sbatch.template`, `distill.sbatch.template`, `eval.sbatch.template`).

## Research Disclaimer

UltraOink is an open research codebase and is **not** a cleared or approved medical device. All clinical metrics reported in accompanying publications are evaluated strictly on patient-disjoint held-out splits and external public cohorts.
