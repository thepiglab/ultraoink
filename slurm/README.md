# Generic HPC SLURM Templates

These anonymized templates allow anyone with SLURM HPC access to run UltraOink training,
distillation/browser export, and zero-shot clinical evaluation without site-specific paths
or hardware assumptions.

## Usage

1. Copy a `.template` file to a local working script (e.g. inside `local/`, which is gitignored).
2. Replace every `<PLACEHOLDER>` in the `#SBATCH` header (`<YOUR_ACCOUNT>`, `<YOUR_PARTITION>`,
   `<GPU_SPEC>`, `<NUM_CPUS>`, `<MEM>`, `<TIME>`) and environment variables (`DATA_DIR`, `OUT_DIR`,
   `PYTHON_BIN`) with your cluster's values.
3. Submit with `sbatch <your_script>.sbatch`.

## Available Templates

- `train.sbatch.template` — Multi-modal MRI/CT/US foundation training (`Coord-Free Local-Contrast` +
  Spatial `Brain-JEPA` with `LeJEPA SIGReg` + Self-Supervised `US-JEPA`).
- `distill.sbatch.template` — Single-teacher clean→noisy distillation into a fast browser CPU-WASM
  student (`4M @ 64³` or `96³`) followed by ONNX + FP16 safetensors export.
- `eval.sbatch.template` — Honest non-empty in-FOV zero-shot evaluation on external paired 3D US,
  adult transcranial 3D US, neonatal 3D US, and fetal 2D US cohorts.
