# `ultraoink-wasm`

Pure-Rust WebAssembly client-side preprocessing, morphometry, and RGBA slice rendering crate for running **UltraOink3D** directly in a browser (e.g., Hugging Face Spaces with `onnxruntime-web` WebGPU/WASM or Rust `burn-wgpu`).

## Capabilities
- **Client-side medical volume parsing (zero server upload):** Pure-Rust `.nii` / `.nii.gz` (`wasm_parse_nifti`) and `.nrrd` raw/gzip (`wasm_parse_nrrd`) canonicalizers producing isotropic `[D, D, D]` `Float32Array` tensors + `fov_mask` + physical `voxel_mm`.
- **2D Fetal Trans-Ventricular US embedding:** `wasm_embed_fetal_2d` embeds pixel-calibrated 2D fetal brain planes into UltraOink3D's thin 3-voxel axial slab.
- **Calibrated Morphometry & `<canvas>` Rendering:** `wasm_analyze_prediction` computes per-ventricle volumes (`LV-L`, `LV-R`, `V3`, `V4`, `Total`) with 90% confidence intervals and `V3` transverse width (mm); `wasm_render_slice_rgba` renders color-coded axial/coronal/sagittal overlays directly onto HTML5 `<canvas>`.

## Build for WebAssembly
```bash
rustup target add wasm32-unknown-unknown
wasm-pack build crates/ultraoink-wasm --target web --release
```

## Export Model for Browser
```bash
python3 scripts/export_browser.py \
  --ckpt path/to/best.pt \
  --out-dir browser_export/ \
  --grid-size 96
```
