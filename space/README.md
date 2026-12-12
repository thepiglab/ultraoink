---
title: UltraOink
emoji: 🧠
colorFrom: gray
colorTo: gray
sdk: static
pinned: false
short_description: Brain ventricle volumes from ultrasound, in the browser
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# UltraOink

Measures brain ventricle volumes from 3D ultrasound, 2D fetal ultrasound, or MRI. Inference runs in the browser with ONNX Runtime Web (WebAssembly); scans are never uploaded.

- `models/fast64` — 4.1M-parameter distilled model, 64³ grid (~0.3s CPU-WASM)
- `models/bal96` — 4.1M-parameter Dual-Log distilled model, 96³ grid (~1.0s CPU-WASM)
- `models/hq96` — 9.6M-parameter distilled model, 96³ grid (~1.5s CPU-WASM, default)
- `pkg/` — Rust/WASM NIfTI and NRRD readers and volume report (`crates/ultraoink-wasm`)
- `examples/` — demo scans, CC BY 4.0 or CC0; see `ATTRIBUTION.md`

Research demo. Not a medical device.

Local preview: `python serve.py 8765` from this folder.
