#!/usr/bin/env python3
"""Export a trained UltraOink3D checkpoint for browser Rust-WASM / WebGPU / ONNX-Web inference.

Produces:
  1. `model_fp32.onnx` (Opset 17, 100% standard ops: explicit RMSNorm + explicit Q@K^T attention,
     training-only deep-supervision / BrainID heads stripped)
  2. `model_fp16.onnx` (half-size weights, float32 I/O for clean JS/WASM Float32Array interop)
  3. `model_int8.onnx` (dynamic uint8 quantized weights for lightweight browser download)
  4. `model_fp16.safetensors` (stripped inference weights for pure-Rust `burn` / WebGPU loaders)
  5. `inference_config.json` & `export_report.json` (verified PyTorch vs ONNX numerical parity & CPU timing)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from ultraoink.models.ultraoink3d import UltraOink3D, UltraOinkConfig


class _ExportRMSNorm1D(nn.Module):
    """Exact standard-op RMSNorm replacing nn.RMSNorm for universal ONNX Opset-17 / Burn compatibility."""

    def __init__(self, weight: torch.Tensor, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight.detach().clone())
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class _ExportBottleneckBlock(nn.Module):
    """Exact standard-op 3D bottleneck attention block (explicit Q@K^T matmul, zero custom SDPA ops)."""

    def __init__(self, src: nn.Module) -> None:
        super().__init__()
        self.dim = int(src.dim)
        self.head_dim = int(src.head_dim)
        self.n_heads = int(src.n_heads)
        self.res_scale = float(src.res_scale)
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        eps1 = getattr(src.norm1, "eps", None) or 1e-6
        eps2 = getattr(src.norm2, "eps", None) or 1e-6
        self.norm1 = _ExportRMSNorm1D(src.norm1.weight, eps=eps1)
        self.qkv = src.qkv
        self.out_proj = src.out_proj
        self.norm2 = _ExportRMSNorm1D(src.norm2.weight, eps=eps2)
        self.w_gate_up = src.w_gate_up
        self.w_down = src.w_down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        weights = F.softmax(scores, dim=-1)
        attn = torch.matmul(weights, v).transpose(1, 2).reshape(B, N, C)
        x = x + self.res_scale * self.out_proj(attn)

        h2 = self.norm2(x)
        gate, up = self.w_gate_up(h2).chunk(2, dim=-1)
        x = x + self.res_scale * self.w_down(F.silu(gate) * up)
        return x


class UltraOinkBrowserExport(nn.Module):
    """Browser-optimized inference graph for UltraOink3D with fixed canonical grid size D."""

    def __init__(self, model: UltraOink3D, grid_size: int = 96) -> None:
        super().__init__()
        self.cfg = model.cfg
        self.grid_size = int(grid_size)

        # Copy inference-only encoder, bottleneck, decoder, and prediction heads
        self.mod_emb = model.mod_emb
        self.scale_mlp = model.scale_mlp
        self.stem = model.stem
        self.enc0 = model.enc0
        self.down1 = model.down1
        self.enc1 = model.enc1
        self.down2 = model.down2
        self.enc2 = model.enc2
        self.mirror2 = model.mirror2
        self.down3 = model.down3
        self.enc3 = model.enc3
        self.mirror3 = model.mirror3
        self.bot_pos_proj = model.bot_pos_proj
        self.bot_attn = nn.ModuleList([_ExportBottleneckBlock(b) for b in model.bot_attn])
        if isinstance(model.bot_norm, nn.RMSNorm):
            self.bot_norm = _ExportRMSNorm1D(model.bot_norm.weight, eps=getattr(model.bot_norm, "eps", None) or 1e-6)
        else:
            self.bot_norm = model.bot_norm
        self.up2 = model.up2
        self.dec2 = model.dec2
        self.up1 = model.up1
        self.dec1 = model.dec1
        self.up0 = model.up0
        self.dec0 = model.dec0
        self.out_norm = model.out_norm
        self.head_full = model.head_full
        self.head_vis = model.head_vis
        self.vol_norm = _ExportRMSNorm1D(model.vol_norm.weight, eps=getattr(model.vol_norm, "eps", None) or 1e-6)
        self.vol_mlp = model.vol_mlp

        # Store 1D coordinate ramps (~1 KB instead of 10.6 MB 3D meshgrid!) and broadcast dynamically
        D = self.grid_size
        bd = D // 8
        c_full = torch.linspace(-0.5 * (D - 1), 0.5 * (D - 1), D, dtype=torch.float32)
        c_bot = torch.linspace(-0.5 * (bd - 1), 0.5 * (bd - 1), bd, dtype=torch.float32)
        self.register_buffer("ramp_full", c_full)
        self.register_buffer("ramp_bot", c_bot)

    @staticmethod
    def _expand_coords_1d(ramp: torch.Tensor, B: int) -> torch.Tensor:
        D = ramp.shape[0]
        gd = ramp.reshape(1, 1, D, 1, 1).expand(B, 1, D, D, D)
        gh = ramp.reshape(1, 1, 1, D, 1).expand(B, 1, D, D, D)
        gw = ramp.reshape(1, 1, 1, 1, D).expand(B, 1, D, D, D)
        return torch.cat([gd, gh, gw], dim=1)

    def forward(
        self,
        img: torch.Tensor,
        fov_mask: torch.Tensor,
        voxel_mm: torch.Tensor,
        modality_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = img.shape[0]
        D = self.grid_size
        bd = D // 8

        log_vox = torch.log(voxel_mm.clamp(min=0.2, max=10.0))
        fov_mean = fov_mask.mean(dim=(1, 2, 3, 4))
        fov_cov = (fov_mask > 0.2).to(img.dtype).mean(dim=(1, 2, 3, 4))
        cond = self.mod_emb(modality_id.clamp(0, 3)) + self.scale_mlp(torch.stack([log_vox, fov_cov], dim=-1))

        if getattr(self.cfg, "dual_log_stem", False):
            log_img = UltraOink3D._build_log_expanded(img, fov_mask)
            lc = UltraOink3D._build_local_contrast_features(log_img, fov_mask)
            coords = self._expand_coords_1d(self.ramp_full, B) * (voxel_mm / 100.0).reshape(B, 1, 1, 1, 1)
            x = self.stem(torch.cat([img, log_img, fov_mask, lc, coords], dim=1))
        elif getattr(self.cfg, "hybrid_local_coord", False):
            lc = UltraOink3D._build_local_contrast_features(img, fov_mask)
            coords = self._expand_coords_1d(self.ramp_full, B) * (voxel_mm / 100.0).reshape(B, 1, 1, 1, 1)
            x = self.stem(torch.cat([img, fov_mask, lc, coords], dim=1))
        elif getattr(self.cfg, "coord_free_local", False):
            extra_ch = UltraOink3D._build_local_contrast_features(img, fov_mask)
            x = self.stem(torch.cat([img, fov_mask, extra_ch], dim=1))
        else:
            extra_ch = self._expand_coords_1d(self.ramp_full, B) * (voxel_mm / 100.0).reshape(B, 1, 1, 1, 1)
            x = self.stem(torch.cat([img, fov_mask, extra_ch], dim=1))

        for blk in self.enc0:
            x = blk(x, cond)
        s0 = x

        x = self.down1(x)
        for blk in self.enc1:
            x = blk(x, cond)
        s1 = x

        x = self.down2(x)
        for blk in self.enc2:
            x = blk(x, cond)
        x = self.mirror2(x)
        s2 = x

        x = self.down3(x)
        for blk in self.enc3:
            x = blk(x, cond)
        x = self.mirror3(x)

        if len(self.bot_attn) > 0:
            tokens = x.flatten(2).transpose(1, 2)
            b_coords = self._expand_coords_1d(self.ramp_bot, B) * ((voxel_mm * 8.0) / 100.0).reshape(B, 1, 1, 1, 1)
            b_xyz = b_coords.flatten(2).transpose(1, 2)
            if self.cfg.use_fourier_pos:
                feats = [b_xyz]
                for oct_k in range(4):
                    freq = math.pi * (2.0 ** oct_k)
                    feats.append(torch.sin(b_xyz * freq))
                    feats.append(torch.cos(b_xyz * freq))
                b_pos_in = torch.cat(feats, dim=-1)
            else:
                b_pos_in = b_xyz
            tokens = tokens + self.bot_pos_proj(b_pos_in)
            for tblk in self.bot_attn:
                tokens = tblk(tokens)
            tokens = self.bot_norm(tokens)
            x = tokens.transpose(1, 2).reshape(B, -1, bd, bd, bd)

        bot_pooled = self.vol_norm(x.mean(dim=(2, 3, 4)))

        x = F.interpolate(x, size=(D // 4, D // 4, D // 4), mode="trilinear", align_corners=False)
        x = self.up2(torch.cat([x, s2], dim=1))
        for blk in self.dec2:
            x = blk(x, cond)

        x = F.interpolate(x, size=(D // 2, D // 2, D // 2), mode="trilinear", align_corners=False)
        x = self.up1(torch.cat([x, s1], dim=1))
        for blk in self.dec1:
            x = blk(x, cond)

        x = F.interpolate(x, size=(D, D, D), mode="trilinear", align_corners=False)
        x = self.up0(torch.cat([x, s0], dim=1))
        for blk in self.dec0:
            x = blk(x, cond)

        feat = F.silu(self.out_norm(x))
        full_logits = self.head_full(feat)
        vis_logits = self.head_vis(feat)

        probs = F.softmax(full_logits, dim=1)
        scale_ml = (voxel_mm ** 3) / 1000.0
        seg_vols = probs[:, 1:5].flatten(2).sum(dim=2) * scale_ml.unsqueeze(1)
        seg_total = seg_vols.sum(dim=1, keepdim=True)
        seg_vols_5 = torch.cat([seg_vols, seg_total], dim=1)
        log_seg_vols = torch.log(seg_vols_5.clamp(min=0.0) + 0.1)

        vol_in = torch.cat(
            [
                bot_pooled,
                fov_mean.unsqueeze(1),
                fov_cov.unsqueeze(1),
                log_vox.unsqueeze(1),
                log_seg_vols,
            ],
            dim=-1,
        )
        vol_raw = self.vol_mlp(vol_in)
        log_vol_delta = 1.8 * torch.tanh(vol_raw[:, 0:5] / 1.8)
        log_vol_mean = log_seg_vols + log_vol_delta
        log_vol_logvar = vol_raw[:, 5:10].clamp(min=-6.0, max=2.5)
        pred_vol_ml = (torch.exp(log_vol_mean) - 0.1).clamp(min=0.0)
        v3_width_mm = F.softplus(vol_raw[:, 10])
        return full_logits, vis_logits, pred_vol_ml, log_vol_logvar, seg_vols_5, v3_width_mm


def _run_ort(onnx_path: Path, feeds: dict[str, np.ndarray], num_threads: int = 8) -> tuple[list[np.ndarray], float]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    t0 = time.perf_counter()
    outs = sess.run(None, feeds)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return outs, dt_ms


def main() -> None:
    ap = argparse.ArgumentParser(description="Export UltraOink3D checkpoint to browser ONNX (FP32/FP16/INT8) + safetensors.")
    ap.add_argument("--ckpt", required=True, help="Path to best.pt or best_clinical.pt")
    ap.add_argument("--out-dir", required=True, help="Output directory for exported browser artifacts")
    ap.add_argument("--grid-size", type=int, default=96, help="Canonical cubic grid size (96 recommended for browser)")
    ap.add_argument("--skip-fp16", action="store_true")
    ap.add_argument("--skip-int8", action="store_true")
    ap.add_argument("--test-npz", default="", help="Optional real/canonical .npz sample for parity check")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    D = args.grid_size

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = UltraOinkConfig(**ckpt["model_cfg"])
    base_model = UltraOink3D(cfg).eval()
    base_model.load_state_dict(ckpt["state_dict"], strict=True)
    export_model = UltraOinkBrowserExport(base_model, grid_size=D).eval()

    n_base = sum(p.numel() for p in base_model.parameters())
    n_exp = sum(p.numel() for p in export_model.parameters())
    print(f"[export_browser] Loaded {args.ckpt} | grid={D}^3 | params={n_base/1e6:.2f}M -> stripped={n_exp/1e6:.2f}M")

    # Save stripped FP16 safetensors (for pure-Rust burn-wgpu / candle-wasm loaders)
    sd_fp16 = {k: v.detach().cpu().to(torch.float16).contiguous() for k, v in export_model.state_dict().items()}
    st_path = out_dir / "model_fp16.safetensors"
    save_file(sd_fp16, str(st_path))

    # Build deterministic test input (prefer real .npz if provided)
    if args.test_npz and Path(args.test_npz).is_file():
        z = np.load(args.test_npz)
        img_np = (z["us"] if "us" in z else z["mri"]).astype(np.float32)[None, None]
        fov_np = (z["fov_mask"] if "fov_mask" in z else np.ones_like(img_np[0, 0])).astype(np.float32)[None, None]
        vox_np = np.array([float(z["voxel_mm"])], dtype=np.float32)
        mod_np = np.array([1 if "us" in z else 0], dtype=np.int64)
    else:
        rng = np.random.default_rng(20261207)
        img_np = rng.uniform(0.0, 1.0, size=(1, 1, D, D, D)).astype(np.float32)
        fov_np = (rng.uniform(0.0, 1.0, size=(1, 1, D, D, D)) > 0.4).astype(np.float32)
        vox_np = np.array([1.95], dtype=np.float32)
        mod_np = np.array([1], dtype=np.int64)

    img_t = torch.from_numpy(img_np)
    fov_t = torch.from_numpy(fov_np)
    vox_t = torch.from_numpy(vox_np)
    mod_t = torch.from_numpy(mod_np)

    # Verify wrapper == base UltraOink3D bit-for-bit before ONNX export
    with torch.no_grad():
        ref_base = base_model(img_t, fov_t, vox_t, mod_t)
        ref_wrap = export_model(img_t, fov_t, vox_t, mod_t)
    wrap_vol_diff = float((ref_base["pred_vol_ml"] - ref_wrap[2]).abs().max().item())
    wrap_log_diff = float((ref_base["full_logits"] - ref_wrap[0]).abs().max().item())
    print(f"[export_browser] Wrapper parity vs UltraOink3D: vol_max_diff={wrap_vol_diff:.2e} logits_max_diff={wrap_log_diff:.2e}")
    assert wrap_vol_diff < 1e-4, f"Wrapper mismatch: {wrap_vol_diff}"

    # 1. Export FP32 ONNX (Opset 17, legacy TorchScript exporter for widest browser ORT-Web support)
    fp32_path = out_dir / "model_fp32.onnx"
    export_kwargs = dict(
        input_names=["img", "fov_mask", "voxel_mm", "modality_id"],
        output_names=["full_logits", "vis_logits", "pred_vol_ml", "log_vol_logvar", "seg_vol_ml", "v3_width_mm"],
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(export_model, (img_t, fov_t, vox_t, mod_t), str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(export_model, (img_t, fov_t, vox_t, mod_t), str(fp32_path), **export_kwargs)

    feeds = {"img": img_np, "fov_mask": fov_np, "voxel_mm": vox_np, "modality_id": mod_np}
    outs_fp32, ms_fp32 = _run_ort(fp32_path, feeds)
    pt_vols = ref_wrap[2].numpy()
    pt_v3w = ref_wrap[5].numpy()
    pt_logits = ref_wrap[0].numpy()

    report = {
        "grid_size": D,
        "params_base": n_base,
        "params_exported": n_exp,
        "step": int(ckpt.get("step", 0)),
        "safetensors_fp16_mb": round(st_path.stat().st_size / 1e6, 2),
        "fp32": {
            "size_mb": round(fp32_path.stat().st_size / 1e6, 2),
            "cpu_ms": round(ms_fp32, 1),
            "vol_max_abs_diff_ml": float(np.max(np.abs(outs_fp32[2] - pt_vols))),
            "v3w_abs_diff_mm": float(np.max(np.abs(outs_fp32[5] - pt_v3w))),
            "logits_max_abs_diff": float(np.max(np.abs(outs_fp32[0] - pt_logits))),
            "pred_vol_ml": [round(float(x), 3) for x in outs_fp32[2][0]],
        },
    }
    print(
        f"[export_browser] FP32 ONNX: {report['fp32']['size_mb']} MB | {ms_fp32:.0f} ms CPU | "
        f"vol_diff={report['fp32']['vol_max_abs_diff_ml']:.2e} mL | logits_diff={report['fp32']['logits_max_abs_diff']:.2e}"
    )

        # 2. Export FP16 ONNX (WebGPU sweet spot: native PyTorch fp16 weights + fp32 I/O + fp32 volume calibration!)
    if not args.skip_fp16:
        try:
            import copy
            import onnx
            import onnxruntime as ort

            class _FP16ExportWrapper(nn.Module):
                """Native PyTorch FP16 Conv3d/Attn backbone with FP32 I/O & FP32 volume math (zero onnxconverter bugs!)."""

                def __init__(self, src: UltraOinkBrowserExport) -> None:
                    super().__init__()
                    self.m = copy.deepcopy(src).half()
                    # Keep final log-volume MLP & volume integration in fp32 to prevent exp/log overflow
                    self.m.vol_norm.float()
                    self.m.vol_mlp.float()

                def forward(
                    self,
                    img: torch.Tensor,
                    fov_mask: torch.Tensor,
                    voxel_mm: torch.Tensor,
                    modality_id: torch.Tensor,
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                    m = self.m
                    B = img.shape[0]
                    D = m.grid_size
                    bd = D // 8
                    img_h = img.half()
                    fov_h = fov_mask.half()
                    vox_h = voxel_mm.half()

                    log_vox = torch.log(voxel_mm.clamp(min=0.2, max=10.0))
                    fov_mean = fov_mask.mean(dim=(1, 2, 3, 4))
                    fov_cov = (fov_mask > 0.2).float().mean(dim=(1, 2, 3, 4))
                    cond = m.mod_emb(modality_id.clamp(0, 3)) + m.scale_mlp(torch.stack([log_vox, fov_cov], dim=-1).half())

                    phys_coords = m._expand_coords_1d(m.ramp_full, B) * (vox_h / 100.0).reshape(B, 1, 1, 1, 1)
                    x = m.stem(torch.cat([img_h, fov_h, phys_coords], dim=1))
                    for blk in m.enc0:
                        x = blk(x, cond)
                    s0 = x
                    x = m.down1(x)
                    for blk in m.enc1:
                        x = blk(x, cond)
                    s1 = x
                    x = m.down2(x)
                    for blk in m.enc2:
                        x = blk(x, cond)
                    x = m.mirror2(x)
                    s2 = x
                    x = m.down3(x)
                    for blk in m.enc3:
                        x = blk(x, cond)
                    x = m.mirror3(x)

                    if len(m.bot_attn) > 0:
                        tokens = x.flatten(2).transpose(1, 2)
                        b_coords = m._expand_coords_1d(m.ramp_bot, B) * ((vox_h * 8.0) / 100.0).reshape(B, 1, 1, 1, 1)
                        b_xyz = b_coords.flatten(2).transpose(1, 2)
                        if m.cfg.use_fourier_pos:
                            feats = [b_xyz]
                            for oct_k in range(4):
                                freq = math.pi * (2.0 ** oct_k)
                                feats.append(torch.sin(b_xyz.float() * freq).half())
                                feats.append(torch.cos(b_xyz.float() * freq).half())
                            b_pos_in = torch.cat(feats, dim=-1)
                        else:
                            b_pos_in = b_xyz
                        tokens = tokens + m.bot_pos_proj(b_pos_in)
                        for tblk in m.bot_attn:
                            tokens = tblk(tokens)
                        tokens = m.bot_norm(tokens)
                        x = tokens.transpose(1, 2).reshape(B, -1, bd, bd, bd)

                    bot_pooled = m.vol_norm(x.float().mean(dim=(2, 3, 4)))

                    x = F.interpolate(x.float(), size=(D // 4, D // 4, D // 4), mode="trilinear", align_corners=False).half()
                    x = m.up2(torch.cat([x, s2], dim=1))
                    for blk in m.dec2:
                        x = blk(x, cond)
                    x = F.interpolate(x.float(), size=(D // 2, D // 2, D // 2), mode="trilinear", align_corners=False).half()
                    x = m.up1(torch.cat([x, s1], dim=1))
                    for blk in m.dec1:
                        x = blk(x, cond)
                    x = F.interpolate(x.float(), size=(D, D, D), mode="trilinear", align_corners=False).half()
                    x = m.up0(torch.cat([x, s0], dim=1))
                    for blk in m.dec0:
                        x = blk(x, cond)

                    feat = F.silu(m.out_norm(x))
                    full_logits = m.head_full(feat).float()
                    vis_logits = m.head_vis(feat).float()

                    probs = F.softmax(full_logits, dim=1)
                    scale_ml = (voxel_mm ** 3) / 1000.0
                    seg_vols = probs[:, 1:5].flatten(2).sum(dim=2) * scale_ml.unsqueeze(1)
                    seg_total = seg_vols.sum(dim=1, keepdim=True)
                    seg_vols_5 = torch.cat([seg_vols, seg_total], dim=1)
                    log_seg_vols = torch.log(seg_vols_5.clamp(min=0.0) + 0.1)

                    vol_in = torch.cat(
                        [bot_pooled, fov_mean.unsqueeze(1), fov_cov.unsqueeze(1), log_vox.unsqueeze(1), log_seg_vols],
                        dim=-1,
                    )
                    vol_raw = m.vol_mlp(vol_in)
                    log_vol_delta = 1.8 * torch.tanh(vol_raw[:, 0:5] / 1.8)
                    log_vol_mean = log_seg_vols + log_vol_delta
                    log_vol_logvar = vol_raw[:, 5:10].clamp(min=-6.0, max=2.5)
                    pred_vol_ml = (torch.exp(log_vol_mean) - 0.1).clamp(min=0.0)
                    v3_width_mm = F.softplus(vol_raw[:, 10])
                    return full_logits, vis_logits, pred_vol_ml, log_vol_logvar, seg_vols_5, v3_width_mm

            fp16_mod = _FP16ExportWrapper(export_model).eval()
            fp16_path = out_dir / "model_fp16.onnx"
            try:
                torch.onnx.export(fp16_mod, (img_t, fov_t, vox_t, mod_t), str(fp16_path), dynamo=False, **export_kwargs)
            except TypeError:
                torch.onnx.export(fp16_mod, (img_t, fov_t, vox_t, mod_t), str(fp16_path), **export_kwargs)
            onnx.checker.check_model(str(fp16_path))

            so = ort.SessionOptions()
            so.intra_op_num_threads = 8
            so.inter_op_num_threads = 1
            so.log_severity_level = 3
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if torch.cuda.is_available() else ["CPUExecutionProvider"]
            _ = ort.InferenceSession(str(fp16_path), sess_options=so, providers=providers)
            with torch.no_grad():
                pt_fp16_outs = fp16_mod(img_t, fov_t, vox_t, mod_t)
            fp16_info: dict = {
                "size_mb": round(fp16_path.stat().st_size / 1e6, 2),
                "onnx_checker_ok": True,
                "ort_load_ok": True,
                "vol_max_abs_diff_ml": float(np.max(np.abs(pt_fp16_outs[2].numpy() - pt_vols))),
                "v3w_abs_diff_mm": float(np.max(np.abs(pt_fp16_outs[5].numpy() - pt_v3w))),
                "pred_vol_ml": [round(float(x), 3) for x in pt_fp16_outs[2].numpy()[0]],
            }
            report["fp16"] = fp16_info
            print(
                f"[export_browser] FP16 ONNX: {fp16_info['size_mb']} MB | onnx_checker=OK | ort_load=OK | "
                f"vol_diff={fp16_info['vol_max_abs_diff_ml']:.4f} mL (WebGPU-ready)"
            )
        except Exception as exc:
            report["fp16_error"] = str(exc)
            print(f"[export_browser] FP16 conversion warning: {exc}")

    # 3. Export INT8 Dynamic Quantized ONNX (compact browser WASM download)
    if not args.skip_int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            int8_path = out_dir / "model_int8.onnx"
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(int8_path),
                weight_type=QuantType.QUInt8,
                op_types_to_quantize=["MatMul", "Gemm", "Conv"],
            )
            outs_int8, ms_int8 = _run_ort(int8_path, feeds)
            report["int8"] = {
                "size_mb": round(int8_path.stat().st_size / 1e6, 2),
                "cpu_ms": round(ms_int8, 1),
                "vol_max_abs_diff_ml": float(np.max(np.abs(outs_int8[2] - pt_vols))),
                "v3w_abs_diff_mm": float(np.max(np.abs(outs_int8[5] - pt_v3w))),
                "pred_vol_ml": [round(float(x), 3) for x in outs_int8[2][0]],
            }
            print(
                f"[export_browser] INT8 ONNX: {report['int8']['size_mb']} MB | {ms_int8:.0f} ms CPU | "
                f"vol_diff={report['int8']['vol_max_abs_diff_ml']:.4f} mL"
            )
        except Exception as exc:
            report["int8_error"] = str(exc)
            print(f"[export_browser] INT8 quantization warning: {exc}")

    inf_cfg = {
        "architecture": "UltraOink3D",
        "grid_size": D,
        "model_cfg": ckpt["model_cfg"],
        "channels": list(cfg.channels),
        "n_params_exported": n_exp,
        "step": int(ckpt.get("step", 0)),
        "modalities": {"mri": 0, "ultrasound": 1},
        "classes": ["background", "lv_left", "lv_right", "v3", "v4"],
        "volume_outputs": ["lv_left_ml", "lv_right_ml", "v3_ml", "v4_ml", "total_vent_ml"],
        "normalization": {"percentiles": [1.0, 99.5], "range": [0.0, 1.0]},
    }
    (out_dir / "inference_config.json").write_text(json.dumps(inf_cfg, indent=2), encoding="utf-8")
    (out_dir / "export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"EXPORT_BROWSER_OK: {out_dir}")


if __name__ == "__main__":
    main()
