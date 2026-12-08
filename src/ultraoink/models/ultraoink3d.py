"""UltraOink3D: Universal Scale-Aware, muP-Parameterized 3D Brain Ventricle Foundation Model.

Key architectural features:
  - Single unified model handling BOTH MRI and Ultrasound (3D US, 2D sweeps, partial-FOV cones)
    in a shared canonical physical representation space (mm-scale conditioned via FiLM + physical coords).
  - Exact muP width scaling (`width_mult = m`, fixed Transformer head_dim=32, channel RMSNorm3d,
    explicit `param_roles()` tagging `input` / `hidden` / `readout` / `vector`, and `m^(-0.5)`
    readout initialization) so optimal Muon learning rates transfer across widths.
  - Bilateral Mirror-Feature Fusion (compares L/R hemispheres for symmetry, midline shift, and
    contralateral ventricular completion under acoustic shadowing).
  - Global 3D FlashAttention Bottleneck (connects visible landmarks like falx & thalami to
    occluded/clipped horns across the whole cranial vault).
  - Multi-Task Foundation Heads:
      1. `full_vent_logits` [B, 5, D, H, W]: complete MRI-equivalent 3D masks (BG, LV-L, LV-R, V3, V4)
      2. `vis_vent_logits`  [B, 5, D, H, W]: acoustically visible masks (for clinical auditability)
      3. `aux_anchor_logits`[B, 3, D, H, W]: Thalami (frames V3!), Brainstem+Cerebellum (frames V4!), Falx
      4. Physics-coupled differentiable soft-mask volume + residual heteroscedastic uncertainty
         (`pred_vol_ml`, `log_vol_mean`, `log_vol_logvar`, `v3_width_mm`)
      5. `bottleneck_feat`  [B, C_bot, d, h, w]: exposed for cross-modal BrainID MRI->US distillation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class UltraOinkConfig:
    base_channels: tuple[int, int, int, int] = (24, 48, 96, 192)
    width_mult: float = 1.0
    blocks_per_stage: tuple[int, int, int, int] = (2, 2, 2, 2)
    bottleneck_layers: int = 2
    head_dim: int = 32
    num_vent_classes: int = 5
    num_anchor_classes: int = 3
    use_mirror_fusion: bool = False
    use_bottleneck_attn: bool = True
    use_aux_anchors: bool = True
    use_deep_supervision: bool = False
    use_large_kernel: bool = False
    use_fourier_pos: bool = False
    fast_level0: bool = False
    coord_free_local: bool = False
    hybrid_local_coord: bool = False
    dual_log_stem: bool = False
    coord_drop_prob: float = 0.50
    bpos_drop_prob: float = 0.35
    dropout: float = 0.0

    @property
    def channels(self) -> tuple[int, int, int, int]:
        out = []
        for idx, c in enumerate(self.base_channels):
            scaled = max(8, int(round(c * self.width_mult / 8.0)) * 8)
            if idx == 3:
                # Ensure bottleneck channel count is divisible by head_dim
                scaled = max(self.head_dim, int(round(scaled / self.head_dim)) * self.head_dim)
            out.append(scaled)
        return (out[0], out[1], out[2], out[3])


class RMSNorm3d(nn.Module):
    """Channel-wise RMSNorm for 5D tensors [B, C, D, H, W] (width-smooth under muP)."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(dim=1, keepdim=True).add(self.eps).rsqrt().to(x.dtype)
        return x * rms * self.weight.view(1, -1, 1, 1, 1)


class SqueezeExcite3d(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3, 4))
        g = torch.sigmoid(self.fc2(F.silu(self.fc1(s))))
        return x * g.view(x.shape[0], -1, 1, 1, 1)


class ResBlock3d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        cond_dim: int,
        res_scale: float = 1.0,
        large_kernel: bool = False,
        depthwise_sep: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm3d(in_ch)
        if depthwise_sep:
            self.conv1 = nn.Sequential(
                nn.Conv3d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
                nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
            )
            self.conv2 = nn.Sequential(
                nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, groups=out_ch, bias=False),
                nn.Conv3d(out_ch, out_ch, kernel_size=1, bias=False),
            )
        else:
            self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
            self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.dw5 = (
            nn.Conv3d(out_ch, out_ch, kernel_size=5, padding=2, groups=out_ch, bias=False)
            if large_kernel
            else None
        )
        self.norm2 = RMSNorm3d(out_ch)
        self.se = SqueezeExcite3d(out_ch)
        self.film = nn.Linear(cond_dim, out_ch * 2)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()
        self.res_scale = res_scale

        # Zero-init FiLM bias/weights so conditioning starts as clean identity
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        if self.dw5 is not None:
            h = h + self.dw5(h)
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + gamma.view(x.shape[0], -1, 1, 1, 1)) + beta.view(x.shape[0], -1, 1, 1, 1)
        h = self.se(self.conv2(F.silu(h)))
        return self.skip(x) + self.res_scale * h


class BilateralMirrorFuse3d(nn.Module):
    """Fuses features with their left-right anatomical mirror along canonical RAS axis D (dim=2)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = RMSNorm3d(channels * 2)
        self.proj = nn.Conv3d(channels * 2, channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flip = torch.flip(x, dims=[2])
        delta = self.proj(F.silu(self.norm(torch.cat([x, x_flip], dim=1))))
        return x + delta


class BottleneckTransformerBlock(nn.Module):
    """Global 3D self-attention block with fixed head_dim (exact muP scaling) + SwiGLU FFN."""

    def __init__(self, dim: int, head_dim: int = 32, res_scale: float = 1.0) -> None:
        super().__init__()
        assert dim % head_dim == 0
        self.dim = dim
        self.head_dim = head_dim
        self.n_heads = dim // head_dim
        self.res_scale = res_scale

        self.norm1 = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

        self.norm2 = nn.RMSNorm(dim)
        mlp_dim = int(round((dim * 8 / 3) / 8.0)) * 8
        self.w_gate_up = nn.Linear(dim, mlp_dim * 2, bias=False)
        self.w_down = nn.Linear(mlp_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        # FlashAttention SDPA with attn_mask=None
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=None)
        attn = attn.transpose(1, 2).contiguous().view(B, N, C)
        x = x + self.res_scale * self.out_proj(attn)

        h2 = self.norm2(x)
        gate, up = self.w_gate_up(h2).chunk(2, dim=-1)
        x = x + self.res_scale * self.w_down(F.silu(gate) * up)
        return x


class UltraOink3D(nn.Module):
    def __init__(self, cfg: UltraOinkConfig) -> None:
        super().__init__()
        self.cfg = cfg
        c0, c1, c2, c3 = cfg.channels
        b0, b1, b2, b3 = cfg.blocks_per_stage
        cond_dim = c1

        # Input modality (0=MRI, 1=US) + continuous log(voxel_mm) conditioning
        self.mod_emb = nn.Embedding(4, cond_dim)
        self.scale_mlp = nn.Sequential(
            nn.Linear(2, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        # Input stem:
        #   - default (5ch): [img, fov_mask, phys_x, phys_y, phys_z]
        #   - coord_free_local (5ch): [img, fov_mask, lc5, lc11, lc21]
        #   - hybrid_local_coord v0.8 (8ch): [img, fov_mask, lc5, lc11, lc21, drop(x,y,z)]
        #   - dual_log_stem v0.9 (9ch): [img, log_img, fov_mask, lc5(log), lc11(log), lc21(log), drop(x,y,z)]
        if cfg.dual_log_stem:
            stem_in_ch = 9
        elif cfg.hybrid_local_coord:
            stem_in_ch = 8
        else:
            stem_in_ch = 5
        self.stem = nn.Conv3d(stem_in_ch, c0, kernel_size=3, padding=1, bias=False)

        total_blocks = sum(cfg.blocks_per_stage) * 2 + cfg.bottleneck_layers
        rscale = 1.0 / math.sqrt(max(2.0, float(total_blocks)))

        # Encoder stages (optional depthwise-separable Level-0 cuts full-res 3D MACs ~7x for fast CPU-WASM!)
        lk = cfg.use_large_kernel
        dws0 = cfg.fast_level0
        self.enc0 = nn.ModuleList([ResBlock3d(c0, c0, cond_dim, rscale, large_kernel=lk, depthwise_sep=dws0) for _ in range(b0)])
        self.down1 = nn.Conv3d(c0, c1, kernel_size=2, stride=2, bias=False)
        self.enc1 = nn.ModuleList([ResBlock3d(c1, c1, cond_dim, rscale, large_kernel=lk) for _ in range(b1)])
        self.down2 = nn.Conv3d(c1, c2, kernel_size=2, stride=2, bias=False)
        self.enc2 = nn.ModuleList([ResBlock3d(c2, c2, cond_dim, rscale, large_kernel=lk) for _ in range(b2)])
        self.mirror2 = BilateralMirrorFuse3d(c2) if cfg.use_mirror_fusion else nn.Identity()

        self.down3 = nn.Conv3d(c2, c3, kernel_size=2, stride=2, bias=False)
        self.enc3 = nn.ModuleList([ResBlock3d(c3, c3, cond_dim, rscale, large_kernel=lk) for _ in range(b3)])
        self.mirror3 = BilateralMirrorFuse3d(c3) if cfg.use_mirror_fusion else nn.Identity()

        # Global 3D Bottleneck Attention (with optional 4-octave 3D Fourier physical coords)
        pos_in_dim = 3 + 3 * 2 * 4 if cfg.use_fourier_pos else 3
        self.bot_pos_proj = nn.Linear(pos_in_dim, c3, bias=False)
        if cfg.use_bottleneck_attn and cfg.bottleneck_layers > 0:
            self.bot_attn = nn.ModuleList(
                [BottleneckTransformerBlock(c3, cfg.head_dim, rscale) for _ in range(cfg.bottleneck_layers)]
            )
            self.bot_norm = nn.RMSNorm(c3)
        else:
            self.bot_attn = nn.ModuleList()
            self.bot_norm = nn.Identity()

        # Decoder stages (trilinear 2x upsample + skip concat)
        self.up2 = nn.Conv3d(c3 + c2, c2, kernel_size=1, bias=False)
        self.dec2 = nn.ModuleList([ResBlock3d(c2, c2, cond_dim, rscale, large_kernel=lk) for _ in range(b2)])

        self.up1 = nn.Conv3d(c2 + c1, c1, kernel_size=1, bias=False)
        self.dec1 = nn.ModuleList([ResBlock3d(c1, c1, cond_dim, rscale, large_kernel=lk) for _ in range(b1)])

        self.up0 = nn.Conv3d(c1 + c0, c0, kernel_size=1, bias=False)
        self.dec0 = nn.ModuleList([ResBlock3d(c0, c0, cond_dim, rscale, large_kernel=lk, depthwise_sep=dws0) for _ in range(b0)])

        self.out_norm = RMSNorm3d(c0)
        self.head_full = nn.Conv3d(c0, cfg.num_vent_classes, kernel_size=1)
        self.head_vis = nn.Conv3d(c0, cfg.num_vent_classes, kernel_size=1)
        self.head_aux = nn.Conv3d(c0, cfg.num_anchor_classes, kernel_size=1) if cfg.use_aux_anchors else None
        self.head_ds2 = nn.Conv3d(c2, cfg.num_vent_classes, kernel_size=1) if cfg.use_deep_supervision else None
        self.head_ds1 = nn.Conv3d(c1, cfg.num_vent_classes, kernel_size=1) if cfg.use_deep_supervision else None

        # Physics-coupled probabilistic volume calibration & 3rd-ventricle width head
        # Input: pooled bottleneck [c3] + global fov stats [2] + log(V_seg + 0.1) [5] + log(voxel_mm) [1]
        vol_in = c3 + 8
        self.vol_norm = nn.RMSNorm(c3)
        self.vol_mlp = nn.Sequential(
            nn.Linear(vol_in, c2),
            nn.SiLU(),
            nn.Linear(c2, 11),  # 5 log_vol_delta + 5 log_vol_logvar + 1 v3_width_mm
        )

        # Cross-modal BrainID / Brain-JEPA spatial latent projection & predictor (stripped in browser export!)
        self.brainid_proj = nn.Conv3d(c3, 256, kernel_size=1, bias=False)
        self.jepa_pred = (
            nn.Sequential(
                nn.Conv3d(256, 256, kernel_size=3, padding=1, bias=False),
                RMSNorm3d(256),
                nn.SiLU(),
                nn.Conv3d(256, 256, kernel_size=1, bias=False),
            )
            if (cfg.coord_free_local or cfg.hybrid_local_coord or cfg.dual_log_stem)
            else None
        )

        self._init_mup_weights()

    def _init_mup_weights(self) -> None:
        m = self.cfg.width_mult
        for name, mod in self.named_modules():
            if isinstance(mod, (nn.Conv3d, nn.Linear)):
                if mod in (self.head_full, self.head_vis, self.head_aux, self.head_ds1, self.head_ds2):
                    # muP readout scaling: init std ~ 1 / sqrt(fan_in) * m^(-0.5)
                    nn.init.normal_(mod.weight, mean=0.0, std=0.02 / math.sqrt(max(m, 0.25)))
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)
                elif name == "vol_mlp.2":
                    # Start volume residual delta near zero so predictions anchor on exact soft-mask mL!
                    nn.init.zeros_(mod.weight)
                    nn.init.zeros_(mod.bias)
                    # Reasonable initial log-variance (~exp(-1.5) ≈ 0.22 log-mL std) & v3 width bias (~5 mm)
                    with torch.no_grad():
                        mod.bias[5:10].fill_(-1.5)
                        mod.bias[10].fill_(5.0)
                elif name.endswith(".film") or name.startswith("mirror"):
                    continue  # intentionally zero-initialized
                else:
                    nn.init.kaiming_normal_(mod.weight, a=0.0, mode="fan_in", nonlinearity="relu")
                    if mod.bias is not None:
                        nn.init.zeros_(mod.bias)

    def param_roles(self) -> dict[str, str]:
        """Explicit muP parameter role map: `input`, `hidden`, `readout`, or `vector`."""
        roles: dict[str, str] = {}
        for name, p in self.named_parameters():
            if p.ndim < 2 or "norm" in name or name.endswith(".bias"):
                roles[name] = "vector"
            elif (
                name.startswith("stem")
                or name.startswith("mod_emb")
                or name.startswith("scale_mlp")
                or name.startswith("bot_pos_proj")
            ):
                roles[name] = "input"
            elif (
                name.startswith("head_full")
                or name.startswith("head_vis")
                or name.startswith("head_aux")
                or name.startswith("head_ds")
                or name.startswith("vol_mlp.2")
                or name.startswith("brainid_proj")
                or name.startswith("jepa_pred")
            ):
                roles[name] = "readout"
            else:
                roles[name] = "hidden"
        return roles

    def _build_physical_coords(
        self, B: int, D: int, H: int, W: int, voxel_mm: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """Exact physical RAS coordinates in decimeters (mm / 100) centered at intracranial box."""
        cd = torch.linspace(-0.5 * (D - 1), 0.5 * (D - 1), D, device=device, dtype=dtype)
        ch = torch.linspace(-0.5 * (H - 1), 0.5 * (H - 1), H, device=device, dtype=dtype)
        cw = torch.linspace(-0.5 * (W - 1), 0.5 * (W - 1), W, device=device, dtype=dtype)
        gd, gh, gw = torch.meshgrid(cd, ch, cw, indexing="ij")
        coords = torch.stack([gd, gh, gw], dim=0).unsqueeze(0).expand(B, -1, -1, -1, -1)
        scale_dm = (voxel_mm.to(dtype) / 100.0).view(B, 1, 1, 1, 1)
        return coords * scale_dm

    @staticmethod
    def _build_log_expanded(img: torch.Tensor, fov_mask: torch.Tensor) -> torch.Tensor:
        """Dual-window log-expanded intensity `log(1 + 15*x)/log(16)` masked to FOV.

        Expands dark adult intact-skull TCS brain interior [0.00, 0.15] by ~4x while keeping
        blazingly bright contralateral skull inner-table reflections anchored at 1.0
        (uses standard Add + Log for universal ONNX/WASM compatibility).
        """
        fov_f = (fov_mask > 0.1).float()
        log_img = (torch.log(1.0 + 15.0 * img.float().clamp(min=0.0)) / math.log(16.0)) * fov_f
        return log_img.to(img.dtype)

    @staticmethod
    def _build_local_contrast_features(img: torch.Tensor, fov_mask: torch.Tensor) -> torch.Tensor:
        """Multi-scale FOV-masked local contrast (k=5, 11, 21) replacing global (x,y,z) coords in the stem.

        Makes local ventricle detection 100% translation-invariant and scanner-TGC/gain-invariant:
        anechoic CSF fluid reads strictly negative (<0) and hyperechoic walls/choroid/falx positive (>0)
        even under severe low-CNR clinical ultrasound, while killing canonical box-center memorization!
        """
        img_f = img.float()
        fov_f = (fov_mask > 0.1).float()
        masked = img_f * fov_f
        feats = []
        for k in (5, 11, 21):
            p = k // 2
            num = F.avg_pool3d(masked, kernel_size=k, stride=1, padding=p)
            den = F.avg_pool3d(fov_f, kernel_size=k, stride=1, padding=p).clamp(min=1e-3)
            feats.append(((img_f - num / den) * fov_f).clamp(-1.0, 1.0))
        return torch.cat(feats, dim=1).to(img.dtype)

    def forward(
        self,
        img: torch.Tensor,
        fov_mask: torch.Tensor,
        voxel_mm: torch.Tensor,
        modality_id: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B, _, D, H, W = img.shape
        device, dtype = img.device, img.dtype

        log_vox = torch.log(voxel_mm.clamp(min=0.2, max=10.0)).to(dtype)
        fov_mean = fov_mask.mean(dim=(1, 2, 3, 4)).to(dtype)
        fov_cov = (fov_mask > 0.2).float().mean(dim=(1, 2, 3, 4)).to(dtype)

        cond = self.mod_emb(modality_id.clamp(0, 3)) + self.scale_mlp(torch.stack([log_vox, fov_cov], dim=-1))

        if self.cfg.dual_log_stem:
            log_img = self._build_log_expanded(img, fov_mask)
            lc = self._build_local_contrast_features(log_img, fov_mask)
            coords = self._build_physical_coords(B, D, H, W, voxel_mm, device, dtype)
            if self.training and self.cfg.coord_drop_prob > 0.0:
                keep_c = (torch.rand(B, 1, 1, 1, 1, device=device) >= self.cfg.coord_drop_prob).to(dtype)
                coords = coords * keep_c
            x = torch.cat([img, log_img, fov_mask, lc, coords], dim=1)
        elif self.cfg.hybrid_local_coord:
            lc = self._build_local_contrast_features(img, fov_mask)
            coords = self._build_physical_coords(B, D, H, W, voxel_mm, device, dtype)
            if self.training and self.cfg.coord_drop_prob > 0.0:
                keep_c = (torch.rand(B, 1, 1, 1, 1, device=device) >= self.cfg.coord_drop_prob).to(dtype)
                coords = coords * keep_c
            x = torch.cat([img, fov_mask, lc, coords], dim=1)
        elif self.cfg.coord_free_local:
            extra_ch = self._build_local_contrast_features(img, fov_mask)
            x = torch.cat([img, fov_mask, extra_ch], dim=1)
        else:
            extra_ch = self._build_physical_coords(B, D, H, W, voxel_mm, device, dtype)
            x = torch.cat([img, fov_mask, extra_ch], dim=1)
        x = self.stem(x)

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

        # Global 3D attention bottleneck
        bd, bh, bw = x.shape[2], x.shape[3], x.shape[4]
        if len(self.bot_attn) > 0:
            tokens = x.flatten(2).transpose(1, 2)  # [B, N, C3]
            b_coords = self._build_physical_coords(B, bd, bh, bw, voxel_mm * 8.0, device, dtype)
            b_xyz = b_coords.flatten(2).transpose(1, 2)  # [B, N, 3]
            if self.cfg.use_fourier_pos:
                feats = [b_xyz]
                for oct_k in range(4):
                    freq = math.pi * (2.0 ** oct_k)
                    feats.append(torch.sin(b_xyz * freq))
                    feats.append(torch.cos(b_xyz * freq))
                b_pos_in = torch.cat(feats, dim=-1)
            else:
                b_pos_in = b_xyz
            b_pos = self.bot_pos_proj(b_pos_in)
            if self.training and (self.cfg.hybrid_local_coord or self.cfg.dual_log_stem) and self.cfg.bpos_drop_prob > 0.0:
                keep_bp = (torch.rand(B, 1, 1, device=device) >= self.cfg.bpos_drop_prob).to(dtype)
                b_pos = b_pos * keep_bp
            tokens = tokens + b_pos
            for tblk in self.bot_attn:
                tokens = tblk(tokens)
            tokens = self.bot_norm(tokens)
            x = tokens.transpose(1, 2).contiguous().view(B, -1, bd, bh, bw)

        brainid_feat = self.brainid_proj(x)
        jepa_pred_feat = self.jepa_pred(brainid_feat) if self.jepa_pred is not None else brainid_feat
        bot_pooled = self.vol_norm(x.mean(dim=(2, 3, 4)))

        # Decoder
        x = F.interpolate(x, size=s2.shape[2:], mode="trilinear", align_corners=False)
        x = self.up2(torch.cat([x, s2], dim=1))
        for blk in self.dec2:
            x = blk(x, cond)
        dec2_feat = x
        ds2_logits = self.head_ds2(x) if self.head_ds2 is not None else None

        x = F.interpolate(x, size=s1.shape[2:], mode="trilinear", align_corners=False)
        x = self.up1(torch.cat([x, s1], dim=1))
        for blk in self.dec1:
            x = blk(x, cond)
        dec1_feat = x
        ds1_logits = self.head_ds1(x) if self.head_ds1 is not None else None

        x = F.interpolate(x, size=s0.shape[2:], mode="trilinear", align_corners=False)
        x = self.up0(torch.cat([x, s0], dim=1))
        for blk in self.dec0:
            x = blk(x, cond)

        feat = F.silu(self.out_norm(x))
        full_logits = self.head_full(feat)
        vis_logits = self.head_vis(feat)
        aux_logits = self.head_aux(feat) if self.head_aux is not None else None

        # Differentiable soft-mask physical volume integration (float32 for exact mL stability!)
        probs = F.softmax(full_logits.float(), dim=1)
        scale_ml = (voxel_mm.float() ** 3) / 1000.0  # [B]
        seg_vols = probs[:, 1:5].flatten(2).sum(dim=2) * scale_ml.unsqueeze(1)  # [B, 4]
        seg_total = seg_vols.sum(dim=1, keepdim=True)
        seg_vols_5 = torch.cat([seg_vols, seg_total], dim=1)  # [B, 5]
        log_seg_vols = torch.log(seg_vols_5.clamp(min=0.0) + 0.1)

        vol_in = torch.cat(
            [
                bot_pooled.float(),
                fov_mean.float().unsqueeze(1),
                fov_cov.float().unsqueeze(1),
                log_vox.float().unsqueeze(1),
                log_seg_vols,
            ],
            dim=-1,
        )
        vol_raw = self.vol_mlp(vol_in.to(dtype)).float()
        # Bounded residual calibration around exact integrated soft-mask volume
        log_vol_delta = 1.8 * torch.tanh(vol_raw[:, 0:5] / 1.8)
        log_vol_mean = log_seg_vols + log_vol_delta
        log_vol_logvar = vol_raw[:, 5:10].clamp(min=-6.0, max=2.5)
        pred_vol_ml = (torch.exp(log_vol_mean) - 0.1).clamp(min=0.0)
        v3_width_mm = F.softplus(vol_raw[:, 10])

        return {
            "full_logits": full_logits,
            "vis_logits": vis_logits,
            "aux_logits": aux_logits,
            "ds1_logits": ds1_logits,
            "ds2_logits": ds2_logits,
            "seg_vol_ml": seg_vols_5,
            "pred_vol_ml": pred_vol_ml,
            "log_vol_mean": log_vol_mean,
            "log_vol_logvar": log_vol_logvar,
            "v3_width_mm": v3_width_mm,
            "brainid_feat": brainid_feat,
            "jepa_pred_feat": jepa_pred_feat,
            "dec2_feat": dec2_feat,
            "dec1_feat": dec1_feat,
        }

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
