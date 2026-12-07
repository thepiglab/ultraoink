"""Muon (MomentUm Orthogonalized by Newton-Schulz) + muP + AdamW/SOAP companions.

Designed specifically for 3D volumetric neuroimaging foundation models:
  - Supports both 2D linear/attention weights AND 5D Conv3d hidden kernels
    (reshaped cleanly to [C_out, C_in * kD * kH * kW] for Newton-Schulz orthogonalization).
  - Keeps input stems, depthwise convs (groups > 1), output readouts, norms, biases,
    and embeddings on AdamW.
  - Exact spectral muP scaling with `width_mult = m = W / W_base`:
      * hidden matrices on Muon:  RMS scale 0.2 * sqrt(max(fan_out, fan_in)) * m^(-0.5),
                                  independent decoupled WD
      * hidden matrices on AdamW: lr / m, wd * m
      * readout heads on AdamW:   lr / m, wd * m (init scaled by m^(-0.5) in model)
      * input stems & vectors:    lr unchanged
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable

import torch
from torch import Tensor

NS_COEFFS = (3.4445, -4.7750, 2.0315)


def zeropower_via_newtonschulz(
    G: Tensor,
    steps: int = 5,
    dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Quintic Newton-Schulz orthogonalization of batched matrices G [..., m, n]."""
    a, b, c = NS_COEFFS
    X = G.to(dtype)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Batched Newton-Schulz Muon optimizer supporting 2D matrices and 3D Conv kernels.

    Supports three modes:
      - Classic Muon (`normuon=False, cautious=False`)
      - Cautious Muon (`cautious=True`): sign-agreement masking with gradient
      - NorMuon (`normuon=True`): neuron-wise (row-wise) second-moment adaptive normalization
        after Newton-Schulz orthogonalization (preserves orthogonal direction while equalizing
        per-output-channel / per-neuron step norms).
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        ns_dtype: torch.dtype | None = None,
        scale_mult: float = 1.0,
        cautious: bool = False,
        normuon: bool = False,
        beta2: float = 0.95,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            ns_dtype=ns_dtype,
            scale_mult=scale_mult,
            cautious=cautious,
            normuon=normuon,
            beta2=beta2,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            mom = group["momentum"]
            wd = group["weight_decay"]
            cautious = group["cautious"]
            normuon = group["normuon"]
            beta2 = group["beta2"]

            buckets: dict[tuple[tuple[int, int], torch.device], list[tuple[Tensor, Tensor, Tensor]]] = defaultdict(list)
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1.0 - mom)
                u = g.lerp(buf, mom) if group["nesterov"] else buf
                u2d = u.reshape(u.shape[0], -1)
                buckets[(tuple(u2d.shape), u2d.device)].append((p, u2d, g))

            for (shape, device), items in buckets.items():
                ns_dtype = group["ns_dtype"] or (torch.bfloat16 if device.type == "cuda" else torch.float32)
                O = zeropower_via_newtonschulz(
                    torch.stack([u for _, u, _ in items]),
                    steps=group["ns_steps"],
                    dtype=ns_dtype,
                )
                # Moonshot RMS-matching scale (0.2 * sqrt(max(m, n))) x muP spectral factor
                scale = 0.2 * (max(shape) ** 0.5) * group["scale_mult"]
                for (p, _, g), o in zip(items, O):
                    if normuon:
                        state = self.state[p]
                        v_row = o.float().pow(2).mean(dim=-1, keepdim=True)  # [m, 1]
                        if "normuon_v" not in state:
                            state["normuon_v"] = v_row.clone()
                        else:
                            state["normuon_v"].lerp_(v_row, 1.0 - beta2)
                        # Normalize per-row RMS while keeping overall Frobenius norm matched to o
                        denom = state["normuon_v"].sqrt().clamp(min=1e-6)
                        o_norm = o.float() / denom
                        renorm = (o.float().norm() / (o_norm.norm() + 1e-8)).clamp(0.1, 10.0)
                        o = (o_norm * renorm).to(o.dtype)
                    upd = o.reshape(p.shape).to(p.dtype)
                    if cautious:
                        mask = (upd * g > 0).to(p.dtype)
                        mask = mask / (mask.mean().clamp(min=1e-3))
                        upd = upd * mask
                    if wd:
                        p.mul_(1.0 - lr * wd)
                    p.add_(upd, alpha=-lr * scale)
        return loss


def is_muon_param(name: str, p: Tensor, module: torch.nn.Module | None, role: str) -> bool:
    """Only hidden 2D matrices & non-depthwise hidden 3D conv kernels go to Muon."""
    if p.ndim < 2 or getattr(p, "no_muon", False):
        return False
    if role in ("input", "readout", "vector"):
        return False
    if isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)) and module.groups > 1:
        return False
    if isinstance(module, torch.nn.Embedding):
        return False
    # Avoid degenerate 1xN or Nx1 matrices
    m, n = p.shape[0], p.numel() // p.shape[0]
    return min(m, n) >= 2


def build_mup_optimizers(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float = 0.01,
    optimizer_type: str = "muon",
    width_mult: float = 1.0,
    betas: tuple[float, float] = (0.9, 0.95),
    cautious_muon: bool = False,
    lr_mult_fn: Callable[[str], float] | None = None,
) -> list[torch.optim.Optimizer]:
    """Build exact muP-scaled optimizers (`muon`, `cautious_muon`, `normuon`, or `adamw`)."""
    if optimizer_type not in ("muon", "cautious_muon", "normuon", "adamw"):
        raise ValueError(f"Unsupported optimizer_type: {optimizer_type!r}")
    use_muon = optimizer_type in ("muon", "cautious_muon", "normuon")
    cautious = cautious_muon or (optimizer_type == "cautious_muon")
    normuon = optimizer_type == "normuon"

    owners: dict[int, torch.nn.Module] = {}
    for mod in model.modules():
        for p in mod.parameters(recurse=False):
            owners[id(p)] = mod

    roles = model.param_roles() if hasattr(model, "param_roles") else {}
    groups: dict[tuple[str, float, float, float], list[Tensor]] = defaultdict(list)

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        role = roles.get(name, "hidden" if p.ndim >= 2 else "vector")
        mult = lr_mult_fn(name) if lr_mult_fn else 1.0
        smult = 1.0
        wd_mult = 1.0

        if use_muon and is_muon_param(name, p, owners.get(id(p)), role):
            kind = "muon"
            if width_mult != 1.0 and role == "hidden":
                # Spectral muP: keeps ||Delta W||_spec / ||W||_spec invariant with width_mult
                smult = width_mult ** (-0.5)
        else:
            no_dec = p.ndim < 2 or role == "vector" or getattr(p, "no_decay", False)
            kind = "no_decay" if no_dec else "decay"
            if width_mult != 1.0 and role in ("hidden", "readout"):
                mult /= width_mult
                if kind == "decay":
                    # Independent weight decay: (lr / m) * (wd * m) = lr * wd
                    wd_mult = width_mult

        wd = 0.0 if kind == "no_decay" else weight_decay * wd_mult
        groups[(kind, mult, smult, wd)].append(p)

    adam_groups, muon_groups = [], []
    for (kind, mult, smult, wd), ps in groups.items():
        g = {"params": ps, "lr": lr * mult, "weight_decay": wd}
        if kind == "muon":
            g["scale_mult"] = smult
            muon_groups.append(g)
        else:
            adam_groups.append(g)

    dev_type = next(model.parameters()).device.type
    fused = dev_type == "cuda"
    opts: list[torch.optim.Optimizer] = []
    if adam_groups:
        opts.append(torch.optim.AdamW(adam_groups, lr=lr, betas=betas, fused=fused))
    if muon_groups:
        opts.append(Muon(muon_groups, lr=lr, weight_decay=weight_decay, cautious=cautious, normuon=normuon))

    for opt in opts:
        for g in opt.param_groups:
            g["base_lr"] = g["lr"]
    return opts
