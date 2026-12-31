"""Fused native LoRA linear residual kernel with torch.compile compatibility.

Uses cuBLAS ``torch.addmm(org_out, h, up_w.T, beta=1.0, alpha=scale)`` to fuse
``lora_up`` projection, scalar ``scale``, and residual addition into a single
GEMM epilogue, eliminating the intermediate ``[M, out_features]`` allocation
and both full-tensor elementwise passes (``mul`` + ``add``). Backward pushes
``scale`` onto the low-rank ``[M, r]`` activation instead of full ``grad_out``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


@torch.library.custom_op("amecore_kernels::fused_lora_linear_fwd", mutates_args=())
def _fused_lora_linear_fwd_op(
    org_out: Tensor,
    x: Tensor,
    down_w: Tensor,
    up_w: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor]:
    orig_shape = org_out.shape
    x_2d = x.reshape(-1, x.shape[-1])
    org_2d = org_out.reshape(-1, orig_shape[-1])
    h = torch.mm(x_2d, down_w.t())
    out_2d = torch.addmm(org_2d, h, up_w.t(), beta=1.0, alpha=float(scale))
    return out_2d.reshape(orig_shape), h


@_fused_lora_linear_fwd_op.register_fake
def _fused_lora_linear_fwd_fake(
    org_out: Tensor,
    x: Tensor,
    down_w: Tensor,
    up_w: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor]:
    m = x.numel() // x.shape[-1]
    r = down_w.shape[0]
    return torch.empty_like(org_out), torch.empty((m, r), device=x.device, dtype=x.dtype)


@torch.library.custom_op("amecore_kernels::fused_lora_linear_bwd", mutates_args=())
def _fused_lora_linear_bwd_op(
    grad_out: Tensor,
    x: Tensor,
    h: Tensor,
    down_w: Tensor,
    up_w: Tensor,
    scale: float,
    need_dx: bool,
    need_ddown: bool,
    need_dup: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    g_2d = grad_out.reshape(-1, grad_out.shape[-1])
    if g_2d.dtype != up_w.dtype:
        g_2d = g_2d.to(up_w.dtype)
    x_2d = x.reshape(-1, x.shape[-1])
    s = float(scale)

    if need_dx or need_ddown:
        d_h = torch.mm(g_2d, up_w)
        if s != 1.0:
            d_h.mul_(s)
    else:
        d_h = torch.empty((0,), device=grad_out.device, dtype=grad_out.dtype)

    if need_dup:
        h_s = h * s if s != 1.0 else h
        d_up = torch.mm(g_2d.t(), h_s)
    else:
        d_up = torch.empty((0,), device=up_w.device, dtype=up_w.dtype)

    if need_ddown:
        d_down = torch.mm(d_h.t(), x_2d)
    else:
        d_down = torch.empty((0,), device=down_w.device, dtype=down_w.dtype)

    if need_dx:
        d_x = torch.mm(d_h, down_w).reshape(x.shape)
    else:
        d_x = torch.empty((0,), device=x.device, dtype=x.dtype)

    return d_x, d_down, d_up


@_fused_lora_linear_bwd_op.register_fake
def _fused_lora_linear_bwd_fake(
    grad_out: Tensor,
    x: Tensor,
    h: Tensor,
    down_w: Tensor,
    up_w: Tensor,
    scale: float,
    need_dx: bool,
    need_ddown: bool,
    need_dup: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    d_x = torch.empty_like(x) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
    d_down = torch.empty_like(down_w) if need_ddown else torch.empty((0,), device=down_w.device, dtype=down_w.dtype)
    d_up = torch.empty_like(up_w) if need_dup else torch.empty((0,), device=up_w.device, dtype=up_w.dtype)
    return d_x, d_down, d_up


def _fused_lora_setup_context(ctx, inputs, output):
    _org_out, x, down_w, up_w, scale = inputs
    _out, h = output
    ctx.save_for_backward(x, h, down_w, up_w)
    ctx.scale = float(scale)


def _fused_lora_backward(ctx, grad_out, _grad_h):
    x, h, down_w, up_w = ctx.saved_tensors
    need_dorg = bool(ctx.needs_input_grad[0])
    need_dx = bool(ctx.needs_input_grad[1])
    need_ddown = bool(ctx.needs_input_grad[2])
    need_dup = bool(ctx.needs_input_grad[3])

    if not (need_dx or need_ddown or need_dup):
        return (grad_out if need_dorg else None, None, None, None, None)

    d_x, d_down, d_up = _fused_lora_linear_bwd_op(
        grad_out, x, h, down_w, up_w, ctx.scale, need_dx, need_ddown, need_dup
    )
    return (
        grad_out if need_dorg else None,
        d_x if need_dx else None,
        d_down if need_ddown else None,
        d_up if need_dup else None,
        None,
    )


_fused_lora_linear_fwd_op.register_autograd(_fused_lora_backward, setup_context=_fused_lora_setup_context)


def fused_lora_linear(
    org_out: Tensor,
    x: Tensor,
    down_w: Tensor,
    up_w: Tensor,
    scale: float,
) -> Tensor:
    """Compute ``org_out + F.linear(F.linear(x, down_w), up_w) * scale`` via fused ``addmm``.

    Falls back to ``torch.add(org_out, lx, alpha=scale)`` when tensor dtypes do
    not match (e.g. mixed-dtype weights without autocast) or on empty tensors.
    """
    if (
        x.ndim >= 2
        and org_out.ndim == x.ndim
        and org_out.shape[:-1] == x.shape[:-1]
        and x.numel() > 0
        and org_out.numel() > 0
        and x.dtype == org_out.dtype == down_w.dtype == up_w.dtype
    ):
        out, _ = _fused_lora_linear_fwd_op(org_out, x, down_w, up_w, float(scale))
        return out

    lx = F.linear(F.linear(x, down_w), up_w)
    if scale == 1.0:
        out = org_out + lx
    else:
        out = torch.add(org_out, lx, alpha=float(scale))
    if out.is_floating_point() and org_out.is_floating_point() and out.dtype != org_out.dtype:
        return out.to(org_out.dtype)
    return out
