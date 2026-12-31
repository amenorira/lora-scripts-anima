"""Fused Triton elementwise kernels (SwiGLU, Mul-Sigmoid, Gated Residual Add)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ._common import HAS_TRITON, MAX_NORM_COLS, block_and_warps, can_use_triton, tl, triton

# ============================================================================
# 1. Fused SwiGLU: out = silu(gate) * up
# ============================================================================

if HAS_TRITON:

    @triton.jit
    def _swiglu_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = (g * tl.sigmoid(g)) * u
        tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_bwd_kernel(
        grad_out_ptr,
        gate_ptr,
        up_ptr,
        dgate_ptr,
        dup_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        go = tl.load(grad_out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu = g * sig
        dup = go * silu
        dgate = go * u * sig * (1.0 + g * (1.0 - sig))
        tl.store(dgate_ptr + offs, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)
        tl.store(dup_ptr + offs, dup.to(dup_ptr.dtype.element_ty), mask=mask)


@torch.library.custom_op("amecore_kernels::fused_swiglu_fwd", mutates_args=())
def _fused_swiglu_fwd_op(gate: Tensor, up: Tensor) -> Tensor:
    gate_c = gate.contiguous()
    up_c = up.contiguous()
    out = torch.empty_like(gate_c)
    n = gate_c.numel()
    grid = (triton.cdiv(n, 1024),)
    _swiglu_fwd_kernel[grid](gate_c, up_c, out, n, BLOCK_SIZE=1024, num_warps=4)
    return out


@_fused_swiglu_fwd_op.register_fake
def _fused_swiglu_fwd_fake(gate: Tensor, up: Tensor) -> Tensor:
    return torch.empty_like(gate)


@torch.library.custom_op("amecore_kernels::fused_swiglu_bwd", mutates_args=())
def _fused_swiglu_bwd_op(grad_out: Tensor, gate: Tensor, up: Tensor) -> tuple[Tensor, Tensor]:
    go_c = grad_out.contiguous()
    gate_c = gate.contiguous()
    up_c = up.contiguous()
    dgate = torch.empty_like(gate_c)
    dup = torch.empty_like(up_c)
    n = gate_c.numel()
    grid = (triton.cdiv(n, 1024),)
    _swiglu_bwd_kernel[grid](go_c, gate_c, up_c, dgate, dup, n, BLOCK_SIZE=1024, num_warps=4)
    return dgate, dup


@_fused_swiglu_bwd_op.register_fake
def _fused_swiglu_bwd_fake(grad_out: Tensor, gate: Tensor, up: Tensor) -> tuple[Tensor, Tensor]:
    return torch.empty_like(gate), torch.empty_like(up)


def _swiglu_setup_context(ctx, inputs, output):
    gate, up = inputs
    ctx.save_for_backward(gate, up)


def _swiglu_backward(ctx, grad_out):
    gate, up = ctx.saved_tensors
    dgate, dup = _fused_swiglu_bwd_op(grad_out, gate, up)
    return (
        dgate if ctx.needs_input_grad[0] else None,
        dup if ctx.needs_input_grad[1] else None,
    )


_fused_swiglu_fwd_op.register_autograd(_swiglu_backward, setup_context=_swiglu_setup_context)


def fused_swiglu(gate: Tensor, up: Tensor) -> Tensor:
    """Compute ``F.silu(gate) * up`` with recomputed backward to save activation memory."""
    if gate.shape == up.shape and gate.dtype == up.dtype and can_use_triton(gate, up):
        return _fused_swiglu_fwd_op(gate, up)
    return F.silu(gate) * up


# ============================================================================
# 2. Fused Mul-Sigmoid: out = x * sigmoid(gate)
# ============================================================================

if HAS_TRITON:

    @triton.jit
    def _mul_sigmoid_fwd_kernel(
        x_ptr,
        gate_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = x * tl.sigmoid(g)
        tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mul_sigmoid_bwd_kernel(
        grad_out_ptr,
        x_ptr,
        gate_ptr,
        dx_ptr,
        dgate_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        go = tl.load(grad_out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        dx = go * sig
        dgate = go * x * sig * (1.0 - sig)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        tl.store(dgate_ptr + offs, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)


@torch.library.custom_op("amecore_kernels::fused_mul_sigmoid_fwd", mutates_args=())
def _fused_mul_sigmoid_fwd_op(x: Tensor, gate: Tensor) -> Tensor:
    x_c = x.contiguous()
    gate_c = gate.contiguous()
    out = torch.empty_like(x_c)
    n = x_c.numel()
    grid = (triton.cdiv(n, 1024),)
    _mul_sigmoid_fwd_kernel[grid](x_c, gate_c, out, n, BLOCK_SIZE=1024, num_warps=4)
    return out


@_fused_mul_sigmoid_fwd_op.register_fake
def _fused_mul_sigmoid_fwd_fake(x: Tensor, gate: Tensor) -> Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("amecore_kernels::fused_mul_sigmoid_bwd", mutates_args=())
def _fused_mul_sigmoid_bwd_op(grad_out: Tensor, x: Tensor, gate: Tensor) -> tuple[Tensor, Tensor]:
    go_c = grad_out.contiguous()
    x_c = x.contiguous()
    gate_c = gate.contiguous()
    dx = torch.empty_like(x_c)
    dgate = torch.empty_like(gate_c)
    n = x_c.numel()
    grid = (triton.cdiv(n, 1024),)
    _mul_sigmoid_bwd_kernel[grid](go_c, x_c, gate_c, dx, dgate, n, BLOCK_SIZE=1024, num_warps=4)
    return dx, dgate


@_fused_mul_sigmoid_bwd_op.register_fake
def _fused_mul_sigmoid_bwd_fake(grad_out: Tensor, x: Tensor, gate: Tensor) -> tuple[Tensor, Tensor]:
    return torch.empty_like(x), torch.empty_like(gate)


def _mul_sigmoid_setup_context(ctx, inputs, output):
    x, gate = inputs
    ctx.save_for_backward(x, gate)


def _mul_sigmoid_backward(ctx, grad_out):
    x, gate = ctx.saved_tensors
    dx, dgate = _fused_mul_sigmoid_bwd_op(grad_out, x, gate)
    return (
        dx if ctx.needs_input_grad[0] else None,
        dgate if ctx.needs_input_grad[1] else None,
    )


_fused_mul_sigmoid_fwd_op.register_autograd(_mul_sigmoid_backward, setup_context=_mul_sigmoid_setup_context)


def fused_mul_sigmoid(x: Tensor, gate: Tensor) -> Tensor:
    """Compute ``x * torch.sigmoid(gate)`` with recomputed backward."""
    if x.shape == gate.shape and x.dtype == gate.dtype and can_use_triton(x, gate):
        return _fused_mul_sigmoid_fwd_op(x, gate)
    return x * F.sigmoid(gate)


# ============================================================================
# 3. Fused Gated Residual Add: out = x + gate * y  (x, y: [B, L, D], gate: [B, 1, D])
# ============================================================================

if HAS_TRITON:

    @triton.jit
    def _gate_res_add_fwd_kernel(
        x_ptr,
        y_ptr,
        g_ptr,
        out_ptr,
        L,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // L
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        off = row * n_cols + cols
        b_off = b * n_cols + cols

        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(y_ptr + off, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + b_off, mask=mask, other=0.0).to(tl.float32)
        out = x + g * y
        tl.store(out_ptr + off, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _gate_res_add_bwd_kernel(
        go_ptr,
        y_ptr,
        g_ptr,
        dy_ptr,
        partial_dg_ptr,
        L,
        n_cols,
        n_groups_per_b,
        COMPUTE_DG: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        gid = tl.program_id(0)
        b = tl.program_id(1)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        b_off = b * n_cols + cols
        g = tl.load(g_ptr + b_off, mask=mask, other=0.0).to(tl.float32)
        dg_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

        l_idx = gid
        while l_idx < L:
            row = b * L + l_idx
            off = row * n_cols + cols
            go = tl.load(go_ptr + off, mask=mask, other=0.0).to(tl.float32)
            dy = go * g
            tl.store(dy_ptr + off, dy.to(dy_ptr.dtype.element_ty), mask=mask)
            if COMPUTE_DG:
                y = tl.load(y_ptr + off, mask=mask, other=0.0).to(tl.float32)
                dg_acc += go * y
            l_idx += n_groups_per_b

        if COMPUTE_DG:
            p_off = (b * n_groups_per_b + gid) * n_cols + cols
            tl.store(partial_dg_ptr + p_off, dg_acc, mask=mask)


@torch.library.custom_op("amecore_kernels::fused_gate_res_add_fwd", mutates_args=())
def _fused_gate_res_add_fwd_op(x: Tensor, y: Tensor, gate: Tensor) -> Tensor:
    x_c = x.contiguous()
    y_c = y.contiguous()
    g_c = gate.contiguous()
    B, L, n_cols = x_c.shape
    out = torch.empty_like(x_c)
    block, warps = block_and_warps(n_cols)
    _gate_res_add_fwd_kernel[(B * L,)](
        x_c, y_c, g_c, out, L, n_cols, BLOCK_SIZE=block, num_warps=warps
    )
    return out


@_fused_gate_res_add_fwd_op.register_fake
def _fused_gate_res_add_fwd_fake(x: Tensor, y: Tensor, gate: Tensor) -> Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("amecore_kernels::fused_gate_res_add_bwd", mutates_args=())
def _fused_gate_res_add_bwd_op(
    grad_out: Tensor,
    y: Tensor,
    gate: Tensor,
    compute_dg: bool,
) -> tuple[Tensor, Tensor]:
    go_c = grad_out.contiguous()
    y_c = y.contiguous()
    g_c = gate.contiguous()
    B, L, n_cols = y_c.shape
    dy = torch.empty_like(y_c)
    block, warps = block_and_warps(n_cols)
    target_total = 128 if compute_dg else min(B * L, 4096)
    n_groups_per_b = max(1, min(L, (target_total + B - 1) // B))
    partial_dg = (
        torch.empty((B, n_groups_per_b, n_cols), device=y_c.device, dtype=torch.float32)
        if compute_dg
        else torch.empty((1,), device=y_c.device, dtype=torch.float32)
    )
    _gate_res_add_bwd_kernel[(n_groups_per_b, B)](
        go_c,
        y_c,
        g_c,
        dy,
        partial_dg,
        L,
        n_cols,
        n_groups_per_b,
        COMPUTE_DG=compute_dg,
        BLOCK_SIZE=block,
        num_warps=warps,
    )
    dg = partial_dg.sum(dim=1, keepdim=True).to(g_c.dtype) if compute_dg else torch.empty((0,), device=g_c.device, dtype=g_c.dtype)
    return dy, dg


@_fused_gate_res_add_bwd_op.register_fake
def _fused_gate_res_add_bwd_fake(
    grad_out: Tensor,
    y: Tensor,
    gate: Tensor,
    compute_dg: bool,
) -> tuple[Tensor, Tensor]:
    dg = torch.empty(gate.shape if compute_dg else (0,), device=gate.device, dtype=gate.dtype)
    return torch.empty_like(y), dg


def _gate_res_add_setup_context(ctx, inputs, output):
    _x, y, gate = inputs
    ctx.save_for_backward(y, gate)


def _gate_res_add_backward(ctx, grad_out):
    y, gate = ctx.saved_tensors
    compute_dg = bool(ctx.needs_input_grad[2])
    dy, dg = _fused_gate_res_add_bwd_op(grad_out, y, gate, compute_dg)
    return (
        grad_out if ctx.needs_input_grad[0] else None,
        dy if ctx.needs_input_grad[1] else None,
        dg if compute_dg else None,
    )


_fused_gate_res_add_fwd_op.register_autograd(_gate_res_add_backward, setup_context=_gate_res_add_setup_context)


def fused_gate_residual_add(x: Tensor, y: Tensor, gate: Tensor) -> Tensor:
    """Compute ``x + gate * y`` for ``x, y: [B, L, D]`` and ``gate: [B, 1, D]``."""
    if (
        x.ndim == 3
        and y.shape == x.shape
        and gate.shape == (x.shape[0], 1, x.shape[-1])
        and x.shape[-1] <= MAX_NORM_COLS
        and can_use_triton(x, y, gate)
    ):
        return _fused_gate_res_add_fwd_op(x, y, gate)
    compute_dtype = torch.float64 if torch.float64 in (x.dtype, y.dtype, gate.dtype) else torch.float32
    return (x.to(compute_dtype) + gate.to(compute_dtype) * y.to(compute_dtype)).to(x.dtype)
