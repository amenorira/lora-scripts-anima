"""Fused Triton RMSNorm and RMSNorm + AdaLN modulation kernels with PyTorch fallbacks."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from ._common import HAS_TRITON, MAX_NORM_COLS, block_and_warps, can_use_triton, tl, triton

# ============================================================================
# 1. Fused RMSNorm (Krea 2 zero-centered ``weight = scale_minus_one + 1``)
# ============================================================================

if HAS_TRITON:

    @triton.jit
    def _rms_norm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        rstd_ptr,
        n_rows,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= n_rows:
            return
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        off = row * n_cols + cols
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + 1.0
        var = tl.sum(x * x, axis=0) / n_cols
        rstd = tl.rsqrt(var + eps)
        tl.store(rstd_ptr + row, rstd)
        y = (x * rstd) * w
        tl.store(y_ptr + off, y.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rms_norm_bwd_dx_only_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        n_rows,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= n_rows:
            return
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        off = row * n_cols + cols
        dy = tl.load(dy_ptr + off, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + 1.0
        rstd = tl.load(rstd_ptr + row)
        x_hat = x * rstd
        dy_w = dy * w
        c = tl.sum(dy_w * x_hat, axis=0) / n_cols
        dx = rstd * (dy_w - x_hat * c)
        tl.store(dx_ptr + off, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rms_norm_bwd_dx_dw_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dx_ptr,
        partial_dw_ptr,
        n_rows,
        n_cols,
        n_groups,
        BLOCK_SIZE: tl.constexpr,
    ):
        gid = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + 1.0
        dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

        row = gid
        while row < n_rows:
            off = row * n_cols + cols
            dy = tl.load(dy_ptr + off, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)
            x_hat = x * rstd
            dy_w = dy * w
            c = tl.sum(dy_w * x_hat, axis=0) / n_cols
            dx = rstd * (dy_w - x_hat * c)
            tl.store(dx_ptr + off, dx.to(dx_ptr.dtype.element_ty), mask=mask)
            dw_acc += dy * x_hat
            row += n_groups

        tl.store(partial_dw_ptr + gid * n_cols + cols, dw_acc, mask=mask)


@torch.library.custom_op("amecore_kernels::fused_rms_norm_fwd", mutates_args=())
def _fused_rms_norm_fwd_op(x: Tensor, scale_minus_one: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    x_c = x.contiguous()
    w_c = scale_minus_one.contiguous()
    n_cols = x_c.shape[-1]
    n_rows = x_c.numel() // n_cols
    y = torch.empty_like(x_c)
    rstd = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)
    block, warps = block_and_warps(n_cols)
    _rms_norm_fwd_kernel[(n_rows,)](
        x_c, w_c, y, rstd, n_rows, n_cols, float(eps), BLOCK_SIZE=block, num_warps=warps
    )
    return y, rstd


@_fused_rms_norm_fwd_op.register_fake
def _fused_rms_norm_fwd_fake(x: Tensor, scale_minus_one: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    n_cols = x.shape[-1]
    n_rows = x.numel() // n_cols
    return torch.empty_like(x), torch.empty((n_rows,), device=x.device, dtype=torch.float32)


@torch.library.custom_op("amecore_kernels::fused_rms_norm_bwd", mutates_args=())
def _fused_rms_norm_bwd_op(
    dy: Tensor,
    x: Tensor,
    scale_minus_one: Tensor,
    rstd: Tensor,
    compute_dw: bool,
) -> tuple[Tensor, Tensor]:
    dy_c = dy.contiguous()
    x_c = x.contiguous()
    w_c = scale_minus_one.contiguous()
    n_cols = x_c.shape[-1]
    n_rows = x_c.numel() // n_cols
    dx = torch.empty_like(x_c)
    block, warps = block_and_warps(n_cols)

    if not compute_dw:
        _rms_norm_bwd_dx_only_kernel[(n_rows,)](
            dy_c, x_c, w_c, rstd, dx, n_rows, n_cols, BLOCK_SIZE=block, num_warps=warps
        )
        dw = torch.empty((0,), device=w_c.device, dtype=w_c.dtype)
        return dx, dw

    n_groups = min(n_rows, 256 if n_cols <= 512 else 128)
    partial_dw = torch.empty((n_groups, n_cols), device=x_c.device, dtype=torch.float32)
    _rms_norm_bwd_dx_dw_kernel[(n_groups,)](
        dy_c,
        x_c,
        w_c,
        rstd,
        dx,
        partial_dw,
        n_rows,
        n_cols,
        n_groups,
        BLOCK_SIZE=block,
        num_warps=warps,
    )
    dw = partial_dw.sum(dim=0).to(w_c.dtype)
    return dx, dw


@_fused_rms_norm_bwd_op.register_fake
def _fused_rms_norm_bwd_fake(
    dy: Tensor,
    x: Tensor,
    scale_minus_one: Tensor,
    rstd: Tensor,
    compute_dw: bool,
) -> tuple[Tensor, Tensor]:
    dw_shape = scale_minus_one.shape if compute_dw else (0,)
    return torch.empty_like(x), torch.empty(dw_shape, device=scale_minus_one.device, dtype=scale_minus_one.dtype)


def _rms_norm_setup_context(ctx, inputs, output):
    x, scale_minus_one, _eps = inputs
    _y, rstd = output
    ctx.save_for_backward(x, scale_minus_one, rstd)


def _rms_norm_backward(ctx, grad_y, _grad_rstd):
    x, scale_minus_one, rstd = ctx.saved_tensors
    compute_dw = bool(ctx.needs_input_grad[1])
    dx, dw = _fused_rms_norm_bwd_op(grad_y, x, scale_minus_one, rstd, compute_dw)
    return dx if ctx.needs_input_grad[0] else None, dw if compute_dw else None, None


_fused_rms_norm_fwd_op.register_autograd(_rms_norm_backward, setup_context=_rms_norm_setup_context)


def fused_rms_norm(x: Tensor, scale_minus_one: Tensor, eps: float = 1e-5) -> Tensor:
    """Compute Krea 2 RMSNorm: ``F.rms_norm(x.float(), (D,), weight=scale_minus_one.float()+1, eps=eps).to(x.dtype)``."""
    n_cols = x.shape[-1]
    if (
        scale_minus_one.ndim == 1
        and scale_minus_one.shape[0] == n_cols
        and n_cols <= MAX_NORM_COLS
        and can_use_triton(x, scale_minus_one)
    ):
        y, _ = _fused_rms_norm_fwd_op(x, scale_minus_one, float(eps))
        return y
    t = F.rms_norm(x.float(), (n_cols,), weight=(scale_minus_one.float() + 1.0), eps=eps)
    return t.to(x.dtype)


# ============================================================================
# 2. Fused RMSNorm + AdaLN Modulation: (1 + mod_scale) * RMSNorm(x) + mod_shift
# ============================================================================

if HAS_TRITON:

    @triton.jit
    def _rms_norm_mod_fwd_kernel(
        x_ptr,
        w_ptr,
        ms_ptr,
        msh_ptr,
        y_ptr,
        rstd_ptr,
        L,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // L
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        off = pid * n_cols + cols
        b_off = b * n_cols + cols

        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + 1.0
        ms = tl.load(ms_ptr + b_off, mask=mask, other=0.0).to(tl.float32) + 1.0
        msh = tl.load(msh_ptr + b_off, mask=mask, other=0.0).to(tl.float32)

        var = tl.sum(x * x, axis=0) / n_cols
        rstd = tl.rsqrt(var + eps)
        tl.store(rstd_ptr + pid, rstd)
        y = (x * rstd) * (w * ms) + msh
        tl.store(y_ptr + off, y.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rms_norm_mod_bwd_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        ms_ptr,
        rstd_ptr,
        dx_ptr,
        partial_dw_ptr,
        partial_dms_ptr,
        partial_dmsh_ptr,
        L,
        n_cols,
        n_groups_per_b,
        COMPUTE_DW: tl.constexpr,
        COMPUTE_DMOD: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        gid = tl.program_id(0)
        b = tl.program_id(1)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        b_off = b * n_cols + cols

        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + 1.0
        ms = tl.load(ms_ptr + b_off, mask=mask, other=0.0).to(tl.float32) + 1.0
        w_eff = w * ms

        dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        dms_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        dmsh_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

        l_idx = gid
        while l_idx < L:
            row = b * L + l_idx
            off = row * n_cols + cols
            dy = tl.load(dy_ptr + off, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)
            x_hat = x * rstd
            dy_weff = dy * w_eff
            c = tl.sum(dy_weff * x_hat, axis=0) / n_cols
            dx = rstd * (dy_weff - x_hat * c)
            tl.store(dx_ptr + off, dx.to(dx_ptr.dtype.element_ty), mask=mask)

            if COMPUTE_DW:
                dw_acc += dy * x_hat * ms
            if COMPUTE_DMOD:
                dms_acc += dy * (x_hat * w)
                dmsh_acc += dy
            l_idx += n_groups_per_b

        p_off = (b * n_groups_per_b + gid) * n_cols + cols
        if COMPUTE_DW:
            tl.store(partial_dw_ptr + p_off, dw_acc, mask=mask)
        if COMPUTE_DMOD:
            tl.store(partial_dms_ptr + p_off, dms_acc, mask=mask)
            tl.store(partial_dmsh_ptr + p_off, dmsh_acc, mask=mask)


@torch.library.custom_op("amecore_kernels::fused_rms_norm_mod_fwd", mutates_args=())
def _fused_rms_norm_mod_fwd_op(
    x: Tensor,
    scale_minus_one: Tensor,
    mod_scale: Tensor,
    mod_shift: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor]:
    x_c = x.contiguous()
    w_c = scale_minus_one.contiguous()
    ms_c = mod_scale.contiguous()
    msh_c = mod_shift.contiguous()
    B, L, n_cols = x_c.shape
    n_rows = B * L
    y = torch.empty_like(x_c)
    rstd = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)
    block, warps = block_and_warps(n_cols)
    _rms_norm_mod_fwd_kernel[(n_rows,)](
        x_c, w_c, ms_c, msh_c, y, rstd, L, n_cols, float(eps), BLOCK_SIZE=block, num_warps=warps
    )
    return y, rstd


@_fused_rms_norm_mod_fwd_op.register_fake
def _fused_rms_norm_mod_fwd_fake(
    x: Tensor,
    scale_minus_one: Tensor,
    mod_scale: Tensor,
    mod_shift: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor]:
    B, L, _ = x.shape
    return torch.empty_like(x), torch.empty((B * L,), device=x.device, dtype=torch.float32)


@torch.library.custom_op("amecore_kernels::fused_rms_norm_mod_bwd", mutates_args=())
def _fused_rms_norm_mod_bwd_op(
    dy: Tensor,
    x: Tensor,
    scale_minus_one: Tensor,
    mod_scale: Tensor,
    mod_shift_dtype_ref: Tensor,
    rstd: Tensor,
    compute_dw: bool,
    compute_dmod: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    dy_c = dy.contiguous()
    x_c = x.contiguous()
    w_c = scale_minus_one.contiguous()
    ms_c = mod_scale.contiguous()
    B, L, n_cols = x_c.shape
    dx = torch.empty_like(x_c)
    block, warps = block_and_warps(n_cols)

    # Choose groups per batch sample so total grid stays saturated without large buffers.
    target_total = 128 if (compute_dw or compute_dmod) else min(B * L, 4096)
    n_groups_per_b = max(1, min(L, (target_total + B - 1) // B))

    if compute_dw:
        partial_dw = torch.empty((B, n_groups_per_b, n_cols), device=x_c.device, dtype=torch.float32)
    else:
        partial_dw = torch.empty((1,), device=x_c.device, dtype=torch.float32)

    if compute_dmod:
        partial_dms = torch.empty((B, n_groups_per_b, n_cols), device=x_c.device, dtype=torch.float32)
        partial_dmsh = torch.empty((B, n_groups_per_b, n_cols), device=x_c.device, dtype=torch.float32)
    else:
        partial_dms = torch.empty((1,), device=x_c.device, dtype=torch.float32)
        partial_dmsh = torch.empty((1,), device=x_c.device, dtype=torch.float32)

    _rms_norm_mod_bwd_kernel[(n_groups_per_b, B)](
        dy_c,
        x_c,
        w_c,
        ms_c,
        rstd,
        dx,
        partial_dw,
        partial_dms,
        partial_dmsh,
        L,
        n_cols,
        n_groups_per_b,
        COMPUTE_DW=compute_dw,
        COMPUTE_DMOD=compute_dmod,
        BLOCK_SIZE=block,
        num_warps=warps,
    )

    dw = partial_dw.sum(dim=(0, 1)).to(w_c.dtype) if compute_dw else torch.empty((0,), device=w_c.device, dtype=w_c.dtype)
    if compute_dmod:
        dms = partial_dms.sum(dim=1, keepdim=True).to(ms_c.dtype)
        dmsh = partial_dmsh.sum(dim=1, keepdim=True).to(mod_shift_dtype_ref.dtype)
    else:
        dms = torch.empty((0,), device=ms_c.device, dtype=ms_c.dtype)
        dmsh = torch.empty((0,), device=mod_shift_dtype_ref.device, dtype=mod_shift_dtype_ref.dtype)
    return dx, dw, dms, dmsh


@_fused_rms_norm_mod_bwd_op.register_fake
def _fused_rms_norm_mod_bwd_fake(
    dy: Tensor,
    x: Tensor,
    scale_minus_one: Tensor,
    mod_scale: Tensor,
    mod_shift_dtype_ref: Tensor,
    rstd: Tensor,
    compute_dw: bool,
    compute_dmod: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    dw = torch.empty(scale_minus_one.shape if compute_dw else (0,), device=scale_minus_one.device, dtype=scale_minus_one.dtype)
    dms = torch.empty(mod_scale.shape if compute_dmod else (0,), device=mod_scale.device, dtype=mod_scale.dtype)
    dmsh = torch.empty(mod_shift_dtype_ref.shape if compute_dmod else (0,), device=mod_shift_dtype_ref.device, dtype=mod_shift_dtype_ref.dtype)
    return torch.empty_like(x), dw, dms, dmsh


def _rms_norm_mod_setup_context(ctx, inputs, output):
    x, scale_minus_one, mod_scale, mod_shift, _eps = inputs
    _y, rstd = output
    ctx.save_for_backward(x, scale_minus_one, mod_scale, mod_shift, rstd)


def _rms_norm_mod_backward(ctx, grad_y, _grad_rstd):
    x, scale_minus_one, mod_scale, mod_shift, rstd = ctx.saved_tensors
    compute_dw = bool(ctx.needs_input_grad[1])
    compute_dmod = bool(ctx.needs_input_grad[2] or ctx.needs_input_grad[3])
    dx, dw, dms, dmsh = _fused_rms_norm_mod_bwd_op(
        grad_y, x, scale_minus_one, mod_scale, mod_shift, rstd, compute_dw, compute_dmod
    )
    return (
        dx if ctx.needs_input_grad[0] else None,
        dw if compute_dw else None,
        dms if ctx.needs_input_grad[2] else None,
        dmsh if ctx.needs_input_grad[3] else None,
        None,
    )


_fused_rms_norm_mod_fwd_op.register_autograd(_rms_norm_mod_backward, setup_context=_rms_norm_mod_setup_context)


def fused_rms_norm_modulate(
    x: Tensor,
    scale_minus_one: Tensor,
    eps: float,
    mod_scale: Tensor,
    mod_shift: Tensor,
) -> Tensor:
    """Compute ``(1 + mod_scale) * RMSNorm(x) + mod_shift`` in a single fused kernel."""
    if (
        x.ndim == 3
        and scale_minus_one.ndim == 1
        and scale_minus_one.shape[0] == x.shape[-1]
        and mod_scale.shape == (x.shape[0], 1, x.shape[-1])
        and mod_shift.shape == (x.shape[0], 1, x.shape[-1])
        and x.shape[-1] <= MAX_NORM_COLS
        and can_use_triton(x, scale_minus_one, mod_scale, mod_shift)
    ):
        y, _ = _fused_rms_norm_mod_fwd_op(x, scale_minus_one, mod_scale, mod_shift, float(eps))
        return y
    n_cols = x.shape[-1]
    t = F.rms_norm(x.float(), (n_cols,), weight=(scale_minus_one.float() + 1.0), eps=eps)
    return ((1.0 + mod_scale.float()) * t + mod_shift.float()).to(x.dtype)
