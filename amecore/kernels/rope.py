"""Fused Triton interleaved paired RoPE on ``[B, L, H, D]`` with PyTorch fallback."""
from __future__ import annotations

import torch
from torch import Tensor

from ._common import HAS_TRITON, MAX_ROPE_HALF_DIM, can_use_triton, tl, triton

if HAS_TRITON:

    @triton.jit
    def _rope_qk_kernel(
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        qo_ptr,
        ko_ptr,
        hq,
        hk,
        q_blocks,
        half_d,
        HEADS_PER_PROG: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        BACKWARD: tl.constexpr,
    ):
        bl = tl.program_id(0)
        h_pid = tl.program_id(1)
        offs_half = tl.arange(0, BLOCK_HALF)
        mask = offs_half < half_d

        cs_base = bl * half_d + offs_half
        c = tl.load(cos_ptr + cs_base, mask=mask, other=1.0).to(tl.float32)
        s = tl.load(sin_ptr + cs_base, mask=mask, other=0.0).to(tl.float32)

        d = half_d * 2
        if h_pid < q_blocks:
            h_start = h_pid * HEADS_PER_PROG
            for i in tl.static_range(HEADS_PER_PROG):
                h = h_start + i
                if h < hq:
                    base = (bl * hq + h) * d
                    x0 = tl.load(q_ptr + base + offs_half * 2, mask=mask, other=0.0).to(tl.float32)
                    x1 = tl.load(q_ptr + base + offs_half * 2 + 1, mask=mask, other=0.0).to(tl.float32)
                    if BACKWARD:
                        y0 = x0 * c + x1 * s
                        y1 = -x0 * s + x1 * c
                    else:
                        y0 = x0 * c - x1 * s
                        y1 = x0 * s + x1 * c
                    tl.store(qo_ptr + base + offs_half * 2, y0.to(qo_ptr.dtype.element_ty), mask=mask)
                    tl.store(qo_ptr + base + offs_half * 2 + 1, y1.to(qo_ptr.dtype.element_ty), mask=mask)
        else:
            h_start = (h_pid - q_blocks) * HEADS_PER_PROG
            for i in tl.static_range(HEADS_PER_PROG):
                h = h_start + i
                if h < hk:
                    base = (bl * hk + h) * d
                    x0 = tl.load(k_ptr + base + offs_half * 2, mask=mask, other=0.0).to(tl.float32)
                    x1 = tl.load(k_ptr + base + offs_half * 2 + 1, mask=mask, other=0.0).to(tl.float32)
                    if BACKWARD:
                        y0 = x0 * c + x1 * s
                        y1 = -x0 * s + x1 * c
                    else:
                        y0 = x0 * c - x1 * s
                        y1 = x0 * s + x1 * c
                    tl.store(ko_ptr + base + offs_half * 2, y0.to(ko_ptr.dtype.element_ty), mask=mask)
                    tl.store(ko_ptr + base + offs_half * 2 + 1, y1.to(ko_ptr.dtype.element_ty), mask=mask)


def _launch_rope_qk(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor, *, backward: bool) -> tuple[Tensor, Tensor]:
    q_c = q.contiguous()
    k_c = k.contiguous()
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    B, L, hq, D = q_c.shape
    hk = k_c.shape[2]
    half_d = D // 2
    qo = torch.empty_like(q_c)
    ko = torch.empty_like(k_c)
    block_half = max(64, int(triton.next_power_of_2(half_d)))
    heads_per_prog = 4
    q_blocks = triton.cdiv(hq, heads_per_prog)
    k_blocks = triton.cdiv(hk, heads_per_prog)
    grid = (B * L, q_blocks + k_blocks)
    _rope_qk_kernel[grid](
        q_c,
        k_c,
        cos_c,
        sin_c,
        qo,
        ko,
        hq,
        hk,
        q_blocks,
        half_d,
        HEADS_PER_PROG=heads_per_prog,
        BLOCK_HALF=block_half,
        BACKWARD=backward,
        num_warps=4,
    )
    return qo, ko


@torch.library.custom_op("amecore_kernels::fused_rope_qk_fwd", mutates_args=())
def _fused_rope_qk_fwd_op(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    return _launch_rope_qk(q, k, cos, sin, backward=False)


@_fused_rope_qk_fwd_op.register_fake
def _fused_rope_qk_fwd_fake(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    return torch.empty_like(q), torch.empty_like(k)


@torch.library.custom_op("amecore_kernels::fused_rope_qk_bwd", mutates_args=())
def _fused_rope_qk_bwd_op(dq: Tensor, dk: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    return _launch_rope_qk(dq, dk, cos, sin, backward=True)


@_fused_rope_qk_bwd_op.register_fake
def _fused_rope_qk_bwd_fake(dq: Tensor, dk: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    return torch.empty_like(dq), torch.empty_like(dk)


def _rope_qk_setup_context(ctx, inputs, output):
    _q, _k, cos, sin = inputs
    ctx.save_for_backward(cos, sin)


def _rope_qk_backward(ctx, grad_q, grad_k):
    cos, sin = ctx.saved_tensors
    dq, dk = _fused_rope_qk_bwd_op(grad_q, grad_k, cos, sin)
    return (
        dq if ctx.needs_input_grad[0] else None,
        dk if ctx.needs_input_grad[1] else None,
        None,
        None,
    )


_fused_rope_qk_fwd_op.register_autograd(_rope_qk_backward, setup_context=_rope_qk_setup_context)


def _rope_apply_torch(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Pure-PyTorch FP32 paired rotary embedding on ``[B, L, H, D]``."""
    orig_dtype = x.dtype
    xf = x.float().reshape(*x.shape[:-1], -1, 2)
    x0 = xf[..., 0]
    x1 = xf[..., 1]
    c = cos.float().unsqueeze(2)
    s = sin.float().unsqueeze(2)
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return torch.stack((y0, y1), dim=-1).reshape_as(x).to(orig_dtype)


def fused_rope_apply(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    """Apply interleaved paired RoPE directly on ``[B, L, H, D]`` without transpose.

    Args:
        q: Query tensor of shape ``[B, L, H_q, D]``.
        k: Key tensor of shape ``[B, L, H_kv, D]``.
        cos: Cosine frequencies of shape ``[B, L, D // 2]`` (FP32).
        sin: Sine frequencies of shape ``[B, L, D // 2]`` (FP32).
    """
    if (
        q.ndim == 4
        and k.ndim == 4
        and cos.ndim == 3
        and sin.ndim == 3
        and q.shape[0] == k.shape[0] == cos.shape[0] == sin.shape[0]
        and q.shape[1] == k.shape[1] == cos.shape[1] == sin.shape[1]
        and q.shape[3] == k.shape[3]
        and q.shape[3] % 2 == 0
        and cos.shape[2] == sin.shape[2] == q.shape[3] // 2
        and cos.shape[2] <= MAX_ROPE_HALF_DIM
        and q.dtype == k.dtype
        and can_use_triton(q, k, cos, sin)
    ):
        return _fused_rope_qk_fwd_op(q, k, cos, sin)
    return _rope_apply_torch(q, cos, sin), _rope_apply_torch(k, cos, sin)
