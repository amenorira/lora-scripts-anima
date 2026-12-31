"""Shared Triton availability detection and portable launch helpers.

Strictly zero coupling to model/config/runtime/backend packages. All Triton
block sizes are powers of two >= 64 for AMD ROCm wavefront=64 compatibility.
"""
from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - optional dependency on Windows ROCm / CPU
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
MAX_NORM_COLS = 16384
MAX_ROPE_HALF_DIM = 1024


def can_use_triton(*tensors: Tensor) -> bool:
    """Return True when Triton is available and all tensors are eligible CUDA tensors."""
    if not HAS_TRITON:
        return False
    for t in tensors:
        if t.device.type != "cuda" or t.dtype not in SUPPORTED_DTYPES or t.numel() == 0:
            return False
    return True


def block_and_warps(n_cols: int) -> tuple[int, int]:
    """Select power-of-two ``BLOCK_SIZE`` (>= 64) and ``num_warps`` for row kernels."""
    block = max(64, int(triton.next_power_of_2(n_cols)))
    warps = 4 if block <= 2048 else 8
    return block, warps
