"""Pure operator kernel layer for ameCORE.

Zero coupling to model/config/runtime/backend packages: depends only on
``torch`` and optional ``triton``, with automatic pure-PyTorch fallbacks for
CPU, unsupported shapes, or environments without Triton (e.g. Windows ROCm).
"""
from __future__ import annotations

from ._common import HAS_TRITON
from .elementwise import fused_gate_residual_add, fused_mul_sigmoid, fused_swiglu
from .lora import fused_lora_linear
from .norm import fused_rms_norm, fused_rms_norm_modulate
from .rope import fused_rope_apply

__all__ = [
    "HAS_TRITON",
    "fused_gate_residual_add",
    "fused_lora_linear",
    "fused_mul_sigmoid",
    "fused_rms_norm",
    "fused_rms_norm_modulate",
    "fused_rope_apply",
    "fused_swiglu",
]
