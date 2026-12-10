"""Shared resize options, exceptions and lazy runtime dependencies."""
from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backend import constants as _constants

if TYPE_CHECKING:
    import torch

SVD_METHODS = ("qr", "merged")
DEFAULT_SVD_LOWRANK_NITER = 2
MAX_RANK = 256
MAX_SVD_LOWRANK_NITER = 10
DYNAMIC_METHODS = (None, "sv_ratio", "sv_fro", "sv_cumulative")
SAVE_PRECISIONS = (None, "float", "fp16", "bf16")
SUPPORTED_EXTS = {".safetensors", ".pt", ".pth", ".ckpt"}

_TORCH_DTYPE_NAME_CACHE: dict[Any, str] | None = None

to_display_path = _constants.to_logical_path


class TorchUnavailableError(RuntimeError):
    """Raised when PyTorch or safetensors cannot be imported."""


class TargetExistsError(FileExistsError):
    """Raised when publishing to an existing path without overwrite permission."""


class ResizeCancelledError(Exception):
    """Raised when an analysis or resize task is cancelled by the user."""


class UnsafeCheckpointError(ValueError):
    """Raised when a PyTorch checkpoint cannot be loaded with weights_only=True."""


class NoResizableLayersError(ValueError):
    """Raised when a checkpoint contains zero resizable standard LoRA layers."""


def _import_torch():
    try:
        import torch
    except Exception as exc:
        raise TorchUnavailableError(
            f"PyTorch is unavailable: {exc} / 当前环境无法加载 PyTorch：{exc}"
        ) from exc
    return torch


def _import_safetensors():
    _import_torch()
    try:
        from safetensors.torch import load_file, safe_open, save, save_file
    except Exception as exc:
        raise TorchUnavailableError(
            f"safetensors (PyTorch backend) is unavailable: {exc} / 当前环境无法加载 safetensors：{exc}"
        ) from exc
    return load_file, safe_open, save, save_file


def _torch_dtype_name(dtype: Any) -> str:
    global _TORCH_DTYPE_NAME_CACHE
    if _TORCH_DTYPE_NAME_CACHE is None:
        torch = _import_torch()
        mapping: dict[Any, str] = {
            torch.float32: "fp32",
            torch.float16: "fp16",
            torch.bfloat16: "bf16",
            torch.float64: "fp64",
            torch.int32: "int32",
            torch.int64: "int64",
            torch.uint8: "uint8",
        }
        for attr, label in (
            ("float8_e4m3fn", "fp8_e4m3"),
            ("float8_e5m2", "fp8_e5m2"),
            ("float8_e4m3fnuz", "fp8_e4m3fnuz"),
            ("float8_e5m2fnuz", "fp8_e5m2fnuz"),
        ):
            dt = getattr(torch, attr, None)
            if dt is not None:
                mapping[dt] = label
        _TORCH_DTYPE_NAME_CACHE = mapping
    return _TORCH_DTYPE_NAME_CACHE.get(dtype, str(dtype).replace("torch.", ""))


def is_safetensors_path(file_path: str | Path) -> bool:
    return Path(file_path).suffix.lower() == ".safetensors"


def str_to_dtype(precision: str | None) -> torch.dtype | None:
    torch = _import_torch()
    if precision == "float":
        return torch.float32
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    return None


def normalize_dynamic_method(dynamic_method: str | None) -> str | None:
    if dynamic_method is None:
        return None
    cleaned = str(dynamic_method).strip()
    if not cleaned or cleaned == "fixed":
        return None
    if cleaned not in DYNAMIC_METHODS:
        raise ValueError(
            f"Unknown dynamic_method: {dynamic_method}, must be one of fixed, sv_ratio, sv_fro, sv_cumulative"
        )
    return cleaned


def validate_dynamic_param(dynamic_method: str | None, dynamic_param: float | None) -> float | None:
    """Validate dynamic_param bounds consistently across core, service, and API."""
    if dynamic_method is None:
        return None
    if dynamic_param is None or not math.isfinite(float(dynamic_param)) or float(dynamic_param) <= 0:
        raise ValueError("If using dynamic_method, a positive dynamic_param is required / 动态压缩模式需要正数阈值")
    val = float(dynamic_param)
    if dynamic_method in ("sv_fro", "sv_cumulative") and not (0.0 < val <= 1.0):
        raise ValueError(
            f"{dynamic_method} threshold must be in (0, 1] / {dynamic_method} 阈值必须在 (0, 1] 范围内"
        )
    if dynamic_method == "sv_ratio" and val < 1.0:
        raise ValueError("sv_ratio threshold must be >= 1.0 / sv_ratio 阈值必须 >= 1.0")
    return val


def validate_ranks(new_rank: int, new_conv_rank: int | None) -> int:
    """Validate both target ranks and resolve the convolution default."""
    if new_rank < 1 or new_rank > MAX_RANK:
        raise ValueError(f"new_rank must be in [1, {MAX_RANK}] / 目标秩必须在 1–{MAX_RANK} 之间")
    eff_conv_rank = new_rank if new_conv_rank is None else int(new_conv_rank)
    if eff_conv_rank < 1 or eff_conv_rank > MAX_RANK:
        raise ValueError(f"new_conv_rank must be in [1, {MAX_RANK}] / Conv2d 目标秩必须在 1–{MAX_RANK} 之间")
    return eff_conv_rank


def _validate_device(device: str | None) -> str | None:
    if device is None:
        return None
    cleaned = str(device).strip()
    if not cleaned:
        return None
    if cleaned == "cpu":
        return "cpu"
    if cleaned == "cuda" or cleaned.startswith("cuda:"):
        torch = _import_torch()
        if not torch.cuda.is_available():
            raise ValueError("GPU device requested but GPU is not available / 已选择 GPU 但当前环境不可用 GPU")
        if ":" in cleaned:
            idx_str = cleaned.split(":", 1)[1].strip()
            try:
                gpu_idx = int(idx_str)
            except ValueError as exc:
                raise ValueError(f"Invalid GPU device index: {cleaned}") from exc
            count = torch.cuda.device_count()
            if gpu_idx < 0 or gpu_idx >= count:
                raise ValueError(f"GPU device index out of range: {cleaned} (available: {count})")
            return f"cuda:{gpu_idx}"
        return "cuda"
    raise ValueError(f"Unsupported device: {cleaned}")
