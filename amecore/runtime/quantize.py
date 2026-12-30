"""Unified base-weight quantization for ameCORE (ConvRot INT8 & Scaled FP8).

All vendor helpers are accessed strictly through ``amecore.bridge.sd_runtime``.
Supports:
- Automatic detection of ComfyUI pre-quantized ``comfy_quant`` checkpoints
- Dynamic ConvRot INT8 quantization of BF16/FP16/FP32 weights (``bf16`` / ``int8`` backward)
- Dynamic Scaled FP8 quantization adhering to ``QuantScope`` target/exclude rules
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Sequence, Union

import torch
import torch.nn as nn

from amecore.bridge import sd_runtime
from amecore.models.base import QuantScope

logger = logging.getLogger(__name__)

QuantMode = Literal["none", "convrot_int8", "fp8_scaled"]


@dataclass
class QuantizedLoadResult:
    """State dict and quantization metadata produced by ``load_quantized_state_dict``."""

    state_dict: dict[str, torch.Tensor]
    mode: QuantMode = "none"
    convrot_groupsizes: dict[str, int] = field(default_factory=dict)
    quantized_count: int = 0
    prequantized_count: int = 0


_SPLIT_SAFETENSORS_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.safetensors$")


def resolve_safetensors_files(
    model_files: Union[str, Path, Sequence[Union[str, Path]]],
) -> list[str]:
    """Expand single files, directories, and ``*-00001-of-0000N.safetensors`` shards."""
    raw_items = [model_files] if isinstance(model_files, (str, Path)) else list(model_files)
    resolved: list[str] = []
    seen: set[str] = set()

    def _append(path_str: str) -> None:
        if path_str not in seen:
            seen.add(path_str)
            resolved.append(path_str)

    for item in raw_items:
        p = Path(item)
        if p.is_dir():
            files = sorted(p.glob("*.safetensors"))
            if not files:
                raise FileNotFoundError(
                    f"No .safetensors files found in directory / 目录中未找到 safetensors 文件: {p}"
                )
            for f in files:
                _append(str(f))
            continue

        match = _SPLIT_SAFETENSORS_RE.match(p.name)
        if match:
            prefix, _, total_str = match.groups()
            total = int(total_str)
            if total > 1:
                shards = [p.parent / f"{prefix}-{idx:05d}-of-{total:05d}.safetensors" for idx in range(1, total + 1)]
                if all(s.is_file() for s in shards):
                    for s in shards:
                        _append(str(s))
                    continue
                if p.is_file():
                    missing = [s.name for s in shards if not s.is_file()]
                    logger.warning(
                        "Incomplete safetensors shards for %s, missing %s / 分片权重不完整，缺少 %s",
                        p.name,
                        ", ".join(missing),
                        ", ".join(missing),
                    )
        _append(str(p))

    return resolved


def _normalize_files(model_files: Union[str, Path, Sequence[Union[str, Path]]]) -> list[str]:
    return resolve_safetensors_files(model_files)


def _resolve_scope_lists(scope: Optional[QuantScope]) -> tuple[Optional[list[str]], Optional[list[str]]]:
    if scope is None:
        return None, None
    target_keys = None if scope.target_all else (list(scope.target_keys) if scope.target_keys else None)
    exclude_keys = list(scope.exclude_keys) if scope.exclude_keys else None
    return target_keys, exclude_keys


def detect_quant_mode(
    cfg: Any,
    model_files: Union[str, Path, Sequence[Union[str, Path]]],
    *,
    disable_mmap: bool = False,
) -> QuantMode:
    """Resolve the effective quantization mode from config and checkpoint headers."""
    files = _normalize_files(model_files)
    want_convrot = bool(getattr(cfg, "convrot_int8", False))
    want_fp8_scaled = bool(getattr(cfg, "fp8_scaled", False))
    want_fp8_base = bool(getattr(cfg, "fp8_base", False))
    bwd_mode = str(getattr(cfg, "convrot_int8_bwd", "bf16") or "bf16").strip().lower()

    if want_convrot and (want_fp8_scaled or want_fp8_base):
        raise ValueError(
            "convrot_int8 cannot be combined with fp8_scaled/fp8_base / "
            "convrot_int8 与 fp8_scaled/fp8_base 互斥，只能选择一种基座量化方式"
        )

    prequantized = bool(files) and all(Path(f).is_file() for f in files) and sd_runtime.has_comfy_quant_tensors(
        files, disable_numpy_memmap=disable_mmap
    )
    if prequantized:
        if want_fp8_scaled or want_fp8_base:
            raise ValueError(
                "Pre-quantized ComfyUI ConvRot INT8 checkpoint cannot be used with fp8_scaled/fp8_base / "
                "检测到 ComfyUI 预量化 ConvRot INT8 权重，不能同时启用 fp8_scaled/fp8_base"
            )
        logger.info(
            "Detected ComfyUI pre-quantized ConvRot INT8 checkpoint / "
            "自动检测到 ComfyUI 预量化 ConvRot INT8 权重"
        )
        mode: QuantMode = "convrot_int8"
    elif want_convrot:
        mode = "convrot_int8"
    elif want_fp8_scaled:
        mode = "fp8_scaled"
    elif want_fp8_base:
        raise ValueError(
            "Plain fp8_base without fp8_scaled is unsupported in ameCORE; enable fp8_scaled / "
            "ameCORE 仅支持分组缩放 FP8，请启用 fp8_scaled"
        )
    else:
        mode = "none"

    if mode == "convrot_int8":
        if bwd_mode not in ("bf16", "int8"):
            raise ValueError(f"Unsupported convrot_int8_bwd / 不支持的 ConvRot 反向模式: {bwd_mode!r}")
        if bwd_mode == "int8" and not sd_runtime.has_triton():
            raise ValueError(
                "convrot_int8_bwd='int8' requires Triton (triton-windows on Windows) / "
                "convrot_int8_bwd='int8' 需要 Triton 支持"
            )
    return mode


def load_quantized_state_dict(
    model_files: Union[str, Path, Sequence[Union[str, Path]]],
    scope: Optional[QuantScope],
    *,
    mode: QuantMode,
    calc_device: Union[str, torch.device, None] = None,
    move_to_device: bool = False,
    disable_mmap: bool = False,
    weight_hook: Optional[Callable] = None,
    weight_transform_hooks: Any = None,
    key_filter: Optional[Callable[[str], bool]] = None,
) -> QuantizedLoadResult:
    """Stream safetensors checkpoints and apply ConvRot INT8 or Scaled FP8 quantization."""
    files = _normalize_files(model_files)
    target_keys, exclude_keys = _resolve_scope_lists(scope)

    if mode == "convrot_int8":
        groupsizes = scope.convrot_groupsizes if scope is not None else (256, 64)
        quantizer = sd_runtime.create_convrot_quantizer(
            target_layer_keys=target_keys,
            exclude_layer_keys=exclude_keys,
            allowed_groupsizes=groupsizes,
        )
        sd = quantizer.load_and_quantize(
            files,
            calc_device=calc_device,
            move_to_device=move_to_device,
            weight_hook=weight_hook,
            disable_numpy_memmap=disable_mmap,
            weight_transform_hooks=weight_transform_hooks,
            key_filter=key_filter,
        )
        return QuantizedLoadResult(
            state_dict=sd,
            mode="convrot_int8",
            convrot_groupsizes=dict(quantizer.module_groupsizes),
            quantized_count=int(quantizer.optimized_count),
            prequantized_count=int(quantizer.prequantized_count),
        )

    if mode == "fp8_scaled":
        qmode = scope.fp8_quantization_mode if scope is not None else "block"
        bsize = scope.fp8_block_size if scope is not None else 64
        sd = sd_runtime.load_safetensors_with_fp8_optimization(
            files,
            calc_device=calc_device,
            target_layer_keys=target_keys,
            exclude_layer_keys=exclude_keys,
            move_to_device=move_to_device,
            weight_hook=weight_hook,
            quantization_mode=qmode,
            block_size=bsize,
            disable_numpy_memmap=disable_mmap,
            weight_transform_hooks=weight_transform_hooks,
        )
        if key_filter is not None:
            sd = {k: v for k, v in sd.items() if key_filter(k)}
        q_count = sum(1 for k in sd if k.endswith(".scale_weight"))
        return QuantizedLoadResult(state_dict=sd, mode="fp8_scaled", quantized_count=q_count)

    # Unquantized load
    sd: dict[str, torch.Tensor] = {}
    load_dev = calc_device if (calc_device is not None and move_to_device) else "cpu"
    for f in files:
        part = sd_runtime.load_safetensors(f, device=load_dev, disable_mmap=disable_mmap)
        if key_filter is not None:
            part = {k: v for k, v in part.items() if key_filter(k)}
        sd.update(part)
    return QuantizedLoadResult(state_dict=sd, mode="none")


def apply_quantization_patch(
    model: nn.Module,
    result: QuantizedLoadResult,
    *,
    convrot_bwd_mode: str = "bf16",
    use_scaled_mm: bool = False,
    embedding_dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """Apply in-place monkey patches to ``model`` before ``load_state_dict(..., assign=True)``."""
    if result.mode == "none":
        return model

    # Frozen base weights are mandatory before assign-loading int8 / fp8 tensors.
    model.requires_grad_(False)

    if result.mode == "convrot_int8":
        sd_runtime.apply_convrot_int8_monkey_patch(
            model,
            result.state_dict,
            bwd_mode=convrot_bwd_mode,
            groupsize_map=result.convrot_groupsizes or None,
            embedding_dtype=embedding_dtype,
        )
    elif result.mode == "fp8_scaled":
        sd_runtime.apply_fp8_monkey_patch(model, result.state_dict, use_scaled_mm=use_scaled_mm)
        model.is_fp8_scaled = True
    return model


def cast_unquantized_tensors(
    state_dict: dict[str, torch.Tensor],
    dtype: Optional[torch.dtype],
    mode: QuantMode = "none",
) -> dict[str, torch.Tensor]:
    """Cast unquantized floating-point tensors in ``state_dict`` to ``dtype`` in place.

    Preserves 1-byte quantized weights (INT8 / FP8) and ConvRot INT8 FP32 ``.scale_weight``
    buffers; for Scaled FP8, ``.scale_weight`` is cast to ``dtype`` so dequantized linear
    outputs match ``dtype`` under fp16 / fp32 / bf16 runs.
    """
    if dtype is None:
        return state_dict
    for k, v in list(state_dict.items()):
        if not isinstance(v, torch.Tensor) or not v.is_floating_point() or v.dtype.itemsize == 1:
            continue
        if mode == "convrot_int8" and k.endswith(".scale_weight"):
            continue
        if v.dtype != dtype:
            state_dict[k] = v.to(dtype=dtype)
    return state_dict


def load_and_apply_quantization(
    model: nn.Module,
    model_files: Union[str, Path, Sequence[Union[str, Path]]],
    scope: Optional[QuantScope],
    cfg: Any,
    *,
    calc_device: Union[str, torch.device, None] = None,
    target_device: Union[str, torch.device] = "cpu",
    dtype: Optional[torch.dtype] = None,
    key_filter: Optional[Callable[[str], bool]] = None,
    strict: bool = True,
) -> tuple[nn.Module, QuantMode]:
    """One-stop checkpoint loader with auto-detected ConvRot INT8 or Scaled FP8 quantization."""
    disable_mmap = bool(getattr(cfg, "disable_mmap_load_safetensors", False))
    mode = detect_quant_mode(cfg, model_files, disable_mmap=disable_mmap)
    move_to_dev = str(target_device) != "cpu" and calc_device is not None and str(target_device) == str(calc_device)

    result = load_quantized_state_dict(
        model_files,
        scope,
        mode=mode,
        calc_device=calc_device,
        move_to_device=move_to_dev,
        disable_mmap=disable_mmap,
        key_filter=key_filter,
    )

    cast_unquantized_tensors(result.state_dict, dtype, mode)

    if mode != "none":
        bwd_mode = str(getattr(cfg, "convrot_int8_bwd", "bf16") or "bf16").strip().lower()
        apply_quantization_patch(
            model,
            result,
            convrot_bwd_mode=bwd_mode,
            embedding_dtype=dtype if dtype is not None else torch.bfloat16,
        )

    info = model.load_state_dict(result.state_dict, strict=strict, assign=True)
    if not strict and (info.missing_keys or info.unexpected_keys):
        logger.warning(
            f"State dict load info (mode={mode}): missing={len(info.missing_keys)}, "
            f"unexpected={len(info.unexpected_keys)}"
        )

    if str(target_device) != "cpu" and not move_to_dev:
        model.to(device=target_device)

    return model, mode


def is_convrot_int8(model: nn.Module) -> bool:
    return sd_runtime.is_convrot_int8_model(model)


def is_fp8_scaled(model: nn.Module) -> bool:
    return bool(getattr(model, "is_fp8_scaled", False))


def is_quantized_model(model: nn.Module) -> bool:
    return is_convrot_int8(model) or is_fp8_scaled(model)
