"""Krea model metadata, runtime dependencies and disk/cache readiness checks."""
from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path
from typing import Any

from backend.training.core_registry import MUSUBI_TUNER_DIR
from backend.training.cache.krea2_cache import get_krea2_cache_status
from backend.training.config.checkpoint_files import has_comfy_quant
from backend.training.config.krea2_options import OPTIONAL_OPTIMIZER_PACKAGES, is_empty
from backend.training.config.optimizer_contracts import AUTOMAGIC5_OPTIMIZER_TYPE, parse_optimizer_args
from backend.training.config.storage_paths import resolve_training_path
from backend.training.datasets.krea2_dataset import dataset_groups
from backend.training.execution.musubi_runtime import shared_runtime_status
from backend.training.execution.preparation import (
    compile_capability_error,
    optimizer_capability_error,
    resolve_automagic_triton,
    triton_available,
)
from backend.utils.accelerator import get_accelerator_capabilities


def _selected_optional_optimizer_package(optimizer_type: Any) -> str | None:
    value = str(optimizer_type or "")
    return next((package for prefix, package in OPTIONAL_OPTIMIZER_PACKAGES.items() if value.startswith(prefix)), None)


def _read_krea2_checkpoint_tensors(path: Path) -> dict[str, dict]:
    """Read only bounded safetensors metadata, never multi-GB tensor payloads."""
    try:
        with path.open("rb") as stream:
            header_size = int.from_bytes(stream.read(8), "little")
            if not 2 <= header_size <= 16 * 1024 * 1024:
                return {}
            header = json.loads(stream.read(header_size))
        return {name: tensor for name, tensor in header.items()
                if name != "__metadata__" and isinstance(tensor, dict)}
    except (OSError, ValueError, AttributeError):
        return {}


def inspect_krea2_checkpoint_format(path: Path) -> dict[str, str]:
    resolved = resolve_training_path(path) if str(path).strip() else path
    tensors = _read_krea2_checkpoint_tensors(resolved)
    int8_weights = any(name.endswith(".weight") and tensor.get("dtype") == "I8"
                       for name, tensor in tensors.items())
    if int8_weights and has_comfy_quant(tensors):
        kind = "convrot_int8"
    elif int8_weights:
        kind = "unknown"
    elif any(str(tensor.get("dtype")).startswith("F8") for tensor in tensors.values()):
        kind = "fp8"
    elif tensors:
        kind = "unquantized"
    else:
        kind = "unknown"
    return {"format": kind}


def _krea2_checkpoint_format_errors(path: Path, key: str, config: dict) -> list[str]:
    tensors = _read_krea2_checkpoint_tensors(path)
    dtypes = {tensor.get("dtype") for tensor in tensors.values()}
    if any(str(dtype).startswith("F8") for dtype in dtypes) and (
        key == "text_encoder" or any(name.endswith((".scale_weight", ".weight_scale", ".comfy_quant")) for name in tensors)
    ):
        return [f"{key}: this Krea 2 loader cannot read pre-scaled FP8 checkpoints; select BF16 weights"
                " (DiT FP8 quantization can be enabled in the form) / 当前 Krea 2 加载器不支持预量化 scaled FP8 文件，"
                "请选择 BF16 权重；DiT 可在界面启用训练时 FP8 量化"]
    if "I8" in dtypes and (key != "dit" or not config.get("convrot_int8")):
        return [f"{key}: INT8 weights require the DiT ConvRot INT8 path; use BF16 for other components / "
                "INT8 权重需要 DiT 的 ConvRot INT8 路径，其他组件请使用 BF16"]
    return []


def krea2_preflight(config: dict[str, Any], require_cache: bool = True, *, gpu_ids: Any = None) -> dict[str, Any]:
    """Check installed source, dependencies, model files and cache readiness."""
    errors: list[str] = []
    script = MUSUBI_TUNER_DIR / "krea2_train_network.py"
    package_dir = MUSUBI_TUNER_DIR / "src" / "musubi_tuner"
    if not script.is_file() or not package_dir.is_dir():
        errors.append(f"musubi-tuner source is not installed / musubi-tuner 源码未安装: {MUSUBI_TUNER_DIR}")
    runtime = shared_runtime_status()
    errors.extend(runtime["errors"])
    accel_caps = get_accelerator_capabilities()
    backend = accel_caps.get("backend", "cpu")
    caps_map = accel_caps.get("capabilities") or {}

    effective_gpu_ids = gpu_ids if gpu_ids is not None else config.get("gpu_ids")
    if isinstance(effective_gpu_ids, (list, tuple)) and len(effective_gpu_ids) > 1 and backend == "rocm" and not caps_map.get("multi_gpu", True):
        errors.append(
            "Multi-GPU training is not supported on Windows ROCm; please select a single GPU / "
            "当前 Windows ROCm 仅支持单卡训练，请选择单张显卡"
        )

    if (
        str(config.get("network_module") or "") == "lycoris.kohya"
        and str(config.get("lycoris_kernel_backend") or "").strip().lower() == "tilelang"
        and backend == "rocm"
    ):
        errors.append(
            "LyCORIS kernel backend 'tilelang' is not supported on AMD ROCm; "
            "please select 'auto' or 'torch' / "
            "AMD ROCm 后端不支持 LyCORIS tilelang 内核，请改用 auto 或 torch"
        )

    for check in (optimizer_capability_error, compile_capability_error):
        if error := check(config, accel_caps):
            errors.append(error["message"])

    if config.get("convrot_int8") and config.get("convrot_int8_bwd") == "int8":
        if not triton_available(caps_map.get("triton") or {}):
            errors.append(
                "ConvRot INT8 backward requires Triton, which is unavailable in the current environment; "
                "please switch convrot_int8_bwd to 'bf16' / "
                "ConvRot INT8 反向需要 Triton，当前环境不可用，建议将 convrot_int8_bwd 改为 bf16"
            )

    if config.get("krea_attention_backend") == "flash_attn":
        from backend.training.execution.supervisor import detect_attention_backend
        actual, warning = detect_attention_backend("flash")
        if actual != "flash":
            errors.append(warning)
    elif config.get("krea_attention_backend") == "xformers" and backend == "rocm":
        errors.append(
            "xFormers is not supported on AMD ROCm; please select 'sdpa' / "
            "AMD ROCm 后端不支持 xFormers，请改用内置 SDPA"
        )
    optional_optimizer_package = _selected_optional_optimizer_package(config.get("optimizer_type"))
    if optional_optimizer_package:
        try:
            importlib.metadata.version(optional_optimizer_package)
        except importlib.metadata.PackageNotFoundError:
            errors.append(
                f"Selected optimizer requires {optional_optimizer_package}, but it is not installed in the shared "
                f"training environment / 所选优化器需要 {optional_optimizer_package}，但共享训练环境未安装"
            )
    for key, label in (("dit", "Krea 2 RAW DiT"), ("vae", "Qwen-Image VAE"), ("text_encoder", "Qwen3-VL text encoder")):
        raw_value = str(config.get(key) or "").strip()
        path = resolve_training_path(raw_value) if raw_value else Path("")
        if not raw_value or not path.is_file():
            errors.append(f"{label} not found / 模型文件不存在: {path}")
        elif key != "vae":
            errors.extend(_krea2_checkpoint_format_errors(path, key, config))
    if require_cache and bool(config.get("enable_krea_samples", False)) and not is_empty(config.get("turbo_dit")):
        turbo_path = resolve_training_path(str(config["turbo_dit"]))
        if not turbo_path.is_file():
            errors.append(f"Krea 2 Turbo DiT not found / Turbo 模型文件不存在: {turbo_path}")
        else:
            errors.extend(_krea2_checkpoint_format_errors(turbo_path, "turbo_dit", config))
    for key in ("network_weights", "turbo_lora"):
        if key == "turbo_lora" and not config.get("enable_krea_samples"):
            continue
        if not is_empty(config.get(key)) and not resolve_training_path(str(config[key])).is_file():
            errors.append(f"{key}: weights not found / 权重文件不存在: {config[key]}")
    groups = dataset_groups(config)
    cache_status = get_krea2_cache_status(config, groups=groups)
    if not cache_status["image_count"]:
        errors.append("Dataset has no supported images with matching captions / 数据集目录没有带同名标注的可用图片，请检查图片格式和标注扩展名")
    errors.extend(cache_status["conflicts"])
    if require_cache and not cache_status["ready"]:
        errors.append(
            "Krea 2 latent/text caches are missing or stale; prepare both caches before training / "
            "Krea 2 latent 与文本缓存缺失或已失效，请先生成缓存"
        )
    warnings: list[str] = []
    if config.get("optimizer_type") == AUTOMAGIC5_OPTIMIZER_TYPE:
        parsed_opt_args, _ = parse_optimizer_args(config)
        use_triton = config.get("automagic_use_triton") is True or parsed_opt_args.get("use_triton") is True
        if use_triton:
            _, triton_warning = resolve_automagic_triton(
                AUTOMAGIC5_OPTIMIZER_TYPE, ["use_triton=True"], accel_caps,
            )
            if triton_warning:
                warnings.append(triton_warning)
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "cache": cache_status,
        "runtime": runtime,
        "dataset_groups": groups,
        "accelerator": accel_caps,
    }
