"""集中封装对 vendor/sd-scripts/library/ 运行时、量化、Offload、编译、VAE 与 I/O 工具的按需借用。

所有重型导入均在函数调用时按需执行，避免控制面与轻量单元测试提前加载无关依赖。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence, Union

from amecore.bridge import ensure_vendor_paths


# ── 设备与显存 ────────────────────────────────────────────────


def clean_memory_on_device(device: Any) -> None:
    ensure_vendor_paths()
    from library.device_utils import clean_memory_on_device as _clean

    _clean(device)


def synchronize_device(device: Any) -> None:
    ensure_vendor_paths()
    from library.device_utils import synchronize_device as _sync

    _sync(device)


def set_vram_limit_fraction(fraction: Optional[float], devices: Sequence[Any]) -> list[str]:
    ensure_vendor_paths()
    from library.device_utils import set_vram_limit_fraction as _set_limit

    return _set_limit(fraction, devices)


def get_device_descriptions() -> list[dict[str, Any]]:
    ensure_vendor_paths()
    from library.device_utils import get_device_descriptions as _get_desc

    return _get_desc()


def get_device_memory_stats() -> list[dict[str, Any]]:
    ensure_vendor_paths()
    from library.device_utils import get_device_memory_stats as _get_stats

    return _get_stats()


# ── Safetensors 与 Model I/O ──────────────────────────────────


def load_safetensors(
    path: Union[str, Path],
    device: Union[str, Any] = "cpu",
    disable_mmap: bool = False,
    dtype: Any = None,
) -> dict[str, Any]:
    ensure_vendor_paths()
    from library.safetensors_utils import load_safetensors as _load

    return _load(str(path), device=device, disable_mmap=disable_mmap, dtype=dtype)


def open_safetensors(path: Union[str, Path], disable_numpy_memmap: bool = False) -> Any:
    ensure_vendor_paths()
    from library.safetensors_utils import MemoryEfficientSafeOpen

    return MemoryEfficientSafeOpen(str(path), disable_numpy_memmap=disable_numpy_memmap)


def mem_eff_save_file(tensors: dict[str, Any], filename: Union[str, Path], metadata: Optional[dict[str, Any]] = None) -> None:
    ensure_vendor_paths()
    from library.safetensors_utils import mem_eff_save_file as _save

    _save(tensors, str(filename), metadata)


def model_hash(filename: Union[str, Path]) -> str:
    ensure_vendor_paths()
    from library.model_io import model_hash as _hash

    return _hash(str(filename))


def calculate_sha256(filename: Union[str, Path]) -> str:
    ensure_vendor_paths()
    from library.model_io import calculate_sha256 as _sha256

    return _sha256(str(filename))


def precalculate_safetensors_hashes(tensors: dict[str, Any], metadata: dict[str, Any]) -> tuple[str, str]:
    ensure_vendor_paths()
    from library.model_io import precalculate_safetensors_hashes as _precalc

    return _precalc(tensors, metadata)


def load_metadata_from_safetensors(path: Union[str, Path]) -> dict[str, str]:
    ensure_vendor_paths()
    from library.model_io import load_metadata_from_safetensors as _load_meta

    return _load_meta(str(path))


def get_git_revision_hash() -> str:
    ensure_vendor_paths()
    from library.model_io import get_git_revision_hash as _git_hash

    return _git_hash()


def get_minimum_metadata_keys() -> tuple[str, ...]:
    ensure_vendor_paths()
    from library.model_io import SS_METADATA_MINIMUM_KEYS

    return tuple(SS_METADATA_MINIMUM_KEYS)


def build_minimum_network_metadata(
    v2: Optional[str],
    base_model: Optional[str],
    network_module: str,
    network_dim: str,
    network_alpha: str,
    network_args: Optional[dict[str, Any]],
) -> dict[str, str]:
    ensure_vendor_paths()
    from library.model_io import build_minimum_network_metadata as _build

    return _build(v2, base_model, network_module, network_dim, network_alpha, network_args)


# ── SAI ModelSpec ─────────────────────────────────────────────


def build_sai_model_spec_metadata(
    *,
    architecture: str,
    implementation: str,
    title: str,
    resolution: str,
    implementation_version: Optional[str] = None,
    prediction_type: Optional[str] = None,
    timestep_range: Optional[str] = None,
    author: Optional[str] = None,
    description: Optional[str] = None,
    license: Optional[str] = None,
    tags: Optional[str] = None,
    date: Optional[str] = None,
    additional_fields: Optional[dict[str, str]] = None,
) -> dict[str, str]:
    """借助 library.sai_model_spec.ModelSpecMetadata 生成标准 modelspec.* 字典。"""
    import datetime

    ensure_vendor_paths()
    from library.sai_model_spec import ModelSpecMetadata

    spec = ModelSpecMetadata(
        architecture=architecture,
        implementation=implementation,
        title=title,
        resolution=resolution,
        implementation_version=implementation_version,
        prediction_type=prediction_type,
        timestep_range=timestep_range,
        author=author,
        description=description,
        license=license,
        tags=tags,
        date=date or datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        additional_fields=dict(additional_fields or {}),
    )
    return spec.to_metadata_dict()


# ── ConvRot INT8 ──────────────────────────────────────────────


def has_triton() -> bool:
    ensure_vendor_paths()
    from library.convrot_int8_kernels import HAS_TRITON

    return bool(HAS_TRITON)


def has_comfy_quant_tensors(files: Iterable[Union[str, Path]], *, disable_numpy_memmap: bool = False) -> bool:
    ensure_vendor_paths()
    from library.convrot_int8_utils import has_comfy_quant_tensors as _has

    return _has([str(f) for f in files], disable_numpy_memmap=disable_numpy_memmap)


def create_convrot_quantizer(
    target_layer_keys: Optional[list[str]] = None,
    exclude_layer_keys: Optional[list[str]] = None,
    allowed_groupsizes: Sequence[int] = (256,),
) -> Any:
    ensure_vendor_paths()
    from library.convrot_int8_utils import ConvRotInt8Quantizer

    return ConvRotInt8Quantizer(
        target_layer_keys=target_layer_keys,
        exclude_layer_keys=exclude_layer_keys,
        allowed_groupsizes=allowed_groupsizes,
    )


def apply_convrot_int8_monkey_patch(
    model: Any,
    optimized_state_dict: dict[str, Any],
    bwd_mode: str = "bf16",
    groupsize: int = 256,
    groupsize_map: Optional[dict[str, int]] = None,
    embedding_dtype: Any = None,
) -> Any:
    import torch

    ensure_vendor_paths()
    from library.convrot_int8_utils import apply_convrot_int8_monkey_patch as _patch

    return _patch(
        model,
        optimized_state_dict,
        bwd_mode=bwd_mode,
        groupsize=groupsize,
        groupsize_map=groupsize_map,
        embedding_dtype=embedding_dtype if embedding_dtype is not None else torch.bfloat16,
    )


def is_convrot_int8_model(model: Any) -> bool:
    ensure_vendor_paths()
    from library.convrot_int8_utils import is_convrot_int8_model as _is

    return _is(model)


# ── Scaled FP8 ────────────────────────────────────────────────


def load_safetensors_with_fp8_optimization(
    model_files: Sequence[Union[str, Path]],
    calc_device: Any,
    *,
    target_layer_keys: Optional[list[str]] = None,
    exclude_layer_keys: Optional[list[str]] = None,
    exp_bits: int = 4,
    mantissa_bits: int = 3,
    move_to_device: bool = False,
    weight_hook: Optional[Callable] = None,
    quantization_mode: str = "block",
    block_size: Optional[int] = 64,
    disable_numpy_memmap: bool = False,
    weight_transform_hooks: Any = None,
) -> dict[str, Any]:
    ensure_vendor_paths()
    from library.fp8_optimization_utils import load_safetensors_with_fp8_optimization as _load_fp8

    return _load_fp8(
        [str(f) for f in model_files],
        calc_device,
        target_layer_keys=target_layer_keys,
        exclude_layer_keys=exclude_layer_keys,
        exp_bits=exp_bits,
        mantissa_bits=mantissa_bits,
        move_to_device=move_to_device,
        weight_hook=weight_hook,
        quantization_mode=quantization_mode,
        block_size=block_size,
        disable_numpy_memmap=disable_numpy_memmap,
        weight_transform_hooks=weight_transform_hooks,
    )


def optimize_state_dict_with_fp8(
    state_dict: dict[str, Any],
    calc_device: Any,
    *,
    target_layer_keys: Optional[list[str]] = None,
    exclude_layer_keys: Optional[list[str]] = None,
    exp_bits: int = 4,
    mantissa_bits: int = 3,
    move_to_device: bool = False,
    quantization_mode: str = "block",
    block_size: Optional[int] = 64,
) -> dict[str, Any]:
    ensure_vendor_paths()
    from library.fp8_optimization_utils import optimize_state_dict_with_fp8 as _opt

    return _opt(
        state_dict,
        calc_device,
        target_layer_keys=target_layer_keys,
        exclude_layer_keys=exclude_layer_keys,
        exp_bits=exp_bits,
        mantissa_bits=mantissa_bits,
        move_to_device=move_to_device,
        quantization_mode=quantization_mode,
        block_size=block_size,
    )


def apply_fp8_monkey_patch(model: Any, optimized_state_dict: dict[str, Any], use_scaled_mm: bool = False) -> Any:
    ensure_vendor_paths()
    from library.fp8_optimization_utils import apply_fp8_monkey_patch as _patch

    return _patch(model, optimized_state_dict, use_scaled_mm=use_scaled_mm)


# ── BlockSwap 与激活卸载 ──────────────────────────────────────


def create_block_swap_config(
    device: Any,
    *,
    supports_backward: bool = True,
    h2d_only: bool = False,
    ring_size: int = 2,
    use_pinned_memory: bool = False,
    gradient_checkpointing: bool = True,
    debug: bool = False,
) -> Any:
    ensure_vendor_paths()
    from library.custom_offloading_utils import BlockSwapConfig

    if h2d_only and supports_backward and not gradient_checkpointing:
        raise ValueError(
            "block_swap_h2d_only requires gradient_checkpointing during training / "
            "训练时启用 block_swap_h2d_only 必须开启 gradient_checkpointing"
        )
    if ring_size < 1:
        raise ValueError("block_swap_ring_size must be >= 1 / block_swap_ring_size 必须 >= 1")
    return BlockSwapConfig(
        device=device,
        supports_backward=supports_backward,
        use_pinned_memory=use_pinned_memory,
        h2d_only=h2d_only,
        ring_size=ring_size,
        debug=debug,
    )


def create_offloader(block_type: str, blocks: Any, num_blocks: int, blocks_to_swap: int, config: Any) -> Any:
    ensure_vendor_paths()
    from library.custom_offloading_utils import create_offloader as _create

    return _create(block_type, blocks, num_blocks, blocks_to_swap, config)


def unsloth_checkpoint(function: Callable, *args: Any) -> Any:
    ensure_vendor_paths()
    from library.custom_offloading_utils import unsloth_checkpoint as _ckpt

    return _ckpt(function, *args)


def create_cpu_offloading_wrapper(func: Callable, device: Any) -> Callable:
    ensure_vendor_paths()
    from library.custom_offloading_utils import create_cpu_offloading_wrapper as _wrap

    return _wrap(func, device)


def to_device(x: Any, device: Any) -> Any:
    ensure_vendor_paths()
    from library.custom_offloading_utils import to_device as _to_device

    return _to_device(x, device)


def to_cpu(x: Any) -> Any:
    ensure_vendor_paths()
    from library.custom_offloading_utils import to_cpu as _to_cpu

    return _to_cpu(x)


# ── Compile 与 CUDA 优化 ──────────────────────────────────────


def apply_cuda_optimizations(*, cuda_allow_tf32: bool = False, cuda_cudnn_benchmark: bool = False) -> None:
    import argparse

    ensure_vendor_paths()
    from library.compile_utils import apply_cuda_optimizations as _apply

    _apply(argparse.Namespace(cuda_allow_tf32=cuda_allow_tf32, cuda_cudnn_benchmark=cuda_cudnn_benchmark))


def disable_linear_from_compile(module: Any) -> None:
    ensure_vendor_paths()
    from library.compile_utils import disable_linear_from_compile as _disable

    _disable(module)


def compile_transformer(
    args_like: Any,
    transformer: Any,
    target_blocks: list[Any],
    disable_linear: bool,
) -> Any:
    ensure_vendor_paths()
    from library.compile_utils import compile_transformer as _compile

    return _compile(args_like, transformer, target_blocks, disable_linear)


# ── Qwen-Image VAE ────────────────────────────────────────────


def load_qwen_image_vae(
    vae_path: Union[str, Path],
    *,
    use_2d: bool = True,
    device: Any = "cpu",
    dtype: Any = None,
    spatial_chunk_size: Optional[int] = None,
    disable_cache: bool = False,
    disable_mmap: bool = False,
) -> Any:
    """加载 Qwen-Image VAE（默认使用高效 2D 图像版）。"""
    ensure_vendor_paths()
    if use_2d:
        from library.qwen_image_autoencoder_kl_2d import load_vae as _load_2d

        vae = _load_2d(
            str(vae_path),
            device=device,
            disable_mmap=disable_mmap,
            spatial_chunk_size=spatial_chunk_size,
        )
    else:
        from library.qwen_image_autoencoder_kl import load_vae as _load_3d

        vae = _load_3d(
            str(vae_path),
            device=device,
            disable_mmap=disable_mmap,
            spatial_chunk_size=spatial_chunk_size,
            disable_cache=disable_cache,
        )
    if dtype is not None:
        vae.to(dtype=dtype)
    return vae


# ── 采样提示词与策略基类出口（避免模型插件直接 import library.*）────


def load_sample_prompts(prompt_file: Union[str, Path]) -> list[dict[str, Any]]:
    ensure_vendor_paths()
    from library.sampling import load_prompts

    return load_prompts(str(prompt_file))


def line_to_prompt_dict(line: str) -> dict[str, Any]:
    ensure_vendor_paths()
    from library.sampling import line_to_prompt_dict as _parse

    return _parse(line)


def load_prompt_te_outputs(path: Union[str, Path]) -> dict[str, list[Any]]:
    ensure_vendor_paths()
    from library.sampling import load_prompt_te_outputs as _load

    return _load(str(path))


def get_strategy_base_classes() -> dict[str, Any]:
    """向模型插件导出 strategy_base 基类与图片加载辅助，保持 library.* 导入仅留在 bridge/ 内。"""
    ensure_vendor_paths()
    from library import caching, strategy_base

    return {
        "TokenizeStrategy": strategy_base.TokenizeStrategy,
        "TextEncodingStrategy": strategy_base.TextEncodingStrategy,
        "LatentsCachingStrategy": strategy_base.LatentsCachingStrategy,
        "TextEncoderOutputsCachingStrategy": strategy_base.TextEncoderOutputsCachingStrategy,
        "load_images_and_masks_for_caching": caching.load_images_and_masks_for_caching,
    }
