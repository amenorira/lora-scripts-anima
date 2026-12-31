"""Per-block torch.compile and sequence-length bucket alignment for ameCORE.

ConvRot INT8 Linear layers go through a registered ``torch.library`` custom op
(opaque to dynamo, no graph break), so they compile cleanly without Linear
exclusion. Only block-swapped blocks need their Linear layers excluded because
their weights move between CPU and GPU across steps.
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def aligned_seq_len(
    length: int,
    multiple: int = 256,
    *,
    buckets: Optional[Sequence[int]] = None,
) -> int:
    """Compute the bucket-aligned target sequence length.

    When ``buckets`` is provided, picks the smallest bucket ``>= length``; if
    ``length`` exceeds all buckets, rounds up to a multiple of ``multiple``.
    """
    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}")
    if multiple <= 0:
        raise ValueError(f"multiple must be positive, got {multiple}")
    if length == 0:
        return 0
    if buckets:
        for bucket in sorted(buckets):
            if bucket >= length:
                return int(bucket)
    return ((length + multiple - 1) // multiple) * multiple


def pad_sequence_to_multiple(
    tensor: torch.Tensor,
    multiple: int = 256,
    *,
    dim: int = 1,
    value: Union[float, int, bool] = 0,
    buckets: Optional[Sequence[int]] = None,
) -> tuple[torch.Tensor, int]:
    """Right-pad ``tensor`` along ``dim`` to a fixed multiple (e.g. 128/256).

    Returns ``(padded_tensor, pad_len)``. Zero-copy when already aligned.
    """
    ndim = tensor.ndim
    norm_dim = dim if dim >= 0 else ndim + dim
    if not (0 <= norm_dim < ndim):
        raise ValueError(f"dim {dim} out of range for tensor with ndim={ndim}")

    cur_len = tensor.shape[norm_dim]
    target_len = aligned_seq_len(cur_len, multiple, buckets=buckets)
    pad_len = target_len - cur_len
    if pad_len == 0:
        return tensor, 0

    # F.pad expects (left, right) pairs starting from the last dimension.
    pad_spec = [0] * (2 * (ndim - norm_dim))
    pad_spec[-1] = pad_len
    return F.pad(tensor, tuple(pad_spec), value=value), pad_len


def align_sequence_batch(
    hidden: torch.Tensor,
    pos: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
    *,
    multiple: int = 256,
    buckets: Optional[Sequence[int]] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], int]:
    """Align a combined token sequence ``[B, L, ...]`` and companion ``pos`` / ``mask``.

    Tail padding appended to ``mask`` is always ``False`` (or ``0``), ensuring
    attention masks / ``cu_seqlens`` ignore the padding tokens with zero numeric
    impact on valid tokens while keeping ``torch.compile`` kernel shapes stable.
    """
    cur_len = hidden.shape[1]
    target_len = aligned_seq_len(cur_len, multiple, buckets=buckets)
    pad_len = target_len - cur_len
    if pad_len == 0:
        return hidden, pos, mask, 0

    hidden, _ = _pad_dim1(hidden, pad_len, value=0)
    if pos is not None:
        pos, _ = _pad_dim1(pos, pad_len, value=0)
    if mask is not None:
        mask_pad_val: Union[bool, int] = False if mask.dtype == torch.bool else 0
        mask, _ = _pad_dim1(mask, pad_len, value=mask_pad_val)
    return hidden, pos, mask, pad_len


def _pad_dim1(tensor: torch.Tensor, pad_len: int, value: Union[float, int, bool]) -> tuple[torch.Tensor, int]:
    if pad_len <= 0:
        return tensor, 0
    pad_spec = [0] * (2 * (tensor.ndim - 1))
    pad_spec[-1] = pad_len
    return F.pad(tensor, tuple(pad_spec), value=value), pad_len


def apply_cuda_optimizations(
    cfg: Any = None,
    *,
    allow_tf32: Optional[bool] = None,
    cudnn_benchmark: Optional[bool] = None,
) -> None:
    """Apply optional CUDA TF32 and cuDNN benchmark switches."""
    tf32 = bool(getattr(cfg, "cuda_allow_tf32", False)) if allow_tf32 is None else bool(allow_tf32)
    bench = bool(getattr(cfg, "cuda_cudnn_benchmark", False)) if cudnn_benchmark is None else bool(cudnn_benchmark)
    if tf32:
        logger.info("Enabling TF32 for matmul and cuDNN / 启用 TF32 矩阵乘与 cuDNN 加速")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if bench:
        logger.info("Enabling cuDNN benchmark mode / 启用 cuDNN benchmark 模式")
        torch.backends.cudnn.benchmark = True


def disable_linear_from_compile(module: nn.Module) -> None:
    """Disable torch.compile on ``*Linear`` submodules inside a block.

    Required for blocks managed by BlockSwap whose weights move between CPU and
    GPU across steps. Keeps ``_forward_before_disable_compile`` for inspection.
    """
    for sub in module.modules():
        if sub.__class__.__name__.endswith("Linear"):
            if not hasattr(sub, "_forward_before_disable_compile"):
                sub._forward_before_disable_compile = sub.forward
                sub._eager_forward = torch._dynamo.disable()(sub.forward)
            sub.forward = sub._eager_forward


def _resolve_dynamic(value: Optional[Union[str, bool]]) -> Optional[bool]:
    if value is None or isinstance(value, bool):
        return value
    norm = str(value).strip().lower()
    if norm in ("auto", "", "none"):
        return None
    if norm == "true":
        return True
    if norm == "false":
        return False
    raise ValueError(f"Invalid compile_dynamic value / 无效的 compile_dynamic 取值: {value!r}")


def compile_blocks(
    target_blocks: Sequence[Union[nn.ModuleList, list[nn.Module]]],
    *,
    backend: str = "inductor",
    mode: str = "default",
    dynamic: Optional[Union[str, bool]] = None,
    fullgraph: bool = False,
    cache_size_limit: Optional[int] = None,
    disable_linear: bool = False,
) -> None:
    """Compile each block in ``target_blocks`` individually in place.

    ConvRot INT8 custom-op Linear layers remain compilable; pass
    ``disable_linear=True`` only when BlockSwap streams those blocks.
    """
    if disable_linear:
        logger.info(
            "Excluding Linear layers in target blocks from torch.compile / "
            "已跳过目标块中 Linear 层的 torch.compile"
        )
        for blocks in target_blocks:
            for block in blocks:
                disable_linear_from_compile(block)

    compile_dynamic = _resolve_dynamic(dynamic)
    if cache_size_limit is not None:
        torch._dynamo.config.cache_size_limit = int(cache_size_limit)
    if hasattr(torch._dynamo.config, "force_nn_module_property_static_shapes"):
        torch._dynamo.config.force_nn_module_property_static_shapes = False

    logger.info(
        f"Compiling transformer blocks with torch.compile (backend={backend}, mode={mode}, "
        f"dynamic={compile_dynamic}, fullgraph={fullgraph}) / "
        f"正在按块编译主干模块（backend={backend}, mode={mode}）"
    )
    for blocks in target_blocks:
        for i, block in enumerate(blocks):
            blocks[i] = torch.compile(
                block,
                backend=backend,
                mode=mode,
                dynamic=compile_dynamic,
                fullgraph=fullgraph,
            )


def _parse_positive_float(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return num > 0.0 and num == num and num != float("inf")


def _has_positive_module_dropout(cfg: Any, network: Optional[nn.Module] = None) -> bool:
    """检查已挂载适配器或配置中是否启用了 module_dropout > 0（覆盖原生 LoRA 与 LyCORIS）。"""
    if network is not None:
        for mod in network.modules():
            if _parse_positive_float(getattr(mod, "module_dropout", None)):
                return True
    parsed_fn = getattr(cfg, "parsed_network_args", None)
    if callable(parsed_fn):
        try:
            net_args = parsed_fn()
        except Exception:
            net_args = {}
        if isinstance(net_args, dict) and _parse_positive_float(net_args.get("module_dropout")):
            return True
    if _parse_positive_float(getattr(cfg, "module_dropout", None)):
        return True
    return False


def compile_transformer(
    cfg: Any,
    model: nn.Module,
    target_blocks: Sequence[Union[nn.ModuleList, list[nn.Module]]],
    *,
    disable_linear: Optional[bool] = None,
    network: Optional[nn.Module] = None,
) -> nn.Module:
    """Apply CUDA switches and per-block ``torch.compile`` according to ``cfg``."""
    apply_cuda_optimizations(cfg)
    if not getattr(cfg, "compile", False):
        return model

    if disable_linear is None:
        disable_linear = bool(getattr(cfg, "blocks_to_swap", 0) or 0)

    fullgraph = bool(getattr(cfg, "compile_fullgraph", False))
    if _has_positive_module_dropout(cfg, network):
        if fullgraph:
            logger.warning(
                "compile_fullgraph is incompatible with module_dropout > 0 (data-dependent branching); "
                "automatically falling back to fullgraph=False and excluding Linear layers from compile / "
                "完整图编译与 module_dropout > 0 存在数据依赖分支冲突，已自动降级为 fullgraph=False 并跳过 Linear 层编译"
            )
            fullgraph = False
        elif not disable_linear:
            logger.warning(
                "module_dropout > 0 uses CPU RNG branching; excluding Linear layers from torch.compile "
                "for Inductor compatibility / "
                "module_dropout > 0 使用 CPU 随机数分支，已跳过 Linear 层编译以兼容 Inductor"
            )
        disable_linear = True

    compile_blocks(
        target_blocks,
        backend=getattr(cfg, "compile_backend", "inductor") or "inductor",
        mode=getattr(cfg, "compile_mode", "default") or "default",
        dynamic=getattr(cfg, "compile_dynamic", None),
        fullgraph=fullgraph,
        cache_size_limit=getattr(cfg, "compile_cache_size_limit", None),
        disable_linear=disable_linear,
    )
    return model
