"""Unified memory offloading and activation checkpointing for ameCORE.

Wraps via ``amecore.bridge.sd_runtime``:
- BlockSwap (classic exchange & H2D-only ring streaming with optional pinned memory)
- Unsloth async non-blocking activation offload checkpointing
- Standard blocking CPU activation offload checkpointing
- Partial gradient checkpointing via ``gradient_checkpointing_skip_blocks``
"""
from __future__ import annotations

import inspect
import logging
from typing import Any, Callable, Optional, Sequence, Union

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from amecore.bridge import sd_runtime

logger = logging.getLogger(__name__)


def validate_offload_config(cfg: Any, *, num_blocks: Optional[int] = None) -> None:
    """Validate mutually exclusive offload / checkpointing combinations."""
    blocks_to_swap = int(getattr(cfg, "blocks_to_swap", 0) or 0)
    h2d_only = bool(getattr(cfg, "block_swap_h2d_only", False))
    ring_size = int(getattr(cfg, "block_swap_ring_size", 2) or 2)
    grad_ckpt = bool(getattr(cfg, "gradient_checkpointing", False))
    cpu_offload = bool(getattr(cfg, "cpu_offload_checkpointing", False))
    unsloth_offload = bool(getattr(cfg, "unsloth_offload_checkpointing", False))
    skip_blocks = int(getattr(cfg, "gradient_checkpointing_skip_blocks", 0) or 0)

    if blocks_to_swap < 0:
        raise ValueError(f"blocks_to_swap must be >= 0, got {blocks_to_swap}")
    if ring_size < 1:
        raise ValueError(f"block_swap_ring_size must be >= 1, got {ring_size}")
    if skip_blocks < 0:
        raise ValueError(f"gradient_checkpointing_skip_blocks must be >= 0, got {skip_blocks}")

    if unsloth_offload and cpu_offload:
        raise ValueError(
            "unsloth_offload_checkpointing and cpu_offload_checkpointing cannot both be enabled / "
            "不能同时启用 unsloth_offload_checkpointing 与 cpu_offload_checkpointing"
        )
    if blocks_to_swap > 0 and (cpu_offload or unsloth_offload):
        raise ValueError(
            "blocks_to_swap cannot be combined with cpu_offload_checkpointing or unsloth_offload_checkpointing / "
            "BlockSwap 不能与激活 CPU/Unsloth 卸载同时启用"
        )
    if blocks_to_swap > 0 and h2d_only and not grad_ckpt:
        raise ValueError(
            "block_swap_h2d_only requires gradient_checkpointing during training / "
            "训练时启用 H2D-only BlockSwap 必须同时开启 gradient_checkpointing"
        )
    if blocks_to_swap > 0 and h2d_only and grad_ckpt and blocks_to_swap > ring_size and skip_blocks > ring_size:
        raise ValueError(
            "block_swap_h2d_only requires gradient_checkpointing_skip_blocks or blocks_to_swap "
            "to fit within block_swap_ring_size / "
            "H2D 换块时，跳过检查点的块数或换出块数至少一项不能超过环形缓冲槽数"
        )
    if num_blocks is not None:
        if blocks_to_swap > max(0, num_blocks - 2):
            raise ValueError(
                f"blocks_to_swap ({blocks_to_swap}) cannot exceed num_blocks - 2 ({max(0, num_blocks - 2)}) / "
                f"blocks_to_swap 不能超过总块数减 2"
            )
        if skip_blocks > num_blocks:
            raise ValueError(
                f"gradient_checkpointing_skip_blocks ({skip_blocks}) exceeds num_blocks ({num_blocks}) / "
                f"跳过检查点的块数不能超过模型总块数 ({num_blocks})"
            )


def _infer_compute_device(forward_fn: Callable, args: tuple[Any, ...]) -> torch.device:
    module = forward_fn if isinstance(forward_fn, nn.Module) else getattr(forward_fn, "__self__", None)
    if isinstance(module, nn.Module):
        for p in module.parameters():
            if p.device.type != "meta":
                return p.device
    for t in args:
        if isinstance(t, torch.Tensor) and t.device.type != "cpu":
            return t.device
    return next((t.device for t in args if isinstance(t, torch.Tensor)), torch.device("cpu"))


def checkpointed_forward(
    forward_fn: Callable,
    *args: Any,
    enabled: bool = True,
    training: bool = True,
    cpu_offload: bool = False,
    unsloth_offload: bool = False,
    compute_device: Optional[torch.device] = None,
) -> Any:
    """Execute ``forward_fn(*args)`` with standard, CPU-offload, or Unsloth checkpointing."""
    if not (enabled and training):
        return forward_fn(*args)

    if unsloth_offload:
        return sd_runtime.unsloth_checkpoint(forward_fn, *args)

    if cpu_offload:
        device = (
            torch.device(compute_device)
            if compute_device is not None
            else _infer_compute_device(forward_fn, args)
        )
        wrapped = sd_runtime.create_cpu_offloading_wrapper(forward_fn, device)
        return torch_checkpoint(wrapped, *args, use_reentrant=False)

    return torch_checkpoint(forward_fn, *args, use_reentrant=False)


def configure_gradient_checkpointing(
    target: Union[nn.Module, Sequence[nn.Module]],
    *,
    enabled: bool = True,
    cpu_offload: bool = False,
    unsloth_offload: bool = False,
    skip_blocks: int = 0,
) -> int:
    """Configure gradient checkpointing on a model or sequence of blocks.

    ``skip_blocks`` keeps the last ``skip_blocks`` blocks uncheckpointed (their
    activations are freed earliest during backward, giving maximum speed gain
    per unit of VRAM). Returns the number of checkpointed blocks (or -1 if
    delegated to a custom model hook without a block count).
    """
    if isinstance(target, nn.Module) and hasattr(target, "enable_gradient_checkpointing"):
        if not enabled:
            if hasattr(target, "disable_gradient_checkpointing"):
                target.disable_gradient_checkpointing()
            return 0
        fn = target.enable_gradient_checkpointing
        sig_params = inspect.signature(fn).parameters
        kwargs: dict[str, Any] = {}
        if "cpu_offload" in sig_params:
            kwargs["cpu_offload"] = bool(cpu_offload and not unsloth_offload)
        if "unsloth_offload" in sig_params:
            kwargs["unsloth_offload"] = bool(unsloth_offload)
        if "skip_blocks" in sig_params:
            kwargs["skip_blocks"] = int(skip_blocks)
        fn(**kwargs)
        blocks = getattr(target, "blocks", None)
        if blocks is not None:
            return max(0, len(blocks) - int(skip_blocks))
        return -1

    if isinstance(target, nn.ModuleList) or not isinstance(target, nn.Module):
        blocks = list(target)
    else:
        blocks = list(getattr(target, "blocks", ()))
    total = len(blocks)
    if skip_blocks < 0 or skip_blocks > total:
        raise ValueError(f"skip_blocks must be in [0, {total}], got {skip_blocks}")

    num_ckpt = (total - skip_blocks) if enabled else 0
    for idx, block in enumerate(blocks):
        if idx < num_ckpt:
            if hasattr(block, "enable_gradient_checkpointing"):
                block.enable_gradient_checkpointing(
                    cpu_offload=bool(cpu_offload and not unsloth_offload),
                    unsloth_offload=bool(unsloth_offload),
                )
            else:
                block.gradient_checkpointing = True
                block.cpu_offload_checkpointing = bool(cpu_offload and not unsloth_offload)
                block.unsloth_offload_checkpointing = bool(unsloth_offload)
        else:
            if hasattr(block, "disable_gradient_checkpointing"):
                block.disable_gradient_checkpointing()
            else:
                block.gradient_checkpointing = False
                block.cpu_offload_checkpointing = False
                block.unsloth_offload_checkpointing = False

    logger.info(
        f"Gradient checkpointing configured: enabled={enabled}, checkpointed={num_ckpt}/{total}, "
        f"cpu_offload={cpu_offload and not unsloth_offload}, unsloth_offload={unsloth_offload} / "
        f"梯度检查点已配置：{num_ckpt}/{total} 块启用"
    )
    return num_ckpt


def build_block_swap_config(cfg: Any, device: torch.device, *, supports_backward: bool = True) -> Any:
    """Create a ``BlockSwapConfig`` from ``TrainConfig`` via ``sd_runtime``."""
    return sd_runtime.create_block_swap_config(
        device,
        supports_backward=supports_backward,
        h2d_only=bool(getattr(cfg, "block_swap_h2d_only", False)),
        ring_size=int(getattr(cfg, "block_swap_ring_size", 2) or 2),
        use_pinned_memory=bool(getattr(cfg, "use_pinned_memory_for_block_swap", False)),
        gradient_checkpointing=bool(getattr(cfg, "gradient_checkpointing", False)),
    )


def apply_offload_and_checkpointing(
    model: nn.Module,
    cfg: Any,
    device: torch.device,
    *,
    supports_backward: bool = True,
) -> bool:
    """Apply gradient checkpointing and optional BlockSwap to ``model``.

    Returns True when BlockSwap is active (caller should skip whole-model ``.to(device)``).
    """
    blocks = getattr(model, "blocks", None)
    num_blocks = len(blocks) if blocks is not None else None
    validate_offload_config(cfg, num_blocks=num_blocks)

    grad_ckpt = bool(getattr(cfg, "gradient_checkpointing", False))
    cpu_offload = bool(getattr(cfg, "cpu_offload_checkpointing", False))
    unsloth_offload = bool(getattr(cfg, "unsloth_offload_checkpointing", False))
    skip_blocks = int(getattr(cfg, "gradient_checkpointing_skip_blocks", 0) or 0)
    if grad_ckpt or unsloth_offload:
        configure_gradient_checkpointing(
            model,
            enabled=True,
            cpu_offload=cpu_offload,
            unsloth_offload=unsloth_offload,
            skip_blocks=skip_blocks,
        )

    blocks_to_swap = int(getattr(cfg, "blocks_to_swap", 0) or 0)
    if blocks_to_swap <= 0:
        return False

    if not hasattr(model, "enable_block_swap"):
        raise ValueError(
            f"Model {type(model).__name__} does not support BlockSwap / 当前模型不支持 BlockSwap"
        )

    # Freeze base weights before enabling H2D-only offloader.
    model.requires_grad_(False)
    swap_cfg = build_block_swap_config(cfg, device, supports_backward=supports_backward)
    model.enable_block_swap(blocks_to_swap, swap_cfg)
    if hasattr(model, "move_to_device_except_swap_blocks"):
        model.move_to_device_except_swap_blocks(device)
    if hasattr(model, "prepare_block_swap_before_forward"):
        model.prepare_block_swap_before_forward()

    logger.info(
        f"BlockSwap enabled: blocks_to_swap={blocks_to_swap}, h2d_only={swap_cfg.h2d_only}, "
        f"ring_size={swap_cfg.ring_size}, pinned={swap_cfg.use_pinned_memory} / "
        f"已启用 BlockSwap（交换 {blocks_to_swap} 块）"
    )
    return True
