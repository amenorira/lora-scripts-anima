"""Lightweight generic AssistantAdapter for ameCORE.

Supports frozen auxiliary LoRA adapters composed live on top of the base model
without mutating base weights (compatible with BlockSwap, FP8, and ConvRot INT8):
- ``mode="sample_only"``: disabled during training, enabled during sampling
  (e.g. RAW base + Turbo preview adapter).
- ``mode="train_only"``: enabled during training, disabled during sampling
  (e.g. distilled base + de-distillation adapter with optional ``invert=True``).
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Literal, Optional, Union

import torch
import torch.nn as nn

from .lora import LoRANetwork

logger = logging.getLogger(__name__)

AssistantMode = Literal["sample_only", "train_only"]


class AssistantAdapter:
    """Lifecycle wrapper around a frozen auxiliary LoRA network."""

    def __init__(
        self,
        model: nn.Module,
        weights_path: Union[str, Path],
        *,
        mode: AssistantMode = "sample_only",
        multiplier: float = 1.0,
        invert: bool = False,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        if mode not in ("sample_only", "train_only"):
            raise ValueError(f"Unsupported AssistantAdapter mode / 不支持的辅助适配器模式: {mode!r}")

        self.weights_path = str(weights_path)
        self.mode: AssistantMode = mode
        self.multiplier = float(multiplier)
        self.invert = bool(invert)
        effective_mult = -self.multiplier if self.invert else self.multiplier

        network, sd = LoRANetwork.from_weights(model, self.weights_path, multiplier=effective_mult)
        network.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
        info = network.load_weights(sd)
        network.requires_grad_(False)
        network.eval()
        if device is not None or dtype is not None:
            network.to(device=device, dtype=dtype)

        self.network = network
        self.set_training_mode()

        logger.info(
            f"Loaded AssistantAdapter ({mode}, invert={self.invert}, multiplier={effective_mult:g}, "
            f"modules={len(network.unet_loras)}) from {self.weights_path}"
            + (f" (info={info})" if info else "")
        )

    @property
    def enabled(self) -> bool:
        return bool(self.network.unet_loras and self.network.unet_loras[0].enabled)

    def set_training_mode(self) -> None:
        """Apply adapter visibility for the training step."""
        self.network.set_enabled(self.mode == "train_only")

    def set_sampling_mode(self) -> None:
        """Apply adapter visibility for preview / sample generation."""
        self.network.set_enabled(self.mode == "sample_only")

    @contextmanager
    def for_sampling(self) -> Iterator[None]:
        """Temporarily switch adapter visibility for sampling, then restore."""
        prev = self.enabled
        self.set_sampling_mode()
        try:
            yield
        finally:
            self.network.set_enabled(prev)

    def detach(self) -> None:
        """Restore original model forwards and detach the auxiliary adapter."""
        self.network.restore()
