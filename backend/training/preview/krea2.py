"""Krea 2 preview adapter for ameCORE: live external LoRAs without mutating base weights."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import logging
from typing import Any

from .config import normalize_loras

logger = logging.getLogger(__name__)


def fused_targets(name: str) -> list[str]:
    """Krea 2 exposes separate attn.wq / wk / wv projections; no fused QKV splitting needed."""
    del name
    return []


@contextmanager
def activate_preview_loras(dit: Any, loras: list[dict[str, Any]] | None, device: Any):
    """Temporarily attach external preview LoRAs (e.g. Turbo LoRA) without mutating base weights."""
    rows = normalize_loras(loras or [], check_files=True)
    active_rows = [row for row in rows if row.get("multiplier", 0) != 0]
    if not active_rows:
        yield
        return

    import torch
    from .compat import PreviewCompatibilityError
    from .lora import LoRAManager, preserve_training_adapters

    compiled = any(hasattr(module, "_orig_mod") for module in dit.modules())
    stance = getattr(torch.compiler, "set_stance", None)
    if compiled and stance is None:
        raise PreviewCompatibilityError("Compiled preview requires torch.compiler.set_stance / 编译预览缺少兼容接口")

    manager = LoRAManager(active_rows, "krea2")
    prepared = manager.prepare(dit)
    if not prepared:
        yield
        return

    logger.info("Krea 2 preview external LoRAs / Krea 2 预览外部 LoRA: %s", active_rows)
    with (
        stance("force_eager") if compiled else nullcontext(),
        torch.no_grad(),
        preserve_training_adapters((dit,)) as owners,
        manager.activate(prepared, torch.device(device), owners=owners),
    ):
        yield
