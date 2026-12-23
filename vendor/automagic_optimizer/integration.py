"""sd-scripts-compatible wrappers around the upstream Automagic optimizers."""
from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from typing import Any

import torch

from . import automagic5 as _automagic5
from .automagic3 import Automagic3 as _UpstreamAutomagic3
from .automagic4 import Automagic4 as _UpstreamAutomagic4

_logger = logging.getLogger(__name__)


def _is_rocm_torch() -> bool:
    return bool(
        getattr(torch.version, "hip", None)
        or "+rocm" in str(getattr(torch, "__version__", "")).lower()
    )


def _materialize_params(params: Iterable[Any]) -> list[Any]:
    materialized: list[Any] = []
    for item in params:
        if isinstance(item, dict):
            group = dict(item)
            group["params"] = list(group.get("params", []))
            materialized.append(group)
        else:
            materialized.append(item)
    return materialized


def _iter_params(params: list[Any]):
    for item in params:
        if isinstance(item, dict):
            yield from item.get("params", [])
        else:
            yield item


def _require_bool(name: str, key: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} {key} must be a boolean")
    return value


def _require_finite_float(name: str, key: str, value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} {key} must be numeric, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} {key} must be numeric, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} {key} must be finite, got {value!r}")
    return number


def _require_unit_decay(name: str, key: str, value: Any) -> float:
    number = _require_finite_float(name, key, value)
    if not 0.0 <= number < 1.0:
        raise ValueError(f"{name} {key} must be in [0, 1), got {number}")
    return number


def _require_int(
    name: str,
    key: str,
    value: Any,
    requirement: str,
    *,
    allowed: Iterable[int] | None = None,
    strict: bool = False,
) -> int:
    if strict:
        number = value if isinstance(value, int) and not isinstance(value, bool) else None
    else:
        number = None
        if not isinstance(value, bool) and not (isinstance(value, float) and not value.is_integer()):
            try:
                number = int(value)
            except (TypeError, ValueError):
                number = None
    if number is None or (allowed is not None and number not in allowed):
        raise ValueError(f"{name} {key} {requirement}")
    return number


class _AutomagicBaseCompatibility:
    """Validate shared execution constraints without changing the algorithm."""

    def __init__(
        self,
        params,
        *,
        lr: float,
        min_lr: float,
        max_lr: float,
        beta2: float,
        eps: float,
        weight_decay: float,
        fused: bool = False,
        fused_guard: bool = False,
        **kwargs,
    ):
        name = type(self).__name__
        fused = _require_bool(name, "fused", fused)
        if fused and fused_guard is not True:
            raise ValueError(
                f"{name} fused mode requires the project's validated fused_guard."
            )

        lr = _require_finite_float(name, "lr", lr)
        min_lr = _require_finite_float(name, "min_lr", min_lr)
        max_lr = _require_finite_float(name, "max_lr", max_lr)
        beta2 = _require_unit_decay(name, "beta2", beta2)
        eps = _require_finite_float(name, "eps", eps)
        weight_decay = _require_finite_float(name, "weight_decay", weight_decay)

        if min_lr <= 0.0 or max_lr <= 0.0 or lr <= 0.0:
            raise ValueError(f"{name} lr, min_lr, and max_lr must be positive")
        if not min_lr <= lr <= max_lr:
            raise ValueError(
                f"{name} requires min_lr <= lr <= max_lr, got {min_lr} <= {lr} <= {max_lr}"
            )
        if eps <= 0.0:
            raise ValueError(f"{name} eps must be positive")
        if weight_decay < 0.0:
            raise ValueError(
                f"{name} weight_decay must be non-negative, got {weight_decay}"
            )

        materialized = _materialize_params(params)
        low_precision = [
            str(param.dtype)
            for param in _iter_params(materialized)
            if getattr(param, "requires_grad", False) and param.dtype != torch.float32
        ]
        if low_precision:
            dtypes = ", ".join(sorted(set(low_precision)))
            raise ValueError(
                f"{name} requires FP32 trainable parameters in this project "
                f"(disable full_bf16/full_fp16); found {dtypes}."
            )

        for item in materialized:
            if not isinstance(item, dict) or "lr" not in item:
                continue
            group_lr = _require_finite_float(name, "parameter-group lr", item["lr"])
            if not min_lr <= group_lr <= max_lr:
                raise ValueError(
                    f"{name} parameter-group lr must be within "
                    f"[{min_lr}, {max_lr}], got {group_lr}"
                )

        super().__init__(
            materialized,
            lr=lr,
            min_lr=min_lr,
            max_lr=max_lr,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            fused=fused,
            **kwargs,
        )


class _AutomagicV3V4Compatibility(_AutomagicBaseCompatibility):
    """Shared v3/v4 trust-region and polarity-window constraints."""

    def __init__(
        self,
        params,
        lr: float = 2e-5,
        min_lr: float = 1e-8,
        max_lr: float = 1e-4,
        beta2: float = 0.999,
        eps: float = 1e-30,
        clip_threshold: float = 1.0,
        weight_decay: float = 0.0,
        polarity_history: int = 8,
        fused: bool = False,
        fused_guard: bool = False,
        **kwargs,
    ):
        name = type(self).__name__
        clip_threshold = _require_finite_float(name, "clip_threshold", clip_threshold)
        if clip_threshold <= 0.0:
            raise ValueError(f"{name} clip_threshold must be positive")
        polarity_history = _require_int(
            name,
            "polarity_history",
            polarity_history,
            "must be an integer from 2 to 64",
            allowed=range(2, 65),
        )
        super().__init__(
            params,
            lr=lr,
            min_lr=min_lr,
            max_lr=max_lr,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            fused=fused,
            fused_guard=fused_guard,
            clip_threshold=clip_threshold,
            polarity_history=polarity_history,
            **kwargs,
        )


class Automagic3(_AutomagicV3V4Compatibility, _UpstreamAutomagic3):
    """Automagic3 with the project's execution constraints."""


class Automagic4(_AutomagicV3V4Compatibility, _UpstreamAutomagic4):
    """Automagic4 with the same constraints and validated sensitivity controls."""

    def __init__(
        self,
        params,
        *args,
        sensitivity_quantile: float = 0.9,
        step_target: float = 0.1,
        **kwargs,
    ):
        name = type(self).__name__
        sensitivity_quantile = _require_finite_float(
            name, "sensitivity_quantile", sensitivity_quantile
        )
        step_target = _require_finite_float(name, "step_target", step_target)
        if not 0.0 < sensitivity_quantile <= 1.0:
            raise ValueError(f"{name} sensitivity_quantile must be in (0, 1]")
        if not 0.0 < step_target < 2.0:
            raise ValueError(f"{name} step_target must be in (0, 2)")
        super().__init__(
            params,
            *args,
            sensitivity_quantile=sensitivity_quantile,
            step_target=step_target,
            **kwargs,
        )


class Automagic5(_AutomagicBaseCompatibility, _automagic5.Automagic5):
    """Automagic5 with the project's execution constraints."""

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        min_lr: float = 1e-8,
        max_lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.99,
        eps: float = 1e-30,
        weight_decay: float = 0.0,
        move_decay: float = 63.0 / 64.0,
        snr_decay: float = 7.0 / 8.0,
        lr_rate: float = 1.0 / 32.0,
        dir_decay: float = 0.9,
        kahan: bool = True,
        kahan_bits: int = 8,
        auto_pools: bool = False,
        fused: bool = False,
        use_triton: bool = False,
        fused_guard: bool = False,
    ):
        name = type(self).__name__
        beta1 = _require_unit_decay(name, "beta1", beta1)
        move_decay = _require_unit_decay(name, "move_decay", move_decay)
        snr_decay = _require_unit_decay(name, "snr_decay", snr_decay)
        lr_rate = _require_finite_float(name, "lr_rate", lr_rate)
        if lr_rate <= 0.0:
            raise ValueError(f"{name} lr_rate must be positive, got {lr_rate}")
        dir_decay = _require_unit_decay(name, "dir_decay", dir_decay)
        kahan = _require_bool(name, "kahan", kahan)
        kahan_bits = _require_int(
            name,
            "kahan_bits",
            kahan_bits,
            "must be 0, 4, 8, or 16",
            allowed=(0, 4, 8, 16),
            strict=True,
        )
        auto_pools = _require_bool(name, "auto_pools", auto_pools)
        use_triton = _require_bool(name, "use_triton", use_triton)
        if use_triton:
            if _is_rocm_torch():
                _logger.warning(
                    "Automagic5 use_triton is disabled on AMD ROCm; falling back to PyTorch."
                )
                use_triton = False
            elif not _automagic5._HAS_TRITON:
                _logger.warning(
                    "Automagic5 use_triton requested, but Triton is not available; falling back to PyTorch."
                )
                use_triton = False
        super().__init__(
            params,
            lr=lr,
            min_lr=min_lr,
            max_lr=max_lr,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            fused=fused,
            fused_guard=fused_guard,
            beta1=beta1,
            move_decay=move_decay,
            snr_decay=snr_decay,
            lr_rate=lr_rate,
            dir_decay=dir_decay,
            kahan=kahan,
            kahan_bits=kahan_bits,
            auto_pools=auto_pools,
            use_triton=use_triton,
        )
