"""Unified optimizer and learning-rate scheduler factory for ameCORE.

Supports the repository's full set of 15+ optimizers and schedulers:
- PyTorch built-ins (AdamW, Muon, SGDNesterov, arbitrary torch.optim.*)
- bitsandbytes 8-bit / paged optimizers (AdamW8bit, PagedAdamW8bit, Lion8bit, PagedLion8bit, ...)
- lion_pytorch.Lion, prodigyopt.Prodigy, prodigyplus.ProdigyPlusScheduleFree
- transformers.optimization.Adafactor (+ AdafactorSchedule)
- schedulefree.{AdamWScheduleFree, RAdamScheduleFree, SGDScheduleFree}
- pytorch_optimizer.{CAME, StableAdamW, ADOPT, Adan, MARS, LoRARite, SOAP, Lion}
- vendor.{automagic_optimizer.integration.Automagic{3,4,5}, emo_optimizer.emosens.EmoSens, lora_muon.LoRA_Muon}
- Native paired parameter grouping for LoRA-Muon and LoRA-RITE
- Automagic fused conflict validation via ``backend/training/config/optimizer_contracts.py``
- Full LR schedulers including ``warmup_stable_decay``, ``rex`` (RexLR), ``cosine_with_min_lr``,
  ``piecewise_constant``, ``inverse_sqrt``, and internal-scheduler detection
"""
from __future__ import annotations

import importlib
import inspect
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from torch.optim import Optimizer

from backend.training.config.optimizer_contracts import (
    ADAFACTOR_OPTIMIZER_TYPE,
    AUTOMAGIC_OPTIMIZERS,
    EMOSENS_OPTIMIZER_TYPE,
    LORA_MUON_OPTIMIZER_TYPE,
    LORARITE_OPTIMIZER_TYPE,
    PRODIGYPLUS_OPTIMIZER_TYPE,
    SCHEDULEFREE_OPTIMIZERS,
    apply_optimizer_arg_defaults,
    get_automagic_fused_conflicts,
)

logger = logging.getLogger(__name__)

PAIRED_OPTIMIZERS = frozenset({LORA_MUON_OPTIMIZER_TYPE, LORARITE_OPTIMIZER_TYPE})
INTERNAL_SCHEDULER_OPTIMIZERS = (
    AUTOMAGIC_OPTIMIZERS | SCHEDULEFREE_OPTIMIZERS | {EMOSENS_OPTIMIZER_TYPE}
)


@dataclass
class OptimizerBundle:
    """Bundled optimizer, scheduler, metadata strings, and train/eval hooks."""

    optimizer: Optimizer
    lr_scheduler: Any
    optimizer_name: str
    optimizer_args_str: str
    train_fn: Callable[[], None]
    eval_fn: Callable[[], None]
    lr_descriptions: list[str]
    uses_internal_scheduler: bool = False


class DummyScheduler:
    """No-op scheduler for ScheduleFree / Automagic / EmoSens optimizers."""

    def __init__(self, optimizer: Optimizer) -> None:
        self.optimizer = optimizer

    def step(self) -> None:
        pass

    def get_last_lr(self) -> list[float]:
        return [float(group.get("scheduled_lr", group["lr"])) for group in self.optimizer.param_groups]

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        del state_dict


class RexLR(torch.optim.lr_scheduler.LRScheduler):
    """Reflected Exponential (REX) LR scheduler (https://arxiv.org/abs/2107.04197)."""

    def __init__(
        self,
        optimizer: Optimizer,
        max_lr: float,
        min_lr: float = 0.0,
        num_steps: int = 0,
        num_warmup_steps: int = 0,
        rex_alpha: float = 0.1,
        rex_beta: float = 0.9,
        last_epoch: int = -1,
    ) -> None:
        if min_lr > max_lr:
            raise ValueError(f"min_lr ({min_lr}) must be <= max_lr ({max_lr})")
        if num_warmup_steps > num_steps:
            raise ValueError(f"num_warmup_steps ({num_warmup_steps}) must be <= num_steps ({num_steps})")
        self.min_lr = float(min_lr)
        self.max_lr = float(max_lr)
        self.num_steps = int(num_steps)
        self.num_warmup_steps = int(num_warmup_steps)
        self.rex_alpha = float(rex_alpha)
        self.rex_beta = float(rex_beta)
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        if self.num_warmup_steps == 1 and self.last_epoch == 1:
            return [self.min_lr for _ in self.base_lrs]
        if self.num_warmup_steps > 1 and 1 <= self.last_epoch <= (self.num_warmup_steps - 1):
            ratio = (self.last_epoch - 1) / (self.num_warmup_steps - 1)
            return [self.min_lr + (self.max_lr - self.min_lr) * ratio for _ in self.base_lrs]

        step_after = self.last_epoch - self.num_warmup_steps
        remaining = self.num_steps - self.num_warmup_steps
        if step_after >= remaining or step_after == -1 or remaining <= 0:
            return [self.min_lr for _ in self.base_lrs]

        rex_z = (remaining - (step_after % remaining)) / remaining
        base_ratio = self.min_lr / self.max_lr if self.max_lr > 0 else 0.0
        rex_factor = base_ratio + (1.0 - base_ratio) * (rex_z / (self.rex_alpha + self.rex_beta * rex_z))
        return [base_lr * rex_factor for base_lr in self.base_lrs]


def is_paired_optimizer(optimizer_type: Optional[str]) -> bool:
    name = (optimizer_type or "").strip()
    lowered = name.lower()
    return (
        name in PAIRED_OPTIMIZERS
        or lowered.endswith("lora_muon")
        or lowered.endswith("loramuon")
        or lowered.endswith("lorarite")
    )


def is_schedulefree_optimizer(optimizer_or_type: Union[str, Optimizer, None]) -> bool:
    if isinstance(optimizer_or_type, str):
        name = optimizer_or_type.strip()
        return name in SCHEDULEFREE_OPTIMIZERS or name.lower().endswith("schedulefree")
    if optimizer_or_type is not None:
        cls_name = type(optimizer_or_type).__name__.lower()
        return cls_name.endswith("schedulefree") or (
            hasattr(optimizer_or_type, "train") and hasattr(optimizer_or_type, "eval") and "schedulefree" in type(optimizer_or_type).__module__.lower()
        )
    return False


def optimizer_uses_internal_scheduler(
    optimizer_type: str,
    optimizer_kwargs: Optional[dict[str, Any]] = None,
) -> bool:
    name = (optimizer_type or "").strip()
    if name in INTERNAL_SCHEDULER_OPTIMIZERS or is_schedulefree_optimizer(name):
        return True
    if name.lower() == ADAFACTOR_OPTIMIZER_TYPE.lower():
        return bool((optimizer_kwargs or {}).get("relative_step", False))
    return False


def get_optimizer_train_eval_fn(
    optimizer: Optimizer,
    optimizer_type: str,
) -> Tuple[Callable[[], None], Callable[[], None]]:
    """Return ``(train_fn, eval_fn)`` for ScheduleFree optimizers, or no-ops otherwise."""
    if is_schedulefree_optimizer(optimizer_type) or is_schedulefree_optimizer(optimizer):
        train_fn = getattr(optimizer, "train", None)
        eval_fn = getattr(optimizer, "eval", None)
        if callable(train_fn) and callable(eval_fn):
            return train_fn, eval_fn
    noop = lambda: None
    return noop, noop


def prepare_paired_lora_params(
    network: nn.Module,
    param_groups: Sequence[dict[str, Any]],
    lr_descriptions: Sequence[str],
    *,
    optimizer_type: str,
) -> Tuple[list[dict[str, Any]], list[str]]:
    """Build strictly alternating ``[down_0, up_0, down_1, up_1, ...]`` groups for LoRA-Muon / LoRA-RITE.

    Rejects incompatible network configurations (e.g. LoHa/LoKr, DoRA, use_scalar,
    or LoRA+ split-LR groups that would break factor pairing).
    """
    modules: list[nn.Module] = []
    if hasattr(network, "loras") and isinstance(network.loras, list):
        modules = list(network.loras)
    else:
        for mod in network.modules():
            if hasattr(mod, "lora_down") and hasattr(mod, "lora_up"):
                modules.append(mod)

    if not modules:
        raise ValueError(
            f"{optimizer_type} requires a LoRA / LoCon network with (lora_down, lora_up) pairs / "
            f"{optimizer_type} 仅支持包含 (lora_down, lora_up) 成对参数的 LoRA 或 LoCon 网络"
        )

    paired_ids: set[int] = set()
    ordered_pairs: list[tuple[nn.Parameter, nn.Parameter]] = []
    for mod in modules:
        down_mod = getattr(mod, "lora_down", None)
        up_mod = getattr(mod, "lora_up", None)
        if down_mod is None or up_mod is None:
            raise ValueError(
                f"{optimizer_type}: module {type(mod).__name__} lacks lora_down/lora_up (LoHa/LoKr unsupported) / "
                f"{optimizer_type} 不支持 LoHa/LoKr 等非双矩阵分解模块"
            )
        down_w = getattr(down_mod, "weight", None)
        up_w = getattr(up_mod, "weight", None)
        if not isinstance(down_w, nn.Parameter) or not isinstance(up_w, nn.Parameter):
            raise ValueError(f"{optimizer_type}: invalid LoRA factor parameters in {type(mod).__name__}")
        if down_w.requires_grad and up_w.requires_grad:
            if down_w.shape[0] != up_w.shape[1]:
                raise ValueError(
                    f"{optimizer_type}: rank mismatch down={tuple(down_w.shape)} vs up={tuple(up_w.shape)}"
                )
            ordered_pairs.append((down_w, up_w))
            paired_ids.add(id(down_w))
            paired_ids.add(id(up_w))

    # Map each parameter id back to its original group index to verify no split-LR / stray params exist.
    param_to_group: dict[int, int] = {}
    group_lrs: list[float] = []
    for g_idx, grp in enumerate(param_groups):
        group_lrs.append(float(grp.get("lr", 1e-4)))
        for p in grp["params"]:
            if not p.requires_grad:
                continue
            if id(p) not in paired_ids:
                raise ValueError(
                    f"{optimizer_type}: found unpaired trainable parameter (shape={tuple(p.shape)}); "
                    "disable use_scalar / dora_wd / norm training / "
                    f"{optimizer_type} 检测到不成对的可训练参数，请关闭 use_scalar / DoRA / norm 训练"
                )
            param_to_group[id(p)] = g_idx

    grouped_pairs: dict[int, list[nn.Parameter]] = {}
    for down_w, up_w in ordered_pairs:
        g_down = param_to_group.get(id(down_w))
        g_up = param_to_group.get(id(up_w))
        if g_down is None or g_up is None:
            continue
        if g_down != g_up:
            raise ValueError(
                f"{optimizer_type}: lora_down and lora_up are in different LR groups (disable LoRA+) / "
                f"{optimizer_type} 不支持将 lora_down 与 lora_up 拆到不同学习率组（请关闭 LoRA+）"
            )
        grouped_pairs.setdefault(g_down, []).extend((down_w, up_w))

    new_groups: list[dict[str, Any]] = []
    new_descs: list[str] = []
    for g_idx in sorted(grouped_pairs.keys()):
        base_grp = {k: v for k, v in param_groups[g_idx].items() if k != "params"}
        base_grp["params"] = grouped_pairs[g_idx]
        new_groups.append(base_grp)
        desc = lr_descriptions[g_idx] if g_idx < len(lr_descriptions) else f"group{g_idx}"
        new_descs.append(desc)

    if not new_groups:
        raise ValueError(f"{optimizer_type}: no trainable LoRA parameter pairs found")
    return new_groups, new_descs


def _resolve_optimizer_class(optimizer_type: str) -> type:
    raw = (optimizer_type or "AdamW").strip()
    low = raw.lower()

    if low == "adamw":
        return torch.optim.AdamW
    if low == "sgdnesterov":
        return torch.optim.SGD
    if low == "muon":
        if hasattr(torch.optim, "Muon"):
            return torch.optim.Muon
        raise ImportError("torch.optim.Muon is unavailable in the current PyTorch build")
    if low == "lion":
        import lion_pytorch

        return lion_pytorch.Lion
    if low in ("adamw8bit", "pagedadamw8bit", "pagedadamw", "pagedadamw32bit", "lion8bit", "pagedlion8bit", "sgdnesterov8bit"):
        import bitsandbytes as bnb

        mapping = {
            "adamw8bit": "AdamW8bit",
            "pagedadamw8bit": "PagedAdamW8bit",
            "pagedadamw": "PagedAdamW",
            "pagedadamw32bit": "PagedAdamW32bit",
            "lion8bit": "Lion8bit",
            "pagedlion8bit": "PagedLion8bit",
            "sgdnesterov8bit": "SGD8bit",
        }
        return getattr(bnb.optim, mapping[low])
    if low == "prodigy":
        import prodigyopt

        return prodigyopt.Prodigy
    if low == "adafactor":
        import transformers

        return transformers.optimization.Adafactor
    if low in ("adamwschedulefree", "radamschedulefree", "sgdschedulefree"):
        import schedulefree as sf

        mapping = {
            "adamwschedulefree": "AdamWScheduleFree",
            "radamschedulefree": "RAdamScheduleFree",
            "sgdschedulefree": "SGDScheduleFree",
        }
        return getattr(sf, mapping[low])

    # Arbitrary dotted path (e.g. pytorch_optimizer.CAME, vendor.automagic_optimizer.integration.Automagic5, ...)
    if "." not in raw:
        return getattr(torch.optim, raw)
    mod_path, cls_name = raw.rsplit(".", 1)
    module = importlib.import_module(mod_path)
    return getattr(module, cls_name)


def _validate_and_normalize_kwargs(
    cfg: Any,
    optimizer_type: str,
    optimizer_kwargs: dict[str, Any],
    *,
    num_processes: int = 1,
) -> dict[str, Any]:
    kwargs = dict(optimizer_kwargs)
    apply_optimizer_arg_defaults(
        optimizer_type,
        kwargs,
        warmup_steps=float(getattr(cfg, "lr_warmup_steps", 0) or 0),
        parsed=optimizer_kwargs,
        strip_reserved=True,
    )

    if optimizer_type in AUTOMAGIC_OPTIMIZERS and kwargs.get("fused"):
        cfg_map = {
            "gradient_accumulation_steps": getattr(cfg, "gradient_accumulation_steps", 1),
            "max_grad_norm": getattr(cfg, "max_grad_norm", 1.0),
            "mixed_precision": getattr(cfg, "mixed_precision", "bf16"),
        }
        gpu_ids = list(range(num_processes)) if num_processes > 1 else None
        conflicts = get_automagic_fused_conflicts(cfg_map, gpu_ids=gpu_ids)
        if conflicts:
            raise ValueError(
                f"{optimizer_type} fused conflict / Automagic fused 参数冲突: " + "; ".join(conflicts)
            )
        kwargs["fused_guard"] = True

    if optimizer_type == PRODIGYPLUS_OPTIMIZER_TYPE and kwargs.get("fused_back_pass"):
        raise ValueError(
            "ProdigyPlus fused_back_pass is unsupported in ameCORE / ameCORE 不支持 ProdigyPlus fused_back_pass"
        )

    low = optimizer_type.lower()
    if low in ("sgdnesterov", "sgdnesterov8bit"):
        kwargs.setdefault("momentum", 0.9)
        kwargs.setdefault("nesterov", True)

    if low == ADAFACTOR_OPTIMIZER_TYPE.lower():
        if "relative_step" not in kwargs or kwargs.get("warmup_init", False):
            kwargs["relative_step"] = True

    return kwargs


def _resolve_step_count(value: Union[int, float, None], total_steps: int) -> int:
    if value is None:
        return 0
    if isinstance(value, float) and 0.0 < value < 1.0:
        return int(round(value * total_steps))
    return int(value)


def build_lr_scheduler(
    cfg: Any,
    optimizer: Optimizer,
    *,
    total_steps: Optional[int] = None,
    num_processes: int = 1,
    optimizer_type: Optional[str] = None,
    optimizer_kwargs: Optional[dict[str, Any]] = None,
) -> Any:
    """Build the configured LR scheduler (or ``DummyScheduler`` for internal-schedule optimizers)."""
    opt_type = (optimizer_type or getattr(cfg, "optimizer_type", "AdamW") or "AdamW").strip()
    opt_kwargs = optimizer_kwargs if optimizer_kwargs is not None else (
        cfg.parsed_optimizer_args() if hasattr(cfg, "parsed_optimizer_args") else {}
    )

    if is_schedulefree_optimizer(opt_type) or is_schedulefree_optimizer(optimizer) or opt_type in (
        AUTOMAGIC_OPTIMIZERS | {EMOSENS_OPTIMIZER_TYPE}
    ):
        return DummyScheduler(optimizer)

    raw_steps = total_steps if total_steps is not None else (getattr(cfg, "max_train_steps", None) or 1)
    num_training_steps = max(1, int(raw_steps) * max(1, int(num_processes)))
    num_warmup_steps = _resolve_step_count(getattr(cfg, "lr_warmup_steps", 0), num_training_steps)
    num_decay_steps = _resolve_step_count(getattr(cfg, "lr_decay_steps", 0), num_training_steps)
    num_stable_steps = max(0, num_training_steps - num_warmup_steps - num_decay_steps)

    lr_scheduler_kwargs = cfg.parsed_lr_scheduler_args() if hasattr(cfg, "parsed_lr_scheduler_args") else {}

    # Custom scheduler class via lr_scheduler_type
    custom_type = str(getattr(cfg, "lr_scheduler_type", "") or "").strip()
    if custom_type:
        if "." not in custom_type:
            sched_cls = getattr(torch.optim.lr_scheduler, custom_type)
        else:
            mod_path, cls_name = custom_type.rsplit(".", 1)
            sched_cls = getattr(importlib.import_module(mod_path), cls_name)
        try:
            params = inspect.signature(sched_cls).parameters
        except (TypeError, ValueError):
            params = {}
        accepted = {
            k
            for k, p in params.items()
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        auto_kwargs: dict[str, Any] = {}
        for k, v in (("num_training_steps", num_training_steps), ("num_warmup_steps", num_warmup_steps)):
            if k in accepted and k not in lr_scheduler_kwargs:
                auto_kwargs[k] = v
        return sched_cls(optimizer, **auto_kwargs, **lr_scheduler_kwargs)

    # AdaFactor relative_step mode uses AdafactorSchedule automatically
    if opt_type.lower() == ADAFACTOR_OPTIMIZER_TYPE.lower() and opt_kwargs.get("relative_step", False):
        import transformers

        init_lr = float(getattr(cfg, "learning_rate", 1e-3) or 1e-3)
        return transformers.optimization.AdafactorSchedule(optimizer, initial_lr=init_lr)

    name = str(getattr(cfg, "lr_scheduler", "constant") or "constant").strip().lower()
    if name.startswith("adafactor"):
        import transformers

        init_lr = float(name.split(":", 1)[1]) if ":" in name else float(getattr(cfg, "learning_rate", 1e-3) or 1e-3)
        return transformers.optimization.AdafactorSchedule(optimizer, initial_lr=init_lr)

    if name == "rex":
        base_lr = max((float(g.get("lr", 0.0)) for g in optimizer.param_groups), default=float(getattr(cfg, "learning_rate", 1e-4)))
        min_lr_ratio = getattr(cfg, "lr_scheduler_min_lr_ratio", None)
        min_lr = float(lr_scheduler_kwargs.pop("min_lr", base_lr * float(min_lr_ratio or 0.0)))
        return RexLR(
            optimizer,
            max_lr=base_lr,
            min_lr=min_lr,
            num_steps=num_training_steps,
            num_warmup_steps=num_warmup_steps,
            rex_alpha=float(lr_scheduler_kwargs.pop("rex_alpha", 0.1)),
            rex_beta=float(lr_scheduler_kwargs.pop("rex_beta", 0.9)),
            **lr_scheduler_kwargs,
        )

    if name == "piecewise_constant":
        from diffusers.optimization import (
            SchedulerType as DiffusersSchedulerType,
            TYPE_TO_SCHEDULER_FUNCTION as DIFFUSERS_SCHEDULERS,
        )

        sched_fn = DIFFUSERS_SCHEDULERS[DiffusersSchedulerType.PIECEWISE_CONSTANT]
        return sched_fn(optimizer, **lr_scheduler_kwargs)

    from transformers.optimization import (
        SchedulerType as HF_SchedulerType,
        TYPE_TO_SCHEDULER_FUNCTION as HF_SCHEDULERS,
    )

    hf_type = HF_SchedulerType(name)
    sched_fn = HF_SCHEDULERS[hf_type]

    if hf_type == HF_SchedulerType.CONSTANT:
        return sched_fn(optimizer, **lr_scheduler_kwargs)
    if hf_type == HF_SchedulerType.CONSTANT_WITH_WARMUP:
        return sched_fn(optimizer, num_warmup_steps=num_warmup_steps, **lr_scheduler_kwargs)
    if hf_type == HF_SchedulerType.INVERSE_SQRT:
        timescale = int(getattr(cfg, "lr_scheduler_timescale", 100) or 100)
        return sched_fn(optimizer, num_warmup_steps=num_warmup_steps, timescale=timescale, **lr_scheduler_kwargs)
    if hf_type in (HF_SchedulerType.LINEAR, HF_SchedulerType.COSINE):
        return sched_fn(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
            **lr_scheduler_kwargs,
        )
    if hf_type == HF_SchedulerType.COSINE_WITH_RESTARTS:
        num_cycles = int(getattr(cfg, "lr_scheduler_num_cycles", 1) or 1)
        return sched_fn(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
            num_cycles=num_cycles,
            **lr_scheduler_kwargs,
        )
    if hf_type == HF_SchedulerType.POLYNOMIAL:
        power = float(getattr(cfg, "lr_scheduler_power", 1.0) or 1.0)
        return sched_fn(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
            power=power,
            **lr_scheduler_kwargs,
        )
    if hf_type == HF_SchedulerType.COSINE_WITH_MIN_LR:
        num_cycles = float(getattr(cfg, "lr_scheduler_num_cycles", 1) or 1) / 2.0
        min_lr_ratio = getattr(cfg, "lr_scheduler_min_lr_ratio", None)
        return sched_fn(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
            num_cycles=num_cycles,
            min_lr_rate=float(min_lr_ratio) if min_lr_ratio is not None else 0.0,
            **lr_scheduler_kwargs,
        )
    if hf_type == HF_SchedulerType.WARMUP_STABLE_DECAY:
        num_cycles = float(getattr(cfg, "lr_scheduler_num_cycles", 1) or 1) / 2.0
        min_lr_ratio = getattr(cfg, "lr_scheduler_min_lr_ratio", None)
        return sched_fn(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_stable_steps=num_stable_steps,
            num_decay_steps=num_decay_steps,
            num_cycles=num_cycles,
            min_lr_ratio=float(min_lr_ratio) if min_lr_ratio is not None else 0.0,
            **lr_scheduler_kwargs,
        )

    return sched_fn(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        **lr_scheduler_kwargs,
    )


def build_optimizer_and_scheduler(
    cfg: Any,
    network: nn.Module,
    *,
    total_steps: Optional[int] = None,
    num_processes: int = 1,
) -> OptimizerBundle:
    """Create optimizer (with paired LoRA grouping when required) and LR scheduler."""
    optimizer_type = str(getattr(cfg, "optimizer_type", "AdamW") or "AdamW").strip()
    raw_kwargs = cfg.parsed_optimizer_args() if hasattr(cfg, "parsed_optimizer_args") else {}
    optimizer_kwargs = _validate_and_normalize_kwargs(
        cfg, optimizer_type, raw_kwargs, num_processes=num_processes
    )

    unet_lr = cfg.effective_unet_lr() if hasattr(cfg, "effective_unet_lr") else float(getattr(cfg, "learning_rate", 1e-4))
    te_lr = (
        cfg.effective_text_encoder_lr()
        if hasattr(cfg, "effective_text_encoder_lr")
        else float(getattr(cfg, "learning_rate", 1e-4))
    )
    base_lr = float(getattr(cfg, "learning_rate", unet_lr))

    prep_result = network.prepare_optimizer_params(
        text_encoder_lr=te_lr,
        unet_lr=unet_lr,
        learning_rate=base_lr,
    )
    if isinstance(prep_result, tuple):
        param_groups, lr_descriptions = prep_result
    else:
        param_groups = list(prep_result)
        lr_descriptions = [f"group{i}" for i in range(len(param_groups))]

    # Normalize generator/values iterables inside param groups to concrete lists.
    normalized_groups: list[dict[str, Any]] = []
    for grp in param_groups:
        if isinstance(grp, dict):
            normalized_groups.append({**grp, "params": list(grp["params"])})
        else:
            normalized_groups.append({"params": [grp], "lr": base_lr})

    if is_paired_optimizer(optimizer_type):
        normalized_groups, lr_descriptions = prepare_paired_lora_params(
            network, normalized_groups, lr_descriptions, optimizer_type=optimizer_type
        )

    # AdaFactor relative_step mode requires lr=None on both constructor and groups.
    opt_lr: Optional[float] = base_lr
    if optimizer_type.lower() == ADAFACTOR_OPTIMIZER_TYPE.lower() and optimizer_kwargs.get("relative_step", False):
        opt_lr = None
        for grp in normalized_groups:
            grp.pop("lr", None)

    optimizer_cls = _resolve_optimizer_class(optimizer_type)
    logger.info(f"Using optimizer {optimizer_cls.__module__}.{optimizer_cls.__name__} | {optimizer_kwargs}")
    optimizer = optimizer_cls(normalized_groups, lr=opt_lr, **optimizer_kwargs)

    train_fn, eval_fn = get_optimizer_train_eval_fn(optimizer, optimizer_type)
    if hasattr(optimizer, "train") and callable(optimizer.train):
        optimizer.train()

    lr_scheduler = build_lr_scheduler(
        cfg,
        optimizer,
        total_steps=total_steps,
        num_processes=num_processes,
        optimizer_type=optimizer_type,
        optimizer_kwargs=optimizer_kwargs,
    )

    optimizer_name = f"{optimizer_cls.__module__}.{optimizer_cls.__name__}"
    visible_kwargs = {k: v for k, v in optimizer_kwargs.items() if k != "fused_guard"}
    optimizer_args_str = ", ".join(f"{k}={v}" for k, v in visible_kwargs.items())

    return OptimizerBundle(
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        optimizer_name=optimizer_name,
        optimizer_args_str=optimizer_args_str,
        train_fn=train_fn,
        eval_fn=eval_fn,
        lr_descriptions=list(lr_descriptions),
        uses_internal_scheduler=isinstance(lr_scheduler, DummyScheduler),
    )
