"""Optimizer parameter and execution contracts used by the product layer."""
from __future__ import annotations

import ast
import math
from dataclasses import dataclass, field
from typing import Any, Mapping

from backend.log import log


AUTOMAGIC_OPTIMIZER_TYPE = "vendor.automagic_optimizer.integration.Automagic3"
AUTOMAGIC4_OPTIMIZER_TYPE = "vendor.automagic_optimizer.integration.Automagic4"
AUTOMAGIC5_OPTIMIZER_TYPE = "vendor.automagic_optimizer.integration.Automagic5"
AUTOMAGIC_V34_OPTIMIZERS = frozenset({AUTOMAGIC_OPTIMIZER_TYPE, AUTOMAGIC4_OPTIMIZER_TYPE})
AUTOMAGIC_OPTIMIZERS = AUTOMAGIC_V34_OPTIMIZERS | {AUTOMAGIC5_OPTIMIZER_TYPE}
AUTOMAGIC_START_LR_DEFAULT_TEXT = "1e-4"
AUTOMAGIC_MAX_LR_DEFAULT_TEXT = "1e-3"
AUTOMAGIC_START_LR_DEFAULT = float(AUTOMAGIC_START_LR_DEFAULT_TEXT)
AUTOMAGIC_MAX_LR_DEFAULT = float(AUTOMAGIC_MAX_LR_DEFAULT_TEXT)
AUTOMAGIC_BETA2_DEFAULT = 0.99
AUTOMAGIC5_BETA1_DEFAULT = 0.9
AUTOMAGIC5_MOVE_DECAY_DEFAULT = 0.984375  # 63 / 64
AUTOMAGIC5_SNR_DECAY_DEFAULT = 0.875      # 7 / 8
AUTOMAGIC5_LR_RATE_DEFAULT = 0.03125      # 1 / 32
AUTOMAGIC5_DIR_DECAY_DEFAULT = 0.9
# Automagic 全系列共有的 UI 顶层字段 → optimizer_args 键的映射。
AUTOMAGIC_MERGED_ARG_MAP: dict[str, str] = {
    "automagic_min_lr": "min_lr",
    "automagic_max_lr": "max_lr",
    "automagic_beta2": "beta2",
    "automagic_fused": "fused",
}
AUTOMAGIC_V34_MERGED_ARG_MAP: dict[str, str] = {
    "automagic_clip_threshold": "clip_threshold",
    "automagic_polarity_history": "polarity_history",
}
AUTOMAGIC4_MERGED_ARG_MAP: dict[str, str] = {
    "automagic_sensitivity_quantile": "sensitivity_quantile",
    "automagic_step_target": "step_target",
}
AUTOMAGIC5_MERGED_ARG_MAP: dict[str, str] = {
    "automagic_beta1": "beta1",
    "automagic_move_decay": "move_decay",
    "automagic_snr_decay": "snr_decay",
    "automagic_lr_rate": "lr_rate",
    "automagic_dir_decay": "dir_decay",
    "automagic_auto_pools": "auto_pools",
    "automagic_use_triton": "use_triton",
}
EMOSENS_OPTIMIZER_TYPE = "vendor.emo_optimizer.emosens.EmoSens"
PRODIGY_OPTIMIZER_TYPE = "Prodigy"
PRODIGYPLUS_OPTIMIZER_TYPE = "prodigyplus.ProdigyPlusScheduleFree"
ADAFACTOR_OPTIMIZER_TYPE = "AdaFactor"
CAME_OPTIMIZER_TYPE = "pytorch_optimizer.CAME"
STABLE_ADAMW_OPTIMIZER_TYPE = "pytorch_optimizer.StableAdamW"
ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE = "AdamWScheduleFree"
MUON_OPTIMIZER_TYPE = "Muon"
LORA_MUON_OPTIMIZER_TYPE = "vendor.lora_muon.LoRA_Muon"
LORA_MUON_FORM_ARGUMENTS = (
    "momentum",
    "ns_steps",
    "inv_sqrt_steps",
    "msign_eps",
    "inv_sqrt_eps",
    "inv_sqrt_gamma",
    "gauge_rebalance",
    "gauge_rebalance_alpha",
    "gauge_rebalance_interval",
    "gauge_power_steps",
)
LORA_MUON_LEGACY_FIELD_ALIASES = {
    f"lora_muon_{key}": key for key in LORA_MUON_FORM_ARGUMENTS
}
ADAN_OPTIMIZER_TYPE = "pytorch_optimizer.Adan"
ADOPT_OPTIMIZER_TYPE = "pytorch_optimizer.ADOPT"
MARS_OPTIMIZER_TYPE = "pytorch_optimizer.MARS"
RADAM_SCHEDULEFREE_OPTIMIZER_TYPE = "RAdamScheduleFree"
LORARITE_OPTIMIZER_TYPE = "pytorch_optimizer.LoRARite"
SOAP_OPTIMIZER_TYPE = "pytorch_optimizer.SOAP"
PYTORCH_LION_OPTIMIZER_TYPE = "pytorch_optimizer.Lion"
SCHEDULEFREE_WARMUP_DEFAULT = 50
INVERSE_SQRT_TIMESCALE_DEFAULT = 100
SOAP_MAX_PRECONDITION_DIM_DEFAULT = 256
FOREACH_OPTIMIZERS = frozenset({
    "AdamW",
    STABLE_ADAMW_OPTIMIZER_TYPE,
    CAME_OPTIMIZER_TYPE,
    ADOPT_OPTIMIZER_TYPE,
    ADAN_OPTIMIZER_TYPE,
    MARS_OPTIMIZER_TYPE,
    ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE,
    RADAM_SCHEDULEFREE_OPTIMIZER_TYPE,
    PYTORCH_LION_OPTIMIZER_TYPE,
})
FOREACH_FORM_VALUES = {"auto": None, "true": True, "false": False}

PRODIGY_OPTIMIZERS = frozenset(
    {PRODIGY_OPTIMIZER_TYPE, PRODIGYPLUS_OPTIMIZER_TYPE}
)
SCHEDULEFREE_OPTIMIZERS = frozenset(
    {
        ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE,
        RADAM_SCHEDULEFREE_OPTIMIZER_TYPE,
        PRODIGYPLUS_OPTIMIZER_TYPE,
    }
)
INTERNAL_SCHEDULER_OPTIMIZERS = (
    AUTOMAGIC_OPTIMIZERS | SCHEDULEFREE_OPTIMIZERS | {EMOSENS_OPTIMIZER_TYPE}
)
SCHEDULEFREE_AUTO_FOREACH_OPTIMIZERS = frozenset(
    {
        ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE,
        RADAM_SCHEDULEFREE_OPTIMIZER_TYPE,
    }
)
# 项目默认与上游库构造默认不一致的优化器：当表单留空且自定义参数未指定时，后端显式写出项目默认值。
PROJECT_WEIGHT_DECAY_OVERRIDES: dict[str, float] = {
    MUON_OPTIMIZER_TYPE: 0.0,
    STABLE_ADAMW_OPTIMIZER_TYPE: 0.0,
    SOAP_OPTIMIZER_TYPE: 0.0,
    ADAN_OPTIMIZER_TYPE: 0.01,
}
PROJECT_BETAS_OVERRIDES: dict[str, tuple[float, float]] = {
    ADOPT_OPTIMIZER_TYPE: (0.9, 0.99),
    LORARITE_OPTIMIZER_TYPE: (0.9, 0.99),
    ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE: (0.9, 0.99),
    RADAM_SCHEDULEFREE_OPTIMIZER_TYPE: (0.9, 0.99),
}

# 项目起始学习率。all 适用于所有核心，sd-scripts 适用于 Anima / SDXL / MOSS，
# 具体模型优先；没有匹配规则时沿用表单基础值。字符串保留界面上的科学计数法。
BASE_LEARNING_RATE = "1e-4"
ANIMA_BASE_LEARNING_RATE = "2e-5"
PRODIGY_LR_FACTOR = "1.0"
EMOSENS_LEARNING_RATES = {
    "sd-scripts": "1.0",
    **dict.fromkeys(("anima-lora", "moss-image-lora", "krea2-lora"), "0.1"),
}
OPTIMIZER_LEARNING_RATES = {
    (PRODIGY_OPTIMIZER_TYPE, PRODIGYPLUS_OPTIMIZER_TYPE): {"all": PRODIGY_LR_FACTOR},
    ("AdamW", "AdamW8bit", "PagedAdamW8bit"): {"anima-lora": ANIMA_BASE_LEARNING_RATE},
    ("Lion", "Lion8bit", "PagedLion8bit"): {
        "anima-lora": "5e-6", "sd-scripts": "2e-5", "krea2-lora": "2e-5",
    },
    (MUON_OPTIMIZER_TYPE,): {"anima-lora": ANIMA_BASE_LEARNING_RATE, "sd-scripts": BASE_LEARNING_RATE},
    # 短程训练对照中 Anima 对 LoRA-Muon 的步长更敏感。
    (LORA_MUON_OPTIMIZER_TYPE,): {"anima-lora": "0.02", "all": "0.1"},
    (AUTOMAGIC_OPTIMIZER_TYPE, AUTOMAGIC4_OPTIMIZER_TYPE, AUTOMAGIC5_OPTIMIZER_TYPE): {"all": AUTOMAGIC_START_LR_DEFAULT_TEXT},
    (CAME_OPTIMIZER_TYPE,): {
        "anima-lora": "1.5e-5", "sd-scripts": BASE_LEARNING_RATE, "krea2-lora": BASE_LEARNING_RATE,
    },
    (STABLE_ADAMW_OPTIMIZER_TYPE,): {"anima-lora": ANIMA_BASE_LEARNING_RATE, "sd-scripts": BASE_LEARNING_RATE},
    (ADOPT_OPTIMIZER_TYPE,): {"anima-lora": ANIMA_BASE_LEARNING_RATE, "sd-scripts": BASE_LEARNING_RATE},
    (ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE, RADAM_SCHEDULEFREE_OPTIMIZER_TYPE): {
        "anima-lora": BASE_LEARNING_RATE, "sd-scripts": "3e-4", "krea2-lora": "3e-4",
    },
    (ADAFACTOR_OPTIMIZER_TYPE,): {"anima-lora": ANIMA_BASE_LEARNING_RATE},  # 手动学习率模式
    (EMOSENS_OPTIMIZER_TYPE,): EMOSENS_LEARNING_RATES,
    (ADAN_OPTIMIZER_TYPE,): {"anima-lora": "1e-5", "sd-scripts": "5e-5", "krea2-lora": "5e-5"},
    (MARS_OPTIMIZER_TYPE,): {"anima-lora": ANIMA_BASE_LEARNING_RATE, "sd-scripts": BASE_LEARNING_RATE},
    (LORARITE_OPTIMIZER_TYPE,): dict.fromkeys(("anima-lora", "krea2-lora"), BASE_LEARNING_RATE),
    (SOAP_OPTIMIZER_TYPE,): {"anima-lora": ANIMA_BASE_LEARNING_RATE, "sd-scripts": BASE_LEARNING_RATE},
}


def emosens_learning_rate(profile: str) -> float:
    return float(EMOSENS_LEARNING_RATES.get(profile, EMOSENS_LEARNING_RATES["sd-scripts"]))


_EMPTY_STRINGS = {"", "undefined", "null", "nan"}


# Native defaults control the precedence of advanced arguments over unchanged
# form fields. Product recommendations remain in optimizer_metadata; frontend
# previews receive this contract through the generated field registry.
OPTIMIZER_ARGUMENT_DEFAULTS: dict[str, dict[str, Any]] = {
    "automagic_min_lr": {"vendor.automagic_optimizer.integration.Automagic3": 1e-8},
    "automagic_max_lr": {AUTOMAGIC_OPTIMIZER_TYPE: AUTOMAGIC_MAX_LR_DEFAULT},
    "automagic_beta2": {AUTOMAGIC_OPTIMIZER_TYPE: AUTOMAGIC_BETA2_DEFAULT},
    "automagic_clip_threshold": {"vendor.automagic_optimizer.integration.Automagic3": 1},
    "automagic_polarity_history": {"vendor.automagic_optimizer.integration.Automagic3": 8},
    "automagic_fused": {"vendor.automagic_optimizer.integration.Automagic3": False},
    "automagic_sensitivity_quantile": {AUTOMAGIC4_OPTIMIZER_TYPE: 0.9},
    "automagic_step_target": {AUTOMAGIC4_OPTIMIZER_TYPE: 0.1},
    "automagic_beta1": {AUTOMAGIC5_OPTIMIZER_TYPE: AUTOMAGIC5_BETA1_DEFAULT},
    "automagic_move_decay": {AUTOMAGIC5_OPTIMIZER_TYPE: AUTOMAGIC5_MOVE_DECAY_DEFAULT},
    "automagic_snr_decay": {AUTOMAGIC5_OPTIMIZER_TYPE: AUTOMAGIC5_SNR_DECAY_DEFAULT},
    "automagic_lr_rate": {AUTOMAGIC5_OPTIMIZER_TYPE: AUTOMAGIC5_LR_RATE_DEFAULT},
    "automagic_dir_decay": {AUTOMAGIC5_OPTIMIZER_TYPE: AUTOMAGIC5_DIR_DECAY_DEFAULT},
    "automagic_auto_pools": {AUTOMAGIC5_OPTIMIZER_TYPE: False},
    "automagic_use_triton": {AUTOMAGIC5_OPTIMIZER_TYPE: False},
    "betas": {"AdamW": (0.9, 0.999), "AdamW8bit": (0.9, 0.999), "PagedAdamW8bit": (0.9, 0.999), "pytorch_optimizer.StableAdamW": (0.9, 0.99), "pytorch_optimizer.ADOPT": (0.9, 0.99), "Lion": (0.9, 0.99), "Lion8bit": (0.9, 0.99), "PagedLion8bit": (0.9, 0.99), "pytorch_optimizer.CAME": (0.9, 0.999, 0.9999), "vendor.emo_optimizer.emosens.EmoSens": (0.9, 0.995), "AdamWScheduleFree": (0.9, 0.99), "RAdamScheduleFree": (0.9, 0.99), "Prodigy": (0.9, 0.99), "prodigyplus.ProdigyPlusScheduleFree": (0.9, 0.99), "pytorch_optimizer.Adan": (0.98, 0.92, 0.99), "pytorch_optimizer.MARS": (0.95, 0.99), "pytorch_optimizer.LoRARite": (0.9, 0.99), "pytorch_optimizer.SOAP": (0.95, 0.95)},
    "eps": {"AdamW": 1e-8, "AdamW8bit": 1e-8, "PagedAdamW8bit": 1e-8, "pytorch_optimizer.StableAdamW": 1e-8, "pytorch_optimizer.ADOPT": 1e-6, "vendor.emo_optimizer.emosens.EmoSens": 1e-8, "vendor.automagic_optimizer.integration.Automagic3": 1e-30, "AdamWScheduleFree": 1e-8, "RAdamScheduleFree": 1e-8, "Prodigy": 1e-8, "prodigyplus.ProdigyPlusScheduleFree": 1e-8, "Muon": 1e-7, "pytorch_optimizer.Adan": 1e-8, "pytorch_optimizer.MARS": 1e-8, "pytorch_optimizer.LoRARite": 0.000001, "pytorch_optimizer.SOAP": 1e-8},
    "weight_decay": {"AdamW": 0.01, "AdamW8bit": 0.01, "PagedAdamW8bit": 0.01, "pytorch_optimizer.StableAdamW": 0, "pytorch_optimizer.ADOPT": 0, "Lion": 0, "Lion8bit": 0, "PagedLion8bit": 0, "Prodigy": 0, "prodigyplus.ProdigyPlusScheduleFree": 0, "AdaFactor": 0, "pytorch_optimizer.CAME": 0, "AdamWScheduleFree": 0, "RAdamScheduleFree": 0, "vendor.automagic_optimizer.integration.Automagic3": 0, "vendor.emo_optimizer.emosens.EmoSens": 0.01, "Muon": 0, "vendor.lora_muon.LoRA_Muon": 0, "pytorch_optimizer.Adan": 0.01, "pytorch_optimizer.MARS": 0, "pytorch_optimizer.LoRARite": 0, "pytorch_optimizer.SOAP": 0},
    "adan_weight_decouple": {"pytorch_optimizer.Adan": True},
    "adopt_weight_decouple": {ADOPT_OPTIMIZER_TYPE: True},
    "adopt_cautious": {ADOPT_OPTIMIZER_TYPE: False},
    "mars_gamma": {MARS_OPTIMIZER_TYPE: 0.025},
    "mars_type": {MARS_OPTIMIZER_TYPE: "adamw"},
    "mars_cautious": {MARS_OPTIMIZER_TYPE: False},
    "mars_optimize_1d": {MARS_OPTIMIZER_TYPE: True},
    "radam_schedulefree_silent_sgd_phase": {RADAM_SCHEDULEFREE_OPTIMIZER_TYPE: True},
    "lorarite_clip_unmagnified_grad": {"pytorch_optimizer.LoRARite": 1},
    "muon_adjust_lr_fn": {"Muon": "match_rms_adamw"},
    "muon_momentum": {"Muon": 0.95},
    "muon_nesterov": {"Muon": True},
    "muon_ns_steps": {"Muon": 5},
    "muon_ns_coefficients": {"Muon": (3.4445, -4.775, 2.0315)},
    "momentum": {"vendor.lora_muon.LoRA_Muon": 0.9},
    "ns_steps": {"vendor.lora_muon.LoRA_Muon": 8},
    "inv_sqrt_steps": {"vendor.lora_muon.LoRA_Muon": 7},
    "msign_eps": {"vendor.lora_muon.LoRA_Muon": 1e-20},
    "inv_sqrt_eps": {"vendor.lora_muon.LoRA_Muon": 0.00001},
    "inv_sqrt_gamma": {"vendor.lora_muon.LoRA_Muon": 1.001},
    "gauge_rebalance": {"vendor.lora_muon.LoRA_Muon": False},
    "gauge_rebalance_alpha": {"vendor.lora_muon.LoRA_Muon": 1},
    "gauge_rebalance_interval": {"vendor.lora_muon.LoRA_Muon": 1},
    "gauge_power_steps": {"vendor.lora_muon.LoRA_Muon": 2},
    "stopcoef": {"vendor.emo_optimizer.emosens.EmoSens": 0.04},
    "notify": {"vendor.emo_optimizer.emosens.EmoSens": True},
    "use_shadow": {"vendor.emo_optimizer.emosens.EmoSens": False},
    "came_eps1": {"pytorch_optimizer.CAME": 1e-30},
    "came_eps2": {"pytorch_optimizer.CAME": 1e-16},
    "prodigy_d_coef": {"Prodigy": 1, "prodigyplus.ProdigyPlusScheduleFree": 1},
    "prodigy_d0": {"Prodigy": 0.000001, "prodigyplus.ProdigyPlusScheduleFree": 0.000001},
    "prodigy_safeguard_warmup": {"Prodigy": False},
    "prodigyplus_use_stableadamw": {"prodigyplus.ProdigyPlusScheduleFree": True},
    "d_limiter": {"prodigyplus.ProdigyPlusScheduleFree": True},
    "schedulefree_c": {"prodigyplus.ProdigyPlusScheduleFree": 0},
    "prodigy_steps": {"prodigyplus.ProdigyPlusScheduleFree": 0},
    "use_speed": {"prodigyplus.ProdigyPlusScheduleFree": False},
    "use_bias_correction": {"prodigyplus.ProdigyPlusScheduleFree": False},
    "use_cautious": {"prodigyplus.ProdigyPlusScheduleFree": False},
    "use_orthograd": {"prodigyplus.ProdigyPlusScheduleFree": False},
    "factored": {"prodigyplus.ProdigyPlusScheduleFree": True},
    "factored_fp32": {"prodigyplus.ProdigyPlusScheduleFree": True},
    "split_groups": {"prodigyplus.ProdigyPlusScheduleFree": True},
    "split_groups_mean": {"prodigyplus.ProdigyPlusScheduleFree": False},
    "weight_decay_by_lr": {"prodigyplus.ProdigyPlusScheduleFree": True},
    "schedulefree_warmup_steps": {"AdamWScheduleFree": SCHEDULEFREE_WARMUP_DEFAULT},
    "bnb_min_8bit_size": {"AdamW8bit": 4096, "PagedAdamW8bit": 4096, "Lion8bit": 4096, "PagedLion8bit": 4096},
    "stableadamw_kahan_sum": {"pytorch_optimizer.StableAdamW": True},
    "stableadamw_weight_decouple": {"pytorch_optimizer.StableAdamW": True},
    "adafactor_relative_step": {"AdaFactor": False},
    "adafactor_scale_parameter": {"AdaFactor": False},
    "adafactor_warmup_init": {"AdaFactor": False},
    "adafactor_clip_threshold": {"AdaFactor": 1},
    "adafactor_eps": {"AdaFactor": (1e-30, 0.001)},
    "came_weight_decouple": {"pytorch_optimizer.CAME": True},
    "came_fixed_decay": {"pytorch_optimizer.CAME": False},
    "came_clip_threshold": {"pytorch_optimizer.CAME": 1},
    "came_ams_bound": {"pytorch_optimizer.CAME": False},
    "max_precondition_dim": {SOAP_OPTIMIZER_TYPE: SOAP_MAX_PRECONDITION_DIM_DEFAULT},
    "precondition_frequency": {"pytorch_optimizer.SOAP": 10},
    "normalize_gradient": {"pytorch_optimizer.SOAP": False},
    "correct_bias": {"pytorch_optimizer.SOAP": True},
    "precondition_1d": {"pytorch_optimizer.SOAP": False},
    "foreach": {optimizer: None for optimizer in sorted(FOREACH_OPTIMIZERS)},
    "adamw_fused": {"AdamW": None},
}

for _key, _defaults in OPTIMIZER_ARGUMENT_DEFAULTS.items():
    if AUTOMAGIC_OPTIMIZER_TYPE in _defaults:
        _defaults[AUTOMAGIC4_OPTIMIZER_TYPE] = _defaults[AUTOMAGIC_OPTIMIZER_TYPE]
        if _key not in AUTOMAGIC_V34_MERGED_ARG_MAP:
            _defaults[AUTOMAGIC5_OPTIMIZER_TYPE] = _defaults[AUTOMAGIC_OPTIMIZER_TYPE]


def is_bitsandbytes_8bit_optimizer(value: object) -> bool:
    name = str(value or "").strip().lower()
    return name.startswith("bitsandbytes.") or name.rsplit(".", 1)[-1] in {
        "adamw8bit", "pagedadamw8bit", "lion8bit", "pagedlion8bit",
    }


def is_empty_optimizer_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in _EMPTY_STRINGS
    return isinstance(value, float) and math.isnan(value)


def parse_optimizer_args(config: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Parse the exact Python literals accepted by sd-scripts optimizer_args."""
    raw_args = config.get("optimizer_args")
    items: list[Any] = []
    errors: list[str] = []
    if raw_args is not None:
        if isinstance(raw_args, list):
            items.extend(raw_args)
        else:
            errors.append("optimizer_args: must be a list / 必须是列表")

    custom_args = config.get("optimizer_args_custom")
    if not is_empty_optimizer_value(custom_args):
        if isinstance(custom_args, str):
            items.extend(line.strip() for line in custom_args.splitlines() if line.strip())
        else:
            errors.append("optimizer_args_custom: must be text / 必须是文本")

    parsed: dict[str, Any] = {}
    for raw in items:
        if not isinstance(raw, str) or "=" not in raw:
            errors.append(f"optimizer_args: invalid item {raw!r} / 参数格式无效")
            continue
        key, literal = raw.split("=", 1)
        key = key.strip()
        if not key:
            errors.append(f"optimizer_args: invalid item {raw!r} / 参数名不能为空")
            continue
        try:
            parsed[key] = ast.literal_eval(literal.strip())
        except (SyntaxError, ValueError):
            errors.append(
                f"optimizer_args: {key} must use a Python literal / 必须使用 Python 字面量"
            )
    return parsed, errors


@dataclass(frozen=True)
class ArgumentSpec:
    kind: str = "number"
    minimum: float | None = None
    maximum: float | None = None
    minimum_inclusive: bool = True
    maximum_inclusive: bool = True
    allow_none: bool = False
    length: int | None = None
    item_minimum: float | None = None
    item_maximum: float | None = None
    item_maximum_inclusive: bool = False
    last_item_maximum_inclusive: bool | None = None
    choices: tuple[Any, ...] = ()


@dataclass(frozen=True)
class OptimizerContract:
    argument_specs: Mapping[str, ArgumentSpec] = field(default_factory=dict)
    scheduler_owner: str = "external"
    warmup_owner: str = "external"
    external_grad_clip: str = "allowed"
    learning_rate_minimum: float = 0.0
    learning_rate_minimum_inclusive: bool = False


def _number(
    minimum: float | None = None,
    maximum: float | None = None,
    *,
    minimum_inclusive: bool = True,
    maximum_inclusive: bool = True,
    allow_none: bool = False,
) -> ArgumentSpec:
    return ArgumentSpec(
        kind="number",
        minimum=minimum,
        maximum=maximum,
        minimum_inclusive=minimum_inclusive,
        maximum_inclusive=maximum_inclusive,
        allow_none=allow_none,
    )


def _integer(
    minimum: int | None = None,
    maximum: int | None = None,
    *,
    allow_none: bool = False,
) -> ArgumentSpec:
    return ArgumentSpec(
        kind="integer",
        minimum=minimum,
        maximum=maximum,
        allow_none=allow_none,
    )


def _boolean(*, allow_none: bool = False) -> ArgumentSpec:
    return ArgumentSpec(kind="boolean", allow_none=allow_none)


def _sequence(
    length: int,
    minimum: float,
    maximum: float,
    *,
    maximum_inclusive: bool = False,
    last_maximum_inclusive: bool | None = None,
) -> ArgumentSpec:
    return ArgumentSpec(
        kind="sequence",
        length=length,
        item_minimum=minimum,
        item_maximum=maximum,
        item_maximum_inclusive=maximum_inclusive,
        last_item_maximum_inclusive=last_maximum_inclusive,
    )


def _choice(*values: Any) -> ArgumentSpec:
    return ArgumentSpec(kind="choice", choices=tuple(values))


_NON_NEGATIVE = _number(0.0)
_POSITIVE = _number(0.0, minimum_inclusive=False)
_BETA = _number(0.0, 1.0, maximum_inclusive=False, allow_none=True)
_BETAS_2 = _sequence(2, 0.0, 1.0)

_TORCH_ADAMW_ARGS = {
    "betas": _BETAS_2,
    "eps": _NON_NEGATIVE,
    "weight_decay": _NON_NEGATIVE,
    "amsgrad": _boolean(),
    "maximize": _boolean(),
    "foreach": _boolean(allow_none=True),
    "capturable": _boolean(),
    "differentiable": _boolean(),
    "fused": _boolean(allow_none=True),
}

_BNB_ADAMW_ARGS = {
    "betas": _BETAS_2,
    "eps": _NON_NEGATIVE,
    "weight_decay": _NON_NEGATIVE,
    "amsgrad": _boolean(),
    # bitsandbytes keeps this compatibility argument in the 8-bit class
    # signatures, but explicitly rejects every value except 32.
    "optim_bits": _choice(32),
    "min_8bit_size": _integer(0),
    "block_wise": _boolean(),
}

_LION_ARGS = {
    "betas": _BETAS_2,
    "weight_decay": _NON_NEGATIVE,
    # sd-scripts 裸 Lion 使用 lion_pytorch.Lion（默认已按 p *= 1 - lr * wd 解耦）
    "use_triton": _boolean(),
    "decoupled_weight_decay": _boolean(),
}

_PYTORCH_LION_ARGS = {
    "betas": _BETAS_2,
    "weight_decay": _NON_NEGATIVE,
    # Krea 2 使用 pytorch_optimizer.Lion；weight_decouple 默认已为 True
    "weight_decouple": _boolean(),
    "fixed_decay": _boolean(),
    "foreach": _boolean(allow_none=True),
    "maximize": _boolean(),
}

_BNB_LION_ARGS = {
    "betas": _BETAS_2,
    "weight_decay": _NON_NEGATIVE,
    "min_8bit_size": _integer(0),
    "block_wise": _boolean(),
}

_PRODIGY_ARGS = {
    "betas": _BETAS_2,
    "beta3": _BETA,
    "eps": _POSITIVE,
    "weight_decay": _NON_NEGATIVE,
    "decouple": _boolean(),
    "use_bias_correction": _boolean(),
    "safeguard_warmup": _boolean(),
    "d0": _POSITIVE,
    "d_coef": _POSITIVE,
    "growth_rate": _POSITIVE,
    "fsdp_in_use": _boolean(),
    "slice_p": _integer(1),
}

_PRODIGYPLUS_ARGS = {
    "betas": _BETAS_2,
    "beta3": _BETA,
    "weight_decay": _NON_NEGATIVE,
    "weight_decay_by_lr": _boolean(),
    "use_bias_correction": _boolean(),
    "d0": _POSITIVE,
    "d_coef": _POSITIVE,
    "d_limiter": _boolean(),
    "prodigy_steps": _integer(0),
    "schedulefree_c": _NON_NEGATIVE,
    "use_speed": _boolean(),
    "eps": _number(0.0, minimum_inclusive=False, allow_none=True),
    "split_groups": _boolean(),
    "split_groups_mean": _boolean(),
    "factored": _boolean(),
    "factored_fp32": _boolean(),
    "use_schedulefree": _boolean(),
    "fused_back_pass": _boolean(),
    "use_stableadamw": _boolean(),
    "use_cautious": _boolean(),
    "use_grams": _boolean(),
    "use_adopt": _boolean(),
    "use_orthograd": _boolean(),
    "use_focus": _boolean(),
    "stochastic_rounding": _boolean(),
}

_ADAFACTOR_ARGS = {
    "eps": ArgumentSpec(
        kind="sequence",
        length=2,
        item_minimum=0.0,
        item_maximum=None,
        item_maximum_inclusive=True,
    ),
    "clip_threshold": _POSITIVE,
    "decay_rate": _number(),
    "beta1": _BETA,
    "weight_decay": _NON_NEGATIVE,
    "scale_parameter": _boolean(),
    "relative_step": _boolean(),
    "warmup_init": _boolean(),
}

_CAME_ARGS = {
    "betas": _sequence(
        3,
        0.0,
        1.0,
        last_maximum_inclusive=True,
    ),
    "weight_decay": _NON_NEGATIVE,
    "weight_decouple": _boolean(),
    "fixed_decay": _boolean(),
    "clip_threshold": _POSITIVE,
    "ams_bound": _boolean(),
    "eps1": _NON_NEGATIVE,
    "eps2": _NON_NEGATIVE,
    "foreach": _boolean(allow_none=True),
    "maximize": _boolean(),
}

_STABLE_ADAMW_ARGS = {
    "betas": _BETAS_2,
    "eps": _NON_NEGATIVE,
    "weight_decay": _NON_NEGATIVE,
    "weight_decouple": _boolean(),
    "kahan_sum": _boolean(),
    "foreach": _boolean(allow_none=True),
    "maximize": _boolean(),
}

_SCHEDULEFREE_ARGS = {
    "betas": _BETAS_2,
    "eps": _POSITIVE,
    "weight_decay": _NON_NEGATIVE,
    "warmup_steps": _integer(0),
    "r": _number(),
    "weight_lr_power": _NON_NEGATIVE,
    "foreach": _boolean(allow_none=True),
}

_RADAM_SCHEDULEFREE_ARGS = {
    "betas": _BETAS_2,
    "eps": _POSITIVE,
    "weight_decay": _NON_NEGATIVE,
    "r": _number(),
    "weight_lr_power": _NON_NEGATIVE,
    "foreach": _boolean(allow_none=True),
    "silent_sgd_phase": _boolean(),
}

_ADOPT_ARGS = {
    "betas": _BETAS_2,
    "eps": _NON_NEGATIVE,
    "weight_decay": _NON_NEGATIVE,
    "weight_decouple": _boolean(),
    "fixed_decay": _boolean(),
    "cautious": _boolean(),
    "stable_adamw": _boolean(),
    "foreach": _boolean(allow_none=True),
    "maximize": _boolean(),
}

_MARS_ARGS = {
    "betas": _BETAS_2,
    "gamma": _NON_NEGATIVE,
    "mars_type": _choice("adamw", "lion", "shampoo"),
    "optimize_1d": _boolean(),
    "lr_1d": _POSITIVE,
    "betas_1d": _BETAS_2,
    "weight_decay": _NON_NEGATIVE,
    "weight_decay_1d": _NON_NEGATIVE,
    "weight_decouple": _boolean(),
    "fixed_decay": _boolean(),
    "ams_bound": _boolean(),
    "cautious": _boolean(),
    "eps": _NON_NEGATIVE,
    "foreach": _boolean(allow_none=True),
    "maximize": _boolean(),
}

_EMOSENS_ARGS = {
    "betas": _BETAS_2,
    "eps": _POSITIVE,
    "weight_decay": _NON_NEGATIVE,
    "stopcoef": _NON_NEGATIVE,
    "use_shadow": _boolean(),
    "notify": _boolean(),
}

_MUON_ARGS = {
    "weight_decay": _NON_NEGATIVE,
    # PyTorch accepts >= 1, but its EMA then stops updating or reverses gradients.
    "momentum": _number(0.0, 1.0, maximum_inclusive=False),
    "nesterov": _boolean(),
    "ns_coefficients": ArgumentSpec(
        kind="sequence",
        length=3,
        item_minimum=None,
        item_maximum=None,
    ),
    "eps": _POSITIVE,
    "ns_steps": _integer(1),
    "adjust_lr_fn": _choice(None, "original", "match_rms_adamw"),
}

_LORA_MUON_ARGS = {
    "weight_decay": _NON_NEGATIVE,
    "momentum": _number(0.0, 1.0, maximum_inclusive=False),
    "ns_steps": _integer(1, 8),
    "inv_sqrt_steps": _integer(1, 7),
    "msign_eps": _NON_NEGATIVE,
    "inv_sqrt_eps": _NON_NEGATIVE,
    "inv_sqrt_gamma": _POSITIVE,
    "gauge_rebalance": _boolean(),
    "gauge_rebalance_alpha": _number(0.0, 1.0, minimum_inclusive=False),
    "gauge_rebalance_interval": _integer(1),
    "gauge_power_steps": _integer(1),
}

_BETAS_3 = _sequence(3, 0.0, 1.0)

_ADAN_ARGS = {
    "betas": _BETAS_3,
    "eps": _NON_NEGATIVE,
    "weight_decay": _NON_NEGATIVE,
    "weight_decouple": _boolean(),
    "max_grad_norm": _NON_NEGATIVE,
    "foreach": _boolean(allow_none=True),
    "maximize": _boolean(),
}

_LORARITE_ARGS = {
    "betas": _BETAS_2,
    # LoRA-RITE 的 eps 是根 ε（内部平方后使用），默认 1e-6，与 Adam 系语义不同
    "eps": _NON_NEGATIVE,
    "weight_decay": _NON_NEGATIVE,
    "clip_unmagnified_grad": _NON_NEGATIVE,
    "update_capping": _NON_NEGATIVE,
    "update_skipping": _NON_NEGATIVE,
    "relative_epsilon": _boolean(),
    "apply_escape": _boolean(),
    "lora_l_dim": _integer(),
    "lora_r_dim": _integer(),
    "maybe_inf_to_nan": _boolean(),
    "balance_param": _boolean(),
}

_SOAP_ARGS = {
    "betas": _BETAS_2,
    # shampoo_beta=None 时实现回退到 betas[1]，因此允许显式 None
    "shampoo_beta": _BETA,
    "weight_decay": _NON_NEGATIVE,
    "precondition_frequency": _integer(1),
    "max_precondition_dim": _integer(1),
    "merge_dims": _boolean(),
    "precondition_1d": _boolean(),
    "correct_bias": _boolean(),
    "normalize_gradient": _boolean(),
    "eps": _NON_NEGATIVE,
    "data_format": _choice("channels_first", "channels_last"),
    "maximize": _boolean(),
}


OPTIMIZER_CONTRACTS: dict[str, OptimizerContract] = {
    "AdamW": OptimizerContract(_TORCH_ADAMW_ARGS, learning_rate_minimum_inclusive=True),
    "AdamW8bit": OptimizerContract(_BNB_ADAMW_ARGS, learning_rate_minimum_inclusive=True),
    "PagedAdamW8bit": OptimizerContract(_BNB_ADAMW_ARGS, learning_rate_minimum_inclusive=True),
    MUON_OPTIMIZER_TYPE: OptimizerContract(
        _MUON_ARGS,
        learning_rate_minimum_inclusive=True,
    ),
    LORA_MUON_OPTIMIZER_TYPE: OptimizerContract(
        _LORA_MUON_ARGS,
        learning_rate_minimum_inclusive=True,
    ),
    "Lion": OptimizerContract(_LION_ARGS),
    PYTORCH_LION_OPTIMIZER_TYPE: OptimizerContract(_PYTORCH_LION_ARGS),
    "Lion8bit": OptimizerContract(_BNB_LION_ARGS),
    "PagedLion8bit": OptimizerContract(_BNB_LION_ARGS),
    PRODIGY_OPTIMIZER_TYPE: OptimizerContract(
        _PRODIGY_ARGS,
        external_grad_clip="advisory",
    ),
    PRODIGYPLUS_OPTIMIZER_TYPE: OptimizerContract(
        _PRODIGYPLUS_ARGS,
        scheduler_owner="optimizer",
        warmup_owner="none",
        external_grad_clip="conditional",
    ),
    ADAFACTOR_OPTIMIZER_TYPE: OptimizerContract(
        _ADAFACTOR_ARGS,
        scheduler_owner="sd_scripts",
        warmup_owner="conditional",
        external_grad_clip="forbidden",
    ),
    CAME_OPTIMIZER_TYPE: OptimizerContract(_CAME_ARGS),
    STABLE_ADAMW_OPTIMIZER_TYPE: OptimizerContract(_STABLE_ADAMW_ARGS),
    ADOPT_OPTIMIZER_TYPE: OptimizerContract(_ADOPT_ARGS),
    ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE: OptimizerContract(
        _SCHEDULEFREE_ARGS,
        scheduler_owner="optimizer",
        warmup_owner="optimizer",
    ),
    RADAM_SCHEDULEFREE_OPTIMIZER_TYPE: OptimizerContract(
        _RADAM_SCHEDULEFREE_ARGS,
        scheduler_owner="optimizer",
        warmup_owner="none",
    ),
    EMOSENS_OPTIMIZER_TYPE: OptimizerContract(
        _EMOSENS_ARGS,
        scheduler_owner="optimizer",
        warmup_owner="none",
    ),
    ADAN_OPTIMIZER_TYPE: OptimizerContract(_ADAN_ARGS),
    MARS_OPTIMIZER_TYPE: OptimizerContract(_MARS_ARGS),
    LORARITE_OPTIMIZER_TYPE: OptimizerContract(
        _LORARITE_ARGS,
        external_grad_clip="forbidden",
    ),
    SOAP_OPTIMIZER_TYPE: OptimizerContract(_SOAP_ARGS),
}


@dataclass(frozen=True)
class FormArgument:
    argument: str
    optimizers: frozenset[str]


_ADAM_OPTIMIZERS = frozenset(
    {
        "AdamW",
        "AdamW8bit",
        "PagedAdamW8bit",
        STABLE_ADAMW_OPTIMIZER_TYPE,
        ADOPT_OPTIMIZER_TYPE,
        MARS_OPTIMIZER_TYPE,
        ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE,
        RADAM_SCHEDULEFREE_OPTIMIZER_TYPE,
        PRODIGY_OPTIMIZER_TYPE,
        PRODIGYPLUS_OPTIMIZER_TYPE,
        EMOSENS_OPTIMIZER_TYPE,
    }
)
_BETAS_OPTIMIZERS = _ADAM_OPTIMIZERS | frozenset(
    {
        "Lion",
        PYTORCH_LION_OPTIMIZER_TYPE,
        "Lion8bit",
        "PagedLion8bit",
        CAME_OPTIMIZER_TYPE,
        ADAN_OPTIMIZER_TYPE,
        LORARITE_OPTIMIZER_TYPE,
        SOAP_OPTIMIZER_TYPE,
    }
)
_EPS_OPTIMIZERS = _ADAM_OPTIMIZERS | frozenset(
    {
        MUON_OPTIMIZER_TYPE,
        ADAN_OPTIMIZER_TYPE,
        LORARITE_OPTIMIZER_TYPE,
        SOAP_OPTIMIZER_TYPE,
    }
)

FORM_ARGUMENTS: dict[str, FormArgument] = {
    **{
        key: FormArgument(argument, AUTOMAGIC_OPTIMIZERS)
        for key, argument in AUTOMAGIC_MERGED_ARG_MAP.items()
    },
    **{
        key: FormArgument(argument, AUTOMAGIC_V34_OPTIMIZERS)
        for key, argument in AUTOMAGIC_V34_MERGED_ARG_MAP.items()
    },
    **{
        key: FormArgument(argument, frozenset({AUTOMAGIC4_OPTIMIZER_TYPE}))
        for key, argument in AUTOMAGIC4_MERGED_ARG_MAP.items()
    },
    **{
        key: FormArgument(argument, frozenset({AUTOMAGIC5_OPTIMIZER_TYPE}))
        for key, argument in AUTOMAGIC5_MERGED_ARG_MAP.items()
    },
    "weight_decay": FormArgument("weight_decay", frozenset(OPTIMIZER_CONTRACTS) | AUTOMAGIC_OPTIMIZERS),
    "betas": FormArgument("betas", _BETAS_OPTIMIZERS),
    "foreach": FormArgument("foreach", FOREACH_OPTIMIZERS),
    "adamw_fused": FormArgument("fused", frozenset({"AdamW"})),
    "eps": FormArgument("eps", _EPS_OPTIMIZERS | AUTOMAGIC_OPTIMIZERS),
    "muon_momentum": FormArgument("momentum", frozenset({MUON_OPTIMIZER_TYPE})),
    "muon_nesterov": FormArgument("nesterov", frozenset({MUON_OPTIMIZER_TYPE})),
    "muon_ns_steps": FormArgument("ns_steps", frozenset({MUON_OPTIMIZER_TYPE})),
    "muon_ns_coefficients": FormArgument(
        "ns_coefficients", frozenset({MUON_OPTIMIZER_TYPE})
    ),
    "muon_adjust_lr_fn": FormArgument(
        "adjust_lr_fn", frozenset({MUON_OPTIMIZER_TYPE})
    ),
    **{
        key: FormArgument(key, frozenset({LORA_MUON_OPTIMIZER_TYPE}))
        for key in LORA_MUON_FORM_ARGUMENTS
    },
    "bnb_min_8bit_size": FormArgument(
        "min_8bit_size",
        frozenset({"AdamW8bit", "PagedAdamW8bit", "Lion8bit", "PagedLion8bit"}),
    ),
    "stableadamw_kahan_sum": FormArgument(
        "kahan_sum", frozenset({STABLE_ADAMW_OPTIMIZER_TYPE})
    ),
    "stableadamw_weight_decouple": FormArgument(
        "weight_decouple", frozenset({STABLE_ADAMW_OPTIMIZER_TYPE})
    ),
    "stopcoef": FormArgument("stopcoef", frozenset({EMOSENS_OPTIMIZER_TYPE})),
    "use_shadow": FormArgument("use_shadow", frozenset({EMOSENS_OPTIMIZER_TYPE})),
    "notify": FormArgument("notify", frozenset({EMOSENS_OPTIMIZER_TYPE})),
    "prodigy_d_coef": FormArgument("d_coef", PRODIGY_OPTIMIZERS),
    "prodigy_d0": FormArgument("d0", PRODIGY_OPTIMIZERS),
    "prodigy_safeguard_warmup": FormArgument(
        "safeguard_warmup", frozenset({PRODIGY_OPTIMIZER_TYPE})
    ),
    "prodigyplus_use_stableadamw": FormArgument(
        "use_stableadamw", frozenset({PRODIGYPLUS_OPTIMIZER_TYPE})
    ),
    # ProdigyPlus 2.0 参数：表单字段与 optimizer_args 同名，沿用裸名约定
    # （同 SOAP 的 max_precondition_dim / LoRA-Muon 的 momentum）
    "d_limiter": FormArgument("d_limiter", frozenset({PRODIGYPLUS_OPTIMIZER_TYPE})),
    "schedulefree_c": FormArgument(
        "schedulefree_c", frozenset({PRODIGYPLUS_OPTIMIZER_TYPE})
    ),
    "prodigy_steps": FormArgument(
        "prodigy_steps", frozenset({PRODIGYPLUS_OPTIMIZER_TYPE})
    ),
    "use_speed": FormArgument("use_speed", frozenset({PRODIGYPLUS_OPTIMIZER_TYPE})),
    "use_bias_correction": FormArgument(
        "use_bias_correction", frozenset({PRODIGYPLUS_OPTIMIZER_TYPE})
    ),
    "use_cautious": FormArgument(
        "use_cautious", frozenset({PRODIGYPLUS_OPTIMIZER_TYPE})
    ),
    "use_orthograd": FormArgument(
        "use_orthograd", frozenset({PRODIGYPLUS_OPTIMIZER_TYPE})
    ),
    "factored": FormArgument("factored", frozenset({PRODIGYPLUS_OPTIMIZER_TYPE})),
    "factored_fp32": FormArgument(
        "factored_fp32", frozenset({PRODIGYPLUS_OPTIMIZER_TYPE})
    ),
    "split_groups": FormArgument(
        "split_groups", frozenset({PRODIGYPLUS_OPTIMIZER_TYPE})
    ),
    "split_groups_mean": FormArgument(
        "split_groups_mean", frozenset({PRODIGYPLUS_OPTIMIZER_TYPE})
    ),
    "weight_decay_by_lr": FormArgument(
        "weight_decay_by_lr", frozenset({PRODIGYPLUS_OPTIMIZER_TYPE})
    ),
    "schedulefree_warmup_steps": FormArgument(
        "warmup_steps", frozenset({ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE})
    ),
    "radam_schedulefree_silent_sgd_phase": FormArgument(
        "silent_sgd_phase", frozenset({RADAM_SCHEDULEFREE_OPTIMIZER_TYPE})
    ),
    "adafactor_relative_step": FormArgument(
        "relative_step", frozenset({ADAFACTOR_OPTIMIZER_TYPE})
    ),
    "adafactor_scale_parameter": FormArgument(
        "scale_parameter", frozenset({ADAFACTOR_OPTIMIZER_TYPE})
    ),
    "adafactor_warmup_init": FormArgument(
        "warmup_init", frozenset({ADAFACTOR_OPTIMIZER_TYPE})
    ),
    "adafactor_clip_threshold": FormArgument(
        "clip_threshold", frozenset({ADAFACTOR_OPTIMIZER_TYPE})
    ),
    "adafactor_eps": FormArgument("eps", frozenset({ADAFACTOR_OPTIMIZER_TYPE})),
    "adopt_weight_decouple": FormArgument(
        "weight_decouple", frozenset({ADOPT_OPTIMIZER_TYPE})
    ),
    "adopt_cautious": FormArgument("cautious", frozenset({ADOPT_OPTIMIZER_TYPE})),
    "came_weight_decouple": FormArgument(
        "weight_decouple", frozenset({CAME_OPTIMIZER_TYPE})
    ),
    "came_fixed_decay": FormArgument("fixed_decay", frozenset({CAME_OPTIMIZER_TYPE})),
    "came_clip_threshold": FormArgument(
        "clip_threshold", frozenset({CAME_OPTIMIZER_TYPE})
    ),
    "came_ams_bound": FormArgument("ams_bound", frozenset({CAME_OPTIMIZER_TYPE})),
    "came_eps1": FormArgument("eps1", frozenset({CAME_OPTIMIZER_TYPE})),
    "came_eps2": FormArgument("eps2", frozenset({CAME_OPTIMIZER_TYPE})),
    "adan_weight_decouple": FormArgument(
        "weight_decouple", frozenset({ADAN_OPTIMIZER_TYPE})
    ),
    "mars_gamma": FormArgument("gamma", frozenset({MARS_OPTIMIZER_TYPE})),
    "mars_type": FormArgument("mars_type", frozenset({MARS_OPTIMIZER_TYPE})),
    "mars_cautious": FormArgument("cautious", frozenset({MARS_OPTIMIZER_TYPE})),
    "mars_optimize_1d": FormArgument("optimize_1d", frozenset({MARS_OPTIMIZER_TYPE})),
    "lorarite_clip_unmagnified_grad": FormArgument(
        "clip_unmagnified_grad", frozenset({LORARITE_OPTIMIZER_TYPE})
    ),
    # SOAP 的表单字段与 optimizer_args 同名，不加前缀（同 LoRA-Muon 的 momentum/ns_steps）
    "max_precondition_dim": FormArgument(
        "max_precondition_dim", frozenset({SOAP_OPTIMIZER_TYPE})
    ),
    "precondition_frequency": FormArgument(
        "precondition_frequency", frozenset({SOAP_OPTIMIZER_TYPE})
    ),
    "shampoo_beta": FormArgument("shampoo_beta", frozenset({SOAP_OPTIMIZER_TYPE})),
    "normalize_gradient": FormArgument(
        "normalize_gradient", frozenset({SOAP_OPTIMIZER_TYPE})
    ),
    "correct_bias": FormArgument("correct_bias", frozenset({SOAP_OPTIMIZER_TYPE})),
    "precondition_1d": FormArgument(
        "precondition_1d", frozenset({SOAP_OPTIMIZER_TYPE})
    ),
}


def _coerce_form_argument(value: Any) -> Any:
    """Interpret merged text fields exactly as sd-scripts interprets optimizer_args."""
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value.strip())
        except (SyntaxError, ValueError):
            return value
    return tuple(value) if isinstance(value, list) else value


def automagic5_uses_move_decay(config: Mapping[str, Any]) -> bool:
    """Return True only when the form explicitly sets Automagic5 beta1 == 0."""
    raw = config.get("automagic_beta1")
    if is_empty_optimizer_value(raw) or isinstance(raw, bool):
        return False
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number == 0.0


def normalize_lora_muon_form_fields(config: dict[str, Any]) -> None:
    """Migrate pre-release lora_muon_* form keys to the canonical optimizer names."""
    for legacy, canonical in LORA_MUON_LEGACY_FIELD_ALIASES.items():
        if (config.get("optimizer_type") == LORA_MUON_OPTIMIZER_TYPE
                and canonical not in config and legacy in config):
            config[canonical] = config[legacy]
        config.pop(legacy, None)


def collect_optimizer_args(
    config: Mapping[str, Any], parsed_args: Mapping[str, Any],
    *, mappings: Mapping[str, FormArgument] = FORM_ARGUMENTS,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    optimizer_type = str(config.get("optimizer_type", ""))
    result = dict(parsed_args)
    if (
        optimizer_type.lower() in {"adamw8bit", "pagedadamw8bit", "lion8bit", "pagedlion8bit"}
        or optimizer_type.startswith("bitsandbytes.optim.")
    ):
        # Retire the removed bitsandbytes API, including saved native/custom args.
        legacy_value = result.pop("percentile_clipping", None)
        form_value = _coerce_form_argument(config.get("bnb_percentile_clipping"))
        if not is_empty_optimizer_value(form_value) and (legacy_value is None or form_value != 100):
            legacy_value = form_value
        if warnings is not None and not is_empty_optimizer_value(legacy_value) and legacy_value != 100:
            warnings.append(
                "percentile_clipping removed; percentile clipping is disabled / "
                "percentile_clipping 已移除，百分位裁剪已停用"
            )
    for form_key, mapping in mappings.items():
        if optimizer_type not in mapping.optimizers:
            continue
        if (
            form_key == "automagic_move_decay"
            and optimizer_type == AUTOMAGIC5_OPTIMIZER_TYPE
            and not automagic5_uses_move_decay(config)
        ):
            continue
        value = config.get(form_key)
        if not is_empty_optimizer_value(value):
            # ScheduleFree treats None as disabled; omitting the argument uses
            # its native default. Preserve any explicit custom argument.
            if (form_key == "foreach" and value == "auto"
                    and optimizer_type in SCHEDULEFREE_AUTO_FOREACH_OPTIMIZERS):
                continue
            if form_key == "adamw_fused" and value == "auto":
                continue  # Preserve PyTorch defaults and explicit custom arguments.
            if form_key in {"foreach", "adamw_fused"} and isinstance(value, str):
                value = FOREACH_FORM_VALUES.get(value, value)
            value = _coerce_form_argument(value)
            defaults = OPTIMIZER_ARGUMENT_DEFAULTS.get(form_key, {})
            # A form value equal to the native default used to be omitted by the
            # browser. Preserve advanced overrides while moving merging here.
            if (mapping.argument in result and optimizer_type in defaults
                    and value == defaults[optimizer_type]):
                continue
            result[mapping.argument] = value
    return result


def serialize_optimizer_args(
    config: Mapping[str, Any], arguments: Mapping[str, Any],
    *, mappings: Mapping[str, FormArgument] = FORM_ARGUMENTS,
    profile_id: str | None = None,
) -> list[str]:
    """Serialize final values in UI field order, keeping extra arguments last."""
    # Import after registry initialization: field definitions use these contracts.
    from backend.training.fields.field_registry import field_applies_to_profile, get_all_fields

    profile_id = profile_id or config.get("model_train_type") or "anima-lora"
    optimizer_type = str(config.get("optimizer_type", ""))
    ordered: dict[str, Any] = {}
    for field in get_all_fields():
        if field["section"] != "optimizer" or not field_applies_to_profile(field, profile_id):
            continue
        mapping = mappings.get(field["key"])
        if mapping and optimizer_type in mapping.optimizers and mapping.argument in arguments:
            ordered[mapping.argument] = arguments[mapping.argument]
    return [f"{key}={value!r}" for key, value in {**ordered, **arguments}.items()]


def extract_optimizer_form(
    config: Mapping[str, Any], *, mappings: Mapping[str, FormArgument] = FORM_ARGUMENTS,
) -> dict[str, Any]:
    """Restore native arguments using the same mappings and precedence as export."""
    form = dict(config)
    if (
        "optimizer_args" not in form
        and not form.get("optimizer_args_custom")
        and "bnb_percentile_clipping" not in form
    ):
        return form
    parsed, errors = parse_optimizer_args(form)
    if errors:
        raise ValueError("; ".join(errors))
    warnings: list[str] = []
    arguments = collect_optimizer_args(form, parsed, mappings=mappings, warnings=warnings)
    form.pop("bnb_percentile_clipping", None)
    for warning in warnings:
        log.warning(warning)
    optimizer_type = str(form.get("optimizer_type", ""))
    if optimizer_type in AUTOMAGIC_OPTIMIZERS:
        arguments.pop("fused_guard", None)
    for key, mapping in mappings.items():
        if optimizer_type not in mapping.optimizers or mapping.argument not in arguments:
            continue
        value = arguments[mapping.argument]
        if key in {"foreach", "adamw_fused"}:
            if value is None and optimizer_type in SCHEDULEFREE_AUTO_FOREACH_OPTIMIZERS:
                form[key] = "auto"
                continue  # Keep explicit None in custom arguments for a lossless import.
            form[key] = next((choice for choice, native in FOREACH_FORM_VALUES.items()
                              if value is native), value)
            del arguments[mapping.argument]
            continue
        # None is meaningful to some optimizers but empty in a form control.
        if value is None:
            form[key] = ""
            continue
        form[key] = repr(value) if isinstance(value, (tuple, list, dict)) else value
        del arguments[mapping.argument]
    form.pop("optimizer_args", None)
    form["optimizer_args_custom"] = "\n".join(f"{key}={value!r}" for key, value in arguments.items())
    return form


def _validate_number(value: Any, spec: ArgumentSpec) -> str | None:
    if value is None and spec.allow_none:
        return None
    if isinstance(value, bool):
        return "must be a number / 必须是数字"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "must be a number / 必须是数字"
    if not math.isfinite(number):
        return "must be finite / 必须是有限数字"
    if spec.kind == "integer" and not isinstance(value, int):
        return "must be an integer / 必须是整数"
    if spec.minimum is not None:
        invalid = number < spec.minimum if spec.minimum_inclusive else number <= spec.minimum
        if invalid:
            operator = ">=" if spec.minimum_inclusive else ">"
            return f"must be {operator} {spec.minimum:g} / 必须 {operator} {spec.minimum:g}"
    if spec.maximum is not None:
        invalid = number > spec.maximum if spec.maximum_inclusive else number >= spec.maximum
        if invalid:
            operator = "<=" if spec.maximum_inclusive else "<"
            return f"must be {operator} {spec.maximum:g} / 必须 {operator} {spec.maximum:g}"
    return None


def _validate_sequence(value: Any, spec: ArgumentSpec) -> str | None:
    if not isinstance(value, (tuple, list)) or len(value) != spec.length:
        return f"must contain exactly {spec.length} values / 必须恰好包含 {spec.length} 个值"
    for index, item in enumerate(value):
        maximum_inclusive = spec.item_maximum_inclusive
        if index == len(value) - 1 and spec.last_item_maximum_inclusive is not None:
            maximum_inclusive = spec.last_item_maximum_inclusive
        error = _validate_number(
            item,
            ArgumentSpec(
                minimum=spec.item_minimum,
                maximum=spec.item_maximum,
                maximum_inclusive=maximum_inclusive,
            ),
        )
        if error:
            return f"item {index}: {error}"
    return None


def _validate_argument(value: Any, spec: ArgumentSpec) -> str | None:
    if value is None and spec.allow_none:
        return None
    if spec.kind == "boolean":
        return None if isinstance(value, bool) else "must be true or false / 必须是布尔值"
    if spec.kind in {"number", "integer"}:
        return _validate_number(value, spec)
    if spec.kind == "sequence":
        return _validate_sequence(value, spec)
    if spec.kind == "choice":
        return None if value in spec.choices else f"must be one of {spec.choices!r} / 取值不受支持"
    return None


def _is_effectively_enabled(value: Any) -> bool:
    if value in (None, False, 0):
        return False
    if isinstance(value, str):
        return value.strip().lower() not in {"", "false", "0", "none"}
    return True


def validate_optimizer_contract(
    config: Mapping[str, Any], args: Mapping[str, Any]
) -> list[str]:
    optimizer_type = str(config.get("optimizer_type", ""))
    errors: list[str] = []

    if _is_effectively_enabled(config.get("fused_backward_pass")):
        errors.append(
            "fused_backward_pass: unsupported by the SDXL/Anima network trainers / "
            "当前 SDXL/Anima network trainer 不支持此参数"
        )

    if optimizer_type == PRODIGYPLUS_OPTIMIZER_TYPE:
        if _is_effectively_enabled(args.get("fused_back_pass")):
            errors.append(
                "ProdigyPlus fused_back_pass: unsupported; it can make optimizer.step() "
                "skip all updates / 当前训练器不支持，启用后可能完全不更新权重"
            )
        if "fused_backward_pass" in args:
            errors.append(
                "ProdigyPlus fused_backward_pass: not a valid optimizer argument / "
                "不是有效的优化器参数"
            )

    if (
        optimizer_type == MUON_OPTIMIZER_TYPE
        and config.get("model_train_type") not in {"anima-lora", "moss-image-lora", "krea2-lora"}
    ):
        errors.append(
            "Muon: supported for Anima, MOSS-Image and Krea 2 LoRA / "
            "支持 Anima、MOSS-Image 和 Krea 2 LoRA"
        )

    if optimizer_type in (LORA_MUON_OPTIMIZER_TYPE, LORARITE_OPTIMIZER_TYPE):
        opt_label = "LoRA-Muon" if optimizer_type == LORA_MUON_OPTIMIZER_TYPE else "LoRA-RITE"
        effective_lycoris_args: dict[str, str] = {}
        if config.get("network_module") == "lycoris.kohya":
            from backend.training.config.adapter import (
                _merge_custom_args, _merge_network_fields, _normalize_network_args,
            )

            probe = dict(config)
            _merge_custom_args(probe, "network_args_custom", "network_args")
            net_args = _normalize_network_args(probe.get("network_args"))
            _merge_network_fields(probe, net_args, {
                "lycoris_algo": "algo",
                "use_scalar": "use_scalar",
                "dora_wd": "dora_wd",
                "train_norm": "train_norm",
            })
            effective_lycoris_args = dict(item.split("=", 1) for item in _normalize_network_args(net_args))
        effective_algo = (effective_lycoris_args.get("algo") or "lora").strip().lower()
        krea_pair_network = config.get("model_train_type") == "krea2-lora" and (
            config.get("network_module") == "amecore.lora_krea2"
            or (config.get("network_module") == "lycoris.kohya" and effective_algo == "lora")
        )
        anima_native_lora = (
            config.get("model_train_type") == "anima-lora"
            and config.get("network_module") == "networks.lora_anima"
        )
        if not krea_pair_network and not anima_native_lora:
            errors.append(
                f"{opt_label}: use Anima native LoRA, Krea native LoRA or Krea LoCon / "
                f"{opt_label} 支持 Anima 原生 LoRA、Krea 原生 LoRA 和 Krea LoCon"
            )
        elif config.get("network_module") == "lycoris.kohya":
            # LyCORIS str_bool treats every supplied value except "false" as enabled.
            blocked_flags = [
                key
                for key in ("use_scalar", "dora_wd", "train_norm")
                if key in effective_lycoris_args and effective_lycoris_args[key].strip().lower() != "false"
            ]
            if blocked_flags:
                joined = ", ".join(blocked_flags)
                errors.append(
                    f"{opt_label}: disable {joined} when using LoCon (paired LoRA updates only) / "
                    f"{opt_label} 使用 LoCon 时需关闭 {joined}（仅支持上下矩阵成对更新）"
                )

    contract = OPTIMIZER_CONTRACTS.get(optimizer_type)
    if contract is None:
        return errors

    if optimizer_type == "AdamW" and args.get("foreach") is True and args.get("fused") is True:
        errors.append("AdamW: foreach and fused cannot both be True / foreach 与 fused 不能同时启用")
    if optimizer_type == "AdamW" and args.get("differentiable") is True and args.get("fused") is True:
        errors.append("AdamW: differentiable and fused cannot both be True / differentiable 与 fused 不能同时启用")

    for key, value in args.items():
        spec = contract.argument_specs.get(key)
        if spec is None:
            if (
                optimizer_type == PRODIGYPLUS_OPTIMIZER_TYPE
                and key == "fused_backward_pass"
            ):
                continue  # reported above with the precise failure reason
            errors.append(
                f"{optimizer_type} optimizer_args: unsupported argument {key!r} / "
                "不支持此参数"
            )
            continue
        error = _validate_argument(value, spec)
        if error:
            errors.append(f"{optimizer_type} optimizer_args {key}: {error}")

    for key in ("learning_rate", "unet_lr", "text_encoder_lr"):
        value = config.get(key)
        if is_empty_optimizer_value(value):
            continue
        if isinstance(value, bool):
            errors.append(f"{key}: must be a number / 必须是数字")
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            errors.append(f"{key}: must be a number / 必须是数字")
            continue
        if not math.isfinite(number):
            errors.append(f"{key}: must be finite / 必须是有限数字")
            continue
        if optimizer_type in PRODIGY_OPTIMIZERS:
            continue  # adapter normalizes Prodigy's LR scaling factor to 1.0
        minimum = contract.learning_rate_minimum
        invalid = (
            number < minimum
            if contract.learning_rate_minimum_inclusive
            else number <= minimum
        )
        if invalid:
            operator = ">=" if contract.learning_rate_minimum_inclusive else ">"
            errors.append(f"{key}: must be {operator} {minimum:g} for {optimizer_type}")

    if optimizer_type in {"AdamW8bit", "PagedAdamW8bit"} and args.get("amsgrad") is True:
        errors.append(f"{optimizer_type} optimizer_args amsgrad: must be False")

    return errors


def numeric_value(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def get_emosens_conflicts(config: dict[str, Any], gpu_ids: Any = None) -> list[str]:
    """Return execution modes that do not preserve EmoSens ECC semantics."""
    conflicts: list[str] = []

    try:
        accumulation = float(config.get("gradient_accumulation_steps", 1))
    except (TypeError, ValueError):
        accumulation = 1
    if accumulation != 1:
        conflicts.append(
            "gradient_accumulation_steps must be 1 / gradient_accumulation_steps 必须为 1"
        )

    if str(config.get("mixed_precision", "bf16")).lower() == "fp16":
        conflicts.append("mixed_precision cannot be fp16 / mixed_precision 不能为 fp16")

    if isinstance(gpu_ids, (list, tuple)) and len(gpu_ids) > 1:
        conflicts.append("only one GPU is supported / 仅支持单卡")

    return conflicts


def validate_emosens(config: dict[str, Any], gpu_ids: Any = None) -> list[str]:
    if config.get("optimizer_type") != EMOSENS_OPTIMIZER_TYPE:
        return []

    errors = [f"EmoSens: {conflict}" for conflict in get_emosens_conflicts(config, gpu_ids)]
    learning_rate = config.get("learning_rate", emosens_learning_rate(config.get("model_train_type", "sdxl-lora")))
    try:
        rate = float(learning_rate)
    except (TypeError, ValueError):
        errors.append("learning_rate: must be a number for EmoSens / 使用 EmoSens 时必须是数字")
    else:
        if not math.isfinite(rate) or rate <= 0:
            errors.append(
                "learning_rate: must be finite and > 0 for EmoSens / "
                "使用 EmoSens 时必须为有限正数"
            )
    return errors


_UNIT_HALF_OPEN = _number(0.0, 1.0, maximum_inclusive=False)
_UNIT_OPEN_CLOSED = _number(0.0, 1.0, minimum_inclusive=False)
_OPEN_0_2 = _number(0.0, 2.0, minimum_inclusive=False, maximum_inclusive=False)
_AUTOMAGIC_COMMON_SPECS: dict[str, tuple[Any, ArgumentSpec]] = {
    "min_lr": (1e-8, _POSITIVE),
    "max_lr": (AUTOMAGIC_MAX_LR_DEFAULT, _POSITIVE),
    "beta2": (AUTOMAGIC_BETA2_DEFAULT, _UNIT_HALF_OPEN),
    "eps": (1e-30, _POSITIVE),
    "weight_decay": (0.0, _NON_NEGATIVE),
    "fused": (False, _boolean()),
}
_AUTOMAGIC_V34_SPECS: dict[str, tuple[Any, ArgumentSpec]] = {
    "clip_threshold": (1.0, _POSITIVE),
}
_AUTOMAGIC4_SPECS: dict[str, tuple[Any, ArgumentSpec]] = {
    "sensitivity_quantile": (0.9, _UNIT_OPEN_CLOSED),
    "step_target": (0.1, _OPEN_0_2),
}
_AUTOMAGIC5_SPECS: dict[str, tuple[Any, ArgumentSpec]] = {
    "beta1": (AUTOMAGIC5_BETA1_DEFAULT, _UNIT_HALF_OPEN),
    "move_decay": (AUTOMAGIC5_MOVE_DECAY_DEFAULT, _UNIT_HALF_OPEN),
    "snr_decay": (AUTOMAGIC5_SNR_DECAY_DEFAULT, _UNIT_HALF_OPEN),
    "lr_rate": (AUTOMAGIC5_LR_RATE_DEFAULT, _POSITIVE),
    "dir_decay": (AUTOMAGIC5_DIR_DECAY_DEFAULT, _UNIT_HALF_OPEN),
    "kahan": (True, _boolean()),
    "auto_pools": (False, _boolean()),
    "use_triton": (False, _boolean()),
}
_AUTOMAGIC5_KAHAN_BITS = (0, 4, 8, 16)


def validate_automagic(
    config: dict[str, Any], args: dict[str, Any], gpu_ids: Any = None
) -> list[str]:
    optimizer_type = config.get("optimizer_type")
    if optimizer_type not in AUTOMAGIC_OPTIMIZERS:
        return []

    name = optimizer_type.rsplit(".", 1)[-1]
    is_v5 = optimizer_type == AUTOMAGIC5_OPTIMIZER_TYPE
    errors: list[str] = []

    # Reject explicit non-finite values before the shared form codec treats
    # NaN as an unset field (especially needed on Krea 2, which skips FIELDS).
    v5_guard_keys = (
        AUTOMAGIC5_MERGED_ARG_MAP
        if automagic5_uses_move_decay(config)
        else tuple(key for key in AUTOMAGIC5_MERGED_ARG_MAP if key != "automagic_move_decay")
    )
    nan_guard_keys = (
        *AUTOMAGIC_MERGED_ARG_MAP,
        *(
            v5_guard_keys
            if is_v5
            else (
                *AUTOMAGIC_V34_MERGED_ARG_MAP,
                *(AUTOMAGIC4_MERGED_ARG_MAP if optimizer_type == AUTOMAGIC4_OPTIMIZER_TYPE else ()),
            )
        ),
    )
    for form_key in nan_guard_keys:
        value = config.get(form_key)
        if isinstance(value, float) and math.isnan(value):
            errors.append(f"{form_key}: must be finite / 必须是有限数字")

    arg_specs = dict(_AUTOMAGIC_COMMON_SPECS)
    if is_v5:
        arg_specs.update(_AUTOMAGIC5_SPECS)
        extra_args = {"kahan_bits"}
    else:
        arg_specs.update(_AUTOMAGIC_V34_SPECS)
        if optimizer_type == AUTOMAGIC4_OPTIMIZER_TYPE:
            arg_specs.update(_AUTOMAGIC4_SPECS)
        extra_args = {"polarity_history"}

    supported_args = set(arg_specs) | extra_args
    for key in sorted(args.keys() - supported_args):
        errors.append(f"{name} optimizer_args: unsupported argument {key!r} / 不支持此参数")

    numbers: dict[str, float] = {}
    for key, (default, spec) in arg_specs.items():
        value = args.get(key, default)
        error = _validate_argument(value, spec)
        if error:
            errors.append(f"{name} {key}: {error}")
        elif spec.kind == "number":
            numbers[key] = float(value)
        elif key == "fused" and value:
            for conflict in get_automagic_fused_conflicts(config, gpu_ids):
                errors.append(f"{name} fused: {conflict}")

    if is_v5:
        kahan_bits = args.get("kahan_bits", 8)
        if isinstance(kahan_bits, bool) or not isinstance(kahan_bits, int) or kahan_bits not in _AUTOMAGIC5_KAHAN_BITS:
            errors.append(f"{name} kahan_bits: must be one of 0, 4, 8, 16 / 必须是 0、4、8 或 16")
    else:
        history = args.get("polarity_history", 8)
        try:
            if isinstance(history, bool):
                raise ValueError
            history_number = float(history)
            if not history_number.is_integer() or not 2 <= history_number <= 64:
                raise ValueError
        except (TypeError, ValueError):
            errors.append(f"{name} polarity_history: must be an integer from 2 to 64 / 必须是 2 到 64 的整数")

    min_lr = numbers.get("min_lr")
    max_lr = numbers.get("max_lr")
    if min_lr is not None and max_lr is not None and min_lr > max_lr:
        errors.append(f"{name} min_lr: must not exceed max_lr / 不能大于 max_lr")

    start_rates = [("learning_rate", config.get("learning_rate", AUTOMAGIC_START_LR_DEFAULT))]
    start_rates.extend(
        (key, config[key])
        for key in ("unet_lr", "text_encoder_lr")
        if not is_empty_optimizer_value(config.get(key))
    )
    parsed_start_rates: dict[str, float] = {}
    for key, value in start_rates:
        try:
            rate = float(value)
        except (TypeError, ValueError):
            errors.append(f"{key}: must be a number for {name} / 使用 {name} 时必须是数字")
            continue
        if not math.isfinite(rate) or rate <= 0:
            errors.append(f"{key}: must be finite and > 0 for {name} / 使用 {name} 时必须为有限正数")
        elif min_lr is not None and max_lr is not None and not min_lr <= rate <= max_lr:
            errors.append(
                f"{key}: {name} start LR must be within [{min_lr}, {max_lr}] / "
                "启动学习率必须位于 min_lr 与 max_lr 之间"
            )
        else:
            parsed_start_rates[key] = rate

    from backend.training.fields.field_registry import loraplus_applies

    if (
        optimizer_type in AUTOMAGIC_V34_OPTIMIZERS
        and config.get("enable_loraplus") is True
        and loraplus_applies(config.get("network_module"), config.get("lycoris_algo"))
        and min_lr is not None
        and max_lr is not None
    ):
        from backend.training.config.option_contracts import effective_training_scope

        unet_only, text_encoder_only = effective_training_scope(config)

        component_specs = (
            (
                "UNet/DiT",
                not text_encoder_only,
                "unet_lr",
                "loraplus_unet_lr_ratio",
            ),
            (
                "text encoder",
                not unet_only,
                "text_encoder_lr",
                "loraplus_text_encoder_lr_ratio",
            ),
        )
        for component, is_trained, base_key, component_ratio_key in component_specs:
            if not is_trained:
                continue
            ratio_key = (
                component_ratio_key
                if not is_empty_optimizer_value(config.get(component_ratio_key))
                else "loraplus_lr_ratio"
            )
            ratio_value = config.get(ratio_key)
            if is_empty_optimizer_value(ratio_value):
                continue
            actual_base_key = (
                base_key if not is_empty_optimizer_value(config.get(base_key)) else "learning_rate"
            )
            base_rate = parsed_start_rates.get(actual_base_key)
            if base_rate is None:
                continue
            try:
                ratio = float(ratio_value)
            except (TypeError, ValueError):
                continue  # generic field validation reports invalid ratio values
            if not math.isfinite(ratio):
                continue
            effective_rate = base_rate * ratio
            if not min_lr <= effective_rate <= max_lr:
                errors.append(
                    f"{ratio_key}: {name} effective {component} LoRA+ LR "
                    f"{effective_rate:g} ({actual_base_key} {base_rate:g} x ratio {ratio:g}) "
                    f"must be within [{min_lr:g}, {max_lr:g}] / LoRA+ 倍率后的实际 "
                    f"{component} 学习率必须位于 min_lr 与 max_lr 之间"
                )
    return errors


def get_automagic_fused_conflicts(
    config: dict[str, Any], gpu_ids: Any = None
) -> list[str]:
    """Execution constraints shared by validation and optimizer adaptation."""
    conflicts = []
    if numeric_value(config.get("gradient_accumulation_steps"), 1) != 1:
        conflicts.append("gradient_accumulation_steps must be 1 / gradient_accumulation_steps 必须为 1")
    if numeric_value(config.get("max_grad_norm"), 1) != 0:
        conflicts.append("max_grad_norm must be 0 / max_grad_norm 必须为 0")
    if config.get("mixed_precision", "bf16") == "fp16":
        conflicts.append("mixed_precision cannot be fp16 / mixed_precision 不能为 fp16")
    if isinstance(gpu_ids, (list, tuple)) and len(gpu_ids) > 1:
        conflicts.append("only one GPU is supported / 仅支持单卡")
    return conflicts


def apply_optimizer_arg_defaults(
    optimizer_type: str,
    arguments: dict[str, Any],
    *,
    warmup_steps: float = 0.0,
    parsed: dict[str, Any] | None = None,
    strip_reserved: bool = True,
    set_automagic_fused_default: bool = False,
    respect_explicit_safeguard_warmup: bool = False,
    warnings: list[str] | None = None,
) -> None:
    """Apply shared project optimizer defaults and reserved-arg guards in place."""
    if optimizer_type in PROJECT_WEIGHT_DECAY_OVERRIDES:
        arguments.setdefault("weight_decay", PROJECT_WEIGHT_DECAY_OVERRIDES[optimizer_type])
    if optimizer_type in PROJECT_BETAS_OVERRIDES:
        arguments.setdefault("betas", PROJECT_BETAS_OVERRIDES[optimizer_type])
    if optimizer_type == SOAP_OPTIMIZER_TYPE:
        arguments.setdefault("max_precondition_dim", SOAP_MAX_PRECONDITION_DIM_DEFAULT)
    if optimizer_type in AUTOMAGIC_OPTIMIZERS:
        if strip_reserved and "fused_guard" in arguments:
            del arguments["fused_guard"]
            if warnings is not None:
                name = optimizer_type.rsplit(".", 1)[-1]
                warnings.append(
                    f"[Conflict] {name} fused_guard is reserved and was removed / "
                    f"{name} fused_guard 是内部参数，已移除"
                )
        arguments.setdefault("max_lr", AUTOMAGIC_MAX_LR_DEFAULT)
        arguments.setdefault("beta2", AUTOMAGIC_BETA2_DEFAULT)
        if set_automagic_fused_default:
            arguments.setdefault("fused", False)
        if optimizer_type == AUTOMAGIC5_OPTIMIZER_TYPE:
            arguments.setdefault("use_triton", False)
            if parsed is not None and arguments.get("beta1", AUTOMAGIC5_BETA1_DEFAULT) != 0 and "move_decay" not in parsed:
                arguments.pop("move_decay", None)
    if (
        optimizer_type == PRODIGY_OPTIMIZER_TYPE
        and warmup_steps > 0
        and (not respect_explicit_safeguard_warmup or parsed is None or "safeguard_warmup" not in parsed)
        and arguments.get("safeguard_warmup") is not True
    ):
        arguments["safeguard_warmup"] = True
        if warnings is not None:
            warnings.append(
                "Prodigy: safeguard_warmup=True enabled for external warmup / "
                "检测到预热，已启用 safeguard_warmup"
            )


def normalize_optimizer_config(config: dict[str, Any], warnings: list[str], gpu_ids: Any = None) -> None:
    """Normalize safe product behavior after validation and before TOML output."""
    optimizer_type = str(config.get("optimizer_type", ""))
    normalize_lora_muon_form_fields(config)
    top_level_fused = config.pop("fused_backward_pass", None)
    if _is_effectively_enabled(top_level_fused):
        warnings.append(
            "[Conflict] fused_backward_pass removed: unsupported by the SDXL/Anima "
            "network trainers / 当前训练器不支持，已移除"
        )
    if (
        optimizer_type == CAME_OPTIMIZER_TYPE
        and config.get("came_weight_decouple") is False
    ):
        config.pop("came_fixed_decay", None)
    parsed, errors = parse_optimizer_args(config)
    if errors:
        raise ValueError("\n".join(errors))
    args = collect_optimizer_args(config, parsed, warnings=warnings)
    config.pop("bnb_percentile_clipping", None)
    config.pop("optimizer_args_custom", None)

    apply_optimizer_arg_defaults(
        optimizer_type,
        args,
        warmup_steps=numeric_value(config.get("lr_warmup_steps"), 0.0),
        parsed=parsed,
        strip_reserved=True,
        warnings=warnings,
    )

    if optimizer_type in PRODIGY_OPTIMIZERS:
        factor = float(PRODIGY_LR_FACTOR)
        for key in ("learning_rate", "unet_lr", "text_encoder_lr"):
            value = config.get(key)
            if is_empty_optimizer_value(value):
                if key == "learning_rate":
                    config[key] = factor
                    warnings.append(
                        f"Prodigy: learning_rate defaulted to {factor} "
                        f"(D-adaptation requires factor {factor}) / "
                        f"learning_rate 已默认设为 {factor}（D-adaptation 缩放因子必须为 {factor}）"
                    )
                continue
            if not math.isclose(numeric_value(value, factor), factor):
                config[key] = factor
                warnings.append(
                    f"Prodigy: {key} forced to {factor} (D-adaptation requires factor {factor}) / "
                    f"{key} 已强制设为 {factor}（D-adaptation 缩放因子必须为 {factor}）"
                )

    if optimizer_type in SCHEDULEFREE_OPTIMIZERS:
        if config.get("lr_scheduler") != "constant":
            config["lr_scheduler"] = "constant"
            warnings.append("ScheduleFree: lr_scheduler forced to constant / 已固定为 constant")
        if numeric_value(config.get("lr_warmup_steps"), 0.0) != 0:
            config["lr_warmup_steps"] = 0
            warnings.append(
                "ScheduleFree: external lr_warmup_steps disabled; use optimizer warmup_steps "
                "where supported / 已关闭外部预热"
            )

    if optimizer_type == ADAFACTOR_OPTIMIZER_TYPE:
        relative_step = args.setdefault("relative_step", True)
        warmup_init = args.get("warmup_init", False)
        if warmup_init and relative_step is False:
            relative_step = True
            args["relative_step"] = True
            warnings.append(
                "AdaFactor: relative_step enabled because warmup_init=True / "
                "warmup_init=True 时已启用 relative_step"
            )
        if numeric_value(config.get("max_grad_norm"), 1.0) != 0:
            config["max_grad_norm"] = 0
            warnings.append(
                "AdaFactor: max_grad_norm forced to 0; use internal clip_threshold / "
                "已关闭外部梯度裁剪，请使用内部 clip_threshold"
            )
        if relative_step:
            if config.get("lr_scheduler") != "constant":
                config["lr_scheduler"] = "constant"
                warnings.append(
                    "AdaFactor: external scheduler disabled in relative_step mode / "
                    "relative_step 模式已关闭外部调度器"
                )
            if numeric_value(config.get("lr_warmup_steps"), 0.0) != 0:
                config["lr_warmup_steps"] = 0
                warnings.append(
                    "AdaFactor: external lr_warmup_steps disabled in relative_step mode / "
                    "relative_step 模式已关闭外部预热"
                )

    if optimizer_type == LORARITE_OPTIMIZER_TYPE:
        # LoRA-RITE 必须使用自己的 clip_unmagnified_grad；外部全局裁剪会双重缩放
        if numeric_value(config.get("max_grad_norm"), 1.0) != 0:
            config["max_grad_norm"] = 0
            warnings.append(
                "LoRA-RITE: max_grad_norm forced to 0; use clip_unmagnified_grad / "
                "已关闭外部梯度裁剪，请使用 clip_unmagnified_grad"
            )

    if optimizer_type == PRODIGYPLUS_OPTIMIZER_TYPE:
        if _is_effectively_enabled(args.get("fused_back_pass")):
            args["fused_back_pass"] = False
            warnings.append(
                "[Conflict] ProdigyPlus fused_back_pass disabled because regular "
                "optimizer.step() is used / 当前训练器使用常规 optimizer.step()，已关闭"
            )
        if "fused_backward_pass" in args:
            del args["fused_backward_pass"]
            warnings.append(
                "[Conflict] ProdigyPlus fused_backward_pass removed because it is not a "
                "valid optimizer argument / 参数名无效，已移除"
            )
        use_stableadamw = args.get("use_stableadamw", True)
        eps = args.get("eps", 1e-8)
        uses_internal_scaling = use_stableadamw is not False or eps is None
        if uses_internal_scaling and numeric_value(config.get("max_grad_norm"), 1.0) != 0:
            config["max_grad_norm"] = 0
            warnings.append(
                "ProdigyPlus: max_grad_norm forced to 0 while internal update scaling is active / "
                "内部更新缩放启用时已关闭外部梯度裁剪"
            )
        if args.get("use_schedulefree") is False:
            warnings.append(
                "ProdigyPlus: use_schedulefree=False reverts to plain Prodigy, which upstream pairs "
                "with a decaying LR schedule (cosine recommended); this trainer keeps the external "
                "scheduler at constant / 关闭 Schedule-Free 后退化为普通 Prodigy，上游建议搭配衰减调度"
                "（推荐 cosine），本训练器仍将外部调度器固定为 constant"
            )

    if optimizer_type == PRODIGY_OPTIMIZER_TYPE:
        if config.get("lr_scheduler") == "cosine_with_restarts":
            warnings.append(
                "Prodigy: cosine_with_restarts can disturb D estimation; cosine or constant is recommended / "
                "重启调度可能干扰 D 估计，建议使用 cosine 或 constant"
            )
        if numeric_value(config.get("max_grad_norm"), 0.0) > 0:
            warnings.append(
                "Prodigy: external gradient clipping can affect D estimation / "
                "外部梯度裁剪可能影响 D 估计"
            )

    if optimizer_type == EMOSENS_OPTIMIZER_TYPE:
        config["lr_scheduler"] = "constant"
        config["lr_warmup_steps"] = 0
        if is_empty_optimizer_value(config.get("learning_rate")):
            model_type = config.get("model_train_type", "sdxl-lora")
            rate = emosens_learning_rate(model_type)
            config["learning_rate"] = rate
            warnings.append(f"EmoSens + {model_type}: learning_rate auto-adjusted to {rate} / learning_rate 已自动调整为 {rate}")
        if any(not is_empty_optimizer_value(config.get(key)) for key in ("unet_lr", "text_encoder_lr")):
            warnings.append(
                "EmoSens: component learning rates have no effect; uses learning_rate for all params / "
                "EmoSens 仅使用 learning_rate，分量学习率不会生效"
            )
        args.setdefault("weight_decay", 0.01)

    if optimizer_type in AUTOMAGIC_OPTIMIZERS:
        name = optimizer_type.rsplit(".", 1)[-1]
        if is_empty_optimizer_value(config.get("learning_rate")):
            config["learning_rate"] = AUTOMAGIC_START_LR_DEFAULT
        fused = args.get("fused", False)
        conflicts = get_automagic_fused_conflicts(config, gpu_ids) if fused else []
        args["fused"] = bool(fused and not conflicts)
        if conflicts:
            warnings.append(f"[Conflict] {name} fused disabled / fused 已自动关闭: " + "; ".join(conflicts))
        if args["fused"]:
            args["fused_guard"] = True
        for precision_flag in ("full_bf16", "full_fp16"):
            if config.pop(precision_flag, False):
                warnings.append(
                    f"[Conflict] {name} compatibility mode requires FP32 trainable parameters; "
                    f"{precision_flag} disabled / {name} 兼容模式要求可训练参数保持 FP32，已关闭 {precision_flag}"
                )
        if config.get("lr_scheduler") != "constant" or config.get("lr_warmup_steps") not in (None, 0):
            warnings.append(
                f"{name}: external LR scheduling disabled; TensorBoard reads the optimizer's "
                "adaptive LR directly / 已禁用外部学习率调度，TensorBoard 将直接读取优化器的实际自适应 LR"
            )
        config["lr_scheduler"] = "constant"
        config["lr_warmup_steps"] = 0

    if args:
        config["optimizer_args"] = serialize_optimizer_args(config, args)
    else:
        config.pop("optimizer_args", None)
