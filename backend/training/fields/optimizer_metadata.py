"""Product-level optimizer metadata shared by training profiles."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from backend.training.config.optimizer_contracts import (
    ADAFACTOR_OPTIMIZER_TYPE,
    ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE,
    ADAN_OPTIMIZER_TYPE,
    ADOPT_OPTIMIZER_TYPE,
    AUTOMAGIC_OPTIMIZER_TYPE,
    AUTOMAGIC4_OPTIMIZER_TYPE,
    AUTOMAGIC5_OPTIMIZER_TYPE,
    CAME_OPTIMIZER_TYPE,
    EMOSENS_OPTIMIZER_TYPE,
    LORA_MUON_OPTIMIZER_TYPE,
    LORARITE_OPTIMIZER_TYPE,
    MARS_OPTIMIZER_TYPE,
    MUON_OPTIMIZER_TYPE,
    OPTIMIZER_ARGUMENT_DEFAULTS,
    OPTIMIZER_LEARNING_RATES,
    PROJECT_BETAS_OVERRIDES,
    PROJECT_WEIGHT_DECAY_OVERRIDES,
    PRODIGY_OPTIMIZERS,
    PRODIGY_OPTIMIZER_TYPE,
    PRODIGYPLUS_OPTIMIZER_TYPE,
    RADAM_SCHEDULEFREE_OPTIMIZER_TYPE,
    SOAP_OPTIMIZER_TYPE,
    STABLE_ADAMW_OPTIMIZER_TYPE,
)


SD_SCRIPTS_PROFILE = "sd-scripts"
KREA2_PROFILE = "krea2-lora"
KREA2_PRODIGY_OPTIMIZER_TYPE = "prodigyopt.Prodigy"
KREA2_PRODIGYPLUS_OPTIMIZER_TYPE = "prodigyplus.ProdigyPlusScheduleFree"
KREA2_SCHEDULEFREE_OPTIMIZER_TYPE = "schedulefree.AdamWScheduleFree"
KREA2_RADAM_SCHEDULEFREE_OPTIMIZER_TYPE = "schedulefree.RAdamScheduleFree"

# 分组按技术特征命名（机制/状态存储/学习率归属），不做推荐性表述。
GROUP_BASELINE = "opt.optimizer_group_baseline"
GROUP_STABLE = "opt.optimizer_group_stable"
GROUP_FAST = "opt.optimizer_group_fast"
GROUP_AUTOLR = "opt.optimizer_group_autolr"
GROUP_MATRIX = "opt.optimizer_group_matrix"

BETA_HINT_ADAM = "field.betasHint_adam"
BETA_HINT_ADOPT = "field.betasHint_adopt"
BETA_HINT_LION = "field.betasHint_lion"
BETA_HINT_CAME = "field.betasHint_came"
BETA_HINT_PRODIGY = "field.betasHint_prodigy"
BETA_HINT_SCHEDULEFREE = "field.betasHint_schedulefree"
BETA_HINT_ADAN = "field.betasHint_adan"
BETA_HINT_MARS = "field.betasHint_mars"
BETA_HINT_SOAP = "field.betasHint_soap"


@dataclass(frozen=True)
class OptimizerUIEntry:
    selector: str
    label: str
    description_key: str
    group_key: str
    beta_arity: int | None = None
    beta_hint_key: str | None = None
    supports_eps: bool = False
    scheduler_owner: str = "external"
    train_group: str | tuple[str, ...] | None = None


SD_SCRIPTS_OPTIMIZERS: tuple[OptimizerUIEntry, ...] = (
    OptimizerUIEntry(
        "AdamW8bit",
        "AdamW8bit",
        "opt.optimizer_type_AdamW8bit",
        GROUP_BASELINE,
        2,
        BETA_HINT_ADAM,
        True,
    ),
    OptimizerUIEntry(
        "AdamW",
        "AdamW",
        "opt.optimizer_type_AdamW",
        GROUP_BASELINE,
        2,
        BETA_HINT_ADAM,
        True,
    ),
    OptimizerUIEntry(
        "PagedAdamW8bit",
        "PagedAdamW8bit",
        "opt.optimizer_type_PagedAdamW8bit",
        GROUP_BASELINE,
        2,
        BETA_HINT_ADAM,
        True,
    ),
    OptimizerUIEntry(
        STABLE_ADAMW_OPTIMIZER_TYPE,
        "StableAdamW",
        "opt.optimizer_type_StableAdamW",
        GROUP_STABLE,
        2,
        BETA_HINT_ADAM,
        True,
    ),
    OptimizerUIEntry(
        ADOPT_OPTIMIZER_TYPE,
        "ADOPT",
        "opt.optimizer_type_ADOPT",
        GROUP_STABLE,
        2,
        BETA_HINT_ADOPT,
        True,
    ),
    OptimizerUIEntry(
        CAME_OPTIMIZER_TYPE,
        "CAME",
        "opt.optimizer_type_CAME",
        GROUP_STABLE,
        3,
        BETA_HINT_CAME,
    ),
    OptimizerUIEntry(
        ADAFACTOR_OPTIMIZER_TYPE,
        "AdaFactor",
        "opt.optimizer_type_AdaFactor",
        GROUP_STABLE,
    ),
    OptimizerUIEntry(
        ADAN_OPTIMIZER_TYPE,
        "Adan",
        "opt.optimizer_type_Adan",
        GROUP_FAST,
        3,
        BETA_HINT_ADAN,
        True,
    ),
    OptimizerUIEntry(
        MARS_OPTIMIZER_TYPE,
        "MARS",
        "opt.optimizer_type_MARS",
        GROUP_FAST,
        2,
        BETA_HINT_MARS,
        True,
    ),
    OptimizerUIEntry(
        "Lion",
        "Lion",
        "opt.optimizer_type_Lion",
        GROUP_FAST,
        2,
        BETA_HINT_LION,
    ),
    OptimizerUIEntry(
        "Lion8bit",
        "Lion8bit",
        "opt.optimizer_type_Lion8bit",
        GROUP_FAST,
        2,
        BETA_HINT_LION,
    ),
    OptimizerUIEntry(
        "PagedLion8bit",
        "PagedLion8bit",
        "opt.optimizer_type_PagedLion8bit",
        GROUP_FAST,
        2,
        BETA_HINT_LION,
    ),
    OptimizerUIEntry(
        PRODIGY_OPTIMIZER_TYPE,
        "Prodigy",
        "opt.optimizer_type_Prodigy",
        GROUP_AUTOLR,
        2,
        BETA_HINT_PRODIGY,
        True,
    ),
    OptimizerUIEntry(
        PRODIGYPLUS_OPTIMIZER_TYPE,
        "ProdigyPlusScheduleFree",
        "opt.optimizer_type_ProdigyPlus",
        GROUP_AUTOLR,
        2,
        BETA_HINT_SCHEDULEFREE,
        True,
        "internal",
    ),
    OptimizerUIEntry(
        RADAM_SCHEDULEFREE_OPTIMIZER_TYPE,
        "RAdamScheduleFree",
        "opt.optimizer_type_RAdamScheduleFree",
        GROUP_AUTOLR,
        2,
        BETA_HINT_SCHEDULEFREE,
        True,
        "internal",
    ),
    OptimizerUIEntry(
        ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE,
        "AdamWScheduleFree",
        "opt.optimizer_type_AdamWScheduleFree",
        GROUP_AUTOLR,
        2,
        BETA_HINT_SCHEDULEFREE,
        True,
        "internal",
    ),
    OptimizerUIEntry(
        MUON_OPTIMIZER_TYPE,
        "Muon",
        "opt.optimizer_type_Muon",
        GROUP_MATRIX,
        supports_eps=True,
        # MOSS native LoRA (including its text embedder) contains only 2-D weights.
        train_group=("anima", "moss_image"),
    ),
    OptimizerUIEntry(
        LORA_MUON_OPTIMIZER_TYPE,
        "LoRA-Muon",
        "opt.optimizer_type_LoRAMuon",
        GROUP_MATRIX,
        train_group="anima",
    ),
    OptimizerUIEntry(
        LORARITE_OPTIMIZER_TYPE,
        "LoRA-RITE",
        "opt.optimizer_type_LoRARite",
        GROUP_MATRIX,
        2,
        BETA_HINT_ADAM,
        True,
        train_group="anima",
    ),
    OptimizerUIEntry(
        SOAP_OPTIMIZER_TYPE,
        "SOAP",
        "opt.optimizer_type_SOAP",
        GROUP_MATRIX,
        2,
        BETA_HINT_SOAP,
        supports_eps=True,
    ),
    OptimizerUIEntry(
        AUTOMAGIC_OPTIMIZER_TYPE,
        "Automagic3",
        "opt.optimizer_type_Automagic3",
        GROUP_AUTOLR,
        supports_eps=True,
        scheduler_owner="internal",
    ),
    OptimizerUIEntry(
        AUTOMAGIC4_OPTIMIZER_TYPE,
        "Automagic4",
        "opt.optimizer_type_Automagic4",
        GROUP_AUTOLR,
        supports_eps=True,
        scheduler_owner="internal",
    ),
    OptimizerUIEntry(
        AUTOMAGIC5_OPTIMIZER_TYPE,
        "Automagic5",
        "opt.optimizer_type_Automagic5",
        GROUP_AUTOLR,
        supports_eps=True,
        scheduler_owner="internal",
    ),
    OptimizerUIEntry(
        EMOSENS_OPTIMIZER_TYPE,
        "EmoSens",
        "opt.optimizer_type_EmoSens",
        GROUP_AUTOLR,
        2,
        BETA_HINT_ADAM,
        True,
        "internal",
    ),
)

# Musubi resolves non-builtin optimizers by their importable class path.
KREA2_OPTIMIZER_SELECTORS = {
    "AdamW8bit": "adamw8bit",
    "PagedAdamW8bit": "bitsandbytes.optim.PagedAdamW8bit",
    "Lion": "pytorch_optimizer.Lion",
    "Lion8bit": "bitsandbytes.optim.Lion8bit",
    "PagedLion8bit": "bitsandbytes.optim.PagedLion8bit",
    PRODIGY_OPTIMIZER_TYPE: KREA2_PRODIGY_OPTIMIZER_TYPE,
    ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE: KREA2_SCHEDULEFREE_OPTIMIZER_TYPE,
    RADAM_SCHEDULEFREE_OPTIMIZER_TYPE: KREA2_RADAM_SCHEDULEFREE_OPTIMIZER_TYPE,
    MUON_OPTIMIZER_TYPE: "torch.optim.Muon",
}
KREA2_OPTIMIZERS: tuple[OptimizerUIEntry, ...] = tuple(
    replace(entry, selector=KREA2_OPTIMIZER_SELECTORS.get(entry.selector, entry.selector), train_group=None)
    for entry in SD_SCRIPTS_OPTIMIZERS
)


def optimizer_entries(profile: str) -> tuple[OptimizerUIEntry, ...]:
    if profile == SD_SCRIPTS_PROFILE:
        return SD_SCRIPTS_OPTIMIZERS
    if profile == KREA2_PROFILE:
        shared = {entry.description_key: (index, entry.label) for index, entry in enumerate(SD_SCRIPTS_OPTIMIZERS)}
        return tuple(replace(entry, label=shared[entry.description_key][1]) for entry in sorted(
            KREA2_OPTIMIZERS, key=lambda entry: shared[entry.description_key][0]))
    raise KeyError(f"unknown optimizer profile: {profile}")


def optimizer_groups(profile: str) -> list[dict[str, Any]]:
    entries = optimizer_entries(profile)
    groups: list[dict[str, Any]] = []
    for group_key in (
        GROUP_BASELINE,
        GROUP_STABLE,
        GROUP_FAST,
        GROUP_AUTOLR,
        GROUP_MATRIX,
    ):
        options = []
        for entry in entries:
            if entry.group_key != group_key:
                continue
            option = {
                "v": entry.selector,
                "l": entry.label,
                "dk": entry.description_key,
            }
            if entry.train_group is not None:
                option["group"] = list(entry.train_group) if isinstance(entry.train_group, tuple) else entry.train_group
            options.append(option)
        if options:
            groups.append({"label_key": group_key, "options": options})
    return groups


def optimizer_selectors(profile: str) -> frozenset[str]:
    return frozenset(entry.selector for entry in optimizer_entries(profile))


def optimizer_beta_lengths(profile: str) -> dict[str, set[int]]:
    return {
        entry.selector: {entry.beta_arity}
        for entry in optimizer_entries(profile)
        if entry.beta_arity is not None
    }


def optimizer_beta_hint_map(profile: str) -> dict[str, str]:
    return {
        entry.selector: entry.beta_hint_key
        for entry in optimizer_entries(profile)
        if entry.beta_hint_key is not None
    }


def optimizer_eps_selectors(profile: str) -> frozenset[str]:
    return frozenset(
        entry.selector for entry in optimizer_entries(profile) if entry.supports_eps
    )


def internal_scheduler_selectors(profile: str) -> frozenset[str]:
    return frozenset(
        entry.selector
        for entry in optimizer_entries(profile)
        if entry.scheduler_owner == "internal"
    )


def _learning_rate_default_rules(profile: str) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    for selectors, rates in OPTIMIZER_LEARNING_RATES.items():
        for selector in selectors:
            if selector in PRODIGY_OPTIMIZERS:
                continue
            if profile == SD_SCRIPTS_PROFILE:
                # 前端优先采用第一条匹配规则，模型专用值须排在通用值之前。
                for model, value in rates.items():
                    if model in ("all", SD_SCRIPTS_PROFILE, KREA2_PROFILE):
                        continue
                    when: list[dict[str, Any]] = [
                        {"key": "optimizer_type", "eq": selector},
                        {"key": "model_train_type", "eq": model},
                    ]
                    if selector == ADAFACTOR_OPTIMIZER_TYPE:
                        when.append({"key": "adafactor_relative_step", "eq": False})
                    rules.append({"when": when, "value": value})
            value = rates.get(profile, rates.get("all"))
            if value is not None:
                name = KREA2_OPTIMIZER_SELECTORS.get(selector, selector) if profile == KREA2_PROFILE else selector
                rules.append({"when": {"key": "optimizer_type", "eq": name}, "value": value})
    return rules


def _sd_argument_default_rules(key: str, selectors: tuple[str, ...]) -> list[dict[str, Any]]:
    # 项目推荐值优先。界面独立指定选择器和顺序，避免引入 Krea 专用别名。
    defaults = OPTIMIZER_ARGUMENT_DEFAULTS[key]
    if key == "betas":
        defaults = defaults | PROJECT_BETAS_OVERRIDES
    elif key == "weight_decay":
        defaults = defaults | PROJECT_WEIGHT_DECAY_OVERRIDES
    rules: list[dict[str, Any]] = []
    for selector in selectors:
        value = defaults[selector]
        if key == "betas":
            value = ", ".join(map(str, value))
        elif key == "eps":
            value = str(value).replace("e-0", "e-")
        else:
            value = float(value)
        rules.append({"when": {"key": "optimizer_type", "eq": selector}, "value": value})
    return rules


_ADAMW_SELECTORS = ("AdamW", "AdamW8bit", "PagedAdamW8bit")
_LION_SELECTORS = ("Lion", "Lion8bit", "PagedLion8bit")
_SCHEDULEFREE_SELECTORS = (ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE, RADAM_SCHEDULEFREE_OPTIMIZER_TYPE)
_PRODIGY_SELECTORS = (PRODIGY_OPTIMIZER_TYPE, PRODIGYPLUS_OPTIMIZER_TYPE)
_AUTOMAGIC_SELECTORS = (
    AUTOMAGIC_OPTIMIZER_TYPE,
    AUTOMAGIC4_OPTIMIZER_TYPE,
    AUTOMAGIC5_OPTIMIZER_TYPE,
)

SD_OPTIMIZER_DEFAULT_RULES: dict[str, list[dict[str, Any]]] = {
    "learning_rate": _learning_rate_default_rules(SD_SCRIPTS_PROFILE),
    "betas": _sd_argument_default_rules("betas", (
        *_ADAMW_SELECTORS, *_LION_SELECTORS, CAME_OPTIMIZER_TYPE, STABLE_ADAMW_OPTIMIZER_TYPE,
        ADOPT_OPTIMIZER_TYPE, EMOSENS_OPTIMIZER_TYPE, *_SCHEDULEFREE_SELECTORS, *_PRODIGY_SELECTORS,
        ADAN_OPTIMIZER_TYPE, MARS_OPTIMIZER_TYPE, LORARITE_OPTIMIZER_TYPE, SOAP_OPTIMIZER_TYPE,
    )),
    "eps": _sd_argument_default_rules("eps", (
        *_ADAMW_SELECTORS, STABLE_ADAMW_OPTIMIZER_TYPE, ADOPT_OPTIMIZER_TYPE, EMOSENS_OPTIMIZER_TYPE,
        *_SCHEDULEFREE_SELECTORS, *_PRODIGY_SELECTORS, *_AUTOMAGIC_SELECTORS, MUON_OPTIMIZER_TYPE,
        ADAN_OPTIMIZER_TYPE, MARS_OPTIMIZER_TYPE, LORARITE_OPTIMIZER_TYPE, SOAP_OPTIMIZER_TYPE,
    )),
    "weight_decay": _sd_argument_default_rules("weight_decay", (
        *_ADAMW_SELECTORS, *_LION_SELECTORS, *_PRODIGY_SELECTORS, ADAFACTOR_OPTIMIZER_TYPE,
        CAME_OPTIMIZER_TYPE, STABLE_ADAMW_OPTIMIZER_TYPE, ADOPT_OPTIMIZER_TYPE, *_SCHEDULEFREE_SELECTORS,
        *_AUTOMAGIC_SELECTORS, EMOSENS_OPTIMIZER_TYPE, MUON_OPTIMIZER_TYPE, ADAN_OPTIMIZER_TYPE,
        MARS_OPTIMIZER_TYPE, LORARITE_OPTIMIZER_TYPE, LORA_MUON_OPTIMIZER_TYPE, SOAP_OPTIMIZER_TYPE,
    )),
}

KREA2_OPTIMIZER_DEFAULT_RULES: dict[str, list[dict[str, Any]]] = {
    "learning_rate": _learning_rate_default_rules(KREA2_PROFILE),
}
