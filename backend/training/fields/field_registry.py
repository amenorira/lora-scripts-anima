"""
训练字段注册表 — Single Source of Truth

统一管理所有训练参数的元数据：类型、默认值、所属分类、i18n key、
是否传递给 sd-scripts、条件显示规则、训练类型适用性、自动填值规则等。
前后端共享此定义。

与 Musubi 语义一致的基础控件复用 shared_fields；默认值和适用范围仍由各训练配置定义。
前端通过 /api/fields 读取这里的字段定义。
合并参数、网络映射和跨字段约束仍需同步相应配置契约。
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from backend.constants import DEFAULT_ANIMA_DIT
from backend.training.core_registry import PROFILES
from backend.training.fields.lycoris_layout import apply_lycoris_panel_layout
from backend.training.fields.shared_fields import quality_prompt_fields, shared_training_field, show_if_one_of
from backend.training.config.metrics_config import training_metric_fields

from backend.training.config.optimizer_contracts import (
    ADAFACTOR_OPTIMIZER_TYPE,
    ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE,
    ADAN_OPTIMIZER_TYPE,
    ADOPT_OPTIMIZER_TYPE,
    AUTOMAGIC_BETA2_DEFAULT,
    AUTOMAGIC_MAX_LR_DEFAULT_TEXT,
    AUTOMAGIC_OPTIMIZER_TYPE,
    AUTOMAGIC4_OPTIMIZER_TYPE,
    AUTOMAGIC5_OPTIMIZER_TYPE,
    AUTOMAGIC5_BETA1_DEFAULT,
    AUTOMAGIC5_MOVE_DECAY_DEFAULT,
    AUTOMAGIC5_SNR_DECAY_DEFAULT,
    AUTOMAGIC5_LR_RATE_DEFAULT,
    AUTOMAGIC5_DIR_DECAY_DEFAULT,
    BASE_LEARNING_RATE,
    CAME_OPTIMIZER_TYPE,
    EMOSENS_OPTIMIZER_TYPE,
    FORM_ARGUMENTS,
    FOREACH_OPTIMIZERS,
    FOREACH_FORM_VALUES,
    INVERSE_SQRT_TIMESCALE_DEFAULT,
    LORA_MUON_OPTIMIZER_TYPE,
    LORARITE_OPTIMIZER_TYPE,
    MARS_OPTIMIZER_TYPE,
    MUON_OPTIMIZER_TYPE,
    PRODIGY_OPTIMIZER_TYPE,
    PRODIGY_LR_FACTOR,
    PRODIGYPLUS_OPTIMIZER_TYPE,
    RADAM_SCHEDULEFREE_OPTIMIZER_TYPE,
    SCHEDULEFREE_WARMUP_DEFAULT,
    SOAP_MAX_PRECONDITION_DIM_DEFAULT,
    SOAP_OPTIMIZER_TYPE,
    STABLE_ADAMW_OPTIMIZER_TYPE,
    OPTIMIZER_ARGUMENT_DEFAULTS,
)
from backend.training.fields.optimizer_metadata import (
    SD_OPTIMIZER_AUTO_VALUES,
    SD_SCRIPTS_PROFILE,
    optimizer_beta_hint_map,
    optimizer_eps_selectors,
    optimizer_groups,
)


# ═══════════════════════════════════════════════════════════════
# 字段定义
# ═══════════════════════════════════════════════════════════════
#
# 每个字段的元数据：
#   key        — 字段名（对应 sd-scripts 参数名）
#   type       — 输入类型: text, number, toggle, select, textarea, stepper
#   default    — 默认值
#   section    — 所属分组: model, network, training, optimizer, regularization,
#                performance, save, caption, preview
#   desc_key   — i18n 描述键
#   target     — "toml"（传入 sd-scripts）, "ui"（仅 UI）, "merged"（UI 输入合并后传入）
#   role       — 文件选择器类型（可选）: file-model, file-folder, file-model-saved
#   options    — select 选项列表（可选）
#   quick_actions — 数值框前的快捷赋值按钮：
#                   {"label": "½ dim", "source": "network_dim", "factor": 0.5}
#                   或 {"label": "+8", "source": "network_dim", "offset": 8}
#                   或 {"label": "32", "value": 32}；仅点击时赋值，遵守当前字段约束。
#   show_if    — 条件显示（可选）: {"key": "...", "eq": ...} 或 {"key": "...", "neq": ...}
#                可带 "_or" 键表示多值匹配任一。
#                多条件 AND：传 list[dict]，所有条件同时成立才显示。
#   show_if_any — 条件显示（可选，OR-of-ANDs）: list[list[dict]]，外层 OR、内层 AND。
#                任一内层 AND 组全部成立即显示。用于"原生模块 OR (lycoris + 特定 algo)"
#                这类跨两个字段的复合条件。show_if 与 show_if_any 互斥。
#   nested     — 条件字段是否显示为父字段的缩进子项（可选，默认 true）。
#   hint_key   — 提示文本 i18n 键（可选）
#   hint_key_by — 按另一个字段当前值选择提示文本：
#                 {"key": "optimizer_type", "values": {"AdamW": "field.someHint"}}
#   step       — number 步长（可选）
#   min        — 最小值（可选）
#   max        — 最大值（可选）
#   hidden     — 是否隐藏（可选）
#   readonly   — 静态只读（可选）。用于展示由应用自动管理、不可手工覆盖的值。
#   group      — 所属训练类型: "all" / "sdxl" / "anima" / "diT", 列表表示多选
#                None 或 "all" 表示所有类型通用。前端根据 model_train_type 过滤显示。
#   auto_value — 自动填值规则（可选）: [{"watch": "key", "when": "val", "set": new_val}, ...]
#                set 为 null 表示恢复默认值。
#                set_if_default 为 true 时，仅在目标字段来源仍为默认值或自动推荐时更新。
#   omit_default — 默认值省略（可选，默认 false）。仅当 registry default == sd-scripts
#                  argparse default 时才可标记 True：前端在值==default 时不传给
#                  sd-scripts、不在 TOML 预览显示，输入框以淡色 placeholder 提示默认值。
#                  有意差异字段（learning_rate/mixed_precision/cache_* 等）禁止标记，
#                  否则不传会让 sd-scripts 用它自己的默认值，训练行为改变。

LYCORIS_COMMON_ARG_MAP = {
    "conv_dim": "conv_dim", "conv_alpha": "conv_alpha", "lokr_factor": "factor",
    "rank_dropout": "rank_dropout", "module_dropout": "module_dropout", "use_tucker": "use_tucker",
}
LYCORIS_KOHYA_ONLY_ARG_MAP = {
    "use_scalar": "use_scalar", "decompose_both": "decompose_both",
    "full_matrix": "full_matrix", "train_norm": "train_norm", "dropout": "dropout",
}
LYCORIS_KOHYA_SPECIFIC_ARG_MAP = {
    "lycoris_algo": "algo", "lycoris_preset": "preset", "dora_wd": "dora_wd",
    "bypass_mode": "bypass_mode", "rs_lora": "rs_lora",
    "unbalanced_factorization": "unbalanced_factorization",
    "wd_on_output": "wd_on_output", "train_llm_adapter": "train_llm_adapter",
}
_NETWORK_ARG_MAP = {**LYCORIS_COMMON_ARG_MAP, **LYCORIS_KOHYA_ONLY_ARG_MAP, **LYCORIS_KOHYA_SPECIFIC_ARG_MAP}
NATIVE_NETWORK_ARG_MAP = {
    module: {key: _NETWORK_ARG_MAP[key] for key in keys}
    for module, keys in {
        "networks.lora": ("conv_dim", "conv_alpha", "rank_dropout", "module_dropout"),
        "networks.lora_anima": ("rank_dropout", "module_dropout", "train_llm_adapter"),
        "networks.lora_generic": ("rank_dropout", "module_dropout"),
        "networks.loha": ("conv_dim", "conv_alpha", "rank_dropout", "module_dropout", "use_tucker", "train_llm_adapter"),
        "networks.lokr": (*LYCORIS_COMMON_ARG_MAP, "train_llm_adapter"),
    }.items()
}

LORAPLUS_NETWORK_MODULES = (
    "networks.lora",
    "networks.lora_anima",
    "networks.lora_generic",
    "networks.loha",
    "networks.lokr",
)
# lycoris.kohya 仅 LoCon（algo=lora）真正生效：kohya.py prepare_optimizer_params
# 按 "lora_up" in name 分 plus 组，只有 LoCon 参数名（lora_up/lora_down/lora_mid）
# 含该子串；loha/lokr 全部落入普通组，比率静默无效。
LORAPLUS_LYCORIS_ALGOS = ("lora",)
LORAPLUS_RATIO_KEYS = (
    "loraplus_lr_ratio",
    "loraplus_unet_lr_ratio",
    "loraplus_text_encoder_lr_ratio",
)
LORAPLUS_INCOMPATIBLE_OPTIMIZERS = (
    PRODIGY_OPTIMIZER_TYPE,
    PRODIGYPLUS_OPTIMIZER_TYPE,
    EMOSENS_OPTIMIZER_TYPE,
    # Automagic5 按 param_group 维护独立 LR 池，会破坏 LoRA+ 的固定倍率关系
    AUTOMAGIC5_OPTIMIZER_TYPE,
    # LoRA-RITE 要求参数按 A/B 交替配对；LoRA+ 的分组学习率会破坏该前提
    LORARITE_OPTIMIZER_TYPE,
    # LoRA-Muon 使用单一矩阵更新路径，无法保留 LoRA+ 的分组学习率
    LORA_MUON_OPTIMIZER_TYPE,
)

# AdaLN 调制层（Anima 专属）：上游默认经排除正则剔出 LoRA（lora_anima.py:254 追加
# .*(_modulation|_norm|_embedder|final_layer).*；loha/lokr 经 network_base.py 的 Anima
# ArchConfig 继承同一排除）。UI 开关由 adapter 注入 include_patterns 强制豁免排除，
# 三个模块的 include/exclude 机制一致（均对 original_name 做 fullmatch）。
ADALN_INCLUDE_MODULES = (
    "networks.lora_anima",
    "networks.loha",
    "networks.lokr",
)
ADALN_INCLUDE_PATTERN = r".*(adaln_modulation_cross_attn|adaln_modulation_mlp|adaln_modulation_self_attn).*"
MLP_EXCLUDE_MODULES = (
    "networks.lora_anima",
    "networks.lora_generic",
    "networks.loha",
    "networks.lokr",
)
MLP_CONTROL_MODULES = (*MLP_EXCLUDE_MODULES, "lycoris.kohya")
ANIMA_MLP_EXCLUDE_PATTERN = r"^blocks\.\d+\.mlp\..*"
MOSS_MLP_EXCLUDE_PATTERN = r"^layers\.\d+\.proj\.ffn_.*"
MLP_EXCLUDE_PATTERNS = {
    "anima-lora": ANIMA_MLP_EXCLUDE_PATTERN,
    "moss-image-lora": MOSS_MLP_EXCLUDE_PATTERN,
}
LYCORIS_ANIMA_MLP_EXCLUDE = r"^blocks\.\d+\.mlp(\.|$)"
LYCORIS_ANIMA_MLP_PRESETS = (
    "full",
    "full-lin",
    "attn-mlp",
    "unet-only",
    "unet-transformer-only",
)
LYCORIS_ANIMA_BASE_EXCLUDES = (r"^x_embedder\.", r"^t_embedder\.", r"^final_layer\.")
LYCORIS_ANIMA_DEFAULT_EXCLUDES = (*LYCORIS_ANIMA_BASE_EXCLUDES, r".*_modulation.*")


def loraplus_applies(network_module: str | None, lycoris_algo: str | None = None) -> bool:
    """LoRA+ 是否对当前网络模块/算法真正生效（registry/adapter/validation 唯一口径）。

    原生模块由 sd-scripts 各自实现；lycoris.kohya 仅 LoCon 命中上游 "lora_up" 分组。
    """
    if network_module in LORAPLUS_NETWORK_MODULES:
        return True
    return (
        network_module == "lycoris.kohya"
        and (lycoris_algo or "lora") in LORAPLUS_LYCORIS_ALGOS
    )


def _loraplus_show_if() -> list[list[dict[str, Any]]]:
    """enable_loraplus 显隐：原生模块单条件组 + lycoris.kohya 且 algo=lora。"""
    groups = [
        [{"key": "network_module", "eq": module}]
        for module in LORAPLUS_NETWORK_MODULES
    ]
    groups.append(
        [
            {"key": "network_module", "eq": "lycoris.kohya"},
            {"key": "lycoris_algo", "eq": "lora"},
        ]
    )
    return groups


def _loraplus_ratio_show_if() -> list[list[dict[str, Any]]]:
    groups = [
        [
            {"key": "enable_loraplus", "eq": True},
            {"key": "network_module", "eq": module},
        ]
        for module in LORAPLUS_NETWORK_MODULES
    ]
    groups.append(
        [
            {"key": "enable_loraplus", "eq": True},
            {"key": "network_module", "eq": "lycoris.kohya"},
            {"key": "lycoris_algo", "eq": "lora"},
        ]
    )
    return groups


def _loraplus_auto_disable_rules() -> list[dict[str, Any]]:
    rules = [
        {"watch": "optimizer_type", "when": optimizer, "set": False}
        for optimizer in LORAPLUS_INCOMPATIBLE_OPTIMIZERS
    ]
    rules.append(
        {
            "watch": {
                "optimizer_type": ADAFACTOR_OPTIMIZER_TYPE,
                "adafactor_relative_step": True,
            },
            "set": False,
        }
    )
    rules.append(
        {
            "watch": {
                "optimizer_type": ADAFACTOR_OPTIMIZER_TYPE,
                "adafactor_warmup_init": True,
            },
            "set": False,
        }
    )
    return rules


def _loraplus_readonly_conditions() -> list[dict[str, Any] | list[dict[str, Any]]]:
    conditions: list[dict[str, Any] | list[dict[str, Any]]] = [
        {"key": "optimizer_type", "eq": optimizer}
        for optimizer in LORAPLUS_INCOMPATIBLE_OPTIMIZERS
    ]
    conditions.append(
        [
            {"key": "optimizer_type", "eq": ADAFACTOR_OPTIMIZER_TYPE},
            {"key": "adafactor_relative_step", "eq": True},
        ]
    )
    conditions.append(
        [
            {"key": "optimizer_type", "eq": ADAFACTOR_OPTIMIZER_TYPE},
            {"key": "adafactor_warmup_init", "eq": True},
        ]
    )
    return conditions


_AUTOMAGIC_V34_TYPES = (
    AUTOMAGIC_OPTIMIZER_TYPE,
    AUTOMAGIC4_OPTIMIZER_TYPE,
)
_AUTOMAGIC_TYPES = (
    *_AUTOMAGIC_V34_TYPES,
    AUTOMAGIC5_OPTIMIZER_TYPE,
)
_SD_OPTIMIZER_SELECTORS = tuple(
    entry["v"]
    for group in optimizer_groups(SD_SCRIPTS_PROFILE)
    for entry in group["options"]
)
_SD_BETA_HINTS = optimizer_beta_hint_map(SD_SCRIPTS_PROFILE)
_SD_EPS_OPTIMIZERS = optimizer_eps_selectors(SD_SCRIPTS_PROFILE)


FIELDS: list[dict[str, Any]] = [
# ── Model ──
{"key": "model_train_type", "type": "select", "default": "sdxl-lora", "section": "model", "desc_key": "field.model_train_type", "target": "ui", "hidden": True, "options": [{"v": "sdxl-lora", "l": "SDXL LoRA", "dk": "opt.model_train_type_sdxl-lora"}, {"v": "anima-lora", "l": "Anima LoRA", "dk": "opt.model_train_type_anima-lora"}, {"v": "krea2-lora", "l": "Krea 2 LoRA", "dk": "opt.model_train_type_krea2-lora"}]},
# 三个底模路径默认指向环境管理页可下载的 Anima 核心文件（见 tools/download_models.py）。
# Anima 用户下载后即可直接开训；SDXL 底模由用户选择，VAE 留空使用底模内置权重。
{"key": "pretrained_model_name_or_path", "type": "text", "default": DEFAULT_ANIMA_DIT, "default_by_group": {"sdxl": ""}, "section": "model", "desc_key": "field.pretrained_model_name_or_path", "target": "toml", "role": "file-model", "required": True},
{"key": "vae", "type": "text", "default": "./models/qwen_image_vae.safetensors", "default_by_group": {"sdxl": ""}, "section": "model", "desc_key": "field.vae", "target": "toml", "role": "file-model", "requiredGroups": ["anima"]},
{"key": "qwen3", "type": "text", "default": "./models/qwen_3_06b_base.safetensors", "section": "model", "desc_key": "field.qwen3", "hint_key": "field.qwen3Hint", "target": "toml", "role": "file-model", "group": "anima", "required": True},
{"key": "train_data_dir", "type": "text", "default": "./train", "section": "model", "desc_key": "field.train_data_dir", "target": "toml", "role": "file-folder", "required": True},
# ── 正则化数据（DreamBooth 正则）──
# sd-scripts 侧：train_network.py:942 经 generate_dreambooth_subsets_config_by_subdirs 把 reg_data_dir 子目录
# 生成 is_reg=True 的 subset，loss 按 prior_loss_weight 加权（library/dataset.py:1016）。
# 开关关闭时字段不可见 → 不进 TOML，行为与不填完全一致；目录须为独立目录，不能混入训练目录
# （*_reg 文件夹放在训练目录里会被当作普通训练子集，见 config_util.py extract_dreambooth_params）。
# prior_loss_weight 与 reg_data_dir 同槽展示（开开关即可见），不放进"正则化与损失"折叠区。
{"key": "enable_reg_data", "type": "toggle", "default": False, "section": "model", "desc_key": "field.enable_reg_data", "hint_key": "field.enable_reg_dataHint", "target": "ui"},
{"key": "reg_data_dir", "type": "text", "default": "", "section": "model", "desc_key": "field.reg_data_dir", "hint_key": "field.reg_data_dirHint", "target": "toml", "role": "file-folder", "omit_default": True, "show_if": {"key": "enable_reg_data", "eq": True}},
{"key": "prior_loss_weight", "type": "number", "default": 1.0, "section": "model", "desc_key": "field.prior_loss_weight", "hint_key": "field.prior_loss_weightHint", "target": "toml", "min": 0, "step": 0.1, "show_if": {"key": "enable_reg_data", "eq": True}, "omit_default": True},
shared_training_field('resume', default="", target="toml"),
{"key": "resolution", "type": "text", "default": "1024,1024", "section": "model", "desc_key": "field.resolution", "target": "toml", "hint_key": "field.resolutionHint", "required": True},
shared_training_field('enable_bucket', default=True, target="toml"),
shared_training_field('bucket_no_upscale', default=True, target="toml"),
{"key": "min_bucket_reso", "type": "number", "default": 256, "section": "model", "desc_key": "field.min_bucket_reso", "target": "toml", "min": 64, "step": 64, "show_if": {"key": "enable_bucket", "eq": True}, "omit_default": True},
{"key": "max_bucket_reso", "type": "number", "default": 2048, "section": "model", "desc_key": "field.max_bucket_reso", "target": "toml", "min": 256, "step": 64, "show_if": {"key": "enable_bucket", "eq": True}},
{"key": "bucket_reso_steps", "type": "number", "default": 32, "default_by_group": {"anima": 16}, "section": "model", "desc_key": "field.bucket_reso_steps", "target": "toml", "min": 16, "step": 16, "constraints_by_group": {"sdxl": {"min": 32, "step": 32}, "anima": {"min": 16, "step": 16}}, "show_if": {"key": "enable_bucket", "eq": True}, "hint_key": "field.bucket_reso_stepsHint"},
# 图像增强与分桶参数相邻，但关闭分桶时仍可用。随机裁剪与两种图像缓存互斥。
{"key": "flip_aug", "type": "toggle", "default": False, "section": "model", "desc_key": "field.flip_aug", "hint_key": "field.flip_augHint", "target": "toml", "omit_default": True},
{"key": "random_crop", "type": "toggle", "default": False, "section": "model", "desc_key": "field.random_crop", "hint_key": "field.random_cropHint", "target": "toml", "omit_default": True},
{"key": "v_parameterization", "type": "toggle", "default": False, "section": "model", "desc_key": "field.v_parameterization", "hint_key": "field.v_parameterizationHint", "target": "toml", "group": "sdxl"},
# 与 v_parameterization 属于同一训练目标设置；保留条件显示，但不作为缩进子项。
{"key": "zero_terminal_snr", "type": "toggle", "default": False, "section": "model", "desc_key": "field.zero_terminal_snr", "target": "toml", "group": "sdxl", "show_if": {"key": "v_parameterization", "eq": True}, "nested": False, "omit_default": True},
# ── Network ──
# 通用基础参数在前（对所有 module 生效）；network_module 作为"算法开关"置于其后。
# show_if 子参数紧随触发源展开（A1 重排），按层级缩进渲染，不引入额外的分组盒子。
{"key": "network_train_unet_only", "type": "toggle", "default": True, "section": "network", "desc_key": "field.network_train_unet_only", "hint_key": "field.trainingScopeHint", "target": "toml"},
{"key": "network_train_text_encoder_only", "type": "toggle", "default": False, "section": "network", "desc_key": "field.network_train_text_encoder_only", "target": "toml", "omit_default": True},
shared_training_field('network_dim',
    default=32,
    hint_key_by={"key": "optimizer_type", "values": {LORA_MUON_OPTIMIZER_TYPE: "field.network_dimHint_lora_muon"}},
    target="toml",
),
shared_training_field('network_alpha',
    default=32,
    hint_key_by={"key": "optimizer_type", "values": {LORA_MUON_OPTIMIZER_TYPE: "field.network_alphaHint_lora_muon"}},
    target="toml",
),
{"key": "network_weights", "type": "text", "default": "", "section": "network", "desc_key": "field.network_weights", "hint_key": "field.network_weightsHint", "target": "toml", "role": "file-model-saved"},
{"key": "dim_from_weights", "type": "toggle", "default": False, "section": "network", "desc_key": "field.dim_from_weights", "target": "toml", "show_if": {"key": "network_weights", "neq": ""}, "hint_key": "field.dim_from_weightsHint"},
# network_dropout 是 train_network.py 顶层 CLI（:1930），对所有 module 自动经 neuron_dropout= 兜底传入
# create_network（train_network.py:1081-1093）。四个原生模块签名一致均消费 neuron_dropout
# （lora.py:423 / lora_anima.py:232 / loha.py:406 / lokr.py:400）。LyCORIS 与下方专用 dropout 同槽
# （train_network.py:1081 "dropout in net_kwargs" 检测：专用 dropout 在 network_args 中先占槽 → network_dropout 不再注入）。
# 故为顶层 Network 参数，不带 show_if（与 network_dim/network_alpha 同级），对所有模块可见。
shared_training_field('network_dropout', default=0, target="toml"),
# ── 算法开关：network_module（选不同模块后，下列子参数紧随其后展开）──
{"key": "network_module", "type": "select", "default": "networks.lora", "section": "network", "desc_key": "field.network_module", "target": "toml", "doc_slug": "network-parameters", "doc_anchor": "algorithms", "options": [{"v": "networks.lora_anima", "l": "networks.lora_anima", "dk": "opt.network_module_networks_lora_anima", "group": "anima"}, {"v": "networks.lora", "l": "networks.lora", "dk": "opt.network_module_networks_lora", "group": "sdxl"}, {"v": "networks.loha", "l": "networks.loha", "dk": "opt.network_module_networks_loha"}, {"v": "networks.lokr", "l": "networks.lokr", "dk": "opt.network_module_networks_lokr"}, {"v": "lycoris.kohya", "l": "lycoris.kohya", "dk": "opt.network_module_lycoris_kohya"}]},
    # ── 平级开关（nested: False）：与 network_module 同级渲染，仅显隐与其联动 ──
    # 主干 Block 的 MLP / FFN 层默认训练；关闭后仅排除主干 Block 内 MLP，
    # 不影响 AdaLN 调制层、LLM Adapter 或文本编码器。
    {"key": "train_mlp", "type": "toggle", "default": True, "omit_default": True, "section": "network", "desc_key": "field.train_mlp", "target": "ui", "group": ["anima", "moss_image"], "nested": False, "show_if": show_if_one_of("network_module", MLP_CONTROL_MODULES), "hint_key": "field.train_mlpHint"},
    # AdaLN 调制层（Anima 专属，见上方 ADALN_* 常量注释）。lycoris.kohya 的 Anima
    # 路径未验证，不在支持集合内。
    {"key": "train_adaln", "type": "toggle", "default": False, "section": "network", "desc_key": "field.train_adaln", "target": "ui", "group": "anima", "nested": False, "show_if": show_if_one_of("network_module", ADALN_INCLUDE_MODULES), "hint_key": "field.train_adalnHint", "doc_slug": "adaln", "doc_anchor": "overview"},
    # LoRA+ 通过 network_args 传递。UI 开关控制是否生成下列三个
    # sd-scripts 原生参数；支持面与各 network module 的 create_network 实现保持一致。
    {"key": "enable_loraplus", "type": "toggle", "default": False, "section": "network", "desc_key": "field.enable_loraplus", "target": "ui", "nested": False, "show_if_any": _loraplus_show_if(), "layout_parent": "network_module", "hint_key": "field.enable_loraplusHint", "auto_value": _loraplus_auto_disable_rules(), "readonly_if_any": _loraplus_readonly_conditions(), "readonly_reason_key": "field.enable_loraplus_optimizerLocked", "doc_slug": "lora-plus", "doc_anchor": "overview"},
    # 三个比率项的 show_if_any 每组末位是 network_module，不显式 layout_parent 会被
    # 归到 network_module 下；这里显式挂到 enable_loraplus 作为其子项。
    {"key": "loraplus_lr_ratio", "type": "number", "default": 2.0, "section": "network", "desc_key": "field.loraplus_lr_ratio", "target": "ui", "min": 1.0, "step": 0.5, "layout_parent": "enable_loraplus", "show_if_any": _loraplus_ratio_show_if(), "hint_key": "field.loraplus_lr_ratioHint", "hint_key_by": {"key": "network_module", "values": {"networks.lora": "field.loraplus_lr_ratioHint_standard_lora", "networks.lora_anima": "field.loraplus_lr_ratioHint_standard_lora", "networks.lora_generic": "field.loraplus_lr_ratioHint_standard_lora"}}, "doc_slug": "lora-plus", "doc_anchor": "loraplus-lr-ratio"},
    {"key": "loraplus_unet_lr_ratio", "type": "number", "default": "", "section": "network", "desc_key": "field.loraplus_unet_lr_ratio", "target": "ui", "min": 1.0, "step": 0.5, "layout_parent": "enable_loraplus", "show_if_any": _loraplus_ratio_show_if(), "hint_key": "field.loraplus_unet_lr_ratioHint", "doc_slug": "lora-plus", "doc_anchor": "loraplus-unet-lr-ratio"},
    {"key": "loraplus_text_encoder_lr_ratio", "type": "number", "default": "", "section": "network", "desc_key": "field.loraplus_text_encoder_lr_ratio", "target": "ui", "min": 1.0, "step": 0.5, "layout_parent": "enable_loraplus", "show_if_any": _loraplus_ratio_show_if(), "hint_key": "field.loraplus_text_encoder_lr_ratioHint", "doc_slug": "lora-plus", "doc_anchor": "loraplus-text-encoder-lr-ratio"},
    # lycoris.kohya 算法选择器 + 预设：作为 network_module 的第 1、2 个子参数紧随其后展开，
    # 其余 lycoris 子参数一律按 show_if 挂到 network_module / lycoris_algo 下做层级缩进。
    {"key": "lycoris_algo", "type": "select", "default": "lora", "section": "network", "desc_key": "field.lycoris_algo", "target": "ui", "show_if": {"key": "network_module", "eq": "lycoris.kohya"}, "doc_slug": "network-parameters", "doc_anchor": "algorithms", "options": [{"v": "lora", "l": "LoCon", "dk": "opt.lycoris_algo_locon"}, {"v": "loha", "l": "LoHa", "dk": "opt.lycoris_algo_loha"}, {"v": "lokr", "l": "LoKr", "dk": "opt.lycoris_algo_lokr"}]},
    {"key": "lycoris_preset", "type": "select", "default": "full", "section": "network", "desc_key": "field.lycoris_preset", "target": "ui", "show_if": {"key": "network_module", "eq": "lycoris.kohya"}, "options": [{"v": "full", "l": "full", "dk": "opt.lycoris_preset_full"}, {"v": "full-lin", "l": "full-lin", "dk": "opt.lycoris_preset_full_lin"}, {"v": "attn-mlp", "l": "attn-mlp", "dk": "opt.lycoris_preset_attn_mlp"}, {"v": "attn-only", "l": "attn-only", "dk": "opt.lycoris_preset_attn_only", "group": "sdxl"}, {"v": "unet-only", "l": "unet-only", "dk": "opt.lycoris_preset_unet_only"}, {"v": "unet-transformer-only", "l": "unet-transformer-only", "dk": "opt.lycoris_preset_unet_transformer"}, {"v": "unet-convblock-only", "l": "unet-convblock-only", "dk": "opt.lycoris_preset_unet_convblock", "group": "sdxl"}]},
    # lycoris_anima_sd_default / lycoris_anima_train_adaln：只在 attn-mlp 预设下生效的
    # 范围细化（两个 Toggle，后者嵌套前者）。语义与 sd-scripts 原生 lora_anima 的
    # 默认排除（.*(_modulation|_norm|_embedder|final_layer).*，lora_anima.py:253-254）
    # 及 train_adaln 的 include 豁免一致，用户心智与主界面开关对齐。
    {"key": "lycoris_anima_sd_default", "type": "toggle", "default": False, "section": "network", "desc_key": "field.lycoris_anima_sd_default", "target": "ui", "group": "anima", "show_if": [{"key": "network_module", "eq": "lycoris.kohya"}, {"key": "lycoris_preset", "eq": "attn-mlp"}], "hint_key": "field.lycoris_anima_sd_defaultHint", "omit_default": True},
    {"key": "lycoris_anima_train_adaln", "type": "toggle", "default": False, "section": "network", "desc_key": "field.lycoris_anima_train_adaln", "target": "ui", "group": "anima", "show_if": [{"key": "network_module", "eq": "lycoris.kohya"}, {"key": "lycoris_preset", "eq": "attn-mlp"}, {"key": "lycoris_anima_sd_default", "eq": True}], "hint_key": "field.lycoris_anima_train_adalnHint", "doc_slug": "adaln", "doc_anchor": "settings", "omit_default": True},
    # lycoris_kernel_backend：LyCORIS 融合内核后端。vendor 经 LYCORIS_KERNEL_BACKEND
    # 环境变量读取（kernels/dispatch.py:58 / select.py:78）。
    # /run 路由将 UI 字段传入训练子进程的环境变量。
    # 不可用后端由探测函数回退 auto 并提示（与 attn_mode 降级同模式）。
    shared_training_field('lycoris_kernel_backend', default="auto", target="ui"),
    # conv_dim/conv_alpha（LoCon：给 3x3 Conv2d 单独设秩）支持面：
    #   networks.lora 完整支持（lora.py:435 读取 / 939-957 create_modules 对 3x3 Conv2d 启用 conv_lora_dim）；
    #   networks.loha / networks.lokr 同样读取；lycoris.kohya 通用（kohya.py:42-43）。
    #   networks.lora_anima 不支持（create_network 不读 conv_dim，create_modules Linear/Conv2d 共用 lora_dim）。
    {"key": "conv_dim", "type": "number", "section": "network", "desc_key": "field.conv_dim", "target": "ui", "min": 0, "show_if": {"key": "network_module", "eq": "networks.lora", "_or": ["networks.loha", "networks.lokr", "lycoris.kohya"]}, "hint_key": "field.conv_dimHintNative", "hint_key_panel": "field.conv_dimHint"},
    {"key": "conv_alpha", "type": "number", "section": "network", "desc_key": "field.conv_alpha", "target": "ui", "min": 0, "show_if": {"key": "network_module", "eq": "networks.lora", "_or": ["networks.loha", "networks.lokr", "lycoris.kohya"]}, "hint_key": "field.conv_alphaHintNative", "hint_key_panel": "field.conv_alphaHint"},
    # lokr_factor → sd-scripts factor：仅 LoKr 算法消费（vendor lokr.py 读 kwargs["factor"]；
    # vendor loha.py 不读；lycoris 仅 LokrModule.__init__ 有 factor 参数）。
    # 故显示条件为 OR-of-ANDs：原生 networks.lokr，或 lycoris.kohya + algo=lokr。
    shared_training_field('lokr_factor',
        default=-1,
        target="ui",
        show_if_any=[[{"key": "network_module", "eq": "networks.lokr"}], [{"key": "network_module", "eq": "lycoris.kohya"}, {"key": "lycoris_algo", "eq": "lokr"}]],
        omit_default=True,
    ),
    # rank_dropout/module_dropout：四个原生模块 + lycoris.kohya 均从 kwargs 读取并消费
    # （lora.py:469-474 / lora_anima.py:40-46 / loha.py:48-53 / lokr.py:48-53 / kohya.py:45-46）。
    # 与 neuron dropout (network_dropout) 为不同正则化手段，可叠加。
    shared_training_field('rank_dropout',
        target="ui",
        show_if={"key": "network_module", "eq": "networks.lora", "_or": ["networks.lora_anima", "networks.loha", "networks.lokr", "lycoris.kohya"]},
        hint_key_by={"key": "lycoris_algo", "values": {"lokr": "field.rank_dropoutHint_lokr"}},
    ),
    shared_training_field('module_dropout',
        target="ui",
        show_if={"key": "network_module", "eq": "networks.lora", "_or": ["networks.lora_anima", "networks.loha", "networks.lokr", "lycoris.kohya"]},
    ),
    # use_tucker：仅 Conv2d 3x3+ 的 Tucker 分解有效。原生 loha/lokr 模块消费；
    # lycoris 仅 LoCon/Loha/Lokr 模块消费。
    # 故显示条件为 OR-of-ANDs：原生 loha/lokr，或 lycoris.kohya + algo∈{lora,loha,lokr}。
    {"key": "use_tucker", "type": "toggle", "default": False, "section": "network", "desc_key": "field.use_tucker", "target": "ui", "show_if_any": [[{"key": "network_module", "eq": "networks.loha"}], [{"key": "network_module", "eq": "networks.lokr"}], [{"key": "network_module", "eq": "lycoris.kohya"}, {"key": "lycoris_algo", "eq": "lora", "_or": ["loha", "lokr"]}]], "hint_key": "field.use_tuckerHintNative", "hint_key_panel": "field.use_tuckerHint", "omit_default": True},
    # lycoris.kohya 其他基础子参数。use_scalar 按算法显示（show_if 末位是 lycoris_algo → 挂其下）
    {"key": "use_scalar", "type": "toggle", "default": False, "section": "network", "desc_key": "field.use_scalar", "target": "ui", "show_if": [{"key": "network_module", "eq": "lycoris.kohya"}, {"key": "lycoris_algo", "eq": "lora", "_or": ["loha", "lokr"]}], "omit_default": True},
    {"key": "decompose_both", "type": "toggle", "default": False, "section": "network", "desc_key": "field.decompose_both", "target": "ui", "show_if": [{"key": "network_module", "eq": "lycoris.kohya"}, {"key": "lycoris_algo", "eq": "lokr"}], "doc_slug": "network-parameters", "doc_anchor": "full-matrix", "omit_default": True},
    {"key": "dropout", "type": "number", "section": "network", "desc_key": "field.lycoris_dropout", "target": "ui", "min": 0, "max": 0.5, "step": 0.01, "show_if": {"key": "network_module", "eq": "lycoris.kohya"}, "hint_key": "field.lycoris_dropoutHint", "hint_key_by": {"key": "lycoris_algo", "values": {"lokr": "field.lycoris_dropoutHint_lokr"}}, "doc_slug": "network-parameters", "doc_anchor": "dropout"},
    # lycoris.kohya 算法子参数：算法特定的挂 lycoris_algo 下（show_if 末位是 lycoris_algo），
    # 对所有算法生效的 train_norm/bypass_mode 挂 network_module 下。
    {"key": "full_matrix", "type": "toggle", "default": False, "section": "network", "desc_key": "field.full_matrix", "target": "ui", "show_if": [{"key": "network_module", "eq": "lycoris.kohya"}, {"key": "lycoris_algo", "eq": "lokr"}], "doc_slug": "network-parameters", "doc_anchor": "full-matrix", "omit_default": True},
    {"key": "train_norm", "type": "toggle", "default": False, "section": "network", "desc_key": "field.train_norm", "target": "ui", "show_if": {"key": "network_module", "eq": "lycoris.kohya"}, "omit_default": True},
    {"key": "dora_wd", "type": "toggle", "default": False, "section": "network", "desc_key": "field.dora_wd", "target": "ui", "show_if": [{"key": "network_module", "eq": "lycoris.kohya"}, {"key": "lycoris_algo", "eq": "lora", "_or": ["loha", "lokr"]}], "hint_key": "field.dora_wdHint", "doc_slug": "network-parameters", "doc_anchor": "dora-bypass", "omit_default": True},
    {"key": "bypass_mode", "type": "toggle", "default": False, "section": "network", "desc_key": "field.bypass_mode", "target": "ui", "show_if": {"key": "network_module", "eq": "lycoris.kohya"}, "doc_slug": "network-parameters", "doc_anchor": "dora-bypass", "omit_default": True},
    {"key": "rs_lora", "type": "toggle", "default": False, "section": "network", "desc_key": "field.rs_lora", "target": "ui", "show_if": [{"key": "network_module", "eq": "lycoris.kohya"}, {"key": "lycoris_algo", "eq": "lora", "_or": ["loha", "lokr"]}], "hint_key": "field.rs_loraHint", "doc_slug": "network-parameters", "doc_anchor": "alpha", "omit_default": True},
    {"key": "unbalanced_factorization", "type": "toggle", "default": False, "section": "network", "desc_key": "field.unbalanced_factorization", "target": "ui", "show_if": [{"key": "network_module", "eq": "lycoris.kohya"}, {"key": "lycoris_algo", "eq": "lokr"}], "doc_slug": "network-parameters", "doc_anchor": "unbalanced", "omit_default": True},
    # wd_on_output：DoRA 权重分解的作用维度（输出 vs 输入）。仅 dora_wd=True（开启 DoRA）时生效，
    # 故显示条件追加 dora_wd=True（lycoris 各模块仅在 self.wd 为真时才读 wd_on_out）。
    {"key": "wd_on_output", "type": "toggle", "default": True, "section": "network", "desc_key": "field.wd_on_output", "target": "ui", "show_if": [{"key": "network_module", "eq": "lycoris.kohya"}, {"key": "lycoris_algo", "eq": "lora", "_or": ["loha", "lokr"]}, {"key": "dora_wd", "eq": True}], "hint_key": "field.wd_on_outputHint", "omit_default": True},
    {"key": "train_llm_adapter", "type": "toggle", "default": False, "section": "network", "desc_key": "field.train_llm_adapter", "target": "ui", "group": "anima", "show_if": show_if_one_of("network_module", ("lycoris.kohya", "networks.lora_anima", "networks.loha", "networks.lokr")), "hint_key": "field.train_llm_adapterHint", "omit_default": True},
    # ── 通用参数（所有 module 可见）──
    # base_weights：训练前把已有 LoRA 权重合并进 base 模型再训练（LoRA 叠加工作流）。
    # sd-scripts argparse nargs="*"，adapter 把逗号分隔字符串转 list。
    {"key": "scale_weight_norms", "type": "number", "section": "network", "desc_key": "field.scale_weight_norms", "target": "toml", "min": 0, "step": 0.01, "hint_key": "field.scale_weight_normsHint"},
    {"key": "base_weights", "type": "text", "default": "", "section": "network", "desc_key": "field.base_weights", "target": "toml", "hint_key": "field.base_weightsHint"},
    {"key": "base_weights_multiplier", "type": "text", "default": "", "section": "network", "desc_key": "field.base_weights_multiplier", "target": "toml", "hint_key": "field.base_weights_multiplierHint", "show_if": {"key": "base_weights", "neq": ""}},
    {"key": "network_args_custom", "type": "textarea", "default": "", "section": "network", "desc_key": "field.network_args_custom", "target": "ui", "hint_key": "field.network_args_customHint"},
# ── Training Core ──
{"key": "max_train_epochs", "type": "number", "default": 10, "section": "training", "desc_key": "field.max_train_epochs", "hint_key": "field.max_train_epochsHint", "target": "toml", "min": 1, "step": 1},
shared_training_field('train_batch_size', default=1, target="toml", omit_default=True),
shared_training_field('gradient_accumulation_steps',
    default=1,
    target="toml",
    auto_value=[{"watch": "optimizer_type", "when": EMOSENS_OPTIMIZER_TYPE, "set": 1}],
    readonly_if={"key": "optimizer_type", "eq": EMOSENS_OPTIMIZER_TYPE, "reason_key": "field.gradient_accumulation_steps_emosensLocked"},
    omit_default=True,
),
shared_training_field('gradient_checkpointing',
    default=False,
    default_by_group={"anima": True},
    target="toml",
    omit_default=True,
),
{"key": "gradient_checkpointing_skip_blocks", "type": "number", "default": 0, "section": "training", "desc_key": "field.gradient_checkpointing_skip_blocks", "hint_key": "field.gradient_checkpointing_skip_blocksHint", "target": "toml", "min": 0, "step": 1, "group": "anima", "show_if": {"key": "gradient_checkpointing", "eq": True}, "omit_default": True},
shared_training_field('seed', default=1337, target="toml"),
shared_training_field('mixed_precision', default="bf16", target="toml"),
    # full_bf16: 将模型 + Network 全部参数 cast 为 bf16，消除 autocast 与 compile/LoRA 交互的 dtype 不一致问题。
    # 与 mixed_precision=bf16 搭配使用；仅在选择 bf16 时显示。默认关闭（标准 mixed precision 行为）。
    {"key": "full_bf16", "type": "toggle", "default": False, "section": "training", "desc_key": "field.full_bf16", "hint_key": "field.full_bf16Hint", "target": "toml", "show_if": {"key": "mixed_precision", "eq": "bf16"}, "auto_value": [{"watch": "optimizer_type", "when": opt, "set": False} for opt in _AUTOMAGIC_TYPES], "readonly_if": {**show_if_one_of("optimizer_type", _AUTOMAGIC_TYPES), "reason_key": "field.full_bf16_automagicLocked"}, "omit_default": True},
    # Anima: Timestep & Weighting (training core for DiT)
    {"key": "timestep_sampling", "type": "select", "default": "sigmoid", "section": "training", "desc_key": "field.timestep_sampling", "hint_key": "field.timestep_samplingHint", "target": "toml", "group": "anima", "options": [{"v": "sigmoid", "l": "sigmoid", "dk": "opt.timestep_sampling_sigmoid"}, {"v": "sigma", "l": "sigma", "dk": "opt.timestep_sampling_sigma"}, {"v": "uniform", "l": "uniform", "dk": "opt.timestep_sampling_uniform"}, {"v": "shift", "l": "shift", "dk": "opt.timestep_sampling_shift"}, {"v": "flux_shift", "l": "flux_shift", "dk": "opt.timestep_sampling_flux_shift"}, {"v": "truncated_logit_normal", "l": "truncated_logit_normal", "dk": "opt.timestep_sampling_truncated_logit_normal"}], "doc_slug": "timesteps", "doc_anchor": "sampling"},
    {"key": "sigmoid_scale", "type": "number", "default": 1.0, "section": "training", "desc_key": "field.sigmoid_scale", "hint_key": "field.sigmoid_scaleHint", "target": "toml", "step": 0.05, "group": "anima", "show_if": {"key": "timestep_sampling", "eq": "sigmoid", "_or": ["shift", "flux_shift"]}, "omit_default": True, "doc_slug": "timesteps", "doc_anchor": "sigmoid-scale"},
    {"key": "discrete_flow_shift", "type": "number", "default": 1.0, "section": "training", "desc_key": "field.discrete_flow_shift", "hint_key": "field.discrete_flow_shiftHint", "target": "toml", "min": 0.01, "step": 0.05, "group": "anima", "show_if": {"key": "timestep_sampling", "eq": "shift", "_or": ["sigma", "truncated_logit_normal"]}, "omit_default": True, "doc_slug": "timesteps", "doc_anchor": "flow-shift"},
    {"key": "weighting_scheme", "type": "select", "default": "uniform", "section": "training", "desc_key": "field.weighting_scheme", "hint_key": "field.weighting_schemeHint", "target": "toml", "group": "anima", "options": [{"v": "uniform", "l": "uniform", "dk": "opt.weighting_scheme_uniform"}, {"v": "sigma_sqrt", "l": "sigma_sqrt", "dk": "opt.weighting_scheme_sigma_sqrt"}, {"v": "logit_normal", "l": "logit_normal", "dk": "opt.weighting_scheme_logit_normal"}, {"v": "mode", "l": "mode", "dk": "opt.weighting_scheme_mode"}, {"v": "cosmap", "l": "cosmap", "dk": "opt.weighting_scheme_cosmap"}], "doc_slug": "timesteps", "doc_anchor": "weighting"},
    # logit 参数同时用于 sigma + logit_normal 和独立的截断分布；显式布局父项，避免 OR 条件改变排列。
    {"key": "logit_mean", "type": "number", "default": 0.0, "section": "training", "desc_key": "field.logit_mean", "hint_key": "field.logit_meanHint", "target": "toml", "step": 0.01, "group": "anima", "layout_parent": "timestep_sampling", "show_if_any": [[{"key": "timestep_sampling", "eq": "truncated_logit_normal"}], [{"key": "weighting_scheme", "eq": "logit_normal"}, {"key": "timestep_sampling", "eq": "sigma"}]], "omit_default": True, "doc_slug": "timesteps", "doc_anchor": "logit-normal"},
    {"key": "logit_std", "type": "number", "default": 1.0, "section": "training", "desc_key": "field.logit_std", "hint_key": "field.logit_stdHint", "target": "toml", "min": 0, "step": 0.01, "group": "anima", "layout_parent": "timestep_sampling", "show_if_any": [[{"key": "timestep_sampling", "eq": "truncated_logit_normal"}], [{"key": "weighting_scheme", "eq": "logit_normal"}, {"key": "timestep_sampling", "eq": "sigma"}]], "omit_default": True, "doc_slug": "timesteps", "doc_anchor": "logit-normal"},
    {"key": "timestep_cutoff", "type": "number", "default": 0.95, "section": "training", "desc_key": "field.timestep_cutoff", "hint_key": "field.timestep_cutoffHint", "target": "toml", "min": 0, "max": 1, "step": 0.01, "group": "anima", "show_if": {"key": "timestep_sampling", "eq": "truncated_logit_normal"}, "omit_default": True, "doc_slug": "timesteps", "doc_anchor": "truncated-logit-normal"},
    {"key": "timestep_uniform_ratio", "type": "number", "default": 0.01, "section": "training", "desc_key": "field.timestep_uniform_ratio", "hint_key": "field.timestep_uniform_ratioHint", "target": "toml", "min": 0, "max": 1, "step": 0.01, "group": "anima", "show_if": {"key": "timestep_sampling", "eq": "truncated_logit_normal"}, "omit_default": True, "doc_slug": "timesteps", "doc_anchor": "truncated-logit-normal"},
    {"key": "mode_scale", "type": "number", "default": 1.29, "section": "training", "desc_key": "field.mode_scale", "hint_key": "field.mode_scaleHint", "target": "toml", "step": 0.01, "group": "anima", "layout_parent": "weighting_scheme", "show_if": [{"key": "weighting_scheme", "eq": "mode"}, {"key": "timestep_sampling", "eq": "sigma"}], "omit_default": True, "doc_slug": "timesteps", "doc_anchor": "mode"},
    {"key": "subset_timestep_offsets", "type": "hidden", "default": {}, "section": "training", "desc_key": "field.subset_timestep_offsets", "target": "ui", "group": "anima", "hidden": True},
    # SDXL/SD3: 时间步范围控制（对 Anima flow-matching 训练无效，故划归 sdxl 组）
    {"key": "min_timestep", "type": "number", "section": "training", "desc_key": "field.min_timestep", "target": "toml", "min": 0, "max": 999, "step": 1, "group": "sdxl", "hint_key": "field.min_timestepHint", "doc_slug": "timesteps", "doc_anchor": "sdxl-range"},
    {"key": "max_timestep", "type": "number", "default": "", "section": "training", "desc_key": "field.max_timestep", "target": "toml", "min": 1, "max": 1000, "step": 1, "group": "sdxl", "hint_key": "field.max_timestepHint", "doc_slug": "timesteps", "doc_anchor": "sdxl-range"},
# ── Learning Rate & Optimizer ──
# optimizer_args 导出复用此处的排列；条件子项紧随父项，保持与界面展开顺序一致。
# 学习率取值链：unet_lr / text_encoder_lr 非空时覆盖 learning_rate；为空时回退 learning_rate。
# 默认留空 → 默认走 learning_rate 一个总学习率（符合 sd-scripts fallback 语义与 i18n 描述）；
# 用户想分开调 U-Net / 文本编码器学习率时再填入分量值。
# auto_value 范围：
#   - Anima：按优化器提供保守起点；仅覆盖未手动修改的值，导入配置保持原值。
#   - Prodigy→1.0、EmoSens+Anima→0.1、EmoSens+SDXL→1.0（算法缩放基准）。
#   - unet_lr / text_encoder_lr：仅 Prodigy 填 1.0 并只读（D-adaptation 硬性要求三者同 1.0）。
#     EmoSens 不预填分量，内部 emoPulse 统一使用 learning_rate。
# 开关联动（adapter 强制 + 前端 setField 同步）：
#   network_train_unet_only=True   → text_encoder_lr 置空（被排除的分量不写 TOML）
#   network_train_text_encoder_only=True → unet_lr 置空
{"key": "optimizer_type", "type": "select", "default": "AdamW8bit", "section": "optimizer", "desc_key": "field.optimizer_type", "target": "toml", "doc_slug": "optimizers", "doc_anchor": "optimizer-type", "groups": optimizer_groups(SD_SCRIPTS_PROFILE), "keep_children_position": True},
{"key": "learning_rate", "type": "text", "value_type": "number", "default": BASE_LEARNING_RATE, "section": "optimizer", "desc_key": "field.learning_rate", "target": "toml", "hint_key_by": {"key": "optimizer_type", "values": {LORA_MUON_OPTIMIZER_TYPE: "field.learning_rateHint_lora_muon", EMOSENS_OPTIMIZER_TYPE: "field.learning_rateHint_emosens", AUTOMAGIC_OPTIMIZER_TYPE: "field.learning_rateHint_automagic", AUTOMAGIC4_OPTIMIZER_TYPE: "field.learning_rateHint_automagic4", AUTOMAGIC5_OPTIMIZER_TYPE: "field.learning_rateHint_automagic5", PRODIGY_OPTIMIZER_TYPE: "field.learning_rateHint_prodigy", PRODIGYPLUS_OPTIMIZER_TYPE: "field.learning_rateHint_prodigy"}}, "doc_slug": "optimizers", "doc_anchor": "learning-rate", "auto_value": SD_OPTIMIZER_AUTO_VALUES["learning_rate"], "readonly_if": {"key": "optimizer_type", "eq": PRODIGY_OPTIMIZER_TYPE, "_or": [PRODIGYPLUS_OPTIMIZER_TYPE], "reason_key": "field.learning_rate_prodigyLocked"}},
{"key": "unet_lr", "type": "text", "value_type": "number", "default": "", "section": "optimizer", "desc_key": "field.unet_lr", "hint_key_by": {"key": "optimizer_type", "values": {EMOSENS_OPTIMIZER_TYPE: "field.component_lrHint_emosens"}}, "target": "toml", "show_if": {"key": "network_train_text_encoder_only", "neq": True}, "auto_value": [{"watch": "optimizer_type", "when": PRODIGY_OPTIMIZER_TYPE, "set": PRODIGY_LR_FACTOR}, {"watch": "optimizer_type", "when": PRODIGYPLUS_OPTIMIZER_TYPE, "set": PRODIGY_LR_FACTOR}], "readonly_if": {"key": "optimizer_type", "eq": PRODIGY_OPTIMIZER_TYPE, "_or": [PRODIGYPLUS_OPTIMIZER_TYPE], "reason_key": "field.unet_lr_prodigyLocked"}, "omit_default": True},
{"key": "text_encoder_lr", "type": "text", "value_type": "number", "default": "", "section": "optimizer", "desc_key": "field.text_encoder_lr", "hint_key_by": {"key": "optimizer_type", "values": {EMOSENS_OPTIMIZER_TYPE: "field.component_lrHint_emosens"}}, "target": "toml", "show_if": {"key": "network_train_unet_only", "neq": True}, "auto_value": [{"watch": "optimizer_type", "when": PRODIGY_OPTIMIZER_TYPE, "set": PRODIGY_LR_FACTOR}, {"watch": "optimizer_type", "when": PRODIGYPLUS_OPTIMIZER_TYPE, "set": PRODIGY_LR_FACTOR}], "readonly_if": {"key": "optimizer_type", "eq": PRODIGY_OPTIMIZER_TYPE, "_or": [PRODIGYPLUS_OPTIMIZER_TYPE], "reason_key": "field.text_encoder_lr_prodigyLocked"}, "omit_default": True},
{"key": "lr_scheduler", "type": "select", "default": "cosine_with_restarts", "section": "optimizer", "desc_key": "field.lr_scheduler", "hint_key": "field.lr_schedulerHint", "target": "toml", "doc_slug": "optimizers", "doc_anchor": "scheduler-warmup", "options": [{"v": "cosine_with_restarts", "l": "cosine_with_restarts", "dk": "opt.lr_scheduler_cosine_with_restarts"}, {"v": "cosine", "l": "cosine", "dk": "opt.lr_scheduler_cosine"}, {"v": "cosine_with_min_lr", "l": "cosine_with_min_lr", "dk": "opt.lr_scheduler_cosine_with_min_lr"}, {"v": "inverse_sqrt", "l": "inverse_sqrt", "dk": "opt.lr_scheduler_inverse_sqrt"}, {"v": "warmup_stable_decay", "l": "warmup_stable_decay", "dk": "opt.lr_scheduler_warmup_stable_decay"}, {"v": "piecewise_constant", "l": "piecewise_constant", "dk": "opt.lr_scheduler_piecewise_constant"}, {"v": "linear", "l": "linear", "dk": "opt.lr_scheduler_linear"}, {"v": "polynomial", "l": "polynomial", "dk": "opt.lr_scheduler_polynomial"}, {"v": "constant", "l": "constant", "dk": "opt.lr_scheduler_constant"}, {"v": "constant_with_warmup", "l": "constant_with_warmup", "dk": "opt.lr_scheduler_constant_with_warmup"}], "auto_value": [{"watch": "optimizer_type", "when": PRODIGY_OPTIMIZER_TYPE, "set": "cosine", "set_if_default": True}, {"watch": "optimizer_type", "when": EMOSENS_OPTIMIZER_TYPE, "set": "constant"}, {"watch": "optimizer_type", "when": ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE, "set": "constant"}, {"watch": "optimizer_type", "when": RADAM_SCHEDULEFREE_OPTIMIZER_TYPE, "set": "constant"}, {"watch": "optimizer_type", "when": PRODIGYPLUS_OPTIMIZER_TYPE, "set": "constant"}, *[{"watch": "optimizer_type", "when": opt, "set": "constant"} for opt in _AUTOMAGIC_TYPES], {"watch": {"optimizer_type": ADAFACTOR_OPTIMIZER_TYPE, "adafactor_relative_step": True}, "set": "constant"}, {"watch": "model_train_type", "when": "anima-lora", "set": "constant", "set_if_default": True}], "readonly_if_any": [{"key": "optimizer_type", "eq": EMOSENS_OPTIMIZER_TYPE}, {"key": "optimizer_type", "eq": ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE}, {"key": "optimizer_type", "eq": RADAM_SCHEDULEFREE_OPTIMIZER_TYPE}, {"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, show_if_one_of("optimizer_type", _AUTOMAGIC_TYPES), [{"key": "optimizer_type", "eq": ADAFACTOR_OPTIMIZER_TYPE}, {"key": "adafactor_relative_step", "eq": True}]], "readonly_reason_key": "field.lr_scheduler_locked"},
{"key": "lr_warmup_steps", "type": "number", "default": 0, "section": "optimizer", "desc_key": "field.lr_warmup_steps", "hint_key": "field.lr_warmup_stepsHint", "target": "toml", "min": 0, "auto_value": [{"watch": "lr_scheduler", "when": "piecewise_constant", "set": 0}, {"watch": "optimizer_type", "when": EMOSENS_OPTIMIZER_TYPE, "set": 0}, *[{"watch": "optimizer_type", "when": opt, "set": 0} for opt in _AUTOMAGIC_TYPES], {"watch": "optimizer_type", "when": ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE, "set": 0}, {"watch": "optimizer_type", "when": RADAM_SCHEDULEFREE_OPTIMIZER_TYPE, "set": 0}, {"watch": "optimizer_type", "when": PRODIGYPLUS_OPTIMIZER_TYPE, "set": 0}, {"watch": {"optimizer_type": ADAFACTOR_OPTIMIZER_TYPE, "adafactor_relative_step": True}, "set": 0}], "readonly_if_any": [{"key": "lr_scheduler", "eq": "piecewise_constant"}, {"key": "optimizer_type", "eq": EMOSENS_OPTIMIZER_TYPE}, show_if_one_of("optimizer_type", _AUTOMAGIC_TYPES), {"key": "optimizer_type", "eq": ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE}, {"key": "optimizer_type", "eq": RADAM_SCHEDULEFREE_OPTIMIZER_TYPE}, {"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, [{"key": "optimizer_type", "eq": ADAFACTOR_OPTIMIZER_TYPE}, {"key": "adafactor_relative_step", "eq": True}]], "readonly_reason_key": "field.lr_warmup_steps_internalLocked", "omit_default": True, "doc_slug": "optimizers", "doc_anchor": "scheduler-warmup"},
{"key": "lr_scheduler_num_cycles", "type": "number", "default": 1, "section": "optimizer", "desc_key": "field.lr_scheduler_num_cycles", "hint_key": "field.lr_scheduler_num_cyclesHint", "hint_key_by": {"key": "lr_scheduler", "values": {"cosine_with_restarts": "field.lr_scheduler_num_cyclesHint_restarts", "warmup_stable_decay": "field.lr_scheduler_num_cyclesHint_wsd"}}, "target": "toml", "min": 1, "step": 1, "show_if": {"key": "lr_scheduler", "eq": "cosine_with_restarts", "_or": ["cosine_with_min_lr", "warmup_stable_decay"]}, "omit_default": True, "doc_slug": "optimizers", "doc_anchor": "scheduler-warmup"},
{"key": "lr_scheduler_timescale", "type": "number", "default": INVERSE_SQRT_TIMESCALE_DEFAULT, "section": "optimizer", "desc_key": "field.lr_scheduler_timescale", "hint_key": "field.lr_scheduler_timescaleHint", "target": "toml", "min": 1, "step": 1, "show_if": {"key": "lr_scheduler", "eq": "inverse_sqrt"}, "doc_slug": "optimizers", "doc_anchor": "scheduler-warmup"},
{"key": "lr_scheduler_min_lr_ratio", "type": "number", "default": 0, "section": "optimizer", "desc_key": "field.lr_scheduler_min_lr_ratio", "hint_key": "field.lr_scheduler_min_lr_ratioHint", "hint_key_by": {"key": "lr_scheduler", "values": {"warmup_stable_decay": "field.lr_scheduler_min_lr_ratioHint_wsd"}}, "target": "toml", "min": 0, "max": 1, "step": 0.01, "show_if": {"key": "lr_scheduler", "eq": "cosine_with_min_lr", "_or": ["warmup_stable_decay"]}, "doc_slug": "optimizers", "doc_anchor": "scheduler-warmup"},
{"key": "lr_decay_steps", "type": "number", "default": 0, "section": "optimizer", "desc_key": "field.lr_decay_steps", "hint_key": "field.lr_decay_stepsHint", "target": "toml", "min": 0, "step": 0.01, "show_if": {"key": "lr_scheduler", "eq": "warmup_stable_decay"}, "omit_default": True, "doc_slug": "optimizers", "doc_anchor": "scheduler-warmup"},
{"key": "warmup_type", "type": "select", "default": "linear", "section": "optimizer", "desc_key": "field.warmup_type", "hint_key": "field.warmup_typeHint", "target": "ui", "scheduler_arg": "warmup_type", "show_if": {"key": "lr_scheduler", "eq": "warmup_stable_decay"}, "options": [{"v": value, "l": value, "dk": f"opt.wsd_warmup_{value}"} for value in ("linear", "cosine", "1-sqrt")], "doc_slug": "optimizers", "doc_anchor": "scheduler-warmup"},
{"key": "decay_type", "type": "select", "default": "cosine", "section": "optimizer", "desc_key": "field.decay_type", "hint_key": "field.decay_typeHint", "target": "ui", "scheduler_arg": "decay_type", "show_if": {"key": "lr_scheduler", "eq": "warmup_stable_decay"}, "options": [{"v": value, "l": value, "dk": f"opt.wsd_decay_{value}"} for value in ("linear", "cosine", "1-sqrt")], "doc_slug": "optimizers", "doc_anchor": "scheduler-warmup"},
{"key": "step_rules", "type": "text", "default": "", "section": "optimizer", "desc_key": "field.step_rules", "hint_key": "field.step_rulesHint", "target": "ui", "scheduler_arg": "step_rules", "placeholder": "1:1000,0.5:1600,0.1", "show_if": {"key": "lr_scheduler", "eq": "piecewise_constant"}, "doc_slug": "optimizers", "doc_anchor": "scheduler-warmup"},
{"key": "lr_scheduler_power", "type": "number", "default": 1.0, "section": "optimizer", "desc_key": "field.lr_scheduler_power", "target": "toml", "min": 0.1, "step": 0.1, "show_if": {"key": "lr_scheduler", "eq": "polynomial"}, "omit_default": True, "doc_slug": "optimizers", "doc_anchor": "scheduler-warmup"},
{"key": "max_grad_norm", "type": "number", "default": 1.0, "section": "optimizer", "desc_key": "field.max_grad_norm", "target": "toml", "min": 0, "step": 0.1, "hint_key": "field.max_grad_normHint", "hint_key_by": {"key": "optimizer_type", "values": {LORA_MUON_OPTIMIZER_TYPE: "field.max_grad_normHint_lora_muon"}}, "auto_value": [{"watch": "optimizer_type", "when": ADAFACTOR_OPTIMIZER_TYPE, "set": 0}, {"watch": "optimizer_type", "when": LORARITE_OPTIMIZER_TYPE, "set": 0}, {"watch": {"optimizer_type": PRODIGYPLUS_OPTIMIZER_TYPE, "prodigyplus_use_stableadamw": True}, "set": 0}, {"watch": {"optimizer_type": PRODIGYPLUS_OPTIMIZER_TYPE, "eps": "None"}, "set": 0}, {"watch": "optimizer_type", "when": PRODIGY_OPTIMIZER_TYPE, "set": 0, "set_if_default": True}, {"watch": {"optimizer_type": LORA_MUON_OPTIMIZER_TYPE, "model_train_type": "anima-lora"}, "set": 0, "set_if_default": True}], "readonly_if_any": [{"key": "optimizer_type", "eq": ADAFACTOR_OPTIMIZER_TYPE}, {"key": "optimizer_type", "eq": LORARITE_OPTIMIZER_TYPE}, [{"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, {"key": "prodigyplus_use_stableadamw", "eq": True}], [{"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, {"key": "eps", "eq": "None"}]], "readonly_reason_key": "field.max_grad_norm_optimizerLocked", "omit_default": True, "doc_slug": "optimizers", "doc_anchor": "gradient-clipping"},
{"key": "weight_decay", "type": "number", "default": "", "section": "optimizer", "desc_key": "field.weight_decay", "target": "merged", "min": 0, "step": 0.01, "hint_key": "field.weight_decayHint", "doc_slug": "optimizers", "doc_anchor": "weight-decay", "auto_value": SD_OPTIMIZER_AUTO_VALUES["weight_decay"], "layout_parent": "optimizer_type"},
{"key": "foreach", "type": "select", "default": "auto", "section": "optimizer", "desc_key": "field.foreach", "target": "merged", "hint_key": "field.foreachHint", "show_if": show_if_one_of("optimizer_type", tuple(sorted(FOREACH_OPTIMIZERS))), "options": [{"v": value, "l": value, "label_key": f"opt.tristate_{value}", "dk": f"opt.foreach_{value}Desc"} for value in FOREACH_FORM_VALUES], "optimizer_arg_values": FOREACH_FORM_VALUES, "doc_slug": "optimizers", "doc_anchor": "foreach"},
{"key": "adamw_fused", "type": "select", "default": "auto", "section": "optimizer", "desc_key": "field.adamw_fused", "target": "merged", "hint_key": "field.adamw_fusedHint", "show_if": {"key": "optimizer_type", "eq": "AdamW"}, "options": [{"v": value, "l": value, "label_key": f"opt.tristate_{value}", "dk": f"opt.adamw_fused_{value}Desc"} for value in FOREACH_FORM_VALUES], "optimizer_arg_values": FOREACH_FORM_VALUES, "layout_parent": "optimizer_type", "doc_slug": "optimizers", "doc_anchor": "adamw-fused"},
{"key": "bnb_min_8bit_size", "type": "number", "default": 4096, "section": "optimizer", "desc_key": "field.bnb_min_8bit_size", "target": "merged", "min": 0, "step": 1, "show_if": {"key": "optimizer_type", "eq": "AdamW8bit", "_or": ["PagedAdamW8bit", "Lion8bit", "PagedLion8bit"]}, "hint_key": "field.bnb_min_8bit_sizeHint", "doc_slug": "optimizers", "doc_anchor": "min-8bit-size"},
{"key": "stableadamw_kahan_sum", "type": "toggle", "default": True, "section": "optimizer", "desc_key": "field.stableadamw_kahan_sum", "target": "merged", "show_if": {"key": "optimizer_type", "eq": STABLE_ADAMW_OPTIMIZER_TYPE}, "hint_key": "field.stableadamw_kahan_sumHint", "doc_slug": "optimizers", "doc_anchor": "stableadamw-options"},
{"key": "stableadamw_weight_decouple", "type": "toggle", "default": True, "section": "optimizer", "desc_key": "field.stableadamw_weight_decouple", "target": "merged", "show_if": {"key": "optimizer_type", "eq": STABLE_ADAMW_OPTIMIZER_TYPE}, "hint_key": "field.stableadamw_weight_decoupleHint", "doc_slug": "optimizers", "doc_anchor": "stableadamw-options"},
{"key": "muon_adjust_lr_fn", "type": "select", "default": "match_rms_adamw", "section": "optimizer", "desc_key": "field.muon_adjust_lr_fn", "hint_key": "field.muon_adjust_lr_fnHint", "target": "merged", "show_if": {"key": "optimizer_type", "eq": MUON_OPTIMIZER_TYPE}, "options": [{"v": "match_rms_adamw", "l": "match_rms_adamw", "dk": "opt.muon_adjust_lr_match_rms_adamw"}, {"v": "original", "l": "original", "dk": "opt.muon_adjust_lr_original"}], "doc_slug": "optimizers", "doc_anchor": "muon-options"},
{"key": "muon_momentum", "type": "number", "default": 0.95, "section": "optimizer", "desc_key": "field.muon_momentum", "hint_key": "field.muon_momentumHint", "target": "merged", "min": 0, "step": 0.01, "show_if": {"key": "optimizer_type", "eq": MUON_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "muon-options"},
{"key": "muon_nesterov", "type": "toggle", "default": True, "section": "optimizer", "desc_key": "field.muon_nesterov", "hint_key": "field.muon_nesterovHint", "target": "merged", "show_if": {"key": "optimizer_type", "eq": MUON_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "muon-options"},
{"key": "muon_ns_steps", "type": "number", "default": 5, "section": "optimizer", "desc_key": "field.muon_ns_steps", "hint_key": "field.muon_ns_stepsHint", "target": "merged", "min": 1, "step": 1, "show_if": {"key": "optimizer_type", "eq": MUON_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "muon-options"},
{"key": "muon_ns_coefficients", "type": "text", "default": "3.4445, -4.775, 2.0315", "section": "optimizer", "desc_key": "field.muon_ns_coefficients", "hint_key": "field.muon_ns_coefficientsHint", "target": "merged", "show_if": {"key": "optimizer_type", "eq": MUON_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "muon-options"},
{"key": "momentum", "type": "number", "default": 0.9, "section": "optimizer", "desc_key": "field.lora_muon_momentum", "hint_key": "field.lora_muon_momentumHint", "target": "merged", "min": 0, "max": 0.999999, "step": 0.01, "show_if": {"key": "optimizer_type", "eq": LORA_MUON_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "lora-muon-options"},
{"key": "ns_steps", "type": "number", "default": 8, "section": "optimizer", "desc_key": "field.lora_muon_ns_steps", "hint_key": "field.lora_muon_ns_stepsHint", "target": "merged", "min": 1, "max": 8, "step": 1, "show_if": {"key": "optimizer_type", "eq": LORA_MUON_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "lora-muon-options"},
{"key": "inv_sqrt_steps", "type": "number", "default": 7, "section": "optimizer", "desc_key": "field.lora_muon_inv_sqrt_steps", "hint_key": "field.lora_muon_inv_sqrt_stepsHint", "target": "merged", "min": 1, "max": 7, "step": 1, "show_if": {"key": "optimizer_type", "eq": LORA_MUON_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "lora-muon-options"},
{"key": "msign_eps", "type": "text", "default": "1e-20", "section": "optimizer", "desc_key": "field.lora_muon_msign_eps", "hint_key": "field.lora_muon_msign_epsHint", "target": "merged", "show_if": {"key": "optimizer_type", "eq": LORA_MUON_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "lora-muon-options"},
{"key": "inv_sqrt_eps", "type": "text", "default": "1e-5", "section": "optimizer", "desc_key": "field.lora_muon_inv_sqrt_eps", "hint_key": "field.lora_muon_inv_sqrt_epsHint", "target": "merged", "show_if": {"key": "optimizer_type", "eq": LORA_MUON_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "lora-muon-options"},
{"key": "inv_sqrt_gamma", "type": "text", "default": "1.001", "section": "optimizer", "desc_key": "field.lora_muon_inv_sqrt_gamma", "hint_key": "field.lora_muon_inv_sqrt_gammaHint", "target": "merged", "show_if": {"key": "optimizer_type", "eq": LORA_MUON_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "lora-muon-options"},
{"key": "gauge_rebalance", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.lora_muon_gauge_rebalance", "hint_key": "field.lora_muon_gauge_rebalanceHint", "target": "merged", "show_if": {"key": "optimizer_type", "eq": LORA_MUON_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "lora-muon-options"},
{"key": "gauge_rebalance_alpha", "type": "number", "default": 1.0, "section": "optimizer", "desc_key": "field.lora_muon_gauge_rebalance_alpha", "hint_key": "field.lora_muon_gauge_rebalance_alphaHint", "target": "merged", "min": 0.000001, "max": 1, "step": 0.01, "layout_parent": "gauge_rebalance", "show_if": [{"key": "optimizer_type", "eq": LORA_MUON_OPTIMIZER_TYPE}, {"key": "gauge_rebalance", "eq": True}], "doc_slug": "optimizers", "doc_anchor": "lora-muon-options"},
{"key": "gauge_rebalance_interval", "type": "number", "default": 1, "section": "optimizer", "desc_key": "field.lora_muon_gauge_rebalance_interval", "hint_key": "field.lora_muon_gauge_rebalance_intervalHint", "target": "merged", "min": 1, "step": 1, "layout_parent": "gauge_rebalance", "show_if": [{"key": "optimizer_type", "eq": LORA_MUON_OPTIMIZER_TYPE}, {"key": "gauge_rebalance", "eq": True}], "doc_slug": "optimizers", "doc_anchor": "lora-muon-options"},
{"key": "gauge_power_steps", "type": "number", "default": 2, "section": "optimizer", "desc_key": "field.lora_muon_gauge_power_steps", "hint_key": "field.lora_muon_gauge_power_stepsHint", "target": "merged", "min": 1, "step": 1, "layout_parent": "gauge_rebalance", "show_if": [{"key": "optimizer_type", "eq": LORA_MUON_OPTIMIZER_TYPE}, {"key": "gauge_rebalance", "eq": True}], "doc_slug": "optimizers", "doc_anchor": "lora-muon-options"},
{"key": "automagic_min_lr", "type": "text", "default": "1e-8", "section": "optimizer", "desc_key": "field.automagic_min_lr", "target": "merged", "show_if": show_if_one_of("optimizer_type", _AUTOMAGIC_TYPES), "doc_slug": "optimizers", "doc_anchor": "automagic-lr"},
{"key": "automagic_max_lr", "type": "text", "default": AUTOMAGIC_MAX_LR_DEFAULT_TEXT, "section": "optimizer", "desc_key": "field.automagic_max_lr", "target": "merged", "show_if": show_if_one_of("optimizer_type", _AUTOMAGIC_TYPES), "hint_key": "field.automagic_max_lrHint", "hint_key_by": {"key": "optimizer_type", "values": {AUTOMAGIC5_OPTIMIZER_TYPE: "field.automagic_max_lrHint_automagic5"}}, "doc_slug": "optimizers", "doc_anchor": "automagic-lr"},
{"key": "automagic_beta1", "type": "number", "default": AUTOMAGIC5_BETA1_DEFAULT, "section": "optimizer", "desc_key": "field.automagic_beta1", "hint_key": "field.automagic_beta1Hint", "target": "merged", "min": 0, "max": 1, "max_exclusive": True, "step": 0.01, "show_if": {"key": "optimizer_type", "eq": AUTOMAGIC5_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "automagic5-options"},
{"key": "automagic_move_decay", "type": "number", "default": AUTOMAGIC5_MOVE_DECAY_DEFAULT, "section": "optimizer", "desc_key": "field.automagic_move_decay", "hint_key": "field.automagic_move_decayHint", "target": "merged", "min": 0, "max": 1, "max_exclusive": True, "step": 0.001, "show_if": [{"key": "optimizer_type", "eq": AUTOMAGIC5_OPTIMIZER_TYPE}, {"key": "automagic_beta1", "eq": 0}], "doc_slug": "optimizers", "doc_anchor": "automagic5-options"},
{"key": "automagic_beta2", "type": "number", "default": AUTOMAGIC_BETA2_DEFAULT, "section": "optimizer", "desc_key": "field.automagic_beta2", "hint_key": "field.automagic_beta2Hint", "hint_key_by": {"key": "optimizer_type", "values": {AUTOMAGIC5_OPTIMIZER_TYPE: "field.automagic_beta2Hint_automagic5"}}, "target": "merged", "min": 0, "max": 0.999999, "step": 0.001, "show_if": show_if_one_of("optimizer_type", _AUTOMAGIC_TYPES), "doc_slug": "optimizers", "doc_anchor": "automagic-lr"},
{"key": "automagic_clip_threshold", "type": "number", "default": 1.0, "section": "optimizer", "desc_key": "field.automagic_clip_threshold", "target": "merged", "min": 1e-8, "step": 0.1, "show_if": show_if_one_of("optimizer_type", _AUTOMAGIC_V34_TYPES), "hint_key": "field.automagic_clip_thresholdHint", "doc_slug": "optimizers", "doc_anchor": "automagic-lr"},
{"key": "automagic_polarity_history", "type": "number", "default": 8, "section": "optimizer", "desc_key": "field.automagic_polarity_history", "target": "merged", "min": 2, "max": 64, "step": 1, "show_if": show_if_one_of("optimizer_type", _AUTOMAGIC_V34_TYPES), "hint_key": "field.automagic_polarity_historyHint", "doc_slug": "optimizers", "doc_anchor": "automagic-lr"},
{"key": "automagic_sensitivity_quantile", "type": "number", "default": 0.9, "section": "optimizer", "desc_key": "field.automagic_sensitivity_quantile", "target": "merged", "min": 0, "min_exclusive": True, "max": 1, "step": 0.01, "show_if": {"key": "optimizer_type", "eq": AUTOMAGIC4_OPTIMIZER_TYPE}, "hint_key": "field.automagic_sensitivity_quantileHint", "doc_slug": "optimizers", "doc_anchor": "automagic-lr"},
{"key": "automagic_step_target", "type": "number", "default": 0.1, "section": "optimizer", "desc_key": "field.automagic_step_target", "target": "merged", "min": 0, "min_exclusive": True, "max": 2, "max_exclusive": True, "step": 0.01, "show_if": {"key": "optimizer_type", "eq": AUTOMAGIC4_OPTIMIZER_TYPE}, "hint_key": "field.automagic_step_targetHint", "doc_slug": "optimizers", "doc_anchor": "automagic-lr"},
{"key": "automagic_snr_decay", "type": "number", "default": AUTOMAGIC5_SNR_DECAY_DEFAULT, "section": "optimizer", "desc_key": "field.automagic_snr_decay", "hint_key": "field.automagic_snr_decayHint", "target": "merged", "min": 0, "max": 1, "max_exclusive": True, "step": 0.005, "show_if": {"key": "optimizer_type", "eq": AUTOMAGIC5_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "automagic5-options"},
{"key": "automagic_lr_rate", "type": "number", "default": AUTOMAGIC5_LR_RATE_DEFAULT, "section": "optimizer", "desc_key": "field.automagic_lr_rate", "hint_key": "field.automagic_lr_rateHint", "target": "merged", "min": 0, "min_exclusive": True, "step": 0.001, "show_if": {"key": "optimizer_type", "eq": AUTOMAGIC5_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "automagic5-options"},
{"key": "automagic_dir_decay", "type": "number", "default": AUTOMAGIC5_DIR_DECAY_DEFAULT, "section": "optimizer", "desc_key": "field.automagic_dir_decay", "hint_key": "field.automagic_dir_decayHint", "target": "merged", "min": 0, "max": 1, "max_exclusive": True, "step": 0.01, "show_if": {"key": "optimizer_type", "eq": AUTOMAGIC5_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "automagic5-options"},
{"key": "automagic_auto_pools", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.automagic_auto_pools", "hint_key": "field.automagic_auto_poolsHint", "target": "merged", "show_if": {"key": "optimizer_type", "eq": AUTOMAGIC5_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "automagic5-options"},
{"key": "automagic_use_triton", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.automagic_use_triton", "hint_key": "field.automagic_use_tritonHint", "target": "merged", "show_if": {"key": "optimizer_type", "eq": AUTOMAGIC5_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "automagic5-options"},
{"key": "automagic_fused", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.automagic_fused", "target": "merged", "show_if": show_if_one_of("optimizer_type", _AUTOMAGIC_TYPES), "hint_key": "field.automagic_fusedHint", "doc_slug": "optimizers", "doc_anchor": "automagic-lr", "readonly_if_any": [{"key": "gradient_accumulation_steps", "neq": 1}, {"key": "max_grad_norm", "neq": 0}, {"key": "mixed_precision", "eq": "fp16"}], "readonly_reason_key": "field.automagic_fusedLocked"},
    # EmoSens 专用：收敛灵敏度 stopcoef
    {"key": "stopcoef", "type": "number", "default": 0.04, "section": "optimizer", "desc_key": "field.stopcoef", "target": "merged", "min": 0, "step": 0.001, "hint_key": "field.stopcoefHint", "show_if": {"key": "optimizer_type", "eq": EMOSENS_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "emosens-options"},
    {"key": "notify", "type": "toggle", "default": True, "section": "optimizer", "desc_key": "field.notify", "target": "merged", "hint_key": "field.notifyHint", "show_if": {"key": "optimizer_type", "eq": EMOSENS_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "emosens-options"},
    {"key": "use_shadow", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.use_shadow", "target": "merged", "hint_key": "field.use_shadowHint", "show_if": {"key": "optimizer_type", "eq": EMOSENS_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "emosens-options"},
{"key": "prodigy_d_coef", "type": "text", "default": "1.0", "section": "optimizer", "desc_key": "field.prodigy_d_coef", "target": "merged", "show_if": {"key": "optimizer_type", "eq": PRODIGY_OPTIMIZER_TYPE, "_or": [PRODIGYPLUS_OPTIMIZER_TYPE]}, "doc_slug": "optimizers", "doc_anchor": "prodigy-options"},
{"key": "prodigy_d0", "type": "text", "default": "1e-6", "section": "optimizer", "desc_key": "field.prodigy_d0", "target": "merged", "show_if": {"key": "optimizer_type", "eq": PRODIGY_OPTIMIZER_TYPE, "_or": [PRODIGYPLUS_OPTIMIZER_TYPE]}, "doc_slug": "optimizers", "doc_anchor": "prodigy-options"},
{"key": "prodigy_safeguard_warmup", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.prodigy_safeguard_warmup", "target": "merged", "show_if": {"key": "optimizer_type", "eq": PRODIGY_OPTIMIZER_TYPE}, "hint_key": "field.prodigy_safeguard_warmupHint", "doc_slug": "optimizers", "doc_anchor": "prodigy-options"},
{"key": "prodigyplus_use_stableadamw", "type": "toggle", "default": True, "section": "optimizer", "desc_key": "field.prodigyplus_use_stableadamw", "target": "merged", "show_if": {"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, "hint_key": "field.prodigyplus_use_stableadamwHint", "doc_slug": "optimizers", "doc_anchor": "prodigyplus-options"},
{"key": "d_limiter", "type": "toggle", "default": True, "section": "optimizer", "desc_key": "field.d_limiter", "target": "merged", "show_if": {"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, "hint_key": "field.d_limiterHint", "doc_slug": "optimizers", "doc_anchor": "prodigyplus-options"},
{"key": "schedulefree_c", "type": "number", "default": 0, "section": "optimizer", "desc_key": "field.schedulefree_c", "target": "merged", "min": 0, "step": 1, "show_if": {"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, "hint_key": "field.schedulefree_cHint", "doc_slug": "optimizers", "doc_anchor": "prodigyplus-options"},
{"key": "prodigy_steps", "type": "number", "default": 0, "section": "optimizer", "desc_key": "field.prodigy_steps", "target": "merged", "min": 0, "step": 1, "show_if": {"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, "hint_key": "field.prodigy_stepsHint", "doc_slug": "optimizers", "doc_anchor": "prodigyplus-options"},
{"key": "use_bias_correction", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.use_bias_correction", "target": "merged", "show_if": {"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, "hint_key": "field.use_bias_correctionHint", "doc_slug": "optimizers", "doc_anchor": "prodigyplus-options"},
{"key": "use_speed", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.use_speed", "target": "merged", "show_if": {"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, "hint_key": "field.use_speedHint", "doc_slug": "optimizers", "doc_anchor": "prodigyplus-options"},
{"key": "use_cautious", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.use_cautious", "target": "merged", "show_if": {"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, "hint_key": "field.use_cautiousHint", "doc_slug": "optimizers", "doc_anchor": "prodigyplus-options"},
{"key": "use_orthograd", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.use_orthograd", "target": "merged", "show_if": {"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, "hint_key": "field.use_orthogradHint", "doc_slug": "optimizers", "doc_anchor": "prodigyplus-options"},
{"key": "factored", "type": "toggle", "default": True, "section": "optimizer", "desc_key": "field.factored", "target": "merged", "show_if": {"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, "hint_key": "field.factoredHint", "doc_slug": "optimizers", "doc_anchor": "prodigyplus-options"},
{"key": "factored_fp32", "type": "toggle", "default": True, "section": "optimizer", "desc_key": "field.factored_fp32", "target": "merged", "show_if": {"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, "hint_key": "field.factored_fp32Hint", "doc_slug": "optimizers", "doc_anchor": "prodigyplus-options"},
{"key": "split_groups", "type": "toggle", "default": True, "section": "optimizer", "desc_key": "field.split_groups", "target": "merged", "show_if": {"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, "hint_key": "field.split_groupsHint", "doc_slug": "optimizers", "doc_anchor": "prodigyplus-options"},
{"key": "split_groups_mean", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.split_groups_mean", "target": "merged", "show_if": [{"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, {"key": "split_groups", "eq": True}], "hint_key": "field.split_groups_meanHint", "doc_slug": "optimizers", "doc_anchor": "prodigyplus-options"},
{"key": "weight_decay_by_lr", "type": "toggle", "default": True, "section": "optimizer", "desc_key": "field.weight_decay_by_lr", "target": "merged", "show_if": {"key": "optimizer_type", "eq": PRODIGYPLUS_OPTIMIZER_TYPE}, "hint_key": "field.weight_decay_by_lrHint", "doc_slug": "optimizers", "doc_anchor": "prodigyplus-options"},
{"key": "schedulefree_warmup_steps", "type": "number", "default": SCHEDULEFREE_WARMUP_DEFAULT, "section": "optimizer", "desc_key": "field.schedulefree_warmup_steps", "target": "merged", "min": 0, "step": 1, "show_if": {"key": "optimizer_type", "eq": ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE}, "hint_key": "field.schedulefree_warmup_stepsHint", "doc_slug": "optimizers", "doc_anchor": "schedulefree-warmup"},
{"key": "radam_schedulefree_silent_sgd_phase", "type": "toggle", "default": True, "section": "optimizer", "desc_key": "field.radam_schedulefree_silent_sgd_phase", "target": "merged", "show_if": {"key": "optimizer_type", "eq": RADAM_SCHEDULEFREE_OPTIMIZER_TYPE}, "hint_key": "field.radam_schedulefree_silent_sgd_phaseHint", "doc_slug": "optimizers", "doc_anchor": "radam-schedulefree-options"},
{"key": "adafactor_relative_step", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.adafactor_relative_step", "target": "merged", "show_if": {"key": "optimizer_type", "eq": ADAFACTOR_OPTIMIZER_TYPE}, "hint_key": "field.adafactor_relative_stepHint", "doc_slug": "optimizers", "doc_anchor": "adafactor-options"},
{"key": "adafactor_warmup_init", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.adafactor_warmup_init", "target": "merged", "show_if": [{"key": "optimizer_type", "eq": ADAFACTOR_OPTIMIZER_TYPE}, {"key": "adafactor_relative_step", "eq": True}], "hint_key": "field.adafactor_warmup_initHint", "auto_value": [{"watch": "adafactor_relative_step", "when": False, "set": False, "set_if_default": True}], "doc_slug": "optimizers", "doc_anchor": "adafactor-options"},
{"key": "adafactor_scale_parameter", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.adafactor_scale_parameter", "target": "merged", "show_if": {"key": "optimizer_type", "eq": ADAFACTOR_OPTIMIZER_TYPE}, "auto_value": [{"watch": "adafactor_relative_step", "when": True, "set": True, "set_if_default": True}, {"watch": "adafactor_relative_step", "when": False, "set": False, "set_if_default": True}], "doc_slug": "optimizers", "doc_anchor": "adafactor-options"},
{"key": "adafactor_clip_threshold", "type": "number", "default": 1.0, "section": "optimizer", "desc_key": "field.adafactor_clip_threshold", "target": "merged", "min": 1e-8, "step": 0.1, "show_if": {"key": "optimizer_type", "eq": ADAFACTOR_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "adafactor-options"},
{"key": "adafactor_eps", "type": "text", "default": "1e-30, 1e-3", "section": "optimizer", "desc_key": "field.adafactor_eps", "target": "merged", "show_if": {"key": "optimizer_type", "eq": ADAFACTOR_OPTIMIZER_TYPE}, "hint_key": "field.adafactor_epsHint", "doc_slug": "optimizers", "doc_anchor": "adafactor-options"},
# ── ADOPT 专用参数 ──
{"key": "adopt_weight_decouple", "type": "toggle", "default": True, "section": "optimizer", "desc_key": "field.adopt_weight_decouple", "target": "merged", "show_if": {"key": "optimizer_type", "eq": ADOPT_OPTIMIZER_TYPE}, "hint_key": "field.adopt_weight_decoupleHint", "doc_slug": "optimizers", "doc_anchor": "adopt-options"},
{"key": "adopt_cautious", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.adopt_cautious", "target": "merged", "show_if": {"key": "optimizer_type", "eq": ADOPT_OPTIMIZER_TYPE}, "hint_key": "field.adopt_cautiousHint", "doc_slug": "optimizers", "doc_anchor": "adopt-options"},
# ── Adan 专用参数 ──
{"key": "adan_weight_decouple", "type": "toggle", "default": True, "section": "optimizer", "desc_key": "field.adan_weight_decouple", "target": "merged", "show_if": {"key": "optimizer_type", "eq": ADAN_OPTIMIZER_TYPE}, "hint_key": "field.adan_weight_decoupleHint", "doc_slug": "optimizers", "doc_anchor": "adan-options"},
# ── MARS 专用参数 ──
{"key": "mars_gamma", "type": "number", "default": 0.025, "section": "optimizer", "desc_key": "field.mars_gamma", "target": "merged", "min": 0, "step": 0.005, "show_if": {"key": "optimizer_type", "eq": MARS_OPTIMIZER_TYPE}, "hint_key": "field.mars_gammaHint", "doc_slug": "optimizers", "doc_anchor": "mars-options"},
{"key": "mars_type", "type": "select", "default": "adamw", "section": "optimizer", "desc_key": "field.mars_type", "target": "merged", "show_if": {"key": "optimizer_type", "eq": MARS_OPTIMIZER_TYPE}, "options": [{"v": "adamw", "l": "adamw", "dk": "opt.mars_type_adamw"}, {"v": "lion", "l": "lion", "dk": "opt.mars_type_lion"}, {"v": "shampoo", "l": "shampoo", "dk": "opt.mars_type_shampoo"}], "hint_key": "field.mars_typeHint", "doc_slug": "optimizers", "doc_anchor": "mars-options"},
{"key": "mars_cautious", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.mars_cautious", "target": "merged", "show_if": {"key": "optimizer_type", "eq": MARS_OPTIMIZER_TYPE}, "hint_key": "field.mars_cautiousHint", "doc_slug": "optimizers", "doc_anchor": "mars-options"},
{"key": "mars_optimize_1d", "type": "toggle", "default": True, "section": "optimizer", "desc_key": "field.mars_optimize_1d", "target": "merged", "show_if": {"key": "optimizer_type", "eq": MARS_OPTIMIZER_TYPE}, "hint_key": "field.mars_optimize_1dHint", "doc_slug": "optimizers", "doc_anchor": "mars-options"},
# ── LoRA-RITE 专用参数 ──
{"key": "lorarite_clip_unmagnified_grad", "type": "number", "default": 1.0, "section": "optimizer", "desc_key": "field.lorarite_clip_unmagnified_grad", "target": "merged", "min": 0, "step": 0.1, "show_if": {"key": "optimizer_type", "eq": LORARITE_OPTIMIZER_TYPE}, "hint_key": "field.lorarite_clip_unmagnified_gradHint", "doc_slug": "optimizers", "doc_anchor": "lorarite-options"},
# ── SOAP 专用参数 ──
# 字段名与 optimizer_args 同名（不加 soap_ 前缀，与 LoRA-Muon 的 momentum/ns_steps 一致，
# 界面 field-key 直接显示这个名字）；i18n 键仍按 field.soap_* 命名空间存放。
{"key": "max_precondition_dim", "type": "number", "default": SOAP_MAX_PRECONDITION_DIM_DEFAULT, "section": "optimizer", "desc_key": "field.soap_max_precondition_dim", "target": "merged", "min": 1, "step": 1, "show_if": {"key": "optimizer_type", "eq": SOAP_OPTIMIZER_TYPE}, "hint_key": "field.soap_max_precondition_dimHint", "doc_slug": "optimizers", "doc_anchor": "soap-options"},
{"key": "precondition_frequency", "type": "number", "default": 10, "section": "optimizer", "desc_key": "field.soap_precondition_frequency", "target": "merged", "min": 1, "step": 1, "show_if": {"key": "optimizer_type", "eq": SOAP_OPTIMIZER_TYPE}, "hint_key": "field.soap_precondition_frequencyHint", "doc_slug": "optimizers", "doc_anchor": "soap-options"},
{"key": "shampoo_beta", "type": "number", "default": "", "section": "optimizer", "desc_key": "field.soap_shampoo_beta", "target": "merged", "min": 0, "max": 0.999999, "step": 0.001, "show_if": {"key": "optimizer_type", "eq": SOAP_OPTIMIZER_TYPE}, "hint_key": "field.soap_shampoo_betaHint", "doc_slug": "optimizers", "doc_anchor": "soap-options"},
{"key": "normalize_gradient", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.soap_normalize_gradient", "target": "merged", "show_if": {"key": "optimizer_type", "eq": SOAP_OPTIMIZER_TYPE}, "hint_key": "field.soap_normalize_gradientHint", "doc_slug": "optimizers", "doc_anchor": "soap-options"},
{"key": "correct_bias", "type": "toggle", "default": True, "section": "optimizer", "desc_key": "field.soap_correct_bias", "target": "merged", "show_if": {"key": "optimizer_type", "eq": SOAP_OPTIMIZER_TYPE}, "hint_key": "field.soap_correct_biasHint", "doc_slug": "optimizers", "doc_anchor": "soap-options"},
{"key": "precondition_1d", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.soap_precondition_1d", "target": "merged", "show_if": {"key": "optimizer_type", "eq": SOAP_OPTIMIZER_TYPE}, "hint_key": "field.soap_precondition_1dHint", "doc_slug": "optimizers", "doc_anchor": "soap-options"},
# ── Optimizer Merged: betas / eps ──
{"key": "betas", "type": "text", "section": "optimizer", "desc_key": "field.betas", "target": "merged", "hint_key": "field.betasHint", "hint_key_by": {"key": "optimizer_type", "values": _SD_BETA_HINTS}, "doc_slug": "optimizers", "doc_anchor": "betas", "show_if": show_if_one_of("optimizer_type", tuple(_SD_BETA_HINTS)), "auto_value": SD_OPTIMIZER_AUTO_VALUES["betas"]},
{"key": "eps", "type": "text", "section": "optimizer", "desc_key": "field.eps", "target": "merged", "hint_key": "field.epsHint", "hint_key_by": {"key": "optimizer_type", "values": {ADOPT_OPTIMIZER_TYPE: "field.epsHint_adopt", LORARITE_OPTIMIZER_TYPE: "field.epsHint_lorarite", PRODIGYPLUS_OPTIMIZER_TYPE: "field.epsHint_prodigyplus"}}, "doc_slug": "optimizers", "doc_anchor": "eps", "show_if": show_if_one_of("optimizer_type", tuple(selector for selector in _SD_OPTIMIZER_SELECTORS if selector in _SD_EPS_OPTIMIZERS)), "auto_value": SD_OPTIMIZER_AUTO_VALUES["eps"]},
# ── CAME 专用参数 ──
{"key": "came_weight_decouple", "type": "toggle", "default": True, "section": "optimizer", "desc_key": "field.came_weight_decouple", "target": "merged", "hint_key": "field.came_weight_decoupleHint", "show_if": {"key": "optimizer_type", "eq": "pytorch_optimizer.CAME"}, "doc_slug": "optimizers", "doc_anchor": "came-options"},
{"key": "came_fixed_decay", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.came_fixed_decay", "target": "merged", "hint_key": "field.came_fixed_decayHint", "show_if": [{"key": "optimizer_type", "eq": "pytorch_optimizer.CAME"}, {"key": "came_weight_decouple", "eq": True}], "doc_slug": "optimizers", "doc_anchor": "came-options"},
{"key": "came_clip_threshold", "type": "number", "default": 1.0, "section": "optimizer", "desc_key": "field.came_clip_threshold", "target": "merged", "step": 0.1, "min": 0.1, "hint_key": "field.came_clip_thresholdHint", "show_if": {"key": "optimizer_type", "eq": "pytorch_optimizer.CAME"}, "doc_slug": "optimizers", "doc_anchor": "came-options"},
{"key": "came_ams_bound", "type": "toggle", "default": False, "section": "optimizer", "desc_key": "field.came_ams_bound", "target": "merged", "hint_key": "field.came_ams_boundHint", "show_if": {"key": "optimizer_type", "eq": "pytorch_optimizer.CAME"}, "doc_slug": "optimizers", "doc_anchor": "came-options"},
{"key": "came_eps1", "type": "text", "default": "1e-30", "section": "optimizer", "desc_key": "field.came_eps1", "target": "merged", "hint_key": "field.came_eps1Hint", "show_if": {"key": "optimizer_type", "eq": CAME_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "came-options"},
{"key": "came_eps2", "type": "text", "default": "1e-16", "section": "optimizer", "desc_key": "field.came_eps2", "target": "merged", "hint_key": "field.came_eps2Hint", "show_if": {"key": "optimizer_type", "eq": CAME_OPTIMIZER_TYPE}, "doc_slug": "optimizers", "doc_anchor": "came-options"},
{"key": "optimizer_args_custom", "type": "textarea", "default": "", "section": "optimizer", "desc_key": "field.optimizer_args_custom", "target": "ui", "hint_key": "field.optimizer_args_customHint"},
# ── Regularization & Loss ──
{"key": "loss_type", "type": "select", "default": "l2", "section": "regularization", "desc_key": "field.loss_type", "target": "toml", "options": [{"v": "l2", "l": "L2", "dk": "opt.loss_type_l2"}, {"v": "l1", "l": "L1", "dk": "opt.loss_type_l1"}, {"v": "huber", "l": "Huber", "dk": "opt.loss_type_huber"}, {"v": "smooth_l1", "l": "Smooth L1", "dk": "opt.loss_type_smooth_l1"}], "omit_default": True},
{"key": "huber_schedule", "type": "select", "default": "exponential", "section": "regularization", "desc_key": "field.huber_schedule", "target": "toml", "show_if": {"key": "loss_type", "eq": "huber", "_or": ["smooth_l1"]}, "options": [{"v": "snr", "l": "SNR", "dk": "opt.huber_schedule_snr", "group": "sdxl"}, {"v": "constant", "l": "constant", "dk": "opt.huber_schedule_constant"}, {"v": "exponential", "l": "exponential", "dk": "opt.huber_schedule_exponential"}]},
{"key": "huber_c", "type": "number", "default": 0.1, "section": "regularization", "desc_key": "field.huber_c", "target": "toml", "step": 0.01, "show_if": {"key": "loss_type", "eq": "huber", "_or": ["smooth_l1"]}, "omit_default": True},
{"key": "huber_scale", "type": "number", "default": 1.0, "section": "regularization", "desc_key": "field.huber_scale", "target": "toml", "step": 0.1, "show_if": {"key": "loss_type", "eq": "huber", "_or": ["smooth_l1"]}, "omit_default": True},
# 噪声/损失正则化族（仅 SDXL 路径消费；Anima 走 rectified-flow，flux_train_utils.get_noisy_model_input_and_timesteps
# 不读 noise_offset/adaptive_noise_scale/multires_noise_*；min_snr/debiased 仅 sdxl_train.py/fine_tune.py 消费）。
    {"key": "min_snr_gamma", "type": "number", "section": "regularization", "desc_key": "field.min_snr_gamma", "doc_slug": "timesteps", "doc_anchor": "sdxl-loss", "target": "toml", "step": 1, "hint_key": "field.min_snr_gammaHint", "group": "sdxl"},
    {"key": "debiased_estimation_loss", "type": "toggle", "default": False, "section": "regularization", "desc_key": "field.debiased_estimation_loss", "doc_slug": "timesteps", "doc_anchor": "sdxl-loss", "target": "toml", "omit_default": True, "group": "sdxl"},
    {"key": "noise_offset", "type": "number", "section": "regularization", "desc_key": "field.noise_offset", "target": "toml", "step": 0.001, "hint_key": "field.noise_offsetHint", "group": "sdxl"},
    {"key": "noise_offset_random_strength", "type": "toggle", "default": False, "section": "regularization", "desc_key": "field.noise_offset_random_strength", "target": "toml", "show_if": {"key": "noise_offset", "neq": ""}, "omit_default": True, "group": "sdxl"},
    {"key": "adaptive_noise_scale", "type": "number", "section": "regularization", "desc_key": "field.adaptive_noise_scale", "target": "toml", "step": 0.001, "show_if": {"key": "noise_offset", "neq": ""}, "group": "sdxl"},
    {"key": "multires_noise_iterations", "type": "number", "section": "regularization", "desc_key": "field.multires_noise_iterations", "doc_slug": "timesteps", "doc_anchor": "sdxl-loss", "target": "toml", "min": 0, "step": 1, "group": "sdxl", "hint_key": "field.multires_noise_iterationsHint"},
    {"key": "multires_noise_discount", "type": "number", "default": 0.3, "section": "regularization", "desc_key": "field.multires_noise_discount", "target": "toml", "step": 0.01, "show_if": {"key": "multires_noise_iterations", "neq": ""}, "group": "sdxl", "omit_default": True, "hint_key": "field.multires_noise_discountHint"},
{"key": "ip_noise_gamma", "type": "number", "section": "regularization", "desc_key": "field.ip_noise_gamma", "target": "toml", "step": 0.001},
{"key": "ip_noise_gamma_random_strength", "type": "toggle", "default": False, "section": "regularization", "desc_key": "field.ip_noise_gamma_random_strength", "target": "toml", "show_if": {"key": "ip_noise_gamma", "neq": ""}, "omit_default": True},
# ── Performance & Cache ──
{"key": "xformers", "type": "toggle", "default": True, "section": "performance", "desc_key": "field.xformers", "target": "toml", "group": "sdxl"},
{"key": "sdpa", "type": "toggle", "default": False, "section": "performance", "desc_key": "field.sdpa", "target": "toml", "group": "sdxl", "omit_default": True},
{"key": "attn_mode", "type": "select", "default": "torch", "section": "performance", "desc_key": "field.attn_mode", "target": "toml", "group": "anima", "options": [{"v": "torch", "l": "torch", "dk": "opt.attn_mode_torch"}, {"v": "flash", "l": "flash", "dk": "opt.attn_mode_flash"}, {"v": "xformers", "l": "xformers", "dk": "opt.attn_mode_xformers"}]},
{"key": "split_attn", "type": "toggle", "default": False, "section": "performance", "desc_key": "field.split_attn", "target": "toml", "group": "anima", "auto_value": [{"watch": "attn_mode", "when": "xformers", "set": True, "set_if_default": True}], "readonly_if": {"key": "attn_mode", "eq": "xformers", "reason_key": "field.split_attnXformersLocked"}},
    # Anima: TF32 / cuDNN — Ampere+ GPU 几乎免费的加速
    shared_training_field('cuda_allow_tf32', default=True, target="toml", group="anima"),
    shared_training_field('cuda_cudnn_benchmark', default=True, target="toml", group="anima"),
{"key": "cache_latents", "type": "toggle", "default": True, "section": "performance", "desc_key": "field.cache_latents", "target": "toml", "readonly_if": {"key": "random_crop", "eq": True, "reason_key": "field.cache_latentsLocked"}},
{"key": "cache_latents_to_disk", "type": "toggle", "default": True, "section": "performance", "desc_key": "field.cache_latents_to_disk", "hint_key": "field.cache_latents_to_diskHint", "target": "toml", "readonly_if": {"key": "random_crop", "eq": True, "reason_key": "field.cache_latentsLocked"}},
# 文本编码器输出缓存：默认开启（配合默认 network_train_unet_only=True，纯收益，大幅省显存提速）
# cache_text_encoder_outputs 与 caption dropout/shuffle 互斥（sd-scripts is_text_encoder_output_cacheable
# 在 shuffle_caption / caption_tag_dropout_rate>0 时返回 false → anima_train_network.py assert 失败）。
# 双重保护：前端 setField 联动自动关 cache（caption 互斥项激活时）+ readonly_if_any 锁定防用户回开
# （任一互斥项激活期间 cache 开关灰显，光自动关不够，用户还能手动再开回 true）。
{"key": "cache_text_encoder_outputs", "type": "toggle", "default": True, "section": "performance", "desc_key": "field.cache_text_encoder_outputs", "target": "toml", "hint_key": "field.cache_text_encoder_outputsHint", "readonly_if_any": [{"key": "shuffle_caption", "eq": True}, {"key": "caption_tag_dropout_rate", "neq": 0}, {"key": "caption_dropout_every_n_epochs", "neq": 0}, [{"key": "model_train_type", "eq": "sdxl-lora"}, {"key": "caption_dropout_rate", "neq": 0}]], "readonly_reason_key": "field.cache_text_encoder_outputsLocked"},
# to_disk 联动 cache=true 已由 sd-scripts 后端兜底（anima_train_network.py:56-58），前端 auto_value 规则
# 曾经 watch 自身导致用户把 to_disk 切回 false 时把 cache 复位为 default=True（switchTrainType 后被偷开），删除。
{"key": "cache_text_encoder_outputs_to_disk", "type": "toggle", "default": False, "section": "performance", "desc_key": "field.cache_text_encoder_outputs_to_disk", "hint_key": "field.cache_text_encoder_outputs_to_diskHint", "target": "toml", "readonly_if_any": [{"key": "shuffle_caption", "eq": True}, {"key": "caption_tag_dropout_rate", "neq": 0}, {"key": "caption_dropout_every_n_epochs", "neq": 0}, [{"key": "model_train_type", "eq": "sdxl-lora"}, {"key": "caption_dropout_rate", "neq": 0}]], "readonly_reason_key": "field.cache_text_encoder_outputsLocked"},
{"key": "no_half_vae", "type": "toggle", "default": False, "section": "performance", "desc_key": "field.no_half_vae", "target": "toml", "group": "sdxl", "omit_default": True},
{"key": "lowram", "type": "toggle", "default": False, "section": "performance", "desc_key": "field.lowram", "target": "toml", "omit_default": True},
    # Anima: VAE performance
    {"key": "qwen_image_vae_2d", "type": "toggle", "default": True, "section": "performance", "desc_key": "field.qwen_image_vae_2d", "hint_key": "field.qwen_image_vae_2dHint", "target": "toml", "group": "anima"},
    {"key": "vae_chunk_size", "type": "number", "default": "", "section": "performance", "desc_key": "field.vae_chunk_size", "target": "toml", "min": 2, "step": 2, "group": "anima", "hint_key": "field.vae_chunk_sizeHint"},
    {"key": "vae_disable_cache", "type": "toggle", "default": False, "section": "performance", "desc_key": "field.vae_disable_cache", "target": "toml", "group": "anima", "readonly_if": {"key": "qwen_image_vae_2d", "eq": True, "reason_key": "field.vae_disable_cache2dLocked"}},
    {"key": "vae_batch_size", "type": "number", "default": "", "section": "performance", "desc_key": "field.vae_batch_size", "target": "toml", "min": 1, "step": 1, "hint_key": "field.vae_batch_sizeHint"},
    {"key": "blocks_to_swap", "type": "number", "section": "performance", "desc_key": "field.blocks_to_swap", "target": "toml", "min": 0, "step": 1, "group": "anima", "hint_key": "field.blocks_to_swapHint"},
    {"key": "block_swap_h2d_only", "type": "toggle", "default": False, "section": "performance", "desc_key": "field.block_swap_h2d_only", "hint_key": "field.block_swap_h2d_onlyHint", "target": "toml", "group": ["anima", "moss_image"], "show_if": {"key": "blocks_to_swap", "neq": 0}, "omit_default": True},
    shared_training_field('block_swap_ring_size', default=2, target="toml", group=["anima", "moss_image"]),
    {"key": "use_pinned_memory_for_block_swap", "type": "toggle", "default": False, "section": "performance", "desc_key": "field.use_pinned_memory_for_block_swap", "hint_key": "field.use_pinned_memory_for_block_swapHint", "target": "toml", "group": ["anima", "moss_image"], "show_if": [{"key": "blocks_to_swap", "neq": 0}, {"key": "block_swap_h2d_only", "eq": True}], "omit_default": True},
    # 两种激活卸载与换块互斥，由 option_contracts 在校验和适配入口共同检查。
    {"key": "cpu_offload_checkpointing", "type": "toggle", "default": False, "section": "performance", "desc_key": "field.cpu_offload_checkpointing", "target": "toml", "group": "anima", "hint_key": "field.cpu_offload_checkpointingHint", "omit_default": True},
    {"key": "unsloth_offload_checkpointing", "type": "toggle", "default": False, "section": "performance", "desc_key": "field.unsloth_offload_checkpointing", "target": "toml", "group": "anima", "hint_key": "field.unsloth_offload_checkpointingHint", "omit_default": True},
    # torch.compile（通用 accelerate 版，SDXL 用；Anima 请用下方 compile 系列）
    {"key": "torch_compile", "type": "toggle", "default": False, "section": "performance", "desc_key": "field.torch_compile", "target": "toml", "group": "sdxl", "hint_key": "field.torch_compileHint"},
    {"key": "dynamo_backend", "type": "select", "default": "inductor", "section": "performance", "desc_key": "field.dynamo_backend", "target": "toml", "show_if": {"key": "torch_compile", "eq": True}, "hint_key": "field.dynamo_backendHint", "group": "sdxl", "options": [{"v": "inductor", "l": "inductor", "dk": "opt.dynamo_backend_inductor"}, {"v": "eager", "l": "eager", "dk": "opt.dynamo_backend_eager"}, {"v": "cudagraphs", "l": "cudagraphs", "dk": "opt.dynamo_backend_cudagraphs"}]},
    # Anima/MOSS 块级编译可与换块并用，但必须关闭 fullgraph。
    {"key": "compile", "type": "toggle", "default": False, "section": "performance", "desc_key": "field.compile", "target": "toml", "group": "anima", "hint_key": "field.compileHint"},
    shared_training_field('compile_backend', default="inductor", target="toml", group="anima"),
    shared_training_field('compile_mode', default="default", target="toml", group="anima"),
    shared_training_field('compile_dynamic', default="auto", target="toml", group="anima"),
    shared_training_field('compile_fullgraph', default=False, target="toml", group="anima"),
    shared_training_field('compile_cache_size_limit', default="", target="toml", group="anima"),
    # DataLoader
    shared_training_field('persistent_data_loader_workers', default=True, target="toml"),
    shared_training_field('max_data_loader_n_workers', default="", default_by_group={"anima": 2}, target="toml"),
    {"key": "vram_limit_fraction", "type": "number", "default": "", "section": "performance", "desc_key": "field.vram_limit_fraction", "hint_key": "field.vram_limit_fractionHint", "target": "toml", "min": 0, "min_exclusive": True, "max": 1, "step": 0.05, "doc_slug": "memory-optimization", "doc_anchor": "vram-limit-fraction", "quick_actions": [{"label": "0.9", "value": 0.9}]},
# ── Save ──
shared_training_field('output_name', default="my_lora", target="toml"),
shared_training_field('output_dir', default="./output", target="toml"),
{"key": "save_model_as", "type": "select", "default": "safetensors", "section": "save", "desc_key": "field.save_model_as", "target": "toml", "options": [{"v": "safetensors", "l": "safetensors", "dk": "opt.save_model_as_safetensors"}, {"v": "pt", "l": "pt", "dk": "opt.save_model_as_pt"}, {"v": "ckpt", "l": "ckpt", "dk": "opt.save_model_as_ckpt"}]},
shared_training_field('save_precision', default="bf16", target="toml"),
shared_training_field('save_every_n_epochs', default=1, target="toml"),
    shared_training_field('save_every_n_steps', default="", target="toml"),
    shared_training_field('save_last_n_epochs', default="", target="toml"),
    *training_metric_fields(),
shared_training_field('save_state', default=False, target="toml", omit_default=True),
    shared_training_field('save_last_n_epochs_state', default="", target="toml"),
    shared_training_field('save_state_on_train_end', default=False, target="toml", omit_default=True),
{"key": "logging_dir", "type": "text", "default": "./logs", "section": "save", "desc_key": "field.logging_dir", "target": "toml", "hidden": True},
{"key": "log_with", "type": "select", "default": "tensorboard", "section": "save", "desc_key": "field.log_with", "target": "toml", "hidden": True, "options": [{"v": "tensorboard", "l": "TensorBoard", "dk": "opt.log_with_tensorboard"}, {"v": "wandb", "l": "Weights & Biases", "dk": "opt.log_with_wandb"}, {"v": "all", "l": "TensorBoard + WandB", "dk": "opt.log_with_all"}]},
# ── Caption ──
{"key": "caption_extension", "type": "text", "default": ".txt", "section": "caption", "desc_key": "field.caption_extension", "target": "toml"},
{"key": "max_token_length", "type": "select", "default": 225, "section": "caption", "desc_key": "field.max_token_length", "target": "toml", "group": "sdxl", "options": [{"v": 150, "l": "150", "dk": "opt.max_token_length_150"}, {"v": 225, "l": "225", "dk": "opt.max_token_length_225"}]},
{"key": "qwen3_max_token_length", "type": "number", "default": 512, "section": "caption", "desc_key": "field.qwen3_max_token_length", "target": "toml", "min": 1, "step": 1, "group": "anima", "hint_key": "field.qwen3TokenLengthHint"},
{"key": "t5_max_token_length", "type": "number", "default": 512, "section": "caption", "desc_key": "field.t5_max_token_length", "target": "toml", "min": 1, "step": 1, "group": "anima", "hint_key": "field.t5TokenLengthHint"},
# shuffle_caption 与 cache_text_encoder_outputs 互斥：默认关闭以让推荐默认 cache=true 可用。
# 用户主动开启 shuffle 时会触发 cache 的 readonly 锁定（见 performance 段对 cache_text_encoder_outputs 的注释）。
{"key": "shuffle_caption", "type": "toggle", "default": False, "section": "caption", "desc_key": "field.shuffle_caption", "target": "toml"},
{"key": "keep_tokens", "type": "number", "default": 0, "section": "caption", "desc_key": "field.keep_tokens", "target": "toml", "min": 0, "omit_default": True, "show_if_any": [[{"key": "shuffle_caption", "eq": True}], [{"key": "caption_tag_dropout_rate", "neq": 0}]]},
{"key": "weighted_captions", "type": "toggle", "default": False, "section": "caption", "desc_key": "field.weighted_captions", "target": "toml", "omit_default": True, "group": "sdxl"},  # Anima 的 AnimaTokenizeStrategy 未实现 tokenize_with_weights，对 Anima 无效
{"key": "caption_dropout_rate", "type": "number", "section": "caption", "desc_key": "field.caption_dropout_rate", "target": "toml", "min": 0, "max": 1, "step": 0.01},
{"key": "caption_dropout_every_n_epochs", "type": "number", "section": "caption", "desc_key": "field.caption_dropout_every_n_epochs", "target": "toml", "min": 0},
{"key": "caption_tag_dropout_rate", "type": "number", "default": 0, "section": "caption", "desc_key": "field.caption_tag_dropout_rate", "target": "toml", "min": 0, "max": 1, "step": 0.01, "omit_default": True},
# ── Preview ──
{"key": "enable_preview", "type": "toggle", "default": False, "section": "preview", "desc_key": "field.enable_preview", "target": "ui"},
{"key": "preview_sampler", "type": "select", "default": "euler", "section": "preview", "desc_key": "field.preview_sampler", "target": "ui", "group": ["anima", "moss_image"], "show_if": {"key": "enable_preview", "eq": True}, "options": [
    {"v": "euler", "l": "Euler"}, {"v": "er_sde", "l": "ER-SDE"}, {"v": "euler_a", "l": "Euler ancestral"},
    {"v": "dpmpp_2m", "l": "DPM++ 2M"}, {"v": "heun", "l": "Heun"},
]},
{"key": "preview_scheduler", "type": "select", "default": "native", "section": "preview", "desc_key": "field.preview_scheduler", "target": "ui", "group": ["anima", "moss_image"], "show_if": {"key": "enable_preview", "eq": True}, "options": [
    {"v": "native", "l": "Native", "label_key": "opt.preview_scheduler_native"}, {"v": "simple", "l": "simple"},
    {"v": "sgm_uniform", "l": "sgm_uniform"}, {"v": "beta", "l": "beta"}, {"v": "beta57", "l": "beta57"},
    {"v": "normal", "l": "normal"}, {"v": "karras", "l": "karras"}, {"v": "exponential", "l": "exponential"},
]},
{"key": "preview_loras", "type": "lora-list", "default": [], "section": "preview", "desc_key": "field.preview_loras", "hint_key": "field.preview_lorasHint", "target": "ui", "group": ["anima", "moss_image"], "show_if": {"key": "enable_preview", "eq": True}},
*quality_prompt_fields("enable_preview"),
# Only imported prompt files need a path control; clearing it restores inline prompts.
{"key": "sample_prompts", "type": "text", "default": "", "section": "preview", "desc_key": "field.previewPromptFile", "hint_key": "field.previewPromptFileHint", "target": "toml", "nested": False, "show_if": {"key": "sample_prompts", "neq": ""}},
{"key": "positive_prompts", "type": "textarea", "default": "", "section": "preview", "desc_key": "field.sample_prompts", "target": "ui", "hint_key": "field.sample_promptsHint", "show_if": {"key": "enable_preview", "eq": True}},
# Retain existing saved configurations. New manual prompts are edited in the running task's preview dialog.
{"key": "reserved_prompts", "type": "hidden", "default": "", "section": "preview", "desc_key": "control.reserved", "target": "ui", "group": ["anima", "sdxl", "moss_image"], "hidden": True},
{"key": "negative_prompts", "type": "textarea", "default": "", "section": "preview", "desc_key": "field.negative_prompts", "target": "ui", "show_if": {"key": "enable_preview", "eq": True}},
    # 仅 SDXL 暴露采样器（sd-scripts 的 diffusers scheduler 路径）。
    # Anima 采样写死 Euler flow-match，sample_sampler 是假参数，故按 group:sdxl 隐藏。
    {"key": "sample_sampler", "type": "select", "default": "euler_a", "section": "preview", "desc_key": "field.sample_sampler", "target": "toml", "group": "sdxl", "show_if": {"key": "enable_preview", "eq": True}, "options": [
        {"v": "euler_a", "l": "euler_a", "dk": "opt.sample_sampler_euler_a"},
        {"v": "euler", "l": "euler", "dk": "opt.sample_sampler_euler"},
        {"v": "ddim", "l": "ddim", "dk": "opt.sample_sampler_ddim"},
        {"v": "lms", "l": "lms", "dk": "opt.sample_sampler_lms"},
        {"v": "heun", "l": "heun", "dk": "opt.sample_sampler_heun"},
        {"v": "dpmsolver++", "l": "dpmsolver++", "dk": "opt.sample_sampler_dpmsolver_plus"},
        {"v": "dpmsingle", "l": "dpmsingle", "dk": "opt.sample_sampler_dpmsingle"},
        {"v": "dpm_2", "l": "dpm_2", "dk": "opt.sample_sampler_dpm_2"},
        {"v": "dpm_2_a", "l": "dpm_2_a", "dk": "opt.sample_sampler_dpm_2_a"},
        {"v": "pndm", "l": "pndm", "dk": "opt.sample_sampler_pndm"},
    ]},
    {"key": "sample_interval_mode", "type": "select", "default": "epochs", "section": "preview", "desc_key": "field.sample_interval_mode", "target": "ui", "show_if": {"key": "enable_preview", "eq": True}, "options": [{"v": "epochs", "l": "epochs", "label_key": "opt.interval_epochs"}, {"v": "steps", "l": "steps", "label_key": "opt.interval_steps"}, {"v": "none", "l": "none", "label_key": "opt.interval_none"}]},
    {"key": "sample_every_n_epochs", "type": "number", "default": 2, "section": "preview", "desc_key": "field.sample_every_n_epochs", "target": "toml", "min": 1, "step": 1, "layout_parent": "sample_interval_mode", "show_if": [{"key": "enable_preview", "eq": True}, {"key": "sample_interval_mode", "eq": "epochs"}]},
    {"key": "sample_every_n_steps", "type": "number", "default": 100, "section": "preview", "desc_key": "field.sample_every_n_steps", "target": "toml", "min": 1, "step": 1, "layout_parent": "sample_interval_mode", "show_if": [{"key": "enable_preview", "eq": True}, {"key": "sample_interval_mode", "eq": "steps"}]},
    {"key": "sample_at_first", "type": "toggle", "default": False, "section": "preview", "desc_key": "field.sample_at_first", "target": "toml", "omit_default": True, "show_if": {"key": "enable_preview", "eq": True}},
    {"key": "sample_cfg", "type": "number", "default": 7, "section": "preview", "desc_key": "field.sample_cfg", "target": "ui", "min": 1, "step": 0.5, "hint_key": "field.sample_cfgHint", "show_if": {"key": "enable_preview", "eq": True}},
# 预览分辨率默认 1024（SDXL/Anima 训练基准），原 512 在高分辨率模型下采样不具代表性
    {"key": "sample_width", "type": "number", "default": 1024, "section": "preview", "desc_key": "field.sample_width", "target": "ui", "hint_key": "field.sampleResolutionHint", "show_if": {"key": "enable_preview", "eq": True}},
    {"key": "sample_height", "type": "number", "default": 1024, "section": "preview", "desc_key": "field.sample_height", "target": "ui", "hint_key": "field.sampleResolutionHint", "show_if": {"key": "enable_preview", "eq": True}},
    {"key": "sample_seed", "type": "number", "default": 2333, "section": "preview", "desc_key": "field.sample_seed", "target": "ui", "hint_key": "field.sample_seedHint", "show_if": {"key": "enable_preview", "eq": True}},
    {"key": "sample_steps", "type": "number", "default": 24, "section": "preview", "desc_key": "field.sample_steps", "target": "ui", "min": 1, "step": 1, "hint_key": "field.sample_stepsHint", "show_if": {"key": "enable_preview", "eq": True}},
    # Anima flow-match 采样时间表 shift（类比 Karras 的 sigma 偏移）。
    # 由 get_sample_prompts 拼成 --fs 传入 sd-scripts；SDXL 不读，故 group:anima 仅 Anima 显示。
    {"key": "sample_flow_shift", "type": "number", "default": 3.0, "section": "preview", "desc_key": "field.sample_flow_shift", "hint_key": "field.sample_flow_shiftHint", "target": "ui", "group": "anima", "min": 0.01, "step": 0.05, "show_if": {"key": "enable_preview", "eq": True}},
]

from backend.training.config.moss_image import NETWORK_MODULES as MOSS_NETWORK_MODULES, extend_fields as _extend_moss_fields

_extend_moss_fields(FIELDS)

# 各训练配置共用弹窗的分组与稳定顺序；字段支持面和参数语义仍由各自定义。
apply_lycoris_panel_layout(FIELDS)

# Apply LyCORIS-specific field constraints.
_field_by_key = {field["key"]: field for field in FIELDS}
_field_by_key["dropout"]["max"] = 1
_field_by_key["lycoris_algo"]["hint_key"] = "field.lycoris_algoHint"
_field_by_key["lycoris_preset"]["hint_key"] = "field.lycoris_presetHint"
_field_by_key["bypass_mode"]["show_if"] = [
    {"key": "network_module", "eq": "lycoris.kohya"},
    {"key": "lycoris_algo", "neq": "full"},
]

# Titles identify the control; behavior, applicability, and defaults belong in hints.
_FIELD_HINTS_BY_KEY = {
    "train_data_dir": "field.train_data_dirHint",
    "min_bucket_reso": "field.min_bucket_resoHint",
    "max_bucket_reso": "field.max_bucket_resoHint",
    "adafactor_scale_parameter": "field.adafactor_scale_parameterHint",
    "adafactor_clip_threshold": "field.adafactor_clip_thresholdHint",
    "automagic_min_lr": "field.automagic_min_lrHint",
    "caption_dropout_every_n_epochs": "field.caption_dropout_every_n_epochsHint",
    "pretrained_model_name_or_path": "field.pretrained_model_name_or_pathHint",
    "vae": "field.vaeHint",
    "learning_rate": "field.learning_rateHint",
    "unet_lr": "field.unet_lrHint",
    "text_encoder_lr": "field.text_encoder_lrHint",
    "prodigy_d0": "field.prodigy_d0Hint",
    "lr_scheduler_power": "field.lr_scheduler_powerHint",
    "huber_c": "field.huber_cHint",
    "huber_scale": "field.huber_scaleHint",
    "adaptive_noise_scale": "field.adaptive_noise_scaleHint",
    "ip_noise_gamma": "field.ip_noise_gammaHint",
    "zero_terminal_snr": "field.zero_terminal_snrHint",
    "xformers": "field.xformersHint",
    "sdpa": "field.sdpaHint",
    "attn_mode": "field.attn_modeHint",
    "split_attn": "field.split_attnHint",
    "no_half_vae": "field.no_half_vaeHint",
    "vae_disable_cache": "field.vae_disable_cacheHint",
    "shuffle_caption": "field.shuffle_captionHint",
    "keep_tokens": "field.keep_tokensHint",
    "weighted_captions": "field.weighted_captionsHint",
    "caption_tag_dropout_rate": "field.caption_tag_dropout_rateHint",
    "caption_dropout_rate": "field.caption_dropout_rateHint",
    "negative_prompts": "field.negative_promptsHint",
    "use_scalar": "field.use_scalarHint",
    "decompose_both": "field.decompose_bothHint",
    "full_matrix": "field.full_matrixHint",
    "train_norm": "field.train_normHint",
    "bypass_mode": "field.bypass_modeHint",
    "cache_latents": "field.cache_latentsHint",
    "lowram": "field.lowramHint",
    "prodigy_d_coef": "field.prodigy_d_coefHint",
    "debiased_estimation_loss": "field.debiased_estimation_lossHint",
    "noise_offset_random_strength": "field.noise_offset_random_strengthHint",
    "ip_noise_gamma_random_strength": "field.ip_noise_gamma_random_strengthHint",
}
for _field in FIELDS:
    if _field["key"] in _FIELD_HINTS_BY_KEY:
        _field.setdefault("hint_key", _FIELD_HINTS_BY_KEY[_field["key"]])


# Only options with matching upstream VRAM measurements have a guide link.
_MEMORY_DOC_ANCHORS = {
    "gradient_checkpointing_skip_blocks": {
        "anima-lora": "anima-partial-checkpointing",
        "moss-image-lora": "moss-partial-checkpointing",
    },
    "blocks_to_swap": {
        "anima-lora": "block-swap",
        "krea2-lora": "block-swap",
        "moss-image-lora": "moss-block-swap",
    },
    "text_encoder_blocks_to_swap": {"moss-image-lora": "moss-text-encoder-swap"},
}
for _field in FIELDS:
    if _field["key"] in _MEMORY_DOC_ANCHORS:
        _anchors = _MEMORY_DOC_ANCHORS[_field["key"]]
        _field.update(doc_slug="memory-optimization", doc_anchor=next(iter(_anchors.values())),
                      doc_anchor_by_profile=_anchors)


# ═══════════════════════════════════════════════════════════════
# 派生集合（供 adapter.py 使用）
# ═══════════════════════════════════════════════════════════════

_SUPPORTED_FIELDS_CACHE: set[str] | None = None
_UI_ONLY_FIELDS_CACHE: set[str] | None = None


def get_supported_fields() -> set[str]:
    """返回需要传入 sd-scripts 的字段名集合（首次调用后缓存）"""
    global _SUPPORTED_FIELDS_CACHE
    if _SUPPORTED_FIELDS_CACHE is None:
        _SUPPORTED_FIELDS_CACHE = {f["key"] for f in FIELDS if f["target"] in ("toml", "merged")}
    return _SUPPORTED_FIELDS_CACHE


def get_ui_only_fields() -> set[str]:
    """返回仅 UI 使用、不传入 sd-scripts 的字段名集合（首次调用后缓存）"""
    global _UI_ONLY_FIELDS_CACHE
    if _UI_ONLY_FIELDS_CACHE is None:
        _UI_ONLY_FIELDS_CACHE = {f["key"] for f in FIELDS if f["target"] == "ui"}
    return _UI_ONLY_FIELDS_CACHE


# merged 字段 → 真正写进 optimizer_args 的参数名。界面按这个名字显示字段，
# 而表单键（如 came_clip_threshold）只作为内部命名空间，不写进配置文件。
# 所有优化器共用 FORM_ARGUMENTS，表单、校验和启动使用同一映射。
_MERGED_ARG_NAMES: dict[str, str] = {
    key: mapping.argument for key, mapping in FORM_ARGUMENTS.items()
}


# snake_case → camelCase key mapping for frontend
_FIELD_KEY_MAP = {
    "keep_empty": "keepEmpty",
    "toggle_key": "toggleKey",
    "default_by_group": "defaultByGroup",
    "value_type": "valueType",
    "min_exclusive": "minExclusive",
    "max_exclusive": "maxExclusive",
    "desc_key": "descKey",
    "hint_key": "hintKey",
    "hint_key_by": "hintKeyBy",
    "show_if": "showIf",
    "show_if_any": "showIfAny",
    "label_key": "labelKey",
    "arg_key": "argKey",
    "optimizer_arg_values": "optimizerArgValues",
    "dk": "dKey",
    "auto_value": "autoValue",
    "quick_actions": "quickActions",
    "readonly_if": "readonlyIf",
    "readonly_if_any": "readonlyIfAny",
    "reason_key": "reasonKey",
    "readonly_reason_key": "readonlyReasonKey",
    "set_target": "setTarget",
    "set_if_default": "setIfDefault",
    "omit_default": "omitDefault",
    "doc_slug": "docSlug",
    "doc_anchor_by_profile": "docAnchorByProfile",
    "doc_anchor": "docAnchor",
    "constraints_by_group": "constraintsByGroup",
    "layout_parent": "layoutParent",
    "keep_children_position": "keepChildrenPosition",
    "hint_key_panel": "hintKeyPanel",
    "lycoris_group": "lycorisGroup",
    "lycoris_order": "lycorisOrder",
    "scheduler_arg": "schedulerArg",
}


def _to_camel(field: dict) -> dict:
    """Convert field dict keys from snake_case to camelCase for frontend consumption."""
    result = {}
    for k, v in field.items():
        if k == "_or":
            continue  # internal to show_if, handled during show_if conversion
        new_key = _FIELD_KEY_MAP.get(k, k)
        # 递归处理嵌套的 option groups
        if k == "groups" and isinstance(v, list):
            result[new_key] = [
                {
                    "labelKey": g.get("label_key", g.get("label", "")),
                    "options": [_to_camel(o) for o in (g.get("options") or [])],
                }
                for g in v
            ]
        elif k in ("options", "quick_actions") and isinstance(v, list):
            result[new_key] = [_to_camel(o) for o in v]
        elif k == "show_if" and isinstance(v, dict):
            # Convert show_if; keep _or as "or" in camelCase
            converted = {}
            for sk, sv in v.items():
                if sk == "_or":
                    converted["or"] = sv
                elif sk == "neq":
                    converted["neq"] = sv
                else:
                    converted[sk] = sv
            result[new_key] = converted
        elif k == "show_if" and isinstance(v, list):
            # Multi-condition AND: list of dicts → list of converted dicts
            result[new_key] = [
                {("or" if sk == "_or" else ("neq" if sk == "neq" else sk)): sv
                 for sk, sv in cond.items()}
                for cond in v
            ]
        elif k == "show_if_any" and isinstance(v, list):
            # OR-of-ANDs: list[list[dict]] → 外层 OR，内层 AND 组各自转换
            result[new_key] = [
                [{("or" if sk == "_or" else ("neq" if sk == "neq" else sk)): sv
                  for sk, sv in cond.items()}
                 for cond in group]
                for group in v
            ]
        elif k == "readonly_if" and isinstance(v, dict):
            # Convert readonly_if similarly to show_if
            converted = {}
            for rk, rv in v.items():
                if rk == "_or":
                    converted["or"] = rv
                elif rk == "reason_key":
                    converted["reasonKey"] = rv
                else:
                    converted[rk] = rv
            result[new_key] = converted
        elif k == "readonly_if_any" and isinstance(v, list):
            # OR clauses; a nested list is an AND group.
            result[new_key] = [
                [
                    {("or" if ck == "_or" else ck): cv for ck, cv in cond.items()}
                    for cond in clause
                ]
                if isinstance(clause, list)
                else {("or" if ck == "_or" else ck): cv for ck, cv in clause.items()}
                for clause in v
            ]
        elif k == "auto_value" and isinstance(v, list):
            result[new_key] = [
                {_FIELD_KEY_MAP.get(ik, ik): iv for ik, iv in item.items()}
                for item in v
            ]
        else:
            result[new_key] = v

    # merged 字段（表单键只是界面用的命名空间，如 came_clip_threshold）补上真正写进
    # optimizer_args 的参数名，供界面按参数名显示；键名本身保持不动，配置与草稿不受影响。
    if field.get("target") == "merged":
        arg_name = _MERGED_ARG_NAMES.get(field.get("key"))
        if arg_name is not None:
            result["argKey"] = arg_name
            result["optimizerDefaults"] = OPTIMIZER_ARGUMENT_DEFAULTS.get(field["key"], {})
    key = field.get("key")
    if key == "train_mlp":
        result["excludePatternByProfile"] = dict(MLP_EXCLUDE_PATTERNS)
        result["excludeModules"] = list(MLP_EXCLUDE_MODULES)
        result["lycorisExcludePattern"] = LYCORIS_ANIMA_MLP_EXCLUDE
        result["lycorisPresets"] = list(LYCORIS_ANIMA_MLP_PRESETS)
    if key == "train_adaln":
        result["includePattern"] = ADALN_INCLUDE_PATTERN
    if key == "lycoris_anima_sd_default":
        result["excludeNames"] = list(LYCORIS_ANIMA_DEFAULT_EXCLUDES)
        result["excludeNamesWithAdaln"] = list(LYCORIS_ANIMA_BASE_EXCLUDES)
    if key in LORAPLUS_RATIO_KEYS:
        result["networkArg"] = key
        result["networkModules"] = [*LORAPLUS_NETWORK_MODULES, "lycoris.kohya"]
    if key in _NETWORK_ARG_MAP:
        result["networkArg"] = _NETWORK_ARG_MAP[key]
        result["networkModules"] = ["lycoris.kohya", *(
            module for module, mapping in NATIVE_NETWORK_ARG_MAP.items() if key in mapping
        )]
    if key == "train_text_embedder":
        result["networkArg"] = "train_text_embedder"
        # These native modules currently only consume the shared Anima name.
        result["networkArgByModule"] = {
            module: "train_llm_adapter" for module in ("networks.loha", "networks.lokr")
        }
        result["networkModules"] = list(MOSS_NETWORK_MODULES)
    return result


_fields_json_cache: dict | None = None


def field_applies_to_profile(field: dict, profile_id: str) -> bool:
    """Shared profile visibility for form persistence and runtime descriptions."""
    profiles = field.get("profiles")
    if isinstance(profiles, list):
        return profile_id in profiles
    if profile_id == "krea2-lora":
        return field.get("key") == "model_train_type"
    group = field.get("group")
    profile = PROFILES.get(profile_id)
    target = profile.group if profile else None
    return not group or group == "all" or (target is not None and (target in group if isinstance(group, list) else group == target))


def get_all_fields() -> list[dict]:
    """Return every frontend field, including profile-scoped external cores.

    ``FIELDS`` deliberately remains the sd-scripts schema because it is also
    used by the legacy TOML adapter.  Consumers that render or describe a run
    must use this helper so a musubi profile does not silently lose labels.

    Profile-scoped Krea definitions intentionally come first.  A few keys
    (for example ``optimizer_type``) have distinct schemas per runtime; the
    legacy definition must remain the last one for older consumers that build
    a key-indexed map without profile filtering.
    """
    from backend.training.fields.krea2_fields import KREA2_FIELDS

    return [*_krea2_ui_fields(KREA2_FIELDS), *FIELDS]


def _krea2_ui_fields(fields: list[dict]) -> list[dict]:
    """Align equivalent presentation while preserving Musubi values and conditions."""
    from backend.training.config.krea2_options import OPTIMIZER_ARGUMENTS
    from backend.training.config.krea2_optimizers import FIELD_ALIASES

    aliases = {
        "dit": "pretrained_model_name_or_path", "text_encoder": "qwen3",
        **{alias: key for key, alias in FIELD_ALIASES.items()},
        "krea_attention_backend": "attn_mode", "krea_split_attn": "split_attn",
        "enable_krea_samples": "enable_preview", "krea_sample_prompts": "positive_prompts",
    }
    # New Krea-only controls sit beside their corresponding shared control.
    anchors = {
        "dataset_cache_dir": ("train_data_dir", 0.1), "caption_extension": ("train_data_dir", 0.2),
        "krea_num_repeats": ("train_data_dir", 0.3), "krea_target_mode": ("network_module", 0.1),
        "krea_target_include": ("network_module", 0.2), "krea_target_exclude": ("network_module", 0.3),
        "krea_training_duration_mode": ("max_train_epochs", -0.1), "max_train_steps": ("max_train_epochs", 0.1),
        "gradient_checkpointing_cpu_offload": ("gradient_checkpointing", 0.1),
        "preserve_distribution_shape": ("max_timestep", 0.1), "num_timestep_buckets": ("max_timestep", 0.2),
        "krea_adamw_fused": ("optimizer_type", 0.1),
        "krea_latent_cache_device": ("cache_latents", 0),
        "krea_latent_cache_batch_size": ("cache_latents", 0.1),
        "krea_cache_vae_tiling": ("cache_latents", 0.2),
        "krea_text_cache_device": ("cache_text_encoder_outputs", 0),
        "text_cache_batch_size": ("cache_text_encoder_outputs", 0.1),
        "krea_cache_num_workers": ("cache_text_encoder_outputs", 0.2),
        "krea_cache_reuse": ("cache_text_encoder_outputs", 0.3),
        "fp8_base": ("convrot_int8", -0.1),
        "turbo_dit": ("sample_flow_shift", 0.1), "turbo_dit_cache": ("sample_flow_shift", 0.2),
        "turbo_lora": ("sample_flow_shift", 0.3), "turbo_lora_multiplier": ("sample_flow_shift", 0.4),
        "save_last_n_steps": ("save_every_n_steps", 0.1), "save_last_n_steps_state": ("save_last_n_epochs_state", 0.1),
    }
    references = {field["key"]: field for field in FIELDS}
    order = {field["key"]: index for index, field in enumerate(FIELDS)}
    # Match equivalent options by meaning when the two engines use different values.
    option_aliases = {
        "network_module": {"networks.lora_krea2": "networks.lora_anima"},
        "krea_attention_backend": {"sdpa": "torch", "flash_attn": "flash"},
        "weighting_scheme": {"none": "uniform"},
    }
    result = deepcopy(fields)
    positions = {}
    for index, field in enumerate(result):
        key = field["key"]
        if key in OPTIMIZER_ARGUMENTS:
            field["arg_key"] = OPTIMIZER_ARGUMENTS[key].argument
        shared_key = aliases.get(key, key)
        reference = references.get(shared_key)
        if reference:
            # Preserve dedicated Krea descriptions (field.krea_*) and sample switches.
            if (key not in {"enable_krea_samples"}
                    and not str(field.get("desc_key") or "").startswith("field.krea_")):
                field["desc_key"] = reference["desc_key"]
            has_explicit_doc_anchor = "doc_anchor" in field
            for metadata in ("doc_slug", "doc_anchor_by_profile", "doc_anchor", "keep_children_position", "optimizer_arg_values"):
                if metadata == "doc_anchor_by_profile" and has_explicit_doc_anchor:
                    continue
                if metadata in reference:
                    field.setdefault(metadata, reference[metadata])
            if key == "resume":
                field["section"] = reference["section"]
            option_order = {o["v"]: i for i, o in enumerate(reference.get("options", []))}
            if option_order and field.get("options"):
                field["options"].sort(key=lambda o: option_order.get(
                    option_aliases.get(key, {}).get(o["v"], o["v"]), len(option_order)))
        anchor, offset = anchors.get(key, (shared_key, 0))
        positions[key] = order.get(anchor, len(order) + index) + offset
    return sorted(result, key=lambda f: positions[f["key"]])


def get_fields_json() -> dict:
    """返回前端可用的字段定义 JSON"""
    global _fields_json_cache
    if _fields_json_cache is not None:
        return _fields_json_cache
    section_order = ["model", "network", "training", "optimizer", "regularization", "caption", "performance", "save", "preview", "misc"]
    sections: dict[str, list[dict]] = {}
    section_meta = {
        "model": {"title_key": "section.model"},
        "network": {"title_key": "section.network"},
        "training": {"title_key": "section.training"},
        "optimizer": {"title_key": "section.optimizer"},
        "regularization": {"title_key": "section.regularization"},
        "performance": {"title_key": "section.performance"},
        "save": {"title_key": "section.save"},
        "caption": {"title_key": "section.caption"},
        "preview": {"title_key": "section.preview"},
        "misc": {"title_key": "section.misc"},
    }

    for f in get_all_fields():
        section_name = f["section"]
        if section_name not in sections:
            sections[section_name] = {
                "key": section_name,
                "titleKey": section_meta.get(section_name, {}).get("title_key", f"section.{section_name}"),
                "fields": [],
            }
        sections[section_name]["fields"].append(_to_camel(f))

    # Render sections in defined order; skip sections with no visible fields
    result_sections = []
    for s_key in section_order:
        if s_key in sections and sections[s_key]["fields"]:
            result_sections.append(sections[s_key])

    result = {
        "sections": result_sections,
    }
    _fields_json_cache = result
    return result
