"""
Training Adapter — 配置适配层

UI JSON → TOML 转换：白名单过滤 + 字段映射 + 防御性过滤。
字段集从 field_registry.py 派生（Single Source of Truth）。
"""
from __future__ import annotations

import ast
import hashlib
import math
import sys
from pathlib import Path
from typing import Any

from tools.runtime_paths import runtime_cache_dir
from backend.utils.file_io import atomic_write_text, read_text
from backend.training.core_registry import PROFILES

# ── 字段集：从统一注册表派生（Single Source of Truth）──────
from backend.training.fields.field_registry import (
    ADALN_INCLUDE_MODULES,
    ADALN_INCLUDE_PATTERN,
    FIELDS,
    LORAPLUS_RATIO_KEYS,
    LYCORIS_ANIMA_BASE_EXCLUDES,
    LYCORIS_ANIMA_DEFAULT_EXCLUDES,
    LYCORIS_ANIMA_MLP_EXCLUDE,
    LYCORIS_ANIMA_MLP_PRESETS,
    LYCORIS_COMMON_ARG_MAP,
    LYCORIS_KOHYA_ONLY_ARG_MAP,
    LYCORIS_KOHYA_SPECIFIC_ARG_MAP,
    MLP_EXCLUDE_MODULES,
    MLP_EXCLUDE_PATTERNS,
    NATIVE_NETWORK_ARG_MAP,
    get_supported_fields,
    get_ui_only_fields,
    field_applies_to_profile,
    loraplus_applies,
)
from backend.training.config import toml_writer
from backend.training.config.storage_paths import TRAINING_PATH_FIELDS, normalize_training_path
from backend.training.config.optimizer_contracts import normalize_optimizer_config
from backend.training.config.optimizer_contracts import is_empty_optimizer_value as _is_empty_value
from backend.training.config.scheduler_config import normalize_scheduler_config
from backend.training.config.network_config import validate_network_preset

SUPPORTED_FIELDS = get_supported_fields()
UI_ONLY_FIELDS = get_ui_only_fields()
# merged 字段应由 UI 层合并进父字段（如 weight_decay→optimizer_args），adapter 不直接透传
MERGED_FIELDS = {f["key"] for f in FIELDS if f.get("target") == "merged"}

# Filter historical form leftovers using the same profile rules as persistence.
_FIELDS_BY_KEY = {f["key"]: f for f in FIELDS}

# ── 已知的可显示警告的 Anima 前缀字段 ─────────────────────────
ANIMA_KNOWN_PREFIX = {"anima_"}

# lycoris.kohya 模块下所有需从顶层 pop 掉的 UI 字段
LYCORIS_KOHYA_UI_FIELDS = (
    set(LYCORIS_COMMON_ARG_MAP.keys())
    | set(LYCORIS_KOHYA_ONLY_ARG_MAP.keys())
    | set(LYCORIS_KOHYA_SPECIFIC_ARG_MAP.keys())
)


def _filter_model_fields(source: dict[str, Any]) -> None:
    """移除其他训练类型的字段，避免历史表单残留进入 TOML。"""
    profile = PROFILES.get(str(source.get("model_train_type", "")))
    if profile is None or profile.engine_id != "sd_scripts":
        return
    for key in list(source):
        if not field_applies_to_profile(_FIELDS_BY_KEY.get(key, {}), profile.id):
            source.pop(key)


def _normalize_network_args(values: Any) -> list[str]:
    """
    规范化 network_args：
    - 去重（同 key 保留最后一个）
    - 过滤空/无效项
    - 过滤 key=NaN / key=undefined / key=null
    """
    if not isinstance(values, list):
        return []

    ordered: list[str] = []
    key_index: dict[str, int] = {}

    for raw in values:
        if not isinstance(raw, str):
            continue
        item = raw.strip()
        if not item or "=" not in item:
            continue
        key, value = item.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if value.lower() in {"undefined", "null", "nan"}:
            continue
        try:
            if math.isnan(float(value)):
                continue
        except (ValueError, TypeError):
            pass

        normalized = f"{key}={value}"
        if key in key_index:
            ordered[key_index[key]] = normalized
        else:
            key_index[key] = len(ordered)
            ordered.append(normalized)

    return ordered


def _normalize_path(value: str) -> str:
    """路径规范化：反斜杠 → 正斜杠"""
    if isinstance(value, str) and "\\" in value:
        return value.replace("\\", "/")
    return value


def _merge_network_fields(source: dict, network_args: list[str], arg_map: dict,
                          excluded: set[str] | frozenset[str] = frozenset()) -> None:
    """消费 UI 字段；不适用的字段也移除，避免泄漏到顶层 TOML。"""
    for ui_field, arg_key in arg_map.items():
        value = source.pop(ui_field, None)
        if ui_field not in excluded and not _is_empty_value(value):
            if isinstance(value, bool):
                value = str(value).lower()
            network_args.append(f"{arg_key}={value}")


def _merge_custom_args(source: dict, custom_key: str, target_key: str) -> None:
    """合并自定义参数到主参数列表"""
    custom = source.pop(custom_key, None)
    if not custom or not isinstance(custom, str) or not custom.strip():
        return

    existing = source.get(target_key)
    if isinstance(existing, str):
        existing = [existing]
    elif isinstance(existing, list):
        existing = list(existing)
    else:
        existing = []

    for line in custom.strip().split("\n"):
        line = line.strip()
        if line and "=" in line:
            existing.append(line)

    if existing:
        source[target_key] = existing


def _set_key_value_arg(values: list[str], key: str, value: Any) -> None:
    """Set one key=value item with last-write-wins ordering."""
    prefix = f"{key}="
    values[:] = [item for item in values if not item.strip().startswith(prefix)]
    if isinstance(value, bool):
        value = "True" if value else "False"
    values.append(f"{key}={value}")


def _remove_key_value_args(values: list[str], keys: tuple[str, ...]) -> list[str]:
    """Remove product-managed key=value arguments from an advanced argument list."""
    managed = set(keys)
    return [
        item
        for item in values
        if item.split("=", 1)[0].strip() not in managed
    ]


def _extract_keyed_patterns(
    network_args: list[str], key: str, extra: list[str] | tuple[str, ...] = ()
) -> tuple[list[str], list[str]]:
    """
    从 network_args 中提取并移除 key 项，与 extra 去重合并后返回 (remaining, patterns)。

    sd-scripts 端 network_args 解析为 net_kwargs 字典，同 key 后者覆盖前者——
    若用户在 network_args_custom 手写过同 key 项，须按最后一次有效赋值解析后
    取并集合成单条；无法按字面量解析时按单条模式保留原文，空值不覆盖已有项。
    """
    remaining: list[str] = []
    existing: list[str] = []
    for item in network_args:
        item_key, sep, value = item.partition("=")
        if sep and item_key.strip() == key:
            raw = value.strip()
            try:
                parsed = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                parsed = None
            if isinstance(parsed, list):
                existing = [str(p) for p in parsed]
            elif parsed is not None:
                existing = [str(parsed)]
            elif raw:
                existing = [raw]
        else:
            remaining.append(item)
    for pattern in extra:
        if pattern not in existing:
            existing.append(pattern)
    return remaining, existing


def _lycoris_scope_preset_content(preset_name: str, exclude_name: list[str]) -> str:
    """Build the upstream preset without creating or changing a file."""
    vendor_root = Path(__file__).resolve().parents[3] / "vendor"
    if str(vendor_root) not in sys.path:
        sys.path.insert(0, str(vendor_root))
    from lycoris.config import PRESET  # noqa: PLC0415

    if preset_name not in PRESET:
        raise ValueError(f"Unknown LyCORIS preset: {preset_name!r}")
    preset = {**PRESET[preset_name], "exclude_name": list(exclude_name)}
    return toml_writer.dumps(preset)


def _write_lycoris_scope_preset_file(preset_name: str, exclude_name: list[str]) -> str:
    """Materialize once: upstream consumes scope exclusions only from a preset file."""
    content = _lycoris_scope_preset_content(preset_name, exclude_name)
    digest = hashlib.sha1(content.encode("utf-8")).hexdigest()[:8]
    path = (
        runtime_cache_dir("lycoris")
        / f"anima_lycoris_preset_{preset_name}_{digest}.toml"
    )
    try:
        if read_text(path) == content:
            return str(path)
    except (FileNotFoundError, UnicodeDecodeError):
        pass
    atomic_write_text(path, content)
    return str(path)


def adapt_config(config: dict[str, Any], gpu_ids: Any = None) -> tuple[dict[str, Any], list[str]]:
    """
    将 UI JSON 配置转换为 sd-scripts TOML 配置。

    返回 (adapted_config, warnings)
    """
    source = config.copy()
    prompt_file = str(source.pop("prompt_file", "") or "").strip()
    if prompt_file:
        source["sample_prompts"] = prompt_file
    from backend.training.config.option_contracts import (
        effective_training_scope, normalize_sd_options, validate_sd_option_dependencies,
    )

    option_errors = validate_sd_option_dependencies(source)
    if option_errors:
        raise ValueError("\n".join(option_errors))
    normalize_sd_options(source)
    is_moss = source.get("model_train_type") == "moss-image-lora"
    if is_moss:
        from backend.training.config.moss_image import validate_config

        source.pop("vae_use_2d", None)
        _filter_model_fields(source)
        source.setdefault("network_module", "networks.lora_generic")
        errors = validate_config(source)
        if errors:
            raise ValueError("\n".join(errors))
    from backend.training.config.attention_config import normalize_attention_config

    normalize_attention_config(source)
    # lr_scheduler_type 已从产品配置移除；旧预设残留也不再透传给 sd-scripts。
    source.pop("lr_scheduler_type", None)
    try:
        tag_dropout_rate = float(source.get("caption_tag_dropout_rate") or 0)
    except (TypeError, ValueError):
        tag_dropout_rate = 0
    if tag_dropout_rate <= 0:
        source.pop("caption_tag_dropout_rate", None)
    if source.get("shuffle_caption") is not True and tag_dropout_rate <= 0:
        source.pop("keep_tokens", None)
    if source.get("cache_latents_to_disk") is True:
        source["cache_latents"] = True
    if source.get("enable_reg_data") is False:
        source.pop("reg_data_dir", None)
        source.pop("prior_loss_weight", None)
    adapted: dict[str, Any] = {}
    warnings: list[str] = []

    # Single-process loading has no workers to keep alive. Also covers imported presets.
    workers = source.get("max_data_loader_n_workers")
    try:
        zero_workers = not _is_empty_value(workers) and float(workers) == 0
    except (TypeError, ValueError):
        zero_workers = False  # Numeric validation reports malformed values separately.
    if zero_workers:
        if source.get("persistent_data_loader_workers") is True:
            warnings.append(
                "[Adjusted] persistent_data_loader_workers disabled because max_data_loader_n_workers is 0 / "
                "工作进程数为 0，已关闭持久化 DataLoader 工作进程"
            )
        source["persistent_data_loader_workers"] = False

    # ── 1. 合并自定义参数 ──────────────────────────────────
    _merge_custom_args(source, "network_args_custom", "network_args")

    # ── 2. 规范化 network_args ─────────────────────────────
    train_text_embedder = source.pop("train_text_embedder", None)
    if is_moss and train_text_embedder is not None:
        network_args = _remove_key_value_args(list(source.get("network_args") or []),
                                              {"train_llm_adapter", "train_text_embedder"})
        # Omit the disabled default after removing both aliases so stale custom
        # arguments cannot override the switch. LoHa/LoKr still require the alias.
        if train_text_embedder is True:
            argument = ("train_text_embedder" if source.get("network_module") == "networks.lora_generic"
                        else "train_llm_adapter")
            _set_key_value_arg(network_args, argument, True)
        source["network_args"] = network_args
    merged_network_args: list[str] = []
    if isinstance(source.get("network_args"), list):
        merged_network_args.extend(source["network_args"])

    normalized_network_args = _normalize_network_args(merged_network_args)
    # LoRA+ ratios are product-managed fields. Always remove advanced/raw copies first,
    # then add back only the values controlled by the enabled UI switch below.
    normalized_network_args = _remove_key_value_args(
        normalized_network_args, LORAPLUS_RATIO_KEYS
    )
    if normalized_network_args:
        source["network_args"] = normalized_network_args
    elif "network_args" in source:
        source.pop("network_args", None)

    # ── 2.5. LoRA+ UI 字段 → sd-scripts 原生 network_args ──────
    # enable_loraplus 仅是产品开关，不传给 sd-scripts。真正训练参数严格使用
    # loraplus_lr_ratio / loraplus_unet_lr_ratio /
    # loraplus_text_encoder_lr_ratio，并只对已实现 LoRA+ 的模块启用
    # （lycoris.kohya 仅 algo=lora 命中上游 "lora_up" 分组，见 loraplus_applies）。
    loraplus_enabled = source.pop("enable_loraplus", False) is True
    if loraplus_enabled and loraplus_applies(
        source.get("network_module"), source.get("lycoris_algo")
    ):
        network_args = list(source.get("network_args") or [])
        for arg_key in LORAPLUS_RATIO_KEYS:
            value = source.pop(arg_key, None)
            if not _is_empty_value(value):
                _set_key_value_arg(network_args, arg_key, value)
        normalized_network_args = _normalize_network_args(network_args)
        if normalized_network_args:
            source["network_args"] = normalized_network_args
    else:
        for arg_key in LORAPLUS_RATIO_KEYS:
            source.pop(arg_key, None)

    # ── 2.55. MLP / FFN 层 UI 开关（默认开启）→ exclude_patterns ──
    # train_mlp 仅是产品开关，不传给 sd-scripts。关闭时按架构把主干 Block 的 MLP/FFN
    # 排除正则并入 network_args（不影响 AdaLN 调制层、LLM Adapter 或文本编码器）。
    # lycoris.kohya 在下方 4.5 节走动态 preset 的 exclude_name。
    train_mlp = source.pop("train_mlp", True) is not False
    if not train_mlp and source.get("network_module") in MLP_EXCLUDE_MODULES:
        mlp_pattern = MLP_EXCLUDE_PATTERNS.get(str(source.get("model_train_type") or ""))
        if mlp_pattern:
            remaining, patterns = _extract_keyed_patterns(
                list(source.get("network_args") or []), "exclude_patterns", [mlp_pattern]
            )
            source["network_args"] = [*remaining, f"exclude_patterns={patterns!r}"]

    # ── 2.6. AdaLN 调制层 UI 开关 → include_patterns ─────────────
    # train_adaln 仅是产品开关，不传给 sd-scripts。开启时把三条调制分支的 include
    # 正则并入 network_args（豁免上游默认排除）；模块不在支持集合内（或 SDXL 配置
    # 残留了该字段）时只剥离不注入——对无 adaln_modulation 模块的架构正则本也不命中。
    train_adaln = source.pop("train_adaln", False) is True
    if train_adaln and not is_moss and source.get("network_module") in ADALN_INCLUDE_MODULES:
        remaining, patterns = _extract_keyed_patterns(
            list(source.get("network_args") or []), "include_patterns", [ADALN_INCLUDE_PATTERN]
        )
        source["network_args"] = [*remaining, f"include_patterns={patterns!r}"]

    # ── 3. 原生模块字段 → network_args（按各模块实际支持的参数透传）──
    # sd-scripts 各 create_network 的真实消费面（已逐行核对）：
    #   - networks.lora：conv_dim/conv_alpha（LoCon：3x3 Conv2d 专属 rank，lora.py:435/939-957）、
    #     rank_dropout/module_dropout（lora.py:469-474）。不读 use_tucker/factor。
    #   - networks.lora_anima：rank_dropout/module_dropout 与 train_llm_adapter。
    #     不读 conv_dim/conv_alpha（create_modules 无 conv_lora_dim 分支，Linear 与 Conv2d 共用 lora_dim）。
    #   - networks.loha / networks.lokr：全支持（含 use_tucker；lokr 额外 factor）。
    # train_llm_adapter 表单字段仅用于 Anima；MOSS 使用上方独立的 train_text_embedder 映射。
    if source.get("network_module") in NATIVE_NETWORK_ARG_MAP:
        network_args = list(source.get("network_args") or [])
        excluded = {"train_llm_adapter"} if source.get("model_train_type") != "anima-lora" else set()
        _merge_network_fields(source, network_args, NATIVE_NETWORK_ARG_MAP[source["network_module"]], excluded)
        if network_args:
            source["network_args"] = network_args

    # ── 4.5. lycoris.kohya 字段 → network_args（通用 + kohya特有 + kohya专有）───
    # 按 algo 过滤：避免传无效参数给忽略它的模块（与 field_registry show_if/show_if_any 对齐）。
    if source.get("network_module") == "lycoris.kohya":
        algo = (source.get("lycoris_algo") or "lora").lower()
        dora_enabled = source.get("dora_wd") is True
        network_args = list(source.get("network_args") or [])
        scope_excludes: list[str] | None = None
        scope_preset_name: str | None = None
        # Anima 范围细化：
        # - sd_default（仅 attn-mlp 预设）对齐 sd-scripts 原生默认，排除 _modulation/_embedder/final_layer；
        # - add_adaln 豁免 AdaLN 调制分支（等价主界面 train_adaln 开关的 include 语义）；
        # - train_mlp=False 排除主干 DiT Block 的 MLP，适用于全部 Anima 内置预设。
        sd_default = source.pop("lycoris_anima_sd_default", False) is True
        add_adaln = source.pop("lycoris_anima_train_adaln", False) is True
        if source.get("model_train_type") == "anima-lora":
            custom_presets = [
                item.partition("=")[2].strip()
                for item in network_args
                if isinstance(item, str) and item.partition("=")[0].strip() == "preset"
            ]
            effective_preset = str(
                source.get("lycoris_preset")
                or (custom_presets[-1] if custom_presets else "full")
            )
            excludes: list[str] = []
            if sd_default and effective_preset == "attn-mlp":
                excludes.extend(
                    LYCORIS_ANIMA_BASE_EXCLUDES if add_adaln else LYCORIS_ANIMA_DEFAULT_EXCLUDES
                )
            if not train_mlp and effective_preset in LYCORIS_ANIMA_MLP_PRESETS:
                excludes.append(LYCORIS_ANIMA_MLP_EXCLUDE)
            if excludes:
                scope_preset_name = effective_preset
                # 上游只从预设文件读 exclude_name，先与用户手写规则合并，再随预设落盘。
                network_args, scope_excludes = _extract_keyed_patterns(network_args, "exclude_name", excludes)
        excluded = set()
        if algo != "lokr":
            excluded.update({"lokr_factor", "unbalanced_factorization", "decompose_both", "full_matrix"})
        if algo not in {"lora", "loha", "lokr"}:
            excluded.update({"use_tucker", "use_scalar", "rs_lora", "dora_wd", "wd_on_output"})
        if not dora_enabled:
            excluded.add("wd_on_output")
        if source.get("model_train_type") != "anima-lora":
            excluded.add("train_llm_adapter")
        for arg_map in (LYCORIS_KOHYA_SPECIFIC_ARG_MAP, LYCORIS_COMMON_ARG_MAP, LYCORIS_KOHYA_ONLY_ARG_MAP):
            _merge_network_fields(source, network_args, arg_map, excluded)
        if scope_excludes:
            _set_key_value_arg(
                network_args, "preset",
                _write_lycoris_scope_preset_file(scope_preset_name, scope_excludes),
            )
        # LyCORIS forwards decompose_both without parsing strings: "false" is truthy.
        # Omit the disabled argument to use its False default, for training and preview.
        network_args = [item for item in _normalize_network_args(network_args)
                        if item.lower() != "decompose_both=false"]
        if network_args:
            source["network_args"] = network_args
        else:
            source.pop("network_args", None)

    validate_network_preset(source)

    # ── 5.5. 互斥字段校验 ────────────────────────────────
    # network_train_unet_only 和 network_train_text_encoder_only 互斥
    unet_only = source.get("network_train_unet_only")
    te_only = source.get("network_train_text_encoder_only")
    effective_unet_only, effective_te_only = effective_training_scope(source)
    if unet_only and te_only:
        warnings.append(
            "[Conflict] network_train_unet_only and network_train_text_encoder_only "
            "are both true; forcing text_encoder_only=false / 两者同时为 true，"
            "自动关闭 text_encoder_only"
        )
    if effective_unet_only != bool(unet_only):
        source["network_train_unet_only"] = effective_unet_only
    if effective_te_only != bool(te_only):
        source["network_train_text_encoder_only"] = effective_te_only
    cache_forced_scope = bool(te_only and not unet_only and effective_unet_only)
    unet_only, te_only = effective_unet_only, effective_te_only

    # 学习率 ↔ 训练开关联动兜底（与前端 training-core.js setField 同步）：
    # sd-scripts 取值链：unet_lr/text_encoder_lr 非空时覆盖 learning_rate，为空则回退 learning_rate。
    # 被开关排除的训练目标，其分量学习率应清空（不写 TOML），避免残留值误导用户以为生效，
    # 也让 learning_rate 作为唯一总学习率正确生效。
    if unet_only and not _is_empty_value(source.get("text_encoder_lr")):
        source["text_encoder_lr"] = ""
    if te_only and not _is_empty_value(source.get("unet_lr")):
        source["unet_lr"] = ""

    # ── 5.6. 通用优化器契约：参数合并 + 调度/裁剪规范化 ────────
    normalize_optimizer_config(source, warnings, gpu_ids)

    # ── 5.7. torch.compile 兼容性校验 ────────────────────
    # 注：Windows + inductor 的稳定性警告放在 5.11 之后，避免在 torch_compile
    # 即将被 compile 互斥规则关闭时误报警告。
    if source.get("torch_compile"):
        # torch.compile 与 blocks_to_swap 不兼容
        blocks = source.get("blocks_to_swap", 0) or 0
        if blocks > 0:
            source["torch_compile"] = False
            warnings.append(
                "[Conflict] torch_compile is incompatible with blocks_to_swap; "
                "disabling torch_compile / torch_compile 与 blocks_to_swap 不兼容，已自动关闭 torch_compile"
            )

    # ── 5.8. cache_text_encoder_outputs 与 text_encoder_only 互斥 ──
    if cache_forced_scope:
        warnings.append(
            "[Conflict] Text Encoder caching and network_train_text_encoder_only "
            "are incompatible; forcing unet_only=True, text_encoder_only=False / "
            "缓存文本编码器输出与仅训练文本编码器不兼容，已自动切换为仅训练主干"
        )

    # ── 5.9. attn_mode=xformers 需要 split_attn ──
    if source.get("attn_mode") == "xformers" and not source.get("split_attn"):
        source["split_attn"] = True
        warnings.append(
            "[Auto] attn_mode=xformers requires split_attn; "
            "enabling split_attn automatically / "
            "xformers 注意力模式需要 split_attn，已自动开启"
        )

    # ── 5.10. Anima per-block compile (compile_*) 校验 ──
    # compile 与通用 torch_compile 互斥（anima_train_network.py 注释明确两者不可并用）
    if source.get("compile") and source.get("torch_compile"):
        source["torch_compile"] = False
        warnings.append(
            "[Conflict] compile (per-block) and torch_compile (accelerate) "
            "cannot be used together; disabling torch_compile / "
            "compile（块级编译）与 torch_compile（accelerate 版）不可同时使用，已关闭 torch_compile"
        )
    # Anima/MOSS 的块级 compile 支持换块（上游将换块 Linear 留在 eager）。
    # 只有 fullgraph 与换块互斥，已由入口处的依赖校验拦截。
    # compile_fullgraph 与 split_attn 不兼容（anima_train_network.py assert）
    # 注意：split_attn 可能被 5.9 的 attn_mode==xformers 自动开启，故此处仍需兜底。
    if source.get("compile_fullgraph") and source.get("split_attn"):
        source["compile_fullgraph"] = False
        warnings.append(
            "[Conflict] compile_fullgraph is incompatible with split_attn; "
            "disabling compile_fullgraph / "
            "compile_fullgraph 与 split_attn 不可同时使用，已关闭 compile_fullgraph"
        )

    # ── 5.12. adaptive_noise_scale 依赖 noise_offset ──
    # sd-scripts verify_training_args: adaptive_noise_scale requires noise_offset
    if source.get("adaptive_noise_scale") is not None and not source.get("noise_offset"):
        source["adaptive_noise_scale"] = None
        warnings.append(
            "[Conflict] adaptive_noise_scale requires noise_offset; "
            "disabling adaptive_noise_scale / "
            "adaptive_noise_scale 需配合 noise_offset 使用，已关闭 adaptive_noise_scale"
        )

    # ── 5.13. torch.compile Windows + inductor 稳定性警告 ──
    # 放在所有 torch_compile/compile 互斥处理之后，仅当 torch_compile 仍启用时报警。
    if source.get("torch_compile"):
        dynamo_backend = source.get("dynamo_backend", "inductor")
        if sys.platform == "win32" and dynamo_backend == "inductor":
            warnings.append(
                "[Warning] inductor backend may be unstable on Windows; "
                "consider switching to eager / Windows 上 inductor 后端可能不稳定，建议切换为 eager"
            )

    # MOSS 已在专属校验前过滤；其他训练类型保留归一化后的过滤时机。
    if not is_moss:
        _filter_model_fields(source)

    # Filter after optimizer normalization, which may force a constant scheduler.
    scheduler = source.get("lr_scheduler", "constant")
    for key, schedulers in {
        "lr_scheduler_timescale": {"inverse_sqrt"},
        "lr_scheduler_min_lr_ratio": {"cosine_with_min_lr", "warmup_stable_decay"},
        "lr_decay_steps": {"warmup_stable_decay"},
    }.items():
        if scheduler not in schedulers:
            source.pop(key, None)
    if scheduler == "cosine_with_min_lr" and _is_empty_value(source.get("lr_scheduler_min_lr_ratio")):
        source["lr_scheduler_min_lr_ratio"] = 0
    normalize_scheduler_config(source)

    # Older forms omitted the UI default, but upstream defaults to SNR, which
    # flow-matching schedulers do not support. Preserve explicit user choices.
    if source.get("loss_type") in ("huber", "smooth_l1") and _is_empty_value(source.get("huber_schedule")):
        source["huber_schedule"] = next(field["default"] for field in FIELDS if field["key"] == "huber_schedule")

    # ── 6. 主循环：白名单过滤 ─────────────────────────────
    # sd-scripts 内部字段，适配层透传不走警告
    _INTERNAL_PASSTHROUGH = {"network_args", "optimizer_args", "lr_scheduler_args"}
    for key, value in source.items():
        if is_moss and key == "sample_uncond_skip_layers" and value == "":
            adapted[key] = ""
            continue
        # 跳过纯 UI 字段、合并字段、及已处理的 LyCORIS 字段
        if key in UI_ONLY_FIELDS or key in MERGED_FIELDS or key in LYCORIS_KOHYA_UI_FIELDS:
            continue
        # 跳过空值
        if _is_empty_value(value):
            continue
        # 内部透传字段，直接放行
        if key in _INTERNAL_PASSTHROUGH:
            if isinstance(value, str):
                value = _normalize_path(value)
            adapted[key] = value
            continue
        # 白名单放行
        if key in SUPPORTED_FIELDS:
            if key == "attn_mode" and value in ("", None):
                continue
            if key == "vram_limit_fraction" and not isinstance(value, bool):
                try:
                    adapted[key] = float(value)
                    continue
                except (TypeError, ValueError):
                    pass
            # base_weights / base_weights_multiplier：sd-scripts argparse nargs="*"，期望 list。
            # 前端传逗号分隔字符串，这里转成 list（weights→str list，multiplier→float list）。
            if key in ("base_weights", "base_weights_multiplier") and isinstance(value, str):
                parts = [p.strip() for p in value.split(",") if p.strip()]
                if not parts:
                    continue
                if key == "base_weights_multiplier":
                    try:
                        value = [float(p) for p in parts]
                    except ValueError:
                        warnings.append(
                            f"[Invalid] base_weights_multiplier contains non-numeric value: {value} / "
                            f"base_weights_multiplier 含非数字值: {value}"
                        )
                        continue
                else:
                    value = [normalize_training_path(p, posix=True) for p in parts]
                adapted[key] = value
                continue
            if key == "base_weights" and isinstance(value, list):
                value = [
                    normalize_training_path(p, posix=True) if isinstance(p, str) else p
                    for p in value
                ]
                adapted[key] = value
                continue
            if isinstance(value, str):
                value = (
                    normalize_training_path(value, posix=True)
                    if key in TRAINING_PATH_FIELDS
                    else _normalize_path(value)
                )
            adapted[key] = value
            continue
        # 未知 Anima 前缀字段
        if any(key.startswith(prefix) for prefix in ANIMA_KNOWN_PREFIX):
            warnings.append(f"[Anima field ignored / Anima 字段已忽略] {key}")
            continue
        # 未知字段：警告但透传
        warnings.append(f"[Unknown field passed through / 未知字段已透传] {key}")
        if isinstance(value, str):
            value = (
                normalize_training_path(value, posix=True)
                if key in TRAINING_PATH_FIELDS
                else _normalize_path(value)
            )
        adapted[key] = value

    return adapted, warnings
