"""Krea 2 schema and contracts for the built-in ameCORE runtime."""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any

from backend.constants import DEFAULT_ANIMA_VAE, DEFAULT_KREA2_DIT, DEFAULT_KREA2_TEXT_ENCODER
from backend.training.config.checkpoint_files import has_comfy_quant, numbered_shards, tensor_names
from backend.training.config.optimizer_contracts import BASE_LEARNING_RATE, LORA_MUON_OPTIMIZER_TYPE

PROFILE_ID = "krea2-lora"
GROUP = "krea2"
NATIVE_NETWORK_MODULE = "amecore.lora_krea2"
LYCORIS_NETWORK_MODULE = "lycoris.kohya"
NETWORK_MODULES = (NATIVE_NETWORK_MODULE, LYCORIS_NETWORK_MODULE)
TARGET_MODES = ("all", "blocks", "attention", "custom")

_BLOCK_PROJECTIONS = (
    "attn.wq",
    "attn.wk",
    "attn.wv",
    "attn.wo",
    "attn.gate",
    "mlp.gate",
    "mlp.up",
    "mlp.down",
)
_EXTRA_LINEAR_NAMES = (
    "first",
    "last.linear",
    "tmlp.0",
    "tmlp.2",
    "txtmlp.1",
    "txtmlp.3",
    "tproj.1",
    "txtfusion.projector",
)

# Reuse Anima and MOSS-Image controls directly; keep Krea 2 additions minimal.
SHARED_FIELDS = {
    "text_encoder",
    "tokenizer_cache_dir",
    "gradient_checkpointing_skip_blocks",
    "timestep_sampling",
    "sigmoid_scale",
    "discrete_flow_shift",
    "weighting_scheme",
    "logit_mean",
    "logit_std",
    "timestep_cutoff",
    "timestep_uniform_ratio",
    "mode_scale",
    "subset_timestep_offsets",
    "min_timestep",
    "max_timestep",
    "attn_mode",
    "split_attn",
    "cuda_allow_tf32",
    "cuda_cudnn_benchmark",
    "qwen_image_vae_2d",
    "vae_chunk_size",
    "vae_disable_cache",
    "text_encoder_batch_size",
    "convrot_int8",
    "convrot_int8_bwd",
    "blocks_to_swap",
    "block_swap_h2d_only",
    "block_swap_ring_size",
    "use_pinned_memory_for_block_swap",
    "cpu_offload_checkpointing",
    "unsloth_offload_checkpointing",
    "compile",
    "compile_backend",
    "compile_mode",
    "compile_dynamic",
    "compile_fullgraph",
    "compile_cache_size_limit",
    "enable_multiline_caption",
    "multiline_caption_separator",
    "preview_sampler",
    "preview_scheduler",
    "preview_loras",
    "reserved_prompts",
    "sample_flow_shift",
}

DEFAULTS = {
    "pretrained_model_name_or_path": DEFAULT_KREA2_DIT,
    "vae": DEFAULT_ANIMA_VAE,
    "text_encoder": DEFAULT_KREA2_TEXT_ENCODER,
    "network_module": NATIVE_NETWORK_MODULE,
    "network_dim": 32,
    "network_alpha": 32,
    "gradient_checkpointing": True,
    "learning_rate": BASE_LEARNING_RATE,
    "max_data_loader_n_workers": 2,
    "bucket_reso_steps": 16,
    "timestep_sampling": "krea2_shift",
    "weighting_scheme": "uniform",
    "lr_scheduler": "constant",
    "sample_width": 1024,
    "sample_height": 1024,
    "sample_steps": 28,
    "sample_cfg": 4.5,
    "sample_flow_shift": "",
    "enable_multiline_caption": True,
}


def _add_group(item: dict[str, Any], group: str) -> None:
    current = item.get("group")
    if current in (None, "all"):
        return
    if isinstance(current, list):
        if group not in current:
            current.append(group)
    elif current != group:
        item["group"] = [current, group]


def _set_profile_hint(field: dict[str, Any], hint_key: str) -> None:
    hint_map = field.setdefault("hint_key_by", {"key": "model_train_type", "values": {}})
    if hint_map.get("key") == "model_train_type":
        hint_map.setdefault("values", {})[PROFILE_ID] = hint_key


def krea2_linear_target_names(num_layers: int = 28) -> tuple[str, ...]:
    """Pure-Python list of Krea 2 SingleStreamDiT Linear names (264 layers)."""
    return tuple(
        [f"blocks.{i}.{suffix}" for i in range(num_layers) for suffix in _BLOCK_PROJECTIONS]
        + [
            f"txtfusion.{group}.{i}.{suffix}"
            for group in ("layerwise_blocks", "refiner_blocks")
            for i in range(2)
            for suffix in _BLOCK_PROJECTIONS
        ]
        + list(_EXTRA_LINEAR_NAMES)
    )


def _regex_lines(value: Any) -> list[str]:
    if value is None:
        return []
    items = [str(item).strip() for item in value] if isinstance(value, (list, tuple)) else [
        line.strip() for line in str(value).splitlines()
    ]
    return [item for item in items if item]


def selected_krea2_targets(config: dict[str, Any]) -> tuple[str, ...]:
    """Pure-Python equivalent of Krea2ModelPlugin target resolution for preflight."""
    mode = str(config.get("krea_target_mode") or "all").strip().lower()
    names = krea2_linear_target_names()
    if mode == "all":
        return names
    if mode == "blocks":
        return tuple(name for name in names if name.startswith("blocks."))
    if mode == "attention":
        return tuple(name for name in names if name.startswith("blocks.") and ".attn." in name)
    if mode == "custom":
        include = [re.compile(pat) for pat in (_regex_lines(config.get("krea_target_include")) or [".*"])]
        exclude = [re.compile(pat) for pat in _regex_lines(config.get("krea_target_exclude"))]
        return tuple(
            name
            for name in names
            if any(p.fullmatch(name) for p in include) and not any(p.fullmatch(name) for p in exclude)
        )
    raise ValueError(f"krea_target_mode: unsupported value {mode!r} / 不支持的目标层选项")


def extend_fields(fields: list[dict[str, Any]]) -> None:
    """Attach Krea 2 to the unified main form without adding a parallel field list."""
    by_key = {field["key"]: field for field in fields}

    for key in SHARED_FIELDS:
        _add_group(by_key[key], GROUP)
    for key, value in DEFAULTS.items():
        by_key[key].setdefault("default_by_group", {})[GROUP] = value

    # Base desc_key lets frontend resolve _moss / _krea2 labels per profile without breaking MOSS.
    by_key["text_encoder"]["desc_key"] = "field.text_encoder"
    by_key["tokenizer_cache_dir"]["desc_key"] = "field.tokenizer_cache_dir"
    _set_profile_hint(by_key["pretrained_model_name_or_path"], "field.pretrained_model_name_or_path_krea2Hint")
    _set_profile_hint(by_key["text_encoder"], "field.text_encoder_krea2Hint")
    _set_profile_hint(by_key["tokenizer_cache_dir"], "field.tokenizer_cache_dir_krea2Hint")
    _set_profile_hint(by_key["text_encoder_batch_size"], "field.text_encoder_batch_size_krea2Hint")
    _set_profile_hint(by_key["sample_flow_shift"], "field.sample_flow_shift_krea2Hint")
    _set_profile_hint(by_key["preview_loras"], "field.preview_loras_krea2Hint")

    by_key["bucket_reso_steps"].setdefault("constraints_by_group", {})[GROUP] = {"min": 16, "step": 16}
    by_key["blocks_to_swap"].setdefault("constraints_by_group", {})[GROUP] = {"max": 26}
    by_key["gradient_checkpointing_skip_blocks"].setdefault("constraints_by_group", {})[GROUP] = {"max": 28}
    by_key["max_grad_norm"].setdefault("default_rules", []).append({
        "when": [{"key": "optimizer_type", "eq": LORA_MUON_OPTIMIZER_TYPE}, {"key": "model_train_type", "eq": PROFILE_ID}],
        "value": 0,
    })
    if GROUP not in by_key["vae"]["requiredGroups"]:
        by_key["vae"]["requiredGroups"].append(GROUP)

    # Lock frozen Qwen3-VL text encoder (same pattern as MOSS-Image).
    for key in ("network_train_unet_only", "network_train_text_encoder_only"):
        by_key[key].setdefault("locks", []).append({
            "when": {"key": "model_train_type", "eq": PROFILE_ID},
            "reason_key": "field.kreaTextEncoderFrozen",
        })
    by_key["text_encoder_lr"]["locks"].insert(0, {
        "when": {"key": "model_train_type", "eq": PROFILE_ID},
        "value": "",
        "reason_key": "field.kreaTextEncoderFrozen",
    })
    _set_profile_hint(by_key["network_train_unet_only"], "field.kreaTextEncoderFrozen")
    for conditions in by_key["loraplus_text_encoder_lr_ratio"]["show_if_any"]:
        conditions.append({"key": "model_train_type", "neq": PROFILE_ID})

    # Network modules: native ameCORE LoRA + LyCORIS; Krea 2 controls LyCORIS targets via krea_target_mode.
    by_key["network_module"]["options"].insert(2, {
        "v": NATIVE_NETWORK_MODULE,
        "l": NATIVE_NETWORK_MODULE,
        "dk": "opt.network_module_amecore_lora",
        "group": GROUP,
    })
    for option in by_key["network_module"]["options"]:
        if option["v"] == LYCORIS_NETWORK_MODULE:
            _add_group(option, GROUP)
    by_key["lycoris_preset"]["group"] = ["anima", "sdxl"]
    for key in ("rank_dropout", "module_dropout"):
        if NATIVE_NETWORK_MODULE not in by_key[key]["show_if"]["_or"]:
            by_key[key]["show_if"]["_or"].append(NATIVE_NETWORK_MODULE)
    by_key["loraplus_lr_ratio"]["hint_key_by"]["values"][NATIVE_NETWORK_MODULE] = (
        "field.loraplus_lr_ratioHint_standard_lora"
    )

    # Timestep sampling additions for Krea 2.
    by_key["timestep_sampling"]["options"].extend([
        {"v": "krea2_shift", "l": "krea2_shift", "dk": "opt.timestep_sampling_krea2_shift", "group": GROUP},
        {"v": "logsnr", "l": "logsnr", "dk": "opt.timestep_sampling_logsnr", "group": GROUP},
    ])
    by_key["sigmoid_scale"]["show_if"]["_or"].append("krea2_shift")
    for key in ("logit_mean", "logit_std"):
        by_key[key]["show_if_any"].append([{"key": "timestep_sampling", "eq": "logsnr"}])
    for key in ("min_timestep", "max_timestep"):
        by_key[key]["doc_anchor_by_profile"] = {"sdxl-lora": "sdxl-range", "krea2-lora": "krea-range"}

    # Quantization mutual exclusion and LyCORIS guards use readonly locks so shared
    # fields do not introduce profile-local value-rule dependencies or cycles.
    by_key["convrot_int8"].setdefault("locks", []).append({
        "when": [{"key": "model_train_type", "eq": PROFILE_ID}, {"key": "fp8_scaled", "eq": True}],
        "reason_key": "field.kreaQuantMutuallyExclusive",
    })
    for quant_key in ("fp8_scaled", "convrot_int8"):
        by_key["bypass_mode"].setdefault("locks", []).append({
            "when": [
                {"key": "model_train_type", "eq": PROFILE_ID},
                {"key": "network_module", "eq": LYCORIS_NETWORK_MODULE},
                {"key": quant_key, "eq": True},
            ],
            "reason_key": "field.kreaQuantLycorisLocked",
        })
        by_key["dora_wd"].setdefault("locks", []).append({
            "when": [{"key": "model_train_type", "eq": PROFILE_ID}, {"key": quant_key, "eq": True}],
            "reason_key": "field.kreaQuantLycorisLocked",
        })

    # Phase 1 additions: only 3 controls (+ custom regex inputs when custom mode is chosen).
    additions = [
        ("network_module", {
            "key": "krea_target_mode",
            "type": "select",
            "default": "all",
            "section": "network",
            "nested": False,
            "desc_key": "field.krea_target_mode",
            "hint_key": "field.krea_target_modeHint",
            "doc_slug": "network-parameters",
            "doc_anchor": "krea-targets",
            "options": [{"v": mode, "l": mode, "dk": f"opt.krea_target_{mode}"} for mode in TARGET_MODES],
        }),
        ("krea_target_mode", {
            "key": "krea_target_include",
            "type": "textarea",
            "default": ".*",
            "section": "network",
            "desc_key": "field.krea_target_include",
            "hint_key": "field.krea_target_includeHint",
            "show_if": {"key": "krea_target_mode", "eq": "custom"},
        }),
        ("krea_target_include", {
            "key": "krea_target_exclude",
            "type": "textarea",
            "default": "",
            "section": "network",
            "desc_key": "field.krea_target_exclude",
            "hint_key": "field.krea_target_excludeHint",
            "show_if": {"key": "krea_target_mode", "eq": "custom"},
        }),
        ("max_timestep", {
            "key": "preserve_distribution_shape",
            "type": "toggle",
            "default": False,
            "omit_default": True,
            "section": "training",
            "nested": False,
            "desc_key": "field.preserve_distribution_shape",
            "hint_key": "field.preserve_distribution_shapeHint",
            "doc_slug": "timesteps",
            "doc_anchor": "krea-range",
            "show_if_any": [
                [{"key": "min_timestep", "neq": ""}],
                [{"key": "max_timestep", "neq": ""}],
            ],
        }),
        ("convrot_int8", {
            "key": "fp8_scaled",
            "type": "toggle",
            "default": False,
            "section": "performance",
            "desc_key": "field.fp8_scaled",
            "hint_key": "field.fp8_scaledHint",
            "locks": [{
                "when": {"key": "convrot_int8", "eq": True},
                "reason_key": "field.kreaQuantMutuallyExclusive",
            }],
        }),
    ]
    for after, field in additions:
        field.setdefault("target", "toml")
        field["group"] = GROUP
        index = next(i for i, existing in enumerate(fields) if existing["key"] == after)
        fields.insert(index + 1, field)


def _has_base_weights(config: dict[str, Any]) -> bool:
    weights = config.get("base_weights") or []
    if isinstance(weights, str):
        weights = weights.split(",")
    return any(str(weight).strip() for weight in weights)


def _has_dora_wd(config: dict[str, Any]) -> bool:
    if config.get("network_module") != LYCORIS_NETWORK_MODULE:
        return False
    from backend.training.config.adapter import (
        _merge_custom_args,
        _merge_network_fields,
        _normalize_network_args,
    )

    probe = dict(config)
    _merge_custom_args(probe, "network_args_custom", "network_args")
    net_args = _normalize_network_args(probe.get("network_args"))
    _merge_network_fields(probe, net_args, {"dora_wd": "dora_wd"})
    effective = dict(item.split("=", 1) for item in _normalize_network_args(net_args))
    return "dora_wd" in effective and effective["dora_wd"].strip().lower() != "false"


def _validate_quantized_options(config: dict[str, Any], *, dit_prequantized: bool = False) -> list[str]:
    errors: list[str] = []
    convrot = bool(config.get("convrot_int8"))
    fp8 = bool(config.get("fp8_scaled"))
    if convrot and fp8:
        errors.append(
            "fp8_scaled / convrot_int8: mutually exclusive / "
            "Scaled FP8 与 ConvRot INT8 互斥，请仅启用一种量化方式"
        )
    if config.get("fp8_base") and not fp8:
        errors.append(
            "fp8_base: Krea 2 requires fp8_scaled instead of plain fp8_base / "
            "Krea 2 请启用 fp8_scaled，不支持普通 fp8_base"
        )
    if dit_prequantized and fp8:
        errors.append(
            "fp8_scaled: cannot be combined with a pre-quantized ConvRot INT8 checkpoint / "
            "预量化 ConvRot INT8 底模不能与 Scaled FP8 同时开启"
        )
    if _has_base_weights(config) and (dit_prequantized or convrot or fp8):
        errors.append(
            "base_weights: cannot be merged into quantized (ConvRot INT8 / Scaled FP8) checkpoints / "
            "预合并 LoRA 不支持量化底模（ConvRot INT8 / Scaled FP8），请使用未量化权重并关闭量化开关"
        )
    if _has_dora_wd(config) and (dit_prequantized or convrot or fp8):
        errors.append(
            "dora_wd: disable base quantization (ConvRot INT8 / Scaled FP8) to use DoRA / "
            "开启基座量化（ConvRot INT8 / Scaled FP8）时不能使用 DoRA"
        )
    return errors


def validate_config(config: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if config.get("network_module") not in NETWORK_MODULES:
        errors.append(
            "Krea 2: only amecore.lora_krea2 and lycoris.kohya are supported / "
            "Krea 2 仅支持原生 LoRA（amecore.lora_krea2）与 LyCORIS（lycoris.kohya）"
        )
    if config.get("network_train_text_encoder_only") is True or config.get("network_train_unet_only") is False:
        errors.append(
            "network_train_unet_only: Krea 2 keeps Qwen3-VL text encoder frozen / "
            "Krea 2 固定冻结 Qwen3-VL 文本编码器，仅训练 DiT 适配器"
        )

    mode = str(config.get("krea_target_mode") or "all").strip().lower()
    if mode not in TARGET_MODES:
        errors.append("krea_target_mode: unsupported value / 不支持的目标层选项")
    else:
        try:
            if not selected_krea2_targets(config):
                errors.append(
                    "krea_target_include: no Krea 2 Linear layers matched / "
                    "自定义目标层正则未匹配到任何 Krea 2 Linear 层"
                )
        except (re.error, TypeError) as exc:
            errors.append(f"krea_target_include/exclude: invalid regex / 正则无效: {exc}")

    cache = config.get("cache_text_encoder_outputs") is True or config.get("cache_text_encoder_outputs_to_disk") is True
    if cache and config.get("token_warmup_step"):
        errors.append("Krea 2: token warmup requires disabling Text Encoder caching / Token 预热需要关闭文本缓存")
    if config.get("enable_multiline_caption") and not str(config.get("multiline_caption_separator", "---===---")).strip():
        errors.append("multiline_caption_separator: cannot be empty / 多行描述分隔符不能为空")
    if config.get("compile") and config.get("torch_compile"):
        errors.append("Krea 2: compile and torch_compile are mutually exclusive / 两种编译模式不可同时启用")
    if config.get("compile") and config.get("compile_fullgraph") and (
        config.get("split_attn") or config.get("attn_mode") == "xformers"
    ):
        errors.append("Krea 2: compile_fullgraph cannot be combined with split_attn / 完整图编译与分割注意力不兼容")

    errors.extend(_validate_quantized_options(config))

    for key, upper in (("rank_dropout", 0.99), ("module_dropout", 1.0)):
        value = config.get(key)
        if value in (None, ""):
            continue
        try:
            number = float(value)
            valid = not isinstance(value, bool) and math.isfinite(number) and 0.0 <= number <= upper
        except (TypeError, ValueError):
            valid = False
        if not valid:
            errors.append(f"{key}: must be between 0 and {upper:g} / 取值必须在 0 到 {upper:g} 之间")

    for key in ("sample_width", "sample_height"):
        value = config.get(key)
        if value in (None, ""):
            continue
        try:
            number = float(value)
            valid = not isinstance(value, bool) and math.isfinite(number) and number > 0 and number % 16 == 0
        except (TypeError, ValueError):
            valid = False
        if not valid:
            errors.append(f"{key}: Krea 2 requires positive multiples of 16 / Krea 2 采样尺寸必须为 16 的正整数倍")
    return errors


def _checkpoint_is_quantized(paths: list[Path]) -> bool:
    return any(has_comfy_quant(tensor_names(path)) for path in paths)


def validate_captions(config: dict[str, Any]) -> list[str]:
    from backend.training.config.moss_image import validate_captions as _validate_multiline_captions

    return _validate_multiline_captions(config)


def validate_model_files(config: dict[str, Any]) -> list[str]:
    """Check local safetensors files and pre-quantized DiT conflicts without importing torch."""
    from backend.training.config.storage_paths import resolve_training_path

    errors: list[str] = []
    model_paths: dict[str, list[Path]] = {}
    for key in ("pretrained_model_name_or_path", "text_encoder", "vae"):
        raw = str(config.get(key) or "").strip()
        path = resolve_training_path(raw) if raw else Path("")
        if not raw or not path.is_file() or path.suffix.lower() != ".safetensors":
            errors.append(f"{key}: select a local safetensors checkpoint / 请选择本地 safetensors 权重: {path}")
            continue
        match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.safetensors", path.name)
        if match:
            stem, first, total = match.groups()
            count = int(total)
            if int(first) != 1 or not 1 <= count <= 100:
                errors.append(f"{key}: select the first model shard / 请选择模型第一分片")
                continue
            model_paths[key] = list(numbered_shards(path, stem + "-", count))
            missing = [part.name for part in model_paths[key] if not part.is_file()]
            if missing:
                errors.append(f"{key}: missing model shards / 缺少模型分片: {', '.join(missing)}")
        else:
            model_paths[key] = [path]

    tokenizer = str(config.get("tokenizer_cache_dir") or "").strip()
    if tokenizer and not resolve_training_path(tokenizer).is_dir():
        errors.append("tokenizer_cache_dir: directory not found / 分词器目录不存在")

    if not errors and (
        _has_base_weights(config)
        or config.get("fp8_scaled")
        or _has_dora_wd(config)
    ):
        try:
            dit_prequantized = _checkpoint_is_quantized(model_paths["pretrained_model_name_or_path"])
            errors.extend(_validate_quantized_options(config, dit_prequantized=dit_prequantized))
        except Exception as exc:
            errors.append(f"Cannot inspect checkpoint quantization / 无法检查权重量化信息: {exc}")
    return errors
