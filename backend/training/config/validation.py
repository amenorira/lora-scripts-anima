"""训练配置契约校验。"""
from __future__ import annotations

import math
import re
from typing import Any

from backend.training.core_registry import PROFILES
from backend.training.fields.field_registry import (
    FIELDS,
    LORAPLUS_INCOMPATIBLE_OPTIMIZERS,
    LORAPLUS_RATIO_KEYS,
    loraplus_applies,
    field_applies_to_profile,
)
from backend.training.config.optimizer_contracts import (
    ADAFACTOR_OPTIMIZER_TYPE,
    AUTOMAGIC5_OPTIMIZER_TYPE,
    MUON_OPTIMIZER_TYPE,
    automagic5_uses_move_decay,
    collect_optimizer_args,
    is_empty_optimizer_value as _is_empty,
    normalize_lora_muon_form_fields,
    parse_optimizer_args,
    validate_automagic,
    validate_emosens,
    validate_optimizer_contract,
)
from backend.training.config.option_contracts import (
    parse_base_weights_multiplier,
    validate_lokr_factor,
)


from backend.training.config.scheduler_config import SCHEDULER_PARAMETER_MODES as _SCHEDULER_PARAMETER_MODES

_INVALID_OUTPUT_NAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def validate_output_name(value: Any) -> str | None:
    """Reject path separators, control characters, and '.' / '..' in output_name."""
    text = str(value or "").strip()
    if not text:
        return None
    if text in {".", ".."} or _INVALID_OUTPUT_NAME_RE.search(str(value)):
        return (
            "output_name: filenames cannot contain < > : \" / \\ | ? * or control characters, "
            "and cannot be . or .. / 文件名不能包含 < > : \" / \\ | ? * 或控制字符，也不能为 . 或 .."
        )
    return None


def _select_values(field: dict[str, Any], profile_id: str) -> set[Any]:
    options = list(field.get("options") or [])
    for option_group in field.get("groups") or []:
        options.extend(option_group.get("options") or [])
    return {
        option.get("v")
        for option in options
        if "v" in option and (profile_id not in PROFILES or field_applies_to_profile(option, profile_id))
    }


def _validate_resolution(value: Any, train_type: str) -> str | None:
    parts = re.split(r"\s*[,xX]\s*", str(value).strip())
    if len(parts) not in (1, 2) or any(not part.isdigit() for part in parts):
        return "resolution must be one or two positive integers, e.g. 1024,1024 / 分辨率格式应为正整数，如 1024,1024"
    dimensions = [int(part) for part in parts]
    step = 16 if train_type in ("anima-lora", "moss-image-lora") else 32
    if any(dimension <= 0 or dimension % step != 0 for dimension in dimensions):
        return f"resolution must use positive multiples of {step} / 分辨率必须为 {step} 的正整数倍"
    return None


def _validate_muon_network(config: dict[str, Any]) -> list[str]:
    if (config.get("optimizer_type") != MUON_OPTIMIZER_TYPE
            or config.get("network_module") != "lycoris.kohya"):
        return []

    # Use the adapter's normalization and precedence: raw args, custom lines,
    # then explicit UI values (including False). Do not import a training model.
    from backend.training.config.adapter import (
        _merge_custom_args, _merge_network_fields, _normalize_network_args,
    )

    source = dict(config)
    _merge_custom_args(source, "network_args_custom", "network_args")
    network_args = _normalize_network_args(source.get("network_args"))
    fields = {"train_norm": "train_norm"}
    if str(source.get("lycoris_algo") or "lora").lower() in {"lora", "loha", "lokr"}:
        fields["use_scalar"] = "use_scalar"
    _merge_network_fields(source, network_args, fields)
    effective_args = dict(item.split("=", 1) for item in _normalize_network_args(network_args))

    # LyCORIS str_bool treats every supplied value except "false" as enabled.
    return [
        f"Muon: {key} introduces non-2D parameters; disable it or choose another optimizer / "
        f"{key} 会引入非二维参数，请关闭该选项或更换优化器"
        for key in ("use_scalar", "train_norm")
        if key in effective_args and effective_args[key].lower() != "false"
    ]


def _validate_loraplus(
    config: dict[str, Any], parsed_optimizer_args: dict[str, Any]
) -> list[str]:
    if (
        config.get("enable_loraplus") is not True
        or not loraplus_applies(
            config.get("network_module"), config.get("lycoris_algo")
        )
    ):
        return []

    errors: list[str] = []
    ratio_keys = (
        tuple(k for k in LORAPLUS_RATIO_KEYS if k != "loraplus_text_encoder_lr_ratio")
        if config.get("model_train_type") == "moss-image-lora"
        else LORAPLUS_RATIO_KEYS
    )
    if all(_is_empty(config.get(key)) for key in ratio_keys):
        errors.append(
            "enable_loraplus: at least one LoRA+ ratio is required / "
            "启用 LoRA+ 后至少需要填写一个学习率倍率"
        )

    optimizer_type = str(config.get("optimizer_type", ""))
    if optimizer_type in LORAPLUS_INCOMPATIBLE_OPTIMIZERS:
        errors.append(
            f"enable_loraplus: {optimizer_type} is incompatible with LoRA+ because it "
            "cannot preserve distinct parameter-group learning rates / "
            f"{optimizer_type} 无法保留 LoRA+ 的分组学习率，不能与 LoRA+ 同时使用"
        )

    if optimizer_type == ADAFACTOR_OPTIMIZER_TYPE:
        relative_step = parsed_optimizer_args.get("relative_step", True)
        warmup_init = parsed_optimizer_args.get("warmup_init", False)
        if relative_step is not False or warmup_init is True:
            errors.append(
                "enable_loraplus: AdaFactor relative_step=True or warmup_init=True is "
                "incompatible with LoRA+; disable both to preserve parameter-group rates / "
                "AdaFactor 的 relative_step=True 或 warmup_init=True 会破坏 LoRA+ "
                "分组学习率；请同时关闭两者"
            )

    return errors


def validate_scheduler_step_budget(config: dict[str, Any], total_steps: int, gpu_processes: int = 1) -> list[str]:
    """Check WSD phase lengths after the dataset's training steps are known."""
    if config.get("lr_scheduler") != "warmup_stable_decay" or total_steps <= 0:
        return []
    # sd-scripts scales scheduler steps by the process count before resolving fractions.
    scheduler_steps = total_steps * max(1, gpu_processes)
    phase_steps = []
    for key in ("lr_warmup_steps", "lr_decay_steps"):
        try:
            value = float(config.get(key) or 0)
        except (TypeError, ValueError):
            return []  # Reported by the field validation before adapting the config.
        if not math.isfinite(value) or value < 0:
            return []
        phase_steps.append(int(value * scheduler_steps) if value < 1 else int(value))
    if sum(phase_steps) > scheduler_steps:
        return [
            "lr_decay_steps: warmup and decay must fit within total training steps / "
            "预热步数与末段衰减步数之和不能超过总训练步数"
        ]
    return []


def validate_training_config(config: dict[str, Any], gpu_ids: Any = None) -> list[str]:
    """根据字段注册表与跨字段契约返回所有配置错误。"""
    normalize_lora_muon_form_fields(config)
    errors: list[str] = []
    train_type = str(config.get("model_train_type", "sdxl-lora"))
    if train_type == "krea2-lora":
        # Krea uses musubi-tuner arguments and a separate dataset TOML. Running
        # the sd-scripts optimizer and adapter contracts against it would reject
        # valid Krea values and, worse, normalize them into invalid flags.
        from backend.training.config.musubi_krea2 import validate_krea2_config

        return validate_krea2_config(config, gpu_ids=gpu_ids)
    profile = PROFILES.get(train_type)
    group = profile.group if profile else None
    if train_type in ("anima-lora", "moss-image-lora") and config.get("enable_preview"):
        from backend.training.preview.config import normalize_loras, sampling_options

        try:
            config["preview_loras"] = normalize_loras(config.get("preview_loras"))
        except ValueError as exc:
            errors.append(f"preview_loras: {exc}")
        try:
            sampling_options(config.get("preview_sampler"), config.get("preview_scheduler"))
        except ValueError as exc:
            errors.append(str(exc))
    from backend.training.config.option_contracts import normalize_sd_options, validate_sd_option_dependencies

    output_name_error = validate_output_name(config.get("output_name"))
    if output_name_error:
        errors.append(output_name_error)

    errors.extend(validate_sd_option_dependencies(config))
    normalize_sd_options(config)

    for field in FIELDS:
        if profile is not None and not field_applies_to_profile(field, train_type):
            continue
        field = {**field, **field.get("constraints_by_group", {}).get(group, {})}
        key = field["key"]
        if key in _SCHEDULER_PARAMETER_MODES and config.get("lr_scheduler") not in _SCHEDULER_PARAMETER_MODES[key]:
            continue
        if (
            key == "automagic_move_decay"
            and config.get("optimizer_type") == AUTOMAGIC5_OPTIMIZER_TYPE
            and not automagic5_uses_move_decay(config)
        ):
            continue
        value = config.get(key)
        required = bool(field.get("required")) or group in (field.get("requiredGroups") or [])
        if _is_empty(value):
            if required:
                errors.append(f"{key}: required / 必填")
            continue

        if field.get("value_type", field.get("type")) == "number":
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
            # PyTorch set_per_process_memory_fraction rejects int(1); keep TOML float.
            normalized_number: int | float = (
                float(number)
                if key == "vram_limit_fraction"
                else (int(number) if number.is_integer() else number)
            )
            config[key] = normalized_number
            if key == "lr_decay_steps" and number >= 1 and not number.is_integer():
                errors.append(f"{key}: use an integer step count or a fraction below 1 / 请填写整数步数或小于 1 的比例")
            if "min" in field and number < float(field["min"]):
                errors.append(f"{key}: must be >= {field['min']} / 不能小于 {field['min']}")
            elif "min" in field and field.get("min_exclusive") and number == float(field["min"]):
                errors.append(f"{key}: must be > {field['min']} / 必须大于 {field['min']}")
            if "max" in field and number > float(field["max"]):
                errors.append(f"{key}: must be <= {field['max']} / 不能大于 {field['max']}")
            elif "max" in field and field.get("max_exclusive") and number == float(field["max"]):
                errors.append(f"{key}: must be < {field['max']} / 必须小于 {field['max']}")
            step = field.get("step")
            if step and float(step).is_integer():
                base = float(field.get("min", 0))
                if not number.is_integer() or not math.isclose((number - base) % float(step), 0, abs_tol=1e-9):
                    errors.append(f"{key}: must follow step {step} / 必须按步长 {step} 取值")

        if field.get("type") == "toggle" and not isinstance(value, bool):
            errors.append(f"{key}: must be true or false / 必须是布尔值")

        if field.get("type") == "select":
            allowed = _select_values(field, train_type)
            equivalent = next((candidate for candidate in allowed if str(candidate) == str(value)), None)
            if equivalent is not None:
                config[key] = equivalent
                value = equivalent
            if allowed and value not in allowed:
                errors.append(f"{key}: unsupported value {value!r} / 不支持的选项")

    from backend.training.config.scheduler_config import validate_scheduler_config

    errors.extend(validate_scheduler_config(config))
    parsed_optimizer_args, optimizer_arg_errors = parse_optimizer_args(config)
    errors.extend(optimizer_arg_errors)
    parsed_optimizer_args = collect_optimizer_args(config, parsed_optimizer_args)
    errors.extend(_validate_loraplus(config, parsed_optimizer_args))

    if not _is_empty(config.get("resolution")):
        resolution_error = _validate_resolution(config["resolution"], train_type)
        if resolution_error:
            errors.append(resolution_error)

    if config.get("enable_bucket"):
        try:
            if float(config.get("min_bucket_reso")) > float(config.get("max_bucket_reso")):
                errors.append("min_bucket_reso: must not exceed max_bucket_reso / 不能大于最大桶分辨率")
        except (TypeError, ValueError):
            pass

        bucket_step = config.get("bucket_reso_steps", 64)
        try:
            bucket_step_number = float(bucket_step)
        except (TypeError, ValueError):
            pass
        else:
            required_step = 16 if train_type in ("anima-lora", "moss-image-lora") else 32
            if (
                not math.isfinite(bucket_step_number)
                or not bucket_step_number.is_integer()
                or bucket_step_number <= 0
                or int(bucket_step_number) % required_step != 0
            ):
                errors.append(
                    f"bucket_reso_steps: must be a positive multiple of {required_step} / "
                    f"必须为 {required_step} 的正整数倍"
                )

    if config.get("random_crop") is True and (
        config.get("cache_latents") is True or config.get("cache_latents_to_disk") is True
    ):
        errors.append(
            "random_crop: incompatible with cache_latents / cache_latents_to_disk / "
            "随机裁剪不能与图像编码缓存同时启用，请关闭内存和磁盘图像缓存"
        )

    cache_text_outputs = config.get("cache_text_encoder_outputs") is True or config.get(
        "cache_text_encoder_outputs_to_disk"
    ) is True
    if cache_text_outputs:
        caption_conflicts: list[str] = []
        if config.get("shuffle_caption") is True:
            caption_conflicts.append("shuffle_caption")
        try:
            tag_dropout = float(config.get("caption_tag_dropout_rate") or 0)
        except (TypeError, ValueError):
            tag_dropout = 0
        if tag_dropout > 0:
            caption_conflicts.append("caption_tag_dropout_rate")
        if train_type == "sdxl-lora":
            try:
                caption_dropout = float(config.get("caption_dropout_rate") or 0)
            except (TypeError, ValueError):
                caption_dropout = 0
            if caption_dropout > 0:
                caption_conflicts.append("caption_dropout_rate")
        if caption_conflicts:
            errors.append(
                "cache_text_encoder_outputs: incompatible with "
                + ", ".join(caption_conflicts)
                + " / 文本编码器缓存与这些 Caption 选项不兼容"
            )

    if train_type == "sdxl-lora":
        min_ts = config.get("min_timestep")
        max_ts = config.get("max_timestep")
        if not _is_empty(min_ts) and not _is_empty(max_ts):
            try:
                if float(min_ts) > float(max_ts):
                    errors.append("min_timestep: must not exceed max_timestep / 最小时间步不能大于最大时间步")
            except (TypeError, ValueError):
                pass

    if (
        config.get("network_module") == "networks.lokr"
        or (config.get("network_module") == "lycoris.kohya" and str(config.get("lycoris_algo", "")).lower() == "lokr")
    ):
        _, factor_error = validate_lokr_factor(config.get("lokr_factor", -1))
        if factor_error:
            errors.append(factor_error)

    weights = config.get("base_weights")
    multipliers = config.get("base_weights_multiplier")
    weight_items = (
        [item for item in weights if not (isinstance(item, str) and not item.strip())]
        if isinstance(weights, list)
        else [part.strip() for part in str(weights).split(",") if part.strip()]
    ) if not _is_empty(weights) else []
    multiplier_items, invalid_multiplier = (
        parse_base_weights_multiplier(multipliers) if not _is_empty(multipliers) else ([], False)
    )
    if weight_items and not _is_empty(multipliers):
        if invalid_multiplier:
            errors.append("base_weights_multiplier: must contain finite numbers / 必须为有限数值")
        elif multiplier_items and len(weight_items) != len(multiplier_items):
            errors.append("base_weights_multiplier: count must match base_weights / 数量必须与基底权重一致")

    errors.extend(validate_optimizer_contract(config, parsed_optimizer_args))
    errors.extend(_validate_muon_network(config))
    errors.extend(validate_automagic(config, parsed_optimizer_args, gpu_ids))
    errors.extend(validate_emosens(config, gpu_ids))
    if train_type == "moss-image-lora":
        from backend.training.config.moss_image import validate_config

        errors.extend(validate_config(config))

    return errors
