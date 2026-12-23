"""训练配置契约校验。"""
from __future__ import annotations

import math
import re
from typing import Any

from backend.training.core_registry import PROFILES
from backend.training.fields.field_registry import (
    EMOSENS_OPTIMIZER_TYPE,
    FIELDS,
    LORAPLUS_INCOMPATIBLE_OPTIMIZERS,
    LORAPLUS_RATIO_KEYS,
    loraplus_applies,
    field_applies_to_profile,
)
from backend.training.config.optimizer_contracts import (
    emosens_learning_rate,
    ADAFACTOR_OPTIMIZER_TYPE,
    AUTOMAGIC_BETA2_DEFAULT,
    AUTOMAGIC_MAX_LR_DEFAULT,
    AUTOMAGIC_MERGED_ARG_MAP,
    AUTOMAGIC_START_LR_DEFAULT,
    AUTOMAGIC_V34_MERGED_ARG_MAP,
    AUTOMAGIC_V34_OPTIMIZERS,
    AUTOMAGIC4_OPTIMIZER_TYPE,
    AUTOMAGIC4_MERGED_ARG_MAP,
    AUTOMAGIC5_OPTIMIZER_TYPE,
    AUTOMAGIC5_MERGED_ARG_MAP,
    AUTOMAGIC5_BETA1_DEFAULT,
    AUTOMAGIC5_MOVE_DECAY_DEFAULT,
    AUTOMAGIC5_SNR_DECAY_DEFAULT,
    AUTOMAGIC5_LR_RATE_DEFAULT,
    AUTOMAGIC5_DIR_DECAY_DEFAULT,
    AUTOMAGIC_OPTIMIZERS,
    MUON_OPTIMIZER_TYPE,
    automagic5_uses_move_decay,
    collect_optimizer_args,
    get_automagic_fused_conflicts,
    is_empty_optimizer_value as _is_empty,
    normalize_lora_muon_form_fields,
    parse_optimizer_args,
    validate_optimizer_contract,
)


_SCHEDULER_PARAMETER_MODES = {
    "lr_scheduler_timescale": {"inverse_sqrt"},
    "lr_scheduler_min_lr_ratio": {"cosine_with_min_lr", "warmup_stable_decay"},
    "lr_decay_steps": {"warmup_stable_decay"},
    "warmup_type": {"warmup_stable_decay"},
    "decay_type": {"warmup_stable_decay"},
    "step_rules": {"piecewise_constant"},
}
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


def _validate_emosens(config: dict[str, Any], gpu_ids: Any = None) -> list[str]:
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
    if all(_is_empty(config.get(key)) for key in LORAPLUS_RATIO_KEYS):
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


_AUTOMAGIC_RANGE_CHECKS = {
    "gt0": (lambda x: x > 0, "must be > 0 / 必须大于 0"),
    "ge0": (lambda x: x >= 0, "must be >= 0 / 不能小于 0"),
    "unit_half_open": (lambda x: 0 <= x < 1, "must be in [0, 1) / 必须在 [0, 1) 范围内"),
    "unit_open_closed": (lambda x: 0 < x <= 1, "must be in (0, 1] / 必须在 (0, 1] 范围内"),
    "open_0_2": (lambda x: 0 < x < 2, "must be in (0, 2) / 必须在 (0, 2) 范围内"),
}
_AUTOMAGIC_COMMON_NUMBERS: dict[str, tuple[float, str]] = {
    "min_lr": (1e-8, "gt0"),
    "max_lr": (AUTOMAGIC_MAX_LR_DEFAULT, "gt0"),
    "beta2": (AUTOMAGIC_BETA2_DEFAULT, "unit_half_open"),
    "eps": (1e-30, "gt0"),
    "weight_decay": (0.0, "ge0"),
}
_AUTOMAGIC_V34_NUMBERS: dict[str, tuple[float, str]] = {
    "clip_threshold": (1.0, "gt0"),
}
_AUTOMAGIC4_NUMBERS: dict[str, tuple[float, str]] = {
    "sensitivity_quantile": (0.9, "unit_open_closed"),
    "step_target": (0.1, "open_0_2"),
}
_AUTOMAGIC5_NUMBERS: dict[str, tuple[float, str]] = {
    "beta1": (AUTOMAGIC5_BETA1_DEFAULT, "unit_half_open"),
    "move_decay": (AUTOMAGIC5_MOVE_DECAY_DEFAULT, "unit_half_open"),
    "snr_decay": (AUTOMAGIC5_SNR_DECAY_DEFAULT, "unit_half_open"),
    "lr_rate": (AUTOMAGIC5_LR_RATE_DEFAULT, "gt0"),
    "dir_decay": (AUTOMAGIC5_DIR_DECAY_DEFAULT, "unit_half_open"),
}
_AUTOMAGIC5_BOOLS: dict[str, bool] = {
    "kahan": True,
    "auto_pools": False,
    "use_triton": False,
}
_AUTOMAGIC5_KAHAN_BITS = (0, 4, 8, 16)


def _validate_automagic(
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

    numeric_specs = dict(_AUTOMAGIC_COMMON_NUMBERS)
    bool_specs: dict[str, bool] = {"fused": False}
    if is_v5:
        numeric_specs.update(_AUTOMAGIC5_NUMBERS)
        bool_specs.update(_AUTOMAGIC5_BOOLS)
        extra_args = {"kahan_bits"}
    else:
        numeric_specs.update(_AUTOMAGIC_V34_NUMBERS)
        if optimizer_type == AUTOMAGIC4_OPTIMIZER_TYPE:
            numeric_specs.update(_AUTOMAGIC4_NUMBERS)
        extra_args = {"polarity_history"}

    supported_args = set(numeric_specs) | set(bool_specs) | extra_args
    for key in sorted(args.keys() - supported_args):
        errors.append(f"{name} optimizer_args: unsupported argument {key!r} / 不支持此参数")

    numbers: dict[str, float] = {}
    for key, (default, range_rule) in numeric_specs.items():
        value = args.get(key, default)
        try:
            if isinstance(value, bool):
                raise ValueError
            number = float(value)
        except (TypeError, ValueError):
            errors.append(f"{name} {key}: must be a number / 必须是数字")
            continue
        if not math.isfinite(number):
            errors.append(f"{name} {key}: must be finite / 必须是有限数字")
            continue
        numbers[key] = number
        check, message = _AUTOMAGIC_RANGE_CHECKS[range_rule]
        if not check(number):
            errors.append(f"{name} {key}: {message}")

    for key, default in bool_specs.items():
        value = args.get(key, default)
        if not isinstance(value, bool):
            errors.append(f"{name} {key}: must be true or false / 必须是布尔值")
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
        if not _is_empty(config.get(key))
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
                if not _is_empty(config.get(component_ratio_key))
                else "loraplus_lr_ratio"
            )
            ratio_value = config.get(ratio_key)
            if _is_empty(ratio_value):
                continue
            actual_base_key = (
                base_key if not _is_empty(config.get(base_key)) else "learning_rate"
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

    if config.get("network_module") == "lycoris.kohya" and str(config.get("lycoris_algo", "")).lower() == "lokr":
        factor = config.get("lokr_factor", -1)
        try:
            factor_number = int(str(factor).strip())
        except (TypeError, ValueError):
            errors.append("lokr_factor: must be -1 or a positive integer / 必须为 -1 或正整数")
        else:
            if str(factor).strip() != str(factor_number) or factor_number == 0 or factor_number < -1:
                errors.append("lokr_factor: must be -1 or a positive integer / 必须为 -1 或正整数")

    weights = config.get("base_weights")
    multipliers = config.get("base_weights_multiplier")
    if not _is_empty(weights) and not _is_empty(multipliers):
        weight_count = len([part for part in str(weights).split(",") if part.strip()])
        multiplier_count = len([part for part in str(multipliers).split(",") if part.strip()])
        if weight_count != multiplier_count:
            errors.append("base_weights_multiplier: count must match base_weights / 数量必须与基底权重一致")

    errors.extend(validate_optimizer_contract(config, parsed_optimizer_args))
    errors.extend(_validate_muon_network(config))
    errors.extend(_validate_automagic(config, parsed_optimizer_args, gpu_ids))
    errors.extend(_validate_emosens(config, gpu_ids))
    if train_type == "moss-image-lora":
        from backend.training.config.moss_image import validate_config

        errors.extend(validate_config(config))

    return errors
