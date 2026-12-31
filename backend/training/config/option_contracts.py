"""Shared sd-scripts option dependencies, including legacy native configs."""
import math
from typing import Any


def _present(value: Any) -> bool:
    return value is not None and value != ""


def validate_lokr_factor(value: Any) -> tuple[int | None, str | None]:
    """Validate lokr_factor across engines: empty -> (None, None), else -1 or positive int."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, None
    if isinstance(value, bool):
        return None, "lokr_factor: must be -1 or a positive integer / 必须为 -1 或正整数"
    try:
        number = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return None, "lokr_factor: must be -1 or a positive integer / 必须为 -1 或正整数"
    if not math.isfinite(number) or not number.is_integer() or number == 0 or number < -1:
        return None, "lokr_factor: must be -1 or a positive integer / 必须为 -1 或正整数"
    return int(number), None


def parse_base_weights_multiplier(raw: Any) -> tuple[list[float], bool]:
    """Parse base_weights_multiplier from comma-separated text or list into finite floats."""
    items = raw.split(",") if isinstance(raw, str) else list(raw) if isinstance(raw, list) else [raw]
    values: list[float] = []
    for item in items:
        if isinstance(item, str) and not item.strip():
            continue
        if isinstance(item, bool):
            return [], True
        try:
            number = float(item.strip() if isinstance(item, str) else item)
        except (TypeError, ValueError):
            return [], True
        if not math.isfinite(number):
            return [], True
        values.append(number)
    return values, False


def effective_training_scope(config: dict) -> tuple[bool, bool]:
    """Resolve the adapter's legacy scope conflicts for execution and LR checks."""
    unet_only = config.get("network_train_unet_only") is True
    text_encoder_only = config.get("network_train_text_encoder_only") is True
    if unet_only:
        text_encoder_only = False
    if (config.get("cache_text_encoder_outputs") is True
            or config.get("cache_text_encoder_outputs_to_disk") is True) and text_encoder_only:
        return True, False
    return unet_only, text_encoder_only


def sample_interval_mode(config: dict) -> str:
    if _present(config.get("sample_interval_mode")):
        return str(config["sample_interval_mode"])
    if _present(config.get("sample_every_n_epochs")):
        return "epochs"
    if _present(config.get("sample_every_n_steps")):
        return "steps"
    return "none"


def normalize_sd_options(config: dict) -> None:
    """Keep only effective CLI options; selectors themselves remain UI-only."""
    interval = "none" if config.get("enable_preview") is False else sample_interval_mode(config)
    if config.get("enable_preview") is False:
        config.pop("sample_at_first", None)
    for key, active in (("sample_every_n_epochs", "epochs"), ("sample_every_n_steps", "steps")):
        if interval != active:
            config.pop(key, None)
    if config.get("cpu_offload_checkpointing") or config.get("unsloth_offload_checkpointing"):
        config["gradient_checkpointing"] = True
    if not config.get("gradient_checkpointing"):
        config.pop("gradient_checkpointing_skip_blocks", None)
    if not config.get("block_swap_h2d_only"):
        config.pop("block_swap_ring_size", None)
        config.pop("use_pinned_memory_for_block_swap", None)
    if config.get("timestep_sampling") != "truncated_logit_normal":
        config.pop("timestep_cutoff", None)
        config.pop("timestep_uniform_ratio", None)
    if config.get("min_timestep") in (None, "") and config.get("max_timestep") in (None, ""):
        config.pop("preserve_distribution_shape", None)
    if str(config.get("krea_target_mode") or "all").strip().lower() != "custom":
        config.pop("krea_target_include", None)
        config.pop("krea_target_exclude", None)
    if str(config.get("log_with") or "").strip().lower() in ("wandb", "all"):
        config["log_with"] = "tensorboard"


def validate_sd_option_dependencies(config: dict) -> list[str]:
    errors = []
    train_type = config.get("model_train_type")
    if (train_type in ("sdxl-lora", "moss-image-lora", "krea2-lora")
            and (config.get("cache_text_encoder_outputs") is True
                 or config.get("cache_text_encoder_outputs_to_disk") is True)
            and ((config.get("network_train_unet_only") is False
                  if train_type == "krea2-lora"
                  else config.get("network_train_unet_only") is not True)
                 or config.get("network_train_text_encoder_only") is True)):
        labels = {"moss-image-lora": "MOSS-Image", "krea2-lora": "Krea 2"}
        label = labels.get(train_type, "SDXL")
        errors.append(
            f"cache_text_encoder_outputs: {label} Text Encoder caching requires training only the backbone; "
            "disable both Text Encoder caches to train text encoders / "
            f"{label} 文本编码器缓存要求仅训练主干；训练文本编码器时请关闭内存和磁盘文本缓存"
        )
    if config.get("block_swap_h2d_only") and config.get("model_train_type") not in ("anima-lora", "moss-image-lora", "krea2-lora"):
        errors.append("block_swap_h2d_only: supported only for Anima / MOSS / Krea 2 LoRA profiles / 仅支持 Anima / MOSS / Krea 2 适配器训练")
    try:
        epoch_dropout = float(config.get("caption_dropout_every_n_epochs") or 0) > 0
    except (TypeError, ValueError):
        epoch_dropout = False  # Numeric validation reports invalid values.
    if (config.get("cache_text_encoder_outputs") or config.get("cache_text_encoder_outputs_to_disk")) and epoch_dropout:
        errors.append("caption_dropout_every_n_epochs: requires disabling both Text Encoder caches / 按轮丢弃标注需要关闭内存和磁盘文本缓存")
    if config.get("model_train_type") in ("anima-lora", "moss-image-lora", "krea2-lora"):
        if config.get("model_train_type") == "moss-image-lora":
            try:
                text_encoder_swapping = float(config.get("text_encoder_blocks_to_swap") or 0) > 0
            except (TypeError, ValueError):
                text_encoder_swapping = False  # Generic numeric validation reports invalid values.
            if text_encoder_swapping and (
                config.get("network_train_unet_only") is not True
                or config.get("network_train_text_encoder_only") is True
            ):
                errors.append("text_encoder_blocks_to_swap: requires a frozen Text Encoder / 文本编码器换层需要冻结文本编码器，请仅训练主干")
        if config.get("timestep_sampling") == "truncated_logit_normal":
            for key, default, lower, upper in (
                ("timestep_cutoff", 0.95, 0, 1),
                ("timestep_uniform_ratio", 0.01, 0, 1),
                ("logit_std", 1.0, 0, None),
            ):
                raw = config.get(key)
                raw = default if raw is None or raw == "" else raw
                try:
                    value = float(raw)
                    valid = not isinstance(raw, bool) and math.isfinite(value)
                    valid = valid and (value >= lower if key == "timestep_uniform_ratio" else value > lower)
                    valid = valid and (upper is None or value <= upper)
                except (ValueError, TypeError, OverflowError):
                    valid = False
                if not valid:
                    bounds = "[0, 1]" if key == "timestep_uniform_ratio" else "(0, 1]" if upper else "> 0"
                    errors.append(f"{key}: truncated_logit_normal requires {bounds} / 截断采样要求取值为 {bounds}")
        cpu = bool(config.get("cpu_offload_checkpointing"))
        unsloth = bool(config.get("unsloth_offload_checkpointing"))
        try:
            swapping = float(config.get("blocks_to_swap") or 0) > 0
        except (TypeError, ValueError):
            swapping = False  # Numeric validation reports the invalid value.
        if cpu and unsloth:
            errors.append("cpu_offload_checkpointing / unsloth_offload_checkpointing: mutually exclusive / 两种激活卸载不能同时启用")
        if swapping and (cpu or unsloth):
            errors.append("blocks_to_swap: cannot be combined with checkpoint offloading / 换块不能与 CPU 或 Unsloth 激活卸载同时启用")
        if config.get("block_swap_h2d_only"):
            if not swapping:
                errors.append("block_swap_h2d_only: requires blocks_to_swap > 0 / 需要至少换出一个块")
            if config.get("gradient_checkpointing") is not True:
                errors.append("block_swap_h2d_only: requires gradient_checkpointing / 必须启用梯度检查点")
            try:
                ring = config.get("block_swap_ring_size", 2)
                valid_ring = not isinstance(ring, bool) and float(ring) >= 1 and float(ring).is_integer()
            except (ValueError, TypeError, OverflowError):
                valid_ring = False
            if not valid_ring:
                errors.append("block_swap_ring_size: must be a positive integer / 必须为正整数")
            try:
                counts = [config.get("blocks_to_swap") or 0, config.get("gradient_checkpointing_skip_blocks") or 0, ring]
                valid_counts = all(
                    not isinstance(value, bool) and math.isfinite(float(value))
                    and float(value).is_integer() and float(value) >= 0
                    for value in counts
                )
                swapped, skipped, slots = map(float, counts)
            except (TypeError, ValueError, OverflowError):
                valid_counts = False  # Numeric validation owns invalid counts.
            # H2D slots reuse weight storage. Saved activations from skipped
            # checkpoints cannot outlive that storage unless the ring covers
            # all swapped blocks; otherwise backward sees an inplace update.
            checkpointing = config.get("gradient_checkpointing") is True or cpu or unsloth
            if valid_ring and valid_counts and checkpointing and swapped > slots and skipped > slots:
                errors.append("gradient_checkpointing_skip_blocks: H2D-only block swap requires skipped blocks or swapped blocks to fit within block_swap_ring_size / H2D 换块时，跳过检查点的块数或换出块数至少一项不能超过环形缓冲槽数")
        if swapping and config.get("compile") and config.get("compile_fullgraph"):
            errors.append("compile_fullgraph: cannot be combined with blocks_to_swap; disable fullgraph / 完整图编译不能与换块并用；请关闭完整图编译")
    if config.get("enable_preview") and config.get("sample_interval_mode") in ("epochs", "steps"):
        key = "sample_every_n_steps" if sample_interval_mode(config) == "steps" else "sample_every_n_epochs"
        if not _present(config.get(key)):
            errors.append(f"{key}: required for the selected preview interval / 请填写所选模式的预览间隔")
    # Native TOMLs have no enable_preview selector. Check their effective
    # schedule too, before the MOSS sampler can receive sample_prompts=None.
    mode = sample_interval_mode(config)
    scheduled = mode in ("epochs", "steps") and _present(config.get(
        "sample_every_n_steps" if mode == "steps" else "sample_every_n_epochs"
    ))
    if (config.get("model_train_type") == "moss-image-lora"
            and config.get("enable_preview") is not False
            and (config.get("sample_at_first") or scheduled)
            and not config.get("randomly_choice_prompt")
            and not any(str(config.get(key) or "").strip() for key in (
                "positive_prompts", "prompt_file", "sample_prompts"
            ))):
        errors.append("positive_prompts: MOSS automatic previews require a non-reserved prompt or prompt file / MOSS 自动预览需要填写非保留提示词或指定提示词文件")
    return errors
