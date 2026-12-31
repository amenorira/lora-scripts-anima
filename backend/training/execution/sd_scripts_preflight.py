"""Validate and adapt sd-scripts inputs before generating run files."""
from dataclasses import dataclass
import os
import sys

from backend.async_utils import settled_to_thread as _settled_to_thread
from backend.log import log
from backend.training.config.storage_paths import resolve_training_path
from backend.training.execution.preparation import (
    compile_capability_error,
    convrot_int8_bwd_capability_error,
    lycoris_kernel_capability_error,
    multi_gpu_capability_error,
    optimizer_capability_error,
    resolve_automagic_triton,
    training_error as _training_error,
    triton_available,
)
from backend.training.datasets.sd_dataset_config import (
    SUBSET_TIMESTEP_OFFSETS_KEY, normalize_subset_timestep_offsets, parse_dreambooth_folder,
)
from backend.training.datasets.step_estimator import StepEstimateError, _registered_dataset_subsets, estimate_training_steps
from backend.training.execution.supervisor import detect_lycoris_kernel_backend
from backend.utils.accelerator import get_accelerator_capabilities


def validate_model(model_name: str):
    """底模路径预检：存在即可，能否加载由训练核心自己校验。
    返回 (是否可用, 提示信息)。HF 仓库名（如 org/repo）直接放行。
    """
    raw = str(model_name or "").strip()
    if not raw:
        return False, "Validation failed: base model file not found, check the path / 校验失败：找不到底模文件，请检查路径"

    resolved = str(resolve_training_path(raw))
    if os.path.isdir(resolved):
        if "model_index.json" not in os.listdir(resolved) and "unet" not in resolved:
            log.warning(f"model_index.json not found under {resolved}, is this a complete HF model folder? / "
                        f"目录里没看到 model_index.json，请确认这是完整的 HF 模型目录")
        return True, "ok"
    if os.path.isfile(resolved):
        return True, "ok"
    if raw.count("/") == 1 \
            and raw[0] not in (".", "/") \
            and raw.rsplit(".", 1)[-1] not in ("pt", "pth", "ckpt", "safetensors"):
        return True, "ok"
    return False, "Validation failed: base model file not found, check the path / 校验失败：找不到底模文件，请检查路径"


@dataclass
class SdScriptsSettings:
    config: dict
    ui_config: dict
    adapter_id: str
    subset_timestep_offsets: dict
    subsets: list[dict]
    warnings: list[str]
    lycoris_kernel_backend: str | None
    lycoris_kernel_warning: str


async def prepare_settings(config, gpu_ids, profile) -> tuple[SdScriptsSettings | None, dict | None]:
    try:
        subset_timestep_offsets = normalize_subset_timestep_offsets(
            config.pop(SUBSET_TIMESTEP_OFFSETS_KEY, None)
        )
    except ValueError as exc:
        return None, _training_error(message=str(exc), code="invalidSubsetOffsets", details=str(exc))
    if profile.id not in ("anima-lora", "moss-image-lora", "krea2-lora"):
        subset_timestep_offsets = {}

    # Strip core metadata here to preserve the legacy sd-scripts adapter input.
    # Restore the metadata at the supervisor boundary.
    config.pop("engine_id", None)
    adapter_id = str(config.pop("adapter_id", profile.adapter_id))

    # ── Anima Backend Adapter: whitelist filter + NaN cleanup + path normalization ──
    # 保存原始 config（含 UI-only 字段如 positive_prompts），adapter 之后会被剥离
    _ui_config = dict(config)
    accel_caps = await _settled_to_thread(get_accelerator_capabilities)

    error = multi_gpu_capability_error(gpu_ids, accel_caps)
    if error:
        return None, error

    from backend.training import adapt_config, detect_attention_backend, validate_training_config

    validation_errors = validate_training_config(config, gpu_ids=gpu_ids)
    if validation_errors:
        return None, _training_error(
            message="Invalid training configuration / 训练参数无效:\n" + "\n".join(validation_errors),
            code="invalidTrainingConfig", details=validation_errors,
        )

    config.pop("ignore_te_cache_warnings", None)
    adapted_config, adapter_warnings = adapt_config(config, gpu_ids=gpu_ids)
    for w in adapter_warnings:
        log.warning(f"[Adapter] {w}")
    config = adapted_config

    error = (
        optimizer_capability_error(config, accel_caps)
        or compile_capability_error(config, accel_caps)
        or lycoris_kernel_capability_error(
            {
                "network_module": config.get("network_module"),
                "lycoris_kernel_backend": _ui_config.get("lycoris_kernel_backend"),
            },
            accel_caps,
        )
    )
    if error:
        return None, error

    # ── LyCORIS 融合内核后端：进程级环境变量，不进 TOML ──────────
    # vendor 经 LYCORIS_KERNEL_BACKEND 读取（kernels/dispatch.py:58 / select.py:78）。
    # 启动前探测可用性：不可用的命名后端回退 auto 并携带警告（与 attn_mode 降级同模式）。
    lycoris_kernel_backend: str | None = None
    lycoris_kernel_warning = ""
    if str(config.get("network_module") or "") == "lycoris.kohya":
        requested = str(_ui_config.get("lycoris_kernel_backend") or "auto")
        lycoris_kernel_backend, lycoris_kernel_warning = detect_lycoris_kernel_backend(requested)

    updated_args, triton_warning = resolve_automagic_triton(
        config.get("optimizer_type"), config.get("optimizer_args"), accel_caps,
    )
    if triton_warning:
        config["optimizer_args"] = updated_args
        log.warning(f"[Optimizer] {triton_warning}")
        adapter_warnings.append(triton_warning)

    estimate_config = dict(config)
    if gpu_ids is not None:
        estimate_config["gpu_ids"] = gpu_ids
    try:
        subsets = await _settled_to_thread(_registered_dataset_subsets, estimate_config)
        step_estimate = await _settled_to_thread(estimate_training_steps, estimate_config, subsets=subsets)
    except StepEstimateError as exc:
        return None, _training_error(message=f"Training step calculation failed / 训练步数计算失败: {exc}",
                                     code="stepCalculationFailed", params={"estimateCode": exc.code, "estimateParams": exc.params}, details=str(exc))

    from backend.training.config.validation import validate_scheduler_step_budget

    scheduler_errors = validate_scheduler_step_budget(
        config, step_estimate["total_steps"], step_estimate["gpu_processes"],
    )
    if scheduler_errors:
        return None, _training_error(
            message="Invalid training configuration / 训练参数无效:\n" + "\n".join(scheduler_errors),
            code="invalidTrainingConfig", details=scheduler_errors,
        )

    if "attn_mode" in config:
        attn_requested = config.get("attn_mode", "torch")
        attn_actual, attn_warning = detect_attention_backend(attn_requested)
        if attn_requested == "flash" and attn_actual != "flash":
            return None, _training_error(message=attn_warning, code="attentionUnavailable", params={"backend": attn_requested}, details=attn_warning)
        if attn_warning:
            log.warning(f"[Attn] {attn_warning}")
            config["attn_mode"] = attn_actual

    # SDXL 等使用布尔开关 xformers/sdpa 的配置：当 xformers 不可用（尤其是 ROCm）时自动降级为 SDPA。
    if config.get("xformers"):
        attn_actual, attn_warning = detect_attention_backend("xformers")
        if attn_actual != "xformers":
            config["xformers"] = False
            config["sdpa"] = True
            if attn_warning:
                log.warning(f"[Attn] {attn_warning}")
                adapter_warnings.append(attn_warning)

    return SdScriptsSettings(
        config=config, ui_config=_ui_config, adapter_id=adapter_id,
        subset_timestep_offsets=subset_timestep_offsets, subsets=subsets, warnings=adapter_warnings,
        lycoris_kernel_backend=lycoris_kernel_backend, lycoris_kernel_warning=lycoris_kernel_warning,
    ), None


def _convrot_int8_triton_available() -> bool:
    from backend.constants import SD_SCRIPTS_DIR

    sd_scripts_path = str(SD_SCRIPTS_DIR)
    if sd_scripts_path not in sys.path:
        sys.path.insert(0, sd_scripts_path)
    try:
        from library.convrot_int8_kernels import HAS_TRITON
        return bool(HAS_TRITON)
    except Exception:
        return False


def _check_cache_conflicts(subsets: list[dict]) -> dict | None:
    # sd-scripts 会按文件主名从旧缓存推断尺寸，原图尺寸不同也可能命中同一个缓存。
    for subset in subsets:
        seen = {}
        for path in subset["image_paths"]:
            stem = os.path.normcase(os.path.splitext(path)[0])
            if stem in seen:
                return _training_error(
                    f"Images share a disk cache / 图片缓存名称冲突，请重命名: {seen[stem]}, {path}",
                    code="imageCacheConflict", params={"first": seen[stem], "second": path},
                )
            seen[stem] = path
    return None


async def check_input_files(config, model_train_type, subsets=None) -> tuple[int | None, dict | None]:
    if subsets is None:
        subsets = await _settled_to_thread(_registered_dataset_subsets, config)
    image_count = sum(s["image_count"] for s in subsets if not s["is_reg"])
    if not image_count:
        return None, _training_error(message="Dataset path does not exist or has no images / 数据集路径不存在或无图片",
                                     code="datasetUnavailable", params={"path": str(config["train_data_dir"])})

    # 只在没有实际注册的正则图时检查目录，区分路径、命名和空子集问题。
    reg_data_dir = str(config.get("reg_data_dir") or "").strip()
    if reg_data_dir and config.get("enable_reg_data", True) and not any(s["is_reg"] and s["image_count"] for s in subsets):
        resolved_reg_dir = resolve_training_path(reg_data_dir)
        if not resolved_reg_dir.is_dir():
            return None, _training_error(
                message=f"Regularization data dir does not exist / 正则化数据目录不存在: {resolved_reg_dir}",
                code="regDataDirNotFound", params={"path": str(resolved_reg_dir)},
            )
        if not any(parse_dreambooth_folder(p.name) and p.is_dir() for p in resolved_reg_dir.iterdir()):
            return None, _training_error(
                message=f"No valid subfolder (e.g. 10_face) found in regularization data dir / 正则化数据目录中未找到有效子文件夹（如 10_face）: {resolved_reg_dir}",
                code="regDataDirNoSubfolders", params={"path": str(resolved_reg_dir)},
            )
        return None, _training_error(
            f"No usable regularization images / 未注册到正则化图片，请检查子集图片及目录是否与训练集重复: {resolved_reg_dir}",
            code="regDataDirNoImages", params={"path": str(resolved_reg_dir)},
        )

    if config.get("cache_latents_to_disk") or config.get("cache_text_encoder_outputs_to_disk"):
        error = await _settled_to_thread(_check_cache_conflicts, subsets)
        if error:
            return None, error

    suggest_cpu_threads = 8 if image_count > 200 else 2

    validated, message = await _settled_to_thread(
        validate_model, config["pretrained_model_name_or_path"]
    )
    if not validated:
        return None, _training_error(message=message, code="baseModelInvalid", params={"path": str(config["pretrained_model_name_or_path"])}, details=message)

    # ── Anima: qwen3 编码器路径必填校验 ─────────────────
    if model_train_type == "anima-lora":
        qwen3_path = config.get("qwen3", "").strip()
        if not qwen3_path:
            return None, _training_error(
                message="Anima LoRA training requires the Qwen3 encoder path / Anima LoRA 训练需要填写 Qwen3 编码器路径",
                code="qwen3Required",
            )
        resolved_qwen3 = resolve_training_path(qwen3_path)
        if not resolved_qwen3.exists():
            return None, _training_error(message=f"Qwen3 model not found / Qwen3 模型不存在: {resolved_qwen3}", code="qwen3NotFound", params={"path": str(resolved_qwen3)})
        vae_path = config.get("vae", "").strip()
        resolved_vae = resolve_training_path(vae_path) if vae_path else None
        if not resolved_vae or not resolved_vae.exists():
            return None, _training_error(message=f"VAE model not found / VAE 模型不存在: {resolved_vae or vae_path}", code="vaeNotFound", params={"path": str(resolved_vae or vae_path)})
        from backend.training.config.anima_blocks import validate_anima_block_limits

        try:
            await _settled_to_thread(validate_anima_block_limits, config["pretrained_model_name_or_path"],
                                     config.get("blocks_to_swap") or 0, config.get("gradient_checkpointing_skip_blocks") or 0)
        except ValueError as exc:
            return None, _training_error(message=str(exc), code="invalidTrainingConfig", details=[str(exc)])

    if model_train_type in ("moss-image-lora", "krea2-lora"):
        if model_train_type == "moss-image-lora":
            from backend.training.config.moss_image import validate_captions, validate_model_files
        else:
            from backend.training.config.krea2 import validate_captions, validate_model_files

        model_errors = await _settled_to_thread(validate_model_files, config)
        if model_errors:
            return None, _training_error(message="\n".join(model_errors), code="modelFilesInvalid", details=model_errors)
        caption_errors = await _settled_to_thread(validate_captions, config)
        if caption_errors:
            return None, _training_error(message="\n".join(caption_errors), code="captionsInvalid", details=caption_errors)
        if config.get("convrot_int8_bwd") == "int8":
            capabilities = (await _settled_to_thread(get_accelerator_capabilities)).get("capabilities") or {}
            has_triton = triton_available(capabilities.get("triton") or {})
            if has_triton:
                has_triton = await _settled_to_thread(_convrot_int8_triton_available)

            if error := convrot_int8_bwd_capability_error(triton_ok=has_triton):
                return None, error

    return suggest_cpu_threads, None
