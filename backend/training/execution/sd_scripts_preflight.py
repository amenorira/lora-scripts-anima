"""Validate and adapt sd-scripts inputs before generating run files."""
from dataclasses import dataclass
import os

from backend.async_utils import settled_to_thread as _settled_to_thread
from backend.log import log
from backend.training.config.storage_paths import resolve_training_path
from backend.training.execution.preparation import training_error as _training_error
from backend.training.datasets.sd_dataset_config import (
    SUBSET_TIMESTEP_OFFSETS_KEY, normalize_subset_timestep_offsets, parse_dreambooth_folder,
)
from backend.training.datasets.step_estimator import StepEstimateError, _registered_dataset_subsets, estimate_training_steps
from backend.training.execution.supervisor import detect_lycoris_kernel_backend
from backend.utils import train_utils
from backend.utils.accelerator import get_accelerator_capabilities

_BNB_8BIT_OPTIMIZERS = frozenset({
    "adamw8bit",
    "pagedadamw8bit",
    "lion8bit",
    "pagedlion8bit",
})


def _is_bitsandbytes_8bit_optimizer(optimizer_type: object) -> bool:
    norm = str(optimizer_type or "").strip().lower()
    if not norm:
        return False
    if norm in _BNB_8BIT_OPTIMIZERS or norm.startswith("bitsandbytes."):
        return True
    tail = norm.rsplit(".", 1)[-1]
    return tail in _BNB_8BIT_OPTIMIZERS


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
    if profile.id not in ("anima-lora", "moss-image-lora"):
        subset_timestep_offsets = {}

    # Strip core metadata here to preserve the legacy sd-scripts adapter input.
    # Restore the metadata at the supervisor boundary.
    config.pop("engine_id", None)
    adapter_id = str(config.pop("adapter_id", profile.adapter_id))

    # ── Anima Backend Adapter: whitelist filter + NaN cleanup + path normalization ──
    # 保存原始 config（含 UI-only 字段如 positive_prompts），adapter 之后会被剥离
    _ui_config = dict(config)
    accel_caps = get_accelerator_capabilities()
    backend = accel_caps.get("backend", "cpu")
    backend_label = accel_caps.get("backend_label") or backend
    caps_map = accel_caps.get("capabilities") or {}

    if len(gpu_ids or []) > 1 and backend == "rocm" and not caps_map.get("multi_gpu", True):
        return None, _training_error(
            message=(
                "Multi-GPU training is not supported on Windows ROCm; please select a single GPU / "
                "当前 Windows ROCm 仅支持单卡训练，请选择单张显卡"
            ),
            code="multiGpuUnsupported",
        )

    if _is_bitsandbytes_8bit_optimizer(config.get("optimizer_type")):
        bnb_cap = caps_map.get("bitsandbytes_8bit") or {}
        if backend != "cpu" and not bnb_cap.get("available", False):
            opt_name = str(config.get("optimizer_type") or "")
            return None, _training_error(
                message=(
                    f"Optimizer '{opt_name}' requires bitsandbytes 8-bit, which is unavailable on {backend_label}; "
                    f"please switch to AdamW or AdaFactor / "
                    f"优化器 {opt_name} 需要 bitsandbytes 8-bit，在当前后端（{backend_label}）不可用，建议改用 AdamW 或 AdaFactor"
                ),
                code="optimizerUnavailable",
                params={"optimizer": opt_name, "backend": backend},
            )

    inductor_compile = (
        bool(config.get("compile"))
        and str(config.get("compile_backend") or "inductor").strip().lower() == "inductor"
    ) or (
        bool(config.get("torch_compile"))
        and str(config.get("dynamo_backend") or "inductor").strip().lower() == "inductor"
    )
    if inductor_compile and backend != "cpu":
        triton_cap = caps_map.get("triton") or {}
        if not triton_cap.get("installed", False):
            if triton_cap.get("can_install", False):
                return None, _training_error(
                    message=(
                        "torch.compile (inductor) requires Triton, which is not installed; "
                        "please install Triton in Environment or disable compile / "
                        "torch.compile（inductor）需要 Triton，当前环境未安装，请前往“环境管理”安装或关闭该选项"
                    ),
                    code="compileTritonNotInstalled",
                    params={"backend": backend_label},
                )
            return None, _training_error(
                message=(
                    f"torch.compile (inductor) requires Triton, which is not supported on {backend_label}; "
                    f"please disable compile / "
                    f"当前后端（{backend_label}）暂不支持 Triton 动态编译（torch.compile），请关闭此选项（不影响内置 SDPA 加速）"
                ),
                code="compileTritonUnsupported",
                params={"backend": backend_label},
            )

    # ── LyCORIS 融合内核后端：进程级环境变量，不进 TOML ──────────
    # vendor 经 LYCORIS_KERNEL_BACKEND 读取（kernels/dispatch.py:58 / select.py:78）。
    # 启动前探测可用性：不可用的命名后端回退 auto 并携带警告（与 attn_mode 降级同模式）。
    lycoris_kernel_backend: str | None = None
    lycoris_kernel_warning = ""
    if str(config.get("network_module") or "") == "lycoris.kohya":
        requested = str(config.get("lycoris_kernel_backend") or "auto")
        if backend == "rocm" and requested.strip().lower() == "tilelang":
            return None, _training_error(
                message=(
                    "LyCORIS kernel backend 'tilelang' is not supported on AMD ROCm; "
                    "please select 'auto' or 'torch' / "
                    "AMD ROCm 后端不支持 LyCORIS tilelang 内核，请改用 auto 或 torch"
                ),
                code="lycorisKernelUnsupported",
            )
        lycoris_kernel_backend, lycoris_kernel_warning = detect_lycoris_kernel_backend(requested)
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
        train_utils.validate_model, config["pretrained_model_name_or_path"]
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

    if model_train_type == "moss-image-lora":
        from backend.training.config.moss_image import validate_captions, validate_model_files

        model_errors = await _settled_to_thread(validate_model_files, config)
        if model_errors:
            return None, _training_error(message="\n".join(model_errors), code="modelFilesInvalid", details=model_errors)
        caption_errors = await _settled_to_thread(validate_captions, config)
        if caption_errors:
            return None, _training_error(message="\n".join(caption_errors), code="captionsInvalid", details=caption_errors)
        if config.get("convrot_int8_bwd") == "int8":
            triton_installed = bool(
                get_accelerator_capabilities().get("capabilities", {}).get("triton", {}).get("installed")
            )
            has_triton = triton_installed
            if has_triton:
                try:
                    from library.convrot_int8_kernels import HAS_TRITON
                    has_triton = bool(HAS_TRITON)
                except Exception:
                    has_triton = False

            if not has_triton:
                return None, _training_error(
                    message=(
                        "ConvRot INT8 backward requires Triton, which is unavailable in the current environment; "
                        "please switch convrot_int8_bwd to 'bf16' / "
                        "ConvRot INT8 反向需要 Triton，当前环境不可用，建议将 convrot_int8_bwd 改为 bf16"
                    ),
                    code="int8BackwardUnavailable",
                )

    return suggest_cpu_threads, None
