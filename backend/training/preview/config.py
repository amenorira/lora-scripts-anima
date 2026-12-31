"""Lightweight preview configuration; safe to import without torch or a trainer."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path


ENV_KEY = "ANIMA_PREVIEW_LORAS_CONFIG"
CONFIG_NAME = "preview_loras.json"
PROFILES = {"moss-image-lora": "moss_image", "anima-lora": "anima", "krea2-lora": "krea2"}
SAMPLERS = ("euler", "er_sde", "euler_a", "dpmpp_2m", "heun")
SCHEDULERS = ("native", "simple", "sgm_uniform", "beta", "beta57", "normal", "karras", "exponential")
DEFAULT_QUALITY_PROMPTS = "masterpiece, best quality, highres, absurdres"


class PreviewConfigError(ValueError):
    """Raised when preview sampling or LoRA configuration is invalid."""

    def __init__(self, message: str, *, code: str, **params):
        super().__init__(message)
        self.code = code
        self.params = params


def compose_preview_prompts(form, prompts):
    """Prepend quality text without changing editable prompts or sample grouping."""
    if not form.get("enable_quality_prompts"):
        return prompts
    quality = re.sub(r"[\r\n]+", ", ", str(form.get("quality_prompts") or ""))
    quality = re.sub(r"^[\s,，]+|[\s,，]+$", "", quality)
    if not quality or not prompts or not prompts.strip():
        return prompts

    def prepend(prompt):
        body = re.sub(r"^[\s,，]+", "", prompt)
        return f"{quality}, {body}" if body.strip() else prompt

    if form.get("model_train_type") == "moss-image-lora":
        return prepend(prompts)
    return "\n".join(
        prepend(line) if line.strip() and not line.lstrip().startswith("#") else line
        for line in prompts.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    )


def sampling_options(sampler=None, scheduler=None):
    sampler = "euler" if sampler in (None, "") else sampler
    scheduler = "native" if scheduler in (None, "") else scheduler
    if sampler not in SAMPLERS:
        raise PreviewConfigError(
            f"Unsupported preview sampler / 不支持的预览采样器: {sampler}",
            code="configUnsupportedFieldValue",
            field="preview_sampler",
            value=str(sampler),
        )
    if scheduler not in SCHEDULERS:
        raise PreviewConfigError(
            f"Unsupported preview scheduler / 不支持的预览调度器: {scheduler}",
            code="configUnsupportedFieldValue",
            field="preview_scheduler",
            value=str(scheduler),
        )
    return {"sampler": sampler, "scheduler": scheduler}


def custom_sampling(options):
    return options["sampler"] != "euler" or options["scheduler"] != "native"


def normalize_loras(value, *, check_files=False, allow_incomplete=False):
    if value is None:
        return []
    if not isinstance(value, list):
        raise PreviewConfigError(
            "Preview LoRAs must be a list / 预览 LoRA 必须是列表",
            code="configPreviewLorasMustBeList",
        )
    result = []
    for index, row in enumerate(value, 1):
        if not isinstance(row, dict):
            raise PreviewConfigError(
                f"Preview LoRA #{index}: expected path and multiplier / 需要路径和权重",
                code="configPreviewLoraInvalidRow",
                index=index,
            )
        path = row.get("path", "")
        if not isinstance(path, str):
            raise PreviewConfigError(
                f"Preview LoRA #{index}: path must be text / 路径必须是文本",
                code="configPreviewLoraPathMustBeText",
                index=index,
            )
        path = path.strip()
        raw = row.get("multiplier", 1.0)
        if allow_incomplete and raw in ("", None):
            result.append({"path": path, "multiplier": ""})
            continue
        try:
            multiplier = float(raw)
        except (ValueError, TypeError, OverflowError):
            multiplier = float("nan")
        if isinstance(raw, bool) or not math.isfinite(multiplier):
            raise PreviewConfigError(
                f"Preview LoRA #{index}: multiplier must be finite / 权重必须是有限数值",
                code="configPreviewLoraMultiplierNotFinite",
                index=index,
            )
        if not path and multiplier != 0 and not allow_incomplete:
            raise PreviewConfigError(
                f"Preview LoRA #{index}: path is required / 请填写文件路径",
                code="configPreviewLoraPathRequired",
                index=index,
            )
        file = Path(path).expanduser()
        if path and multiplier != 0 and file.suffix.lower() not in {".safetensors", ".pt", ".pth", ".ckpt", ".bin"}:
            raise PreviewConfigError(
                f"Preview LoRA #{index}: unsupported weight file / 不支持的权重文件格式",
                code="configPreviewLoraUnsupportedFile",
                index=index,
            )
        if check_files and multiplier != 0:
            from backend.training.config.storage_paths import resolve_training_path

            file = resolve_training_path(path)
            if not file.is_file():
                raise PreviewConfigError(
                    f"Preview LoRA #{index}: file not found / 文件不存在: {file}",
                    code="configPreviewLoraFileNotFound",
                    index=index,
                    path=str(file),
                )
            path = str(file)
        result.append({"path": path, "multiplier": multiplier})
    return result


def normalize_form(form):
    """Normalize preview fields in place, preserving absent fields and editable drafts."""
    options = sampling_options(form.get("preview_sampler"), form.get("preview_scheduler"))
    for name, value in options.items():
        key = "preview_" + name
        if key in form:
            form[key] = value
    if "preview_loras" in form:
        form["preview_loras"] = normalize_loras(form["preview_loras"], allow_incomplete=True)


def prepare_config(form, profile_id):
    if not form.get("enable_preview") or profile_id not in PROFILES:
        return None
    loras = normalize_loras(form.get("preview_loras"), check_files=True)
    options = sampling_options(form.get("preview_sampler"), form.get("preview_scheduler"))
    if not any(row["multiplier"] != 0 for row in loras) and not custom_sampling(options):
        return None
    architecture = PROFILES[profile_id]
    if architecture != "krea2":
        from .compat import check_source

        # External adapters also wrap the latent generator when using native Euler.
        check_source(architecture, custom_sampling=True)
    return {"schema_version": 1, "architecture": architecture, "loras": loras, **options}


def read_config(path):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise ValueError("Unsupported preview LoRA configuration / 不支持的预览 LoRA 配置")
    if document.get("architecture") not in PROFILES.values():
        raise ValueError("Unsupported preview model / 不支持的预览模型")
    return {**document, "loras": normalize_loras(document.get("loras"), check_files=True),
            **sampling_options(document.get("sampler"), document.get("scheduler"))}
