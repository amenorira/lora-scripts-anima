"""ameCORE 预览提示词解析、外部预览 LoRA 叠加与预览采样编排。"""
from __future__ import annotations

from contextlib import nullcontext
import importlib
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Callable, Optional

from PIL import Image
import torch
from accelerate import Accelerator

from amecore.bridge import sd_runtime
from amecore.config import TrainConfig
from amecore.data.protocol import StrategyBundle
from amecore.models.base import ModelPlugin, SampleContext
from amecore.network.assistant import AssistantAdapter
from amecore.observer import TrainingObserver, build_sample_png_info

logger = logging.getLogger("amecore.loop.sampler")


def _load_prompts(cfg: TrainConfig) -> list[dict[str, Any]]:
    if not cfg.sample_prompts:
        return []
    path = Path(cfg.sample_prompts)
    if not path.is_file():
        logger.warning("Sample prompt file not found / 预览提示词文件不存在: %s", path)
        return []
    return sd_runtime.load_sample_prompts(path)


def _apply_preview_env_config(cfg: TrainConfig) -> None:
    """若 supervisor 下发了 ANIMA_PREVIEW_LORAS_CONFIG，合并 sampler/scheduler/loras 到 TrainConfig。"""
    config_path = (os.environ.get("ANIMA_PREVIEW_LORAS_CONFIG") or "").strip()
    if not config_path:
        return
    path = Path(config_path)
    if not path.is_file():
        return
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Failed to read ANIMA_PREVIEW_LORAS_CONFIG / 读取预览 LoRA 配置失败: %s", exc)
        return
    if not isinstance(doc, dict):
        return
    arch = doc.get("architecture")
    if arch and str(arch).strip().lower() != str(cfg.arch).strip().lower():
        return
    if doc.get("sampler"):
        cfg.preview_sampler = str(doc["sampler"])
    if doc.get("scheduler"):
        cfg.preview_scheduler = str(doc["scheduler"])
    if isinstance(doc.get("loras"), list):
        cfg.preview_loras = [dict(item) for item in doc["loras"] if isinstance(item, dict)]


def _is_manual_preview_placeholder(cfg: TrainConfig, run_dir: Optional[str]) -> bool:
    """判定 sample_prompts 是否为关闭定时预览时生成的 manual-preview.json 占位文件。"""
    if not cfg.sample_prompts or not run_dir:
        return False
    try:
        return Path(cfg.sample_prompts).resolve() == (Path(run_dir) / "manual-preview.json").resolve()
    except OSError:
        return False


def _scheduled_prompts(cfg: TrainConfig, prompts: list[dict[str, Any]], run_dir: Optional[str]) -> list[dict[str, Any]]:
    """过滤 0 步保留提示词，且当 sample_prompts 指向 manual-preview.json 占位文件时返回空列表。"""
    if not prompts or _is_manual_preview_placeholder(cfg, run_dir):
        return []
    return [entry for entry in prompts if entry.get("sample_steps") != 0]


def _resolve_preview_lora_context(
    arch: str,
    dit: torch.nn.Module,
    preview_loras: list[dict[str, Any]],
    device: torch.device,
):
    """按架构懒加载 backend.training.preview.<arch>.activate_preview_loras，在采样期临时叠加外部 LoRA。"""
    active = [row for row in (preview_loras or []) if row.get("path") and float(row.get("multiplier", 1.0)) != 0.0]
    if not active:
        return nullcontext()
    try:
        module = importlib.import_module(f"backend.training.preview.{arch}")
        activate = getattr(module, "activate_preview_loras", None)
        if callable(activate):
            return activate(dit, active, device)
    except Exception as exc:
        logger.warning("Preview LoRA activation unavailable / 无法激活外部预览 LoRA (%s): %s", arch, exc)
    return nullcontext()


def resolve_sample_command_prompts(
    cmd: dict[str, Any],
    *,
    sample_prompts: list[dict[str, Any]],
    scheduled_prompts: list[dict[str, Any]],
    cached_prompt_embeds: dict[str, Any],
    resolve_command_data_path: Callable[[Any], str],
    command_error_type: type[Exception],
) -> list[dict[str, Any]]:
    """解析手动 sample 命令参数（te_outputs、prompts、indices、overrides），返回待采样提示词列表。"""
    custom = cmd.get("prompts")
    indices = cmd.get("indices")
    overrides = cmd.get("overrides")
    if overrides is not None and not isinstance(overrides, dict):
        raise command_error_type("overrides must be a dict / overrides 必须为字典")

    te_outputs_rel = cmd.get("te_outputs")
    if te_outputs_rel is not None:
        te_path = resolve_command_data_path(te_outputs_rel)
        try:
            loaded_te = sd_runtime.load_prompt_te_outputs(te_path)
            for text_key, tensors in loaded_te.items():
                cached_prompt_embeds[text_key] = tensors
        except (OSError, ValueError) as exc:
            raise command_error_type(f"Failed to load te_outputs / 读取外部文本编码失败: {exc}") from exc
        finally:
            try:
                if os.path.isfile(te_path):
                    os.remove(te_path)
            except OSError:
                pass

    if custom is not None:
        if not isinstance(custom, list):
            raise command_error_type("prompts must be a list / prompts 必须为列表")
        entries = [
            {**(sd_runtime.line_to_prompt_dict(p) if isinstance(p, str) else dict(p)), "_anima_manual": True}
            for p in custom
        ]
    elif indices is not None:
        if not isinstance(indices, list) or not indices:
            raise command_error_type("indices must be a non-empty list / indices 必须为非空列表")
        entries = []
        for raw_idx in indices:
            if not isinstance(raw_idx, int) or isinstance(raw_idx, bool) or not (0 <= raw_idx < len(sample_prompts)):
                raise command_error_type(f"sample index out of range / 预览提示词索引越界: {raw_idx!r}")
            item = {**dict(sample_prompts[raw_idx]), "_anima_manual": True, "_anima_preset_index": raw_idx}
            if item.get("sample_steps") == 0:
                item.pop("sample_steps", None)
            entries.append(item)
    else:
        entries = [dict(p) for p in scheduled_prompts]

    if not entries:
        raise command_error_type("No sample prompts available / 未配置预览提示词")

    if overrides:
        clean_overrides = {k: v for k, v in overrides.items() if v is not None}
        for entry in entries:
            entry.update(clean_overrides)

    return entries


def _resolve_sample_seed(entry: dict[str, Any], cfg: TrainConfig) -> int:
    """解析确定性非负采样种子；负值或 None 生成随机 32 位非负整数，避免扰动训练 RNG。"""
    raw = entry.get("seed") if entry.get("seed") is not None else cfg.sample_seed
    if raw is None or int(raw) < 0:
        return int.from_bytes(os.urandom(4), "little")
    return int(raw)


def run_preview_sampling(
    *,
    cfg: TrainConfig,
    plugin: ModelPlugin,
    strategies: StrategyBundle,
    accelerator: Accelerator,
    observer: TrainingObserver,
    dit: torch.nn.Module,
    network: torch.nn.Module,
    vae: Optional[torch.nn.Module],
    text_encoder: Optional[torch.nn.Module],
    cached_prompt_embeds: dict[str, Any],
    assistant: Optional[AssistantAdapter],
    eval_fn: Callable[[], None],
    train_fn: Callable[[], None],
    weight_dtype: torch.dtype,
    prompts: list[dict[str, Any]],
    step: int,
    epoch: Optional[int],
    current_epoch: Optional[int] = None,
    sync: bool = True,
    raise_on_error: bool = False,
) -> list[str]:
    """执行预览采样主流程（临时 VAE 生命周期管理、PNG info 写入、sample_records 汇总与 DDP 同步）。"""
    if not prompts:
        return []
    if not accelerator.is_main_process:
        if sync:
            accelerator.wait_for_everyone()
        return []

    device = accelerator.device
    observer.pause_progress_bar()
    observer.log_sample_start(step)
    eval_fn()
    network.eval()
    dit.eval()

    loaded_temp_vae = False
    active_vae = vae
    saved_paths: list[str] = []
    sample_records: dict[str, dict[str, Any]] = {}
    sample_dir = Path(cfg.output_dir) / "sample"
    sample_dir.mkdir(parents=True, exist_ok=True)
    output_root = Path(cfg.output_dir).resolve()

    ctx = SampleContext(
        cfg=cfg,
        dit=dit,
        vae=active_vae,
        text_encoder=text_encoder,
        strategies=strategies,
        device=device,
        dtype=weight_dtype,
        step=step,
        epoch=epoch if epoch is not None else (current_epoch or 0),
        cached_prompt_embeds=cached_prompt_embeds,
        network=network,
        assistant=assistant,
    )

    sample_error: Optional[Exception] = None
    try:
        plugin.on_before_sample(ctx)
        generated: list[tuple[int, dict[str, Any], torch.Tensor]] = []
        with _resolve_preview_lora_context(cfg.arch, dit, cfg.preview_loras, device):
            with torch.no_grad():
                for idx, entry in enumerate(prompts):
                    run_entry = {**entry, "seed": _resolve_sample_seed(entry, cfg)}
                    observer.log_sample_prompt(
                        str(run_entry.get("prompt", "")), str(run_entry.get("negative_prompt") or "")
                    )
                    latents = plugin.sample_latents(ctx, run_entry)
                    generated.append((idx, run_entry, latents.detach().cpu()))
        observer.log_sample_finished()

        if active_vae is None:
            observer.log_loading_vae(plugin.spec.display_name)
            active_vae = plugin.load_vae(cfg, device)
            loaded_temp_vae = True
        else:
            active_vae.to(device)

        stamp = time.strftime("%Y%m%d%H%M%S", time.localtime())
        stage_tag = f"e{epoch:06d}" if epoch is not None and epoch > 0 else f"{step:06d}"
        prefix = f"{cfg.output_name}_" if cfg.output_name else ""

        with torch.no_grad():
            for idx, entry, latents_cpu in generated:
                pixels = plugin.decode_latents(active_vae, latents_cpu.to(device), cfg)
                pixels = ((pixels[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
                img = Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())

                seed = int(entry["seed"])
                is_manual = bool(entry.get("_anima_manual"))
                preset_index = entry.get("_anima_preset_index")
                if not (isinstance(preset_index, int) and not isinstance(preset_index, bool) and preset_index >= 0):
                    preset_index = None
                enum_index = entry.get("enum")
                prompt_slot = (
                    enum_index
                    if isinstance(enum_index, int) and not isinstance(enum_index, bool) and enum_index >= 0
                    else idx
                )
                file_idx = idx if is_manual else prompt_slot
                file_path = sample_dir / f"{prefix}{stage_tag}_{file_idx:02d}_{stamp}_{seed}.png"
                cfg_scale = (
                    entry.get("scale")
                    if entry.get("scale") is not None
                    else (entry.get("cfg_scale") if entry.get("cfg_scale") is not None else cfg.sample_cfg)
                )
                params: dict[str, Any] = {
                    "architecture": cfg.arch,
                    "prompt": str(entry.get("prompt", "")),
                    "negative_prompt": str(entry.get("negative_prompt") or ""),
                    "seed": seed,
                    "width": img.size[0],
                    "height": img.size[1],
                    "steps": int(entry.get("sample_steps") or entry.get("steps") or cfg.sample_steps),
                    "cfg_scale": float(cfg_scale),
                    "sampler": str(entry.get("sampler") or cfg.preview_sampler or "euler"),
                    "scheduler": str(entry.get("scheduler") or cfg.preview_scheduler or "native"),
                    "loras": [
                        {"path": str(row["path"]), "multiplier": float(row.get("multiplier", 1.0))}
                        for row in (cfg.preview_loras or [])
                        if isinstance(row, dict) and row.get("path") and float(row.get("multiplier", 1.0)) != 0.0
                    ],
                }
                flow_shift = (
                    entry.get("flow_shift")
                    if entry.get("flow_shift") is not None
                    else (
                        entry.get("sample_flow_shift")
                        if entry.get("sample_flow_shift") is not None
                        else cfg.sample_flow_shift
                    )
                )
                if flow_shift is not None and flow_shift != "":
                    params["flow_shift"] = float(flow_shift)
                img.save(file_path, pnginfo=build_sample_png_info(params))
                saved_paths.append(str(file_path))
                rel = file_path.resolve().relative_to(output_root).as_posix()
                record: dict[str, Any] = {
                    "params": params,
                    "prompt_index": preset_index if is_manual else prompt_slot,
                    "prompt_label": entry.get("name") or entry.get("label"),
                    "sample_origin": "manual" if is_manual else "scheduled",
                    "params_complete": True,
                }
                if is_manual and preset_index is not None:
                    record["source_prompt_index"] = preset_index
                sample_records[rel] = record
    except Exception as exc:
        sample_error = exc
        logger.error("Preview sample generation failed / 预览样图生成失败: %s", exc, exc_info=True)
    finally:
        if loaded_temp_vae and active_vae is not None:
            active_vae.to("cpu")
            del active_vae
            sd_runtime.clean_memory_on_device(device)
        elif active_vae is not None and cfg.cache_latents:
            active_vae.to("cpu")
            sd_runtime.clean_memory_on_device(device)
        plugin.on_after_sample(ctx)
        network.train()
        dit.train()
        train_fn()
        observer.resume_progress_bar()

    batch_status = "failed" if (sample_error is not None or len(sample_records) < len(prompts)) else "complete"
    observer.on_samples_saved(
        saved_paths,
        step=step,
        epoch=epoch,
        current_epoch=current_epoch,
        sample_records=sample_records,
        expected=len(prompts),
        status=batch_status,
    )
    if sync:
        accelerator.wait_for_everyone()
    if sample_error is not None and raise_on_error:
        raise sample_error
    return saved_paths


__all__ = [
    "_apply_preview_env_config",
    "_is_manual_preview_placeholder",
    "_load_prompts",
    "_resolve_preview_lora_context",
    "_scheduled_prompts",
    "resolve_sample_command_prompts",
    "run_preview_sampling",
]
