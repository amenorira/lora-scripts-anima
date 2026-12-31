"""ameCORE 自研核心训练主循环。

完整编排：
参数校验 → 数据集构建与分桶 → 懒加载缓存（VAE/TE）并释放编码器 → 加载 DiT →
量化/Offload/梯度检查点/编译 → 挂载网络（原生 LoRA / LyCORIS）与优化器/调度器 →
断点续训恢复 → 训练步 / 验证步 / 预览采样 / 检查点与状态保存 / RunController 外部命令。
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import importlib
import inspect
import json
import logging
import math
from multiprocessing import Value
import os
from pathlib import Path
import random
import shutil
import time
from typing import Any, Callable, Optional

from PIL import Image
import torch
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import set_seed

from amecore.bridge import sd_runtime
from amecore.bridge.sd_dataset import SDDatasetProvider
from amecore.bridge.sd_run_control import get_command_error_type
from amecore.config import TrainConfig
from amecore.data.cache import cache_latents_if_needed, cache_text_outputs_if_needed
from amecore.data.protocol import Batch, DataProvider, StrategyBundle
from amecore.models.base import ModelPlugin, SampleContext
from amecore.models.registry import get_plugin
from amecore.network.assistant import AssistantAdapter
from amecore.network.loader import create_network
from amecore.network.metadata import MetadataBundle, build_training_metadata
from amecore.network.optimizers import build_optimizer_and_scheduler
from amecore.objectives.losses import add_flow_matching_noise, compute_training_loss_from_config
from amecore.objectives.timesteps import describe_timestep_sampling, sample_timesteps_from_config
from amecore.observer import TrainingObserver, build_sample_png_info, setup_training_logging
from amecore.runtime.compile import compile_transformer
from amecore.runtime.offload import apply_offload_and_checkpointing
from amecore.runtime.quantize import is_quantized_model

logger = logging.getLogger(__name__)


@dataclass
class TrainResult:
    """run_training 的结构化返回值，便于 CLI 与测试断言。"""

    global_step: int
    epochs_completed: int
    final_checkpoint: Optional[str] = None
    last_loss: Optional[float] = None
    average_loss: Optional[float] = None
    stopped_early: bool = False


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


def _resolve_preview_lora_context(arch: str, dit: torch.nn.Module, preview_loras: list[dict[str, Any]], device: torch.device):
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


def _sample_noise(latents: torch.Tensor, cfg: TrainConfig) -> torch.Tensor:
    noise = torch.randn_like(latents, dtype=torch.float32)
    if cfg.noise_offset and cfg.noise_offset > 0:
        strength = float(cfg.noise_offset) * (random.random() if cfg.noise_offset_random_strength else 1.0)
        if cfg.adaptive_noise_scale:
            strength += abs(float(cfg.adaptive_noise_scale)) * float(latents.float().mean().abs().item())
        offset_shape = (latents.shape[0], latents.shape[1], *([1] * (latents.ndim - 2)))
        noise = noise + strength * torch.randn(offset_shape, device=latents.device, dtype=torch.float32)

    if cfg.multires_noise_iterations and cfg.multires_noise_iterations > 0:
        discount = float(cfg.multires_noise_discount)
        h, w = latents.shape[-2], latents.shape[-1]
        for i in range(int(cfg.multires_noise_iterations)):
            factor = max(1, 2 ** (i + 1))
            nh, nw = max(1, h // factor), max(1, w // factor)
            small = torch.randn((*latents.shape[:-2], nh, nw), device=latents.device, dtype=torch.float32)
            up = torch.nn.functional.interpolate(
                small.reshape(-1, 1, nh, nw), size=(h, w), mode="bilinear", align_corners=False
            ).reshape_as(noise)
            noise = noise + (discount ** (i + 1)) * up
    return noise.to(dtype=latents.dtype)


def _resolve_resume_data_seed(cfg: TrainConfig) -> Optional[int]:
    """解析用于确定性采样的数据种子：续训时优先复用 train_state.json 中保存的 data_seed。"""
    if cfg.resume:
        state_file = Path(cfg.resume) / "train_state.json"
        if state_file.is_file():
            try:
                saved = json.loads(state_file.read_text(encoding="utf-8"))
                if isinstance(saved, dict) and saved.get("data_seed") is not None:
                    return int(saved["data_seed"])
            except Exception as exc:
                logger.warning("Failed to read data_seed from train_state.json / 读取续训采样种子失败: %s", exc)
        logger.warning(
            "Checkpoint has no saved sampling seed. Sample order may differ on resume. / "
            "旧断点缺少采样种子，本次续训的样本顺序可能不同。"
        )
    return int(cfg.seed) if cfg.seed is not None else None


def _build_dataloader_compat(data_provider: DataProvider, **kwargs: Any):
    """兼容未声明 seed 参数的自定义/测试 DataProvider 实现。"""
    sig = inspect.signature(data_provider.build_dataloader)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if not accepts_var_kw and "seed" not in sig.parameters:
        kwargs.pop("seed", None)
    return data_provider.build_dataloader(**kwargs)


def _compute_grad_norm(parameters, scaler: Any = None) -> Optional[float]:
    grads = [p.grad.detach() for p in parameters if p.grad is not None]
    if not grads:
        return None
    norm = float(torch.nn.utils.get_total_norm(grads).item())
    if scaler is not None:
        scale = float(scaler.get_scale())
        if scale > 0.0:
            norm /= scale
    return norm


def _artifact_name(cfg: TrainConfig, *, kind: str, step: Optional[int] = None, epoch: Optional[int] = None) -> str:
    base = cfg.output_name or "my_lora"
    suffix = f"-step{step:08d}" if step is not None else (f"-{epoch:06d}" if epoch is not None else "")
    if kind == "state":
        return f"{base}{suffix}-state"
    ext = (cfg.save_model_as or "safetensors").lstrip(".")
    return f"{base}{suffix}.{ext}"


def _prune_old(history: list[Path], keep_last: Optional[int], *, is_dir: bool = False) -> None:
    if keep_last is None or keep_last <= 0:
        return
    while len(history) > keep_last:
        old = history.pop(0)
        try:
            if is_dir and old.is_dir():
                shutil.rmtree(old)
            elif not is_dir and old.is_file():
                old.unlink()
        except OSError as exc:
            logger.warning("Failed to remove old artifact / 清理旧产物失败 %s: %s", old, exc)


def _use_alpha_mask(cfg: TrainConfig, batch: Batch, weight_mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if weight_mask is not None or batch.alpha_mask is None:
        return None
    if bool(getattr(cfg, "alpha_mask", False) or getattr(cfg, "masked_loss", False)):
        return batch.alpha_mask
    return None


@dataclass
class _RunContext:
    """内部运行态句柄，避免在保存/验证/采样点重复传递十余个参数。"""

    cfg: TrainConfig
    plugin: ModelPlugin
    strategies: StrategyBundle
    data_provider: DataProvider
    accelerator: Accelerator
    observer: TrainingObserver
    dit: torch.nn.Module
    network: torch.nn.Module
    vae: Optional[torch.nn.Module]
    text_encoder: Optional[torch.nn.Module]
    cached_prompt_embeds: dict[str, Any]
    assistant: Optional[AssistantAdapter]
    metadata_bundle: MetadataBundle
    eval_fn: Callable[[], None]
    train_fn: Callable[[], None]
    weight_dtype: torch.dtype

    @property
    def device(self) -> torch.device:
        return self.accelerator.device

    def prepare_batch(self, raw_batch: dict[str, Any]) -> Batch:
        batch = self.data_provider.to_batch(raw_batch)
        if batch.latents is None:
            if batch.images is None or self.vae is None:
                raise RuntimeError("Batch has no latents and online VAE is unavailable / 缺少潜变量且未加载在线 VAE")
            with torch.no_grad():
                imgs = batch.images.to(device=self.vae.device, dtype=self.vae.dtype)
                batch.latents = self.plugin.encode_latents(self.vae, imgs, self.cfg)
        batch.latents = batch.latents.to(device=self.device, dtype=self.weight_dtype, non_blocking=True)

        if batch.text_embeds is None:
            if self.text_encoder is None:
                raise RuntimeError("Batch has no cached text embeds and text_encoder is unloaded / 缺少文本缓存且编码器已卸载")
            with torch.no_grad():
                batch.text_embeds, batch.text_mask = self.plugin.encode_text(
                    self.text_encoder, batch, self.strategies, self.cfg
                )

        if batch.loss_weights is not None:
            batch.loss_weights = batch.loss_weights.to(device=self.device, non_blocking=True)
        if batch.timestep_offset is not None:
            batch.timestep_offset = batch.timestep_offset.to(device=self.device, non_blocking=True)
        return batch

    def save_checkpoint(
        self,
        *,
        step: int,
        epoch: int,
        step_tag: Optional[int] = None,
        epoch_tag: Optional[int] = None,
        switch_eval: bool = True,
    ) -> Optional[str]:
        if not self.accelerator.is_main_process:
            return None
        out_dir = Path(self.cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / _artifact_name(self.cfg, kind="ckpt", step=step_tag, epoch=epoch_tag)
        self.observer.log_saving_checkpoint(str(ckpt_path))
        meta = self.metadata_bundle.for_checkpoint(steps=step, epoch=epoch)
        if switch_eval:
            self.eval_fn()
        try:
            self.accelerator.unwrap_model(self.network).save_weights(str(ckpt_path), self.cfg.save_dtype(), meta)
        finally:
            if switch_eval:
                self.train_fn()
        self.observer.on_checkpoint_saved(str(ckpt_path), step=step)
        return str(ckpt_path)

    def save_state(
        self,
        *,
        step: int,
        epoch: int,
        step_in_epoch: int = 0,
        batches_in_epoch: Optional[int] = None,
        epoch_completed: bool = False,
        data_seed: Optional[int] = None,
        step_tag: Optional[int] = None,
        epoch_tag: Optional[int] = None,
    ) -> str:
        state_dir = Path(self.cfg.output_dir) / _artifact_name(self.cfg, kind="state", step=step_tag, epoch=epoch_tag)
        if self.accelerator.is_main_process:
            state_dir.mkdir(parents=True, exist_ok=True)
            self.observer.log_saving_state(str(state_dir), step)
        self.accelerator.wait_for_everyone()
        self.accelerator.save_state(str(state_dir))
        if self.accelerator.is_main_process:
            payload: dict[str, Any] = {
                "global_step": int(step),
                "epoch": int(epoch),
                "step_in_epoch": int(step_in_epoch),
                "epoch_completed": bool(epoch_completed),
            }
            if batches_in_epoch is not None:
                payload["batches_in_epoch"] = int(batches_in_epoch)
            if data_seed is not None:
                payload["data_seed"] = int(data_seed)
            (state_dir / "train_state.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self.observer.on_state_saved(str(state_dir), step=step)
        self.accelerator.wait_for_everyone()
        return str(state_dir)

    def validate(self, val_dataloader: Any, *, mode: str, global_step: int, epoch: int) -> float:
        self.eval_fn()
        self.network.eval()
        self.dit.eval()
        swapped = hasattr(self.dit, "switch_block_swap_for_inference")
        if swapped:
            self.dit.switch_block_swap_for_inference()
        max_steps = self.cfg.max_validation_steps or len(val_dataloader)
        val_timesteps = self.cfg.validation_timesteps or [250, 500, 750]
        losses: list[float] = []

        try:
            with torch.no_grad():
                for idx, raw_batch in enumerate(val_dataloader):
                    if idx >= max_steps:
                        break
                    batch = self.prepare_batch(raw_batch)
                    noise = torch.randn_like(batch.latents)
                    for t_val in val_timesteps:
                        t_1000 = torch.full((batch.batch_size,), float(t_val), device=self.device, dtype=torch.float32)
                        sigmas = t_1000 / 1000.0
                        noisy = self.plugin.prepare_noisy_latents(batch.latents, noise, sigmas)
                        with self.accelerator.autocast():
                            out = self.plugin.forward_loss(self.dit, batch, noise, noisy, t_1000, self.weight_dtype)
                            res = compute_training_loss_from_config(
                                self.cfg,
                                out.pred,
                                out.target,
                                t_1000,
                                sigmas,
                                alpha_mask=_use_alpha_mask(self.cfg, batch, out.weight_mask),
                                weight_mask=out.weight_mask,
                                loss_weights=batch.loss_weights,
                            )
                        losses.append(float(res.loss.detach().item()))
        finally:
            if swapped and hasattr(self.dit, "switch_block_swap_for_training"):
                self.dit.switch_block_swap_for_training()
            self.network.train()
            self.dit.train()
            self.train_fn()

        avg_val = sum(losses) / len(losses) if losses else 0.0
        self.observer.on_validation_end(mode=mode, global_step=global_step, epoch=epoch, val_avg_loss=avg_val)
        return avg_val

    def sample(
        self,
        prompts: list[dict[str, Any]],
        *,
        step: int,
        epoch: Optional[int],
        current_epoch: Optional[int] = None,
        sync: bool = True,
    ) -> list[str]:
        if not prompts:
            return []
        if not self.accelerator.is_main_process:
            if sync:
                self.accelerator.wait_for_everyone()
            return []

        self.observer.pause_progress_bar()
        self.observer.log_sample_start(step)
        self.eval_fn()
        self.network.eval()
        self.dit.eval()

        loaded_temp_vae = False
        active_vae = self.vae
        saved_paths: list[str] = []
        sample_records: dict[str, dict[str, Any]] = {}
        sample_dir = Path(self.cfg.output_dir) / "sample"
        sample_dir.mkdir(parents=True, exist_ok=True)
        output_root = Path(self.cfg.output_dir).resolve()

        ctx = SampleContext(
            cfg=self.cfg,
            dit=self.dit,
            vae=active_vae,
            text_encoder=self.text_encoder,
            strategies=self.strategies,
            device=self.device,
            dtype=self.weight_dtype,
            step=step,
            epoch=epoch if epoch is not None else (current_epoch or 0),
            cached_prompt_embeds=self.cached_prompt_embeds,
            network=self.network,
            assistant=self.assistant,
        )

        try:
            self.plugin.on_before_sample(ctx)
            generated: list[tuple[int, dict[str, Any], torch.Tensor]] = []
            with _resolve_preview_lora_context(self.cfg.arch, self.dit, self.cfg.preview_loras, self.device):
                with torch.no_grad():
                    for idx, entry in enumerate(prompts):
                        self.observer.log_sample_prompt(str(entry.get("prompt", "")), str(entry.get("negative_prompt") or ""))
                        latents = self.plugin.sample_latents(ctx, entry)
                        generated.append((idx, entry, latents.detach().cpu()))
            self.observer.log_sample_finished()

            if active_vae is None:
                self.observer.log_loading_vae(self.plugin.spec.display_name)
                active_vae = self.plugin.load_vae(self.cfg, self.device)
                loaded_temp_vae = True
            else:
                active_vae.to(self.device)

            stamp = time.strftime("%Y%m%d%H%M%S", time.localtime())
            stage_tag = f"e{epoch:06d}" if epoch is not None and epoch > 0 else f"{step:06d}"
            prefix = f"{self.cfg.output_name}_" if self.cfg.output_name else ""

            with torch.no_grad():
                for idx, entry, latents_cpu in generated:
                    pixels = self.plugin.decode_latents(active_vae, latents_cpu.to(self.device), self.cfg)
                    pixels = ((pixels[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
                    img = Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())

                    seed = entry.get("seed") if entry.get("seed") is not None else self.cfg.sample_seed
                    seed_suffix = f"_{int(seed)}" if isinstance(seed, int) and seed >= 0 else ""
                    file_path = sample_dir / f"{prefix}{stage_tag}_{idx:02d}_{stamp}{seed_suffix}.png"
                    params: dict[str, Any] = {
                        "architecture": self.cfg.arch,
                        "prompt": str(entry.get("prompt", "")),
                        "negative_prompt": str(entry.get("negative_prompt") or ""),
                        "seed": int(seed) if isinstance(seed, int) and seed >= 0 else None,
                        "width": img.size[0],
                        "height": img.size[1],
                        "steps": int(entry.get("sample_steps") or entry.get("steps") or self.cfg.sample_steps),
                        "cfg_scale": float(entry.get("scale") if entry.get("scale") is not None else self.cfg.sample_cfg),
                        "sampler": str(entry.get("sampler") or self.cfg.preview_sampler or "euler"),
                        "scheduler": str(entry.get("scheduler") or self.cfg.preview_scheduler or "native"),
                        "loras": [
                            {"path": str(row["path"]), "multiplier": float(row.get("multiplier", 1.0))}
                            for row in (self.cfg.preview_loras or [])
                            if isinstance(row, dict) and row.get("path") and float(row.get("multiplier", 1.0)) != 0.0
                        ],
                    }
                    flow_shift = (
                        entry.get("flow_shift")
                        if entry.get("flow_shift") is not None
                        else (
                            entry.get("sample_flow_shift")
                            if entry.get("sample_flow_shift") is not None
                            else self.cfg.sample_flow_shift
                        )
                    )
                    if flow_shift is not None and flow_shift != "":
                        params["flow_shift"] = float(flow_shift)
                    img.save(file_path, pnginfo=build_sample_png_info(params))
                    saved_paths.append(str(file_path))
                    rel = file_path.resolve().relative_to(output_root).as_posix()
                    is_manual = bool(entry.get("_anima_manual"))
                    preset_index = entry.get("_anima_preset_index")
                    if not (isinstance(preset_index, int) and not isinstance(preset_index, bool) and preset_index >= 0):
                        preset_index = None
                    record: dict[str, Any] = {
                        "params": params,
                        "prompt_index": preset_index if is_manual else idx,
                        "prompt_label": entry.get("name") or entry.get("label"),
                        "sample_origin": "manual" if is_manual else "scheduled",
                        "params_complete": True,
                    }
                    if is_manual and preset_index is not None:
                        record["source_prompt_index"] = preset_index
                    sample_records[rel] = record
        except Exception as exc:
            logger.error("Preview sample generation failed / 预览样图生成失败: %s", exc, exc_info=True)
        finally:
            if loaded_temp_vae and active_vae is not None:
                active_vae.to("cpu")
                del active_vae
                sd_runtime.clean_memory_on_device(self.device)
            elif active_vae is not None and self.cfg.cache_latents:
                active_vae.to("cpu")
                sd_runtime.clean_memory_on_device(self.device)
            self.plugin.on_after_sample(ctx)
            self.network.train()
            self.dit.train()
            self.train_fn()
            self.observer.resume_progress_bar()

        self.observer.on_samples_saved(
            saved_paths, step=step, epoch=epoch, current_epoch=current_epoch, sample_records=sample_records
        )
        if sync:
            self.accelerator.wait_for_everyone()
        return saved_paths


def run_training(
    cfg: TrainConfig,
    *,
    plugin: Optional[ModelPlugin] = None,
    data_provider: Optional[DataProvider] = None,
    strategies: Optional[StrategyBundle] = None,
    dit: Optional[torch.nn.Module] = None,
    vae: Optional[torch.nn.Module] = None,
    text_encoder: Optional[torch.nn.Module] = None,
) -> TrainResult:
    """ameCORE 统一训练主循环入口（支持注入插件/数据集/模型用于端到端测试）。"""
    setup_training_logging()
    _apply_preview_env_config(cfg)
    plugin = plugin if plugin is not None else get_plugin(cfg.arch)
    plugin.validate_config(cfg)

    set_seed(cfg.seed)
    data_seed = _resolve_resume_data_seed(cfg)
    mp = (cfg.mixed_precision or "no").lower()
    grad_accum = max(1, int(cfg.gradient_accumulation_steps))
    dataloader_config = DataLoaderConfiguration(use_seedable_sampler=True, data_seed=data_seed)
    accelerator = Accelerator(
        gradient_accumulation_steps=grad_accum,
        mixed_precision=None if mp == "no" else mp,
        dataloader_config=dataloader_config,
    )
    device = accelerator.device
    weight_dtype = cfg.weight_dtype()
    if cfg.vram_limit_fraction is not None:
        sd_runtime.set_vram_limit_fraction(cfg.vram_limit_fraction, [device])

    observer = TrainingObserver(
        cfg,
        is_main_process=accelerator.is_main_process,
        is_local_main_process=accelerator.is_local_main_process,
    )

    # 1. 策略、数据集与分桶
    strategies = strategies if strategies is not None else plugin.build_strategies(cfg)
    if data_provider is None:
        observer.log_make_buckets()
        data_provider = SDDatasetProvider.build(
            cfg, strategies, reso_step=plugin.spec.reso_step, validation_seed=data_seed
        )
    sample_prompts = _load_prompts(cfg)
    is_manual_placeholder = _is_manual_preview_placeholder(cfg, observer.run_control.run_dir)
    scheduled_prompts = [] if is_manual_placeholder else _scheduled_prompts(cfg, sample_prompts, observer.run_control.run_dir)
    prompts_to_cache = [] if is_manual_placeholder else sample_prompts

    # 2. 懒加载缓存（VAE/TE）并释放编码器（磁盘缓存全命中且无真实预览提示词时跳过加载）
    vae = cache_latents_if_needed(cfg, plugin, data_provider, accelerator, observer, strategies=strategies, vae=vae)
    text_encoder, cached_prompt_embeds = cache_text_outputs_if_needed(
        cfg, plugin, data_provider, strategies, accelerator, observer,
        text_encoder=text_encoder, sample_prompts=prompts_to_cache,
    )

    # 3. 加载 DiT，按需预合并 base_weights，应用 Offload / 梯度检查点
    is_swapping = (cfg.blocks_to_swap or 0) > 0
    if dit is None:
        observer.log_loading_dit(plugin.spec.display_name, f"attn={cfg.attn_mode}")
        dit = plugin.load_dit(cfg, torch.device("cpu") if is_swapping else device, weight_dtype, calc_device=device)
    dit.requires_grad_(False)
    if cfg.base_weights:
        if is_quantized_model(dit) or cfg.fp8_scaled or cfg.convrot_int8:
            raise ValueError(
                "base_weights cannot be merged into a quantized base model (FP8 / ConvRot INT8) / "
                "预合并 base_weights 不支持量化底模（FP8 / ConvRot INT8），请使用未量化底模权重"
            )
        from amecore.network.loader import merge_base_weights

        merge_base_weights(dit, cfg.base_weights, cfg.base_weights_multiplier)
    is_swapping = apply_offload_and_checkpointing(dit, cfg, device, supports_backward=True)
    if not is_swapping:
        dit.to(device)
    dit.train()

    # 4. 挂载网络（原生 LoRA / lycoris.kohya）、可选辅助适配器与 per-block 编译
    te_list = [text_encoder] if (text_encoder is not None and not cfg.network_train_unet_only) else None
    network, recorded_net_kwargs = create_network(
        cfg, plugin, dit, text_encoders=te_list, vae=vae, is_quantized=is_quantized_model(dit)
    )
    if cfg.full_bf16:
        network.to(dtype=torch.bfloat16)
    elif cfg.full_fp16:
        network.to(dtype=torch.float16)

    assistant = (
        AssistantAdapter(
            dit,
            cfg.assistant_lora_path,
            mode=cfg.assistant_lora_mode,  # type: ignore[arg-type]
            multiplier=cfg.assistant_lora_multiplier,
            invert=cfg.assistant_lora_invert,
            device=device,
            dtype=weight_dtype,
        )
        if cfg.assistant_lora_path
        else None
    )
    compile_transformer(cfg, dit, plugin.get_transformer_blocks(dit), disable_linear=is_swapping)

    # 5. DataLoader、步数计算、优化器与调度器
    shared_epoch, shared_step = Value("i", 0), Value("i", 0)
    train_dataloader = _build_dataloader_compat(
        data_provider,
        is_validation=False, num_workers=cfg.max_data_loader_n_workers,
        persistent_workers=cfg.persistent_data_loader_workers, shared_epoch=shared_epoch, shared_step=shared_step,
        seed=data_seed,
    )
    val_dataloader = _build_dataloader_compat(
        data_provider,
        is_validation=True, num_workers=cfg.max_data_loader_n_workers,
        persistent_workers=False, shared_epoch=shared_epoch, shared_step=shared_step,
        seed=data_seed,
    )

    num_processes = max(1, int(accelerator.num_processes))
    num_batches_per_epoch = max(1, math.ceil(len(train_dataloader) / num_processes))
    steps_per_epoch = max(1, math.ceil(num_batches_per_epoch / grad_accum))
    if cfg.max_train_steps is not None and cfg.max_train_steps > 0:
        max_train_steps = int(cfg.max_train_steps)
        num_train_epochs = max(1, math.ceil(max_train_steps / steps_per_epoch))
    else:
        num_train_epochs = max(1, int(cfg.max_train_epochs or 1))
        max_train_steps = num_train_epochs * steps_per_epoch
    if hasattr(data_provider.train_dataset, "set_max_train_steps"):
        data_provider.train_dataset.set_max_train_steps(max_train_steps)

    opt_bundle = build_optimizer_and_scheduler(
        cfg, network, total_steps=max_train_steps, num_processes=num_processes
    )
    if opt_bundle.uses_internal_scheduler:
        network, optimizer, train_dataloader = accelerator.prepare(network, opt_bundle.optimizer, train_dataloader)
        lr_scheduler = opt_bundle.lr_scheduler
    else:
        network, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            network, opt_bundle.optimizer, train_dataloader, opt_bundle.lr_scheduler
        )
    if val_dataloader is not None:
        val_dataloader = accelerator.prepare(val_dataloader)

    # accelerator.prepare 分片后，用实际单卡批次数同步校正轮数与元数据统计
    num_batches_per_epoch = len(train_dataloader)
    steps_per_epoch = max(1, math.ceil(num_batches_per_epoch / grad_accum))
    num_train_epochs = max(1, math.ceil(max_train_steps / steps_per_epoch))

    observer.log_prepare_optimizer(
        num_batches_per_epoch=num_batches_per_epoch, grad_accum=grad_accum,
        max_train_steps=max_train_steps, num_epochs=num_train_epochs,
    )
    logger.info("[ameCORE] %s", describe_timestep_sampling(cfg))

    # 6. 断点续训状态恢复
    global_step, starting_epoch, resume_skip_batches = 0, 0, 0
    if cfg.resume:
        observer.log_resume_state(cfg.resume)
        accelerator.load_state(cfg.resume)
        state_meta = Path(cfg.resume) / "train_state.json"
        if state_meta.is_file():
            try:
                saved = json.loads(state_meta.read_text(encoding="utf-8"))
                global_step = int(saved.get("global_step", 0))
                saved_epoch = int(saved.get("epoch", 0))
                if saved.get("epoch_completed", True):
                    starting_epoch = saved_epoch
                else:
                    if saved.get("batches_in_epoch") is not None:
                        resume_skip_batches = max(0, int(saved["batches_in_epoch"]))
                    else:
                        resume_skip_batches = max(0, int(saved.get("step_in_epoch", 0)) * grad_accum)
                    if resume_skip_batches >= num_batches_per_epoch:
                        starting_epoch = saved_epoch
                        resume_skip_batches = 0
                    else:
                        starting_epoch = max(0, saved_epoch - 1)
            except Exception as exc:
                logger.warning("Failed to read train_state.json / 读取续训状态元信息失败: %s", exc)

    # 7. 元数据、RunController 与运行态上下文
    total_batch_size = cfg.train_batch_size * accelerator.num_processes * grad_accum
    metadata_bundle = build_training_metadata(
        cfg, plugin,
        train_dataset_group=data_provider.train_dataset, val_dataset_group=data_provider.val_dataset,
        num_batches_per_epoch=num_batches_per_epoch, num_train_epochs=num_train_epochs,
        max_train_steps=max_train_steps, total_batch_size=total_batch_size,
        optimizer_name=opt_bundle.optimizer_name, optimizer_args_str=opt_bundle.optimizer_args_str,
        network_args=recorded_net_kwargs, dit=dit,
    )
    observer.start_run_control(
        metadata=metadata_bundle.full_metadata,
        training_info={
            "max_train_steps": max_train_steps, "num_train_epochs": num_train_epochs,
            "num_batches_per_epoch": num_batches_per_epoch, "total_batch_size": total_batch_size,
            "num_processes": accelerator.num_processes,
        },
        max_train_steps=max_train_steps, num_train_epochs=num_train_epochs,
    )
    if accelerator.num_processes > 1:
        observer.run_control.disable_commands("commands are not supported in multi-process training")

    rc = _RunContext(
        cfg=cfg, plugin=plugin, strategies=strategies, data_provider=data_provider,
        accelerator=accelerator, observer=observer, dit=dit, network=network,
        vae=vae, text_encoder=text_encoder, cached_prompt_embeds=cached_prompt_embeds,
        assistant=assistant, metadata_bundle=metadata_bundle,
        eval_fn=opt_bundle.eval_fn, train_fn=opt_bundle.train_fn, weight_dtype=weight_dtype,
    )

    CommandError = get_command_error_type()
    saved_step_ckpts, saved_epoch_ckpts = [], []
    saved_step_states, saved_epoch_states = [], []
    current_epoch_num, current_step_in_epoch, current_batches_in_epoch = starting_epoch, 0, 0

    def _cmd_save(cmd: dict[str, Any]) -> dict[str, Any]:
        ckpt = rc.save_checkpoint(step=global_step, epoch=current_epoch_num, step_tag=global_step)
        result: dict[str, Any] = {"path": str(Path(ckpt).resolve()) if ckpt else None}
        if cmd.get("save_state"):
            result["state"] = _cmd_save_state(cmd)["path"]
        return result

    def _cmd_save_state(_cmd: dict[str, Any]) -> dict[str, Any]:
        st = rc.save_state(
            step=global_step, epoch=current_epoch_num,
            step_in_epoch=current_step_in_epoch,
            batches_in_epoch=current_batches_in_epoch,
            epoch_completed=(current_batches_in_epoch >= num_batches_per_epoch),
            data_seed=data_seed,
            step_tag=global_step,
        )
        return {"path": str(Path(st).resolve())}

    def _cmd_stop(cmd: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = {"stopping": True}
        if cmd.get("save", False):
            result["checkpoint"] = _cmd_save({})["path"]
        if cmd.get("save_state", False):
            result["state"] = _cmd_save_state({})["path"]
        observer.run_control.request_stop()
        return result

    def _cmd_sample(cmd: dict[str, Any]) -> dict[str, Any]:
        custom = cmd.get("prompts")
        indices = cmd.get("indices")
        overrides = cmd.get("overrides")
        if overrides is not None and not isinstance(overrides, dict):
            raise CommandError("overrides must be a dict / overrides 必须为字典")

        te_outputs_rel = cmd.get("te_outputs")
        if te_outputs_rel is not None:
            te_path = observer.run_control.resolve_command_data_path(te_outputs_rel)
            try:
                loaded_te = sd_runtime.load_prompt_te_outputs(te_path)
                for text_key, tensors in loaded_te.items():
                    cached_prompt_embeds[text_key] = tensors
            except (OSError, ValueError) as exc:
                raise CommandError(f"Failed to load te_outputs / 读取外部文本编码失败: {exc}") from exc
            finally:
                try:
                    if os.path.isfile(te_path):
                        os.remove(te_path)
                except OSError:
                    pass

        if custom is not None:
            if not isinstance(custom, list):
                raise CommandError("prompts must be a list / prompts 必须为列表")
            entries = [
                {**(sd_runtime.line_to_prompt_dict(p) if isinstance(p, str) else dict(p)), "_anima_manual": True}
                for p in custom
            ]
        elif indices is not None:
            if not isinstance(indices, list) or not indices:
                raise CommandError("indices must be a non-empty list / indices 必须为非空列表")
            entries = []
            for raw_idx in indices:
                if not isinstance(raw_idx, int) or isinstance(raw_idx, bool) or not (0 <= raw_idx < len(sample_prompts)):
                    raise CommandError(f"sample index out of range / 预览提示词索引越界: {raw_idx!r}")
                item = {**dict(sample_prompts[raw_idx]), "_anima_manual": True, "_anima_preset_index": raw_idx}
                if item.get("sample_steps") == 0:
                    item.pop("sample_steps", None)
                entries.append(item)
        else:
            entries = [dict(p) for p in scheduled_prompts]

        if not entries:
            raise CommandError("No sample prompts available / 未配置预览提示词")

        if overrides:
            clean_overrides = {k: v for k, v in overrides.items() if v is not None}
            for entry in entries:
                entry.update(clean_overrides)

        files = rc.sample(entries, step=global_step, epoch=None, current_epoch=current_epoch_num, sync=False)
        return {"files": [str(Path(p).resolve()) for p in files]}

    command_handlers = {
        "pause": lambda _: (observer.run_control.set_paused(True, step=global_step), {"paused": True})[1],
        "resume": lambda _: {"paused": False, "paused_sec": observer.run_control.set_paused(False, step=global_step)},
        "stop": _cmd_stop,
        "save": _cmd_save,
        "save_state": _cmd_save_state,
        "sample": _cmd_sample,
    }

    # 8. 训练循环
    observer.log_running_training()
    observer.start_progress_bar(max_train_steps, initial_step=global_step)
    if cfg.sample_at_first and global_step == 0 and scheduled_prompts:
        rc.sample(scheduled_prompts, step=0, epoch=0, current_epoch=0)

    last_loss: Optional[float] = None
    final_ckpt: Optional[str] = None
    epochs_completed = starting_epoch

    try:
        for epoch_idx in range(starting_epoch, num_train_epochs):
            if global_step >= max_train_steps or observer.run_control.stop_requested:
                break
            current_epoch_num = epoch_idx + 1
            shared_epoch.value = current_epoch_num
            if hasattr(data_provider.train_dataset, "set_current_epoch"):
                data_provider.train_dataset.set_current_epoch(current_epoch_num)
            if hasattr(train_dataloader, "set_epoch"):
                train_dataloader.set_epoch(epoch_idx)
            observer.log_epoch_start(current_epoch_num, num_train_epochs)

            opt_bundle.train_fn()
            network.train()
            dit.train()
            step_in_epoch, batches_in_epoch, accum_loss_sum, accum_micro_count = 0, 0, 0.0, 0

            active_loader = train_dataloader
            if resume_skip_batches > 0 and epoch_idx == starting_epoch:
                active_loader = accelerator.skip_first_batches(train_dataloader, resume_skip_batches)
                batches_in_epoch = resume_skip_batches
                step_in_epoch = resume_skip_batches // grad_accum
                resume_skip_batches = 0
            current_step_in_epoch = step_in_epoch
            current_batches_in_epoch = batches_in_epoch

            for raw_batch in active_loader:
                if global_step >= max_train_steps or observer.run_control.stop_requested:
                    break
                shared_step.value = global_step
                batches_in_epoch += 1
                current_batches_in_epoch = batches_in_epoch
                observer.on_batch_fetched(raw_batch, global_step=global_step)

                with accelerator.accumulate(network):
                    batch = rc.prepare_batch(raw_batch)
                    ts = sample_timesteps_from_config(cfg, batch.latents, timestep_offset=batch.timestep_offset, device=device)
                    noise = _sample_noise(batch.latents, cfg)
                    noisy_latents = (
                        add_flow_matching_noise(
                            batch.latents, noise, ts.sigmas,
                            ip_noise_gamma=cfg.ip_noise_gamma,
                            ip_noise_gamma_random_strength=cfg.ip_noise_gamma_random_strength,
                        )
                        if (cfg.ip_noise_gamma and cfg.ip_noise_gamma > 0)
                        else plugin.prepare_noisy_latents(batch.latents, noise, ts.sigmas)
                    )

                    with accelerator.autocast():
                        loss_out = plugin.forward_loss(dit, batch, noise, noisy_latents, ts.timesteps, weight_dtype)
                        loss_res = compute_training_loss_from_config(
                            cfg, loss_out.pred, loss_out.target, ts.timesteps, ts.sigmas,
                            alpha_mask=_use_alpha_mask(cfg, batch, loss_out.weight_mask),
                            weight_mask=loss_out.weight_mask, loss_weights=batch.loss_weights,
                        )

                    observer.observe_microbatch(loss_res.raw_per_sample_loss, ts.timesteps, raw_batch)
                    accum_loss_sum += float(loss_res.loss.detach().item())
                    accum_micro_count += 1
                    accelerator.backward(loss_res.loss)

                    grad_norm: Optional[float] = None
                    if accelerator.sync_gradients:
                        trainable = [p for p in network.parameters() if p.requires_grad]
                        if cfg.max_grad_norm and cfg.max_grad_norm > 0:
                            if any(p.grad is not None for p in trainable):
                                gn = accelerator.clip_grad_norm_(trainable, cfg.max_grad_norm)
                                grad_norm = float(gn.item()) if isinstance(gn, torch.Tensor) else float(gn)
                        elif observer.log_grad_norm:
                            grad_norm = _compute_grad_norm(trainable, scaler=getattr(accelerator, "scaler", None))

                        optimizer.step()
                        if not accelerator.optimizer_step_was_skipped:
                            lr_scheduler.step()
                        optimizer.zero_grad(set_to_none=True)

                        if cfg.scale_weight_norms and cfg.scale_weight_norms > 0:
                            unwrapped = accelerator.unwrap_model(network)
                            if hasattr(unwrapped, "apply_max_norm_regularization"):
                                unwrapped.apply_max_norm_regularization(cfg.scale_weight_norms, device)

                if accelerator.sync_gradients:
                    global_step += 1
                    last_loss = accum_loss_sum / max(1, accum_micro_count)
                    accum_loss_sum, accum_micro_count = 0.0, 0
                    observer.on_step_end(
                        global_step=global_step, epoch_zero_based=epoch_idx, step_in_epoch=step_in_epoch,
                        loss_value=last_loss, optimizer=optimizer, lr_scheduler=lr_scheduler,
                        grad_norm=grad_norm, max_grad_norm=float(cfg.max_grad_norm or 0.0),
                        lr_descriptions=opt_bundle.lr_descriptions, extra_scalars=loss_out.extra_metrics or None,
                    )
                    step_in_epoch += 1
                    current_step_in_epoch = step_in_epoch

                    if val_dataloader is not None and cfg.validate_every_n_steps and global_step % cfg.validate_every_n_steps == 0:
                        rc.validate(val_dataloader, mode="step", global_step=global_step, epoch=current_epoch_num)
                    if cfg.save_every_n_steps and global_step % cfg.save_every_n_steps == 0 and global_step < max_train_steps:
                        ckpt = rc.save_checkpoint(step=global_step, epoch=current_epoch_num, step_tag=global_step)
                        if ckpt:
                            saved_step_ckpts.append(Path(ckpt))
                            _prune_old(saved_step_ckpts, cfg.save_last_n_steps)
                        if cfg.save_state:
                            st = rc.save_state(
                                step=global_step, epoch=current_epoch_num,
                                step_in_epoch=step_in_epoch,
                                batches_in_epoch=batches_in_epoch,
                                epoch_completed=(batches_in_epoch >= num_batches_per_epoch),
                                data_seed=data_seed,
                                step_tag=global_step,
                            )
                            if accelerator.is_main_process:
                                saved_step_states.append(Path(st))
                                _prune_old(saved_step_states, cfg.save_last_n_steps_state, is_dir=True)
                    if scheduled_prompts and cfg.sample_every_n_steps and global_step % cfg.sample_every_n_steps == 0:
                        rc.sample(scheduled_prompts, step=global_step, epoch=None, current_epoch=current_epoch_num)

                    observer.run_control.process_commands(command_handlers, step=global_step)
                    if observer.run_control.paused:
                        observer.pause_progress_bar()
                        observer.run_control.wait_while_paused(command_handlers, step=global_step)
                        observer.resume_progress_bar()

            if observer.run_control.stop_requested:
                break

            epochs_completed = current_epoch_num
            observer.on_epoch_end(epoch=current_epoch_num, global_step=global_step)

            if val_dataloader is not None and cfg.validate_every_n_epochs and current_epoch_num % cfg.validate_every_n_epochs == 0:
                rc.validate(val_dataloader, mode="epoch", global_step=global_step, epoch=current_epoch_num)
            if cfg.save_every_n_epochs and current_epoch_num % cfg.save_every_n_epochs == 0 and current_epoch_num < num_train_epochs:
                ckpt = rc.save_checkpoint(step=global_step, epoch=current_epoch_num, epoch_tag=current_epoch_num)
                if ckpt:
                    saved_epoch_ckpts.append(Path(ckpt))
                    _prune_old(saved_epoch_ckpts, cfg.save_last_n_epochs)
                if cfg.save_state:
                    st = rc.save_state(
                        step=global_step, epoch=current_epoch_num,
                        step_in_epoch=step_in_epoch,
                        batches_in_epoch=batches_in_epoch,
                        epoch_completed=True,
                        data_seed=data_seed,
                        epoch_tag=current_epoch_num,
                    )
                    if accelerator.is_main_process:
                        saved_epoch_states.append(Path(st))
                        _prune_old(saved_epoch_states, cfg.save_last_n_epochs_state, is_dir=True)
            if scheduled_prompts and cfg.sample_every_n_epochs and current_epoch_num % cfg.sample_every_n_epochs == 0:
                rc.sample(scheduled_prompts, step=global_step, epoch=current_epoch_num, current_epoch=current_epoch_num)

        # 9. 最终权重与状态落盘
        stopped = observer.run_control.stop_requested
        if not stopped:
            final_ckpt = rc.save_checkpoint(step=global_step, epoch=epochs_completed, switch_eval=True)
            if cfg.save_state or cfg.save_state_on_train_end:
                rc.save_state(
                    step=global_step,
                    epoch=epochs_completed,
                    step_in_epoch=current_step_in_epoch,
                    batches_in_epoch=current_batches_in_epoch,
                    epoch_completed=(current_batches_in_epoch == 0 or current_batches_in_epoch >= num_batches_per_epoch),
                    data_seed=data_seed,
                )
            observer.log_training_finished()

        observer.close(state="stopped" if stopped else "finished")
        return TrainResult(
            global_step=global_step,
            epochs_completed=epochs_completed,
            final_checkpoint=final_ckpt,
            last_loss=last_loss,
            average_loss=observer.loss_tracker.rolling.moving_average,
            stopped_early=stopped,
        )
    except BaseException:
        observer.close(state="failed")
        raise
    finally:
        if assistant is not None:
            assistant.detach()


__all__ = ["TrainResult", "run_training"]
