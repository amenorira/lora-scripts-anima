"""ameCORE 检查点保存、训练状态持久化与断点续训恢复。"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable, Optional

import torch
from accelerate import Accelerator

from amecore.config import TrainConfig
from amecore.network.metadata import MetadataBundle
from amecore.observer import TrainingObserver

logger = logging.getLogger("amecore.loop.checkpointing")


def _artifact_name(
    cfg: TrainConfig,
    *,
    kind: str,
    step: Optional[int] = None,
    epoch: Optional[int] = None,
) -> str:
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


def save_checkpoint(
    *,
    cfg: TrainConfig,
    accelerator: Accelerator,
    observer: TrainingObserver,
    network: torch.nn.Module,
    metadata_bundle: MetadataBundle,
    eval_fn: Callable[[], None],
    train_fn: Callable[[], None],
    step: int,
    epoch: int,
    step_tag: Optional[int] = None,
    epoch_tag: Optional[int] = None,
    switch_eval: bool = True,
) -> Optional[str]:
    """保存 LoRA 权重检查点（仅主进程落盘）。"""
    if not accelerator.is_main_process:
        return None
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / _artifact_name(cfg, kind="ckpt", step=step_tag, epoch=epoch_tag)
    observer.log_saving_checkpoint(str(ckpt_path))
    meta = metadata_bundle.for_checkpoint(steps=step, epoch=epoch)
    if switch_eval:
        eval_fn()
    try:
        accelerator.unwrap_model(network).save_weights(str(ckpt_path), cfg.save_dtype(), meta)
    finally:
        if switch_eval:
            train_fn()
    observer.on_checkpoint_saved(str(ckpt_path), step=step)
    return str(ckpt_path)


_SAVE_IN_PROGRESS_MARKER = "anima-save-in-progress"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """使用同目录临时文件 + os.replace 原子写入 JSON，防止中断留下损坏文件。"""
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def save_state(
    *,
    cfg: TrainConfig,
    accelerator: Accelerator,
    observer: TrainingObserver,
    step: int,
    epoch: int,
    step_in_epoch: int = 0,
    batches_in_epoch: Optional[int] = None,
    epoch_completed: bool = False,
    data_seed: Optional[int] = None,
    step_tag: Optional[int] = None,
    epoch_tag: Optional[int] = None,
) -> str:
    """保存 Accelerate 训练状态及 train_state.json 续训元信息。"""
    state_dir = Path(cfg.output_dir) / _artifact_name(cfg, kind="state", step=step_tag, epoch=epoch_tag)
    marker = state_dir / _SAVE_IN_PROGRESS_MARKER
    if accelerator.is_main_process:
        state_dir.mkdir(parents=True, exist_ok=True)
        observer.log_saving_state(str(state_dir), step)
        # 在 track_state_saves 防损标记窗口内先原子落盘 train_state.json，避免就绪后缺失或旧元数据残留
        marker.touch()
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
        _atomic_write_json(state_dir / "train_state.json", payload)
    accelerator.wait_for_everyone()
    accelerator.save_state(str(state_dir))
    if accelerator.is_main_process:
        marker.unlink(missing_ok=True)
        observer.on_state_saved(str(state_dir), step=step)
    accelerator.wait_for_everyone()
    return str(state_dir)


def load_resume_state(
    cfg: TrainConfig,
    accelerator: Accelerator,
    observer: TrainingObserver,
    *,
    grad_accum: int,
    num_batches_per_epoch: int,
) -> tuple[int, int, int]:
    """恢复断点续训状态，返回 (global_step, starting_epoch, resume_skip_batches)。"""
    global_step, starting_epoch, resume_skip_batches = 0, 0, 0
    if not cfg.resume:
        return global_step, starting_epoch, resume_skip_batches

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
    return global_step, starting_epoch, resume_skip_batches


__all__ = [
    "_artifact_name",
    "_prune_old",
    "_resolve_resume_data_seed",
    "load_resume_state",
    "save_checkpoint",
    "save_state",
]
