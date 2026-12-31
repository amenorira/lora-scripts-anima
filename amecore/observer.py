"""ameCORE 训练观测、双语日志、TensorBoard 标量、进度条、状态防损与采样元数据对齐层。

严格对齐：
- backend/monitor/training.py（阶段徽章正则、进度条正则、TB scalar/tensor 标签）
- backend/monitor/log_parser.py（steps 进度条与 avr_loss 格式）
- tools/python_startup/training_logging.py（共享日志写入锁与 RichHandler/tqdm 行格式）
- tools/python_startup/lr_logging.py（有效学习率读取）
- tools/python_startup/training_metrics.py（loss/timestep/*、train/grad_norm、timestep/distribution 协议）
- backend/training/checkpoint_state.py（Accelerate save_state 防损清单）
"""
from __future__ import annotations

from array import array
import json
import logging
import math
import os
from pathlib import Path
import time
import traceback
from typing import Any, Optional, Sequence

import numpy as np
from rich.logging import RichHandler
from tqdm import tqdm

from amecore.bridge.sd_run_control import RunControlBridge
from amecore.config import TrainConfig

_BUCKETS = ("low", "mid", "high")
_TIMESTEP_BINS = 1000
_DISTRIBUTION_INTERVAL = 100
_STATE_TRACKING_INSTALLED = False


def setup_training_logging(
    level: Optional[int] = None,
    *,
    lock_path: Optional[str] = None,
    install_state_tracker: bool = True,
) -> logging.Logger:
    """配置 RichHandler 双语训练日志，按需接入进程写锁与断点续训防损清单。"""
    global _STATE_TRACKING_INSTALLED

    resolved_lock = (
        lock_path
        or os.environ.get("ANIMA_TRAIN_LOG_LOCK")
        or os.environ.get("ANIMA_TRAINING_LOG_LOCK")
    )
    if resolved_lock:
        try:
            from tools.python_startup.training_logging import install as install_log_lock

            install_log_lock(resolved_lock)
        except Exception:
            pass

    root = logging.getLogger()
    installed = any(isinstance(h, RichHandler) for h in root.handlers)
    if not installed:
        handler = RichHandler(rich_tracebacks=False, show_time=True, show_level=True, show_path=True)
        handler.setFormatter(logging.Formatter("%(message)s"))
        root.handlers = [handler]
    if level is not None:
        root.setLevel(level)
    elif not installed:
        root.setLevel(logging.INFO)

    if install_state_tracker and not _STATE_TRACKING_INSTALLED:
        try:
            from backend.training.checkpoint_state import track_state_saves

            track_state_saves()
            _STATE_TRACKING_INSTALLED = True
        except Exception:
            pass

    return logging.getLogger("amecore")


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class _RollingWindow:
    """与 sd-scripts LossRecorder 一致的按 epoch-step 槽位替换滑动平均窗口。"""

    def __init__(self) -> None:
        self._history: list[float] = []
        self._total: float = 0.0

    def add(self, epoch: int, step: int, value: float) -> float:
        if epoch == 0:
            self._history.append(value)
            self._total += value
        else:
            if step < len(self._history):
                self._total -= self._history[step]
                self._history[step] = value
                self._total += value
            else:
                self._history.append(value)
                self._total += value
        return self.moving_average

    @property
    def moving_average(self) -> float:
        return self._total / len(self._history) if self._history else 0.0


class _BucketWindow:
    """每槽位存 6 个双精度浮点（low/mid/high 的 loss 和与样本计数）。"""

    def __init__(self) -> None:
        self.history = array("d")
        self.totals = [0.0] * 6

    def add(self, epoch: int, step: int, totals: Sequence[float]) -> None:
        offset = len(self.history) if epoch == 0 else step * 6
        missing = offset + 6 - len(self.history)
        if missing > 0:
            self.history.extend([0.0] * missing)
        for idx, val in enumerate(totals):
            self.totals[idx] += val - self.history[offset + idx]
            self.history[offset + idx] = val


def _bucket_scalars(totals: Sequence[float], prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for idx, bucket in enumerate(_BUCKETS):
        total, count = totals[idx], totals[idx + 3]
        if count > 0:
            out[f"loss/timestep/{prefix}{bucket}"] = total / count
    return out


class LossTracker:
    """原生统计每样本 loss、三段噪声桶 loss、epoch 均值与 1000-bin 时间步分布。"""

    def __init__(self, *, track_timestep_loss: bool = True, track_timestep_count: bool = True) -> None:
        self.track_timestep_loss = track_timestep_loss
        self.track_timestep_count = track_timestep_count
        self.rolling = _RollingWindow()
        self.bucket_rolling = _BucketWindow()
        self._epoch_loss_sum: float = 0.0
        self._epoch_loss_count: int = 0
        self._epoch_bucket_totals: list[float] = [0.0] * 6
        self._step_bucket_tensor: Any = None
        self._step_bucket_has_data: bool = False
        self._timestep_counts = np.zeros(_TIMESTEP_BINS, dtype=np.int64)
        self._pending_timestep_counts: Any = None
        self.distribution_dirty: bool = False

    def _flush_timestep_counts(self) -> None:
        if self._pending_timestep_counts is not None:
            self._timestep_counts += self._pending_timestep_counts.detach().cpu().numpy()
            self._pending_timestep_counts.zero_()

    @property
    def timestep_counts(self) -> np.ndarray:
        self._flush_timestep_counts()
        return self._timestep_counts

    def reset_epoch(self) -> None:
        self._epoch_loss_sum = 0.0
        self._epoch_loss_count = 0
        self._epoch_bucket_totals = [0.0] * 6

    def observe_samples(self, per_sample_loss: Any, timesteps_1000: Any) -> None:
        """原生消费未归约的每样本 loss 与 0~1000 时间步张量，在张量所在设备无同步累加。"""
        if not self.track_timestep_loss and not self.track_timestep_count:
            return
        import torch

        with torch.no_grad():
            t = timesteps_1000.detach().float().reshape(-1)
            if t.numel() == 0:
                return
            if self.track_timestep_count:
                bins = t.to(torch.int64).clamp(0, _TIMESTEP_BINS - 1)
                if self._pending_timestep_counts is None or self._pending_timestep_counts.device != t.device:
                    if self._pending_timestep_counts is not None:
                        self._flush_timestep_counts()
                    self._pending_timestep_counts = torch.zeros(_TIMESTEP_BINS, device=t.device, dtype=torch.int64)
                self._pending_timestep_counts.scatter_add_(0, bins, torch.ones_like(bins))
                self.distribution_dirty = True

            if self.track_timestep_loss and per_sample_loss is not None:
                losses = per_sample_loss.detach().float().reshape(-1)
                if losses.numel() == t.numel():
                    if losses.device != t.device:
                        losses = losses.to(t.device)
                    if self._step_bucket_tensor is None or self._step_bucket_tensor.device != t.device:
                        if self._step_bucket_tensor is not None:
                            self._step_bucket_tensor = self._step_bucket_tensor.to(t.device)
                        else:
                            self._step_bucket_tensor = torch.zeros(6, device=t.device, dtype=torch.float32)
                    norm_t = t / 1000.0
                    # 三等分区间：[0, 1/3), [1/3, 2/3), [2/3, 1]，与 training_metrics.py 完全一致
                    bucket_ids = (norm_t >= (1.0 / 3.0)).to(torch.int64) + (norm_t >= (2.0 / 3.0)).to(torch.int64)
                    self._step_bucket_tensor[:3].scatter_add_(0, bucket_ids, losses)
                    self._step_bucket_tensor[3:].scatter_add_(0, bucket_ids, torch.ones_like(losses))
                    self._step_bucket_has_data = True

    def finalize_step(self, epoch_zero_based: int, step_in_epoch: int, loss_value: Any) -> dict[str, float]:
        """汇总当前优化器步的滑动平均 loss 与时间步分桶标量（张量输入时合并一次 D2H 搬运）。"""
        import torch

        step_buckets: Optional[list[float]] = None
        if isinstance(loss_value, torch.Tensor):
            loss_t = loss_value.detach().float().reshape(1)
            if self._step_bucket_has_data and self._step_bucket_tensor is not None:
                buckets_t = self._step_bucket_tensor
                if buckets_t.device != loss_t.device:
                    buckets_t = buckets_t.to(loss_t.device)
                values = torch.cat((loss_t, buckets_t)).cpu().tolist()
                loss_float = float(values[0])
                step_buckets = [float(v) for v in values[1:]]
                self._step_bucket_tensor.zero_()
                self._step_bucket_has_data = False
            else:
                loss_float = float(loss_t.item())
        else:
            loss_float = float(loss_value)
            if self._step_bucket_has_data and self._step_bucket_tensor is not None:
                step_buckets = [float(v) for v in self._step_bucket_tensor.cpu().tolist()]
                self._step_bucket_tensor.zero_()
                self._step_bucket_has_data = False

        avg_loss = self.rolling.add(epoch_zero_based, step_in_epoch, loss_float)
        if math.isfinite(loss_float):
            self._epoch_loss_sum += loss_float
            self._epoch_loss_count += 1

        scalars: dict[str, float] = {
            "loss/current": loss_float,
            "loss/average": float(avg_loss),
        }
        if self.track_timestep_loss and step_buckets is not None and any(step_buckets[3:]):
            for idx, val in enumerate(step_buckets):
                self._epoch_bucket_totals[idx] += val
            self.bucket_rolling.add(epoch_zero_based, step_in_epoch, step_buckets)
            scalars.update(_bucket_scalars(step_buckets))
            scalars.update(_bucket_scalars(self.bucket_rolling.totals, "average/"))
        return scalars

    def epoch_scalars(self) -> dict[str, float]:
        """生成当前 epoch 汇总标量（loss/epoch_average 与 loss/timestep/epoch/{low,mid,high}）。"""
        scalars: dict[str, float] = {}
        if self._epoch_loss_count > 0:
            scalars["loss/epoch_average"] = self._epoch_loss_sum / self._epoch_loss_count
        if self.track_timestep_loss:
            scalars.update(_bucket_scalars(self._epoch_bucket_totals, "epoch/"))
        return scalars


class TrainingObserver:
    """统一观测与控制面门面：管理日志、tqdm 进度条、TensorBoard、有效 LR、RunController 与采样记录。"""

    def __init__(
        self,
        cfg: TrainConfig,
        *,
        is_main_process: bool = True,
        is_local_main_process: bool = True,
        logger_name: str = "amecore",
        log_grad_norm: Optional[bool] = None,
        log_grad_clipped: Optional[bool] = None,
        log_timestep_loss: Optional[bool] = None,
        log_timestep_count: Optional[bool] = None,
    ) -> None:
        self.cfg = cfg
        self.is_main_process = is_main_process
        self.is_local_main_process = is_local_main_process
        self.logger = logging.getLogger(logger_name)

        self.log_grad_norm = _env_flag("ANIMA_TRAIN_METRICS_GRAD_NORM", cfg.log_grad_norm) if log_grad_norm is None else log_grad_norm
        self.log_grad_clipped = (
            self.log_grad_norm
            and (_env_flag("ANIMA_TRAIN_METRICS_GRAD_CLIPPED", cfg.log_grad_clipped) if log_grad_clipped is None else log_grad_clipped)
        )
        self.log_timestep_loss = (
            _env_flag("ANIMA_TRAIN_METRICS_TIMESTEP_LOSS", cfg.log_timestep_loss)
            if log_timestep_loss is None
            else log_timestep_loss
        )
        self.log_timestep_count = (
            _env_flag("ANIMA_TRAIN_METRICS_TIMESTEP_COUNT", cfg.log_timestep_count)
            if log_timestep_count is None
            else log_timestep_count
        )

        self.loss_tracker = LossTracker(
            track_timestep_loss=self.log_timestep_loss,
            track_timestep_count=self.log_timestep_count,
        )
        self.run_control = RunControlBridge.create(cfg, is_main_process=is_main_process)
        self.writer: Any = None
        self.tb_log_dir: Optional[Path] = None
        self.progress_bar: Optional[tqdm] = None
        self._last_distribution_step: Optional[int] = None
        self._last_step: int = 0
        self._sample_batch_counter: int = 0

        if is_main_process:
            self._init_tensorboard()

    def _init_tensorboard(self) -> None:
        env_dir = os.environ.get("ANIMA_TENSORBOARD_DIR")
        log_with = (self.cfg.log_with or "").strip().lower()
        if log_with in ("wandb", "all"):
            self.logger.warning(
                "WandB logging is not supported; falling back to TensorBoard / "
                "当前不支持 WandB 日志，已自动回退为 TensorBoard"
            )
            log_with = "tensorboard"
        if not env_dir and (not self.cfg.logging_dir or log_with not in ("tensorboard", "")):
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
        except Exception as exc:
            self.logger.warning("TensorBoard unavailable / 无法初始化 TensorBoard: %s", exc)
            return

        if env_dir:
            target = Path(env_dir)
        else:
            prefix = self.cfg.log_prefix or ""
            stamp = time.strftime("%Y%m%d%H%M%S", time.localtime())
            target = Path(str(self.cfg.logging_dir)) / f"{prefix}{stamp}"
        target.mkdir(parents=True, exist_ok=True)
        self.tb_log_dir = target
        self.writer = SummaryWriter(log_dir=str(target))

    # ── 阶段日志（英文前缀严格对齐 backend/monitor/training.py 正则，正文统一英中双语）──

    def _info(self, message: str) -> None:
        if self.is_local_main_process:
            self.logger.info(message, stacklevel=3)

    def log_loading_vae(self, model_name: str) -> None:
        self._info(f"[ameCORE] Loading VAE ({model_name}) / 正在加载 VAE ({model_name})")

    def log_loading_text_encoder(self, model_name: str) -> None:
        self._info(f"[ameCORE] Loading text encoder ({model_name}) / 正在加载文本编码器 ({model_name})")

    def log_loading_dit(self, model_name: str, extra: str = "") -> None:
        suffix = f" ({extra})" if extra else ""
        self._info(f"[ameCORE] Loading DiT ({model_name}){suffix} / 正在加载 DiT ({model_name}){suffix}")

    def log_make_buckets(self) -> None:
        self._info("[ameCORE] make buckets / 构建分辨率分桶")

    def log_caching_latents(self) -> None:
        self._info("[ameCORE] caching latents / 正在缓存潜变量")

    def log_caching_text_outputs(self) -> None:
        self._info("[ameCORE] caching Text Encoder outputs / 正在缓存文本编码输出")

    def log_encoding_sample_prompts(self, source: str = "") -> None:
        detail = f": {source}" if source else ""
        self._info(f"[ameCORE] cache Text Encoder outputs for sample prompts{detail} / 正在预编码预览提示词{detail}")

    def log_prepare_optimizer(
        self,
        *,
        num_batches_per_epoch: int,
        grad_accum: int,
        max_train_steps: int,
        num_epochs: int,
    ) -> None:
        self._info("[ameCORE] prepare optimizer, data loader / 准备优化器与数据加载器")
        self._info(f"  num batches per epoch / 每轮批次数: {num_batches_per_epoch}")
        self._info(f"  gradient accumulation steps / 梯度累积步数: {grad_accum}")
        self._info(f"  total optimization steps / 总优化步数: {max_train_steps}, epochs / 轮数: {num_epochs}")

    def log_resume_state(self, path: str) -> None:
        self._info(f"[ameCORE] resume training from {path} / 从断点恢复训练: {path}")

    def log_running_training(self) -> None:
        self._info("[ameCORE] running training / 开始训练")

    def log_epoch_start(self, epoch: int, num_epochs: int) -> None:
        self._info(f"epoch {epoch}/{num_epochs}")
        self.loss_tracker.reset_epoch()
        self.run_control.on_epoch_start(epoch=epoch)

    def log_sample_start(self, step: int) -> None:
        self._info(f"[ameCORE] generating sample images at step: {step} / 开始生成预览样图 (步数 {step})")

    def log_sample_prompt(self, prompt: str, negative_prompt: str = "") -> None:
        self._info(f"prompt: {prompt}")
        if negative_prompt:
            self._info(f"negative_prompt: {negative_prompt}")

    def log_sample_finished(self) -> None:
        self._info("Preview finished / 预览采样完成")

    def log_saving_checkpoint(self, path: str) -> None:
        self._info(f"saving checkpoint: {path} / 保存检查点: {path}")

    def log_saving_state(self, path: str, step: int) -> None:
        self._info(f"saving state at step {step}: {path} / 保存训练状态: {path}")

    def log_training_finished(self) -> None:
        self._info("[ameCORE] training finished / 训练完成")

    # ── 进度条 ──

    def start_progress_bar(self, total_steps: int, initial_step: int = 0) -> tqdm:
        self.progress_bar = tqdm(
            range(total_steps),
            initial=initial_step,
            smoothing=0,
            mininterval=0,
            disable=not self.is_local_main_process,
            desc="steps",
        )
        return self.progress_bar

    def pause_progress_bar(self) -> None:
        if self.progress_bar is not None:
            self.progress_bar.clear()

    def resume_progress_bar(self) -> None:
        if self.progress_bar is not None:
            self.progress_bar.refresh()

    # ── 学习率与指标采集 ──

    def _collect_lr_scalars(
        self,
        optimizer: Any,
        lr_scheduler: Any,
        lr_descriptions: Optional[Sequence[str]] = None,
    ) -> dict[str, float]:
        """读取有效学习率（原生复用 lr_logging，兼容 Automagic / EmoSens / ScheduleFree / Prodigy / Adafactor）。"""
        logs: dict[str, float] = {}
        try:
            from tools.python_startup.lr_logging import learning_rate_names, read_learning_rates

            values = read_learning_rates(optimizer=optimizer, scheduler=lr_scheduler)
            names = learning_rate_names(self.cfg, lr_descriptions, len(values))
            for name, val in zip(names, values):
                logs[f"lr/{name}"] = float(val)
        except Exception:
            groups = getattr(optimizer, "param_groups", None) or []
            for idx, group in enumerate(groups):
                name = "unet" if idx == 0 else f"group{idx}"
                if "lr" in group:
                    logs[f"lr/{name}"] = float(group["lr"])

        # Prodigy / DAdapt 自适应 d 缩放标量（与 monitor/training.py primary_learning_rate_tag 对齐）
        opt_cls = type(optimizer).__name__.lower()
        inner = getattr(optimizer, "optimizer", optimizer)
        inner_cls = type(inner).__name__.lower()
        if any(tag in opt_cls or tag in inner_cls for tag in ("prodigy", "dadapt")):
            groups = getattr(inner, "param_groups", None) or []
            for idx, group in enumerate(groups):
                name = (
                    lr_descriptions[idx]
                    if lr_descriptions and idx < len(lr_descriptions)
                    else ("unet" if idx == 0 else f"group{idx}")
                )
                d_val = group.get("d")
                lr_val = group.get("lr")
                if d_val is not None and lr_val is not None:
                    eff = float(d_val) * float(lr_val)
                    logs[f"lr/d*lr/{name}"] = eff
                    if "effective_lr" in group:
                        logs[f"lr/d*eff_lr/{name}"] = float(group["effective_lr"])
        return logs

    def _write_scalars(self, scalars: dict[str, float], step: int) -> None:
        if self.writer is None:
            return
        for tag, value in scalars.items():
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                self.writer.add_scalar(tag, float(value), step)

    def write_timestep_distribution(self, step: int) -> None:
        """按 training_metrics.py 协议写入 1000-bin 时间步分布张量到 TensorBoard。"""
        if not self.log_timestep_count or self.writer is None or not self.loss_tracker.distribution_dirty:
            return
        try:
            from tensorboard.compat.proto import summary_pb2, tensor_pb2, tensor_shape_pb2, types_pb2

            counts = self.loss_tracker.timestep_counts.astype("<i8", copy=False)
            summary = summary_pb2.Summary(
                value=[
                    summary_pb2.Summary.Value(
                        tag="timestep/distribution",
                        metadata=summary_pb2.SummaryMetadata(
                            data_class=summary_pb2.DATA_CLASS_TENSOR,
                            plugin_data=summary_pb2.SummaryMetadata.PluginData(
                                plugin_name="anima_timesteps",
                                content=b"1",
                            ),
                        ),
                        tensor=tensor_pb2.TensorProto(
                            dtype=types_pb2.DT_INT64,
                            tensor_shape=tensor_shape_pb2.TensorShapeProto(
                                dim=[tensor_shape_pb2.TensorShapeProto.Dim(size=_TIMESTEP_BINS)],
                            ),
                            tensor_content=counts.tobytes(),
                        ),
                    )
                ]
            )
            getter = getattr(self.writer, "_get_file_writer", None)
            file_writer = getter() if callable(getter) else getattr(self.writer, "file_writer", None)
            if file_writer is not None:
                file_writer.add_summary(summary, global_step=step)
            self._last_distribution_step = step
            self.loss_tracker.distribution_dirty = False
        except Exception as exc:
            self.logger.debug("Failed to write timestep distribution / 写入时间步分布失败: %s", exc)

    # ── 训练循环钩子 ──

    def start_run_control(
        self,
        *,
        metadata: Optional[dict[str, Any]],
        training_info: dict[str, Any],
        max_train_steps: int,
        num_train_epochs: int,
    ) -> None:
        self.run_control.start(
            self.cfg,
            metadata=metadata,
            training=training_info,
            max_train_steps=max_train_steps,
            num_train_epochs=num_train_epochs,
        )

    def on_batch_fetched(self, raw_batch: dict[str, Any], *, global_step: int) -> None:
        self.run_control.on_batch_fetched(raw_batch, global_step=global_step)

    def mark_batch_end(self) -> None:
        """在每个 microbatch 计算结束后重置数据等待计时点，避免 grad_accum > 1 时把计算耗时计入 data_wait。"""
        controller = getattr(self.run_control, "_controller", None)
        if (
            controller is not None
            and getattr(controller, "_first_step", None) is not None
            and not getattr(controller, "paused", False)
        ):
            controller._last_step_end = time.perf_counter()

    def observe_microbatch(self, per_sample_loss: Any, timesteps_1000: Any, raw_batch: dict[str, Any]) -> None:
        if not self.is_main_process:
            return
        self.loss_tracker.observe_samples(per_sample_loss, timesteps_1000)
        if per_sample_loss is not None:
            self.run_control.record_sample_losses(raw_batch, timesteps_1000, per_sample_loss)

    def on_step_end(
        self,
        *,
        global_step: int,
        epoch_zero_based: int,
        step_in_epoch: int,
        loss_value: Any,
        optimizer: Any,
        lr_scheduler: Any,
        grad_norm: Optional[float] = None,
        max_grad_norm: float = 0.0,
        lr_descriptions: Optional[Sequence[str]] = None,
        extra_scalars: Optional[dict[str, float]] = None,
    ) -> dict[str, float]:
        self._last_step = global_step
        scalars = self.loss_tracker.finalize_step(epoch_zero_based, step_in_epoch, loss_value)
        loss_float = scalars["loss/current"]
        scalars.update(self._collect_lr_scalars(optimizer, lr_scheduler, lr_descriptions))

        if self.log_grad_norm and grad_norm is not None and math.isfinite(float(grad_norm)):
            gn = float(grad_norm)
            scalars["train/grad_norm"] = gn
            if self.log_grad_clipped:
                scalars["train/grad_clipped"] = float(int(max_grad_norm > 0 and gn > max_grad_norm))

        if extra_scalars:
            scalars.update(extra_scalars)

        if self.progress_bar is not None:
            self.progress_bar.set_postfix({"avr_loss": f"{scalars['loss/average']:.4f}"}, refresh=False)
            self.progress_bar.update(1)

        if self.is_main_process:
            self._write_scalars(scalars, global_step)
            if (
                self.log_timestep_count
                and global_step > 0
                and global_step % _DISTRIBUTION_INTERVAL == 0
                and global_step != self._last_distribution_step
            ):
                self.write_timestep_distribution(global_step)
            self.run_control.on_step_end(
                global_step=global_step,
                loss=loss_float,
                average_loss=scalars["loss/average"],
                logs=scalars,
            )
        return scalars

    def on_epoch_end(self, *, epoch: int, global_step: int) -> dict[str, float]:
        scalars = self.loss_tracker.epoch_scalars()
        if self.is_main_process:
            self._write_scalars(scalars, epoch)
            self.write_timestep_distribution(global_step)
            self.run_control.on_epoch_end(
                global_step=global_step,
                average_loss=scalars.get("loss/epoch_average"),
            )
        return scalars

    def on_validation_end(
        self,
        *,
        mode: str,
        global_step: int,
        epoch: int,
        val_avg_loss: float,
    ) -> dict[str, float]:
        divergence = float(val_avg_loss) - self.loss_tracker.rolling.moving_average
        prefix = "loss/validation/step_" if mode == "step" else "loss/validation/epoch_"
        scalars = {
            f"{prefix}average": float(val_avg_loss),
            f"{prefix}divergence": float(divergence),
        }
        if self.is_main_process:
            step = global_step if mode == "step" else epoch
            self._write_scalars(scalars, step)
        return scalars

    def on_checkpoint_saved(self, path: str, *, step: int) -> None:
        if self.is_main_process:
            self.write_timestep_distribution(step)
            self.run_control.record_checkpoint(path, step=step)

    def on_state_saved(self, path: Optional[str], *, step: int) -> None:
        if self.is_main_process:
            self.run_control.record_state(path, step=step)

    def on_samples_saved(
        self,
        paths: list[str],
        *,
        step: int,
        epoch: Optional[int],
        current_epoch: Optional[int] = None,
        sample_records: Optional[dict[str, dict[str, Any]]] = None,
        expected: Optional[int] = None,
        status: Optional[str] = None,
    ) -> None:
        if not self.is_main_process:
            return
        if paths:
            self.run_control.record_samples(paths, step=step)
        if sample_records:
            try:
                from backend.monitor.sample_metadata import write_sample_batch

                self._sample_batch_counter += 1
                raw_session = os.environ.get("ANIMA_SAMPLE_SESSION", "")
                try:
                    session_num = int(raw_session)
                except ValueError:
                    session_num = int(time.time() * 1000)
                session = str(session_num)
                task_id = os.environ.get("ANIMA_TASK_ID", "amecore")
                expected_count = len(sample_records) if expected is None else int(expected)
                batch_status = (
                    status
                    if status is not None
                    else ("complete" if len(sample_records) >= expected_count else "failed")
                )
                batch = {
                    "id": f"{task_id}:{session}:{self.cfg.arch}:{epoch}:{step}:{self._sample_batch_counter}",
                    "order": session_num // 1000 + self._sample_batch_counter,
                    "step": step,
                    "epoch": epoch,
                    "current_epoch": current_epoch,
                    "expected": expected_count,
                    "status": batch_status,
                }
                write_sample_batch(Path(self.cfg.output_dir).resolve(), batch, sample_records)
            except Exception as exc:
                self.logger.debug("Sample metadata sidecar skipped / 跳过写入采样元数据: %s", exc)

    def flush(self) -> None:
        if self.writer is not None:
            self.writer.flush()

    def close(self, state: Optional[str] = "finished", *, error: Optional[BaseException] = None) -> None:
        if self.is_main_process:
            self.write_timestep_distribution(self._last_step)
        if self.writer is not None:
            try:
                self.writer.flush()
                self.writer.close()
            except Exception:
                pass
            self.writer = None
        if self.progress_bar is not None:
            try:
                self.progress_bar.close()
            except Exception:
                pass
            self.progress_bar = None
        if error is not None:
            state = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            controller = getattr(self.run_control, "_controller", None)
            if controller is not None and not getattr(controller, "_finished", False):
                lines = traceback.format_exception(type(error), error, error.__traceback__)
                controller._error = {
                    "type": type(error).__name__,
                    "message": str(error),
                    "traceback": "".join(lines).splitlines()[-30:],
                }
        self.run_control.finish(state or "finished")


def build_sample_png_info(params: dict[str, Any]) -> Any:
    """为预览 PNG 构造标准 parameters 元数据 chunk，无缝对接样本浏览器。"""
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_text("parameters", json.dumps(params, ensure_ascii=False, allow_nan=False))
    return info


__all__ = [
    "LossTracker",
    "TrainingObserver",
    "build_sample_png_info",
    "setup_training_logging",
]
