"""组合复用 vendor/sd-scripts/library/run_control.py 的实时控制与四文件协议桥接层。"""
from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any, Callable, Optional

from amecore.bridge import ensure_vendor_paths, sd_runtime
from amecore.config import TrainConfig


def get_command_error_type() -> type[Exception]:
    ensure_vendor_paths()
    from library.run_control import CommandError

    return CommandError


def resolve_run_dir(cfg: TrainConfig) -> Optional[str]:
    """无副作用解析运行控制目录，供所有 rank 一致判定路径（非主进程不会创建/写入控制文件）。"""
    if not cfg.run_control:
        return None
    env_dir = (os.environ.get("ANIMA_RUN_CONTROL_DIR") or "").strip()
    if env_dir:
        return env_dir
    ensure_vendor_paths()
    from library.run_control import get_run_dir

    return get_run_dir(cfg.to_namespace())


class RunControlBridge:
    """薄封装 RunController：负责 manifest.json / status.json / events.jsonl / loss.jsonl 及外部命令轮询。"""

    def __init__(self, controller: Any) -> None:
        self._controller = controller

    @classmethod
    def create(
        cls,
        cfg: TrainConfig,
        *,
        is_main_process: bool = True,
        status_interval: float = 1.0,
    ) -> "RunControlBridge":
        ensure_vendor_paths()
        from library.run_control import RunController

        if not cfg.run_control or not is_main_process:
            return cls(RunController(None, status_interval=status_interval))
        return cls(RunController(resolve_run_dir(cfg), status_interval=status_interval))

    @property
    def enabled(self) -> bool:
        return bool(self._controller.enabled)

    @property
    def run_dir(self) -> Optional[str]:
        return self._controller.run_dir

    @property
    def stop_requested(self) -> bool:
        return bool(self._controller.stop_requested)

    @property
    def paused(self) -> bool:
        return bool(self._controller.paused)

    def start(
        self,
        cfg: TrainConfig,
        *,
        metadata: Optional[dict[str, Any]] = None,
        training: Optional[dict[str, Any]] = None,
        max_train_steps: Optional[int] = None,
        num_train_epochs: Optional[int] = None,
    ) -> None:
        if not self.enabled:
            return
        ensure_vendor_paths()
        from library.run_control import build_manifest

        manifest = build_manifest(cfg.to_namespace(), metadata=metadata, training=training)
        manifest["engine"] = "amecore"
        manifest["arch"] = cfg.arch
        self._populate_preview_manifest(cfg, manifest)
        self._controller.start(
            manifest,
            max_train_steps=max_train_steps,
            num_train_epochs=num_train_epochs,
        )

    def _populate_preview_manifest(self, cfg: TrainConfig, manifest: dict[str, Any]) -> None:
        """对齐 sd_scripts_entry.py:gui_manifest 填充 preview_prompts / preview_defaults / manual_preview_cache。"""
        prompts: list[dict[str, Any]] = []
        defaults: dict[str, Any] = {
            "width": cfg.sample_width,
            "height": cfg.sample_height,
            "scale": cfg.sample_cfg,
            "sample_steps": cfg.sample_steps,
            "seed": cfg.sample_seed,
        }
        if cfg.sample_flow_shift is not None:
            defaults["flow_shift"] = cfg.sample_flow_shift

        if cfg.sample_prompts and Path(cfg.sample_prompts).is_file():
            try:
                entries = sd_runtime.load_sample_prompts(cfg.sample_prompts)
            except (OSError, ValueError):
                entries = []
            if entries:
                first = entries[0]
                for key in ("width", "height", "scale", "negative_prompt", "flow_shift", "seed"):
                    if key in first:
                        defaults[key] = first[key]
                if first.get("sample_steps"):
                    defaults["sample_steps"] = first["sample_steps"]
                manual_path = Path(self.run_dir) / "manual-preview.json" if self.run_dir else None
                if manual_path is not None and Path(cfg.sample_prompts).resolve() == manual_path.resolve():
                    manifest["manual_preview_cache"] = True
                    steps_env = os.environ.get("ANIMA_MANUAL_PREVIEW_STEPS", "")
                    if steps_env.isdecimal() and int(steps_env) > 0:
                        defaults["sample_steps"] = int(steps_env)
                else:
                    prompts = entries
        manifest["preview_defaults"] = defaults
        manifest["preview_prompts"] = prompts

    def finish(self, state: str = "finished") -> None:
        self._controller.finish(state)

    def on_epoch_start(self, *, epoch: int) -> None:
        self._controller.on_epoch_start(epoch=epoch)

    def on_batch_fetched(self, raw_batch: Optional[dict[str, Any]] = None, *, global_step: Optional[int] = None) -> None:
        self._controller.on_batch_fetched(raw_batch, global_step=global_step)

    def on_step_end(
        self,
        *,
        global_step: int,
        loss: Optional[float] = None,
        average_loss: Optional[float] = None,
        logs: Optional[dict[str, Any]] = None,
    ) -> None:
        if self.enabled and getattr(self._controller, "_started", False):
            progress = self._controller._status.get("progress")
            if isinstance(progress, dict):
                progress["metrics_step"] = global_step
                progress["metrics_time"] = time.time()
        self._controller.on_step_end(
            global_step=global_step,
            loss=loss,
            average_loss=average_loss,
            logs=logs,
        )

    def record_sample_losses(self, raw_batch: dict[str, Any], timesteps: Any, losses: Any) -> None:
        self._controller.record_sample_losses(raw_batch, timesteps, losses)

    def on_epoch_end(self, *, global_step: int, average_loss: Optional[float] = None) -> None:
        self._controller.on_epoch_end(global_step=global_step, average_loss=average_loss)

    def record_checkpoint(self, path: str, *, step: int) -> None:
        self._controller.record_checkpoint(path, step=step)

    def record_state(self, path: Optional[str], *, step: int) -> None:
        self._controller.record_state(path, step=step)

    def record_samples(self, paths: list[str], *, step: int) -> None:
        self._controller.record_samples(paths, step=step)

    def log_event(self, event: str, step: Optional[int] = None, **fields: Any) -> None:
        self._controller.log_event(event, step=step, **fields)

    def request_stop(self) -> None:
        self._controller.request_stop()

    def set_paused(self, paused: bool, *, step: int) -> Optional[float]:
        return self._controller.set_paused(paused, step=step)

    def wait_while_paused(self, handlers: dict[str, Callable[[dict], Optional[dict]]], *, step: int) -> None:
        self._controller.wait_while_paused(handlers, step=step)

    def disable_commands(self, reason: str) -> None:
        self._controller.disable_commands(reason)

    def resolve_command_data_path(self, relative_path: str) -> str:
        return self._controller.resolve_command_data_path(relative_path)

    def process_commands(
        self,
        handlers: dict[str, Callable[[dict], Optional[dict]]],
        *,
        step: int,
        only: Optional[list[str]] = None,
    ) -> None:
        self._controller.process_commands(handlers, step=step, only=only)


__all__ = ["RunControlBridge", "get_command_error_type", "resolve_run_dir"]
