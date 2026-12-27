"""Parallel background startup warm-up orchestrator.

Wave 1 (concurrent after server binds):
  - TensorBoard subprocess
  - One-shot Torch/CUDA/ROCm probe subprocess (exits immediately -> 0 MB VRAM residual)
  - IO warm-ups: training history scan, HF mirror endpoint selection, git version calibration
Wave 2 (staggered):
  - Shape preview CPU worker after TensorBoard settles or 3.5s elapses (whichever comes first)
"""
from __future__ import annotations

import asyncio
from contextlib import suppress
import os
import subprocess
import threading
from typing import Any

_PROBE_SUBPROCESS_TIMEOUT = 30.0
_PROBE_COALESCE_TIMEOUT = 32.0
_WAVE2_MAX_DELAY = 3.5


def _terminate_process(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    with suppress(Exception):
        from backend.tasks import kill_proc_tree

        kill_proc_tree(proc.pid)
        proc.wait(timeout=2.0)
        return
    with suppress(OSError, subprocess.TimeoutExpired):
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)


def _calibrate_git_version() -> str | None:
    from backend import launch_utils
    from backend.constants import REPO_ROOT
    from tools.startup_fastpath import read_cached_git_version, record_git_version_cache

    if not (REPO_ROOT / ".git").exists():
        return None
    cached = read_cached_git_version(REPO_ROOT)
    if cached:
        os.environ["ANIMA_VERSION"] = cached
        return cached
    version = launch_utils.git_tag(str(REPO_ROOT))
    if version and version != "<none>":
        record_git_version_cache(REPO_ROOT, version)
        os.environ["ANIMA_VERSION"] = version
        return version
    return None


class StartupWarmupManager:
    """Own post-READY parallel warm-up tasks and guarantee clean shutdown."""

    def __init__(self) -> None:
        self._started = False
        self._stopping = False
        self._probe_task: asyncio.Task[None] | None = None
        self._io_task: asyncio.Task[None] | None = None
        self._wave2_task: asyncio.Task[None] | None = None
        self._probe_lock = threading.Lock()
        self._probe_cancel: threading.Event | None = None
        self._probe_process: subprocess.Popen[bytes] | None = None
        self._probe_done = threading.Event()
        self._probe_waiter = None

    def start(self, enable_tensorboard: bool = True, tensorboard_port: int = 0) -> None:
        """Start Wave 1 and Wave 2 warm-up tasks (idempotent while active)."""
        if self._started:
            return
        from backend.tensorboard.service import service as tensorboard
        from backend.utils import accelerator

        self._started = True
        self._stopping = False
        cancelled = threading.Event()
        with self._probe_lock:
            self._probe_cancel = cancelled
            self._probe_process = None
        self._probe_done = threading.Event()
        loop = asyncio.get_running_loop()
        done_event = self._probe_done

        def _waiter(timeout: float | None = _PROBE_COALESCE_TIMEOUT) -> bool:
            try:
                if asyncio.get_running_loop() is loop:
                    return done_event.is_set()
            except RuntimeError:
                pass
            return done_event.wait(timeout)

        self._probe_waiter = _waiter
        probe_gen = accelerator.register_pending_probe(_waiter, timeout=_PROBE_COALESCE_TIMEOUT)

        tensorboard.start(enabled=enable_tensorboard, port=tensorboard_port)
        self._probe_task = asyncio.create_task(self._run_torch_probe(_waiter, probe_gen, cancelled))
        self._io_task = asyncio.create_task(self._run_io_warmup())
        self._wave2_task = asyncio.create_task(self._run_wave2_shape_preview(bool(enable_tensorboard)))

    def _take_probe_process(self, *, cancel: bool = False, expected: threading.Event | None = None) -> subprocess.Popen[bytes] | None:
        with self._probe_lock:
            if cancel and self._probe_cancel is not None:
                self._probe_cancel.set()
            if expected is not None and expected.is_set():
                return None
            proc = self._probe_process
            self._probe_process = None
            return proc

    async def _run_torch_probe(self, waiter: Any, probe_gen: int, cancelled: threading.Event) -> None:
        from backend.log import log
        from backend.utils import accelerator, devices

        def _track(proc: subprocess.Popen[bytes] | None) -> None:
            kill_now: subprocess.Popen[bytes] | None = None
            with self._probe_lock:
                if cancelled.is_set():
                    kill_now = proc
                else:
                    self._probe_process = proc
            if kill_now is not None:
                _terminate_process(kill_now)

        try:
            runtime_report, capabilities, hw_fp = await asyncio.to_thread(
                accelerator.run_probe_subprocess,
                popen=subprocess.Popen,
                on_spawn=_track,
                timeout=_PROBE_SUBPROCESS_TIMEOUT,
            )
            if self._stopping or cancelled.is_set():
                return
            # Commit capabilities first so devices never accepts a stale generation report.
            if accelerator.apply_capabilities_snapshot(
                capabilities, expected_generation=probe_gen, hw_fp=hw_fp
            ):
                devices.apply_torch_gpu_report(runtime_report, generation=probe_gen)
        except asyncio.CancelledError:
            await asyncio.to_thread(_terminate_process, self._take_probe_process(cancel=True))
            raise
        except Exception as exc:
            await asyncio.to_thread(_terminate_process, self._take_probe_process())
            if self._stopping or cancelled.is_set():
                return
            log.warning(
                "Background Torch/GPU probe failed, falling back to local detection / "
                "后台 Torch/GPU 探测失败，已回退本地探测: %s",
                exc,
            )
            with suppress(Exception):
                await asyncio.to_thread(devices.check_torch_gpu)
        finally:
            with self._probe_lock:
                if self._probe_cancel is cancelled:
                    self._probe_process = None
            accelerator.unregister_pending_probe(waiter)
            self._probe_done.set()

    async def _run_io_warmup(self) -> None:
        from backend.log import log
        from backend.monitor import history
        from tools import network_mirror

        results = await asyncio.gather(
            asyncio.to_thread(history.scan_history, refresh=True),
            asyncio.to_thread(network_mirror.warm_up_hf_endpoint),
            asyncio.to_thread(_calibrate_git_version),
            return_exceptions=True,
        )
        for name, result in zip(("history", "hf endpoint", "git version"), results):
            if isinstance(result, Exception):
                log.warning("Startup cache warm-up failed / 启动缓存预热失败 (%s): %s", name, result)

    async def _run_wave2_shape_preview(self, enable_tensorboard: bool) -> None:
        from backend.tensorboard.service import service as tensorboard
        from backend.training import shape_preview

        if enable_tensorboard:
            await tensorboard.wait_ready(timeout=_WAVE2_MAX_DELAY)
        if not self._stopping:
            await shape_preview.warm_up()

    async def stop(self) -> None:
        """Cancel all warm-up tasks, terminate any active probe, and stop services cleanly."""
        from backend.tensorboard.service import service as tensorboard
        from backend.training import shape_preview
        from backend.utils import accelerator

        self._stopping = True
        tasks = [t for t in (self._wave2_task, self._probe_task, self._io_task) if t is not None]
        waiter = self._probe_waiter
        probe_proc = self._take_probe_process(cancel=True)
        for task in tasks:
            if not task.done():
                task.cancel()

        try:
            await tensorboard.stop()
        finally:
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            probe_proc = self._take_probe_process(cancel=True) or probe_proc
            if probe_proc is not None:
                await asyncio.to_thread(_terminate_process, probe_proc)
            if waiter is not None:
                accelerator.unregister_pending_probe(waiter)
            self._probe_done.set()
            try:
                shape_preview.close_preview_pool()
            finally:
                self._started = False
                self._stopping = False
                self._probe_task = self._io_task = self._wave2_task = self._probe_waiter = None


warmup_manager = StartupWarmupManager()
