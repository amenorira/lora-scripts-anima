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
import json
import os
import subprocess
import sys
import threading
from typing import Any

_PROBE_SUBPROCESS_TIMEOUT = 30.0
_PROBE_COALESCE_TIMEOUT = 15.0
_WAVE2_MAX_DELAY = 3.5


def _parse_probe_json(stdout_bytes: bytes) -> dict[str, Any]:
    text = stdout_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError("Empty probe output")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        for line in reversed(text.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                data = json.loads(line)
                break
        else:
            raise
    if not isinstance(data, dict):
        raise ValueError("Probe output is not a JSON object")
    return data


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
        self._probe_task = asyncio.create_task(self._run_torch_probe(_waiter, probe_gen))
        self._io_task = asyncio.create_task(self._run_io_warmup())
        self._wave2_task = asyncio.create_task(self._run_wave2_shape_preview(bool(enable_tensorboard)))

    async def _run_torch_probe(self, waiter: Any, probe_gen: int) -> None:
        from backend.constants import REPO_ROOT
        from backend.log import log
        from backend.utils import accelerator, devices

        proc: subprocess.Popen[bytes] | None = None
        try:
            env = {**os.environ, "PYTHONUTF8": "1", "BITSANDBYTES_NOWELCOME": "1"}
            env.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
            kwargs: dict[str, Any] = {
                "cwd": REPO_ROOT, "env": env,
                "stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
            }
            if sys.platform == "win32":
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(
                [sys.executable, "-B", "-m", "backend.utils.accelerator", "--probe-json"],
                **kwargs,
            )
            self._probe_process = proc
            stdout_bytes, stderr_bytes = await asyncio.to_thread(
                proc.communicate, timeout=_PROBE_SUBPROCESS_TIMEOUT
            )
            if proc.returncode != 0:
                detail = stderr_bytes.decode("utf-8", errors="replace").strip()[-500:]
                raise RuntimeError(f"probe exited {proc.returncode}" + (f": {detail}" if detail else ""))

            payload = _parse_probe_json(stdout_bytes)
            runtime_report, capabilities = payload.get("runtime_report"), payload.get("capabilities")
            if not isinstance(runtime_report, dict) or not isinstance(capabilities, dict):
                raise ValueError("Probe JSON missing runtime_report or capabilities")
            if self._stopping:
                return

            # Publish both before setting _probe_done so waiters observe consistent state.
            devices.apply_torch_gpu_report(runtime_report)
            accelerator.apply_capabilities_snapshot(capabilities, expected_generation=probe_gen)
        except asyncio.CancelledError:
            await asyncio.to_thread(_terminate_process, proc)
            raise
        except Exception as exc:
            await asyncio.to_thread(_terminate_process, proc)
            if self._stopping:
                return
            log.warning(
                "Background Torch/GPU probe failed, falling back to local detection / "
                "后台 Torch/GPU 探测失败，已回退本地探测: %s",
                exc,
            )
            with suppress(Exception):
                await asyncio.to_thread(devices.check_torch_gpu)
        finally:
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
        probe_proc = self._probe_process
        for task in tasks:
            if not task.done():
                task.cancel()

        try:
            await tensorboard.stop()
        finally:
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            probe_proc = self._probe_process or probe_proc
            if probe_proc is not None:
                await asyncio.to_thread(_terminate_process, probe_proc)
                self._probe_process = None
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
