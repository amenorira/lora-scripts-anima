"""Unit tests for parallel startup warm-up, device/capability coalescing, and TensorBoard caching/proxy."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack, closing
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch
import zipfile

from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx

import backend.constants as constants
from backend.log import log as app_log
from backend.server import proxy
from backend.tensorboard import assets as tb_assets
from backend.tensorboard.service import TensorBoardService
from backend.utils import accelerator, devices
from backend.server.startup_warmup import StartupWarmupManager

_RTX4090_GPU = {
    "index": 0, "name": "NVIDIA GeForce RTX 4090", "pci_bus_id": 10,
    "memory_gb": 24, "vram_mib": 24576, "arch": "sm_89",
    "is_integrated": False, "major": 8, "minor": 9, "cores": 128,
}
_IGPU = {
    "index": 1, "name": "AMD Radeon(TM) Graphics", "pci_bus_id": 4,
    "memory_gb": 1, "vram_mib": 1024, "arch": "gfx1036",
    "is_integrated": True, "major": 10, "minor": 3, "cores": 8,
}


def _sample_probe_payload() -> dict:
    return {
        "runtime_report": {
            "torch_version": "2.12.1+cu130", "cuda_available": True,
            "backend": "CUDA 13.0", "backend_type": "cuda", "vendor": "nvidia",
            "cuda_version": "13.0", "cudnn_version": 92000, "profile_mismatch": None,
            "gpus": [_RTX4090_GPU],
        },
        "capabilities": {
            "vendor": "nvidia", "backend": "cuda", "backend_version": "13.0",
            "backend_label": "CUDA 13.0", "platform": "win32",
            "torch_version": "2.12.1+cu130", "torch_device_type": "cuda",
            "visible_devices_env": "CUDA_VISIBLE_DEVICES",
            "gpus": [{k: _RTX4090_GPU[k] for k in ("index", "name", "memory_gb", "arch", "is_integrated")}],
            "capabilities": {"bf16": True},
        },
    }


class DeviceReportAndCoalescingTests(unittest.TestCase):
    def setUp(self) -> None:
        devices.clear_torch_gpu_cache()
        accelerator.clear_accelerator_cache()
        self.addCleanup(devices.clear_torch_gpu_cache)
        self.addCleanup(accelerator.clear_accelerator_cache)

    def test_apply_report_mutates_in_place_sorts_discrete_first_and_reuses_cache(self) -> None:
        alias = devices.printable_devices
        report = {**_sample_probe_payload()["runtime_report"], "gpus": [_IGPU, _RTX4090_GPU]}
        devices.apply_torch_gpu_report(report)

        self.assertIs(alias, devices.printable_devices)
        self.assertEqual(alias, [
            "GPU 0: NVIDIA GeForce RTX 4090 (24 GB)",
            "GPU 1: AMD Radeon(TM) Graphics (1 GB)",
        ])
        self.assertEqual(devices.default_gpu_index(), 0)
        with patch.object(devices, "_probe_torch_gpu", side_effect=AssertionError("must not probe")):
            self.assertEqual(devices.query_torch_gpu_report()["backend"], "CUDA 13.0")

    def test_wait_for_probe_coalesces_and_logs_cpu_warnings(self) -> None:
        started, release = threading.Event(), threading.Event()
        waiter = lambda timeout=None: (started.set(), release.wait(timeout))[1]
        accelerator.register_pending_probe(waiter)

        out: list[dict | None] = []
        worker = threading.Thread(target=lambda: out.append(devices.wait_for_probe(timeout=5.0)))
        worker.start()
        self.assertTrue(started.wait(2.0))

        cpu_report = {"torch_version": "2.12.1+cpu", "cuda_available": False, "backend": "CPU", "backend_type": "cpu", "vendor": "cpu", "gpus": []}
        with self.assertLogs(app_log, level="WARNING") as logs:
            devices.apply_torch_gpu_report(cpu_report)
        accelerator.unregister_pending_probe(waiter)
        release.set()
        worker.join(timeout=5.0)

        self.assertEqual(out[0]["torch_version"], "2.12.1+cpu")
        self.assertIn("Torch is not able to use GPU", "\n".join(logs.output))


class TensorBoardAssetsCacheAndProxyTests(unittest.TestCase):
    def test_assets_zip_disk_cache_hits_and_recovers_from_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(constants, "CACHE_DIR", Path(tmp)):
            stale = Path(tmp) / "tensorboard" / "assets-oldversion.zip"
            stale.parent.mkdir(parents=True, exist_ok=True)
            stale.write_bytes(b"stale")

            first_bytes = tb_assets.build_assets_provider("/tensorboard")().read()
            cache_path = tb_assets._assets_cache_path("/tensorboard")
            self.assertTrue(cache_path.is_file())
            self.assertFalse(stale.exists())

            with patch("tensorboard.assets.get_default_assets_zip_provider", side_effect=AssertionError("must hit cache")):
                second_bytes = tb_assets.build_assets_provider("/tensorboard")().read()
            self.assertEqual(first_bytes, second_bytes)
            self.assertNotEqual(cache_path, tb_assets._assets_cache_path("/proxy/12333/tensorboard"))

            cache_path.write_bytes(b"corrupted-not-a-zip")
            rebuilt = tb_assets.build_assets_provider("/tensorboard")().read()
            with zipfile.ZipFile(io.BytesIO(first_bytes)) as z1, zipfile.ZipFile(io.BytesIO(rebuilt)) as z2:
                self.assertEqual(z1.namelist(), z2.namelist())
                for member in ("index.html", "index.js", "anima-theme.css", "anima-theme.js"):
                    self.assertEqual(z1.read(member), z2.read(member))

    def test_write_cached_bundle_absorbs_unlink_oserror_on_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "tensorboard" / "assets-test.zip"
            with patch("backend.tensorboard.assets.os.replace", side_effect=PermissionError("locked")), \
                 patch.object(Path, "unlink", side_effect=PermissionError("still locked")):
                tb_assets._write_cached_bundle(cache_path, b"bundle-bytes")

    def test_proxy_coalesces_starting_tensorboard_and_falls_back_to_503(self) -> None:
        app = FastAPI()
        app.include_router(proxy.router)
        fake_client = httpx.AsyncClient(
            base_url="http://127.0.0.1:6006/",
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, stream=httpx.ByteStream(f"ok:{req.url.path}".encode()))
            ),
        )
        svc = TensorBoardService()
        svc.state = "starting"

        async def settle_soon(timeout: float = 1.5) -> str:
            svc.state, svc.client = "ready", fake_client
            return "ready"

        with patch.object(proxy, "service", svc), \
             patch.object(svc, "wait_ready", side_effect=settle_soon) as wait_mock, \
             closing(TestClient(app)) as client:
            resp = client.get("/tensorboard/data/environment")
        wait_mock.assert_called_once_with(timeout=1.5)
        self.assertEqual((resp.status_code, resp.text), (200, "ok:/tensorboard/data/environment"))

        svc2 = TensorBoardService()
        svc2.state = "starting"

        async def still_starting(timeout: float = 1.5) -> str:
            return "starting"

        with patch.object(proxy, "service", svc2), \
             patch.object(svc2, "wait_ready", side_effect=still_starting), \
             closing(TestClient(app)) as client:
            page = client.get("/tensorboard/")
            self.assertEqual(page.status_code, 503)
            self.assertIn('http-equiv="refresh" content="1"', page.text)
            self.assertEqual(client.get("/tensorboard/data/environment").status_code, 503)

        # Subpath proxy (root_path) must also return the HTML auto-refresh waiting page.
        with patch.object(proxy, "service", svc2), \
             patch.object(svc2, "wait_ready", side_effect=still_starting), \
             closing(TestClient(app, root_path="/proxy/12333")) as sub_client:
            sub_page = sub_client.get("/tensorboard/")
            self.assertEqual(sub_page.status_code, 503)
            self.assertIn('http-equiv="refresh" content="1"', sub_page.text)

    def test_tensorboard_service_wait_ready_wakes_on_settlement(self) -> None:
        async def exercise():
            svc = TensorBoardService()
            self.assertEqual(await svc.wait_ready(timeout=0.5), "disabled")
            svc.state, svc._ready_event = "starting", asyncio.Event()

            async def flip():
                await asyncio.sleep(0.02)
                svc.state = "ready"
                svc._notify_settled()

            task = asyncio.create_task(flip())
            self.assertEqual(await svc.wait_ready(timeout=2.0), "ready")
            await task

        asyncio.run(exercise())

    def test_initial_reload_wsgi_gate_passes_assets_and_holds_data_until_ready(self) -> None:
        from backend.tensorboard.service import (
            _is_gated_data_path,
            _order_initial_runs,
            _read_selected_runs,
            _wrap_wsgi_initial_reload,
        )

        for prefix in ("/tensorboard", "/data/app/tensorboard"):
            self.assertFalse(_is_gated_data_path(f"{prefix}/", prefix))
            self.assertFalse(_is_gated_data_path(f"{prefix}/index.js", prefix))
            self.assertFalse(_is_gated_data_path(f"{prefix}/anima-theme.css", prefix))
            self.assertFalse(_is_gated_data_path(f"{prefix}/data/environment", prefix))
            self.assertFalse(_is_gated_data_path(f"{prefix}/data/anima_reload_state", prefix))
            self.assertFalse(_is_gated_data_path(f"{prefix}/data/plugin/anima_timesteps/index.js", prefix))
            self.assertTrue(_is_gated_data_path(f"{prefix}/data/plugins_listing", prefix))
            self.assertTrue(_is_gated_data_path(f"{prefix}/experiment/default/data/runs", prefix))
            self.assertTrue(_is_gated_data_path(f"{prefix}/experiment/default/data/plugin/timeseries/tags", prefix))
            self.assertTrue(_is_gated_data_path(f"{prefix}/data/plugin/anima_timesteps/runs", prefix))

        priority_done = threading.Event()
        full_done = threading.Event()
        seen: list[tuple[str, bool]] = []

        def inner(environ, _start_response):
            seen.append((environ["PATH_INFO"], priority_done.is_set()))
            return [b"ok"]

        gated = _wrap_wsgi_initial_reload(inner, "/tensorboard", priority_done, full_done)
        # Environment & reload state probe never block.
        self.assertEqual(gated({"PATH_INFO": "/tensorboard/data/environment"}, None), [b"ok"])
        self.assertEqual(seen[-1], ("/tensorboard/data/environment", False))

        captured_headers: list = []
        state_body = b"".join(
            gated(
                {"PATH_INFO": "/tensorboard/data/anima_reload_state"},
                lambda status, hdrs: captured_headers.append((status, dict(hdrs))),
            )
        )
        self.assertEqual(json.loads(state_body), {"complete": False})
        self.assertEqual(captured_headers[-1][1]["Cache-Control"], "no-store")

        # Data requests block until priority_done is set.
        data_done = threading.Event()
        worker = threading.Thread(
            target=lambda: (
                gated({"PATH_INFO": "/tensorboard/experiment/default/data/plugin/timeseries/tags"}, None),
                data_done.set(),
            )
        )
        worker.start()
        self.assertFalse(data_done.wait(0.05))
        priority_done.set()
        self.assertTrue(data_done.wait(2.0))
        worker.join(timeout=2.0)
        self.assertEqual(seen[-1], ("/tensorboard/experiment/default/data/plugin/timeseries/tags", True))

        full_done.set()
        done_body = b"".join(gated({"PATH_INFO": "/tensorboard/data/anima_reload_state"}, lambda *_: None))
        self.assertEqual(json.loads(done_body), {"complete": True})

        # Checked runs from ui_state.json sort ahead of unchecked runs, then newest mtime.
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp)
            sel_json = json.dumps({"version": 1, "experiments": {"default": {"default/run_b\\log": True, "default/run_a\\log": False}}})
            (cfg / "ui_state.json").write_text(
                json.dumps({"version": 1, "entries": {"anima-tensorboard-settings": {"tb-run-selection": sel_json}}}),
                encoding="utf-8",
            )
            selected = _read_selected_runs(cfg)
            self.assertIn("run_b\\log", selected)
            self.assertNotIn("run_a\\log", selected)

            ordered, present = _order_initial_runs(
                [("run_a\\log", 1), ("run_b\\log", 2), ("run_c\\log", 3)],
                {},
                selected,
            )
            self.assertEqual(present, {"run_b\\log"})
            self.assertEqual(ordered[0][0], "run_b\\log")


class StartupWarmupManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        devices.clear_torch_gpu_cache()
        accelerator.clear_accelerator_cache()
        self.addCleanup(devices.clear_torch_gpu_cache)
        self.addCleanup(accelerator.clear_accelerator_cache)

    def test_wave1_parallel_probe_wave2_stagger_and_clean_stop(self) -> None:
        events: list[str] = []
        tb_ready, shape_started = asyncio.Event(), asyncio.Event()
        fake_proc = MagicMock(returncode=0)
        fake_proc.poll.return_value = 0
        fake_proc.communicate.return_value = (json.dumps(_sample_probe_payload()).encode("utf-8"), b"")

        async def fake_wait_ready(timeout: float = 1.5) -> str:
            await tb_ready.wait()
            events.append("tb_ready")
            return "ready"

        async def fake_shape_warm_up() -> None:
            events.append("shape_start")
            shape_started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                events.append("shape_cancelled")
                raise

        async def fake_tb_stop() -> None:
            events.append("tb_stop")

        async def exercise() -> None:
            from backend.monitor import history
            from backend.tensorboard import service as tb_mod
            from backend.training import shape_preview
            from tools import network_mirror

            mgr = StartupWarmupManager()
            with patch.object(tb_mod.service, "start", side_effect=lambda **_: events.append("tb_start")), \
                 patch.object(tb_mod.service, "wait_ready", side_effect=fake_wait_ready), \
                 patch.object(tb_mod.service, "stop", side_effect=fake_tb_stop), \
                 patch("backend.server.startup_warmup.subprocess.Popen", return_value=fake_proc) as popen_mock, \
                 patch.object(history, "scan_history", side_effect=lambda **_: events.append("history")), \
                 patch.object(network_mirror, "warm_up_hf_endpoint", side_effect=lambda: events.append("hf")), \
                 patch("backend.server.startup_warmup._calibrate_git_version", side_effect=lambda: events.append("git")), \
                 patch.object(shape_preview, "warm_up", side_effect=fake_shape_warm_up), \
                 patch.object(shape_preview, "close_preview_pool", side_effect=lambda: events.append("close_pool")):
                mgr.start(enable_tensorboard=True, tensorboard_port=0)
                mgr.start(enable_tensorboard=True, tensorboard_port=0)  # idempotent

                await asyncio.wait_for(asyncio.shield(mgr._probe_task), timeout=5.0)
                self.assertEqual(popen_mock.call_count, 1)
                self.assertNotIn("shape_start", events)
                self.assertEqual(devices.printable_devices, ["GPU 0: NVIDIA GeForce RTX 4090 (24 GB)"])
                with patch.object(accelerator, "_probe_capabilities", side_effect=AssertionError("must use cache")):
                    self.assertEqual(accelerator.get_accelerator_capabilities()["backend_label"], "CUDA 13.0")

                tb_ready.set()
                await asyncio.wait_for(shape_started.wait(), timeout=2.0)
                await mgr.stop()

        asyncio.run(exercise())
        for item in ("tb_start", "history", "hf", "git", "tb_stop"):
            self.assertIn(item, events)
        self.assertLess(events.index("tb_ready"), events.index("shape_start"))
        self.assertLess(events.index("shape_cancelled"), events.index("close_pool"))

    def test_probe_subprocess_failure_logs_warning_and_falls_back(self) -> None:
        fake_proc = MagicMock(returncode=1)
        fake_proc.poll.return_value = 1
        fake_proc.communicate.return_value = (b"", b"simulated crash")
        fallback_report = {"torch_version": None, "backend": "CPU", "backend_type": "cpu", "vendor": "cpu", "gpus": []}

        async def noop_async(*_a, **_kw):
            return "disabled"

        async def exercise() -> None:
            from backend.monitor import history
            from backend.tensorboard import service as tb_mod
            from backend.training import shape_preview
            from tools import network_mirror

            mgr = StartupWarmupManager()
            with patch.object(tb_mod.service, "start"), \
                 patch.object(tb_mod.service, "wait_ready", side_effect=noop_async), \
                 patch.object(tb_mod.service, "stop", side_effect=noop_async), \
                 patch("backend.server.startup_warmup.subprocess.Popen", return_value=fake_proc), \
                 patch.object(history, "scan_history"), \
                 patch.object(network_mirror, "warm_up_hf_endpoint"), \
                 patch("backend.server.startup_warmup._calibrate_git_version"), \
                 patch.object(shape_preview, "warm_up", side_effect=noop_async), \
                 patch.object(shape_preview, "close_preview_pool"), \
                 patch.object(devices, "check_torch_gpu", return_value=fallback_report) as fallback_mock, \
                 self.assertLogs(app_log, level="WARNING") as logs:
                mgr.start(enable_tensorboard=False, tensorboard_port=0)
                await asyncio.wait_for(asyncio.shield(mgr._probe_task), timeout=5.0)
                await mgr.stop()

            fallback_mock.assert_called_once()
            self.assertIn("simulated crash", "\n".join(logs.output))

        asyncio.run(exercise())

    def test_calibrate_git_version_uses_and_updates_fastpath_cache(self) -> None:
        from backend import launch_utils
        from backend.server.startup_warmup import _calibrate_git_version
        from tools import startup_fastpath as sf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sha = "08b16647" + "0" * 32
            (root / ".git" / "refs" / "heads").mkdir(parents=True)
            (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (root / ".git" / "refs" / "heads" / "main").write_text(sha + "\n", encoding="utf-8")
            (root / "VERSION").write_text("27.101.7a521\n", encoding="utf-8")

            with patch.object(constants, "REPO_ROOT", root), \
                 patch.dict(os.environ, {}, clear=False):
                # 1) 命中与 VERSION 一致的快启动缓存时，不启动 git 子进程
                launch_utils._GIT_TAG_CACHE.pop(str(root), None)
                sf.record_git_version_cache(root, "v27.101.7a521-1-g08b16647")
                with patch.object(launch_utils, "git_tag", side_effect=AssertionError("must hit cache")):
                    self.assertEqual(_calibrate_git_version(), "v27.101.7a521-1-g08b16647")
                    self.assertEqual(os.environ.get("ANIMA_VERSION"), "v27.101.7a521-1-g08b16647")

                # 2) 冷缓存且 git describe 因 --no-tags 返回旧 tag 时，必须按 VERSION 校准后再写缓存和 ANIMA_VERSION
                launch_utils._GIT_TAG_CACHE.pop(str(root), None)
                sf.record_git_version_cache(root, "v27.101.00001-7-g08b16647")
                with patch.object(launch_utils, "git_tag", return_value="v27.101.00001-7-g08b16647"):
                    self.assertEqual(_calibrate_git_version(), "v27.101.7a521-g08b16647")
                self.assertEqual(sf.read_cached_git_version(root), "v27.101.7a521-g08b16647")
                self.assertEqual(os.environ.get("ANIMA_VERSION"), "v27.101.7a521-g08b16647")

    def test_terminate_process_absorbs_second_timeout_after_kill(self) -> None:
        from backend.server.startup_warmup import _terminate_process

        proc = MagicMock()
        proc.poll.return_value = None
        proc.wait.side_effect = subprocess.TimeoutExpired(cmd="probe", timeout=2.0)
        _terminate_process(proc)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        self.assertEqual(proc.wait.call_count, 2)

    def test_terminate_process_uses_kill_proc_tree_and_cleans_real_venv_tree(self) -> None:
        import psutil
        from backend.server.startup_warmup import _terminate_process

        # 1) Prefers kill_proc_tree when alive and skips redundant terminate/kill.
        proc = MagicMock(pid=12345)
        proc.poll.return_value = None
        proc.wait.return_value = 0
        with patch("backend.tasks.kill_proc_tree") as kill_tree:
            _terminate_process(proc)
        kill_tree.assert_called_once_with(12345)
        proc.wait.assert_called_once_with(timeout=2.0)
        proc.terminate.assert_not_called()
        proc.kill.assert_not_called()

        # 2) Falls back to terminate() when kill_proc_tree fails.
        proc2 = MagicMock(pid=12346)
        proc2.poll.return_value = None
        proc2.wait.return_value = 0
        with patch("backend.tasks.kill_proc_tree", side_effect=RuntimeError("boom")):
            _terminate_process(proc2)
        proc2.terminate.assert_called_once()
        proc2.wait.assert_called_once_with(timeout=2.0)
        proc2.kill.assert_not_called()

        # 3) Real subprocess (including Windows venv outer stub + inner python.exe) exits completely.
        kwargs: dict = {
            "cwd": constants.REPO_ROOT,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        real_proc = subprocess.Popen(
            [sys.executable, "-B", "-c", "import os, threading; print(os.getpid(), flush=True); threading.Event().wait()"],
            **kwargs,
        )
        inner_ps = None
        try:
            line = real_proc.stdout.readline().decode("utf-8").strip()
            self.assertTrue(line.isdigit(), f"unexpected child pid output: {line!r}")
            inner_ps = psutil.Process(int(line))
            self.assertTrue(inner_ps.is_running())
            _terminate_process(real_proc)
            self.assertIsNotNone(real_proc.poll())
            _, alive = psutil.wait_procs([inner_ps], timeout=2.0)
            self.assertEqual(alive, [], "inner python process survived _terminate_process")
        finally:
            _cleanup_test_proc(real_proc, inner_ps)


def _cleanup_test_proc(proc: subprocess.Popen, inner_ps=None) -> None:
    import psutil
    from backend.tasks import kill_proc_tree

    if proc.stdin is not None:
        proc.stdin.close()
    if proc.poll() is None:
        try:
            kill_proc_tree(proc.pid)
        except Exception:
            proc.kill()
        proc.wait(timeout=2.0)
    if inner_ps is not None and inner_ps.is_running():
        try:
            inner_ps.kill()
        except psutil.NoSuchProcess:
            pass
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            stream.close()


def _drive_coroutine_sync(coro, *patch_targets: str):
    async def _sync_to_thread(func, /, *args, **kwargs):
        return func(*args, **kwargs)

    with ExitStack() as stack:
        for target in patch_targets:
            stack.enter_context(patch(target, side_effect=_sync_to_thread))
        try:
            coro.send(None)
        except StopIteration as stop:
            return stop.value
        raise AssertionError("Coroutine unexpectedly yielded")


class TensorBoardLifecycleTests(unittest.TestCase):
    def test_stdin_watcher_exits_real_subprocess_tree_on_pipe_close(self) -> None:
        import psutil

        env = os.environ.copy()
        env["ANIMA_TB_WATCH_STDIN"] = "1"
        popen_kwargs: dict = {
            "cwd": constants.REPO_ROOT,
            "env": env,
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        # 1) Child stays alive while stdin write end stays open, then outer stub + inner python
        #    both exit immediately once parent closes stdin (or dies).
        child_code = (
            "import os, sys, threading; "
            "from backend.tensorboard.service import _start_parent_stdin_watcher; "
            "watcher = _start_parent_stdin_watcher(); "
            "assert watcher is not None and watcher.daemon; "
            "import numpy; "
            "print(os.getpid(), flush=True); "
            "threading.Event().wait()"
        )
        proc = subprocess.Popen([sys.executable, "-B", "-c", child_code], **popen_kwargs)
        inner_ps = None
        try:
            line = proc.stdout.readline().decode("utf-8").strip()
            if not line.isdigit():
                self.fail(f"unexpected child output: {line!r}, stderr={proc.stderr.read()!r}")
            inner_ps = psutil.Process(int(line))
            time.sleep(0.15)
            self.assertIsNone(proc.poll())
            self.assertTrue(inner_ps.is_running())

            proc.stdin.close()
            self.assertEqual(proc.wait(timeout=3.0), 0)
            _, alive = psutil.wait_procs([inner_ps], timeout=2.0)
            self.assertEqual(alive, [], "inner python process survived stdin EOF")
        finally:
            _cleanup_test_proc(proc, inner_ps)

        # 2) Parent closing stdin before child finishes startup still triggers immediate exit.
        early_code = (
            "import time; "
            "from backend.tensorboard.service import _start_parent_stdin_watcher; "
            "_start_parent_stdin_watcher(); "
            "time.sleep(30)"
        )
        early_proc = subprocess.Popen([sys.executable, "-B", "-c", early_code], **popen_kwargs)
        try:
            early_proc.stdin.close()
            self.assertEqual(early_proc.wait(timeout=5.0), 0)
        finally:
            _cleanup_test_proc(early_proc)

        # 3) Normal child exit while stdin stays open preserves exit code without shutdown lock crash.
        normal_code = (
            "import sys, time; "
            "from backend.tensorboard.service import _start_parent_stdin_watcher; "
            "_start_parent_stdin_watcher(); "
            "time.sleep(0.1); "
            "sys.exit(2)"
        )
        normal_proc = subprocess.Popen([sys.executable, "-B", "-c", normal_code], **popen_kwargs)
        try:
            self.assertEqual(normal_proc.wait(timeout=5.0), 2)
            self.assertEqual(normal_proc.stderr.read(), b"")
        finally:
            _cleanup_test_proc(normal_proc)

    def test_stdin_watcher_disabled_when_env_unset_and_start_sets_pipe_env(self) -> None:
        from backend.tensorboard.service import _start_parent_stdin_watcher

        # 1) Unset env + DEVNULL stdin must not trigger premature exit, and module load must not import psutil.
        env = os.environ.copy()
        env.pop("ANIMA_TB_WATCH_STDIN", None)
        child_code = (
            "import sys, time; "
            "import backend.tensorboard.service as tb_svc; "
            "import backend.server.startup_warmup; "
            "assert 'psutil' not in sys.modules; "
            "assert tb_svc._start_parent_stdin_watcher() is None; "
            "time.sleep(0.15); "
            "print('alive', flush=True)"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", child_code],
            cwd=constants.REPO_ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "alive")

        with patch.dict(os.environ, {"ANIMA_TB_WATCH_STDIN": "0"}):
            self.assertIsNone(_start_parent_stdin_watcher())

        # 2) _start() passes stdin=PIPE and ANIMA_TB_WATCH_STDIN="1" without mutating os.environ.
        captured: dict = {}

        def fake_popen(_cmd, **kwargs):
            captured.update(kwargs)
            raise RuntimeError("stop-after-capture")

        svc = TensorBoardService()
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(os.environ, {}, clear=False), \
             patch("backend.tensorboard.service.CACHE_DIR", Path(tmp)), \
             patch("backend.tensorboard.service.subprocess.Popen", side_effect=fake_popen), \
             self.assertLogs(app_log, level="WARNING"):
            os.environ.pop("ANIMA_TB_WATCH_STDIN", None)
            _drive_coroutine_sync(
                svc._start(0, tmp, Path(tmp) / "tb.log"),
                "backend.tensorboard.service.asyncio.to_thread",
            )
            self.assertNotIn("ANIMA_TB_WATCH_STDIN", os.environ)
        self.assertIs(captured.get("stdin"), subprocess.PIPE)
        self.assertEqual(captured.get("env", {}).get("ANIMA_TB_WATCH_STDIN"), "1")

    def test_cleanup_closes_stdin_gracefully_and_falls_back_to_kill_proc_tree(self) -> None:
        # 1) Graceful EOF exit: closes stdin first, waits, never invokes kill_proc_tree or kill().
        events: list[str] = []
        state = {"rc": None}
        proc = MagicMock(pid=43210)
        proc.stdin = MagicMock()
        proc.stdin.close.side_effect = lambda: events.append("stdin.close")
        proc.poll.side_effect = lambda: state["rc"]

        def fake_wait(timeout=None):
            events.append(f"wait:{timeout}")
            state["rc"] = 0
            return 0

        proc.wait.side_effect = fake_wait
        svc = TensorBoardService()
        svc.process = proc
        with patch("backend.tasks.kill_proc_tree") as kill_tree:
            _drive_coroutine_sync(svc._cleanup(), "backend.tensorboard.service.asyncio.to_thread")
        self.assertEqual(events, ["stdin.close", "wait:3"])
        kill_tree.assert_not_called()
        proc.kill.assert_not_called()
        self.assertIsNone(svc.process)

        # 2) Wait timeout -> falls back to kill_proc_tree(pid) and reaps without proc.kill().
        proc2 = MagicMock(pid=43211)
        proc2.stdin = MagicMock()
        proc2.poll.return_value = None
        proc2.wait.side_effect = [subprocess.TimeoutExpired(cmd="tb", timeout=3), 0]
        svc2 = TensorBoardService()
        svc2.process = proc2
        with patch("backend.tasks.kill_proc_tree") as kill_tree:
            _drive_coroutine_sync(svc2._cleanup(), "backend.tensorboard.service.asyncio.to_thread")
        proc2.stdin.close.assert_called_once()
        kill_tree.assert_called_once_with(43211)
        proc2.kill.assert_not_called()
        self.assertEqual(proc2.wait.call_count, 2)
        self.assertIsNone(svc2.process)

        # 3) kill_proc_tree failure -> falls back to proc.kill() + wait(timeout=2) without raising.
        proc3 = MagicMock(pid=43212)
        proc3.stdin = MagicMock()
        proc3.poll.return_value = None
        proc3.wait.side_effect = [
            subprocess.TimeoutExpired(cmd="tb", timeout=3),
            subprocess.TimeoutExpired(cmd="tb", timeout=2),
        ]
        svc3 = TensorBoardService()
        svc3.process = proc3
        with patch("backend.tasks.kill_proc_tree", side_effect=RuntimeError("psutil failed")) as kill_tree:
            _drive_coroutine_sync(svc3._cleanup(), "backend.tensorboard.service.asyncio.to_thread")
        proc3.stdin.close.assert_called_once()
        kill_tree.assert_called_once_with(43212)
        proc3.kill.assert_called_once()
        self.assertEqual(proc3.wait.call_count, 2)
        self.assertIsNone(svc3.process)

        # 4) Already-exited process still closes stdin (no handle leak); stdin=None and close OSError are safe.
        proc4 = MagicMock(pid=43213)
        proc4.stdin = MagicMock()
        proc4.poll.return_value = 1
        svc4 = TensorBoardService()
        svc4.process = proc4
        with patch("backend.tasks.kill_proc_tree") as kill_tree:
            _drive_coroutine_sync(svc4._cleanup(), "backend.tensorboard.service.asyncio.to_thread")
        proc4.stdin.close.assert_called_once()
        proc4.wait.assert_not_called()
        kill_tree.assert_not_called()
        self.assertIsNone(svc4.process)

        proc5 = MagicMock(pid=43214)
        proc5.stdin = None
        proc5.poll.side_effect = [None, 0]
        proc5.wait.return_value = 0
        svc5 = TensorBoardService()
        svc5.process = proc5
        _drive_coroutine_sync(svc5._cleanup(), "backend.tensorboard.service.asyncio.to_thread")
        proc5.wait.assert_called_once_with(timeout=3)
        self.assertIsNone(svc5.process)

        proc6 = MagicMock(pid=43215)
        proc6.stdin = MagicMock()
        proc6.stdin.close.side_effect = OSError("broken pipe")
        proc6.poll.side_effect = [None, 0]
        proc6.wait.return_value = 0
        svc6 = TensorBoardService()
        svc6.process = proc6
        _drive_coroutine_sync(svc6._cleanup(), "backend.tensorboard.service.asyncio.to_thread")
        proc6.wait.assert_called_once_with(timeout=3)
        self.assertIsNone(svc6.process)


if __name__ == "__main__":
    unittest.main()
