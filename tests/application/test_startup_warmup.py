"""Unit tests for parallel startup warm-up, device/capability coalescing, and TensorBoard caching/proxy."""
from __future__ import annotations

import asyncio
from contextlib import closing
import io
import json
from pathlib import Path
import tempfile
import threading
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
from backend.utils.startup_warmup import StartupWarmupManager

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
                 patch("backend.utils.startup_warmup.subprocess.Popen", return_value=fake_proc) as popen_mock, \
                 patch.object(history, "scan_history", side_effect=lambda **_: events.append("history")), \
                 patch.object(network_mirror, "warm_up_hf_endpoint", side_effect=lambda: events.append("hf")), \
                 patch("backend.utils.startup_warmup._calibrate_git_version", side_effect=lambda: events.append("git")), \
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
                 patch("backend.utils.startup_warmup.subprocess.Popen", return_value=fake_proc), \
                 patch.object(history, "scan_history"), \
                 patch.object(network_mirror, "warm_up_hf_endpoint"), \
                 patch("backend.utils.startup_warmup._calibrate_git_version"), \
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
        from backend.utils.startup_warmup import _calibrate_git_version

        with patch("tools.startup_fastpath.read_cached_git_version", return_value="v26.1.0"), \
             patch("backend.launch_utils.git_tag", side_effect=AssertionError("must hit cache")), \
             patch("tools.startup_fastpath.record_git_version_cache") as record_mock:
            self.assertEqual(_calibrate_git_version(), "v26.1.0")
            record_mock.assert_not_called()

        with patch("tools.startup_fastpath.read_cached_git_version", return_value=None), \
             patch("backend.launch_utils.git_tag", return_value="v26.2.0"), \
             patch("tools.startup_fastpath.record_git_version_cache") as record_mock:
            self.assertEqual(_calibrate_git_version(), "v26.2.0")
            record_mock.assert_called_once_with(constants.REPO_ROOT, "v26.2.0")

    def test_terminate_process_absorbs_second_timeout_after_kill(self) -> None:
        import subprocess
        from backend.utils.startup_warmup import _terminate_process

        proc = MagicMock()
        proc.poll.return_value = None
        proc.wait.side_effect = subprocess.TimeoutExpired(cmd="probe", timeout=2.0)
        _terminate_process(proc)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        self.assertEqual(proc.wait.call_count, 2)


if __name__ == "__main__":
    unittest.main()
