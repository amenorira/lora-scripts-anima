import asyncio
import os
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.core import install_jobs
from backend.server.routes import environment as route
from backend.tasks import TaskManager
from tools import network_mirror as nm
from tools import pip_runner as pr


def _rocm_caps(*, label: str, triton: dict) -> dict:
    return {
        "backend": "rocm", "backend_label": label,
        "capabilities": {
            "xformers": {"supported": False, "can_install": False, "reason": "rocm_unsupported"},
            "triton": triton,
        },
    }


class PipInstallTests(unittest.TestCase):
    def setUp(self):
        self.tm = TaskManager()
        self.enterContext(patch.object(install_jobs, "tm", self.tm))
        self.enterContext(patch.object(route, "package_version", return_value="2.12.1+cu130"))
        self.register = self.enterContext(patch.object(install_jobs.realtime_tasks, "register", new_callable=AsyncMock))
        self.thread = Mock()
        self.enterContext(patch.object(
            install_jobs,
            "threading",
            SimpleNamespace(Lock=threading.Lock, Thread=self.thread),
        ))

    def test_install_excludes_training_and_other_installers_until_worker_finishes(self):
        task = self.tm.reserve_task()
        for endpoint in (route.xformers_install, route.triton_install):
            self.assertEqual(asyncio.run(endpoint())["error_code"], "environmentGpuTaskBusy")
        self.register.assert_not_called()
        self.thread.assert_not_called()
        self.tm.release_reserved(task)
        job = asyncio.run(route.xformers_install())["job_id"]
        self.assertIsNone(self.tm.reserve_task())
        self.assertEqual(asyncio.run(route.triton_install())["error_code"], "environmentGpuTaskBusy")
        with patch.object(
            pr, "get_cached_pytorch_sources",
            return_value=[nm.IndexCandidate("https://download.pytorch.org/whl/cu130", 10_000_000.0, is_official=True, reachable=True)],
        ), patch.object(pr, "_exec_command", return_value=(0, "")) as exec_mock:
            self.thread.call_args.kwargs["target"]()
        self.assertEqual(route._xformers_jobs.snapshot(job)["status"], "finished")
        self.assertEqual(exec_mock.call_args.kwargs["env"].get("PIP_INDEX_URL"), "https://download.pytorch.org/whl/cu130")
        self.assertIsNotNone(self.tm.reserve_task())
        self.register.call_args.kwargs["on_expire"]()
        self.assertEqual(route._xformers_jobs.snapshot(job)["error_code"], "environmentJobNotFound")

    def test_child_progress_keeps_utf8_and_last_twenty_lines_on_failure(self):
        script = "import sys; print(*range(30), '进度', sep='\\r', file=sys.stderr); sys.exit(7)"
        job = asyncio.run(route._triton_jobs.start(
            route._pip_install, cmd=[sys.executable, "-B", "-c", script, "--no-index"], max_retries=0))["job_id"]
        self.thread.call_args.kwargs["target"]()
        snapshot = route._triton_jobs.snapshot(job)
        self.assertEqual((snapshot["status"], snapshot["returncode"]), ("error", 7))
        self.assertEqual(snapshot["lines"].splitlines(), [*map(str, range(11, 30)), "进度"])
        self.register.call_args.kwargs["on_expire"]()

    def test_mirror_failure_finishes_job_and_releases_claim(self):
        job = asyncio.run(route.triton_install())["job_id"]
        with patch.object(pr, "get_cached_pypi_sources", return_value=None), \
             patch.object(pr, "resolve_pypi_sources", side_effect=RuntimeError("mirror failed")):
            self.thread.call_args.kwargs["target"]()
        snapshot = route._triton_jobs.snapshot(job)
        self.register.call_args.kwargs["on_expire"]()
        self.assertEqual(snapshot["status"], "error")
        self.assertIn("mirror failed", snapshot["lines"])
        self.assertIsNotNone(self.tm.reserve_task())

    def test_managed_torch_pins_linux_triton_and_retains_older_torch_ranges(self):
        with patch.object(route.sys, "platform", "linux"):
            self.assertEqual(route._matching_triton_spec(), "==3.7.1")
            self.assertEqual(route._matching_triton_spec("2.10.0+cu128"), ">=3.6,<3.7")
        with patch.object(route.sys, "platform", "win32"):
            self.assertEqual(route._matching_triton_spec(), ">=3.7.1,<3.8")

    def test_pip_install_isolates_host_env_and_skips_probe_on_no_index(self):
        seen_envs: list[dict[str, str]] = []

        def fake_exec(cmd, *, env, **_kw):
            seen_envs.append(dict(env))
            return 0, ""

        cands = [nm.IndexCandidate(nm.PYPI_OFFICIAL, 20_000_000.0, is_official=True, reachable=True)]
        with patch.dict(
            route.os.environ,
            {"PIP_CONFIG_FILE": "C:/host/pip.ini", "PIP_INDEX_URL": "http://mirrors.aliyun.com/pypi/simple"},
            clear=False,
        ), patch.object(pr, "get_cached_pypi_sources", return_value=cands), \
             patch.object(pr, "_exec_command", side_effect=fake_exec):
            self.assertEqual(route._pip_install(Mock(), ["pip", "install", "demo"]), 0)
            self.assertEqual(route._pip_install(Mock(), ["pip", "install", "--no-index", "demo"]), 0)

        self.assertEqual(seen_envs[0].get("PIP_CONFIG_FILE"), os.devnull)
        self.assertEqual(seen_envs[0].get("PIP_INDEX_URL"), nm.PYPI_OFFICIAL)
        self.assertEqual(seen_envs[1].get("PIP_CONFIG_FILE"), os.devnull)
        self.assertNotIn("PIP_INDEX_URL", seen_envs[1])

    def test_install_routes_offload_status_and_package_checks_off_event_loop(self):
        async def scenario():
            loop_tid = threading.get_ident()
            seen_tids: list[tuple[str, int]] = []

            def fake_xf_status():
                seen_tids.append(("xf_status", threading.get_ident()))
                return {"can_install": True}

            def fake_tr_status():
                seen_tids.append(("tr_status", threading.get_ident()))
                return {"can_install": True}

            def fake_pkg_ver(name: str):
                seen_tids.append((f"pkg:{name}", threading.get_ident()))
                return "2.12.1+cu130"

            def fake_triton_spec():
                seen_tids.append(("tr_spec", threading.get_ident()))
                return ">=3.7.1,<3.8"

            with (
                patch.object(route, "_xformers_status_sync", side_effect=fake_xf_status),
                patch.object(route, "package_version", side_effect=fake_pkg_ver),
                patch.object(route, "_triton_status_sync", side_effect=fake_tr_status),
                patch.object(route, "_matching_triton_spec", side_effect=fake_triton_spec),
                patch.object(route._xformers_jobs, "start", new_callable=AsyncMock, return_value={"success": True}),
                patch.object(route._triton_jobs, "start", new_callable=AsyncMock, return_value={"success": True}),
            ):
                self.assertEqual(await route.xformers_install(), {"success": True})
                self.assertEqual(await route.triton_install(), {"success": True})

            self.assertEqual([label for label, _ in seen_tids], ["xf_status", "pkg:torch", "tr_status", "tr_spec"])
            for label, tid in seen_tids:
                self.assertNotEqual(tid, loop_tid, f"{label} ran on the asyncio event loop thread")

        asyncio.run(scenario())

    def test_untagged_cuda_wheel_keeps_index_url_on_xformers_install(self):
        fake_status = {"can_install": True, "env": {"cuda_ver": "13.0"}}
        with patch.object(route, "_xformers_status_sync", return_value=fake_status), \
             patch.object(route, "package_version", return_value="2.12.1"), \
             patch.object(route._xformers_jobs, "start", new_callable=AsyncMock, return_value={"success": True}) as start_mock:
            self.assertTrue(asyncio.run(route.xformers_install())["success"])
        self.assertIn("https://download.pytorch.org/whl/cu130", start_mock.call_args.kwargs["cmd"])


class InstallJobTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manager = TaskManager()
        self.jobs = install_jobs.InstallJobs("test")
        self.enterContext(patch.object(install_jobs, "tm", self.manager))
        self.register = self.enterContext(patch.object(install_jobs.realtime_tasks, "register", new_callable=AsyncMock))
        self.unregister = self.enterContext(patch.object(install_jobs.realtime_tasks, "unregister"))

    async def test_failed_launch_or_registration_releases_reservation(self):
        for failure in ("registration", "thread", "cancelled"):
            with self.subTest(failure=failure):
                error = asyncio.CancelledError() if failure == "cancelled" else RuntimeError("cannot start")
                self.register.side_effect = error if failure != "thread" else None
                with patch.object(install_jobs.threading, "Thread") as thread:
                    if failure == "thread":
                        thread.return_value.start.side_effect = error
                    with self.assertRaises(type(error)):
                        await self.jobs.start(Mock())
                self.unregister.assert_called_with(self.register.call_args.args[0])
                snapshot = self.register.call_args.args[2]()
                self.assertTrue(snapshot["done"])
                self.assertFalse(snapshot["success"])
                self.assertTrue(self.manager.claim_external("next"))
                self.manager.release_external("next")


class RocmInstallRouteGuardTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(route.router, prefix="/api")
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_xformers_and_triton_routes_block_install_on_rocm(self):
        win_rocm = _rocm_caps(label="ROCm 7.2.1", triton={"supported": False, "can_install": False, "reason": "rocm_windows_unsupported"})
        with patch("backend.utils.accelerator.get_accelerator_capabilities", return_value=win_rocm), \
             patch.object(route, "package_version", side_effect=lambda n: "2.9.1+rocm7.2.1" if n == "torch" else None), \
             patch.object(route._xformers_jobs, "start", new_callable=AsyncMock) as xf_start, \
             patch.object(route._triton_jobs, "start", new_callable=AsyncMock) as tr_start:
            xf_st = self.client.get("/api/xformers/status").json()
            self.assertEqual((xf_st["backend"], xf_st["backend_label"], xf_st["can_install"], xf_st["reason"]),
                             ("rocm", "ROCm 7.2.1", False, "rocm_unsupported"))
            xf_in = self.client.post("/api/xformers/install").json()
            self.assertEqual((xf_in["success"], xf_in["reason"]), (False, "rocm_unsupported"))
            tr_st = self.client.get("/api/triton/status").json()
            self.assertEqual((tr_st["installed"], tr_st["can_install"], tr_st["reason"]), (False, False, "rocm_windows_unsupported"))
            tr_in = self.client.post("/api/triton/install").json()
            self.assertEqual((tr_in["success"], tr_in["reason"]), (False, "rocm_windows_unsupported"))
            xf_start.assert_not_awaited()
            tr_start.assert_not_awaited()

    def test_triton_route_recognizes_pytorch_triton_rocm_and_blocks_overwrite_on_linux(self):
        linux_rocm = _rocm_caps(label="ROCm 7.2", triton={"supported": True, "can_install": False, "reason": "bundled_with_rocm"})
        with patch("backend.utils.accelerator.get_accelerator_capabilities", return_value=linux_rocm), \
             patch.object(route.sys, "platform", "linux"), \
             patch.object(route, "package_version", side_effect=lambda n: "3.7.0" if n == "pytorch-triton-rocm" else None), \
             patch.object(route._triton_jobs, "start", new_callable=AsyncMock) as tr_start:
            tr_st = self.client.get("/api/triton/status").json()
            self.assertEqual((tr_st["installed"], tr_st["package"], tr_st["can_install"], tr_st["reason"]),
                             (True, "pytorch-triton-rocm", False, "bundled_with_rocm"))
            tr_in = self.client.post("/api/triton/install").json()
            self.assertEqual((tr_in["success"], tr_in["reason"]), (False, "bundled_with_rocm"))
            tr_start.assert_not_awaited()
