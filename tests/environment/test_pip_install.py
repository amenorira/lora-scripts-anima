import asyncio
from contextlib import nullcontext
import sys
import unittest
from unittest.mock import AsyncMock, Mock, patch

from backend.core import install_jobs
from backend.server.routes import environment as route
from backend.tasks import TaskManager


class PipInstallTests(unittest.TestCase):
    def setUp(self):
        self.tm = TaskManager()
        self.enterContext(patch.object(install_jobs, "tm", self.tm))
        self.enterContext(patch.object(route, "package_version", return_value="2.12.1+cu130"))
        self.register = self.enterContext(patch.object(install_jobs.realtime_tasks, "register", new_callable=AsyncMock))
        self.thread = self.enterContext(patch.object(install_jobs.threading, "Thread"))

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
        with patch.object(route.subprocess, "Popen", return_value=nullcontext(Mock(stdout=[], returncode=0))) as pip:
            self.thread.call_args.kwargs["target"]()
        self.assertEqual(route._xformers_jobs.snapshot(job)["status"], "finished")
        self.assertIn("https://download.pytorch.org/whl/cu130", pip.call_args.args[0])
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
        with patch.dict(route.os.environ, {}, clear=True), \
             patch("tools.network_mirror.select_pip_index", side_effect=RuntimeError("mirror failed")):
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
