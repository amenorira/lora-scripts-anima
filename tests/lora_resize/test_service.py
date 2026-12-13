from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from backend.lora_resize import service
from backend.server.routes import system as system_routes
from backend.tasks import tm

from .helpers import _make_synthetic_lora


class TestLoraResizeServiceAndContracts(unittest.TestCase):
    """Direct service-level tests for concurrency, GPU locking, LRU memory, and reveal/download security."""

    def setUp(self) -> None:
        service.clear_caches_for_test()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        service.clear_caches_for_test()
        self._tmpdir.cleanup()

    def _wait_service_task(self, task_id: str, timeout: float = 15.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            snap = service.task_snapshot(task_id, include_analysis=True)
            if snap["status"] in ("done", "failed", "cancelled"):
                return snap
            time.sleep(0.03)
        self.fail(f"Task {task_id} timed out")

    def test_single_task_concurrency_lock(self) -> None:
        src = _make_synthetic_lora(self.tmp / "conc_src.safetensors", rank=8, include_conv=False)
        gate = threading.Event()
        entered = threading.Event()

        real_analyze = service.analyze_lora_spectrum

        def _slow_analyze(*args, **kwargs):
            entered.set()
            gate.wait(timeout=5.0)
            return real_analyze(*args, **kwargs)

        with mock.patch.object(service, "analyze_lora_spectrum", side_effect=_slow_analyze):
            res = service.start_analyze(model_path=str(src), svd_method="qr", device="cpu")
            self.assertTrue(entered.wait(timeout=5.0))
            try:
                with self.assertRaises(service.LoraResizeError) as ctx:
                    service.start_execute(
                        model_path=str(src),
                        output_dir=str(self.tmp),
                        output_filename="blocked.safetensors",
                        new_rank=4,
                        device="cpu",
                    )
                self.assertEqual(ctx.exception.error_code, "loraResizeTaskRunning")
                self.assertEqual(ctx.exception.status_code, 409)
            finally:
                gate.set()
            snap = self._wait_service_task(res["task_id"])
            self.assertEqual(snap["status"], "done")

    def test_gpu_claim_blocks_cuda_when_training_active_but_allows_cpu(self) -> None:
        src = _make_synthetic_lora(self.tmp / "gpu_src.safetensors", rank=8, include_conv=False)
        owner = "test-training-active"
        self.assertTrue(tm.claim_external(owner))
        try:
            with mock.patch("torch.cuda.is_available", return_value=True):
                with self.assertRaises(service.LoraResizeError) as ctx:
                    service.start_analyze(model_path=str(src), svd_method="qr", device="cuda")
                self.assertEqual(ctx.exception.error_code, "loraResizeTrainingActive")
                self.assertEqual(ctx.exception.status_code, 409)

            # CPU execution still allowed concurrently with GPU training
            res = service.start_analyze(model_path=str(src), svd_method="qr", device="cpu")
            snap = self._wait_service_task(res["task_id"])
            self.assertEqual(snap["status"], "done")
        finally:
            tm.release_external(owner)

    def test_tasks_do_not_retain_analysis_blob_outside_lru(self) -> None:
        src = _make_synthetic_lora(self.tmp / "lru_src.safetensors", rank=8, include_conv=False)
        res = service.start_analyze(model_path=str(src), svd_method="qr", device="cpu")
        snap = self._wait_service_task(res["task_id"])
        self.assertEqual(snap["status"], "done")
        self.assertIsNotNone(snap["analysis"])
        # Task record itself should not hold the large analysis dict directly
        with service._lock:
            self.assertFalse(hasattr(service._tasks[res["task_id"]], "analysis"))

    def test_output_dir_listing_and_download_reveal_security(self) -> None:
        # Prepare temp output root with visible + hidden dirs
        out_root = self.tmp / "fake_output"
        (out_root / "run_a").mkdir(parents=True)
        (out_root / "run_b").mkdir(parents=True)
        (out_root / ".hidden").mkdir(parents=True)
        (out_root / "__pycache__").mkdir(parents=True)

        dirs = system_routes._list_output_dirs(out_root)
        names = [d["name"] for d in dirs]
        self.assertEqual(names[0], "fake_output")
        self.assertIn("run_a", names)
        self.assertIn("run_b", names)
        self.assertNotIn(".hidden", names)
        self.assertNotIn("__pycache__", names)

        # Download & reveal validation
        src = _make_synthetic_lora(self.tmp / "dl_src.safetensors", rank=8, include_conv=False)
        ana = service.start_analyze(model_path=str(src), svd_method="qr", device="cpu")
        self._wait_service_task(ana["task_id"])

        # Cannot download an analyze task
        with self.assertRaises(service.LoraResizeError) as ctx:
            service.get_completed_output_path(ana["task_id"])
        self.assertEqual(ctx.exception.error_code, "loraResizeInvalidParams")
        self.assertEqual(ctx.exception.status_code, 400)

        # Cannot download an unknown task
        with self.assertRaises(service.LoraResizeError) as ctx:
            service.get_completed_output_path("nonexistent")
        self.assertEqual(ctx.exception.error_code, "loraResizeTaskNotFound")
        self.assertEqual(ctx.exception.status_code, 404)

        # Completed execute task resolves safely
        exe = service.start_execute(
            model_path=str(src),
            output_dir=str(self.tmp),
            output_filename="dl_out.safetensors",
            new_rank=4,
            device="cpu",
        )
        exe_snap = self._wait_service_task(exe["task_id"])
        self.assertEqual(exe_snap["status"], "done")
        resolved = service.get_completed_output_path(exe["task_id"])
        self.assertEqual(resolved.name, "dl_out.safetensors")
        self.assertTrue(resolved.is_file())

        # Reveal rejects arbitrary external path not recorded as completed output
        outside = self.tmp / "random_file.txt"
        outside.write_text("secret", encoding="utf-8")
        with self.assertRaises(service.LoraResizeError) as ctx:
            service.resolve_reveal_target(path=str(outside))
        self.assertEqual(ctx.exception.error_code, "loraResizeInvalidParams")
        self.assertEqual(ctx.exception.status_code, 400)

        # Reveal accepts completed execute task_id
        self.assertEqual(service.resolve_reveal_target(task_id=exe["task_id"]), resolved)
