from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from backend import lora_resize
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

    def test_multi_gpu_defaults_enumeration(self) -> None:
        fake_report = {
            "torch_version": "2.6.0",
            "backend": "CUDA 12.4",
            "gpus": [
                {"index": 0, "name": "RTX 4090", "memory_gb": 24},
                {"index": 1, "name": "RTX 3090", "memory_gb": 24},
            ],
        }
        service.clear_caches_for_test()
        with mock.patch.object(service, "query_torch_gpu_report", return_value=fake_report):
            d = service.get_defaults()
        self.assertTrue(d["cuda_available"])
        self.assertTrue(d["gpu_available"])
        self.assertEqual(d["backend"], "cuda")
        self.assertEqual(d["backend_label"], "CUDA 12.4")
        self.assertEqual(d["gpu_name"], "RTX 4090")
        self.assertEqual(d["default_device"], "cuda:0")
        self.assertEqual([x["id"] for x in d["devices"]], ["cuda:0", "cuda:1", "cpu"])

    def test_rocm_defaults_and_fnuz_dtype_names(self) -> None:
        from backend.lora_resize import common as lr_common

        fake_rocm = {
            "torch_version": "2.9.1+rocm7.2.1",
            "backend": "ROCm 7.2.1",
            "backend_type": "rocm",
            "gpus": [
                {"index": 0, "name": "AMD Radeon RX 7900 XTX", "memory_gb": 24},
                {"index": 1, "name": "AMD Radeon RX 9070 XT", "memory_gb": 16},
            ],
        }
        service.clear_caches_for_test()
        with mock.patch.object(service, "query_torch_gpu_report", return_value=fake_rocm):
            d = service.get_defaults()
        self.assertTrue(d["cuda_available"])
        self.assertTrue(d["gpu_available"])
        self.assertEqual(d["backend"], "rocm")
        self.assertEqual(d["backend_label"], "ROCm 7.2.1")
        self.assertEqual(d["devices"][0]["id"], "cuda:0")
        self.assertEqual(d["devices"][0]["label"], "GPU:0 (AMD Radeon RX 7900 XTX)")
        self.assertNotIn("CUDA", d["devices"][0]["label"])

        import torch
        if hasattr(torch, "float8_e4m3fnuz"):
            lr_common._TORCH_DTYPE_NAME_CACHE = None
            self.assertEqual(lr_common._torch_dtype_name(torch.float8_e4m3fnuz), "fp8_e4m3fnuz")
        if hasattr(torch, "float8_e5m2fnuz"):
            lr_common._TORCH_DTYPE_NAME_CACHE = None
            self.assertEqual(lr_common._torch_dtype_name(torch.float8_e5m2fnuz), "fp8_e5m2fnuz")

    def test_empty_output_dir_and_filename_default_to_source_dir_and_auto_name(self) -> None:
        custom_dir = self.tmp / "nested_custom_folder"
        custom_dir.mkdir(parents=True)
        src = _make_synthetic_lora(custom_dir / "my_char.safetensors", rank=16, include_conv=False)

        # 1. Dynamic sv_fro with output_dir=None and output_filename=None -> source dir + auto name
        exe1 = service.start_execute(
            model_path=str(src),
            output_dir=None,
            output_filename=None,
            new_rank=32,
            dynamic_method="sv_fro",
            dynamic_param=0.98,
            save_precision=None,
            device="cpu",
        )
        snap1 = self._wait_service_task(exe1["task_id"])
        self.assertEqual(snap1["status"], "done")
        expected1 = custom_dir / "my_char_fro0p98_max32.safetensors"
        self.assertTrue(expected1.is_file())
        self.assertEqual(Path(snap1["result"]["resolved_save_to"]).resolve(), expected1.resolve())

        # 2. Fixed mode with output_dir="" and output_filename="" + save_precision="bf16"
        exe2 = service.start_execute(
            model_path=str(src),
            output_dir="",
            output_filename="",
            new_rank=8,
            dynamic_method="fixed",
            save_precision="bf16",
            device="cpu",
        )
        snap2 = self._wait_service_task(exe2["task_id"])
        self.assertEqual(snap2["status"], "done")
        expected2 = custom_dir / "my_char_r8_bf16.safetensors"
        self.assertTrue(expected2.is_file())
        self.assertEqual(Path(snap2["result"]["resolved_save_to"]).resolve(), expected2.resolve())

        # 3. Direct helper parity across sv_cumulative / sv_ratio
        self.assertEqual(
            lora_resize.build_default_output_filename(src, new_rank=16, dynamic_method="sv_cumulative", dynamic_param=0.95, save_precision="fp16"),
            "my_char_cum0p95_max16_fp16.safetensors",
        )
        self.assertEqual(
            lora_resize.build_default_output_filename(src, new_rank=32, dynamic_method="sv_ratio", dynamic_param=6.0),
            "my_char_ratio6_max32.safetensors",
        )

    def test_qr_cache_key_ignores_niter_and_normalizes_cuda_device(self) -> None:
        src = _make_synthetic_lora(self.tmp / "cache_key.safetensors", rank=8, include_conv=False)
        k1 = service._analysis_cache_key(src, "qr", 2, "cuda")
        k2 = service._analysis_cache_key(src, "qr", 9, "cuda:0")
        self.assertEqual(k1, k2)
        k3 = service._analysis_cache_key(src, "merged", 2, "cpu")
        k4 = service._analysis_cache_key(src, "merged", 4, "cpu")
        self.assertNotEqual(k3, k4)

    def test_query_torch_gpu_report_does_not_mutate_printable_devices(self) -> None:
        from backend.utils import devices as dev_mod
        sentinel = ["GPU 0: Sentinel (24 GB)"]
        with mock.patch.object(dev_mod, "printable_devices", list(sentinel)):
            _ = dev_mod.query_torch_gpu_report()
            self.assertEqual(dev_mod.printable_devices, sentinel)
