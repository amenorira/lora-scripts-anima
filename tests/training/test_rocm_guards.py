"""Unit tests for ROCm runtime guards, capability APIs, and training preflight checks."""
from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.server.routes import environment as env_routes
from backend.server.routes import system as system_routes
from backend.training.core_registry import get_profile
from backend.training.execution import sd_scripts_preflight, supervisor
from tests.helpers import valid_training_config


def _rocm_win_caps(*, multi_gpu: bool = False, bnb_avail: bool = False, triton_installed: bool = False) -> dict:
    return {
        "vendor": "amd", "backend": "rocm", "backend_version": "7.2.1", "backend_label": "ROCm 7.2.1",
        "platform": "win32", "torch_version": "2.9.1+rocm7.2.1", "torch_device_type": "cuda",
        "visible_devices_env": "HIP_VISIBLE_DEVICES",
        "gpus": [
            {"index": 0, "name": "AMD Radeon RX 7900 XTX", "memory_gb": 24, "arch": "gfx1100", "is_integrated": False},
            {"index": 1, "name": "AMD Radeon(TM) Graphics", "memory_gb": 1, "arch": "gfx1036", "is_integrated": True},
        ],
        "capabilities": {
            "bf16": True, "tf32": False, "fp8_software_dequant": True, "fp8_scaled_mm_dtype": None, "sdpa": True,
            "flash_attn": {"supported": False, "installed": False, "can_install": False, "reason": "rocm_use_sdpa"},
            "xformers": {"supported": False, "installed": False, "can_install": False, "reason": "rocm_unsupported"},
            "triton": {"supported": False, "installed": triton_installed, "can_install": False,
                       "package": None, "version": None, "reason": "rocm_windows_unsupported"},
            "moss_accel": {"supported": False, "can_install": False, "reason": "rocm_unsupported"},
            "bitsandbytes_8bit": {"supported": bnb_avail, "available": bnb_avail,
                                  "reason": None if bnb_avail else "rocm_windows_unsupported"},
            "lycoris_kernel_backend": "torch", "multi_gpu": multi_gpu,
            "onnx_providers": ["DmlExecutionProvider", "CPUExecutionProvider"],
        },
    }


def _rocm_linux_caps(*, triton_installed: bool = True) -> dict:
    caps = _rocm_win_caps(multi_gpu=True, bnb_avail=True, triton_installed=triton_installed)
    caps.update(platform="linux", backend_version="7.2", backend_label="ROCm 7.2", torch_version="2.12.1+rocm7.2")
    caps["capabilities"]["triton"] = {
        "supported": True, "installed": triton_installed, "can_install": False,
        "package": "pytorch-triton-rocm" if triton_installed else None,
        "version": "3.7.0" if triton_installed else None, "reason": "bundled_with_rocm",
    }
    caps["capabilities"]["onnx_providers"] = ["MIGraphXExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"]
    return caps


def _cuda_caps() -> dict:
    return {
        "vendor": "nvidia", "backend": "cuda", "backend_version": "13.0", "backend_label": "CUDA 13.0",
        "platform": "win32", "torch_version": "2.12.1+cu130", "torch_device_type": "cuda",
        "visible_devices_env": "CUDA_VISIBLE_DEVICES",
        "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 4090", "memory_gb": 24, "arch": "sm_89", "is_integrated": False}],
        "capabilities": {
            "bf16": True, "tf32": True, "fp8_software_dequant": True, "fp8_scaled_mm_dtype": "e4m3fn", "sdpa": True,
            "flash_attn": {"supported": True, "installed": False, "can_install": True, "reason": None},
            "xformers": {"supported": True, "installed": False, "can_install": True, "reason": None},
            "triton": {"supported": True, "installed": True, "can_install": True,
                       "package": "triton-windows", "version": "3.7.1", "reason": None},
            "moss_accel": {"supported": True, "can_install": True, "reason": None},
            "bitsandbytes_8bit": {"supported": True, "available": True, "reason": None},
            "lycoris_kernel_backend": "auto", "multi_gpu": True,
            "onnx_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        },
    }


class SystemAndEnvironmentApiTests(unittest.TestCase):
    def setUp(self) -> None:
        app = FastAPI()
        app.include_router(system_routes.router, prefix="/api")
        app.include_router(env_routes.router, prefix="/api")
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_manual_refresh_reprobes_and_replaces_cached_snapshot(self) -> None:
        with patch("backend.utils.accelerator._cached_capabilities", _rocm_win_caps()), \
             patch("backend.utils.accelerator._probe_capabilities", return_value=_rocm_linux_caps()) as probe:
            url = "/api/system/capabilities"
            self.assertEqual(self.client.get(url).json()["platform"], "win32")
            self.assertEqual(self.client.get(url + "?force_refresh=true").json()["platform"], "linux")
            self.assertEqual(self.client.get(url).json()["platform"], "linux")
            probe.assert_called_once()

    def test_refresh_packages_and_training_cores_stay_lightweight(self) -> None:
        from backend.training import core_registry

        with patch("backend.utils.accelerator.get_accelerator_capabilities", return_value=_rocm_linux_caps()) as get_caps:
            resp = self.client.get("/api/system/capabilities?refresh_packages=true")
        self.assertEqual((resp.status_code, resp.json()["platform"]), (200, "linux"))
        get_caps.assert_called_once_with(force_refresh=False, refresh_packages=True)

        payload = core_registry.profile_payload()
        engine_map = {engine["id"]: engine for engine in payload["engines"]}
        self.assertIn("amecore", engine_map)
        self.assertTrue(engine_map["amecore"]["builtin"])
        self.assertTrue(engine_map["amecore"]["available"])

        # Untagged CUDA wheel (e.g. PyPI Linux torch 2.12.1) keeps --index-url on xformers_install.
        fake_status = {"can_install": True, "env": {"cuda_ver": "13.0"}}
        with patch.object(env_routes, "_xformers_status_sync", return_value=fake_status), \
             patch.object(env_routes, "package_version", return_value="2.12.1"), \
             patch.object(env_routes._xformers_jobs, "start", new_callable=AsyncMock, return_value={"success": True}) as start_mock:
            self.assertTrue(asyncio.run(env_routes.xformers_install())["success"])
        self.assertIn("https://download.pytorch.org/whl/cu130", start_mock.call_args.kwargs["cmd"])

    def test_xformers_and_triton_routes_block_install_on_rocm(self) -> None:
        win_rocm = _rocm_win_caps()
        with patch("backend.utils.accelerator.get_accelerator_capabilities", return_value=win_rocm), \
             patch.object(env_routes, "package_version", side_effect=lambda name: "2.9.1+rocm7.2.1" if name == "torch" else None), \
             patch.object(env_routes._xformers_jobs, "start", new_callable=AsyncMock) as xf_start, \
             patch.object(env_routes._triton_jobs, "start", new_callable=AsyncMock) as tr_start:
            xf_status = self.client.get("/api/xformers/status").json()
            self.assertEqual(xf_status["backend"], "rocm")
            self.assertEqual(xf_status["backend_label"], "ROCm 7.2.1")
            self.assertFalse(xf_status["can_install"])
            self.assertEqual(xf_status["reason"], "rocm_unsupported")

            xf_install = self.client.post("/api/xformers/install").json()
            self.assertFalse(xf_install["success"])
            self.assertEqual(xf_install["reason"], "rocm_unsupported")
            xf_start.assert_not_awaited()

            tr_status = self.client.get("/api/triton/status").json()
            self.assertFalse(tr_status["installed"])
            self.assertFalse(tr_status["can_install"])
            self.assertEqual(tr_status["reason"], "rocm_windows_unsupported")

            tr_install = self.client.post("/api/triton/install").json()
            self.assertFalse(tr_install["success"])
            self.assertEqual(tr_install["reason"], "rocm_windows_unsupported")
            tr_start.assert_not_awaited()

    def test_triton_route_recognizes_pytorch_triton_rocm_and_blocks_overwrite_on_linux(self) -> None:
        linux_rocm = _rocm_linux_caps(triton_installed=True)

        def fake_pkg_ver(name: str):
            return "3.7.0" if name == "pytorch-triton-rocm" else None

        with patch("backend.utils.accelerator.get_accelerator_capabilities", return_value=linux_rocm), \
             patch.object(env_routes.sys, "platform", "linux"), \
             patch.object(env_routes, "package_version", side_effect=fake_pkg_ver), \
             patch.object(env_routes._triton_jobs, "start", new_callable=AsyncMock) as tr_start:
            tr_status = self.client.get("/api/triton/status").json()
            self.assertTrue(tr_status["installed"])
            self.assertEqual(tr_status["package"], "pytorch-triton-rocm")
            self.assertFalse(tr_status["can_install"])
            self.assertEqual(tr_status["reason"], "bundled_with_rocm")

            tr_install = self.client.post("/api/triton/install").json()
            self.assertFalse(tr_install["success"])
            self.assertEqual(tr_install["reason"], "bundled_with_rocm")
            tr_start.assert_not_awaited()


class SupervisorRocmGuardsTests(unittest.TestCase):
    def test_xformers_install_after_failed_probe(self) -> None:
        with patch.object(supervisor, "is_rocm_backend", return_value=False):
            with patch.dict("sys.modules", {"xformers": None}):
                self.assertEqual(supervisor.detect_attention_backend("xformers")[0], "torch")
            with patch.dict("sys.modules", {"xformers": MagicMock()}):
                self.assertEqual(supervisor.detect_attention_backend("xformers")[0], "xformers")

    def test_lycoris_kernel_backend_forced_to_torch_on_rocm(self) -> None:
        with patch.object(supervisor, "is_rocm_backend", return_value=True):
            self.assertEqual(supervisor.detect_lycoris_kernel_backend("auto"), ("torch", ""))
            self.assertEqual(supervisor.detect_lycoris_kernel_backend("torch"), ("torch", ""))
            backend, warn = supervisor.detect_lycoris_kernel_backend("tilelang")
            self.assertEqual(backend, "torch")
            self.assertIn("tilelang", warn)
        with patch.object(supervisor, "is_rocm_backend", return_value=False):
            self.assertEqual(supervisor.detect_lycoris_kernel_backend("auto"), ("auto", ""))

    def test_run_train_injects_hip_visible_devices_and_isolates_discrete_gpu(self) -> None:
        win_rocm = _rocm_win_caps(multi_gpu=False)
        with tempfile.TemporaryDirectory() as td:
            toml_path = Path(td) / "cfg.toml"
            toml_path.write_text("", encoding="utf-8")
            captured_task = MagicMock()
            captured_task.task_id = "abcdef123456"
            fake_engine = SimpleNamespace(python_executable=None, label="sd-scripts", uses_sd_scripts_hooks=True)

            # 1. Windows ROCm rejects multi-GPU
            with patch.object(supervisor, "_get_trainer_script", return_value=Path(__file__)), \
                 patch.object(supervisor, "get_engine", return_value=fake_engine), \
                 patch.object(supervisor, "get_accelerator_capabilities", return_value=win_rocm), \
                 patch("torch.cuda.device_count", return_value=2):
                res = supervisor.run_train(str(toml_path), gpu_ids=[0, 1], reserved_task=captured_task)
            self.assertEqual(res["status"], "error")
            self.assertIn("Windows ROCm", res["message"])

            # 2. Default selection follows the discrete card even when PyTorch enumerates it second.
            win_rocm["gpus"].reverse()
            for index, gpu in enumerate(win_rocm["gpus"]):
                gpu["index"] = index

            async def _run(gpu_ids, *, env_overrides=None):
                loop = asyncio.get_running_loop()
                with patch.object(supervisor, "_get_trainer_script", return_value=Path(__file__)), \
                     patch.object(supervisor, "get_engine", return_value=fake_engine), \
                     patch.object(supervisor, "get_accelerator_capabilities", return_value=win_rocm), \
                     patch.object(supervisor, "is_rocm_backend", return_value=True), \
                     patch.object(supervisor, "save_config_snapshot"), \
                     patch.object(supervisor, "_read_run_meta", return_value={}), \
                     patch.object(supervisor, "_log_run_start"), \
                     patch.object(loop, "run_in_executor", return_value=MagicMock()), \
                     patch("torch.cuda.device_count", return_value=2), \
                     patch.dict(os.environ, env_overrides or {}, clear=False):
                    if env_overrides is None:
                        os.environ.pop("HIP_VISIBLE_DEVICES", None)
                        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                    return supervisor.run_train(str(toml_path), gpu_ids=gpu_ids, run_dir=td, artifact_dir=td, reserved_task=captured_task)

            self.assertEqual(asyncio.run(_run(None))["status"], "success")
            self.assertEqual((captured_task.environ["HIP_VISIBLE_DEVICES"], captured_task.environ["CUDA_VISIBLE_DEVICES"]), ("1", "1"))

            # 3. Explicit gpu_ids=[0] mirrors HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES
            self.assertEqual(asyncio.run(_run([0], env_overrides={"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""}))["status"], "success")
            self.assertEqual((captured_task.environ["HIP_VISIBLE_DEVICES"], captured_task.environ["CUDA_VISIBLE_DEVICES"]), ("0", "0"))
            self.assertEqual(asyncio.run(_run([0], env_overrides={"HIP_VISIBLE_DEVICES": "1"}))["status"], "success")
            self.assertEqual((captured_task.environ["HIP_VISIBLE_DEVICES"], captured_task.environ["CUDA_VISIBLE_DEVICES"]), ("1", "1"))


class PreflightRocmGuardsTests(unittest.TestCase):
    def _mock_step_estimator(self):
        return (
            patch.object(sd_scripts_preflight, "_registered_dataset_subsets", return_value=[{"is_reg": False, "image_count": 4, "image_paths": []}]),
            patch.object(sd_scripts_preflight, "estimate_training_steps", return_value={"total_steps": 100, "gpu_processes": 1}),
        )

    @staticmethod
    async def _inline_to_thread(func, /, *args, **kwargs):
        return func(*args, **kwargs)

    @staticmethod
    def _run_inline(coro):
        try:
            coro.send(None)
        except StopIteration as stop:
            return stop.value
        finally:
            coro.close()
        raise AssertionError("Unexpected suspension")

    @staticmethod
    def _krea2_base_cfg(root: Path, **overrides) -> dict:
        import json

        header = json.dumps({"blocks.0.attn.wq.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode("utf-8")
        payload = len(header).to_bytes(8, "little") + header + b"\x00" * 16
        for name in ("dit.safetensors", "vae.safetensors", "te.safetensors"):
            (root / name).write_bytes(payload)
        subset = root / "train" / "1_subject"
        subset.mkdir(parents=True, exist_ok=True)
        (subset / "a.png").write_bytes(b"png")
        (subset / "a.txt").write_text("a portrait", encoding="utf-8")
        defaults = {
            "network_module": "amecore.lora_krea2",
            "pretrained_model_name_or_path": str(root / "dit.safetensors"),
            "vae": str(root / "vae.safetensors"),
            "text_encoder": str(root / "te.safetensors"),
            "train_data_dir": str(root / "train"),
            "resolution": "1024,1024",
            **overrides,
        }
        return valid_training_config("krea2-lora", **defaults)

    def test_sd_scripts_preflight_blocks_bnb_tilelang_multigpu_and_downgrades_sdxl_xformers(self) -> None:
        win_rocm = _rocm_win_caps(multi_gpu=False, bnb_avail=False, triton_installed=False)
        p_sub, p_est = self._mock_step_estimator()

        with patch.object(sd_scripts_preflight, "get_accelerator_capabilities", return_value=win_rocm), \
             patch.object(supervisor, "is_rocm_backend", return_value=True), \
             p_sub, p_est:
            # 1. bitsandbytes 8-bit blocked with AdamW / AdaFactor suggestion
            cfg_bnb = valid_training_config("anima-lora", optimizer_type="AdamW8bit")
            settings, err = asyncio.run(sd_scripts_preflight.prepare_settings(cfg_bnb, [0], get_profile("anima-lora")))
            self.assertIsNone(settings)
            self.assertIsNotNone(err)
            self.assertIn("AdamW", err["message"])
            self.assertIn("AdaFactor", err["message"])

            # 2. Windows ROCm multi-GPU blocked
            cfg_mgpu = valid_training_config("anima-lora", optimizer_type="AdamW")
            settings, err = asyncio.run(sd_scripts_preflight.prepare_settings(cfg_mgpu, [0, 1], get_profile("anima-lora")))
            self.assertIsNone(settings)
            self.assertIsNotNone(err)
            self.assertIn("Windows ROCm", err["message"])

            # 3. Explicit lycoris tilelang blocked on ROCm
            cfg_tile = valid_training_config(
                "anima-lora",
                optimizer_type="AdamW",
                network_module="lycoris.kohya",
                lycoris_kernel_backend="tilelang",
            )
            settings, err = asyncio.run(sd_scripts_preflight.prepare_settings(cfg_tile, [0], get_profile("anima-lora")))
            self.assertIsNone(settings)
            self.assertIsNotNone(err)
            self.assertIn("tilelang", err["message"])

            # 4. SDXL xformers=True auto-downgrades to sdpa=True and fp8_base is NOT blocked
            cfg_sdxl = valid_training_config(
                "sdxl-lora",
                optimizer_type="AdamW",
                xformers=True,
                sdpa=False,
                fp8_base=True,
            )
            settings, err = asyncio.run(sd_scripts_preflight.prepare_settings(cfg_sdxl, [0], get_profile("sdxl-lora")))
            self.assertIsNone(err)
            self.assertIsNotNone(settings)
            self.assertFalse(settings.config.get("xformers"))
            self.assertTrue(settings.config.get("sdpa"))
            self.assertTrue(settings.config.get("fp8_base"))
            self.assertTrue(any("xformers" in w.lower() for w in settings.warnings))

    def test_krea2_preflight_rocm_guards_and_fp8_scaled_allowed(self) -> None:
        win_rocm = _rocm_win_caps(multi_gpu=False, bnb_avail=False, triton_installed=False)
        p_sub, p_est = self._mock_step_estimator()
        with tempfile.TemporaryDirectory() as td, \
             patch.object(sd_scripts_preflight, "get_accelerator_capabilities", return_value=win_rocm), \
             patch.object(sd_scripts_preflight, "_settled_to_thread", side_effect=self._inline_to_thread), \
             patch.object(supervisor, "is_rocm_backend", return_value=True), \
             p_sub, p_est:
            root = Path(td)
            # 1. Windows ROCm multi-GPU blocked
            cfg_mgpu = self._krea2_base_cfg(root, optimizer_type="AdamW")
            settings, err = self._run_inline(sd_scripts_preflight.prepare_settings(cfg_mgpu, [0, 1], get_profile("krea2-lora")))
            self.assertIsNone(settings)
            self.assertIn("Windows ROCm", err["message"])

            # 2. bitsandbytes 8-bit blocked with AdamW / AdaFactor suggestion
            cfg_bnb = self._krea2_base_cfg(root, optimizer_type="AdamW8bit")
            settings, err = self._run_inline(sd_scripts_preflight.prepare_settings(cfg_bnb, [0], get_profile("krea2-lora")))
            self.assertIsNone(settings)
            self.assertIn("AdamW", err["message"])

            # 3. Explicit lycoris tilelang blocked on ROCm
            cfg_tile = self._krea2_base_cfg(
                root, optimizer_type="AdamW", network_module="lycoris.kohya", lycoris_kernel_backend="tilelang",
            )
            settings, err = self._run_inline(sd_scripts_preflight.prepare_settings(cfg_tile, [0], get_profile("krea2-lora")))
            self.assertIsNone(settings)
            self.assertIn("tilelang", err["message"])

            # 4. Safe ROCm config with AdamW + fp8_scaled passes!
            cfg_ok = self._krea2_base_cfg(
                root, optimizer_type="AdamW", fp8_scaled=True, convrot_int8=False, convrot_int8_bwd="bf16",
            )
            settings, err = self._run_inline(sd_scripts_preflight.prepare_settings(cfg_ok, [0], get_profile("krea2-lora")))
            self.assertIsNone(err)
            self.assertTrue(settings.config.get("fp8_scaled"))

            # 5. convrot_int8_bwd=int8 without Triton is blocked during check_input_files
            cfg_bwd = self._krea2_base_cfg(
                root, optimizer_type="AdamW", convrot_int8=True, convrot_int8_bwd="int8",
            )
            threads, err = self._run_inline(
                sd_scripts_preflight.check_input_files(
                    cfg_bwd, "krea2-lora",
                    subsets=[{"is_reg": False, "image_count": 1, "image_paths": [str(root / "train" / "1_subject" / "a.png")]}],
                )
            )
            self.assertIsNone(threads)
            self.assertIsNotNone(err)
            self.assertIn("Triton", err["message"])

    def test_cuda_preflight_unaffected_for_adamw8bit(self) -> None:
        cuda = _cuda_caps()
        p_sub, p_est = self._mock_step_estimator()
        with patch.object(sd_scripts_preflight, "get_accelerator_capabilities", return_value=cuda), \
             patch.object(supervisor, "is_rocm_backend", return_value=False), \
             p_sub, p_est:
            cfg = valid_training_config("anima-lora", optimizer_type="AdamW8bit")
            settings, err = asyncio.run(sd_scripts_preflight.prepare_settings(cfg, [0], get_profile("anima-lora")))
        self.assertIsNone(err)
        self.assertIsNotNone(settings)

    def test_compile_preflight_blocks_inductor_without_triton(self) -> None:
        win_rocm = _rocm_win_caps(multi_gpu=False, bnb_avail=False, triton_installed=False)
        linux_rocm = _rocm_linux_caps(triton_installed=True)
        residual = _rocm_win_caps(triton_installed=True)
        cuda_no_triton = _cuda_caps()
        cuda_no_triton["capabilities"]["triton"]["installed"] = False

        with patch.object(sd_scripts_preflight, "_settled_to_thread", side_effect=self._inline_to_thread):
            # 1. Windows ROCm: Anima compile (inductor) and SDXL torch_compile (inductor) blocked with compileTritonUnsupported.
            with patch.object(sd_scripts_preflight, "get_accelerator_capabilities", return_value=win_rocm):
                cfg_anima = valid_training_config("anima-lora", optimizer_type="AdamW", compile=True, compile_backend="inductor")
                settings, err = self._run_inline(sd_scripts_preflight.prepare_settings(cfg_anima, [0], get_profile("anima-lora")))
                self.assertIsNone(settings)
                self.assertIsNotNone(err)
                self.assertEqual(err["data"]["errorCode"], "compileTritonUnsupported")

                cfg_sdxl = valid_training_config("sdxl-lora", optimizer_type="AdamW", sdpa=True, xformers=False, torch_compile=True, dynamo_backend="inductor")
                settings_sdxl, err_sdxl = self._run_inline(sd_scripts_preflight.prepare_settings(cfg_sdxl, [0], get_profile("sdxl-lora")))
                self.assertIsNone(settings_sdxl)
                self.assertIsNotNone(err_sdxl)
                self.assertEqual(err_sdxl["data"]["errorCode"], "compileTritonUnsupported")

            for caps, code in [(residual, "compileTritonUnsupported"),
                               (_rocm_linux_caps(triton_installed=False), "compileTritonMissingBundled")]:
                with self.subTest(code=code), patch.object(sd_scripts_preflight, "get_accelerator_capabilities", return_value=caps):
                    cfg = valid_training_config("anima-lora", optimizer_type="AdamW", compile=True)
                    _, error = self._run_inline(sd_scripts_preflight.prepare_settings(cfg, [0], get_profile("anima-lora")))
                    self.assertEqual(error["data"]["errorCode"], code)

            # 2. NVIDIA CUDA without Triton installed: blocked with compileTritonNotInstalled.
            with patch.object(sd_scripts_preflight, "get_accelerator_capabilities", return_value=cuda_no_triton):
                cfg_cuda = valid_training_config("anima-lora", optimizer_type="AdamW8bit", compile=True, compile_backend="inductor")
                settings_cuda, err_cuda = self._run_inline(sd_scripts_preflight.prepare_settings(cfg_cuda, [0], get_profile("anima-lora")))
                self.assertIsNone(settings_cuda)
                self.assertIsNotNone(err_cuda)
                self.assertEqual(err_cuda["data"]["errorCode"], "compileTritonNotInstalled")

            # 3. Linux ROCm with bundled Triton installed: compile passes preflight.
            p_sub, p_est = self._mock_step_estimator()
            with patch.object(sd_scripts_preflight, "get_accelerator_capabilities", return_value=linux_rocm), \
                 patch.object(supervisor, "is_rocm_backend", return_value=True), \
                 p_sub, p_est:
                cfg_linux = valid_training_config("anima-lora", optimizer_type="AdamW", compile=True, compile_backend="inductor")
                settings_linux, err_linux = self._run_inline(sd_scripts_preflight.prepare_settings(cfg_linux, [0], get_profile("anima-lora")))
                self.assertIsNone(err_linux)
                self.assertIsNotNone(settings_linux)

        # 4. Krea 2 compile (inductor) blocked on Windows ROCm without Triton, allowed on Linux ROCm with Triton.
        with tempfile.TemporaryDirectory() as td, \
             patch.object(sd_scripts_preflight, "_settled_to_thread", side_effect=self._inline_to_thread):
            root = Path(td)
            krea_cfg = self._krea2_base_cfg(
                root, optimizer_type="AdamW", compile=True, compile_backend="inductor",
            )
            with patch.object(sd_scripts_preflight, "get_accelerator_capabilities", return_value=win_rocm):
                settings_win, err_win = self._run_inline(
                    sd_scripts_preflight.prepare_settings(dict(krea_cfg), [0], get_profile("krea2-lora"))
                )
                self.assertIsNone(settings_win)
                self.assertEqual(err_win["data"]["errorCode"], "compileTritonUnsupported")

            p_sub, p_est = self._mock_step_estimator()
            with patch.object(sd_scripts_preflight, "get_accelerator_capabilities", return_value=linux_rocm), \
                 patch.object(supervisor, "is_rocm_backend", return_value=True), \
                 p_sub, p_est:
                settings_linux, err_linux = self._run_inline(
                    sd_scripts_preflight.prepare_settings(dict(krea_cfg), [0], get_profile("krea2-lora"))
                )
                self.assertIsNone(err_linux)
                self.assertIsNotNone(settings_linux)

            with patch.object(sd_scripts_preflight, "get_accelerator_capabilities", return_value=residual):
                _, err_res = self._run_inline(
                    sd_scripts_preflight.prepare_settings(dict(krea_cfg), [0], get_profile("krea2-lora"))
                )
                self.assertEqual(err_res["data"]["errorCode"], "compileTritonUnsupported")
                _, err_bwd = self._run_inline(
                    sd_scripts_preflight.check_input_files(
                        {**krea_cfg, "compile": False, "convrot_int8": True, "convrot_int8_bwd": "int8"},
                        "krea2-lora",
                        subsets=[{"is_reg": False, "image_count": 1, "image_paths": [str(root / "train" / "1_subject" / "a.png")]}],
                    )
                )
                self.assertIsNotNone(err_bwd)
                self.assertIn("Triton", err_bwd["message"])


if __name__ == "__main__":
    unittest.main()
