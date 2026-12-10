"""Unit tests for ROCm runtime guards, capability APIs, and training preflight checks."""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.server.routes import environment as env_routes
from backend.server.routes import system as system_routes
from backend.training.core_registry import get_profile
from backend.training.execution import krea2_preflight, musubi_runtime, sd_scripts_preflight, supervisor
from tests.helpers import valid_training_config


def _rocm_win_caps(*, multi_gpu: bool = False, bnb_avail: bool = False, triton_installed: bool = False) -> dict:
    return {
        "vendor": "amd",
        "backend": "rocm",
        "backend_version": "7.2.1",
        "backend_label": "ROCm 7.2.1",
        "platform": "win32",
        "torch_version": "2.9.1+rocm7.2.1",
        "torch_device_type": "cuda",
        "visible_devices_env": "HIP_VISIBLE_DEVICES",
        "gpus": [
            {"index": 0, "name": "AMD Radeon RX 7900 XTX", "memory_gb": 24, "arch": "gfx1100", "is_integrated": False},
            {"index": 1, "name": "AMD Radeon(TM) Graphics", "memory_gb": 1, "arch": "gfx1036", "is_integrated": True},
        ],
        "capabilities": {
            "bf16": True,
            "tf32": False,
            "fp8_software_dequant": True,
            "fp8_scaled_mm_dtype": None,
            "sdpa": True,
            "flash_attn": {"supported": False, "installed": False, "can_install": False, "reason": "rocm_use_sdpa"},
            "xformers": {"supported": False, "installed": False, "can_install": False, "reason": "rocm_unsupported"},
            "triton": {
                "supported": False,
                "installed": triton_installed,
                "can_install": False,
                "package": None,
                "version": None,
                "reason": "rocm_windows_unsupported",
            },
            "moss_accel": {"supported": False, "can_install": False, "reason": "rocm_unsupported"},
            "bitsandbytes_8bit": {
                "supported": bnb_avail,
                "available": bnb_avail,
                "reason": None if bnb_avail else "rocm_windows_unsupported",
            },
            "lycoris_kernel_backend": "torch",
            "multi_gpu": multi_gpu,
            "onnx_providers": ["DmlExecutionProvider", "CPUExecutionProvider"],
        },
    }


def _rocm_linux_caps(*, triton_installed: bool = True) -> dict:
    caps = _rocm_win_caps(multi_gpu=True, bnb_avail=True, triton_installed=triton_installed)
    caps["platform"] = "linux"
    caps["backend_version"] = "7.2"
    caps["backend_label"] = "ROCm 7.2"
    caps["torch_version"] = "2.12.1+rocm7.2"
    caps["capabilities"]["triton"] = {
        "supported": True,
        "installed": triton_installed,
        "can_install": False,
        "package": "pytorch-triton-rocm" if triton_installed else None,
        "version": "3.7.0" if triton_installed else None,
        "reason": "bundled_with_rocm",
    }
    caps["capabilities"]["onnx_providers"] = ["MIGraphXExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"]
    return caps


def _cuda_caps() -> dict:
    return {
        "vendor": "nvidia",
        "backend": "cuda",
        "backend_version": "13.0",
        "backend_label": "CUDA 13.0",
        "platform": "win32",
        "torch_version": "2.12.1+cu130",
        "torch_device_type": "cuda",
        "visible_devices_env": "CUDA_VISIBLE_DEVICES",
        "gpus": [
            {"index": 0, "name": "NVIDIA GeForce RTX 4090", "memory_gb": 24, "arch": "sm_89", "is_integrated": False},
        ],
        "capabilities": {
            "bf16": True,
            "tf32": True,
            "fp8_software_dequant": True,
            "fp8_scaled_mm_dtype": "e4m3fn",
            "sdpa": True,
            "flash_attn": {"supported": True, "installed": False, "can_install": True, "reason": None},
            "xformers": {"supported": True, "installed": False, "can_install": True, "reason": None},
            "triton": {
                "supported": True,
                "installed": True,
                "can_install": True,
                "package": "triton-windows",
                "version": "3.7.1",
                "reason": None,
            },
            "moss_accel": {"supported": True, "can_install": True, "reason": None},
            "bitsandbytes_8bit": {"supported": True, "available": True, "reason": None},
            "lycoris_kernel_backend": "auto",
            "multi_gpu": True,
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

    def test_system_capabilities_endpoint_returns_accelerator_snapshot(self) -> None:
        caps = _rocm_win_caps()
        with patch("backend.utils.accelerator.get_accelerator_capabilities", return_value=caps):
            resp = self.client.get("/api/system/capabilities")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["backend"], "rocm")
        self.assertEqual(resp.json()["backend_label"], "ROCm 7.2.1")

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


class MusubiRuntimeRocmTests(unittest.TestCase):
    def test_bitsandbytes_is_not_mandatory_in_shared_runtime(self) -> None:
        self.assertNotIn("bitsandbytes", musubi_runtime._SHARED_RUNTIME_PACKAGES)
        reqs = musubi_runtime.runtime_requirements()
        self.assertNotIn("bitsandbytes", reqs)

    def test_metadata_only_check_accepts_rocm_and_cuda_and_rejects_cpu(self) -> None:
        reqs = {"torch": ">=2.9.1", "torchvision": ">=0.24.1"}
        with patch.object(musubi_runtime, "runtime_requirements", return_value=reqs):
            with patch.object(musubi_runtime, "installed_versions", return_value={"torch": "2.9.1+rocm7.2.1", "torchvision": "0.24.1+rocm7.2.1"}):
                status = musubi_runtime.shared_runtime_status(verify_imports=False)
                self.assertTrue(status["ok"], status["errors"])
            with patch.object(musubi_runtime, "installed_versions", return_value={"torch": "2.12.1+cu130", "torchvision": "0.27.1+cu130"}):
                status = musubi_runtime.shared_runtime_status(verify_imports=False)
                self.assertTrue(status["ok"], status["errors"])
            with patch.object(musubi_runtime, "installed_versions", return_value={"torch": "2.12.1+cpu", "torchvision": "0.27.1+cpu"}):
                status = musubi_runtime.shared_runtime_status(verify_imports=False)
                self.assertFalse(status["ok"])

    def test_verify_imports_accepts_torch_hip_without_cuda(self) -> None:
        reqs = {"torch": ">=2.9.1", "torchvision": ">=0.24.1"}
        fake_torch = types.ModuleType("torch")
        fake_torch.__file__ = "/fake/torch/__init__.py"
        fake_torch.version = SimpleNamespace(cuda=None, hip="7.2.1-abc")
        fake_tv = types.ModuleType("torchvision")
        fake_tf = types.ModuleType("transformers")
        fake_tf.Qwen3VLConfig = object
        fake_tf.Qwen3VLForConditionalGeneration = object

        with patch.object(musubi_runtime, "runtime_requirements", return_value=reqs), \
             patch.object(musubi_runtime, "installed_versions", return_value={"torch": "2.9.1+rocm7.2.1", "torchvision": "0.24.1+rocm7.2.1"}), \
             patch.dict(sys.modules, {"torch": fake_torch, "torchvision": fake_tv, "transformers": fake_tf}):
            status = musubi_runtime.shared_runtime_status(verify_imports=True)
        self.assertTrue(status["ok"], status["errors"])
        self.assertEqual(status["torch_hip"], "7.2.1-abc")


class SupervisorRocmGuardsTests(unittest.TestCase):
    def test_lycoris_kernel_backend_forced_to_torch_on_rocm(self) -> None:
        with patch.object(supervisor, "is_rocm_backend", return_value=True):
            self.assertEqual(supervisor.detect_lycoris_kernel_backend("auto"), ("torch", ""))
            self.assertEqual(supervisor.detect_lycoris_kernel_backend("torch"), ("torch", ""))
            backend, warn = supervisor.detect_lycoris_kernel_backend("tilelang")
            self.assertEqual(backend, "torch")
            self.assertIn("tilelang", warn)
        with patch.object(supervisor, "is_rocm_backend", return_value=False):
            self.assertEqual(supervisor.detect_lycoris_kernel_backend("auto"), ("auto", ""))

    def test_windows_rocm_sets_aotriton_env_and_respects_user_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with patch.object(supervisor, "is_rocm_backend", return_value=True), \
                 patch.object(supervisor.sys, "platform", "win32"):
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", None)
                    env = supervisor._build_train_env(td, "task1")
                    self.assertEqual(env.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"), "1")
                with patch.dict(os.environ, {"TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "0"}, clear=False):
                    env = supervisor._build_train_env(td, "task2")
                    self.assertEqual(env.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"), "0")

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

            async def run_default():
                loop = asyncio.get_running_loop()
                with patch.object(supervisor, "_get_trainer_script", return_value=Path(__file__)), \
                     patch.object(supervisor, "get_engine", return_value=fake_engine), \
                     patch.object(supervisor, "get_accelerator_capabilities", return_value=win_rocm), \
                     patch.object(supervisor, "is_rocm_backend", return_value=True), \
                     patch.object(supervisor, "save_config_snapshot"), \
                     patch.object(supervisor, "_read_run_meta", return_value={}), \
                     patch.object(supervisor, "_log_run_start"), \
                     patch.object(loop, "run_in_executor", return_value=MagicMock()), \
                     patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("HIP_VISIBLE_DEVICES", None)
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                    return supervisor.run_train(str(toml_path), gpu_ids=None, run_dir=td, artifact_dir=td, reserved_task=captured_task)

            res2 = asyncio.run(run_default())
            self.assertEqual(res2["status"], "success")
            self.assertEqual(captured_task.environ["HIP_VISIBLE_DEVICES"], "1")
            self.assertEqual(captured_task.environ["CUDA_VISIBLE_DEVICES"], "1")

            # 3. Explicit gpu_ids=[0] mirrors HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES
            async def run_explicit():
                loop = asyncio.get_running_loop()
                with patch.object(supervisor, "_get_trainer_script", return_value=Path(__file__)), \
                     patch.object(supervisor, "get_engine", return_value=fake_engine), \
                     patch.object(supervisor, "get_accelerator_capabilities", return_value=win_rocm), \
                     patch.object(supervisor, "is_rocm_backend", return_value=True), \
                     patch.object(supervisor, "save_config_snapshot"), \
                     patch.object(supervisor, "_read_run_meta", return_value={}), \
                     patch.object(supervisor, "_log_run_start"), \
                     patch.object(loop, "run_in_executor", return_value=MagicMock()), \
                     patch("torch.cuda.device_count", return_value=2):
                    return supervisor.run_train(str(toml_path), gpu_ids=[0], run_dir=td, artifact_dir=td, reserved_task=captured_task)

            with patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""}):
                res3 = asyncio.run(run_explicit())
            self.assertEqual(res3["status"], "success")
            self.assertEqual(captured_task.environ["HIP_VISIBLE_DEVICES"], "0")
            self.assertEqual(captured_task.environ["CUDA_VISIBLE_DEVICES"], "0")

            with patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "1"}):
                self.assertEqual(asyncio.run(run_explicit())["status"], "success")
            self.assertEqual(captured_task.environ["HIP_VISIBLE_DEVICES"], "1")
            self.assertEqual(captured_task.environ["CUDA_VISIBLE_DEVICES"], "1")

    def test_detect_attention_backend_downgrades_xformers_and_rejects_flash_on_rocm(self) -> None:
        with patch.object(supervisor, "is_rocm_backend", return_value=True):
            actual_xf, warn_xf = supervisor.detect_attention_backend("xformers")
            self.assertEqual(actual_xf, "torch")
            self.assertIn("ROCm", warn_xf)

            actual_fa, warn_fa = supervisor.detect_attention_backend("flash")
            self.assertEqual(actual_fa, "torch")
            self.assertIn("ROCm", warn_fa)


class PreflightRocmGuardsTests(unittest.TestCase):
    def _mock_step_estimator(self):
        return (
            patch.object(sd_scripts_preflight, "_registered_dataset_subsets", return_value=[{"is_reg": False, "image_count": 4, "image_paths": []}]),
            patch.object(sd_scripts_preflight, "estimate_training_steps", return_value={"total_steps": 100, "gpu_processes": 1}),
        )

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

    def test_sd_scripts_preflight_convrot_int8_bwd_message_not_hardcoded_cuda(self) -> None:
        win_rocm = _rocm_win_caps(triton_installed=False)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "1_sub"
            ds.mkdir()
            (ds / "a.png").write_bytes(b"png")
            model = root / "m.safetensors"
            model.write_bytes(b"m")
            cfg = {
                "train_data_dir": str(root),
                "pretrained_model_name_or_path": str(model),
                "convrot_int8_bwd": "int8",
            }
            subsets = [{"is_reg": False, "image_count": 1, "image_paths": [str(ds / "a.png")]}]
            with patch.object(sd_scripts_preflight, "get_accelerator_capabilities", return_value=win_rocm), \
                 patch.object(sd_scripts_preflight.train_utils, "validate_model", return_value=(True, "")), \
                 patch("backend.training.config.moss_image.validate_model_files", return_value=[]), \
                 patch("backend.training.config.moss_image.validate_captions", return_value=[]):
                _, err = asyncio.run(sd_scripts_preflight.check_input_files(cfg, "moss-image-lora", subsets=subsets))
        self.assertIsNotNone(err)
        self.assertNotIn("CUDA", err["message"])
        self.assertIn("bf16", err["message"])

    def test_krea2_preflight_rocm_guards_and_fp8_allowed(self) -> None:
        win_rocm = _rocm_win_caps(multi_gpu=False, bnb_avail=False, triton_installed=False)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("dit.safetensors", "vae.safetensors", "te.safetensors"):
                (root / name).write_bytes(b"ok")
            base_cfg = {
                "dit": str(root / "dit.safetensors"),
                "vae": str(root / "vae.safetensors"),
                "text_encoder": str(root / "te.safetensors"),
                "train_data_dir": str(root),
                "dataset_cache_dir": str(root / ".cache"),
                "optimizer_type": "bitsandbytes.optim.AdamW8bit",
                "gpu_ids": [0, 1],
                "network_module": "lycoris.kohya",
                "lycoris_kernel_backend": "tilelang",
                "convrot_int8": True,
                "convrot_int8_bwd": "int8",
                "fp8_base": True,
                "fp8_scaled": True,
            }
            fake_cache = {"image_count": 2, "ready": True, "conflicts": []}
            with patch.object(krea2_preflight, "shared_runtime_status", return_value={"ok": True, "errors": []}), \
                 patch.object(krea2_preflight, "get_accelerator_capabilities", return_value=win_rocm), \
                 patch.object(krea2_preflight, "dataset_groups", return_value=[]), \
                 patch.object(krea2_preflight, "get_krea2_cache_status", return_value=fake_cache):
                res = krea2_preflight.krea2_preflight(base_cfg, require_cache=True)
                self.assertFalse(res["ok"])
                joined = "\n".join(res["errors"])
                self.assertIn("Windows ROCm", joined)
                self.assertIn("tilelang", joined)
                self.assertIn("AdamW", joined)
                self.assertIn("bf16", joined)
                self.assertNotIn("fp8", joined.lower())

                # Safe ROCm config with AdamW + fp8_base/fp8_scaled passes!
                ok_cfg = {
                    **base_cfg,
                    "optimizer_type": "AdamW",
                    "gpu_ids": [0],
                    "lycoris_kernel_backend": "auto",
                    "convrot_int8": False,
                    "convrot_int8_bwd": "bf16",
                }
                res_ok = krea2_preflight.krea2_preflight(ok_cfg, require_cache=True)
                self.assertTrue(res_ok["ok"], res_ok["errors"])

                # Explicit gpu_ids parameter is honored even after caller pops gpu_ids from config
                # (e.g., launch_krea2.prepare_cache), blocking multi-GPU before cache files are cleared.
                cfg_popped = {k: v for k, v in ok_cfg.items() if k != "gpu_ids"}
                res_popped = krea2_preflight.krea2_preflight(cfg_popped, require_cache=False, gpu_ids=[0, 1])
                self.assertFalse(res_popped["ok"])
                self.assertTrue(any("Windows ROCm" in err for err in res_popped["errors"]))

    def test_krea2_prepare_cache_blocks_windows_rocm_multigpu_before_clearing_cache(self) -> None:
        from backend.training.execution import launch_krea2

        win_rocm = _rocm_win_caps(multi_gpu=False, bnb_avail=False, triton_installed=False)

        async def _inline_to_thread(func, /, *args, **kwargs):
            return func(*args, **kwargs)

        def _run_inline(coro):
            try:
                coro.send(None)
            except StopIteration as stop:
                return stop.value
            finally:
                coro.close()
            raise AssertionError("Unexpected suspension")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("dit.safetensors", "vae.safetensors", "te.safetensors"):
                (root / name).write_bytes(b"ok")
            cfg = {
                "model_train_type": "krea2-lora",
                "dit": str(root / "dit.safetensors"),
                "vae": str(root / "vae.safetensors"),
                "text_encoder": str(root / "te.safetensors"),
                "train_data_dir": str(root),
                "dataset_cache_dir": str(root / ".cache"),
                "output_name": "krea2_test",
                "optimizer_type": "AdamW",
                "gpu_ids": [0, 1],
                "_cache_action": "rebuild",
            }
            fake_cache = {"image_count": 2, "ready": False, "conflicts": []}
            with patch.object(launch_krea2, "_settled_to_thread", side_effect=_inline_to_thread), \
                 patch.object(launch_krea2, "validate_krea2_config", return_value=[]), \
                 patch.object(krea2_preflight, "shared_runtime_status", return_value={"ok": True, "errors": []}), \
                 patch.object(krea2_preflight, "get_accelerator_capabilities", return_value=win_rocm), \
                 patch.object(krea2_preflight, "dataset_groups", return_value=[]), \
                 patch.object(krea2_preflight, "get_krea2_cache_status", return_value=fake_cache), \
                 patch.object(launch_krea2, "prepare_cache_choice", side_effect=AssertionError("must not touch cache")) as choice_mock, \
                 patch.object(launch_krea2, "clear_cache_files", side_effect=AssertionError("must not clear cache")) as clear_mock:
                res = _run_inline(launch_krea2.prepare_cache(cfg, MagicMock()))
            self.assertEqual(res["status"], "error")
            self.assertIn("Windows ROCm", res["message"])
            choice_mock.assert_not_called()
            clear_mock.assert_not_called()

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
        def _run_inline(coro):
            try:
                coro.send(None)
            except StopIteration as stop:
                return stop.value
            finally:
                coro.close()
            raise AssertionError("Unexpected suspension")

        async def _inline_to_thread(func, /, *args, **kwargs):
            return func(*args, **kwargs)

        win_rocm = _rocm_win_caps(multi_gpu=False, bnb_avail=False, triton_installed=False)
        linux_rocm = _rocm_linux_caps(triton_installed=True)
        cuda_no_triton = _cuda_caps()
        cuda_no_triton["capabilities"]["triton"]["installed"] = False

        # 1. Windows ROCm: Anima compile (inductor) and SDXL torch_compile (inductor) blocked with compileTritonUnsupported.
        with patch.object(sd_scripts_preflight, "get_accelerator_capabilities", return_value=win_rocm):
            cfg_anima = valid_training_config("anima-lora", optimizer_type="AdamW", compile=True, compile_backend="inductor")
            settings, err = _run_inline(sd_scripts_preflight.prepare_settings(cfg_anima, [0], get_profile("anima-lora")))
            self.assertIsNone(settings)
            self.assertIsNotNone(err)
            self.assertEqual(err["data"]["errorCode"], "compileTritonUnsupported")

            cfg_sdxl = valid_training_config("sdxl-lora", optimizer_type="AdamW", sdpa=True, xformers=False, torch_compile=True, dynamo_backend="inductor")
            settings_sdxl, err_sdxl = _run_inline(sd_scripts_preflight.prepare_settings(cfg_sdxl, [0], get_profile("sdxl-lora")))
            self.assertIsNone(settings_sdxl)
            self.assertIsNotNone(err_sdxl)
            self.assertEqual(err_sdxl["data"]["errorCode"], "compileTritonUnsupported")

        # 2. NVIDIA CUDA without Triton installed: blocked with compileTritonNotInstalled.
        with patch.object(sd_scripts_preflight, "get_accelerator_capabilities", return_value=cuda_no_triton):
            cfg_cuda = valid_training_config("anima-lora", optimizer_type="AdamW8bit", compile=True, compile_backend="inductor")
            settings_cuda, err_cuda = _run_inline(sd_scripts_preflight.prepare_settings(cfg_cuda, [0], get_profile("anima-lora")))
            self.assertIsNone(settings_cuda)
            self.assertIsNotNone(err_cuda)
            self.assertEqual(err_cuda["data"]["errorCode"], "compileTritonNotInstalled")

        # 3. Linux ROCm with bundled Triton installed: compile passes preflight.
        p_sub, p_est = self._mock_step_estimator()
        with patch.object(sd_scripts_preflight, "get_accelerator_capabilities", return_value=linux_rocm), \
             patch.object(sd_scripts_preflight, "_settled_to_thread", side_effect=_inline_to_thread), \
             patch.object(supervisor, "is_rocm_backend", return_value=True), \
             p_sub, p_est:
            cfg_linux = valid_training_config("anima-lora", optimizer_type="AdamW", compile=True, compile_backend="inductor")
            settings_linux, err_linux = _run_inline(sd_scripts_preflight.prepare_settings(cfg_linux, [0], get_profile("anima-lora")))
            self.assertIsNone(err_linux)
            self.assertIsNotNone(settings_linux)

        # 4. Krea 2 compile (inductor) blocked on Windows ROCm without Triton, allowed on Linux ROCm with Triton.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("dit.safetensors", "vae.safetensors", "te.safetensors"):
                (root / name).write_bytes(b"ok")
            krea_cfg = {
                "model_train_type": "krea2-lora",
                "dit": str(root / "dit.safetensors"),
                "vae": str(root / "vae.safetensors"),
                "text_encoder": str(root / "te.safetensors"),
                "train_data_dir": str(root),
                "dataset_cache_dir": str(root / ".cache"),
                "output_name": "krea2_test",
                "optimizer_type": "AdamW",
                "gpu_ids": [0],
                "compile": True,
                "compile_backend": "inductor",
            }
            fake_cache = {"image_count": 2, "ready": True, "conflicts": []}
            with patch.object(krea2_preflight, "shared_runtime_status", return_value={"ok": True, "errors": []}), \
                 patch.object(krea2_preflight, "dataset_groups", return_value=[]), \
                 patch.object(krea2_preflight, "get_krea2_cache_status", return_value=fake_cache):
                with patch.object(krea2_preflight, "get_accelerator_capabilities", return_value=win_rocm):
                    res_win = krea2_preflight.krea2_preflight(krea_cfg, require_cache=True)
                    self.assertFalse(res_win["ok"])
                    self.assertTrue(any("Triton" in e for e in res_win["errors"]))
                with patch.object(krea2_preflight, "get_accelerator_capabilities", return_value=linux_rocm):
                    res_linux = krea2_preflight.krea2_preflight(krea_cfg, require_cache=True)
                    self.assertTrue(res_linux["ok"], res_linux["errors"])


if __name__ == "__main__":
    unittest.main()
