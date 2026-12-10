import ast
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import runtime_profiles as rp


def _host(gpus, *, has_kfd=None):
    return {
        "gpus": gpus,
        "has_nvidia": any(g["vendor"] == "nvidia" for g in gpus),
        "has_amd": any(g["vendor"] == "amd" for g in gpus),
        "has_amd_discrete": any(g["vendor"] == "amd" and not g["is_integrated"] for g in gpus),
        "has_kfd": has_kfd,
    }


class RuntimeProfilesStdlibOnlyTests(unittest.TestCase):
    def test_module_uses_only_python_stdlib(self):
        source_path = Path(rp.__file__)
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        stdlib = sys.stdlib_module_names
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    self.assertIn(top, stdlib, f"Non-stdlib import found: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top = node.module.split(".", 1)[0]
                    self.assertIn(top, stdlib, f"Non-stdlib import found: {node.module}")


class ProfileDefinitionAndSelectionTests(unittest.TestCase):
    def test_standard_profiles_match_specification(self):
        cuda = rp.get_profile("cuda130")
        self.assertEqual(cuda.backend, "cuda")
        self.assertEqual(cuda.vendor, "nvidia")
        self.assertEqual(cuda.torch, "2.12.1+cu130")
        self.assertEqual(cuda.torchvision, "0.27.1+cu130")
        self.assertEqual(cuda.pytorch_index, "https://download.pytorch.org/whl/cu130")
        self.assertEqual(cuda.xformers, "0.0.35")
        self.assertEqual(
            cuda.backend_packages,
            ("nvidia-ml-py==13.595.45", "bitsandbytes==0.50.2", "onnxruntime-gpu==1.27.0"),
        )
        self.assertEqual(cuda.triton_spec("win32"), "triton-windows>=3.7.1,<3.8")
        self.assertEqual(cuda.triton_spec("linux"), "triton==3.7.1")

        rocm_linux = rp.get_profile("rocm_linux")
        self.assertEqual(rocm_linux.backend, "rocm")
        self.assertEqual(rocm_linux.vendor, "amd")
        self.assertEqual(rocm_linux.platform, "linux")
        self.assertEqual(rocm_linux.torch, "2.12.1+rocm7.2")
        self.assertEqual(rocm_linux.torchvision, "0.27.1+rocm7.2")
        self.assertEqual(rocm_linux.pytorch_index, "https://download.pytorch.org/whl/rocm7.2")
        self.assertEqual(rocm_linux.backend_packages, ("bitsandbytes==0.50.2", "onnxruntime"))
        self.assertIsNone(rocm_linux.triton_spec("linux"))

        rocm_win = rp.get_profile("rocm_win")
        self.assertEqual(rocm_win.backend, "rocm")
        self.assertEqual(rocm_win.vendor, "amd")
        self.assertEqual(rocm_win.platform, "win32")
        self.assertEqual(rocm_win.rocm_sdk_base, "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/")
        self.assertEqual(len(rocm_win.rocm_sdk_urls), 4)
        self.assertTrue(any("rocm_sdk_core-7.2.1-py3-none-win_amd64.whl" in u for u in rocm_win.rocm_sdk_urls))
        self.assertTrue(any("rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl" in u for u in rocm_win.rocm_sdk_urls))
        self.assertTrue(any("rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl" in u for u in rocm_win.rocm_sdk_urls))
        self.assertTrue(any("rocm-7.2.1.tar.gz" in u for u in rocm_win.rocm_sdk_urls))
        self.assertEqual(rocm_win.torch, "2.9.1+rocm7.2.1")
        self.assertEqual(rocm_win.torchvision, "0.24.1+rocm7.2.1")
        self.assertEqual(len(rocm_win.torch_urls), 2)
        self.assertTrue(any("torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl" in u for u in rocm_win.torch_urls))
        self.assertTrue(any("torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl" in u for u in rocm_win.torch_urls))
        self.assertEqual(rocm_win.backend_packages, ("onnxruntime-directml",))
        self.assertIsNone(rocm_win.triton_spec("win32"))
        self.assertIn("26.2.2", rocm_win.prerequisites_zh or "")
        self.assertIn("26.2.2", rocm_win.prerequisites_en or "")

        with self.assertRaises(KeyError):
            rp.get_profile("nonexistent")

    def test_integrated_gpu_classification(self):
        self.assertTrue(rp.is_integrated_gpu_name("AMD Radeon(TM) Graphics", "amd"))
        self.assertTrue(rp.is_integrated_gpu_name("AMD Radeon Graphics", "amd"))
        self.assertTrue(rp.is_integrated_gpu_name("AMD Radeon(TM) 610M", "amd"))
        self.assertTrue(rp.is_integrated_gpu_name("AMD Radeon 780M Graphics", "amd"))
        self.assertFalse(rp.is_integrated_gpu_name("AMD Radeon RX 7900 XTX", "amd"))
        self.assertFalse(rp.is_integrated_gpu_name("AMD Radeon RX 9070 XT", "amd"))
        self.assertFalse(rp.is_integrated_gpu_name("AMD Radeon PRO W7900", "amd"))
        self.assertFalse(rp.is_integrated_gpu_name("AMD Radeon 8060S Graphics", "amd"))
        self.assertFalse(rp.is_integrated_gpu_name("NVIDIA GeForce RTX 4090", "nvidia"))

    def test_auto_select_prefers_cuda_when_nvidia_dgpu_and_amd_igpu_coexist(self):
        host = _host([
            {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": 24576, "pnp_id": "PCI\\VEN_10DE"},
            {"name": "AMD Radeon(TM) Graphics", "vendor": "amd", "is_integrated": True, "vram_mb": 512, "pnp_id": "PCI\\VEN_1002"},
        ])
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            self.assertEqual(rp.select_profile("auto", "win32", host).profile_id, "cuda130")
            self.assertEqual(rp.select_profile("auto", "linux", host).profile_id, "cuda130")

    def test_auto_select_rocm_by_platform_for_amd_host(self):
        host = _host([
            {"name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "is_integrated": False, "vram_mb": 24576, "pnp_id": "PCI\\VEN_1002"},
        ])
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            self.assertEqual(rp.select_profile("auto", "win32", host).profile_id, "rocm_win")
            self.assertEqual(rp.select_profile("auto", "linux", host).profile_id, "rocm_linux")

    def test_auto_select_falls_back_to_cuda130_when_no_gpu(self):
        host = _host([])
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            self.assertEqual(rp.select_profile("auto", "win32", host).profile_id, "cuda130")
            self.assertEqual(rp.select_profile("auto", "linux", host).profile_id, "cuda130")

    def test_explicit_backend_and_env_override(self):
        nv_host = _host([
            {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": 24576, "pnp_id": None},
        ])
        self.assertEqual(rp.select_profile("rocm", "win32", nv_host).profile_id, "rocm_win")
        self.assertEqual(rp.select_profile("rocm", "linux", nv_host).profile_id, "rocm_linux")

        with patch.dict(os.environ, {rp.ENV_GPU_BACKEND: "rocm"}):
            self.assertEqual(rp.select_profile("auto", "linux", nv_host).profile_id, "rocm_linux")
            # Explicit argument overrides env var
            self.assertEqual(rp.select_profile("cuda", "linux", nv_host).profile_id, "cuda130")


class VenvDetectionAndMismatchTests(unittest.TestCase):
    def test_legacy_cuda_venv_without_marker_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv_root = Path(tmp) / "venv"
            dist_info = venv_root / "Lib" / "site-packages" / "torch-2.12.1+cu130.dist-info"
            dist_info.mkdir(parents=True)
            (dist_info / "METADATA").write_text(
                "Metadata-Version: 2.1\nName: torch\nVersion: 2.12.1+cu130\n",
                encoding="utf-8",
            )
            self.assertIsNone(rp.read_venv_profile_marker(venv_root))
            self.assertEqual(rp.detect_installed_backend(venv_root=venv_root), "cuda")

    def test_marker_roundtrip_and_fallback_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv_root = Path(tmp) / "venv"
            marker = rp.write_venv_profile_marker(venv_root, rp.ROCM_WIN_PROFILE)
            self.assertEqual(marker.name, rp.VENV_PROFILE_MARKER)
            data = rp.read_venv_profile_marker(venv_root)
            self.assertIsNotNone(data)
            self.assertEqual(data["profile_id"], "rocm_win")
            self.assertEqual(data["backend"], "rocm")
            # Even before torch dist-info exists, marker identifies backend
            self.assertEqual(rp.detect_installed_backend(venv_root=venv_root), "rocm")
            # Explicit torch version takes precedence over marker
            self.assertEqual(
                rp.detect_installed_backend(venv_root=venv_root, installed_torch_version="2.12.1+cu130"),
                "cuda",
            )

    def test_venv_root_for_python(self):
        win_root = rp.venv_root_for_python(Path("/tmp/myvenv/Scripts/python.exe"))
        self.assertEqual(win_root.name, "myvenv")
        linux_root = rp.venv_root_for_python(Path("/tmp/myvenv/bin/python"))
        self.assertEqual(linux_root.name, "myvenv")

    def test_mismatch_cuda_venv_moved_to_amd_host(self):
        amd_host = _host([
            {"name": "AMD Radeon RX 9070 XT", "vendor": "amd", "is_integrated": False, "vram_mb": 16384, "pnp_id": "PCI\\VEN_1002"},
        ])
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            res = rp.check_venv_hardware_mismatch("cuda", amd_host, requested_backend="auto", venv_path="venv")
        self.assertTrue(res["mismatch"])
        self.assertEqual(res["installed_backend"], "cuda")
        self.assertEqual(res["expected_backend"], "rocm")
        self.assertEqual(res["reason"], "cuda_venv_on_amd_host")
        self.assertNotIn("删除", res["message_zh"])
        self.assertNotIn("delete", res["message_en"].lower())
        self.assertIn("独立", res["message_zh"])
        self.assertIn("start.bat", res["message_zh"])
        self.assertIn("RX 9070 XT", res["message_zh"])

    def test_mismatch_rocm_venv_moved_to_nvidia_host(self):
        nv_host = _host([
            {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": 24576, "pnp_id": "PCI\\VEN_10DE"},
        ])
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            res = rp.check_venv_hardware_mismatch("rocm", nv_host, requested_backend="auto", venv_path="venv")
        self.assertTrue(res["mismatch"])
        self.assertEqual(res["reason"], "rocm_venv_on_nvidia_host")
        self.assertIn("start.sh", res["message_en"])

    def test_mismatch_explicit_backend_conflict(self):
        nv_host = _host([
            {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": 24576, "pnp_id": None},
        ])
        res = rp.check_venv_hardware_mismatch("cuda", nv_host, requested_backend="rocm", venv_path="venv")
        self.assertTrue(res["mismatch"])
        self.assertEqual(res["reason"], "requested_backend_conflict")
        self.assertEqual(res["expected_backend"], "rocm")

    def test_no_false_positive_for_same_vendor_or_nvidia_with_amd_igpu(self):
        nv_plus_amd_igpu = _host([
            {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": 24576, "pnp_id": None},
            {"name": "AMD Radeon(TM) Graphics", "vendor": "amd", "is_integrated": True, "vram_mb": 512, "pnp_id": None},
        ])
        amd_only = _host([
            {"name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "is_integrated": False, "vram_mb": 24576, "pnp_id": None},
        ])
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            self.assertFalse(rp.check_venv_hardware_mismatch("cuda", nv_plus_amd_igpu, "auto")["mismatch"])
            self.assertFalse(rp.check_venv_hardware_mismatch("rocm", amd_only, "auto")["mismatch"])
            self.assertFalse(rp.check_venv_hardware_mismatch("cuda", _host([]), "auto")["mismatch"])
            self.assertFalse(rp.check_venv_hardware_mismatch(None, amd_only, "auto")["mismatch"])

    def test_system_python_and_external_dir_mismatch_never_suggests_deleting_dir(self):
        amd_host = _host([
            {"name": "AMD Radeon RX 9070 XT", "vendor": "amd", "is_integrated": False, "vram_mb": 16384, "pnp_id": "PCI\\VEN_1002"},
        ])
        for target_path in ("/usr", "/tmp/external-python"):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop(rp.ENV_GPU_BACKEND, None)
                res = rp.check_venv_hardware_mismatch(
                    "cuda",
                    amd_host,
                    requested_backend="auto",
                    venv_path=target_path,
                    python_executable="/usr/bin/python3.12",
                    platform_name="linux",
                )
            self.assertTrue(res["mismatch"])
            self.assertNotIn("删除", res["message_zh"])
            self.assertNotIn("delete", res["message_en"].lower())
            self.assertIn("--use-system-python", res["message_zh"])

    def test_windows_venv_mismatch_does_not_recommend_unsupported_venv_flag(self):
        amd_host = _host([
            {"name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "is_integrated": False, "vram_mb": 24576, "pnp_id": None},
        ])
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            res = rp.check_venv_hardware_mismatch(
                "cuda",
                amd_host,
                requested_backend="auto",
                venv_path="venv",
                platform_name="win32",
            )
        self.assertTrue(res["mismatch"])
        self.assertIn("start.bat", res["message_zh"])
        self.assertNotIn("--venv", res["message_zh"])
        self.assertNotIn("--venv", res["message_en"])

    def test_is_venv_python_distinguishes_system_from_pyvenv_cfg(self):
        self.assertFalse(rp.is_venv_python("/usr/bin/python3.12"))
        self.assertFalse(rp.is_venv_python("/bin/python3.12"))
        with tempfile.TemporaryDirectory() as tmp:
            venv_dir = Path(tmp) / "venv"
            (venv_dir / "bin").mkdir(parents=True)
            py_exe = venv_dir / "bin" / "python"
            py_exe.write_text("", encoding="utf-8")
            self.assertFalse(rp.is_venv_python(py_exe))
            (venv_dir / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
            self.assertTrue(rp.is_venv_python(py_exe))


class VersionMatchAndFormattingTests(unittest.TestCase):
    def test_torch_version_matches_profile(self):
        self.assertTrue(rp.torch_version_matches_profile("2.12.1+cu130", "0.27.1+cu130", "cuda130"))
        self.assertFalse(rp.torch_version_matches_profile("2.12.1+cu128", "0.27.1+cu128", "cuda130"))

        self.assertTrue(rp.torch_version_matches_profile("2.12.1+rocm7.2", "0.27.1+rocm7.2", "rocm_linux"))
        self.assertTrue(rp.torch_version_matches_profile("2.12.1+rocm7.2.1", "0.27.1+rocm7.2.1", "rocm_linux"))
        self.assertFalse(rp.torch_version_matches_profile("2.12.1+cu130", "0.27.1+cu130", "rocm_linux"))

        self.assertTrue(rp.torch_version_matches_profile("2.9.1+rocm7.2.1", "0.24.1+rocm7.2.1", "rocm_win"))
        self.assertFalse(rp.torch_version_matches_profile("2.9.1+rocm7.2", "0.24.1+rocm7.2", "rocm_win"))
        self.assertFalse(rp.torch_version_matches_profile(None, "0.24.1+rocm7.2.1", "rocm_win"))

    def test_format_install_plan_contains_gpus_backend_and_packages(self):
        win_amd_host = _host([
            {"name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "is_integrated": False, "vram_mb": 24576, "pnp_id": "PCI\\VEN_1002"},
        ])
        text = rp.format_install_plan(win_amd_host, rp.ROCM_WIN_PROFILE, requested_backend="auto", platform_name="win32")
        self.assertIn("AMD Radeon RX 7900 XTX", text)
        self.assertIn("AMD ROCm 7.2.1 (Windows)", text)
        self.assertIn("torch==2.9.1+rocm7.2.1", text)
        self.assertIn("torchvision==0.24.1+rocm7.2.1", text)
        self.assertIn("rocm_sdk_core-7.2.1-py3-none-win_amd64.whl", text)
        self.assertIn("onnxruntime-directml", text)
        self.assertIn("requirements.txt", text)
        self.assertIn("26.2.2", text)

        dual_host = _host([
            {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": 24576, "pnp_id": None},
            {"name": "AMD Radeon(TM) Graphics", "vendor": "amd", "is_integrated": True, "vram_mb": 512, "pnp_id": None},
        ])
        cuda_text = rp.format_install_plan(dual_host, rp.CUDA130_PROFILE, requested_backend="auto", platform_name="win32")
        self.assertIn("RTX 4090", cuda_text)
        self.assertIn("NVIDIA CUDA 13.0", cuda_text)
        self.assertIn("nvidia-ml-py==13.595.45", cuda_text)
        self.assertIn("onnxruntime-gpu==1.27.0", cuda_text)
        self.assertIn("优先选用 NVIDIA", cuda_text)

        # Install plan reflects ONNXRUNTIME_VERSION and ANIMA_SKIP_PREPARE_ONNXRUNTIME overrides
        with patch.dict(os.environ, {rp.ENV_ONNXRUNTIME_VERSION: "1.20.1"}, clear=False):
            os.environ.pop(rp.ENV_SKIP_PREPARE_ONNXRUNTIME, None)
            custom_plan = rp.format_install_plan(dual_host, rp.CUDA130_PROFILE, platform_name="win32")
        self.assertIn("onnxruntime-gpu==1.20.1", custom_plan)
        self.assertNotIn("onnxruntime-gpu==1.27.0", custom_plan)

        with patch.dict(os.environ, {rp.ENV_SKIP_PREPARE_ONNXRUNTIME: "1"}, clear=False):
            skipped_plan = rp.format_install_plan(dual_host, rp.CUDA130_PROFILE, platform_name="win32")
        self.assertNotIn("onnxruntime-gpu", skipped_plan)


class HostDetectionAndCLITests(unittest.TestCase):
    def test_windows_host_probe_merges_cim_and_nvidia_smi(self):
        cim_json = json.dumps([
            {"Name": "NVIDIA GeForce RTX 4090", "PNPDeviceID": "PCI\\VEN_10DE&DEV_2684", "AdapterRAM": 4293918720},
            {"Name": "AMD Radeon(TM) Graphics", "PNPDeviceID": "PCI\\VEN_1002&DEV_164E", "AdapterRAM": 536870912},
            {"Name": "Microsoft Remote Display Adapter", "PNPDeviceID": "SWD\\REMOTEDISPLAY", "AdapterRAM": 0},
        ])
        with patch.object(rp, "_probe_nvidia_smi", return_value=[
            {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": 24564, "pnp_id": None}
        ]), patch.object(rp.shutil, "which", return_value="powershell"), \
             patch.object(rp, "_run_probe", return_value=cim_json):
            info = rp.detect_host_gpus(platform_name="win32")
        self.assertTrue(info["has_nvidia"])
        self.assertTrue(info["has_amd"])
        self.assertFalse(info["has_amd_discrete"])
        self.assertIsNone(info["has_kfd"])
        self.assertEqual(len(info["gpus"]), 2)
        self.assertEqual(info["gpus"][0]["vram_mb"], 24564)
        self.assertTrue(info["gpus"][1]["is_integrated"])

    def test_cli_probe_and_check_mismatch_exit_codes(self):
        amd_host = _host([
            {"name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "is_integrated": False, "vram_mb": 24576, "pnp_id": None},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            venv_root = Path(tmp) / "venv"
            rp.write_venv_profile_marker(venv_root, rp.CUDA130_PROFILE)

            buf = io.StringIO()
            with patch.object(rp, "detect_host_gpus", return_value=amd_host), \
                 patch.dict(os.environ, {}, clear=False), \
                 patch.object(sys, "stdout", buf):
                os.environ.pop(rp.ENV_GPU_BACKEND, None)
                rc_probe = rp.main(["probe", "--platform", "win32", "--format", "json"])
            self.assertEqual(rc_probe, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["profile"]["profile_id"], "rocm_win")

            buf2 = io.StringIO()
            with patch.object(rp, "detect_host_gpus", return_value=amd_host), \
                 patch.dict(os.environ, {}, clear=False), \
                 patch.object(sys, "stdout", buf2):
                os.environ.pop(rp.ENV_GPU_BACKEND, None)
                rc_mismatch = rp.main(["check-mismatch", "--venv", str(venv_root), "--platform", "win32", "--format", "json"])
            self.assertEqual(rc_mismatch, 2)
            mismatch_payload = json.loads(buf2.getvalue())
            self.assertTrue(mismatch_payload["mismatch"])

            # Rewrite marker as rocm_win -> exit code 0
            rp.write_venv_profile_marker(venv_root, rp.ROCM_WIN_PROFILE)
            buf3 = io.StringIO()
            with patch.object(rp, "detect_host_gpus", return_value=amd_host), \
                 patch.dict(os.environ, {}, clear=False), \
                 patch.object(sys, "stdout", buf3):
                os.environ.pop(rp.ENV_GPU_BACKEND, None)
                rc_ok = rp.main(["check-mismatch", "--venv", str(venv_root), "--platform", "win32", "--format", "json"])
            self.assertEqual(rc_ok, 0)
            self.assertFalse(json.loads(buf3.getvalue())["mismatch"])


if __name__ == "__main__":
    unittest.main()
