import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from backend import launch_utils
from tools import ensure_runtime
from tools import runtime_profiles as rp


def _host(gpus):
    return {
        "gpus": gpus,
        "has_nvidia": any(g["vendor"] == "nvidia" for g in gpus),
        "has_amd": any(g["vendor"] == "amd" for g in gpus),
        "has_amd_discrete": any(g["vendor"] == "amd" and not g["is_integrated"] for g in gpus),
        "has_kfd": None,
    }


AMD_HOST = _host([
    {"name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "is_integrated": False, "vram_mb": 24576, "pnp_id": None},
])
NVIDIA_HOST = _host([
    {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": 24576, "pnp_id": None},
])
NO_GPU_HOST = _host([])


class EnsureRuntimeMismatchTests(unittest.TestCase):
    def test_cuda_venv_on_amd_host_exits_2_without_pip(self):
        err = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {}, clear=False),
            patch.object(ensure_runtime, "venv_root_for_python", return_value=Path(tmp)),
            patch.object(ensure_runtime, "package_version", return_value="2.12.1+cu130"),
            patch.object(ensure_runtime, "detect_host_gpus", return_value=AMD_HOST),
            patch.object(ensure_runtime, "pip") as pip_mock,
            redirect_stderr(err),
        ):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            rc = ensure_runtime.main([])

        self.assertEqual(rc, 2)
        pip_mock.assert_not_called()
        output = err.getvalue()
        self.assertNotIn("删除", output)
        self.assertNotIn("delete", output.lower())
        self.assertIn("RX 7900 XTX", output)

    def test_rocm_venv_on_nvidia_host_exits_2_without_pip(self):
        err = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {}, clear=False),
            patch.object(ensure_runtime, "venv_root_for_python", return_value=Path(tmp)),
            patch.object(ensure_runtime, "package_version", return_value="2.9.1+rocm7.2.1"),
            patch.object(ensure_runtime, "detect_host_gpus", return_value=NVIDIA_HOST),
            patch.object(ensure_runtime, "pip") as pip_mock,
            redirect_stderr(err),
        ):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            rc = ensure_runtime.main([])

        self.assertEqual(rc, 2)
        pip_mock.assert_not_called()
        self.assertIn("RTX 4090", err.getvalue())

    def test_explicit_backend_conflict_exits_2_without_pip(self):
        err = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ensure_runtime, "venv_root_for_python", return_value=Path(tmp)),
            patch.object(ensure_runtime, "package_version", return_value="2.12.1+cu130"),
            patch.object(ensure_runtime, "detect_host_gpus", return_value=NVIDIA_HOST),
            patch.object(ensure_runtime, "pip") as pip_mock,
            redirect_stderr(err),
        ):
            rc = ensure_runtime.main(["--backend", "rocm"])

        self.assertEqual(rc, 2)
        pip_mock.assert_not_called()

    def test_system_python_conflict_never_suggests_deleting_usr_or_writing_marker(self):
        err = io.StringIO()
        with (
            patch.dict(os.environ, {"ANIMA_USE_SYSTEM_PYTHON": "1"}, clear=False),
            patch.object(ensure_runtime.sys, "executable", "/usr/bin/python3.12"),
            patch.object(ensure_runtime.sys, "platform", "linux"),
            patch.object(ensure_runtime, "is_venv_python", return_value=False),
            patch.object(ensure_runtime, "package_version", return_value="2.12.1+cu130"),
            patch.object(ensure_runtime, "detect_host_gpus", return_value=AMD_HOST),
            patch.object(ensure_runtime, "pip") as pip_mock,
            patch.object(ensure_runtime, "write_venv_profile_marker") as marker_mock,
            redirect_stderr(err),
        ):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            rc = ensure_runtime.main([])

        self.assertEqual(rc, 2)
        pip_mock.assert_not_called()
        marker_mock.assert_not_called()
        output = err.getvalue()
        self.assertNotIn("删除", output)
        self.assertNotIn("delete", output.lower())
        self.assertIn("--use-system-python", output)


class EnsureRuntimeProfileSyncTests(unittest.TestCase):
    def test_skip_runtime_sync_accepts_compatible_rocm_torch(self):
        out = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {}, clear=False),
            patch.object(ensure_runtime, "venv_root_for_python", return_value=Path(tmp)),
            patch.object(ensure_runtime, "package_version", return_value="2.9.1+rocm7.2.1"),
            patch.object(ensure_runtime, "detect_host_gpus", return_value=AMD_HOST),
            patch.object(ensure_runtime, "_probe_gpu_torch", return_value=("2.9.1+rocm7.2.1", "rocm", "7.2.1")),
            patch.object(ensure_runtime, "pip") as pip_mock,
            redirect_stdout(out),
        ):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            rc = ensure_runtime.main(["--skip-runtime-sync"])

        self.assertEqual(rc, 0)
        pip_mock.assert_not_called()
        self.assertIn("ROCm", out.getvalue())

    def test_rocm_linux_sync_uses_rocm_index_skips_triton_and_preserves_migraphx(self):
        installed = {
            "torch": "2.11.0+rocm7.1",
            "torchvision": "0.26.0+rocm7.1",
            "bitsandbytes": None,
            "onnxruntime-ep-migraphx": "1.22.0",
        }

        def fake_pkg_version(name):
            return installed.get(name)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"PIP_INDEX_URL": "https://pypi.tuna.tsinghua.edu.cn/simple"}, clear=False),
            patch.object(ensure_runtime, "venv_root_for_python", return_value=Path(tmp)),
            patch.object(ensure_runtime, "package_version", side_effect=fake_pkg_version),
            patch.object(ensure_runtime, "detect_host_gpus", return_value=AMD_HOST),
            patch.object(rp, "sys", wraps=rp.sys) as rp_sys,
            patch.object(ensure_runtime, "pip", return_value=0) as pip_mock,
            patch.object(ensure_runtime, "sync_triton") as triton_mock,
        ):
            rp_sys.platform = "linux"
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            rc = ensure_runtime.main([])
            marker = rp.read_venv_profile_marker(tmp)

        self.assertEqual(rc, 0)
        triton_mock.assert_not_called()
        calls = [call.args for call in pip_mock.call_args_list]
        # 1. Core torch/torchvision uses --index-url rocm7.2 + --extra-index-url mirror
        self.assertEqual(calls[0][0:4], ("install", "--upgrade", "torch==2.12.1+rocm7.2", "torchvision==0.27.1+rocm7.2"))
        self.assertIn("--index-url", calls[0])
        self.assertEqual(calls[0][calls[0].index("--index-url") + 1], "https://download.pytorch.org/whl/rocm7.2")
        self.assertIn("--extra-index-url", calls[0])
        self.assertEqual(
            calls[0][calls[0].index("--extra-index-url") + 1],
            "https://pypi.tuna.tsinghua.edu.cn/simple",
        )
        # 2. bitsandbytes installed with --no-deps; onnxruntime NOT installed because migraphx is present
        self.assertIn(("install", "--no-deps", "bitsandbytes==0.50.2"), calls)
        self.assertFalse(any("onnxruntime" in " ".join(c) for c in calls))
        # 3. Profile marker written
        self.assertIsNotNone(marker)
        self.assertEqual(marker["profile_id"], "rocm_linux")

    def test_uv_pip_command_adds_unsafe_best_match_for_dual_index_and_maps_no_cache(self):
        cmd = ensure_runtime._build_uv_pip_command(
            "/usr/bin/uv",
            (
                "install",
                "--upgrade",
                "torch==2.12.1+rocm7.2",
                "--index-url",
                "https://download.pytorch.org/whl/rocm7.2",
                "--extra-index-url",
                "https://pypi.org/simple",
            ),
        )
        self.assertIn("--index-strategy", cmd)
        self.assertEqual(cmd[cmd.index("--index-strategy") + 1], "unsafe-best-match")

        cmd_nocache = ensure_runtime._build_uv_pip_command(
            "/usr/bin/uv",
            ("install", "--no-cache-dir", "--upgrade-strategy", "only-if-needed", "onnxruntime-directml"),
        )
        self.assertIn("--no-cache", cmd_nocache)
        self.assertNotIn("--no-cache-dir", cmd_nocache)
        self.assertNotIn("--upgrade-strategy", cmd_nocache)
        self.assertNotIn("only-if-needed", cmd_nocache)

    def test_rocm_win_bootstrap_installs_sdk_then_torch_then_directml_and_writes_marker(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {}, clear=False),
            patch.object(ensure_runtime, "venv_root_for_python", return_value=Path(tmp)),
            patch.object(ensure_runtime, "package_version", return_value=None),
            patch.object(ensure_runtime, "detect_host_gpus", return_value=AMD_HOST),
            patch.object(rp, "sys", wraps=rp.sys) as rp_sys,
            patch.object(ensure_runtime, "pip", return_value=0) as pip_mock,
            patch.object(ensure_runtime, "sync_triton") as triton_mock,
        ):
            rp_sys.platform = "win32"
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            rc = ensure_runtime.main(["--bootstrap", "--backend", "auto"])
            marker = rp.read_venv_profile_marker(tmp)

        self.assertEqual(rc, 0)
        triton_mock.assert_not_called()
        calls = [call.args for call in pip_mock.call_args_list]
        self.assertEqual(calls[0], ("install", "setuptools>=68,<82"))
        self.assertEqual(calls[1], ("install", "--no-cache-dir", *rp.ROCM_WIN_PROFILE.rocm_sdk_urls))
        self.assertEqual(calls[2], ("install", "--no-cache-dir", *rp.ROCM_WIN_PROFILE.torch_urls))
        self.assertEqual(calls[3], ("install", "--upgrade-strategy", "only-if-needed", "onnxruntime-directml"))
        self.assertFalse(any("bitsandbytes" in " ".join(c) for c in calls))
        self.assertFalse(any("xformers" in " ".join(c) for c in calls))
        self.assertEqual(marker["profile_id"], "rocm_win")
        self.assertEqual(marker["backend"], "rocm")

    def test_cuda_bootstrap_installs_equivalent_package_set(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {}, clear=False),
            patch.object(ensure_runtime, "venv_root_for_python", return_value=Path(tmp)),
            patch.object(ensure_runtime, "package_version", return_value=None),
            patch.object(ensure_runtime, "detect_host_gpus", return_value=NVIDIA_HOST),
            patch.object(ensure_runtime, "pip", return_value=0) as pip_mock,
            patch.object(ensure_runtime, "sync_triton") as triton_mock,
        ):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            rc = ensure_runtime.main(["--bootstrap", "--backend", "auto"])
            marker = rp.read_venv_profile_marker(tmp)

        self.assertEqual(rc, 0)
        triton_mock.assert_called_once()
        joined = [" ".join(call.args) for call in pip_mock.call_args_list]
        self.assertTrue(any("setuptools>=68,<82" in c for c in joined))
        self.assertTrue(any("torch==2.12.1+cu130" in c and "https://download.pytorch.org/whl/cu130" in c for c in joined))
        self.assertTrue(any("nvidia-ml-py==13.595.45" in c for c in joined))
        self.assertTrue(any("bitsandbytes==0.50.2" in c for c in joined))
        self.assertTrue(any("onnxruntime-gpu==1.27.0" in c for c in joined))
        self.assertEqual(marker["profile_id"], "cuda130")

    def test_headless_host_preserves_existing_rocm_venv_backend(self):
        installed = {
            "torch": "2.12.1+rocm7.2",
            "torchvision": "0.27.1+rocm7.2",
            "bitsandbytes": "0.50.2",
            "onnxruntime": "1.21.0",
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {}, clear=False),
            patch.object(ensure_runtime, "venv_root_for_python", return_value=Path(tmp)),
            patch.object(ensure_runtime, "package_version", side_effect=lambda name: installed.get(name)),
            patch.object(ensure_runtime, "detect_host_gpus", return_value=NO_GPU_HOST),
            patch.object(rp, "sys", wraps=rp.sys) as rp_sys,
            patch.object(ensure_runtime, "pip", return_value=0) as pip_mock,
            patch.object(ensure_runtime, "sync_triton") as triton_mock,
        ):
            rp_sys.platform = "linux"
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            rc = ensure_runtime.main([])
            marker = rp.read_venv_profile_marker(tmp)

        self.assertEqual(rc, 0)
        pip_mock.assert_not_called()
        triton_mock.assert_not_called()
        self.assertEqual(marker["profile_id"], "rocm_linux")

    def test_cuda_sync_respects_onnxruntime_version_env_and_skip_flag(self):
        installed = {
            "torch": "2.12.1+cu130",
            "torchvision": "0.27.1+cu130",
            "nvidia-ml-py": "13.595.45",
            "bitsandbytes": "0.50.2",
            "onnxruntime-gpu": "1.20.1",
        }
        # 1. User pinned ONNXRUNTIME_VERSION=1.20.1 and already has 1.20.1 -> ensure_runtime does NOT overwrite with 1.27.0
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"ONNXRUNTIME_VERSION": "1.20.1"}, clear=False),
            patch.object(ensure_runtime, "venv_root_for_python", return_value=Path(tmp)),
            patch.object(ensure_runtime, "package_version", side_effect=lambda name: installed.get(name)),
            patch.object(ensure_runtime, "package_file", return_value=Path("libbitsandbytes_cuda130.dll")),
            patch.object(ensure_runtime, "detect_host_gpus", return_value=NVIDIA_HOST),
            patch.object(ensure_runtime, "sync_triton"),
            patch.object(ensure_runtime, "pip", return_value=0) as pip_mock,
        ):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            os.environ.pop(rp.ENV_SKIP_PREPARE_ONNXRUNTIME, None)
            rc = ensure_runtime.main([])
        self.assertEqual(rc, 0)
        pip_mock.assert_not_called()

        # 2. User pinned ONNXRUNTIME_VERSION=1.20.1 and onnxruntime-gpu is missing -> installs 1.20.1 (not 1.27.0)
        installed_missing = dict(installed, **{"onnxruntime-gpu": None})
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"ONNXRUNTIME_VERSION": "1.20.1"}, clear=False),
            patch.object(ensure_runtime, "venv_root_for_python", return_value=Path(tmp)),
            patch.object(ensure_runtime, "package_version", side_effect=lambda name: installed_missing.get(name)),
            patch.object(ensure_runtime, "package_file", return_value=Path("libbitsandbytes_cuda130.dll")),
            patch.object(ensure_runtime, "detect_host_gpus", return_value=NVIDIA_HOST),
            patch.object(ensure_runtime, "sync_triton"),
            patch.object(ensure_runtime, "pip", return_value=0) as pip_mock,
        ):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            os.environ.pop(rp.ENV_SKIP_PREPARE_ONNXRUNTIME, None)
            rc = ensure_runtime.main([])
        self.assertEqual(rc, 0)
        calls = [call.args for call in pip_mock.call_args_list]
        self.assertIn(("install", "--upgrade-strategy", "only-if-needed", "onnxruntime-gpu==1.20.1"), calls)
        self.assertFalse(any("1.27.0" in " ".join(c) for c in calls))

        # 3. --skip-prepare-onnxruntime skips onnxruntime sync in ensure_runtime as well
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {}, clear=False),
            patch.object(ensure_runtime, "venv_root_for_python", return_value=Path(tmp)),
            patch.object(ensure_runtime, "package_version", side_effect=lambda name: installed_missing.get(name)),
            patch.object(ensure_runtime, "package_file", return_value=Path("libbitsandbytes_cuda130.dll")),
            patch.object(ensure_runtime, "detect_host_gpus", return_value=NVIDIA_HOST),
            patch.object(ensure_runtime, "sync_triton"),
            patch.object(ensure_runtime, "pip", return_value=0) as pip_mock,
        ):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            os.environ.pop(rp.ENV_ONNXRUNTIME_VERSION, None)
            os.environ.pop(rp.ENV_SKIP_PREPARE_ONNXRUNTIME, None)
            rc = ensure_runtime.main(["--skip-prepare-onnxruntime"])
        self.assertEqual(rc, 0)
        pip_mock.assert_not_called()

    def test_rocm_sync_respects_onnxruntime_version_and_skip_flag(self):
        # Windows ROCm with ONNXRUNTIME_VERSION pinned installs exact onnxruntime-directml version
        with (
            patch.dict(os.environ, {"ONNXRUNTIME_VERSION": "1.20.0"}, clear=False),
            patch.object(ensure_runtime, "package_version", return_value=None),
            patch.object(ensure_runtime, "pip", return_value=0) as pip_mock,
        ):
            ensure_runtime.sync_backend_packages(rp.ROCM_WIN_PROFILE, strict=False)
        self.assertEqual(
            [call.args for call in pip_mock.call_args_list],
            [("install", "--upgrade-strategy", "only-if-needed", "onnxruntime-directml==1.20.0")],
        )

        # Linux ROCm with skip_onnxruntime=True skips onnxruntime entirely
        with (
            patch.dict(os.environ, {}, clear=False),
            patch.object(ensure_runtime, "package_version", side_effect=lambda name: "0.50.2" if name == "bitsandbytes" else None),
            patch.object(ensure_runtime, "pip", return_value=0) as pip_mock,
        ):
            os.environ.pop(rp.ENV_ONNXRUNTIME_VERSION, None)
            ensure_runtime.sync_backend_packages(rp.ROCM_LINUX_PROFILE, strict=False, skip_onnxruntime=True)
        pip_mock.assert_not_called()

    def test_rocm_wheel_local_cache_reuses_existing_file(self):
        import zipfile

        url = rp.ROCM_WIN_PROFILE.torch_urls[0]
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            cached = cache_dir / "torch-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl"
            with zipfile.ZipFile(cached, "w") as zf:
                zf.writestr("METADATA", "Name: torch\n")
            with patch.object(ensure_runtime, "_download_rocm_artifact") as dl_mock:
                resolved = ensure_runtime._maybe_cache_wheel_url(url, cache_dir=cache_dir)
        self.assertEqual(Path(resolved), cached)
        dl_mock.assert_not_called()

    def test_download_rocm_artifact_rejects_truncated_content_length_and_redownloads_corrupt_cache(self):
        import io
        import zipfile

        url = rp.ROCM_WIN_PROFILE.torch_urls[0]
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            dest = cache_dir / "torch-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl"

            class TruncatedResp:
                status = 200
                headers = {"Content-Length": "100"}

                def __init__(self):
                    self._stream = io.BytesIO(b"12345")

                def read(self, n=-1):
                    return self._stream.read(n)

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            with (
                patch.dict("sys.modules", {"backend.utils.hf_download": None}),
                patch.object(ensure_runtime, "urlopen", side_effect=lambda *a, **k: TruncatedResp()),
                patch.object(ensure_runtime.time, "sleep"),
            ):
                with self.assertRaises(RuntimeError):
                    ensure_runtime._download_rocm_artifact(url, dest, max_attempts=2)
            # Truncated download must NEVER be promoted into dest.
            self.assertFalse(dest.exists())

            # Full Content-Length matching corrupted payload in .whl.part must ALSO be rejected.
            corrupt_payload = b"not-a-valid-zip-wheel!"

            class CorruptFullLengthResp:
                status = 200
                headers = {"Content-Length": str(len(corrupt_payload))}

                def __init__(self):
                    self._stream = io.BytesIO(corrupt_payload)

                def read(self, n=-1):
                    return self._stream.read(n)

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            with (
                patch.dict("sys.modules", {"backend.utils.hf_download": None}),
                patch.object(ensure_runtime, "urlopen", side_effect=lambda *a, **k: CorruptFullLengthResp()),
                patch.object(ensure_runtime.time, "sleep"),
            ):
                with self.assertRaises(RuntimeError):
                    ensure_runtime._download_rocm_artifact(url, dest, max_attempts=1)
            self.assertFalse(dest.exists())
            self.assertFalse(dest.with_name(dest.name + ".part").exists())

            # Pre-existing corrupted cache file must be deleted and re-downloaded.
            dest.write_bytes(b"corrupt-truncated-bytes")
            repaired = cache_dir / "repaired.whl"
            with zipfile.ZipFile(repaired, "w") as zf:
                zf.writestr("METADATA", "Name: torch\n")
            with patch.object(ensure_runtime, "_download_rocm_artifact", return_value=repaired) as dl_mock:
                resolved = ensure_runtime._maybe_cache_wheel_url(url, cache_dir=cache_dir)
            self.assertEqual(Path(resolved), repaired)
            self.assertFalse(dest.exists())
            dl_mock.assert_called_once()


class LaunchUtilsRocmTests(unittest.TestCase):
    def test_requirements_txt_excludes_vendor_specific_packages(self):
        req_text = (Path(__file__).resolve().parents[2] / "requirements.txt").read_text(encoding="utf-8")
        lines = [line.split("#", 1)[0].strip() for line in req_text.splitlines()]
        pkgs = {launch_utils._requirement_name(line) for line in lines if line}
        for vendor_pkg in ("nvidia-ml-py", "bitsandbytes", "onnxruntime-gpu"):
            self.assertNotIn(vendor_pkg, pkgs)
            self.assertIn(vendor_pkg, launch_utils._REQUIREMENTS_MANAGED_ELSEWHERE)

    def test_torch_accelerator_info_and_cuda_version_compat(self):
        self.assertEqual(launch_utils.torch_accelerator_info("2.12.1+cu130"), ("cuda", "13.0"))
        self.assertEqual(launch_utils.torch_cuda_version("2.12.1+cu130"), "13.0")
        self.assertEqual(launch_utils.torch_accelerator_info("2.9.1+rocm7.2.1"), ("rocm", "7.2.1"))
        self.assertIsNone(launch_utils.torch_cuda_version("2.9.1+rocm7.2.1"))
        self.assertEqual(launch_utils.torch_accelerator_info("2.12.1+rocm7.2"), ("rocm", "7.2"))
        self.assertEqual(launch_utils.torch_accelerator_info("2.12.1+cpu"), ("cpu", None))

    def test_setup_windows_bitsandbytes_skips_on_rocm(self):
        with (
            patch.object(launch_utils.sys, "platform", "win32"),
            patch.object(launch_utils, "torch_accelerator_info", return_value=("rocm", "7.2.1")),
            patch.object(launch_utils, "run_pip") as run_pip_mock,
        ):
            launch_utils.setup_windows_bitsandbytes()
        run_pip_mock.assert_not_called()

    def test_setup_onnxruntime_rocm_windows_keeps_or_installs_directml(self):
        # Already installed -> no-op
        with (
            patch.object(launch_utils.sys, "platform", "win32"),
            patch.object(launch_utils, "torch_accelerator_info", return_value=("rocm", "7.2.1")),
            patch.object(launch_utils, "is_installed", side_effect=lambda req: req == "onnxruntime-directml"),
            patch.object(launch_utils, "run_pip") as run_pip_mock,
            patch.object(launch_utils, "pip_install") as pip_install_mock,
        ):
            launch_utils.setup_onnxruntime()
        run_pip_mock.assert_not_called()
        pip_install_mock.assert_not_called()

        # Conflicting onnxruntime-gpu installed -> uninstalls conflict, installs onnxruntime-directml
        with (
            patch.object(launch_utils.sys, "platform", "win32"),
            patch.object(launch_utils, "torch_accelerator_info", return_value=("rocm", "7.2.1")),
            patch.object(launch_utils, "is_installed", side_effect=lambda req: req == "onnxruntime-gpu"),
            patch.object(launch_utils, "run_pip") as run_pip_mock,
            patch.object(launch_utils, "pip_install") as pip_install_mock,
        ):
            launch_utils.setup_onnxruntime()
        run_pip_mock.assert_called_once_with("uninstall onnxruntime-gpu -y", "onnxruntime", live=True)
        pip_install_mock.assert_called_once_with("onnxruntime-directml", None, index_url=None, live=True)

    def test_setup_onnxruntime_rocm_linux_preserves_existing_or_installs_cpu(self):
        for accepted in ("onnxruntime-ep-migraphx", "onnxruntime-rocm", "onnxruntime"):
            with (
                self.subTest(accepted=accepted),
                patch.object(launch_utils.sys, "platform", "linux"),
                patch.object(launch_utils, "torch_accelerator_info", return_value=("rocm", "7.2")),
                patch.object(launch_utils, "is_installed", side_effect=lambda req, a=accepted: req == a),
                patch.object(launch_utils, "pip_install") as pip_install_mock,
            ):
                launch_utils.setup_onnxruntime()
            pip_install_mock.assert_not_called()

        with (
            patch.object(launch_utils.sys, "platform", "linux"),
            patch.object(launch_utils, "torch_accelerator_info", return_value=("rocm", "7.2")),
            patch.object(launch_utils, "is_installed", return_value=False),
            patch.object(launch_utils, "pip_install") as pip_install_mock,
        ):
            launch_utils.setup_onnxruntime()
        pip_install_mock.assert_called_once_with("onnxruntime", None, index_url=None, live=True)

    def test_prepare_environment_sets_backend_specific_env_vars_respecting_user_overrides(self):
        # ROCm Windows: does NOT set XFORMERS_FORCE_DISABLE_TRITON, respects user overrides
        with (
            patch.dict(
                os.environ,
                {"HSA_OVERRIDE_GFX_VERSION": "11.0.0", "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "0"},
                clear=False,
            ),
            patch.object(launch_utils.sys, "platform", "win32"),
            patch.object(launch_utils, "torch_accelerator_info", return_value=("rocm", "7.2.1")),
            patch.object(launch_utils, "check_dirs"),
            patch.object(launch_utils, "check_requirements"),
            patch.object(launch_utils, "setup_windows_bitsandbytes"),
            patch.object(launch_utils, "setup_onnxruntime"),
        ):
            os.environ.pop("XFORMERS_FORCE_DISABLE_TRITON", None)
            launch_utils.prepare_environment(prepare_onnxruntime=False)
            self.assertNotIn("XFORMERS_FORCE_DISABLE_TRITON", os.environ)
            self.assertEqual(os.environ["HSA_OVERRIDE_GFX_VERSION"], "11.0.0")
            self.assertEqual(os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"], "0")


if __name__ == "__main__":
    unittest.main()
