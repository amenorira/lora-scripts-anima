import copy
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools import moss_acceleration as accel


def runtime(platform="win32", machine="x86_64"):
    return {"python": "3.12", "bits": 64, "platform": platform, "machine": machine,
            "packages": {**accel.BASELINE, "triton": "3.7.1" if platform == "linux" else None,
                         "triton-windows": "3.7.1.post27" if platform == "win32" else None}}


class IsolatedBundleTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cache = Path(self.directory.name)
        self.signature = runtime()
        self.enterContext(patch.object(accel, "CACHE", self.cache))
        self.enterContext(patch.object(accel, "runtime_signature", side_effect=lambda: copy.deepcopy(self.signature)))

    def activate(self):
        bundle = "a" * 32
        site = self.cache / "installs" / bundle / "site"
        for relative in ("fla/__init__.py", "causal_conv1d/__init__.py"):
            path = site / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        accel._write_state({"bundle": bundle, "enabled": True, "signature": copy.deepcopy(self.signature),
                            "catalog": accel._catalog_digest(), "verification": {"ok": True}})
        return site

    def test_verification_failure_preserves_active_bundle_and_venv(self):
        self.activate()
        original = (self.cache / "active.json").read_bytes()
        with patch.object(accel, "download_wheel", side_effect=lambda entry, emit: self.cache / entry["name"]), \
             patch.object(accel, "_run", return_value=subprocess.CompletedProcess([], 0, "ok")) as run, \
             patch.object(accel, "verify", side_effect=RuntimeError("GPU check failed")):
            with self.assertRaisesRegex(RuntimeError, "GPU check failed"):
                accel.install(lambda **event: None)
        self.assertEqual((self.cache / "active.json").read_bytes(), original)
        command = run.call_args.args[0]
        for flag in ("--no-deps", "--no-index", "--only-binary=:all:", "--no-compile", "--target"):
            self.assertIn(flag, command)
        target = Path(command[command.index("--target") + 1])
        self.assertTrue(target.is_relative_to(self.cache))
        self.assertFalse(target.exists())
        self.assertNotIn("--upgrade", command)

    def test_rocm_backend_is_unsupported_without_blocking_training(self):
        self.activate()
        self.signature = {
            "python": "3.12",
            "bits": 64,
            "platform": "linux",
            "machine": "x86_64",
            "backend": "rocm",
            "hip": "7.2",
            "backend_label": "ROCm 7.2",
            "packages": {
                "torch": "2.12.1+rocm7.2",
                "transformers": accel.BASELINE["transformers"],
                "einops": accel.BASELINE["einops"],
                "triton": None,
                "triton-windows": None,
            },
        }
        status = accel.current_status()
        self.assertFalse(status["can_install"])
        self.assertEqual(status["reason"], "unsupported_backend")
        self.assertEqual(status["baseline_torch"], accel.BASELINE["torch"])
        self.assertEqual(status["env"]["backend"], "rocm")
        self.assertEqual(status["env"]["hip"], "7.2")
        self.assertEqual(status["env"]["backend_label"], "ROCm 7.2")
        self.assertIsNone(accel.training_pythonpath())

    def test_version_baselines_stay_in_sync_with_runtime_profile(self):
        import json
        import re
        import sys
        from tools import ensure_runtime, moss_acceleration
        from tools.runtime_profiles import CUDA130_PROFILE, resolve_onnxruntime_spec

        self.assertEqual(moss_acceleration.BASELINE["torch"], CUDA130_PROFILE.torch)
        self.assertEqual(
            ensure_runtime.baseline_triton_spec(),
            CUDA130_PROFILE.triton_version_spec(sys.platform),
        )
        # Pure CPU backend must select onnxruntime rather than onnxruntime-gpu.
        pkg, pinned, spec = resolve_onnxruntime_spec("cpu", platform_name="linux", env_version="")
        self.assertEqual((pkg, pinned, spec), ("onnxruntime", None, "onnxruntime"))

        # uv pip command appends unsafe-best-match when index/extra come from PIP_* env vars.
        with patch.dict("os.environ", {
            "PIP_INDEX_URL": "https://primary.example/simple",
            "PIP_EXTRA_INDEX_URL": "https://extra.example/simple",
            "UV_INDEX_URL": "",
            "UV_EXTRA_INDEX_URL": "",
        }):
            cmd = ensure_runtime._build_uv_pip_command("uv", ("install", "demo"))
        self.assertIn("--index-strategy", cmd)
        self.assertIn("unsafe-best-match", cmd)

        # Prebuilt wheel manifest ABI tags must stay aligned with CUDA130_PROFILE.torch major.minor.
        torch_mm = ".".join(CUDA130_PROFILE.torch.split(".")[:2])
        wheels = json.loads((Path(__file__).resolve().parents[2] / "tools" / "moss_acceleration_wheels.json").read_text(encoding="utf-8"))
        abi_wheels = [entry["name"] for entry in wheels if "torch" in entry["name"]]
        self.assertTrue(abi_wheels)
        for name in abi_wheels:
            match = re.search(r"torch(\d+\.\d+)", name)
            self.assertIsNotNone(match, name)
            self.assertEqual(match.group(1), torch_mm, name)


if __name__ == "__main__":
    unittest.main()
