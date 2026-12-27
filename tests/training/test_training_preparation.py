import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from backend.training.execution.preparation import (
    attention_backend_capability_error,
    automagic_triton_warning,
    discard_preparation,
)


class TrainingPreparationCleanupTests(unittest.TestCase):

    def test_unexpected_artifacts_are_preserved(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            task_id = "abcdef0123456789"
            run_dir = Path(temp_dir) / f"run_{task_id[:12]}"
            run_dir.mkdir()
            (run_dir / "config.toml").write_text("generated", encoding="utf-8")
            (run_dir / "task_meta.json").write_text("{}", encoding="utf-8")
            model = run_dir / "model.safetensors"
            model.write_bytes(b"user model")
            discard_preparation(SimpleNamespace(
                task_id=task_id, owned_autosave=None, owned_run_paths=[run_dir],
            ))
            self.assertEqual(model.read_bytes(), b"user model")
            self.assertFalse((run_dir / "config.toml").exists())
            self.assertFalse((run_dir / "task_meta.json").exists())

    def test_capability_helpers_report_rocm_and_cpu_fallbacks(self):
        rocm = {"backend": "rocm", "capabilities": {"triton": {"supported": False, "installed": False}}}
        cpu = {"backend": "cpu", "capabilities": {"triton": {"supported": False, "installed": False}}}
        self.assertIn("ROCm", automagic_triton_warning(rocm))
        self.assertIn("CUDA", automagic_triton_warning(cpu))
        err = attention_backend_capability_error("xformers", rocm)
        self.assertIsNotNone(err)
        self.assertEqual(err["data"]["errorCode"], "attentionUnavailable")

        from unittest.mock import patch
        cuda = {"backend": "cuda", "capabilities": {"triton": {"supported": True, "installed": True}}}
        with patch("tools.flash_attention.package_version", return_value=None):
            cuda_err = attention_backend_capability_error("xformers", cuda)
        self.assertIsNotNone(cuda_err)
        self.assertEqual(cuda_err["data"]["errorCode"], "attentionUnavailable")
        self.assertNotIn("falling back", cuda_err["message"])
