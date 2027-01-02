import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from backend.training.execution import run_files
from backend.training.execution.preparation import discard_preparation


class RunDirectoryTests(unittest.TestCase):
    def test_existing_internal_directory_is_preserved_after_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts, internal = root / "artifacts", root / "internal"
            internal.mkdir()
            marker = internal / "config.toml"
            marker.write_text("existing configuration", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                run_files.prepare_run_directories(artifacts, internal)

            self.assertFalse(artifacts.exists())
            self.assertEqual(marker.read_text(encoding="utf-8"), "existing configuration")

    def test_write_probe_failure_only_removes_new_empty_directories(self):
        for resume in (False, True):
            with self.subTest(resume=resume), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                artifacts, internal = root / "artifacts", root / "internal"
                model = artifacts / "existing.safetensors"
                if resume:
                    artifacts.mkdir()
                    model.write_bytes(b"existing weights")

                with patch.object(run_files.tempfile, "mkstemp", side_effect=PermissionError("read-only")):
                    with self.assertRaises(PermissionError):
                        run_files.prepare_run_directories(artifacts, internal, resume=resume)

                self.assertFalse(internal.exists())
                if resume:
                    self.assertEqual(model.read_bytes(), b"existing weights")
                    self.assertEqual(list(artifacts.iterdir()), [model])
                else:
                    self.assertFalse(artifacts.exists())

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


if __name__ == "__main__":
    unittest.main()
