import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from backend.training.execution.preparation import discard_preparation


class VendorScriptTests(unittest.IsolatedAsyncioTestCase):
    async def test_script_excludes_training_and_releases_after_failure(self):
        from backend.server.routes import training
        from backend.tasks import TaskManager
        from tests.helpers import json_request

        manager = TaskManager()
        workers = []
        options = {"script_name": "networks/merge_lora.py", "shuffle": False, "concat": True}
        with (patch.object(training, "tm", manager),
              patch.object(training.launch_utils, "run", side_effect=RuntimeError("failed")) as run,
              patch.object(training.log, "exception")):
            with patch.object(asyncio, "create_task", workers.append):
                first = await training.run_vendor_script(json_request(options))
                second = await training.run_vendor_script(json_request(options))
            self.assertEqual((first.status, second.status), ("success", "fail"))
            self.assertIsNone(manager.reserve_task())
            await workers.pop()
            self.assertEqual(run.call_args.args[0][2:], ["--concat"])
            self.assertIsNotNone(manager.reserve_task())


class TrainingPreparationCleanupTests(unittest.TestCase):

    def test_unexpected_artifacts_are_preserved(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            task_id = "abcdef0123456789"
            run_dir = Path(temp_dir) / f"run_{task_id[:12]}"
            run_dir.mkdir()
            (run_dir / "config.toml").write_text("generated", encoding="utf-8")
            model = run_dir / "model.safetensors"
            model.write_bytes(b"user model")
            discard_preparation(SimpleNamespace(
                task_id=task_id, owned_autosave=None, owned_run_paths=[run_dir],
            ))
            self.assertEqual(model.read_bytes(), b"user model")
            self.assertFalse((run_dir / "config.toml").exists())
