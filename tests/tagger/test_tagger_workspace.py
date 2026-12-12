import asyncio
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

from backend.tagger import registry, workspace, workspace_tasks
from backend.server.routes import tagger as tagger_routes
from backend.tasks import tm


class TaggerResponseIdentityTests(unittest.IsolatedAsyncioTestCase):
    async def test_legacy_stop_before_worker_starts_and_expiry(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        req = tagger_routes.TaggerInterrogateRequest(path=directory.name)
        Image.new("RGB", (2, 2)).save(Path(req.path) / "test.png")
        model = Mock()
        model.name = req.interrogator_model
        with (patch.dict(tagger_routes.available_interrogators, {model.name: model}),
              patch.object(tagger_routes.realtime_tasks, "register", new_callable=AsyncMock) as register):
            workers = []
            with patch.object(asyncio, "create_task", workers.append):
                result = await tagger_routes.run_interrogate(req)
            task_id = result.data["task_id"]
            self.assertTrue(workspace.has_active_tagger_task())
            await tagger_routes.stop_interrogate(task_id)
            await workers.pop()
        self.assertEqual(register.call_args.args[2]()["status"], "cancelled")
        model.interrogate.assert_not_called()
        self.assertFalse(workspace.has_active_tagger_task())
        register.call_args.kwargs["on_expire"]()
        self.assertNotIn(task_id, tagger_routes._legacy_batches)


class TaggerWorkspaceTests(unittest.TestCase):
    def test_compact_camie_keeps_all_passing_tags_and_single_mode_scores(self):
        import numpy as np
        from backend.tagger.interrogators.camie import CamieTaggerInterrogator

        key = "camie-tagger-v2"
        model = CamieTaggerInterrogator(key)
        model.idx_to_tag = {i: f"tag_{i}" for i in range(205)}
        model.idx_to_tag.update({"206": "low", 207: "disabled", 999: "outside"})
        model.tag_to_category = {"low": "character", "disabled": "rating"}
        logits = np.zeros((1, 208), dtype=np.float32)
        logits[0, 206] = -2
        model.preprocess_image = Mock()
        model.model = Mock()
        model.model.get_inputs.return_value = [SimpleNamespace(name="pixels")]
        model.model.run.return_value = [logits]
        options = {
            "threshold": 0.5, "category_thresholds": {"character": 0.1}, "category_enabled": {"rating": False},
            "additional_tags": "extra", "exclude_tags": "tag_0", "replace_underscore": False,
        }
        with patch.dict(workspace.available_interrogators, {key: model}):
            legacy, categories = workspace._local_tags(key, None, options)
            options["include_categories"] = False
            compact, omitted = workspace._local_tags(key, None, options)
            single, full = workspace._local_tags(key, None, options, full_categories=True)
        self.assertEqual(compact, ["extra", *(f"tag_{i}" for i in range(1, 205)), "low"])
        self.assertEqual(compact, legacy)
        self.assertEqual(single, legacy)
        self.assertEqual(omitted, {})
        self.assertEqual(len(categories["general"]["tags"]), 200)
        self.assertEqual(len(full["general"]["tags"]), 205)
        self.assertIn("rating", full)

    def test_compact_cl_preserves_sparse_indices_ties_and_python_threshold_precision(self):
        import numpy as np
        from backend.tagger.interrogators.cl import _collect_tags, _parse_tag_mapping

        labels = _parse_tag_mapping({
            "idx_to_tag": {2: "second", 0: "first", 3: "near", 4: "bad", 5: "good", 8: "outside"},
            "tag_to_category": {"second": "General", "first": "General", "near": "General",
                                "bad": "Quality", "good": "Quality", "outside": "General"},
        })
        scores = np.array([0.5, 0, 0.5, 0.35, 0.4, 0.8], dtype=np.float32)
        result = _collect_tags(scores, labels, min_score=0.35)
        self.assertEqual(result["general"], [("second", 0.5), ("first", 0.5)])
        self.assertEqual(result["quality"], [("good", float(scores[5]))])

    def test_legacy_output_conflicts_and_raw_scores(self):
        with tempfile.TemporaryDirectory() as root:
            source, dest = Path(root) / "in", Path(root) / "out"
            (source / "sub").mkdir(parents=True)
            self._image(source / "sub" / "sample.png")
            req = tagger_routes.TaggerInterrogateRequest(
                path=str(source), batch_input_recursive=True, batch_output_dir=str(dest),
                batch_output_save_json=True, batch_remove_duplicated_tag=True, threshold=0.5)
            model = Mock()
            model.name = req.interrogator_model
            raw = {"general": [["new_tag", 0.9], ["old", 0.8], ["low", 0.1]]}
            model.interrogate.return_value = raw
            output = dest / "sub" / "sample.txt"
            with patch.dict(tagger_routes.available_interrogators, {model.name: model}):
                for action, expected in (("copy", "new tag, old"), ("ignore", "old, keep"),
                                         ("prepend", "new tag, old, keep"), ("append", "old, keep, new tag")):
                    if output.exists():
                        output.write_text("old, keep", encoding="utf-8")
                    req.batch_output_action_on_conflict = action
                    batch = tagger_routes.LegacyBatch()
                    batch.run(req)
                    self.assertEqual(batch.snapshot()["status"], "done")
                    self.assertEqual(output.read_text(encoding="utf-8"), expected)
                    self.assertEqual(json.loads(output.with_suffix(".json").read_text()), raw)
                self.assertEqual(model.interrogate.call_count, 3)
                self.assertEqual(model.unload.call_count, 4)
                model.interrogate.return_value = {"general": [["low", 0.1]]}
                req.batch_output_action_on_conflict = "copy"
                batch.run(req)
                self.assertEqual(output.read_text(encoding="utf-8"), "old, keep, new tag")
                self.assertIn("Skip (no tags)", batch.snapshot()["logs"][-1])
                self.assertEqual(json.loads(output.with_suffix(".json").read_text()), model.interrogate.return_value)
                req.path = str(source / "missing")
                batch = tagger_routes.LegacyBatch()
                with patch("backend.tagger.interrogator.log.exception"):
                    batch.run(req)
                self.assertEqual(batch.snapshot()["status"], "error")

    def _image(self, path: Path, color=(120, 80, 160)) -> None:
        Image.new("RGB", (48, 32), color).save(path)

    def test_empty_local_tags_skip_new_and_existing_captions(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._image(root / "new.png")
            self._image(root / "old.png")
            original = b"hand edited\r\n"
            (root / "old.txt").write_bytes(original)
            source = workspace.scan_source(str(root), True)
            with patch.object(workspace, "_load_local_model"), patch.object(workspace, "_local_tags", return_value=([], {})):
                task_id = workspace.create_task(dict(source_token=source["source_token"], conflict="copy",
                                                     model_id="wd-vit-large-tagger-v3", write_captions=True))
                result = self._wait(task_id)
            self.assertEqual((result["skipped"], result["written"], result["failed"]), (2, 0, 0))
            self.assertTrue(result["model_ready"])
            self.assertEqual(sum(line["event"] == "empty_tags" for line in result["logs"]), 2)
            self.assertFalse((root / "new.txt").exists())
            self.assertEqual((root / "old.txt").read_bytes(), original)

    def test_only_loading_the_local_model_invalidates_its_cached_download_status(self):
        model_id = "wd-vit-large-tagger-v3"
        with (tempfile.TemporaryDirectory() as temporary,
              patch.dict(registry._install_cache, {model_id: (time.monotonic(), False)}),
              patch.object(workspace, "_load_local_model") as load,
              patch.object(workspace, "_local_tags", return_value=(["tag"], {}))):
            root = Path(temporary)
            self._image(root / "sample.png")
            (root / "sample.txt").write_text("existing", encoding="utf-8")
            source = workspace.scan_source(str(root), True)
            args = dict(source_token=source["source_token"], model_id=model_id, write_captions=True)
            skipped = self._wait(workspace.create_task(dict(args, conflict="ignore")))
            self.assertFalse(skipped["model_ready"])
            self.assertIn(model_id, registry._install_cache)
            load.assert_not_called()
            done = self._wait(workspace.create_task(dict(args, conflict="copy")))
            self.assertTrue(done["model_ready"])
            self.assertNotIn(model_id, registry._install_cache)
            load.assert_called_once()

    def _wait(self, task_id: str) -> dict:
        deadline = time.time() + 5
        while time.time() < deadline:
            result = workspace.task_snapshot(task_id)
            if result.get("status") in {"done", "error", "cancelled"}:
                return result
            time.sleep(0.02)
        self.fail("Tagger task did not finish")

    def test_api_cancel_stops_scheduling_and_waits_for_inflight_caption_write(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index in range(8):
                self._image(root / f"{index:02d}.png")
            source = workspace.scan_source(str(root), True)
            both_started = threading.Event()
            release = threading.Event()
            started = []
            started_lock = threading.Lock()
            def slow_tag(_config, path, _runtime, *, cancel_event):
                with started_lock:
                    started.append(path)
                    if len(started) == 2:
                        both_started.set()
                self.assertTrue(release.wait(5))
                if cancel_event.is_set():
                    raise InterruptedError("cancelled")
                self.fail("Cancellation should reach the in-flight image")

            with patch.object(workspace.captioning, "process", side_effect=slow_tag):
                task_id = workspace.create_task({
                    "engine": "api", "api": {"base_url":"http://localhost/v1", "model":"fake", "max_workers":2}, "source_token": source["source_token"],
                    "write_captions": True,
                })
                self.assertTrue(both_started.wait(5))
                before = workspace.task_snapshot(task_id)
                clock = SimpleNamespace(time=lambda: before["updated_at"] - 60, strftime=time.strftime)
                with patch.object(workspace_tasks, "time", clock):
                    self.assertTrue(workspace.cancel_task(task_id))
                    cancelling = workspace.task_snapshot(task_id)
                    self.assertEqual(cancelling["status"], "cancelling")
                    self.assertLess(cancelling["updated_at"], before["updated_at"])
                    self.assertGreater(cancelling["snapshot_revision"], before["snapshot_revision"])
                    self.assertIsNone(tm.reserve_task())
                    with started_lock:
                        self.assertEqual(len(started), 2)
                    release.set()
                    result = self._wait(task_id)

            self.assertEqual(result["status"], "cancelled")
            self.assertGreater(result["snapshot_revision"], cancelling["snapshot_revision"])
            self.assertGreater(result["items_version"], 0)
            self.assertEqual(result["logs"][-1]["level"], "warning")
            self.assertEqual(result["success"], 0)
            self.assertEqual(len(started), 2)
            self.assertEqual(len(list(root.glob("*.txt"))), 0)
            self.assertEqual({item["status"] for item in workspace.task_items(task_id)["items"]}, {"cancelled"})
            reservation = tm.reserve_task()
            self.assertIsNotNone(reservation)
            tm.release_reserved(reservation)


class TaggerAcceleratorTests(unittest.TestCase):
    def test_active_onnx_device_label_and_dynamic_provider_selection(self):
        import sys
        import types
        from backend.tagger.interrogators import base as tagger_base

        self.assertEqual(tagger_base.active_onnx_device_label(SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])), "CUDA")
        self.assertEqual(tagger_base.active_onnx_device_label(SimpleNamespace(get_providers=lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])), "DirectML")
        self.assertEqual(tagger_base.active_onnx_device_label(SimpleNamespace(get_providers=lambda: ["MIGraphXExecutionProvider", "CPUExecutionProvider"])), "MIGraphX")
        self.assertEqual(tagger_base.active_onnx_device_label(SimpleNamespace(get_providers=lambda: ["ROCMExecutionProvider", "CPUExecutionProvider"])), "ROCm")
        self.assertEqual(tagger_base.active_onnx_device_label(SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])), "CPU")

        captured = {}

        class FakeSessionOptions:
            def __init__(self):
                self.log_severity_level = 0
                self.enable_mem_pattern = True

        def fake_session(model_path, providers=None, sess_options=None):
            captured["providers"] = list(providers or [])
            captured["options"] = sess_options
            return SimpleNamespace(get_providers=lambda: list(providers or []))

        fake_ort = types.ModuleType("onnxruntime")
        fake_ort.InferenceSession = fake_session
        fake_ort.SessionOptions = FakeSessionOptions
        fake_ort.get_available_providers = lambda: ["DmlExecutionProvider", "CPUExecutionProvider"]

        dml_caps = {"capabilities": {"onnx_providers": ["DmlExecutionProvider", "CPUExecutionProvider"]}}
        with patch.dict(sys.modules, {"onnxruntime": fake_ort}), \
             patch("backend.utils.accelerator.get_accelerator_capabilities", return_value=dml_caps):
            sess = tagger_base.create_onnx_session("model.onnx")

        self.assertEqual(captured["providers"], ["DmlExecutionProvider", "CPUExecutionProvider"])
        self.assertFalse(captured["options"].enable_mem_pattern)
        self.assertEqual(tagger_base.active_onnx_device_label(sess), "DirectML")


if __name__ == "__main__":
    unittest.main()
