"""Unit tests for backend CONFIG_DIR/ui_state.json persistence and API handlers."""
from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from starlette.datastructures import MutableHeaders, URL

from backend import constants
from backend.server import ui_state
from backend.server.routes import system as system_routes


class _DummyRequest:
    def __init__(self, body=None, *, invalid_json: bool = False):
        self._body = body
        self._invalid_json = invalid_json

    async def json(self):
        if self._invalid_json:
            raise ValueError("bad json")
        return self._body


class UiStateBackendTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.config_dir = self.base / "config"
        self.train_dir = self.base / "train"
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.train_dir.mkdir(parents=True, exist_ok=True)

        ui_state.clear_cache()

        self._config_patch = patch.object(constants, "CONFIG_DIR", self.config_dir)
        self._config_patch.start()
        self.addCleanup(self._config_patch.stop)
        self.addCleanup(ui_state.clear_cache)

    def test_load_missing_file_returns_not_exists(self):
        resp = asyncio.run(system_routes.get_ui_state())
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("cache-control"), "no-store")
        body = json.loads(resp.body)
        self.assertEqual(body["status"], "success")
        self.assertFalse(body["data"]["exists"])
        self.assertFalse(body["data"]["corrupt"])
        self.assertEqual(body["data"]["entries"], {})

    def test_patch_writes_readable_flat_json_and_roundtrips(self):
        form_obj = {
            "model_train_type": "anima-lora",
            "pretrained_model_name_or_path": "./models/anima-base-v1.0.safetensors",
            "network_dim": 24,
            "learning_rate": 0.00002,
        }
        profiles_obj = {"anima-lora": form_obj, "sdxl-lora": {"network_dim": 32}}

        resp = asyncio.run(system_routes.update_ui_state(_DummyRequest({
            "set": {
                "anima-theme": "dark",
                "anima-locale": "zh-CN",
                "anima-panel-w": "460",
                "anima-sidebar-collapsed": "1",
                "anima-form-train-basic": json.dumps(form_obj),
                "anima-form-profiles-train-basic": json.dumps(profiles_obj),
                "anima-future-setting": "auto-supported",
                "tagEditor_leftCollapsed": "true",
                "tagEditor_previewRatio": "0.45",
                # Excluded ephemeral / legacy / unknown keys must be ignored.
                "anima-tagger-task-id": "task-123",
                "anima-reg-run": "run-456",
                "tagEditor_draft_/train/char": '{"items":[]}',
                "anima-form-train-master": json.dumps(form_obj),
                "arbitrary-unknown-key": "nope",
            },
        })))
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("cache-control"), "no-store")

        disk_path = self.config_dir / "ui_state.json"
        self.assertTrue(disk_path.is_file())
        raw = json.loads(disk_path.read_text(encoding="utf-8"))
        self.assertEqual(raw["version"], 1)
        self.assertIsInstance(raw["updated_at"], str)
        self.assertEqual(raw["entries"]["anima-theme"], "dark")
        self.assertEqual(raw["entries"]["anima-panel-w"], "460")
        # JSON objects are stored as native dicts on disk for readability.
        self.assertEqual(raw["entries"]["anima-form-train-basic"], form_obj)
        self.assertEqual(raw["entries"]["anima-form-profiles-train-basic"], profiles_obj)
        self.assertEqual(raw["entries"]["anima-future-setting"], "auto-supported")

        # Round-trip via load reproduces exact localStorage strings.
        ui_state.clear_cache()
        loaded = ui_state.load_ui_state()
        entries = loaded["entries"]
        self.assertTrue(loaded["exists"])
        self.assertFalse(loaded["corrupt"])
        self.assertEqual(entries["anima-theme"], "dark")
        self.assertEqual(entries["anima-panel-w"], "460")
        self.assertEqual(json.loads(entries["anima-form-train-basic"]), form_obj)
        self.assertEqual(entries["tagEditor_leftCollapsed"], "true")
        self.assertEqual(entries["tagEditor_previewRatio"], "0.45")
        self.assertNotIn("anima-tagger-task-id", entries)
        self.assertNotIn("anima-reg-run", entries)
        self.assertNotIn("tagEditor_draft_/train/char", entries)
        self.assertNotIn("anima-form-train-master", entries)
        self.assertNotIn("arbitrary-unknown-key", entries)

    def test_moss_workflow_strips_api_key_on_disk_and_response(self):
        workflow = {
            "options": {"mode": "generate", "output_format": "plain"},
            "api": {"baseUrl": "https://api.example.com/v1", "apiKey": "sk-super-secret", "model": "gpt-4o"},
        }
        data = ui_state.patch_ui_state({"anima-moss-workflow": json.dumps(workflow)})
        raw_text = (self.config_dir / "ui_state.json").read_text(encoding="utf-8")
        self.assertNotIn("sk-super-secret", raw_text)
        self.assertNotIn("apiKey", raw_text)

        parsed = json.loads(data["entries"]["anima-moss-workflow"])
        self.assertEqual(parsed["api"]["baseUrl"], "https://api.example.com/v1")
        self.assertNotIn("apiKey", parsed["api"])

    def test_tensorboard_preferences_survive_reload_and_reset_without_affecting_main_ui(self):
        key = 'anima-tensorboard-settings'
        preferences = {
            '_tb_global_settings': '{"scalarSmoothing":0.8,"theme":"dark"}',
            'tb-saved-scalar-pins': '["loss/train"]',
        }
        ui_state.patch_ui_state({'anima-theme': 'light', key: json.dumps(preferences)})
        ui_state.clear_cache()
        self.assertEqual(json.loads(ui_state.load_ui_state()['entries'][key]), preferences)
        disk = json.loads((self.config_dir / 'ui_state.json').read_text(encoding='utf-8'))
        self.assertEqual(disk['entries'][key], preferences)
        ui_state.patch_ui_state({key: '{}'})
        ui_state.clear_cache()
        self.assertEqual(ui_state.load_ui_state()['entries'], {'anima-theme': 'light', key: '{}'})

    def test_remove_and_noop_patch_skips_disk_write(self):
        first = ui_state.patch_ui_state({"anima-theme": "dark", "anima-panel-w": "420"})
        disk_path = self.config_dir / "ui_state.json"
        mtime_before = disk_path.stat().st_mtime_ns

        # Identical patch must not rewrite disk file.
        second = ui_state.patch_ui_state({"anima-theme": "dark"})
        self.assertEqual(second["updated_at"], first["updated_at"])
        self.assertEqual(disk_path.stat().st_mtime_ns, mtime_before)

        # Removing anima-panel-w leaves anima-theme intact.
        third = ui_state.patch_ui_state(remove_keys=["anima-panel-w"])
        self.assertEqual(third["entries"], {"anima-theme": "dark"})

    def test_put_only_if_missing_does_not_overwrite_existing(self):
        first = json.loads(asyncio.run(system_routes.replace_ui_state(_DummyRequest({
            "entries": {"anima-theme": "comfy", "anima-locale": "zh-CN"},
            "only_if_missing": True,
        }))).body)["data"]
        self.assertEqual(first["entries"]["anima-theme"], "comfy")

        second = json.loads(asyncio.run(system_routes.replace_ui_state(_DummyRequest({
            "entries": {"anima-theme": "light"},
            "only_if_missing": True,
        }))).body)["data"]
        self.assertEqual(second["entries"]["anima-theme"], "comfy")

    def test_corrupt_file_is_not_silently_overwritten_and_is_backed_up_on_write(self):
        disk_path = self.config_dir / "ui_state.json"
        disk_path.write_text("{corrupt json", encoding="utf-8")
        ui_state.clear_cache()

        loaded = ui_state.load_ui_state()
        self.assertFalse(loaded["exists"])
        self.assertTrue(loaded["corrupt"])

        # only_if_missing must refuse to overwrite a corrupt file.
        migrated = ui_state.patch_ui_state({"anima-theme": "dark"}, replace=True, only_if_missing=True)
        self.assertFalse(migrated["exists"])
        self.assertTrue(migrated["corrupt"])
        self.assertEqual(disk_path.read_text(encoding="utf-8"), "{corrupt json")

        # An explicit user write backs up the corrupt file before writing fresh JSON.
        written = ui_state.patch_ui_state({"anima-theme": "dark"})
        self.assertTrue(written["exists"])
        self.assertFalse(written["corrupt"])
        backups = list(self.config_dir.glob("ui_state.json.corrupt.*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(encoding="utf-8"), "{corrupt json")

    def test_invalid_payloads_return_400(self):
        resp_bad_json = asyncio.run(system_routes.update_ui_state(_DummyRequest(invalid_json=True)))
        self.assertEqual(resp_bad_json.status_code, 400)

        resp_non_dict = asyncio.run(system_routes.update_ui_state(_DummyRequest(["not", "dict"])))
        self.assertEqual(resp_non_dict.status_code, 400)

        resp_bad_set = asyncio.run(system_routes.update_ui_state(_DummyRequest({"set": "bad"})))
        self.assertEqual(resp_bad_set.status_code, 400)

    def test_list_text_files_excludes_ui_state_and_corrupt_backups(self):
        (self.config_dir / "ui_state.json").write_text('{"version":1,"entries":{}}', encoding="utf-8")
        (self.config_dir / "ui_state.json.corrupt.20261129-120000").write_text("{bad", encoding="utf-8")
        (self.config_dir / "prompt.txt").write_text("1girl", encoding="utf-8")
        with (
            patch.object(system_routes, "CONFIG_DIR", self.config_dir),
            patch.object(system_routes, "TRAIN_DIR", self.train_dir),
        ):
            files = system_routes._list_text_files((self.config_dir, self.train_dir))
        names = [item["name"] for item in files]
        self.assertIn("prompt.txt", names)
        self.assertNotIn("ui_state.json", names)
        self.assertFalse(any(name.startswith("ui_state.json.corrupt.") for name in names))

    def test_cache_policy_marks_ui_state_no_store(self):
        from backend.server import application

        headers = MutableHeaders()
        application.apply_cache_policy(URL("http://test/api/ui-state"), headers, auth_enabled=False)
        self.assertEqual(headers["cache-control"], "no-store")


if __name__ == "__main__":
    unittest.main()
