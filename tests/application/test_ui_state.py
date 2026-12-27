"""Unit tests for backend CONFIG_DIR/ui_state.json persistence and API handlers."""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


from backend import constants
from backend.server import application, ui_state
from backend.server.routes import system as system_routes
from tools import network_mirror as nm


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

        self._env_backup = os.environ.copy()
        os.environ.pop("HF_ENDPOINT", None)
        ui_state.clear_cache()
        nm.set_download_source("auto")
        nm.invalidate_hf_cache()

        self._config_patch = patch.object(constants, "CONFIG_DIR", self.config_dir)
        self._config_patch.start()
        self.addCleanup(self._restore_env_and_mirror)
        self.addCleanup(self._config_patch.stop)
        self.addCleanup(ui_state.clear_cache)

    def _restore_env_and_mirror(self):
        nm.set_download_source("auto")
        nm.invalidate_hf_cache()
        os.environ.clear()
        os.environ.update(self._env_backup)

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
        for handler, key in ((system_routes.update_ui_state, "set"), (system_routes.replace_ui_state, "entries")):
            for request in (_DummyRequest(invalid_json=True), _DummyRequest(["not", "dict"]), _DummyRequest({key: []})):
                with self.subTest(handler=handler.__name__, payload=request._body):
                    response = asyncio.run(handler(request))
                    self.assertEqual(response.status_code, 400)
                    self.assertEqual(response.headers["Cache-Control"], "no-store")

    def test_patch_and_put_use_distinct_payloads(self):
        ui_state.patch_ui_state({"anima-theme": "light", "anima-locale": "zh-CN"})
        payload = {
            "set": {"anima-theme": "dark"}, "remove": ["anima-locale"],
            "entries": {"anima-locale": "en-US"}, "only_if_missing": True,
        }
        patched = asyncio.run(system_routes.update_ui_state(_DummyRequest(payload)))
        self.assertEqual(json.loads(patched.body)["data"]["entries"], {"anima-theme": "dark"})
        payload["only_if_missing"] = False
        replaced = asyncio.run(system_routes.replace_ui_state(_DummyRequest(payload)))
        self.assertEqual(json.loads(replaced.body)["data"]["entries"], {"anima-locale": "en-US"})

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

    def test_download_source_syncs_through_ui_state_api_and_reverts_cleanly(self):
        def _patch(body):
            return asyncio.run(system_routes.update_ui_state(_DummyRequest(body)))

        def _put(entries):
            return asyncio.run(system_routes.replace_ui_state(_DummyRequest({"entries": entries})))

        for source, expected_ep in (
            ("hf-mirror", nm.HF_MIRROR),
            ("auto", None),
            ("huggingface", nm.HF_OFFICIAL),
            ("modelscope", None),
        ):
            with self.subTest(source=source):
                resp = _patch({"set": {"anima-ui-settings": json.dumps({"downloadSource": source})}})
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(nm.get_download_source(), source)
                self.assertEqual(os.environ.get("HF_ENDPOINT"), expected_ep)

        # Unrelated PATCH preserves active source and caches; remove/replace revert to auto.
        nm._hf_cache = (999999999.0, [nm.HF_OFFICIAL, nm.HF_MIRROR])
        _patch({"set": {"anima-theme": "light"}})
        self.assertEqual(nm.get_download_source(), "modelscope")
        self.assertIsNotNone(nm._hf_cache)

        _patch({"remove": ["anima-ui-settings"]})
        self.assertEqual(nm.get_download_source(), "auto")
        self.assertIsNone(nm._hf_cache)

        _put({"anima-ui-settings": json.dumps({"downloadSource": "hf-mirror"})})
        self.assertEqual(nm.get_download_source(), "hf-mirror")
        _put({"anima-theme": "dark"})
        self.assertEqual(nm.get_download_source(), "auto")
        self.assertNotIn("HF_ENDPOINT", os.environ)

    def test_sync_download_source_handles_dict_json_string_and_invalid(self):
        cases = (
            (None, "auto"),
            ({}, "auto"),
            ({"anima-ui-settings": "not-json"}, "auto"),
            ({"anima-ui-settings": {"downloadSource": "invalid"}}, "auto"),
            ({"anima-ui-settings": {"downloadSource": "ModelScope"}}, "modelscope"),
            ({"anima-ui-settings": json.dumps({"downloadSource": "huggingface"})}, "huggingface"),
        )
        for entries, expected in cases:
            with self.subTest(entries=entries):
                self.assertEqual(ui_state.sync_download_source(entries), expected)
                self.assertEqual(nm.get_download_source(), expected)

    def test_startup_lifespan_hydrates_download_source_before_warmup(self):
        from fastapi import FastAPI
        from backend.monitor import history
        from backend.training import shape_preview
        from backend.server import startup_warmup

        (self.config_dir / "ui_state.json").write_text(
            json.dumps({"version": 1, "entries": {"anima-ui-settings": {"downloadSource": "hf-mirror"}}}),
            encoding="utf-8",
        )
        ui_state.clear_cache()
        order: list[str] = []
        warm_done = asyncio.Event()
        orig_sync, orig_warm = ui_state.sync_download_source, nm.warm_up_hf_endpoint

        async def noop_async(*_a, **_kw):
            return None

        def tracked_warm():
            order.append(f"warm:{nm.get_download_source()}")
            try:
                return orig_warm()
            finally:
                warm_done.set()

        async def exercise():
            with (
                patch("backend.regularization.service.recover"),
                patch("backend.regularization.service.runs", return_value=[]),
                patch.object(application.tensorboard, "start"),
                patch.object(application.tensorboard, "stop", side_effect=noop_async),
                patch.object(application.tensorboard, "wait_ready", side_effect=noop_async),
                patch.object(application.task_monitor, "start", side_effect=noop_async),
                patch.object(application.task_monitor, "stop", side_effect=noop_async),
                patch.object(application, "report_runtime_banner", side_effect=noop_async),
                patch.object(startup_warmup.warmup_manager, "_run_torch_probe", side_effect=noop_async),
                patch.object(startup_warmup, "_calibrate_git_version", return_value=None),
                patch.object(shape_preview, "warm_up", side_effect=noop_async),
                patch.object(shape_preview, "close_preview_pool"),
                patch.object(history, "scan_history"),
                patch.object(ui_state, "sync_download_source", side_effect=lambda *a, **kw: (order.append("sync"), orig_sync(*a, **kw))[1]),
                patch.object(nm, "warm_up_hf_endpoint", side_effect=tracked_warm),
                patch.object(nm, "_probe_hf_endpoints") as probe_hf,
            ):
                async with application._application_lifespan(FastAPI()):
                    await asyncio.wait_for(warm_done.wait(), timeout=2.0)
                probe_hf.assert_not_called()

        asyncio.run(exercise())
        self.assertEqual(order, ["sync", "warm:hf-mirror"])
        self.assertEqual(os.environ.get("HF_ENDPOINT"), nm.HF_MIRROR)


if __name__ == "__main__":
    unittest.main()
