import base64
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from backend.tagger import api_engine, captioning

RESPONSE = {"caption": {"long": "Long description\nVisible text", "medium": "Medium description", "short": "Short description"}, "watermark": [], "borders": ["none"]}


class CaptioningTests(unittest.TestCase):
    def test_encode_preserves_input_and_flattens_transparency(self):
        for color, expected in (((10, 20, 30), (10, 20, 30)), ((0, 0, 0, 0), (255, 255, 255))):
            image = Image.new("RGBA" if len(color) == 4 else "RGB", (4, 2), color)
            url = api_engine.encode_image(image, 2, jpeg_quality=None)
            self.assertEqual(image.getpixel((0, 0)), color)
            with Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as result:
                self.assertEqual((result.size, result.getpixel((0, 0))), ((2, 1), expected))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = self.root / "sample.png"
        Image.new("RGB", (48, 32)).save(self.image)

    def config(self, **kwargs):
        return captioning.validate_config({"base_url": "http://fixture/v1", "model": "fixture-vlm", "max_retries": 0, **kwargs}, captioning.validate_options({}))

    def runtime(self, **kwargs):
        return captioning.prepare_runtime(captioning.validate_options(kwargs), self.root)

    def test_cancellation_after_response_does_not_write_results(self):
        cancel = threading.Event()
        def returned(*_args, **_kwargs):
            cancel.set()
            return RESPONSE, json.dumps(RESPONSE)
        with patch.object(api_engine, "interrogate", side_effect=returned), self.assertRaises(InterruptedError):
            captioning.process(self.config(), self.image, self.runtime(), cancel_event=cancel)
        self.assertFalse(self.image.with_suffix(".txt").exists())
        self.assertFalse((self.root / "sample_caption.json").exists())


    def test_plain_caption_generation_regeneration_and_json_export(self):
        self.image.with_suffix(".txt").write_text("original tags", encoding="utf-8")
        config = self.config()
        with patch.object(api_engine, "interrogate", return_value=(RESPONSE, json.dumps(RESPONSE))) as call:
            runtime = self.runtime(output_format="plain", candidates=["long"])
            captioning.process(config, self.image, runtime)
            self.assertEqual(self.image.with_suffix(".txt").read_text(encoding="utf-8"), "Long description Visible text\n")
            record = self.root / "sample_caption.json"
            data = json.loads(record.read_text(encoding="utf-8"))
            self.assertEqual(data["response"], RESPONSE)
            self.assertEqual(data["reference"], "original tags")
            captioning.process(config, self.image, self.runtime(output_format="plain", candidates=["short"], overwrite=True))
            self.assertEqual(json.loads(record.read_text(encoding="utf-8"))["reference"], "original tags")
            calls = call.call_count
            captioning.process(config, self.image, self.runtime(mode="export", output_format="plain", candidates=["original"], overwrite=True))
            self.assertEqual(self.image.with_suffix(".txt").read_text(encoding="utf-8"), "original tags\n")
            captioning.process(config, self.image, self.runtime(mode="export", candidates=["long", "short"], overwrite=True))
            self.assertIn("---===--- # long\nLong description", self.image.with_suffix(".txt").read_text(encoding="utf-8"))
            self.assertEqual(call.call_count, calls)

            # A manually replaced ordinary reference is new input, not our prior output.
            self.image.with_suffix(".txt").write_text("new manual reference", encoding="utf-8")
            captioning.process(config, self.image, self.runtime(output_format="plain", candidates=["long"], overwrite=True))
            self.assertEqual(json.loads(record.read_text(encoding="utf-8"))["reference"], "new manual reference")

    def test_api_key_fallback_and_metadata_url_blocking(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "sk-secret"}):
            self.assertEqual(api_engine.resolve_api_key("", "http://127.0.0.1:11434/v1"), "sk-secret")
            self.assertEqual(api_engine.resolve_api_key("", "https://api.openai.com/v1"), "sk-secret")
            self.assertEqual(api_engine.resolve_api_key("custom", "https://evil.example/v1"), "custom")
        self.assertEqual(api_engine.validate_base_url("http://127.0.0.1:11434/v1"), "http://127.0.0.1:11434/v1")
        for blocked in (
            "http://169.254.169.254/latest/meta-data",
            "http://[::ffff:169.254.169.254]/",
            "http://100.100.100.200/latest/meta-data",
            "http://[64:ff9b::169.254.169.254]/",
            "http://2852039166/",
            "http://0xa9fea9fe/",
            "http://0251.0376.0251.0376/",
            "http://169.254.43518/",
            "http://169.16689662/",
            "http://0xA9.0xFE.0xA9.0xFE/",
            "http://metadata.google.internal/",
            "http://metadata.google.internal./",
            "http://metadata.goog./",
            "http://[fd00:ec2::254]/",
            "http://[fd00:0ec2::254]/latest/meta-data",
            "http://user:pass@127.0.0.1:11434/v1",
            "http://127.0.0.1:11434/v1?x=1",
            "http://127.0.0.1:11434/v1#frag",
            "http://127.0.0.1\\@evil.example/v1",
        ):
            with self.assertRaises(ValueError, msg=blocked):
                api_engine.validate_base_url(blocked)
        self.assertIsNone(api_engine._parse_nonstandard_ipv4("１６９.２５４.１６９.２５４"))
        self.assertEqual(api_engine.redact_secret("err sk-secret!", "sk-secret"), "err [redacted]!")
        self.assertEqual(api_engine.redact_secret("none left", "none"), "none left")

        # validate_config falls back on None/empty numerics and rejects bools.
        cfg = api_engine.validate_config({
            "base_url": "http://127.0.0.1:11434/v1",
            "api_key": "sk-secret",
            "model": "m",
            "prompt": "p",
            "temperature": "",
            "timeout": None,
            "top_p": "",
        })
        self.assertEqual(cfg.temperature, api_engine.DEFAULT_TEMPERATURE)
        self.assertEqual(cfg.timeout, api_engine.DEFAULT_TIMEOUT)
        self.assertIsNone(cfg.top_p)
        with self.assertRaises(ValueError):
            api_engine.validate_config({
                "base_url": "http://127.0.0.1:11434/v1",
                "api_key": "sk-secret",
                "model": "m",
                "prompt": "p",
                "temperature": True,
            })

        # Retry-After rejects NaN/Inf/negative values; choices[0] must be a dict.
        self.assertEqual(api_engine._retry_delay(0, "nan"), 2.0)
        self.assertEqual(api_engine._retry_delay(0, "inf"), 2.0)
        self.assertEqual(api_engine._retry_delay(0, "-5"), 2.0)
        self.assertEqual(api_engine._retry_delay(0, "12"), 12.0)
        with self.assertRaises(api_engine.ApiTransientError):
            api_engine._extract_content({"choices": ["bad"]}, api_engine.PROTOCOL_CHAT)

    def test_tagger_upload_suffix_guard_and_workspace_cleanup(self):
        import backend.constants as constants
        from backend.server.routes import tagger as tagger_routes
        from backend.tagger import workspace_state

        self.assertTrue(tagger_routes._SAFE_SUFFIX_RE.fullmatch(".jfif"))
        self.assertFalse(tagger_routes._SAFE_SUFFIX_RE.fullmatch(".png/evil"))

        uploads_dir = self.root / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        expired_file = uploads_dir / "old.png"
        expired_file.write_bytes(b"img")
        outside_file = self.root / "keep.png"
        outside_file.write_bytes(b"keep")
        old_time = 0.0
        with patch.object(constants, "TAGGER_CACHE_DIR", self.root), \
             patch.dict(workspace_state._sources, {
                 "exp": {"kind": "upload", "root": str(expired_file), "created_at": old_time},
                 "esc": {"kind": "upload", "root": str(outside_file), "created_at": old_time},
             }, clear=True), \
             patch.dict(workspace_state._tasks, {}, clear=True):
            workspace_state._cleanup()
        self.assertFalse(expired_file.exists())
        self.assertTrue(outside_file.exists())

    def test_wd14_load_rejects_bad_csv_atomically(self):
        from backend.tagger.interrogators.wd14 import WaifuDiffusionInterrogator

        interrogator = WaifuDiffusionInterrogator("wd14-test", repo_id="org/repo")
        bad_csv = self.root / "selected_tags.csv"
        bad_csv.write_text("tag_id,category\n1,0\n", encoding="utf-8")
        dummy_model = self.root / "model.onnx"
        dummy_model.write_bytes(b"dummy")
        with patch.object(interrogator, "download", return_value=(dummy_model, bad_csv)), \
             patch("backend.tagger.interrogators.wd14.create_onnx_session") as create_sess:
            with self.assertRaises(ValueError):
                interrogator.load()
        create_sess.assert_not_called()
        self.assertIsNone(getattr(interrogator, "model", None))
        self.assertIsNone(getattr(interrogator, "tags", None))

        # Blank lines are skipped and duplicate tag names are deduplicated as in pandas+dict.
        import numpy as np
        from unittest.mock import MagicMock

        ok_csv = self.root / "tags_ok.csv"
        ok_csv.write_text("tag_id,name\n0,r0\n\n1,r1\n2,r2\n3,r3\n4,dup\n5,dup\n\n", encoding="utf-8")
        fake_session = MagicMock()
        fake_session.get_outputs.return_value = [MagicMock(shape=[1, 6], name="out")]
        fake_session.get_inputs.return_value = [MagicMock(shape=[1, 16, 16, 3], name="in")]
        fake_session.run.return_value = [np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.9]], dtype=np.float32)]
        with patch.object(interrogator, "download", return_value=(dummy_model, ok_csv)), \
             patch("backend.tagger.interrogators.wd14.create_onnx_session", return_value=fake_session):
            interrogator.load()
            result = interrogator.interrogate(Image.new("RGB", (16, 16)))
        self.assertEqual(len(result["general"]), 1)
        self.assertEqual(result["general"][0][0], "dup")
        self.assertAlmostEqual(result["general"][0][1], 0.9, places=5)

    def test_tagger_single_image_releases_lock_on_cancelled_error(self):
        import asyncio
        from types import SimpleNamespace
        from backend.server.routes import tagger as tagger_routes

        released = []
        fake_ws = SimpleNamespace(
            claim_direct_tagger=lambda _owner: None,
            release_direct_tagger=lambda owner: released.append(owner),
        )
        fake_file = SimpleNamespace(filename="a.png", content_type="image/png")
        with patch.object(tagger_routes, "_ws", return_value=fake_ws), \
             patch.object(tagger_routes, "_lazy", return_value={"wd14": object()}), \
             patch.object(tagger_routes, "_read_upload_limited", side_effect=asyncio.CancelledError()):
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(tagger_routes.tagger_single_image(file=fake_file, interrogator_model="wd14"))
        self.assertEqual(len(released), 1)

        # Non-UnidentifiedImageError decode failures return taggerReadImageFailed without traceback noise.
        released.clear()
        with patch.object(tagger_routes, "_ws", return_value=fake_ws), \
             patch.object(tagger_routes, "_lazy", return_value={"wd14": object()}), \
             patch.object(tagger_routes, "_read_upload_limited", return_value=b"fake"), \
             patch("PIL.Image.open", side_effect=OSError("truncated stream")):
            res = asyncio.run(tagger_routes.tagger_single_image(file=fake_file, interrogator_model="wd14"))
        self.assertEqual(res.data["errorCode"], "taggerReadImageFailed")
        self.assertEqual(len(released), 1)

    def test_workspace_api_task_redacts_error_and_clears_payload_when_no_failures(self):
        from backend.tagger import workspace, workspace_tasks

        task = {
            "id": "t1",
            "status": "running",
            "phase": "running",
            "items": [{"name": "a.png", "path": str(self.image), "status": "running"}],
            "items_version": 0,
            "snapshot_revision": 0,
            "logs": [],
            "lock": __import__("threading").RLock(),
            "started_at": 0.0,
            "updated_at": 0.0,
            "success": 1,
            "skipped": 0,
            "failed": 0,
            "checked": 1,
            "written": 1,
            "reused": 0,
            "total": 1,
            "current": 1,
            "api_payload": {"api_key": "sk-secret"},
        }
        workspace_tasks._finish_task(task, "done")
        self.assertIsNone(task["api_payload"])

        task_failed = dict(task, failed=1, api_payload={"api_key": "sk-secret"}, items=list(task["items"]), logs=[])
        workspace_tasks._finish_task(task_failed, "done")
        self.assertEqual(task_failed["api_payload"], {"api_key": "sk-secret"})

        task_err = dict(task, failed=0, api_payload={"api_key": "sk-secret"}, items=[{"name": "a.png", "path": str(self.image), "status": "pending"}], logs=[])
        task_err["cancel_event"] = __import__("threading").Event()
        task_err["source_root"] = str(self.root)
        fake_cfg = api_engine.ApiConfig(base_url="http://127.0.0.1:11434/v1", api_key="sk-secret", model="m", prompt="p")
        with patch.object(workspace.captioning, "prepare_runtime", side_effect=RuntimeError("boom sk-secret")):
            workspace._run_api_task(task_err, [self.image], {"captioning": {"mode": "generate", "dry_run": False}}, fake_cfg)
        self.assertIn("[redacted]", task_err["error_detail"])
        self.assertNotIn("sk-secret", task_err["error_detail"])
        self.assertIsNone(task_err["api_payload"])
