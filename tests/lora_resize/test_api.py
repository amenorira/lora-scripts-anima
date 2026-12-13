from __future__ import annotations

import hashlib
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from safetensors.torch import load_file, save_file

from backend.lora_resize import checkpoint, core, service
from backend.server.routes import system as system_routes
from backend.server.routes.lora_resize import router as lora_resize_router

from .helpers import _make_synthetic_lora


class TestLoraResizeAPI(unittest.TestCase):
    def setUp(self) -> None:
        service.clear_caches_for_test()
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)
        app = FastAPI()
        app.include_router(lora_resize_router, prefix="/api")
        app.include_router(system_routes.router, prefix="/api")
        self.client = TestClient(app)

    def tearDown(self) -> None:
        service.clear_caches_for_test()
        self._tmpdir.cleanup()

    def _wait_task(self, task_id: str, timeout: float = 15.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            resp = self.client.get(f"/api/lora-resize/tasks/{task_id}")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()["data"]
            if data["status"] in ("done", "failed", "cancelled"):
                return data
            time.sleep(0.05)
        self.fail(f"Task {task_id} timed out")

    def test_defaults_inspect_analyze_and_cache(self) -> None:
        r_def = self.client.get("/api/lora-resize/defaults")
        self.assertEqual(r_def.status_code, 200)
        d = r_def.json()["data"]
        self.assertIn("devices", d)
        self.assertIn("can_reveal", d)
        self.assertIn("qr", d["svd_methods"])

        src = _make_synthetic_lora(self.tmp / "api_src.safetensors", rank=12, include_conv=True, include_zero=True)
        r_ins = self.client.post("/api/lora-resize/inspect", json={"model_path": str(src)})
        self.assertEqual(r_ins.status_code, 200)
        self.assertEqual(r_ins.json()["data"]["total_layers"], 4)

        r_ana = self.client.post(
            "/api/lora-resize/analyze",
            json={"model_path": str(src), "svd_method": "qr", "device": "cpu"},
        )
        self.assertEqual(r_ana.status_code, 200)
        ana_data = r_ana.json()["data"]
        self.assertFalse(ana_data["cached"])
        task_id = ana_data["task_id"]
        snap = self._wait_task(task_id)
        self.assertEqual(snap["status"], "done")
        self.assertIn("updated_at", snap)
        analysis = snap["analysis"]
        self.assertEqual(analysis["total_layers"], 4)
        self.assertIn("other_float_elems", analysis)
        self.assertIn("other_fixed_bytes", analysis)
        self.assertEqual(len(analysis["layers"]), 4)
        self.assertTrue(all(len(layer["singular_values"]) > 0 for layer in analysis["layers"]))

        r_get = self.client.get(f"/api/lora-resize/analysis/{analysis['analysis_id']}")
        self.assertEqual(r_get.status_code, 200)
        self.assertEqual(r_get.json()["data"]["analysis_id"], analysis["analysis_id"])

        r_light = self.client.get(f"/api/lora-resize/tasks/{task_id}?include_analysis=false")
        self.assertEqual(r_light.status_code, 200)
        self.assertIsNone(r_light.json()["data"]["analysis"])
        self.assertEqual(r_light.json()["data"]["analysis_id"], analysis["analysis_id"])

        r_cancel_done = self.client.post(f"/api/lora-resize/tasks/{task_id}/cancel")
        self.assertEqual(r_cancel_done.status_code, 200)
        self.assertFalse(r_cancel_done.json()["data"]["cancelled"])

        r_ana2 = self.client.post(
            "/api/lora-resize/analyze",
            json={"model_path": str(src), "svd_method": "qr", "device": "cpu"},
        )
        self.assertEqual(r_ana2.status_code, 200)
        self.assertTrue(r_ana2.json()["data"]["cached"])
        self.assertEqual(r_ana2.json()["data"]["analysis_id"], analysis["analysis_id"])

    def test_execute_overwrite_error_codes_and_download(self) -> None:
        src = _make_synthetic_lora(self.tmp / "exec_src.safetensors", rank=16, include_conv=True)
        src_sha_before = hashlib.sha256(src.read_bytes()).hexdigest()

        # 1. Refuses to overwrite source -> camelCase errorCode + no misleading overwrite-source hint
        r_same = self.client.post(
            "/api/lora-resize/execute",
            json={"model_path": str(src), "save_to": str(src), "new_rank": 8, "device": "cpu"},
        )
        self.assertEqual(r_same.status_code, 409)
        self.assertEqual(r_same.json()["data"]["errorCode"], "loraResizeOverwriteSourceForbidden")
        self.assertNotIn("确认覆盖源文件", r_same.json()["message"])

        # 2. Rejects unsupported-only file with HTTP 400 + loraResizeUnsupportedOnly
        only_lokr = self.tmp / "only_lokr_api.safetensors"
        save_file({"lycoris_0.lokr_w1": torch.randn(8, 8)}, str(only_lokr))
        r_unsup = self.client.post(
            "/api/lora-resize/analyze",
            json={"model_path": str(only_lokr), "device": "cpu"},
        )
        self.assertEqual(r_unsup.status_code, 400)
        self.assertEqual(r_unsup.json()["data"]["errorCode"], "loraResizeUnsupportedOnly")

        # 3. Succeeds writing to a new output file
        dst_name = "exec_out_r8.safetensors"
        r_exec = self.client.post(
            "/api/lora-resize/execute",
            json={
                "model_path": str(src),
                "output_dir": str(self.tmp),
                "output_filename": dst_name,
                "new_rank": 8,
                "save_precision": "fp16",
                "dynamic_method": "sv_fro",
                "dynamic_param": 0.95,
                "svd_method": "qr",
                "device": "cpu",
                "verbose": True,
            },
        )
        self.assertEqual(r_exec.status_code, 200)
        exec_task_id = r_exec.json()["data"]["task_id"]
        snap = self._wait_task(exec_task_id)
        self.assertEqual(snap["status"], "done")
        dst = self.tmp / dst_name
        self.assertTrue(dst.is_file())
        self.assertIsNotNone(snap["result"]["avg_fro_retained"])
        self.assertGreater(len(snap["logs"]), 1)
        self.assertEqual(hashlib.sha256(src.read_bytes()).hexdigest(), src_sha_before)

        # 4. Download endpoint serves exact file by task_id and rejects unknown task_id
        r_dl = self.client.get(f"/api/lora-resize/download?task_id={exec_task_id}")
        self.assertEqual(r_dl.status_code, 200)
        self.assertEqual(r_dl.content, dst.read_bytes())

        r_dl_bad = self.client.get("/api/lora-resize/download?task_id=doesnotexist")
        self.assertEqual(r_dl_bad.status_code, 404)
        self.assertEqual(r_dl_bad.json()["data"]["errorCode"], "loraResizeTaskNotFound")

        # 5. Refuses to overwrite existing target when overwrite=False and returns server-confirmed save_to
        r_dup = self.client.post(
            "/api/lora-resize/execute",
            json={
                "model_path": str(src),
                "output_dir": str(self.tmp),
                "output_filename": dst_name,
                "new_rank": 4,
                "device": "cpu",
                "overwrite": False,
            },
        )
        self.assertEqual(r_dup.status_code, 409)
        self.assertEqual(r_dup.json()["data"]["errorCode"], "loraResizeTargetExists")
        self.assertTrue(r_dup.json()["data"]["save_to"].endswith(dst_name))

        # 6. Allows overwriting existing target when overwrite=True and invalidates superseded task download
        r_ov = self.client.post(
            "/api/lora-resize/execute",
            json={
                "model_path": str(src),
                "output_dir": str(self.tmp),
                "output_filename": dst_name,
                "new_rank": 4,
                "device": "cpu",
                "overwrite": True,
            },
        )
        self.assertEqual(r_ov.status_code, 200)
        snap2 = self._wait_task(r_ov.json()["data"]["task_id"])
        self.assertEqual(snap2["status"], "done")
        out_sd = load_file(str(dst))
        self.assertEqual(out_sd["lora_unet_blocks_0_self_attn_q_proj.lora_down.weight"].shape, (4, 64))

        # Old task download must reject serving the overwritten output
        r_dl_old = self.client.get(f"/api/lora-resize/download?task_id={exec_task_id}")
        self.assertEqual(r_dl_old.status_code, 409)
        self.assertEqual(r_dl_old.json()["data"]["errorCode"], "loraResizeOutputReplaced")
        # Latest task download still succeeds
        r_dl_new = self.client.get(f"/api/lora-resize/download?task_id={snap2['task_id']}")
        self.assertEqual(r_dl_new.status_code, 200)
        self.assertEqual(r_dl_new.content, dst.read_bytes())

        # 7. output-dir browse endpoint works
        r_dirs = self.client.get("/api/get_files?pick_type=output-dir")
        self.assertEqual(r_dirs.status_code, 200)
        self.assertEqual(r_dirs.json()["status"], "success")
        self.assertIsInstance(r_dirs.json()["data"]["files"], list)

        # 8. Latest task, cancel, clear
        r_latest = self.client.get("/api/lora-resize/task")
        self.assertEqual(r_latest.status_code, 200)
        self.assertEqual(r_latest.json()["data"]["task_id"], snap2["task_id"])

        r_cancel = self.client.post("/api/lora-resize/cancel")
        self.assertEqual(r_cancel.status_code, 200)

        r_clear = self.client.post("/api/lora-resize/clear")
        self.assertEqual(r_clear.status_code, 200)
        self.assertTrue(r_clear.json()["data"]["cleared"])
        r_after_clear = self.client.get("/api/lora-resize/task")
        self.assertEqual(r_after_clear.status_code, 200)
        self.assertIsNone(r_after_clear.json()["data"])

    def test_execute_api_omitted_output_dir_and_filename_saves_beside_source(self) -> None:
        sub_dir = self.tmp / "beside_src_dir"
        sub_dir.mkdir(parents=True)
        src = _make_synthetic_lora(sub_dir / "hero.safetensors", rank=16, include_conv=False)
        r_exec = self.client.post(
            "/api/lora-resize/execute",
            json={
                "model_path": str(src),
                "output_dir": "",
                "output_filename": "",
                "new_rank": 32,
                "dynamic_method": "sv_fro",
                "dynamic_param": 0.98,
                "device": "cpu",
            },
        )
        self.assertEqual(r_exec.status_code, 200)
        snap = self._wait_task(r_exec.json()["data"]["task_id"])
        self.assertEqual(snap["status"], "done")
        expected = sub_dir / "hero_fro0p98_max32.safetensors"
        self.assertTrue(expected.is_file())
        self.assertEqual(Path(snap["result"]["resolved_save_to"]).resolve(), expected.resolve())

    def test_no_overwrite_enforced_at_publish_when_target_created_mid_run(self) -> None:
        src = _make_synthetic_lora(self.tmp / "toctou_src.safetensors", rank=8, include_conv=False)
        dst = self.tmp / "toctou_out.safetensors"
        sentinel = b"user-existing-file-do-not-overwrite"
        entered = threading.Event()
        release = threading.Event()
        real_resize = core.resize_lora_model

        def _paused_resize(*args, **kwargs):
            entered.set()
            release.wait(timeout=5.0)
            return real_resize(*args, **kwargs)

        with mock.patch.object(core, "resize_lora_model", side_effect=_paused_resize):
            r_exec = self.client.post(
                "/api/lora-resize/execute",
                json={
                    "model_path": str(src),
                    "output_dir": str(self.tmp),
                    "output_filename": dst.name,
                    "new_rank": 4,
                    "device": "cpu",
                    "overwrite": False,
                },
            )
            self.assertEqual(r_exec.status_code, 200)
            self.assertTrue(entered.wait(timeout=5.0))
            dst.write_bytes(sentinel)
            release.set()
            snap = self._wait_task(r_exec.json()["data"]["task_id"])

        self.assertEqual(snap["status"], "failed")
        self.assertEqual(snap["error_code"], "loraResizeTargetExists")
        self.assertEqual(dst.read_bytes(), sentinel)
        self.assertEqual(list(self.tmp.glob(".*.tmp.*")), [])

    def test_cancel_during_save_prevents_publish_and_cleans_temp(self) -> None:
        src = _make_synthetic_lora(self.tmp / "cancel_save_src.safetensors", rank=8, include_conv=False)
        dst = self.tmp / "cancel_save_out.safetensors"
        entered = threading.Event()
        release = threading.Event()
        real_import_st = checkpoint._import_safetensors

        def _paused_import_st():
            lf, so, sv, real_save_file = real_import_st()

            def _wrapped_save(tensors, filename, metadata=None):
                real_save_file(tensors, filename, metadata)
                entered.set()
                release.wait(timeout=5.0)

            return lf, so, sv, _wrapped_save

        with mock.patch.object(checkpoint, "_import_safetensors", side_effect=_paused_import_st):
            r_exec = self.client.post(
                "/api/lora-resize/execute",
                json={
                    "model_path": str(src),
                    "output_dir": str(self.tmp),
                    "output_filename": dst.name,
                    "new_rank": 4,
                    "device": "cpu",
                    "overwrite": True,
                },
            )
            self.assertEqual(r_exec.status_code, 200)
            task_id = r_exec.json()["data"]["task_id"]
            self.assertTrue(entered.wait(timeout=5.0))
            r_cancel = self.client.post(f"/api/lora-resize/tasks/{task_id}/cancel")
            self.assertEqual(r_cancel.status_code, 200)
            self.assertTrue(r_cancel.json()["data"]["cancelled"])
            release.set()
            snap = self._wait_task(task_id)

        self.assertEqual(snap["status"], "cancelled")
        self.assertFalse(dst.exists())
        self.assertEqual(list(self.tmp.glob(".*.tmp.*")), [])

    def test_external_modification_rejects_task_download(self) -> None:
        src = _make_synthetic_lora(self.tmp / "ext_mod_src.safetensors", rank=8, include_conv=False)
        dst = self.tmp / "ext_mod_out.safetensors"
        r_exec = self.client.post(
            "/api/lora-resize/execute",
            json={
                "model_path": str(src),
                "output_dir": str(self.tmp),
                "output_filename": dst.name,
                "new_rank": 4,
                "device": "cpu",
            },
        )
        self.assertEqual(r_exec.status_code, 200)
        task_id = r_exec.json()["data"]["task_id"]
        snap = self._wait_task(task_id)
        self.assertEqual(snap["status"], "done")

        dst.write_bytes(b"externally-replaced-bytes")
        r_dl = self.client.get(f"/api/lora-resize/download?task_id={task_id}")
        self.assertEqual(r_dl.status_code, 409)
        self.assertEqual(r_dl.json()["data"]["errorCode"], "loraResizeOutputReplaced")

    def test_strict_route_validation_and_reveal_guards(self) -> None:
        src = _make_synthetic_lora(self.tmp / "strict_src.safetensors", rank=8, include_conv=False)
        existing = self.tmp / "existing_target.safetensors"
        existing.write_bytes(b"keep-me")

        # 1. model_path: null or whitespace-only must return 400 (not 404 "None")
        for bad_path in (None, "   "):
            r_bad_path = self.client.post("/api/lora-resize/inspect", json={"model_path": bad_path})
            self.assertEqual(r_bad_path.status_code, 400)
            self.assertEqual(r_bad_path.json()["data"]["errorCode"], "loraResizeInvalidParams")

        # 2. overwrite: "false" string must be rejected with 400 and never overwrite
        r_str_bool = self.client.post(
            "/api/lora-resize/execute",
            json={
                "model_path": str(src),
                "output_dir": str(self.tmp),
                "output_filename": existing.name,
                "new_rank": 4,
                "device": "cpu",
                "overwrite": "false",
            },
        )
        self.assertEqual(r_str_bool.status_code, 400)
        self.assertEqual(r_str_bool.json()["data"]["errorCode"], "loraResizeInvalidParams")
        self.assertEqual(existing.read_bytes(), b"keep-me")

        # 3. boolean or out-of-range numeric fields must be rejected with 400
        for bad_payload in (
            {"model_path": str(src), "new_rank": True, "device": "cpu"},
            {"model_path": str(src), "new_rank": 999, "device": "cpu"},
            {"model_path": str(src), "new_rank": 4.5, "device": "cpu"},
            {"model_path": str(src), "new_rank": 4, "svd_lowrank_niter": 99, "device": "cpu"},
        ):
            r_bad = self.client.post("/api/lora-resize/execute", json=bad_payload)
            self.assertEqual(r_bad.status_code, 400, f"payload={bad_payload} resp={r_bad.text}")
            self.assertEqual(r_bad.json()["data"]["errorCode"], "loraResizeInvalidParams")

        # 4. Reverse-proxied /reveal request must be rejected with 403 monitorRevealUnavailable
        r_proxy = self.client.post(
            "/api/lora-resize/reveal",
            json={"task_id": "any"},
            headers={"X-Forwarded-For": "203.0.113.10"},
        )
        self.assertEqual(r_proxy.status_code, 403)
        self.assertEqual(r_proxy.json()["data"]["errorCode"], "monitorRevealUnavailable")
