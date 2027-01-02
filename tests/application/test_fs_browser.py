"""内置文件/文件夹浏览器后端接口测试（/api/fs/roots, /api/fs/list, /api/fs/dir_stats, /api/fs/mkdir）。"""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import constants
from backend.server.routes import system as system_routes
from backend.training import checkpoint_state


def _create_valid_state_dir(state_dir: Path, *, step: int | None = None) -> None:
    """Create a minimal valid Accelerate state directory accepted by resumable_state()."""
    state_dir.mkdir(parents=True, exist_ok=True)
    for name in ("random_states_0.pkl", "optimizer.bin", "scheduler.bin", "pytorch_model.bin"):
        with zipfile.ZipFile(state_dir / name, "w") as zf:
            zf.writestr("data.pkl", b"ok" * 32)
    if step is not None:
        (state_dir / "train_state.json").write_text(json.dumps({"global_step": step}), encoding="utf-8")


class FsBrowserApiTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.repo = self.base / "repo"
        self.models = self.repo / "models"
        self.train = self.repo / "train"
        self.output = self.repo / "output"
        self.config = self.repo / "config"
        self.outside = self.base / "external_drive"
        for d in (self.repo / "backend", self.models, self.train, self.output, self.config, self.outside):
            d.mkdir(parents=True, exist_ok=True)

        app = FastAPI()
        app.include_router(system_routes.router, prefix="/api")
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def tearDown(self):
        self._tmp.cleanup()

    def _patch_roots(self):
        stack = ExitStack()
        for target in (constants, system_routes):
            for attr, val in (
                ("REPO_ROOT", self.repo),
                ("SD_MODELS_DIR", self.models),
                ("TRAIN_DIR", self.train),
                ("OUTPUT_DIR", self.output),
                ("CONFIG_DIR", self.config),
            ):
                if hasattr(target, attr):
                    stack.enter_context(patch.object(target, attr, val))
        return stack

    def test_fs_roots_returns_project_and_external_locations(self):
        with self._patch_roots():
            resp = self.client.get("/api/fs/roots")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()["data"]
        keys = [r["key"] for r in data["project_roots"]]
        self.assertEqual(keys, ["models", "train", "output", "config"])
        self.assertTrue(len(data["external_roots"]) >= 1)
        self.assertTrue(any(r.get("kind") == "home" for r in data["external_roots"]))

    def test_fs_list_supports_drilldown_ext_filter_and_recursive(self):
        (self.models / "dit").mkdir()
        (self.models / "dit" / "anima.safetensors").write_bytes(b"1234")
        (self.models / "base.ckpt").write_bytes(b"12")
        (self.models / "notes.txt").write_text("hi", encoding="utf-8")

        with self._patch_roots():
            # 单层匹配扩展名
            r1 = self.client.get("/api/fs/list", params={"path": "./models", "mode": "file", "exts": ".safetensors,.ckpt"})
            self.assertEqual(r1.status_code, 200)
            d1 = r1.json()["data"]
            self.assertEqual(d1["current_path"], "./models")
            names1 = {e["name"] for e in d1["entries"]}
            self.assertEqual(names1, {"dit", "base.ckpt"})

            # show_all=true 显示所有文件
            r_all = self.client.get("/api/fs/list", params={"path": "./models", "mode": "file", "exts": ".safetensors", "show_all": "true"})
            self.assertIn("notes.txt", {e["name"] for e in r_all.json()["data"]["entries"]})

            # recursive=true 展开子目录并带 rel_dir
            r_rec = self.client.get("/api/fs/list", params={"path": "./models", "mode": "file", "exts": ".safetensors", "recursive": "true"})
            rec_entries = r_rec.json()["data"]["entries"]
            self.assertEqual(len(rec_entries), 1)
            self.assertEqual(rec_entries[0]["name"], "anima.safetensors")
            self.assertEqual(rec_entries[0]["rel_dir"], "dit")

    def test_fs_list_detects_history_runs_and_missing_paths(self):
        (self.output / "commissions").mkdir()
        run_a = self.output / "asuka_20261231_120000_abcdef01"
        run_a.mkdir()
        run_b = self.output / "manual_run"
        run_b.mkdir()
        (run_b / "run_info.txt").write_text("ok", encoding="utf-8")

        with self._patch_roots():
            r = self.client.get("/api/fs/list", params={"path": "./output", "mode": "dest-dir"})
            self.assertEqual(r.status_code, 200)
            by_name = {e["name"]: e for e in r.json()["data"]["entries"]}
            self.assertFalse(by_name["commissions"]["is_run_dir"])
            self.assertTrue(by_name["asuka_20261231_120000_abcdef01"]["is_run_dir"])
            self.assertTrue(by_name["manual_run"]["is_run_dir"])

            # 尚不存在的路径明确返回 exists=False（由前端提示并保持当前浏览状态）
            r_miss = self.client.get("/api/fs/list", params={"path": "./output/new_bucket", "mode": "dest-dir"})
            self.assertEqual(r_miss.status_code, 200)
            miss_data = r_miss.json()["data"]
            self.assertFalse(miss_data["exists"])
            self.assertNotIn("missing_creatable", miss_data)

            r_miss_file = self.client.get("/api/fs/list", params={"path": "./models/typo_dir", "mode": "file"})
            self.assertEqual(r_miss_file.status_code, 200)
            self.assertFalse(r_miss_file.json()["data"]["exists"])

    def test_fs_dir_stats_and_leaf_summary(self):
        ds = self.train / "char_pack"
        sub = ds / "10_asuka"
        sub.mkdir(parents=True)
        (sub / "a.png").write_bytes(b"img")
        (sub / "a.txt").write_text("tag", encoding="utf-8")
        (sub / "b.webp").write_bytes(b"img")

        with self._patch_roots():
            # 叶目录列表自带 dir_summary
            r_leaf = self.client.get("/api/fs/list", params={"path": "./train/char_pack/10_asuka", "mode": "dir"})
            self.assertEqual(r_leaf.json()["data"]["dir_summary"], {"images": 2, "captioned": 1})

            # 异步批量统计含子集数
            r_stats = self.client.post("/api/fs/dir_stats", json={"paths": ["./train/char_pack"]})
            self.assertEqual(r_stats.status_code, 200)
            st = r_stats.json()["data"]["stats"]["./train/char_pack"]
            self.assertEqual(st["images"], 2)
            self.assertEqual(st["captioned"], 1)
            self.assertEqual(st["subsets"], 1)

    def test_fs_mkdir_supports_external_paths_and_rejects_bad_names(self):
        with self._patch_roots():
            # 项目外目录允许浏览和新建文件夹（与原生选择器对等）
            r_ext_list = self.client.get("/api/fs/list", params={"path": str(self.outside), "mode": "dir"})
            self.assertEqual(r_ext_list.status_code, 200)
            self.assertTrue(r_ext_list.json()["data"]["exists"])

            r_ext_mk = self.client.post("/api/fs/mkdir", json={"parent": str(self.outside), "name": "new_ds"})
            self.assertEqual(r_ext_mk.status_code, 200)
            self.assertTrue((self.outside / "new_ds").is_dir())

            # 重名返回 409
            r_dup = self.client.post("/api/fs/mkdir", json={"parent": str(self.outside), "name": "new_ds"})
            self.assertEqual(r_dup.status_code, 409)

            # 非法名称与路径穿越仍严格返回 400
            for bad_name in ("", " ", ".", "..", "a..b", "a/b", "a\\b", "bad*name", "tail.", "x\x00y"):
                r_bad = self.client.post("/api/fs/mkdir", json={"parent": str(self.outside), "name": bad_name})
                self.assertEqual(r_bad.status_code, 400, f"Expected 400 for {bad_name!r}")

    def test_windows_drive_enumeration_does_not_truncate_at_first_null(self):
        import ctypes
        from backend.utils import fs_browser

        raw = "C:\\\x00D:\\\x00E:\\\x00\x00"

        class _FakeKernel32:
            def GetLogicalDriveStringsW(self, _size, buf):
                for i, ch in enumerate(raw):
                    buf[i] = ch
                return len(raw) - 1

        class _FakeWindll:
            kernel32 = _FakeKernel32()

        with patch.object(ctypes, "windll", _FakeWindll(), create=True), \
             patch.object(Path, "exists", return_value=True):
            drives = fs_browser._list_windows_drives()
        self.assertEqual([d["label"] for d in drives], ["C:/", "D:/", "E:/"])

    def test_get_files_state_dir_lists_only_resumable_states(self):
        run_a = self.output / "anime_lora_20261128"
        _create_valid_state_dir(run_a / "anime-000002-state", step=420)
        _create_valid_state_dir(self.output / "style_run" / "style-step000750-state")
        broken = run_a / "anime-000003-state"
        broken.mkdir(parents=True)
        (broken / checkpoint_state.SAVE_IN_PROGRESS).touch()
        (broken / "train_state.json").write_text('{"global_step": 600}', encoding="utf-8")

        with self._patch_roots():
            resp = self.client.get("/api/get_files", params={"pick_type": "state-dir"})
        self.assertEqual(resp.status_code, 200)
        by_name = {item["name"]: item for item in resp.json()["data"]["files"]}
        self.assertEqual(set(by_name), {"anime-000002-state", "style-step000750-state"})
        ep, st = by_name["anime-000002-state"], by_name["style-step000750-state"]
        self.assertEqual((ep["run_name"], ep["epoch"], ep["step"], ep["size"]), ("anime_lora_20261128", 2, 420, ep["size_bytes"]))
        self.assertGreater(ep["size"], 0)
        self.assertTrue(ep["path"].endswith("output/anime_lora_20261128/anime-000002-state"))
        self.assertEqual((st["run_name"], st["step"], st["epoch"]), ("style_run", 750, None))

    def test_get_files_model_and_saved_model_exact_extensions_and_skip_noise_dirs(self):
        def _touch(base, rels):
            for rel in rels:
                t = base / rel
                t.parent.mkdir(parents=True, exist_ok=True)
                t.write_bytes(b"data")

        _touch(self.models, (
            "base.safetensors", "UPPER.SAFETENSORS", "legacy.ckpt", "weights.pt", "lora_legacy.pth",
            "nested/sub/deep_model.pt", "prompts.txt", "optimizer.bin", "caption.txt",
            "concept_0001.png", "backup.safetensors.bak", "backup.pth.bak",
        ))
        _touch(self.output, (
            "run1/lora.safetensors", "run1/lora_v2.pth", "run1/UPPER.SAFETENSORS", "run1/prompts.txt",
            "run1/optimizer.bin", "run1/caption.txt", "run1/concept_0001.png",
            "run1/sample/preview_fake.safetensors", "run1/log/events_fake.pt",
            "run1/logs/legacy_fake.ckpt", "custom/a/b/c/d/deep_lora.safetensors",
        ))
        state_dir = self.output / "run1" / "run1-000001-state"
        _create_valid_state_dir(state_dir, step=100)
        _touch(state_dir, ("model.safetensors", "scaler.pt"))

        with self._patch_roots():
            r_models = self.client.get("/api/get_files", params={"pick_type": "model-file"})
            r_saved = self.client.get("/api/get_files", params={"pick_type": "model-saved-file"})
        self.assertEqual(
            {item["name"] for item in r_models.json()["data"]["files"]},
            {"base.safetensors", "UPPER.SAFETENSORS", "legacy.ckpt", "weights.pt", "lora_legacy.pth", "deep_model.pt"},
        )
        self.assertEqual(
            {item["name"] for item in r_saved.json()["data"]["files"]},
            {"lora.safetensors", "lora_v2.pth", "UPPER.SAFETENSORS", "deep_lora.safetensors"},
        )

        captured_types = []
        with patch.object(system_routes, "native_picker_is_available", return_value=True), \
             patch.object(system_routes, "open_file_selector", side_effect=lambda _d, _t, ft: (captured_types.append(ft), "")[1]):
            self.assertEqual(self.client.get("/api/pick_file", params={"picker_type": "model-file"}).status_code, 200)
        self.assertIn("*.pth", captured_types[0][0][1])

    def test_files_mkdir_defaults_to_train_dir_and_enforces_security(self):
        with self._patch_roots():
            r = self.client.post("/api/files/mkdir", json={"parent": "", "name": "10_alice"})
            body = r.json()
            self.assertEqual((r.status_code, body["status"], body["name"], body["path"]), (200, "success", "10_alice", "./train/10_alice"))
            self.assertTrue((self.train / "10_alice").is_dir())
            self.assertEqual(self.client.post("/api/files/mkdir", json={"parent": "./train", "name": "10_alice"}).status_code, 409)
            for bad_name in ("", "   ", ".", "..", "a..b", "a/b", "a\\b", "bad\x01name", "c:drive"):
                self.assertEqual(self.client.post("/api/files/mkdir", json={"parent": "", "name": bad_name}).status_code, 400, bad_name)
            for bad_parent in (str(self.outside), str(self.repo), "./backend", "../outside"):
                self.assertEqual(self.client.post("/api/files/mkdir", json={"parent": bad_parent, "name": "pwn"}).status_code, 403, bad_parent)
                self.assertFalse((self.outside / "pwn").exists())
            self.assertEqual(self.client.post("/api/files/mkdir", json={"parent": "./output", "name": "custom_out"}).status_code, 200)
            self.assertTrue((self.output / "custom_out").is_dir())

    def test_external_data_dir_does_not_bypass_writable_root_confinement(self):
        ext = self.base / "ext_data"
        dirs = {sub: ext / sub for sub in ("train", "models", "config", "output", "logs")}
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        with patch.multiple(
            system_routes, REPO_ROOT=self.repo, TRAIN_DIR=dirs["train"],
            SD_MODELS_DIR=dirs["models"], CONFIG_DIR=dirs["config"], OUTPUT_DIR=dirs["output"],
        ):
            for bad_parent in ("train/..", str(ext), str(dirs["logs"])):
                self.assertEqual(self.client.post("/api/files/mkdir", json={"parent": bad_parent, "name": "escaped"}).status_code, 403, bad_parent)
                self.assertFalse((ext / "escaped").exists())
            self.assertEqual(self.client.post("/api/files/mkdir", json={"parent": "", "name": "cloud_ds"}).status_code, 200)
            self.assertTrue((dirs["train"] / "cloud_ds").is_dir())


if __name__ == "__main__":
    unittest.main()
