"""内置文件/文件夹浏览器后端接口测试（/api/fs/roots, /api/fs/list, /api/fs/dir_stats, /api/fs/mkdir）。"""

from __future__ import annotations

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import constants
from backend.server.routes import system as system_routes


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
        for d in (self.models, self.train, self.output, self.config, self.outside):
            d.mkdir(parents=True, exist_ok=True)

        app = FastAPI()
        app.include_router(system_routes.router, prefix="/api")
        self.client = TestClient(app)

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


if __name__ == "__main__":
    unittest.main()
