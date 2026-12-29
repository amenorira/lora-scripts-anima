"""内置更新器后端核心逻辑与边界测试。"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from backend import constants
from backend.core import updater
from backend.server import ui_state


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return res.stdout.strip()


def _write(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    return path


class UpdaterCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="anima-updater-test-")
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.remote = self.base / "remote-repo"
        self.local = self.base / "local-repo"
        self.cache_dir = self.base / "cache"
        self.config_dir = self.base / "config"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.config_dir.mkdir(parents=True, exist_ok=True)

        self._orig_repo_root = constants.REPO_ROOT
        self._orig_cache_dir = constants.CACHE_DIR
        self._orig_config_dir = constants.CONFIG_DIR
        self._orig_interval = updater.get_update_check_interval()

        constants.REPO_ROOT = self.local
        constants.CACHE_DIR = self.cache_dir
        constants.CONFIG_DIR = self.config_dir
        updater.set_update_check_interval("6h")
        updater._startup_checked_once = False
        updater._apply_in_progress = False
        updater.register_uvicorn_server(SimpleNamespace(should_exit=False))

        self._env_patch = mock.patch.dict(
            os.environ,
            {
                "ANIMA_UPDATE_ALLOWED_ORIGIN": str(self.remote),
                "ANIMA_MANAGED_LAUNCHER": "1",
                "ANIMA_LAUNCHER_KIND": "start.bat",
                "ANIMA_HOST": "127.0.0.1",
                "ANIMA_PORT": "12333",
            },
            clear=False,
        )
        self._env_patch.start()
        self.addCleanup(self._cleanup_state)

    def _cleanup_state(self) -> None:
        self._env_patch.stop()
        constants.REPO_ROOT = self._orig_repo_root
        constants.CACHE_DIR = self._orig_cache_dir
        constants.CONFIG_DIR = self._orig_config_dir
        updater.set_update_check_interval(self._orig_interval)
        updater._startup_checked_once = False
        updater._apply_in_progress = False
        updater.register_uvicorn_server(SimpleNamespace(should_exit=False))
        ui_state.clear_cache()

    def _init_repos(self) -> None:
        self.remote.mkdir(parents=True, exist_ok=True)
        _git(self.remote, "init", "-b", "main")
        _git(self.remote, "config", "user.name", "Updater Test")
        _git(self.remote, "config", "user.email", "updater@example.invalid")
        _write(self.remote, "VERSION", "26.1220.00001")
        _write(
            self.remote,
            "CHANGELOG.md",
            "# Changelog\n\n## v26.1220.00001 - 2026-12-20\n\n初始版本说明。\n",
        )
        _write(
            self.remote,
            "CHANGELOG-en.md",
            "# Changelog\n\n## v26.1220.00001 - 2026-12-20\n\nInitial release notes.\n",
        )
        _write(self.remote, "requirements.txt", "fastapi==0.115.0\n")
        _write(self.remote, "app.py", "print('v1')\n")
        _write(self.remote, "config/sample_prompts.txt", "prompt v1\n")
        _git(self.remote, "add", ".")
        _git(self.remote, "commit", "-m", "chore: 发布 v26.1220.00001 版本")

        _git(self.base, "clone", str(self.remote), str(self.local))
        _git(self.local, "config", "user.name", "Updater Test")
        _git(self.local, "config", "user.email", "updater@example.invalid")

    def _publish_remote(self, files: dict[str, str], msg: str) -> str:
        for rel, content in files.items():
            _write(self.remote, rel, content)
        _git(self.remote, "add", ".")
        _git(self.remote, "commit", "-m", msg)
        return _git(self.remote, "rev-parse", "HEAD")

    def test_isolated_cross_version_check_keeps_main_git_untouched(self) -> None:
        self._init_repos()
        before_head = _git(self.local, "rev-parse", "HEAD")
        before_origin_main = _git(self.local, "rev-parse", "refs/remotes/origin/main")

        # 远端连续发布 3 个版本，其中第 2 个版本修改了 requirements.txt
        self._publish_remote(
            {
                "VERSION": "26.1223.00002",
                "CHANGELOG.md": (
                    "# Changelog\n\n"
                    "## v26.1223.00002 - 2026-12-23\n\n版本 2 变更。\n\n"
                    "## v26.1220.00001 - 2026-12-20\n\n初始版本说明。\n"
                ),
                "CHANGELOG-en.md": (
                    "# Changelog\n\n"
                    "## v26.1223.00002 - 2026-12-23\n\nRelease 2 notes.\n\n"
                    "## v26.1220.00001 - 2026-12-20\n\nInitial release notes.\n"
                ),
            },
            "chore: 发布 v26.1223.00002 版本",
        )
        self._publish_remote(
            {
                "VERSION": "26.1226.00003",
                "requirements.txt": "fastapi==0.115.0\nuvicorn==0.34.0\n",
                "CHANGELOG.md": (
                    "# Changelog\n\n"
                    "## v26.1226.00003 - 2026-12-26\n\n版本 3 变更（含依赖）。\n\n"
                    "## v26.1223.00002 - 2026-12-23\n\n版本 2 变更。\n\n"
                    "## v26.1220.00001 - 2026-12-20\n\n初始版本说明。\n"
                ),
                "CHANGELOG-en.md": (
                    "# Changelog\n\n"
                    "## v26.1226.00003 - 2026-12-26\n\nRelease 3 notes.\n\n"
                    "## v26.1223.00002 - 2026-12-23\n\nRelease 2 notes.\n\n"
                    "## v26.1220.00001 - 2026-12-20\n\nInitial release notes.\n"
                ),
            },
            "chore: 发布 v26.1226.00003 版本",
        )
        latest_sha = self._publish_remote(
            {
                "VERSION": "26.1229.00004",
                "app.py": "print('v4')\n",
                "CHANGELOG.md": (
                    "# Changelog\n\n"
                    "## v26.1229.00004 - 2026-12-29\n\n版本 4 最新变更。\n\n"
                    "## v26.1226.00003 - 2026-12-26\n\n版本 3 变更（含依赖）。\n\n"
                    "## v26.1223.00002 - 2026-12-23\n\n版本 2 变更。\n\n"
                    "## v26.1220.00001 - 2026-12-20\n\n初始版本说明。\n"
                ),
                "CHANGELOG-en.md": (
                    "# Changelog\n\n"
                    "## v26.1229.00004 - 2026-12-29\n\nRelease 4 latest.\n\n"
                    "## v26.1226.00003 - 2026-12-26\n\nRelease 3 notes.\n\n"
                    "## v26.1223.00002 - 2026-12-23\n\nRelease 2 notes.\n\n"
                    "## v26.1220.00001 - 2026-12-20\n\nInitial release notes.\n"
                ),
            },
            "chore: 发布 v26.1229.00004 版本",
        )

        status = asyncio.run(updater.check_updates(force=True, locale="zh-CN"))

        # 主仓库工作区与主仓库 .git/refs/remotes/origin/main 必须完全未变动
        self.assertEqual(_git(self.local, "rev-parse", "HEAD"), before_head)
        self.assertEqual(_git(self.local, "rev-parse", "refs/remotes/origin/main"), before_origin_main)
        self.assertEqual((self.local / "app.py").read_text(encoding="utf-8"), "print('v1')\n")

        # 准确检测跨 3 版本与中间版本依赖改动
        self.assertTrue(status["has_update"])
        self.assertEqual(status["behind"], 3)
        self.assertEqual(status["ahead"], 0)
        self.assertEqual(status["target_version"], "v26.1229.00004")
        self.assertEqual(status["remote_short_sha"], latest_sha[:7])
        self.assertTrue(status["deps_changed"])
        self.assertEqual(status["changed_dep_files"], ["requirements.txt"])
        self.assertTrue(status["can_apply"])

        versions = [item["version"] for item in status["changelog"]["entries"]]
        self.assertEqual(versions, ["v26.1229.00004", "v26.1226.00003", "v26.1223.00002"])

        # 切换语言后无需重新联网即可从 cache 裸仓重渲染对应语言日志
        en_status = asyncio.run(updater.get_status(locale="en-US"))
        self.assertEqual(en_status["changelog"]["effective_locale"], "en-US")
        self.assertIn("Release 4 latest", en_status["changelog"]["entries"][0]["html"])

    def test_off_mode_suppresses_passive_prompts_but_allows_manual_check(self) -> None:
        self._init_repos()
        self._publish_remote({"VERSION": "26.1230.00005", "app.py": "print('v5')\n"}, "chore: 发布新版本")

        first = asyncio.run(updater.check_updates(force=True, locale="zh-CN"))
        self.assertTrue(first["has_update"])

        updater.set_update_check_interval("off")
        passive = asyncio.run(updater.get_status(locale="zh-CN"))
        self.assertTrue(passive["suppressed"])
        self.assertFalse(passive["has_update"])
        self.assertEqual(passive["changelog"]["entries"], [])

        manual = asyncio.run(updater.check_updates(force=True, locale="zh-CN"))
        self.assertFalse(manual["suppressed"])
        self.assertTrue(manual["has_update"])
        self.assertTrue(manual["can_apply"])

        # 打开弹窗时带 manual_override=True 刷新状态，不可清空更新状态或按钮
        revealed = asyncio.run(updater.get_status(locale="zh-CN", manual_override=True, preflight=True))
        self.assertFalse(revealed["suppressed"])
        self.assertTrue(revealed["has_update"])
        self.assertTrue(revealed["can_apply"])

    def test_protected_user_file_allowed_while_source_edit_blocks_apply(self) -> None:
        self._init_repos()
        self._publish_remote({"VERSION": "26.1230.00005", "app.py": "print('v5')\n"}, "chore: 发布新版本")

        # 修改受保护用户配置目录中的文件不应阻断更新
        _write(self.local, "config/sample_prompts.txt", "my custom prompt\n")
        status_ok = asyncio.run(updater.check_updates(force=True, locale="zh-CN"))
        self.assertEqual(status_ok["dirty_files"], [])
        self.assertTrue(status_ok["can_apply"])

        # 修改源码文件必须阻断自动合并
        _write(self.local, "app.py", "print('local edit')\n")
        status_blocked = asyncio.run(updater.get_status(locale="zh-CN", preflight=True))
        self.assertEqual(status_blocked["dirty_files"], ["app.py"])
        self.assertFalse(status_blocked["can_apply"])
        self.assertEqual(status_blocked["apply_block_reason"], "dirty_worktree")

    def test_diverged_branch_and_unmanaged_launcher_block_apply(self) -> None:
        self._init_repos()
        self._publish_remote({"VERSION": "26.1230.00005", "app.py": "print('remote')\n"}, "chore: 远端提交")
        _write(self.local, "local_only.txt", "local commit\n")
        _git(self.local, "add", "local_only.txt")
        _git(self.local, "commit", "-m", "feat: 本地提交")

        diverged = asyncio.run(updater.check_updates(force=True, locale="zh-CN"))
        self.assertTrue(diverged["diverged"])
        self.assertEqual(diverged["ahead"], 1)
        self.assertEqual(diverged["behind"], 1)
        self.assertFalse(diverged["can_apply"])
        self.assertEqual(diverged["apply_block_reason"], "branch_diverged")

        # 非启动器托管时禁止一键更新
        _git(self.local, "reset", "--hard", "HEAD~1")
        with mock.patch.dict(os.environ, {"ANIMA_MANAGED_LAUNCHER": "0"}):
            unmanaged = asyncio.run(updater.check_updates(force=True, locale="zh-CN"))
            self.assertFalse(unmanaged["managed_launcher"])
            self.assertFalse(unmanaged["can_apply"])
            self.assertEqual(unmanaged["apply_block_reason"], "not_managed_launcher")

    def test_remote_listen_without_auth_blocked_while_loopback_or_auth_allowed(self) -> None:
        remote_req = SimpleNamespace(client=SimpleNamespace(host="192.168.1.88"), headers={})
        local_req = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers={})
        forwarded_req = SimpleNamespace(
            client=SimpleNamespace(host="127.0.0.1"),
            headers={"x-forwarded-for": "203.0.113.10"},
        )
        spoofed_xff_req = SimpleNamespace(
            client=SimpleNamespace(host="::1"),
            headers={"x-forwarded-for": "127.0.0.1, 203.0.113.10"},
        )

        with mock.patch.dict(os.environ, {"ANIMA_HOST": "0.0.0.0"}, clear=False):
            os.environ.pop("ANIMA_AUTH_DIGEST", None)
            self.assertEqual(updater.can_trigger_update_from_request(remote_req), (False, "remote_auth_required"))
            self.assertEqual(updater.can_trigger_update_from_request(forwarded_req), (False, "remote_auth_required"))
            self.assertEqual(updater.can_trigger_update_from_request(spoofed_xff_req), (False, "remote_auth_required"))
            self.assertEqual(updater.can_trigger_update_from_request(local_req), (True, None))

        # 即便默认监听 127.0.0.1，经本机反代转发的非回环访客也必须被拦截
        with mock.patch.dict(os.environ, {"ANIMA_HOST": "127.0.0.1"}, clear=False):
            os.environ.pop("ANIMA_AUTH_DIGEST", None)
            self.assertEqual(updater.can_trigger_update_from_request(remote_req), (False, "remote_auth_required"))
            self.assertEqual(updater.can_trigger_update_from_request(forwarded_req), (False, "remote_auth_required"))
            self.assertEqual(updater.can_trigger_update_from_request(spoofed_xff_req), (False, "remote_auth_required"))
            self.assertEqual(updater.can_trigger_update_from_request(local_req), (True, None))

        with mock.patch.dict(os.environ, {"ANIMA_HOST": "0.0.0.0", "ANIMA_AUTH_DIGEST": "abc"}, clear=False):
            self.assertEqual(updater.can_trigger_update_from_request(remote_req), (True, None))

    def test_dev_or_missing_server_blocks_without_touching_disk(self) -> None:
        self._init_repos()
        self._publish_remote({"VERSION": "26.1231.00009", "requirements.txt": "fastapi==0.116.0\n"}, "chore: 新版本")
        fast_cache = self.cache_dir / "startup_env_ok.json"
        fast_cache.write_text('{"ok": true}', encoding="utf-8")

        updater.register_uvicorn_server(None)
        status = asyncio.run(updater.check_updates(force=True, locale="zh-CN"))
        self.assertFalse(status["can_apply"])
        self.assertEqual(status["apply_block_reason"], "not_managed_launcher")

        ok, data, _ = asyncio.run(updater.apply_update(locale="zh-CN"))
        self.assertFalse(ok)
        self.assertEqual(data["reason"], "not_managed_launcher")
        self.assertTrue(fast_cache.exists())
        self.assertFalse((self.cache_dir / "updater" / "pending-restart.json").exists())

    def test_zip_cache_invalidates_on_version_change_and_304_recomputes(self) -> None:
        self.local.mkdir(parents=True, exist_ok=True)
        _write(self.local, "VERSION", "26.1220.00001")

        fake_body = json.dumps({
            "tag_name": "v26.1231.00009",
            "html_url": "https://github.com/amenorira/lora-scripts-anima/releases/tag/v26.1231.00009",
            "published_at": "2026-12-31T00:00:00Z",
        }).encode("utf-8")

        class _FakeResp:
            headers = {"ETag": '"etag-v1"'}
            def read(self): return fake_body
            def __enter__(self): return self
            def __exit__(self, *a): return False

        with mock.patch("urllib.request.urlopen", return_value=_FakeResp()):
            st1 = asyncio.run(updater.check_updates(force=True, locale="zh-CN"))
        self.assertTrue(st1["has_update"])
        self.assertEqual(st1["mode"], "zip")

        # 升级本地 VERSION 后，旧缓存自动作废且 304 重算为无更新
        _write(self.local, "VERSION", "26.1231.00009")
        st_cached = asyncio.run(updater.get_status(locale="zh-CN"))
        self.assertFalse(st_cached["has_update"])

        import urllib.error
        err_304 = urllib.error.HTTPError(updater.GITHUB_LATEST_RELEASE_API, 304, "Not Modified", {}, None)
        with mock.patch("urllib.request.urlopen", side_effect=err_304):
            st_304 = asyncio.run(updater.check_updates(force=True, locale="zh-CN"))
        self.assertFalse(st_304["has_update"])

    def test_apply_update_schedules_exit_25_and_clears_fast_env_cache_on_dep_change(self) -> None:
        self._init_repos()
        self._publish_remote(
            {"VERSION": "26.1231.00009", "requirements.txt": "fastapi==0.116.0\n"},
            "chore: 更新依赖并发布",
        )
        fast_cache = self.cache_dir / "startup_env_ok.json"
        fast_cache.write_text('{"ok": true}', encoding="utf-8")

        fake_server = SimpleNamespace(should_exit=False)
        updater.register_uvicorn_server(fake_server)

        async def _run():
            ok, data, msg = await updater.apply_update(locale="zh-CN")
            self.assertTrue(ok, msg)
            self.assertEqual(data["exit_code"], updater.UPDATE_RESTART_EXIT_CODE)
            self.assertTrue(data["deps_changed"])
            await asyncio.sleep(0.35)
            return data

        asyncio.run(_run())
        self.assertTrue(fake_server.should_exit)
        self.assertEqual(updater.consume_requested_exit_code(), updater.UPDATE_RESTART_EXIT_CODE)
        self.assertFalse(fast_cache.exists())
        pending_file = self.cache_dir / "updater" / "pending-restart.json"
        self.assertTrue(pending_file.is_file())
        handoff = json.loads(pending_file.read_text(encoding="utf-8"))
        self.assertEqual(handoff["to_version"], "v26.1231.00009")

    def test_ui_state_syncs_update_check_interval(self) -> None:
        ui_state.patch_ui_state(
            {"anima-ui-settings": json.dumps({"updateCheckInterval": "weekly"})}
        )
        self.assertEqual(updater.get_update_check_interval(), "weekly")
        ui_state.patch_ui_state(
            {"anima-ui-settings": json.dumps({"updateCheckInterval": "invalid-value"})}
        )
        self.assertEqual(updater.get_update_check_interval(), "6h")


if __name__ == "__main__":
    unittest.main()
