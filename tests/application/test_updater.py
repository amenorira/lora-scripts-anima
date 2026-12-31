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

    def test_check_failure_preserves_valid_cache_and_does_not_freeze_or_fake_up_to_date(self) -> None:
        self._init_repos()
        self._publish_remote(
            {
                "VERSION": "26.1231.00010",
                "CHANGELOG.md": (
                    "# Changelog\n\n"
                    "## v26.1231.00010 - 2026-12-31\n\n新版修复说明。\n\n"
                    "## v26.1220.00001 - 2026-12-20\n\n初始版本说明。\n"
                ),
            },
            "chore: 发布 v26.1231.00010 版本",
        )

        # 1. 无有效缓存时首次断网：_is_cache_fresh 必须返回 False（不冻结 6h 周期）
        with mock.patch.object(updater, "_check_git_remote", side_effect=RuntimeError("network unreachable")):
            first_fail = asyncio.run(updater.check_updates(force=True, locale="zh-CN"))
        self.assertFalse(first_fail["checked"])
        self.assertEqual(first_fail["check_error"], "network unreachable")
        raw_after_first = updater._read_json_file(updater._state_file())
        self.assertFalse(updater._is_cache_fresh(raw_after_first, "6h"))

        # 2. 联网成功拿到更新后再次断网：保留已有有效缓存（has_update/target_version/changelog），
        #    且 apply_update 必须返回 check_failed 而非伪装成 up_to_date，且 status.applying=False
        ok_status = asyncio.run(updater.check_updates(force=True, locale="zh-CN"))
        self.assertTrue(ok_status["has_update"])
        self.assertEqual(ok_status["target_version"], "v26.1231.00010")
        self.assertEqual(len(ok_status["changelog"]["entries"]), 1)

        with mock.patch.object(updater, "_check_git_remote", side_effect=RuntimeError("dns timeout")):
            ok, data, _ = asyncio.run(updater.apply_update(locale="zh-CN"))
        self.assertFalse(ok)
        self.assertEqual(data["reason"], "check_failed")
        st = data["status"]
        self.assertFalse(st["applying"])
        self.assertEqual(st["check_error"], "dns timeout")
        self.assertTrue(st["has_update"])
        self.assertEqual(st["target_version"], "v26.1231.00010")
        self.assertEqual(len(st["changelog"]["entries"]), 1)

    def test_is_cache_fresh_invalidates_after_commit_or_branch_change(self) -> None:
        self._init_repos()
        st = asyncio.run(updater.check_updates(force=True, locale="zh-CN"))
        self.assertTrue(st["checked"])
        cached = updater._read_json_file(updater._state_file())
        self.assertTrue(updater._is_cache_fresh(cached, "6h"))

        # 模拟更新重启后本地 HEAD 推进，缓存必须失效而非跳过首次检查
        _write(self.local, "app.py", "print('updated')\n")
        _git(self.local, "add", "app.py")
        _git(self.local, "commit", "-m", "feat: 本地推进提交")
        self.assertFalse(updater._is_cache_fresh(cached, "6h"))

    def test_apply_update_rechecks_blocking_tasks_after_preflight_toctou(self) -> None:
        self._init_repos()
        self._publish_remote({"VERSION": "26.1231.00011", "app.py": "print('v11')\n"}, "chore: 新版本")

        call_count = 0

        async def _flaky_blockers():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return []
            return [{"kind": "training", "id": "job-1", "title": "LoRA run"}]

        with mock.patch.object(updater, "collect_blocking_tasks", side_effect=_flaky_blockers):
            ok, data, _ = asyncio.run(updater.apply_update(locale="zh-CN"))

        self.assertFalse(ok)
        self.assertEqual(call_count, 2)
        self.assertEqual(data["reason"], "active_tasks")
        self.assertFalse(data["status"]["applying"])
        self.assertEqual(data["status"]["apply_block_reason"], "active_tasks")
        self.assertIsNone(updater.consume_requested_exit_code())
        self.assertFalse((self.cache_dir / "updater" / "pending-restart.json").exists())

    def test_shallow_clone_and_git_worktree_check_updates(self) -> None:
        self._init_repos()
        # 给 remote 先多造一个提交，再浅克隆 depth=1
        self._publish_remote({"VERSION": "26.1221.00002", "app.py": "print('v2')\n"}, "chore: v2")

        shallow_local = self.base / "shallow-local"
        _git(self.base, "clone", "--depth", "1", f"file://{self.remote.as_posix()}", str(shallow_local))
        self.assertTrue((shallow_local / ".git" / "shallow").is_file())

        latest_sha = self._publish_remote(
            {
                "VERSION": "26.1231.00012",
                "app.py": "print('v12')\n",
                "CHANGELOG.md": (
                    "# Changelog\n\n"
                    "## v26.1231.00012 - 2026-12-31\n\n浅克隆与工作树修复。\n\n"
                    "## v26.1220.00001 - 2026-12-20\n\n初始版本说明。\n"
                ),
            },
            "chore: 发布 v26.1231.00012 版本",
        )

        # 1. 浅克隆检测
        constants.REPO_ROOT = shallow_local
        shallow_status = asyncio.run(updater.check_updates(force=True, locale="zh-CN"))
        self.assertIsNone(shallow_status["check_error"])
        self.assertTrue(shallow_status["has_update"])
        self.assertEqual(shallow_status["behind"], 1)
        self.assertEqual(shallow_status["remote_short_sha"], latest_sha[:7])
        self.assertEqual(shallow_status["target_version"], "v26.1231.00012")

        # 2. git worktree 检测（HEAD 在 worktree gitdir，config/refs/objects 在 commondir）
        _git(self.local, "branch", "wt-branch")
        wt_dir = self.base / "wt-checkout"
        _git(self.local, "worktree", "add", str(wt_dir), "wt-branch")
        _git(wt_dir, "branch", "--set-upstream-to=origin/main", "wt-branch")
        # 构造远端同名分支供 worktree 追踪 origin/wt-branch
        _git(self.remote, "branch", "wt-branch", latest_sha)
        _git(self.local, "fetch", "origin", "wt-branch")
        _git(wt_dir, "branch", "--set-upstream-to=origin/wt-branch", "wt-branch")

        fast_meta = updater._read_git_fast_metadata(wt_dir)
        self.assertEqual(fast_meta["branch"], "wt-branch")
        self.assertEqual(fast_meta["upstream"], "origin/wt-branch")
        self.assertEqual(fast_meta["local_sha"], _git(wt_dir, "rev-parse", "HEAD"))
        self.assertTrue(updater._is_official_origin(fast_meta["origin_url"]))

        constants.REPO_ROOT = wt_dir
        wt_status = asyncio.run(updater.check_updates(force=True, locale="zh-CN"))
        self.assertIsNone(wt_status["check_error"])
        self.assertTrue(wt_status["has_update"])
        self.assertEqual(wt_status["behind"], 2)
        self.assertEqual(wt_status["remote_short_sha"], latest_sha[:7])

    def test_origin_normalization_variants_consistent(self) -> None:
        canonical = "github.com/amenorira/lora-scripts-anima"
        variants = [
            "https://github.com/amenorira/lora-scripts-anima.git",
            "https://github.com/amenorira/lora-scripts-anima",
            "https://github.com/amenorira/lora-scripts-anima/",
            "https://github.com/amenorira/lora-scripts-anima.git/",
            "http://github.com/amenorira/lora-scripts-anima.git",
            "https://token@github.com/amenorira/lora-scripts-anima.git",
            "git@github.com:amenorira/lora-scripts-anima.git",
            "git@github.com:/amenorira/lora-scripts-anima.git",
            "ssh://git@github.com/amenorira/lora-scripts-anima.git",
            "ssh://user@github.com/amenorira/lora-scripts-anima/",
            "HTTPS://GitHub.com/Amenorira/LoRA-Scripts-Anima.GIT",
        ]
        for url in variants:
            self.assertEqual(updater._normalize_repo_location(url), canonical, url)
        self.assertNotEqual(
            updater._normalize_repo_location("https://github.com/other/lora-scripts-anima.git"),
            canonical,
        )

    def test_git_unavailable_cache_is_fresh_without_polling_loop(self) -> None:
        self._init_repos()
        with mock.patch("backend.core.updater.shutil.which", return_value=None):
            local_info, record = updater._run_check_sync(force=False, locale="zh-CN")
        self.assertEqual(record["error"], "git_unavailable")
        self.assertIsNotNone(record["checked_at"])
        self.assertTrue(updater._is_cache_fresh(record, "startup", local_info=local_info))
        self.assertTrue(updater._is_cache_fresh(record, "6h", local_info=local_info))

    def test_background_retry_exponential_backoff_and_startup_cap(self) -> None:
        self._init_repos()
        updater.set_update_check_interval("6h")
        sched = updater.BackgroundUpdateScheduler()

        # 1. 验证退避序列：15m -> 30m -> 60m -> ... -> 6h 上限
        self.assertEqual(updater._error_retry_cooldown_seconds(1), 15 * 60.0)
        self.assertEqual(updater._error_retry_cooldown_seconds(2), 30 * 60.0)
        self.assertEqual(updater._error_retry_cooldown_seconds(3), 60 * 60.0)
        self.assertEqual(updater._error_retry_cooldown_seconds(10), 6 * 3600.0)

        now = 1_700_000_000.0
        with mock.patch.object(updater, "_check_git_remote", side_effect=RuntimeError("offline")) as check_mock, \
             mock.patch("backend.core.updater.time.time", side_effect=lambda: now):
            # 首次后台检查失败：consecutive_errors=1，冷却 15 分钟
            self.assertTrue(asyncio.run(sched._run_cycle()))
            self.assertEqual(check_mock.call_count, 1)
            raw = updater._read_json_file(updater._state_file())
            self.assertEqual(raw["consecutive_errors"], 1)
            self.assertFalse(updater._is_cache_fresh(raw, "6h"))

            # 10 分钟后仍在 15m 冷却期内：后台跳过，不发起网络调用
            now += 10 * 60.0
            self.assertFalse(asyncio.run(sched._run_cycle()))
            self.assertEqual(check_mock.call_count, 1)

            # 满 15 分钟后允许重试 -> 第 2 次失败，consecutive_errors=2，冷却升至 30m
            now += 5 * 60.0 + 1.0
            self.assertTrue(asyncio.run(sched._run_cycle()))
            self.assertEqual(check_mock.call_count, 2)
            raw = updater._read_json_file(updater._state_file())
            self.assertEqual(raw["consecutive_errors"], 2)

            # 20 分钟后仍在 30m 冷却期内 -> 跳过；但手动强制检查始终立即穿透冷却
            now += 20 * 60.0
            self.assertFalse(asyncio.run(sched._run_cycle()))
            self.assertEqual(check_mock.call_count, 2)
            asyncio.run(updater.check_updates(force=True, locale="zh-CN"))
            self.assertEqual(check_mock.call_count, 3)

            # 本地 HEAD 推进后旧失败记录立即失效，后台不等待冷却直接重检
            _write(self.local, "app.py", "print('advance')\n")
            _git(self.local, "add", "app.py")
            _git(self.local, "commit", "-m", "chore: 本地推进")
            self.assertTrue(asyncio.run(sched._run_cycle()))
            self.assertEqual(check_mock.call_count, 4)
            self.assertEqual(updater._read_json_file(updater._state_file())["consecutive_errors"], 1)

        # 2. 联网恢复后连续失败计数清零
        ok_status = asyncio.run(updater.check_updates(force=True, locale="zh-CN"))
        self.assertIsNone(ok_status["check_error"])
        raw_ok = updater._read_json_file(updater._state_file())
        self.assertNotIn("consecutive_errors", raw_ok)
        self.assertNotIn("last_error_at", raw_ok)

        # 3. startup 模式本轮进程内首检失败后，15m 后最多自动重试 1 次，仍失败则不再自动轮询
        updater.set_update_check_interval("startup")
        updater._startup_checked_once = False
        startup_sched = updater.BackgroundUpdateScheduler()
        _write(self.local, "app.py", "print('startup-cap')\n")
        _git(self.local, "add", "app.py")
        _git(self.local, "commit", "-m", "chore: startup 退避测试")
        with mock.patch.object(updater, "_check_git_remote", side_effect=RuntimeError("offline")) as check_mock, \
             mock.patch("backend.core.updater.time.time", side_effect=lambda: now):
            # 第 1 次启动自动检查失败
            self.assertTrue(asyncio.run(startup_sched._run_cycle()))
            self.assertEqual(check_mock.call_count, 1)
            # 10 分钟后跳过
            now += 10 * 60.0
            self.assertFalse(asyncio.run(startup_sched._run_cycle()))
            self.assertEqual(check_mock.call_count, 1)
            # 满 15 分钟后执行唯一 1 次自动重试并再次失败
            now += 5 * 60.0 + 1.0
            self.assertTrue(asyncio.run(startup_sched._run_cycle()))
            self.assertEqual(check_mock.call_count, 2)
            # 即使再过 24 小时，本轮 startup 模式也不再无限自动轮询
            now += 24 * 3600.0
            self.assertFalse(asyncio.run(startup_sched._run_cycle()))
            self.assertEqual(check_mock.call_count, 2)


if __name__ == "__main__":
    unittest.main()
