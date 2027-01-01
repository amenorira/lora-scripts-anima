"""Tests for unified isolated pip/uv runner with speed-probed mirror failover."""
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import network_mirror as nm
from tools import pip_runner as pr
from tools import runtime_profiles as rp

_MIB = 1024 * 1024


def _cand(url, mbps, *, official=False):
    return nm.IndexCandidate(url, mbps * _MIB, is_official=official, reachable=True)


class PipRunnerTests(unittest.TestCase):
    def setUp(self):
        self._env_backup = os.environ.copy()
        for key in (
            "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_CONFIG_FILE", "PIP_NO_INDEX",
            "UV_INDEX_URL", "UV_CONFIG_FILE", "ANIMA_NO_UV", "ANIMA_NONINTERACTIVE",
            "ANIMA_PIP_CACHE_FILE", "ANIMA_PIP_TMP_ROOT", "ANIMA_PIP_KEEP_SESSION_TMP",
        ):
            os.environ.pop(key, None)
        pr._PIP_RAW_SUPPORT_CACHE.clear()
        nm.invalidate_pip_mirror_cache()

    def tearDown(self):
        pr._PIP_RAW_SUPPORT_CACHE.clear()
        nm.invalidate_pip_mirror_cache()
        os.environ.clear()
        os.environ.update(self._env_backup)

    def test_pypi_install_probes_once_caches_and_bounds_failover_to_three_sources(self):
        cands = [
            _cand(nm.PYPI_MIRRORS[0], 17.5),
            _cand(nm.PYPI_OFFICIAL, 14.0, official=True),
            _cand(nm.PYPI_MIRRORS[1], 10.0),
            _cand(nm.PYPI_MIRRORS[2], 8.0),
        ]
        probe_side_effect = lambda u, *, is_official, timeout=2.5: next(
            (c for c in cands if c.url == u), nm.IndexCandidate(u, 0.0, is_official=is_official, reachable=False)
        )

        # First successful install probes once and caches; second call reuses cache silently.
        logs_ok: list[str] = []
        with patch.object(pr, "uv_executable", return_value=None), \
             patch.object(nm, "_probe_pypi_index", side_effect=probe_side_effect), \
             patch.object(pr, "_exec_command", return_value=(0, "")):
            self.assertEqual(pr.run_pip_install(["install", "first-pkg"], emit=logs_ok.append), 0)
        self.assertTrue(any("Selecting PyPI source" in line for line in logs_ok))
        self.assertTrue(any("17.5 MB/s" in line for line in logs_ok))

        logs_cached: list[str] = []
        with patch.object(pr, "uv_executable", return_value=None), \
             patch.object(nm, "_probe_pypi_index", side_effect=AssertionError("should reuse cache")), \
             patch.object(pr, "_exec_command", return_value=(0, "")):
            self.assertEqual(pr.run_pip_install(["install", "second-pkg"], emit=logs_cached.append), 0)
        self.assertEqual(logs_cached, [])

        # All-source failure bounds retries to 3, emits a single combined error line for Web UI, and invalidates cache.
        logs_fail: list[str] = []
        tried_indexes: list[str] = []

        def fake_exec(cmd, *, env, emit=None, **_kw):
            tried_indexes.append(env.get("PIP_INDEX_URL", ""))
            return 1, "ReadTimeoutError: HTTPSConnectionPool timed out"

        with patch.object(pr, "uv_executable", return_value=None), \
             patch.object(pr, "_exec_command", side_effect=fake_exec):
            rc = pr.run_pip_install(["install", "demo-pkg"], emit=logs_fail.append)

        self.assertEqual(rc, 1)
        self.assertEqual(tried_indexes, [nm.PYPI_MIRRORS[0], nm.PYPI_OFFICIAL, nm.PYPI_MIRRORS[1]])
        self.assertTrue(any("-> pypi.org  (2/3)" in line for line in logs_fail))
        err_lines = [line for line in logs_fail if "after trying 3 source(s)" in line]
        self.assertEqual(len(err_lines), 1)
        self.assertIn("已尝试 3 个下载源均安装失败", err_lines[0])
        self.assertIsNone(nm.get_cached_pypi_sources())

    def test_offline_all_unreachable_fails_fast_without_running_pip(self):
        logs: list[str] = []
        with patch.object(pr, "uv_executable", return_value=None), \
             patch.object(pr, "resolve_pypi_sources", return_value=[]), \
             patch.object(pr, "_exec_command") as exec_mock:
            rc = pr.run_pip_install(["install", "demo-pkg"], interactive=False, emit=logs.append)
        self.assertEqual(rc, 1)
        exec_mock.assert_not_called()
        self.assertTrue(any("All PyPI sources are unreachable" in line for line in logs))

    def test_local_disk_or_permission_error_stops_immediately_without_failover(self):
        cands = [_cand(nm.PYPI_MIRRORS[0], 15.0), _cand(nm.PYPI_OFFICIAL, 12.0, official=True)]
        logs: list[str] = []
        with patch.object(pr, "uv_executable", return_value=None), \
             patch.object(pr, "resolve_pypi_sources", return_value=cands), \
             patch.object(pr, "_exec_command", return_value=(1, "OSError: [Errno 28] No space left on device")) as exec_mock:
            rc = pr.run_pip_install(["install", "demo-pkg"], interactive=True, emit=logs.append)
        self.assertEqual(rc, 1)
        exec_mock.assert_called_once()
        self.assertTrue(any("local disk full or permission denied" in line for line in logs))

    def test_interactive_reprobe_clears_cache_and_retries_in_place(self):
        logs: list[str] = []
        probe_calls = [0]

        def fake_resolve(*, force_refresh=False):
            probe_calls[0] += 1
            if probe_calls[0] == 1:
                return []
            return [_cand(nm.PYPI_OFFICIAL, 20.0, official=True)]

        with patch.object(pr, "uv_executable", return_value=None), \
             patch.object(pr, "get_cached_pypi_sources", return_value=None), \
             patch.object(pr, "resolve_pypi_sources", side_effect=fake_resolve), \
             patch.object(pr, "_can_prompt_interactive", return_value=True), \
             patch.object(pr, "_prompt_reprobe_retry", return_value=True) as prompt_mock, \
             patch.object(pr, "invalidate_pip_mirror_cache") as inv_mock, \
             patch.object(pr, "_exec_command", return_value=(0, "")) as exec_mock:
            rc = pr.run_pip_install(["install", "demo-pkg"], interactive=True, emit=logs.append)
        self.assertEqual(rc, 0)
        prompt_mock.assert_called_once()
        inv_mock.assert_called_once()
        exec_mock.assert_called_once()

    def test_pytorch_cuda_rocm_and_xformers_modes_route_and_failover(self):
        pypi_cands = [_cand(nm.PYPI_MIRRORS[0], 16.0), _cand(nm.PYPI_OFFICIAL, 12.0, official=True)]
        pt_cands = [
            _cand("https://mirrors.nju.edu.cn/pytorch/whl/cu130", 12.0),
            _cand("https://download.pytorch.org/whl/cu130", 10.0, official=True),
        ]
        seen: list[tuple[str | None, str | None]] = []

        def fake_exec(cmd, *, env, emit=None, **_kw):
            seen.append((env.get("PIP_INDEX_URL"), env.get("PIP_EXTRA_INDEX_URL")))
            return (0 if len(seen) == 2 else 1), "timed out"

        with patch.object(pr, "uv_executable", return_value=None), \
             patch.object(pr, "get_cached_pypi_sources", return_value=pypi_cands), \
             patch.object(pr, "get_cached_pytorch_sources", return_value=pt_cands), \
             patch.object(pr, "_exec_command", side_effect=fake_exec):
            rc = pr.run_pip_install(
                ["install", "--upgrade", "torch==2.12.1+cu130", "--extra-index-url", "https://download.pytorch.org/whl/cu130"],
                pytorch_required=(("torch", "2.12.1+cu130"),),
            )
        self.assertEqual(rc, 0)
        self.assertEqual(seen, [
            (nm.PYPI_MIRRORS[0], "https://mirrors.nju.edu.cn/pytorch/whl/cu130"),
            (nm.PYPI_MIRRORS[0], "https://download.pytorch.org/whl/cu130"),
        ])

        # xformers index-only mode switches only PyTorch index without probing PyPI.
        seen.clear()
        with patch.object(pr, "uv_executable", return_value=None), \
             patch.object(pr, "resolve_pypi_sources", side_effect=AssertionError("should not probe PyPI")), \
             patch.object(pr, "get_cached_pytorch_sources", return_value=pt_cands), \
             patch.object(pr, "_exec_command", side_effect=fake_exec):
            rc_xf = pr.run_pip_install(
                ["install", "--no-deps", "xformers==0.0.35", "--index-url", "https://download.pytorch.org/whl/cu130"],
                pytorch_required=(("xformers", "0.0.35"),),
            )
        self.assertEqual(rc_xf, 0)
        self.assertEqual(seen, [
            ("https://mirrors.nju.edu.cn/pytorch/whl/cu130", None),
            ("https://download.pytorch.org/whl/cu130", None),
        ])

    def test_uv_command_uses_no_config_and_falls_back_to_pip(self):
        cmd = pr.build_uv_pip_command(
            "uv",
            ("install", "--progress-bar", "on", "--upgrade-strategy", "only-if-needed", "--no-cache-dir", "demo"),
            python_executable="/py",
            index_url="https://pypi.org/simple",
            extra_index_url="https://download.pytorch.org/whl/cu130",
        )
        self.assertIn("--no-config", cmd)
        self.assertIn("--no-cache", cmd)
        self.assertNotIn("--progress-bar", cmd)
        self.assertNotIn("--upgrade-strategy", cmd)
        self.assertIn("--index-strategy", cmd)
        self.assertIn("unsafe-best-match", cmd)

        # Non-network uv error falls back to pip on the same index immediately.
        cands = [_cand(nm.PYPI_OFFICIAL, 20.0, official=True)]
        seen_cmds: list[list[str]] = []

        def fake_exec(command, *, env, emit=None, **_kw):
            seen_cmds.append(list(command))
            return (1, "error: unrecognized argument") if command[0] == "uv" else (0, "")

        with patch.object(pr, "uv_executable", return_value="uv"), \
             patch.object(pr, "get_cached_pypi_sources", return_value=cands), \
             patch.object(pr, "_exec_command", side_effect=fake_exec):
            rc = pr.run_pip_install(["install", "demo-pkg"])
        self.assertEqual(rc, 0)
        self.assertEqual(seen_cmds[0][0], "uv")
        self.assertIn("--link-mode", seen_cmds[0])
        self.assertEqual(seen_cmds[1][1:3], ["-m", "pip"])
        self.assertIn("--progress-bar", seen_cmds[1])

        # Single-source uv network error still falls back to pip.
        seen_cmds.clear()

        def fake_uv_net_err(command, *, env, emit=None, **_kw):
            seen_cmds.append(list(command))
            return (1, "failed to fetch: tls handshake timeout") if command[0] == "uv" else (0, "")

        with patch.object(pr, "uv_executable", return_value="uv"), \
             patch.object(pr, "get_cached_pypi_sources", return_value=cands), \
             patch.object(pr, "_exec_command", side_effect=fake_uv_net_err):
            rc_single = pr.run_pip_install(["install", "demo-pkg"])
        self.assertEqual(rc_single, 0)
        self.assertEqual(seen_cmds[0][0], "uv")
        self.assertEqual(seen_cmds[1][1:3], ["-m", "pip"])

    def test_uv_uses_live_tty_passthrough_only_in_interactive_terminal(self):
        cands = [_cand(nm.PYPI_OFFICIAL, 20.0, official=True)]
        seen_calls: list[tuple[str, bool]] = []

        def fake_exec(command, *, env, emit=None, passthrough_tty=False, **_kw):
            seen_calls.append((command[0], passthrough_tty))
            return (1, "") if command[0] == "uv" else (0, "")

        with patch.object(pr, "uv_executable", return_value="uv"), \
             patch.object(pr, "get_cached_pypi_sources", return_value=cands), \
             patch.object(pr, "_exec_command", side_effect=fake_exec):
            self.assertEqual(pr.run_pip_install(["install", "demo-pkg"]), 0)
        self.assertEqual(seen_calls, [("uv", True), (pr.sys.executable, False)])

        # With emit callback (e.g. Web UI), uv must not bypass output capture.
        seen_calls.clear()
        with patch.object(pr, "uv_executable", return_value="uv"), \
             patch.object(pr, "get_cached_pypi_sources", return_value=cands), \
             patch.object(pr, "_exec_command", side_effect=fake_exec):
            self.assertEqual(pr.run_pip_install(["install", "demo-pkg"], emit=lambda _m: None), 0)
        self.assertEqual(seen_calls, [("uv", False), (pr.sys.executable, False)])

        # _exec_command inherits TTY via subprocess.run when passthrough_tty=True in a real TTY.
        fake_res = pr.subprocess.CompletedProcess(["uv"], 0)
        with patch.object(pr, "_is_interactive_tty", return_value=True), \
             patch.object(pr, "_enable_windows_vt", return_value=True), \
             patch.object(pr.subprocess, "run", return_value=fake_res) as run_mock, \
             patch.object(pr.subprocess, "Popen") as popen_mock:
            code, tail = pr._exec_command(["uv", "pip", "install", "demo"], env={}, passthrough_tty=True)
        self.assertEqual((code, tail), (0, ""))
        run_mock.assert_called_once()
        popen_mock.assert_not_called()

        # Non-TTY falls back to Popen pipe capture even when passthrough_tty=True.
        class _FakeProc:
            stdout = io.BytesIO(b"Downloading demo\n")
            def __enter__(self): return self
            def __exit__(self, *_a): return False
            def wait(self, timeout=None): return 0

        with patch.object(pr, "_is_interactive_tty", return_value=False), \
             patch.object(pr.subprocess, "run") as run_mock, \
             patch.object(pr.subprocess, "Popen", return_value=_FakeProc()) as popen_mock:
            code, tail = pr._exec_command(["uv", "pip", "install", "demo"], env={}, passthrough_tty=True)
        self.assertEqual(code, 0)
        self.assertIn("Downloading demo", tail)
        run_mock.assert_not_called()
        popen_mock.assert_called_once()

    def test_no_index_runs_offline_in_isolated_env_without_probing(self):
        seen_envs: list[dict[str, str]] = []

        def fake_exec(command, *, env, emit=None, **_kw):
            seen_envs.append(dict(env))
            return 0, ""

        with patch.dict(os.environ, {"PIP_INDEX_URL": "http://mirrors.aliyun.com/pypi/simple"}, clear=False), \
             patch.object(pr, "resolve_pypi_sources", side_effect=AssertionError("must not probe")), \
             patch.object(pr, "_exec_command", side_effect=fake_exec):
            rc = pr.run_pip_install(["install", "--no-index", "--find-links", "/tmp", "demo"])
        self.assertEqual(rc, 0)
        self.assertEqual(seen_envs[0]["PIP_CONFIG_FILE"], os.devnull)
        self.assertNotIn("PIP_INDEX_URL", seen_envs[0])

    def test_progress_parser_counts_packages_extracts_speed_and_filters_bar_lines(self):
        parser = pr._PipProgressParser(source_host="mirrors.nju.edu.cn")
        # .metadata download must not increment download_count or emit progress updates.
        is_bar, ev_meta = parser.feed("  Downloading torch-2.12.1+cu130-cp312-cp312-win_amd64.whl.metadata (20 kB)")
        self.assertFalse(is_bar)
        self.assertIsNone(ev_meta)
        self.assertEqual(parser.download_count, 0)
        is_bar, ev_meta_prog = parser.feed("Progress 20000 of 20000")
        self.assertTrue(is_bar)
        self.assertIsNone(ev_meta_prog)

        is_bar, ev1 = parser.feed("Downloading torch-2.12.1+cu130-cp312-cp312-win_amd64.whl (2.6 GB)")
        self.assertFalse(is_bar)
        self.assertEqual(ev1["package"], "torch")
        self.assertEqual(ev1["download_index"], 1)

        is_bar, ev_raw = parser.feed("Progress 1300000000 of 2600000000")
        self.assertTrue(is_bar)
        self.assertEqual(ev_raw["stage"], "downloading")
        self.assertEqual(ev_raw["pct"], 50)
        self.assertEqual(ev_raw["downloaded"], 1300000000)
        self.assertEqual(ev_raw["total"], 2600000000)
        self.assertEqual(ev_raw["source"], "mirrors.nju.edu.cn")

        # Unknown total (Progress X of 0) displays single size rather than misleading X/X.
        is_bar, ev_unknown = parser.feed("Progress 1500000 of 0")
        self.assertTrue(is_bar)
        self.assertIsNone(ev_unknown["pct"])
        self.assertEqual(parser.size_label, "1.5 MB")

        is_bar, ev2 = parser.feed("   ━━━━━━━━━━━╺━━━━━━ 1.3/2.6 GB 38.2 MB/s eta 0:00:34")
        self.assertTrue(is_bar)
        self.assertEqual(ev2["stage"], "downloading")
        self.assertEqual(ev2["pct"], 50)
        self.assertIn("38.2 MB/s", parser.compact_status_line(12.0))

        is_bar, _ = parser.feed("Downloading opencv_python-4.10.0.84-cp37-abi3-win_amd64.whl (38.8 MB)")
        self.assertFalse(is_bar)
        self.assertIn("(#2) opencv-python", parser.compact_status_line(15.0))

        is_bar, ev3 = parser.feed("Installing collected packages: torch, torchvision, opencv-python")
        self.assertFalse(is_bar)
        self.assertEqual(ev3["stage"], "installing")
        self.assertEqual(ev3["package_count"], 3)
        self.assertEqual(ev3["total"], 0)
        self.assertIsNone(ev3["pct"])
        self.assertIn("Installing 3 packages", parser.compact_status_line(20.0))

        parser.feed("Successfully installed torch-2.12.1 torchvision-0.27.1 opencv-python-4.10.0.84")
        self.assertIn("torch-2.12.1", parser.compact_done_summary(30.0))

        self.assertEqual(
            pr._ensure_pip_progress_bar(["install", "--progress-bar", "on", "demo"], bar_mode="raw"),
            ["install", "--progress-bar", "raw", "demo"],
        )

    def test_old_pip_falls_back_from_raw_to_on_and_dual_pairing_includes_dual_official(self):
        # pip < 24.1 (e.g. Ubuntu 24.04 pip 24.0) must keep --progress-bar on instead of raw.
        seen_cmds: list[list[str]] = []
        cands = [_cand(nm.PYPI_OFFICIAL, 20.0, official=True)]
        with patch.object(pr, "uv_executable", return_value=None), \
             patch.object(pr, "get_cached_pypi_sources", return_value=cands), \
             patch.object(pr.importlib.metadata, "version", return_value="24.0"), \
             patch.object(pr, "_exec_command", side_effect=lambda cmd, **_kw: (seen_cmds.append(list(cmd)), (0, ""))[1]):
            self.assertEqual(pr.run_pip_install(["install", "demo"], emit=lambda _m: None), 0)
        self.assertIn("on", seen_cmds[0])
        self.assertNotIn("raw", seen_cmds[0])

        # Dual pairing must progress without stepping back to failed primary[0] and must cover dual official.
        pt = [
            _cand("https://mirrors.nju.edu.cn/pytorch/whl/cu130", 15.0),
            _cand("https://download.pytorch.org/whl/cu130", 12.0, official=True),
            _cand("https://mirror.sjtu.edu.cn/pytorch-wheels/cu130", 8.0),
        ]
        py = [
            _cand(nm.PYPI_MIRRORS[0], 18.0),
            _cand(nm.PYPI_OFFICIAL, 14.0, official=True),
            _cand(nm.PYPI_MIRRORS[1], 10.0),
        ]
        pairs = pr._pair_dual_candidates(pt, py, limit=3)
        self.assertEqual(
            [(a.url, b.url) for a, b in pairs],
            [
                ("https://mirrors.nju.edu.cn/pytorch/whl/cu130", nm.PYPI_MIRRORS[0]),
                ("https://download.pytorch.org/whl/cu130", nm.PYPI_MIRRORS[0]),
                ("https://download.pytorch.org/whl/cu130", nm.PYPI_OFFICIAL),
            ],
        )

        # Even when official ranks 3rd on both sides, 3rd attempt falls back to dual official.
        pt_slow_off = [pt[0], pt[2], pt[1]]
        py_slow_off = [py[0], py[2], py[1]]
        pairs_slow = pr._pair_dual_candidates(pt_slow_off, py_slow_off, limit=3)
        self.assertEqual(pairs_slow[2], (pt[1], py[1]))

    def test_tmp_cache_cleaned_on_success_retained_on_failure_or_session_mode(self):
        cands = [_cand(nm.PYPI_OFFICIAL, 25.0, official=True)]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp) / "pip_tmp"
            os.environ[nm.ENV_PIP_TMP_ROOT] = str(tmp_root)

            # Single install success clears tmp_root immediately.
            with patch.object(pr, "uv_executable", return_value=None), \
                 patch.object(pr, "get_cached_pypi_sources", return_value=cands), \
                 patch.object(pr, "_exec_command", return_value=(0, "")):
                self.assertEqual(pr.run_pip_install(["install", "demo"]), 0)
            self.assertFalse(tmp_root.exists())

            # Failure retains tmp_root for retry reuse.
            with patch.object(pr, "uv_executable", return_value=None), \
                 patch.object(pr, "get_cached_pypi_sources", return_value=cands), \
                 patch.object(pr, "_exec_command", return_value=(1, "timed out")):
                self.assertEqual(pr.run_pip_install(["install", "demo"]), 1)
            self.assertTrue(tmp_root.exists())

            # Session mode keeps tmp_root across steps until explicit cleanup.
            os.environ[nm.ENV_PIP_KEEP_SESSION_TMP] = "1"
            with patch.object(pr, "uv_executable", return_value=None), \
                 patch.object(pr, "get_cached_pypi_sources", return_value=cands), \
                 patch.object(pr, "_exec_command", return_value=(0, "")):
                self.assertEqual(pr.run_pip_install(["install", "demo"]), 0)
            self.assertTrue(tmp_root.exists())
            self.assertEqual(pr.main(["cleanup"]), 0)
            self.assertFalse(tmp_root.exists())

    def test_progress_events_and_structured_error_codes_emitted_for_web_ui(self):
        events: list[dict] = []
        with patch.object(pr, "uv_executable", return_value=None), \
             patch.object(pr, "get_cached_pypi_sources", return_value=None), \
             patch.object(pr, "resolve_pypi_sources", return_value=[]):
            rc = pr.run_pip_install(["install", "demo"], emit=lambda _m: None, on_progress=events.append)
        self.assertEqual(rc, 1)
        self.assertEqual(events[0]["stage"], "probing")
        self.assertEqual(events[-1]["stage"], "error")
        self.assertEqual(events[-1]["error_code"], "environmentInstallAllSourcesUnreachable")

    def test_install_plan_formats_vram_gb_and_warns_on_low_disk_space(self):
        host = {
            "gpus": [{"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": 24576}],
            "has_nvidia": True, "has_amd": False, "has_amd_discrete": False, "has_kfd": None,
        }
        with patch.object(rp, "_disk_free_info", return_value=(9.4, "D:")):
            text = rp.format_install_plan(host, rp.CUDA130_PROFILE, use_color=False)
        self.assertNotIn("====", text)
        self.assertIn("24 GB", text)
        self.assertIn("9.4 GB free", text)
        self.assertIn("recommended 15+ GB", text)
        self.assertIn("Install Plan / 安装清单", text)


if __name__ == "__main__":
    unittest.main()
