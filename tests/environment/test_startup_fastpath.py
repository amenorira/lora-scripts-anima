"""Tests for startup fastpath cache, banner metadata, sitecustomize laziness, and GUI/launcher fallback."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import DEFAULT, patch

from backend import gui, launch_utils
from tools import network_mirror as nm, runtime_profiles as rp, startup_fastpath as sf


class StartupFastpathTests(unittest.TestCase):
    def test_parse_startup_started_at_precedence_and_midnight_rollover(self):
        with patch.dict(os.environ, {"ANIMA_STARTUP_STARTED_AT": "1700000123.45", "ANIMA_STARTUP_CMD_TIME": " 9:05:01.20"}, clear=False):
            self.assertAlmostEqual(sf.parse_startup_started_at(), 1700000123.45, places=2)

        fixed_local = time.mktime((2026, 12, 25, 12, 5, 10, 4, 359, -1))
        for raw_time, expected_offset in (("12:05:08.50", 1.5), (" 9:05:01.25", 10808.75), ("12:05:09,25", 0.75)):
            with self.subTest(raw_time=raw_time), \
                 patch.dict(os.environ, {"ANIMA_STARTUP_CMD_TIME": raw_time}, clear=False), \
                 patch.object(sf.time, "time", return_value=fixed_local):
                os.environ.pop("ANIMA_STARTUP_STARTED_AT", None)
                self.assertAlmostEqual(fixed_local - sf.parse_startup_started_at(), expected_offset, delta=0.05)

        after_midnight = time.mktime((2026, 12, 26, 0, 0, 1, 5, 360, -1))
        with patch.dict(os.environ, {"ANIMA_STARTUP_CMD_TIME": "23:59:59.50"}, clear=False), \
             patch.object(sf.time, "time", return_value=after_midnight):
            os.environ.pop("ANIMA_STARTUP_STARTED_AT", None)
            self.assertAlmostEqual(after_midnight - sf.parse_startup_started_at(), 1.5, delta=0.05)

    def test_fingerprint_roundtrip_and_invalidation_triggers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            (root / "tools").mkdir(parents=True)
            (root / "backend" / "training" / "execution").mkdir(parents=True)
            (root / "requirements.txt").write_text("fastapi==0.115.0\n", encoding="utf-8")
            (root / "tools" / "runtime_profiles.py").write_text("# profiles\n", encoding="utf-8")
            (root / "tools" / "ensure_runtime.py").write_text("# ensure\n", encoding="utf-8")
            (root / "backend" / "launch_utils.py").write_text("# launch\n", encoding="utf-8")
            venv_root = Path(tmp) / "venv"
            venv_root.mkdir()
            nv_gpu = [{"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "vram_mb": 24576, "is_integrated": False}]

            with patch.dict(os.environ, {}, clear=False), \
                 patch.object(sf, "_current_venv_root", return_value=venv_root), \
                 patch.object(rp, "probe_fast_host_gpus", return_value=nv_gpu):
                for key in (
                    "ANIMA_SKIP_FAST_STARTUP", "ANIMA_GPU_BACKEND", "ONNXRUNTIME_VERSION",
                    "ANIMA_SKIP_RUNTIME_SYNC", "ANIMA_SKIP_PREPARE_ONNXRUNTIME", "ANIMA_USE_SYSTEM_PYTHON",
                ):
                    os.environ.pop(key, None)

                # Missing .anima_runtime_profile.json must refuse to record/validate.
                sf.record_fast_env_valid(root)
                self.assertFalse(sf.is_fast_env_valid(root))

                marker = venv_root / rp.VENV_PROFILE_MARKER
                marker.write_text('{"backend": "cuda"}\n', encoding="utf-8")
                sf.record_fast_env_valid(root)
                self.assertTrue(sf.is_fast_env_valid(root))

                # Read-only bypass: ANIMA_SKIP_FAST_STARTUP blocks reads but still allows refreshing cache.
                with patch.dict(os.environ, {"ANIMA_SKIP_FAST_STARTUP": "1"}):
                    self.assertFalse(sf.is_fast_env_valid(root))
                    self.assertTrue(sf.is_fast_env_eligible(for_write=True))
                    sf.invalidate_fast_env_cache(root)
                    sf.record_fast_env_valid(root)
                self.assertTrue(sf.is_fast_env_valid(root))

                # Write-only guard: ANIMA_SKIP_PREPARE_ONNXRUNTIME keeps valid cached reads, blocks new writes.
                with patch.dict(os.environ, {"ANIMA_SKIP_PREPARE_ONNXRUNTIME": "1"}):
                    self.assertTrue(sf.is_fast_env_valid(root))
                    self.assertFalse(sf.is_fast_env_eligible(for_write=True))
                    sf.invalidate_fast_env_cache(root)
                    sf.record_fast_env_valid(root)
                self.assertFalse(sf.is_fast_env_valid(root))
                sf.record_fast_env_valid(root)
                self.assertTrue(sf.is_fast_env_valid(root))

                # Overrides that alter runtime semantics must block BOTH read and write.
                for env_override in (
                    {"ANIMA_GPU_BACKEND": "rocm"},
                    {"ONNXRUNTIME_VERSION": "1.20.1"},
                    {"ANIMA_SKIP_RUNTIME_SYNC": "1"},
                    {"ANIMA_USE_SYSTEM_PYTHON": "1"},
                ):
                    with self.subTest(env_override=env_override), patch.dict(os.environ, env_override):
                        self.assertFalse(sf.is_fast_env_valid(root))
                        sf.invalidate_fast_env_cache(root)
                        sf.record_fast_env_valid(root)
                    self.assertFalse(sf.is_fast_env_valid(root))
                    sf.record_fast_env_valid(root)
                    self.assertTrue(sf.is_fast_env_valid(root))

                for mutated_path, content in (
                    (root / "requirements.txt", "fastapi==0.116.0\nuvicorn\n"),
                    (root / "tools" / "runtime_profiles.py", "# profiles v2\n"),
                    (root / "tools" / "ensure_runtime.py", "# ensure v2\n"),
                    (root / "backend" / "launch_utils.py", "# launch v2\n"),
                    (marker, '{"backend": "rocm"}\n'),
                ):
                    mutated_path.write_text(content, encoding="utf-8")
                    self.assertFalse(sf.is_fast_env_valid(root))
                    sf.record_fast_env_valid(root)
                    self.assertTrue(sf.is_fast_env_valid(root))

                amd_gpu = [{"name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "vram_mb": 24576, "is_integrated": False}]
                with patch.object(rp, "probe_fast_host_gpus", return_value=amd_gpu):
                    self.assertFalse(sf.is_fast_env_valid(root))

                sf.invalidate_fast_env_cache(root)
                self.assertFalse(sf.is_fast_env_valid(root))

    def test_cache_path_respects_anima_cache_dir_for_repo_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom_cache = Path(tmp) / "custom_cache"
            other_root = Path(tmp) / "other_repo"
            with patch.dict(os.environ, {"ANIMA_CACHE_DIR": str(custom_cache)}, clear=False):
                self.assertEqual(sf._cache_path("startup_env_ok.json", None), custom_cache / "startup_env_ok.json")
                self.assertEqual(sf._cache_path("startup_env_ok.json", sf._REPO_ROOT), custom_cache / "startup_env_ok.json")
                self.assertEqual(sf._cache_path("startup_env_ok.json", other_root), other_root.resolve() / "cache" / "startup_env_ok.json")

    def test_read_fast_banner_info_and_app_version_no_subprocess(self):
        mixed_gpus = [
            {"name": "AMD Radeon(TM) 610M", "vendor": "amd", "vram_mb": 512, "is_integrated": True},
            {"name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU", "vendor": "nvidia", "vram_mb": 12227, "is_integrated": False},
            {"name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "vram_mb": 24576, "is_integrated": False},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sha = "a" * 40
            (root / ".git" / "refs" / "heads").mkdir(parents=True)
            (root / ".git" / "HEAD").write_text("ref: refs/heads/dev\n", encoding="utf-8")
            (root / ".git" / "refs" / "heads" / "dev").write_text(sha + "\n", encoding="utf-8")
            (root / "VERSION").write_text("26.1225.00001\n", encoding="utf-8")

            # Cold cache with allow_subprocess=False must NOT spawn git.
            launch_utils._GIT_TAG_CACHE.pop(str(root), None)
            with patch.object(launch_utils, "git_tag") as git_mock:
                self.assertEqual(launch_utils.app_version(root, allow_subprocess=False), "v26.1225.00001-gaaaaaaaa")
            git_mock.assert_not_called()

            # Cached exact git version is reused by both banner and app_version without git subprocess.
            sf.record_git_version_cache(root, "v26.1225.00001-3-gaaaaaaaa")
            with patch.object(rp, "probe_fast_host_gpus", return_value=mixed_gpus), \
                 patch.object(sf, "read_package_version", return_value="2.12.1+cu130"):
                cuda_info = sf.read_fast_banner_info(root)
            self.assertEqual(cuda_info, {
                "app_version": "v26.1225.00001-3-gaaaaaaaa",
                "torch_version": "2.12.1+cu130",
                "backend": "CUDA 13.0",
                "backend_type": "cuda",
                "gpus": [{"name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU", "memory_gb": 12, "is_integrated": False}],
            })

            with patch.object(rp, "probe_fast_host_gpus", return_value=mixed_gpus), \
                 patch.object(sf, "read_package_version", return_value="2.9.1+rocm7.2.1"):
                rocm_info = sf.read_fast_banner_info(root)
            self.assertEqual((rocm_info["backend"], rocm_info["backend_type"]), ("ROCm 7.2.1", "rocm"))
            self.assertEqual([g["name"] for g in rocm_info["gpus"]], ["AMD Radeon RX 7900 XTX", "AMD Radeon(TM) 610M"])

            launch_utils._GIT_TAG_CACHE.pop(str(root), None)
            with patch.object(launch_utils, "git_tag") as git_mock:
                self.assertEqual(launch_utils.app_version(root), "v26.1225.00001-3-gaaaaaaaa")
            git_mock.assert_not_called()

    def test_app_version_reconciles_stale_git_tag_with_version_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sha = "08b16647" + "0" * 32
            (root / ".git" / "refs" / "heads").mkdir(parents=True)
            (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (root / ".git" / "refs" / "heads" / "main").write_text(sha + "\n", encoding="utf-8")
            (root / "VERSION").write_text("27.101.7a521\n", encoding="utf-8")

            # 旧版 --no-tags 更新后缓存或 git describe 可能停留在旧 tag，必须以 VERSION 为权威底线校准
            sf.record_git_version_cache(root, "v27.101.00001-7-g08b16647")
            self.assertIsNone(sf.read_cached_git_version(root))

            launch_utils._GIT_TAG_CACHE.pop(str(root), None)
            with patch.object(launch_utils, "git_tag", return_value="v27.101.00001-7-g08b16647"):
                self.assertEqual(launch_utils.app_version(root), "v27.101.7a521-g08b16647")
            self.assertEqual(sf.read_cached_git_version(root), "v27.101.7a521-g08b16647")

            # 若 _GIT_TAG_CACHE 被直接调用 git_tag() 写入旧 tag，app_version 仍会校准
            launch_utils._GIT_TAG_CACHE[str(root)] = "v27.101.00001-7-g08b16647"
            self.assertEqual(launch_utils.app_version(root), "v27.101.7a521-g08b16647")

    def test_sitecustomize_skips_importlib_metadata_at_startup(self):
        repo_root = Path(__file__).resolve().parents[2]
        env = {**os.environ, "PYTHONPATH": str(repo_root / "tools" / "python_startup")}
        result = subprocess.run(
            [sys.executable, "-B", "-c", "import sys; assert 'importlib.metadata' not in sys.modules"],
            cwd=str(repo_root), env=env, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_gui_fastpath_hit_miss_verify_and_two_stage_asgi_routing(self):
        import uvicorn
        from backend.core import updater

        captured_servers: list[uvicorn.Server] = []
        observed_registered: list[object] = []

        def _fake_server_run(server_self):
            captured_servers.append(server_self)
            observed_registered.append(updater._uvicorn_server)
            server_self.started = True

        with patch.dict(os.environ, {"ANIMA_FAST_LAUNCH": "1"}, clear=False), \
             patch.object(gui, "is_fast_env_valid", return_value=False), \
             patch.object(gui, "prepare_environment") as full_prep, \
             patch.object(uvicorn.Server, "run", autospec=True, side_effect=_fake_server_run) as server_run, \
             patch("uvicorn.run") as serve:
            with self.assertRaises(SystemExit) as raised:
                gui.launch(gui.build_parser().parse_args([]))
        self.assertEqual(raised.exception.code, sf.FAST_FALLBACK_EXIT_CODE)
        full_prep.assert_not_called()
        server_run.assert_not_called()
        serve.assert_not_called()

        common = dict(finish_step=DEFAULT, check_environment=DEFAULT,
                      check_port_available=DEFAULT, _report_optional_accelerators=DEFAULT)
        with patch.dict(os.environ, {"ANIMA_FAST_LAUNCH": "1"}, clear=False), \
             patch.object(gui, "is_fast_env_valid", return_value=True), \
             patch.object(gui, "prepare_runtime_env") as fast_prep, \
             patch.object(gui, "prepare_environment") as full_prep, \
             patch.object(gui, "show_step") as show_step_mock, \
             patch("backend.user_defaults.ensure_user_defaults"), \
             patch.object(gui, "app_version", return_value="test") as app_ver_mock, \
             patch.multiple(gui, **common), \
             patch.object(uvicorn.Server, "run", autospec=True, side_effect=_fake_server_run):
            os.environ.pop("ANIMA_DISABLE_TWO_STAGE_ASGI", None)
            gui.launch(gui.build_parser().parse_args([]))
        fast_prep.assert_called_once()
        full_prep.assert_not_called()
        show_step_mock.assert_not_called()
        self.assertEqual(app_ver_mock.call_args.kwargs, {"allow_subprocess": False})
        self.assertEqual(len(captured_servers), 1)
        self.assertIsInstance(observed_registered[0], uvicorn.Server)
        self.assertIs(observed_registered[0], captured_servers[0])
        self.assertIsNone(updater._uvicorn_server)
        self.assertEqual(captured_servers[0].config.app, "backend.server.bootstrap_asgi:app")
        self.assertEqual(captured_servers[0].config.timeout_graceful_shutdown, 5)

        captured_servers.clear()
        with patch.dict(os.environ, {"ANIMA_FAST_LAUNCH": "1"}, clear=False), \
             patch.object(gui, "is_fast_env_valid", return_value=False), \
             patch.object(gui, "prepare_environment") as full_prep, \
             patch.object(gui, "show_step") as show_step_mock, \
             patch("backend.user_defaults.ensure_user_defaults"), \
             patch.object(gui, "app_version", return_value="test"), \
             patch.multiple(gui, **common), \
             patch.object(uvicorn.Server, "run", autospec=True, side_effect=_fake_server_run):
            os.environ.pop("ANIMA_DISABLE_TWO_STAGE_ASGI", None)
            gui.launch(gui.build_parser().parse_args(["--verify-env"]))
        full_prep.assert_called_once_with(prepare_onnxruntime=True)
        self.assertEqual(show_step_mock.call_count, 2)
        self.assertEqual(captured_servers[0].config.app, "backend.server.bootstrap_asgi:app")

        # --dev uses uvicorn.run(..., reload=True)
        with patch.object(gui, "show_step"), \
             patch("backend.user_defaults.ensure_user_defaults"), \
             patch.object(gui, "app_version", return_value="test"), \
             patch.multiple(gui, **common), patch("uvicorn.run") as serve:
            gui.launch(gui.build_parser().parse_args(["--skip-prepare-environment", "--dev"]))
        self.assertEqual(serve.call_args.args[0], "backend.server:app")
        self.assertTrue(serve.call_args.kwargs.get("reload"))

        # ANIMA_DISABLE_TWO_STAGE_ASGI=1 without --dev uses uvicorn.Server with backend.server:app
        captured_servers.clear()
        with patch.dict(os.environ, {"ANIMA_DISABLE_TWO_STAGE_ASGI": "1"}, clear=False), \
             patch.object(gui, "show_step"), \
             patch("backend.user_defaults.ensure_user_defaults"), \
             patch.object(gui, "app_version", return_value="test"), \
             patch.multiple(gui, **common), \
             patch.object(uvicorn.Server, "run", autospec=True, side_effect=_fake_server_run):
            gui.launch(gui.build_parser().parse_args(["--skip-prepare-environment"]))
        self.assertEqual(captured_servers[0].config.app, "backend.server:app")

        # Startup failure (server.started stays False) exits with code 3 like uvicorn.run
        with patch.object(gui, "show_step"), \
             patch("backend.user_defaults.ensure_user_defaults"), \
             patch.object(gui, "app_version", return_value="test"), \
             patch.multiple(gui, **common), \
             patch.object(uvicorn.Server, "run", autospec=True, return_value=None):
            with self.assertRaises(SystemExit) as raised:
                gui.launch(gui.build_parser().parse_args(["--skip-prepare-environment"]))
        self.assertEqual(raised.exception.code, 3)

    def test_run_pip_and_prepare_environment_cache_lifecycle(self):
        from tools import pip_runner as pr

        with patch.object(pr, "run_pip_install", return_value=0) as runner, \
             patch.object(launch_utils, "invalidate_fast_env_cache") as inv:
            launch_utils.run_pip("install demo-pkg", desc="demo")
            runner.assert_called_once()
            self.assertEqual(runner.call_args.args[0], ["install", "demo-pkg"])
            inv.assert_called_once()

        with patch.object(launch_utils, "run", return_value="") as run_mock, \
             patch.object(pr, "run_pip_install") as runner, \
             patch.object(launch_utils, "invalidate_fast_env_cache") as inv:
            launch_utils.run_pip("uninstall demo-pkg -y", desc="demo")
            runner.assert_not_called()
            self.assertEqual(run_mock.call_args.kwargs["custom_env"]["PIP_CONFIG_FILE"], os.devnull)
            inv.assert_called_once()

        with patch.object(launch_utils, "prepare_runtime_env"), \
             patch.object(launch_utils, "check_requirements", return_value=False), \
             patch.object(launch_utils, "setup_windows_bitsandbytes"), \
             patch.object(launch_utils, "setup_onnxruntime"), \
             patch.object(launch_utils, "record_fast_env_valid") as rec, \
             patch.object(launch_utils, "invalidate_fast_env_cache") as inv:
            launch_utils.prepare_environment(prepare_onnxruntime=True)
            rec.assert_not_called()
            inv.assert_called_once()

        # Healthy baseline records cache (including under ANIMA_SKIP_FAST_STARTUP=1).
        for extra_env in ({}, {"ANIMA_SKIP_FAST_STARTUP": "1"}):
            with self.subTest(extra_env=extra_env), \
                 patch.dict(os.environ, extra_env, clear=False), \
                 patch.object(launch_utils, "prepare_runtime_env"), \
                 patch.object(launch_utils, "check_requirements", return_value=True), \
                 patch.object(launch_utils, "setup_windows_bitsandbytes"), \
                 patch.object(launch_utils, "setup_onnxruntime"), \
                 patch.object(launch_utils, "_is_fast_env_baseline_ready", return_value=True), \
                 patch.object(launch_utils, "record_fast_env_valid") as rec, \
                 patch.object(launch_utils, "invalidate_fast_env_cache") as inv:
                for key in ("ANIMA_GPU_BACKEND", "ONNXRUNTIME_VERSION", "ANIMA_SKIP_RUNTIME_SYNC",
                            "ANIMA_SKIP_PREPARE_ONNXRUNTIME", "ANIMA_USE_SYSTEM_PYTHON"):
                    os.environ.pop(key, None)
                launch_utils.prepare_environment(prepare_onnxruntime=True)
                rec.assert_called_once()
                inv.assert_not_called()

        # Unhealthy Stage 1/2 baseline (e.g. ensure_runtime warnings or bare gui on stale venv) refuses to write and invalidates.
        with patch.dict(os.environ, {}, clear=False), \
             patch.object(launch_utils, "prepare_runtime_env"), \
             patch.object(launch_utils, "check_requirements", return_value=True), \
             patch.object(launch_utils, "setup_windows_bitsandbytes"), \
             patch.object(launch_utils, "setup_onnxruntime"), \
             patch.object(launch_utils, "_is_fast_env_baseline_ready", return_value=False), \
             patch.object(launch_utils, "record_fast_env_valid") as rec, \
             patch.object(launch_utils, "invalidate_fast_env_cache") as inv:
            for key in ("ANIMA_GPU_BACKEND", "ONNXRUNTIME_VERSION", "ANIMA_SKIP_RUNTIME_SYNC",
                        "ANIMA_SKIP_PREPARE_ONNXRUNTIME", "ANIMA_USE_SYSTEM_PYTHON"):
                os.environ.pop(key, None)
            launch_utils.prepare_environment(prepare_onnxruntime=True)
            rec.assert_not_called()
            inv.assert_called_once()

        # One-off overrides / --skip-prepare-onnxruntime neither write nor delete an existing valid cache.
        for prep_ort, extra_env in (
            (False, {}),
            (True, {"ONNXRUNTIME_VERSION": "1.20.1"}),
            (True, {"ANIMA_SKIP_RUNTIME_SYNC": "1"}),
            (True, {"ANIMA_SKIP_PREPARE_ONNXRUNTIME": "1"}),
        ):
            with self.subTest(prep_ort=prep_ort, extra_env=extra_env), \
                 patch.dict(os.environ, extra_env, clear=False), \
                 patch.object(launch_utils, "prepare_runtime_env"), \
                 patch.object(launch_utils, "check_requirements", return_value=True), \
                 patch.object(launch_utils, "setup_windows_bitsandbytes"), \
                 patch.object(launch_utils, "setup_onnxruntime"), \
                 patch.object(launch_utils, "_is_fast_env_baseline_ready") as baseline, \
                 patch.object(launch_utils, "record_fast_env_valid") as rec, \
                 patch.object(launch_utils, "invalidate_fast_env_cache") as inv:
                launch_utils.prepare_environment(prepare_onnxruntime=prep_ort)
                baseline.assert_not_called()
                rec.assert_not_called()
                inv.assert_not_called()

    def test_run_pip_delegates_index_variants_to_isolated_pip_runner(self):
        from tools import pip_runner as pr

        for cmd in (
            "install --extra-index-url https://download.pytorch.org/whl/cu130 demo-pkg",
            "install -i https://download.pytorch.org/whl/cu130 demo-pkg",
            "install --no-index --find-links /tmp demo-pkg",
        ):
            with self.subTest(cmd=cmd), \
                 patch.object(pr, "run_pip_install", return_value=0) as runner, \
                 patch.object(launch_utils, "invalidate_fast_env_cache"):
                launch_utils.run_pip(cmd, desc="demo")
                runner.assert_called_once()
                self.assertEqual(runner.call_args.kwargs["interactive"], False)

    def test_check_environment_checks_separate_output_and_models_mounts(self):
        from types import SimpleNamespace
        from backend import constants

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws, out, models = base / "ws", base / "drive_out", base / "drive_models"
            for d in (ws, out, models):
                d.mkdir()
            devs = {str(ws): 1, str(out): 2, str(models): 3}
            frees = {str(ws): 50 * 1024**3, str(out): 5 * 1024**3, str(models): 20 * 1024**3}

            with patch.object(launch_utils, "_ENV_CHECKED", False), \
                 patch.object(launch_utils, "base_dir_path", return_value=ws), \
                 patch.object(constants, "OUTPUT_DIR", out), \
                 patch.object(constants, "SD_MODELS_DIR", models), \
                 patch.object(launch_utils.os, "stat", side_effect=lambda p, **_kw: SimpleNamespace(st_dev=devs[str(p)])), \
                 patch.object(launch_utils.shutil, "disk_usage", side_effect=lambda p: SimpleNamespace(free=frees[str(p)], total=100 * 1024**3, used=0)), \
                 patch.object(launch_utils.log, "error") as log_err, \
                 patch.object(launch_utils.log, "warning") as log_warn:
                free_gb = launch_utils.check_environment()

            self.assertEqual(free_gb, 50)
            self.assertEqual(log_err.call_count, 1)
            self.assertIn("output", str(log_err.call_args))
            self.assertEqual(log_warn.call_count, 1)
            self.assertIn("models", str(log_warn.call_args))

    def test_is_runtime_baseline_healthy_enforces_profile_and_avoids_torch_import(self):
        from tools import ensure_runtime as er

        nv_host = {
            "gpus": [{"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": 24576, "pnp_id": None}],
            "has_nvidia": True, "has_amd": False, "has_amd_discrete": False, "has_kfd": None,
        }
        amd_host = {
            "gpus": [{"name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "is_integrated": False, "vram_mb": 24576, "pnp_id": None}],
            "has_nvidia": False, "has_amd": True, "has_amd_discrete": True, "has_kfd": True,
        }

        with tempfile.TemporaryDirectory() as tmp:
            venv_root = Path(tmp) / "venv"
            rp.write_venv_profile_marker(venv_root, rp.CUDA130_PROFILE)
            pkgs = {
                "torch": rp.CUDA130_PROFILE.torch,
                "torchvision": rp.CUDA130_PROFILE.torchvision,
                "nvidia-ml-py": "13.595.45",
                "bitsandbytes": "0.50.2",
                "onnxruntime-gpu": "1.27.0",
                "xformers": None,
            }
            with patch.dict(os.environ, {}, clear=False), \
                 patch.object(er, "is_venv_python", return_value=True), \
                 patch.object(er, "venv_root_for_python", return_value=venv_root), \
                 patch.object(er, "package_version", side_effect=lambda name: pkgs.get(name)), \
                 patch.object(er, "package_file", return_value=venv_root / "bnb.dll"):
                os.environ.pop("ANIMA_USE_SYSTEM_PYTHON", None)
                os.environ.pop(rp.ENV_GPU_BACKEND, None)
                self.assertTrue(er.is_runtime_baseline_healthy(host_info=nv_host))

                # Hardware mismatch -> unhealthy.
                self.assertFalse(er.is_runtime_baseline_healthy(host_info=amd_host))

                # Missing backend package (e.g. nvidia-ml-py warning) -> unhealthy.
                pkgs["nvidia-ml-py"] = None
                self.assertFalse(er.is_runtime_baseline_healthy(host_info=nv_host))
                pkgs["nvidia-ml-py"] = "13.595.45"

                # Missing bitsandbytes CUDA 13 binary -> unhealthy.
                with patch.object(er, "package_file", return_value=None):
                    self.assertFalse(er.is_runtime_baseline_healthy(host_info=nv_host))

                # Incompatible installed xformers -> unhealthy; uninstalled xformers -> healthy.
                pkgs["xformers"] = rp.CUDA130_PROFILE.xformers
                with patch.object(er, "xformers_cuda_build", return_value=1280):
                    self.assertFalse(er.is_runtime_baseline_healthy(host_info=nv_host))
                with patch.object(er, "xformers_cuda_build", return_value=1300):
                    self.assertTrue(er.is_runtime_baseline_healthy(host_info=nv_host))

            # ROCm Linux keeps MIGraphX onnxruntime acceptance semantics.
            rocm_venv = Path(tmp) / "rocm_venv"
            rp.write_venv_profile_marker(rocm_venv, rp.ROCM_LINUX_PROFILE)
            rocm_pkgs = {
                "torch": "2.12.1+rocm7.2",
                "torchvision": "0.27.1+rocm7.2",
                "bitsandbytes": "0.50.2",
                "onnxruntime-ep-migraphx": "1.22.0",
            }
            with patch.dict(os.environ, {}, clear=False), \
                 patch.object(er, "is_venv_python", return_value=True), \
                 patch.object(er, "venv_root_for_python", return_value=rocm_venv), \
                 patch.object(er, "package_version", side_effect=lambda name: rocm_pkgs.get(name)), \
                 patch.object(rp, "sys", wraps=rp.sys) as rp_sys:
                rp_sys.platform = "linux"
                os.environ.pop("ANIMA_USE_SYSTEM_PYTHON", None)
                os.environ.pop(rp.ENV_GPU_BACKEND, None)
                self.assertTrue(er.is_runtime_baseline_healthy(host_info=amd_host))

        # Must never import torch or xformers when checking baseline health.
        repo_root = Path(__file__).resolve().parents[2]
        proc = subprocess.run(
            [
                sys.executable, "-B", "-c",
                "import sys; from tools import ensure_runtime as er; "
                "er.is_runtime_baseline_healthy(host_info={'gpus': [], 'has_nvidia': False, 'has_amd': False, 'has_amd_discrete': False, 'has_kfd': None}); "
                "assert 'torch' not in sys.modules and 'xformers' not in sys.modules",
            ],
            cwd=str(repo_root), capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


@unittest.skipUnless(os.name == "nt", "Windows start.bat tests")
class StartBatFastpathTests(unittest.TestCase):
    def test_start_bat_fastpath_guards_empty_arg_and_exit24_fallback(self):
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            shutil.copy2(repo_root / "start.bat", repo / "start.bat")
            (repo / ".git").mkdir()
            (repo / "cache").mkdir()
            cache_file = repo / "cache" / "startup_env_ok.json"
            cache_file.write_text("{}\n", encoding="utf-8")
            (repo / "tools" / "python_startup").mkdir(parents=True)
            (repo / "tools" / "bootstrap_windows.ps1").write_text(
                'Write-Output ("BOOTSTRAP fast=" + $env:ANIMA_FAST_LAUNCH + " args=" + ($args -join ","))\nexit 0\n',
                encoding="utf-8",
            )
            (repo / "backend").mkdir()
            (repo / "backend" / "__init__.py").write_text("", encoding="utf-8")
            (repo / "backend" / "gui.py").write_text(
                "import os, sys\n"
                'print(f"FAST fast={os.environ.get(\'ANIMA_FAST_LAUNCH\')} utf8={os.environ.get(\'PYTHONUTF8\')} '
                'pp={os.environ.get(\'PYTHONPATH\')} args={\',\'.join(sys.argv[1:])}")\n',
                encoding="utf-8",
            )
            (repo / "venv" / "Scripts").mkdir(parents=True)
            venv_src = Path(sys.prefix) if (Path(sys.prefix) / "pyvenv.cfg").is_file() else (repo_root / "venv")
            shutil.copy2(venv_src / "pyvenv.cfg", repo / "venv" / "pyvenv.cfg")
            shutil.copy2(venv_src / "Scripts" / "python.exe", repo / "venv" / "Scripts" / "python.exe")

            def run_bat(args=(), extra_env=None):
                env = {k: v for k, v in os.environ.items()
                       if k not in ("ANIMA_FAST_LAUNCH", "ANIMA_SKIP_FAST_STARTUP", "ANIMA_GPU_BACKEND",
                                    "ANIMA_CACHE_DIR", "HF_HOME", "PYTHONPATH")}
                if extra_env:
                    env.update(extra_env)
                cmd = f'cmd.exe /c start.bat {" ".join(args)}' if isinstance(args, list) else f"cmd.exe /c start.bat {args}"
                return subprocess.run(
                    cmd, cwd=str(repo), env=env, stdin=subprocess.DEVNULL,
                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
                )

            ok = run_bat('--port 12345 --auth "a:b&c"')
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            self.assertIn("FAST fast=1 utf8=1", ok.stdout)
            self.assertIn("tools\\python_startup", ok.stdout)
            self.assertIn("a:b&c", ok.stdout)
            self.assertNotIn("BOOTSTRAP", ok.stdout)

            # Empty quoted argument before a bootstrap flag must NOT terminate arg scan early.
            for cli_str, extra_env in (
                ('--root-path "" --verify-env', None),
                ("--verify-env", None),
                ("--backend rocm", None),
                ("--bootstrap-action=update", None),
                ("", {"ANIMA_SKIP_FAST_STARTUP": "1"}),
                ("", {"ANIMA_GPU_BACKEND": "rocm"}),
            ):
                with self.subTest(cli_str=cli_str, extra_env=extra_env):
                    res = run_bat(cli_str, extra_env)
                    self.assertIn("BOOTSTRAP fast= ", res.stdout)
                    self.assertNotIn("FAST fast=1", res.stdout)

            # Missing cache/startup_env_ok.json skips spawning Python directly to bootstrap.
            cache_file.unlink()
            res_nocache = run_bat()
            self.assertIn("BOOTSTRAP fast= ", res_nocache.stdout)
            self.assertNotIn("FAST fast=1", res_nocache.stdout)
            cache_file.write_text("{}\n", encoding="utf-8")

            marker = repo / ".anima_tmp" / "git-repair-incomplete.json"
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("{}", encoding="utf-8")
            self.assertIn("BOOTSTRAP fast= ", run_bat().stdout)
            marker.unlink()

            (repo / "backend" / "gui.py").write_text("raise SystemExit(24)\n", encoding="utf-8")
            fb = run_bat("--listen")
            self.assertEqual(fb.returncode, 0, fb.stdout + fb.stderr)
            self.assertIn("BOOTSTRAP fast= ", fb.stdout)
            self.assertIn("args=--listen", fb.stdout)


if __name__ == "__main__":
    unittest.main()
