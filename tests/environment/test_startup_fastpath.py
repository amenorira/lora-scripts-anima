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
            (root / "backend").mkdir(parents=True)
            (root / "requirements.txt").write_text("fastapi==0.115.0\n", encoding="utf-8")
            (root / "tools" / "runtime_profiles.py").write_text("# profiles\n", encoding="utf-8")
            (root / "tools" / "ensure_runtime.py").write_text("# ensure\n", encoding="utf-8")
            (root / "tools" / "ensure_musubi_runtime.py").write_text("# musubi\n", encoding="utf-8")
            (root / "backend" / "launch_utils.py").write_text("# launch\n", encoding="utf-8")
            venv_root = Path(tmp) / "venv"
            venv_root.mkdir()
            nv_gpu = [{"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "vram_mb": 24576, "is_integrated": False}]

            with patch.dict(os.environ, {}, clear=False), \
                 patch.object(sf, "_current_venv_root", return_value=venv_root), \
                 patch.object(rp, "probe_fast_host_gpus", return_value=nv_gpu):
                for key in ("ANIMA_SKIP_FAST_STARTUP", "ANIMA_GPU_BACKEND", "ONNXRUNTIME_VERSION"):
                    os.environ.pop(key, None)

                # Missing .anima_runtime_profile.json must refuse to record/validate.
                sf.record_fast_env_valid(root)
                self.assertFalse(sf.is_fast_env_valid(root))

                marker = venv_root / rp.VENV_PROFILE_MARKER
                marker.write_text('{"backend": "cuda"}\n', encoding="utf-8")
                sf.record_fast_env_valid(root)
                self.assertTrue(sf.is_fast_env_valid(root))

                for env_override in (
                    {"ANIMA_SKIP_FAST_STARTUP": "1"},
                    {"ANIMA_GPU_BACKEND": "rocm"},
                    {"ONNXRUNTIME_VERSION": "1.20.1"},
                ):
                    with patch.dict(os.environ, env_override):
                        self.assertFalse(sf.is_fast_env_valid(root))

                for mutated_path, content in (
                    (root / "requirements.txt", "fastapi==0.116.0\nuvicorn\n"),
                    (root / "tools" / "runtime_profiles.py", "# profiles v2\n"),
                    (root / "tools" / "ensure_runtime.py", "# ensure v2\n"),
                    (root / "tools" / "ensure_musubi_runtime.py", "# musubi v2\n"),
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

    def test_sitecustomize_skips_importlib_metadata_at_startup(self):
        repo_root = Path(__file__).resolve().parents[2]
        env = {**os.environ, "PYTHONPATH": str(repo_root / "tools" / "python_startup")}
        result = subprocess.run(
            [sys.executable, "-B", "-c", "import sys; assert 'importlib.metadata' not in sys.modules"],
            cwd=str(repo_root), env=env, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_gui_fastpath_hit_miss_verify_and_two_stage_asgi_routing(self):
        with patch.dict(os.environ, {"ANIMA_FAST_LAUNCH": "1"}, clear=False), \
             patch.object(gui, "is_fast_env_valid", return_value=False), \
             patch.object(gui, "prepare_environment") as full_prep, \
             patch("uvicorn.run") as serve:
            with self.assertRaises(SystemExit) as raised:
                gui.launch(gui.build_parser().parse_args([]))
        self.assertEqual(raised.exception.code, sf.FAST_FALLBACK_EXIT_CODE)
        full_prep.assert_not_called()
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
             patch.multiple(gui, **common), patch("uvicorn.run") as serve:
            os.environ.pop("ANIMA_DISABLE_TWO_STAGE_ASGI", None)
            gui.launch(gui.build_parser().parse_args([]))
        fast_prep.assert_called_once()
        full_prep.assert_not_called()
        show_step_mock.assert_not_called()
        self.assertEqual(app_ver_mock.call_args.kwargs, {"allow_subprocess": False})
        self.assertEqual(serve.call_args.args[0], "backend.server.bootstrap_asgi:app")

        with patch.dict(os.environ, {"ANIMA_FAST_LAUNCH": "1"}, clear=False), \
             patch.object(gui, "is_fast_env_valid", return_value=False), \
             patch.object(gui, "prepare_environment") as full_prep, \
             patch.object(gui, "show_step") as show_step_mock, \
             patch("backend.user_defaults.ensure_user_defaults"), \
             patch.object(gui, "app_version", return_value="test"), \
             patch.multiple(gui, **common), patch("uvicorn.run") as serve:
            os.environ.pop("ANIMA_DISABLE_TWO_STAGE_ASGI", None)
            gui.launch(gui.build_parser().parse_args(["--verify-env"]))
        full_prep.assert_called_once_with(prepare_onnxruntime=True)
        self.assertEqual(show_step_mock.call_count, 2)
        self.assertEqual(serve.call_args.args[0], "backend.server.bootstrap_asgi:app")

        for flags, env_patch in (
            (["--skip-prepare-environment", "--dev"], {}),
            (["--skip-prepare-environment"], {"ANIMA_DISABLE_TWO_STAGE_ASGI": "1"}),
        ):
            with self.subTest(flags=flags, env_patch=env_patch), \
                 patch.dict(os.environ, env_patch, clear=False), \
                 patch.object(gui, "show_step"), \
                 patch("backend.user_defaults.ensure_user_defaults"), \
                 patch.object(gui, "app_version", return_value="test"), \
                 patch.multiple(gui, **common), patch("uvicorn.run") as serve:
                gui.launch(gui.build_parser().parse_args(flags))
            self.assertEqual(serve.call_args.args[0], "backend.server:app")

    def test_run_pip_and_prepare_environment_cache_lifecycle(self):
        with patch.object(launch_utils, "run", return_value=""), \
             patch.object(nm, "ensure_pip_mirror_env") as mirror, \
             patch.object(launch_utils, "invalidate_fast_env_cache") as inv:
            launch_utils.run_pip("install demo-pkg", desc="demo")
            mirror.assert_called_once()
            inv.assert_called_once()

        with patch.object(launch_utils, "run", return_value=""), \
             patch.object(nm, "ensure_pip_mirror_env") as mirror, \
             patch.object(launch_utils, "invalidate_fast_env_cache") as inv:
            launch_utils.run_pip("uninstall demo-pkg -y", desc="demo")
            mirror.assert_not_called()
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
            shutil.copy2(repo_root / "venv" / "pyvenv.cfg", repo / "venv" / "pyvenv.cfg")
            shutil.copy2(repo_root / "venv" / "Scripts" / "python.exe", repo / "venv" / "Scripts" / "python.exe")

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
