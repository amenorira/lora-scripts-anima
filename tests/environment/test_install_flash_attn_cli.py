import io
import sys
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from tools import flash_attention
from tools import install_flash_attn as cli


class FlashAttentionCLITests(unittest.TestCase):
    def test_help_and_unknown_options_exit_before_install(self):
        with patch.object(cli.flash_attention, "install") as install:
            for args, code in [(["--help"], 0), (["--source", "direct"], 2)]:
                with self.subTest(args=args), patch.object(sys, "argv", ["installer", *args]), \
                     redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as exit_status:
                        cli.main()
                    self.assertEqual(exit_status.exception.code, code)
            install.assert_not_called()


class FlashAttentionRocmTests(unittest.TestCase):
    def test_supported_gpu_is_independent_of_installed_package_and_wheel(self):
        for backend, supported in (("cpu", False), ("cuda", False), ("cuda", True)):
            env = {"backend": backend, "cuda": "13.0" if backend == "cuda" else None, "supported_gpu": supported}
            with self.subTest(env=env), patch.object(flash_attention, "detect_environment", return_value=env), \
                 patch.object(flash_attention, "package_version", return_value="2.1"), \
                 patch.object(flash_attention, "bundled_wheel", return_value=None):
                status = flash_attention.current_status()
                self.assertTrue(status["installed"])
                self.assertEqual(status["supported"], supported)
                self.assertFalse(status["can_install"])

    def test_rocm_environment_disables_install_and_does_not_misclassify_gfx_as_ampere(self):
        fake_torch = types.SimpleNamespace(
            __version__="2.9.1+rocm7.2.1",
            version=types.SimpleNamespace(cuda=None, hip="7.2.53150-abc"),
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 1,
                # AMD RDNA3 reports (11, 0), which must NOT pass the NVIDIA sm_80+ check
                get_device_capability=lambda _i: (11, 0),
            ),
        )
        with (
            patch.dict(sys.modules, {"torch": fake_torch}),
            patch.object(flash_attention, "package_version", return_value=None),
        ):
            env = flash_attention.detect_environment()
            status = flash_attention.current_status()

        self.assertEqual(env["backend"], "rocm")
        self.assertEqual(env["hip"], "7.2.53150")
        self.assertEqual(env["backend_label"], "ROCm 7.2.53150")
        self.assertFalse(env["supported_gpu"])
        self.assertFalse(status["supported"])

        self.assertFalse(status["can_install"])
        self.assertFalse(status["has_wheel"])
        self.assertEqual(status["reason"], "rocm_unsupported")
        self.assertEqual(status["env"]["backend"], "rocm")
        self.assertEqual(status["env"]["hip"], "7.2.53150")
        self.assertEqual(status["env"]["backend_label"], "ROCm 7.2.53150")
        with self.assertRaisesRegex(RuntimeError, "SDPA"):
            flash_attention.resolve_wheel(env)
