"""Routine HTTP chatter stays quiet while warnings and failures remain visible."""
from contextlib import redirect_stdout
import io
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from backend import log as app_log  # noqa: F401 -- install the application's log filters
from backend import startup_output


class _FakeTty(io.StringIO):
    def isatty(self) -> bool:
        return True


class TrainingLogTests(unittest.TestCase):
    def test_error_tail_preserves_crlf_and_escapes_invalid_utf8(self):
        from backend.training.execution.supervisor import _write_error_tail

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "train.log"
            source.write_bytes(b"record\r\n" * 60 + b"bad\xff")
            _write_error_tail(source, root, "demo")
            self.assertEqual((root / "error.log").read_bytes(), b"record\r\n" * 49 + b"bad\\xff")


class HttpLoggingTests(unittest.TestCase):
    def test_http_logging_remains_filtered_after_level_reconfiguration(self):
        for name in ("httpx", "httpcore"):
            with self.subTest(logger=name):
                logger = logging.getLogger(name)
                original = logger.level, logger.handlers[:], logger.propagate, logger.disabled
                output = logging.Handler()
                output.emit = Mock()
                logger.setLevel(logging.DEBUG)
                logger.handlers = [output]
                logger.propagate = False
                logger.disabled = False
                try:
                    logger.debug("connection details")
                    logger.info("HTTP Request: GET https://example.invalid HTTP/1.1 200 OK")
                    output.emit.assert_not_called()
                    logger.warning("request warning")
                    logger.error("request failed")
                    self.assertEqual(
                        [call.args[0].levelno for call in output.emit.call_args_list],
                        [logging.WARNING, logging.ERROR],
                    )
                finally:
                    logger.setLevel(original[0])
                    logger.handlers, logger.propagate, logger.disabled = original[1:]


class ZeroRichAnsiLoggingTests(unittest.TestCase):
    def test_importing_log_and_startup_output_does_not_load_rich(self):
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys, backend.log, backend.startup_output; "
                "assert 'rich' not in sys.modules, 'rich should not be imported at startup'",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_ansi_console_handler_colors_on_tty_and_degrades_on_no_color_or_non_tty(self):
        record = logging.LogRecord("anima-trainer", logging.WARNING, __file__, 1, "low disk space", (), None)

        tty_stream = _FakeTty()
        handler = app_log._AnsiConsoleHandler(stream=tty_stream, level=logging.INFO)
        with patch.dict(os.environ, {}, clear=False), patch.object(app_log, "_enable_windows_vt", return_value=True):
            os.environ.pop("NO_COLOR", None)
            os.environ.pop("TERM", None)
            handler.emit(record)
        colored = tty_stream.getvalue()
        self.assertIn("\x1b[38;2;255;209;102m", colored)  # COLORS["warning"] = #FFD166
        self.assertIn("low disk space", colored)

        no_color_stream = _FakeTty()
        no_color_handler = app_log._AnsiConsoleHandler(stream=no_color_stream, level=logging.INFO)
        with patch.dict(os.environ, {"NO_COLOR": "1"}, clear=False):
            no_color_handler.emit(record)
        plain_no_color = no_color_stream.getvalue()
        self.assertNotIn("\x1b[", plain_no_color)
        self.assertIn("WARNING", plain_no_color)
        self.assertIn("low disk space", plain_no_color)

        pipe_stream = io.StringIO()
        pipe_handler = app_log._AnsiConsoleHandler(stream=pipe_stream, level=logging.INFO)
        pipe_handler.emit(record)
        self.assertNotIn("\x1b[", pipe_stream.getvalue())

    def test_lazy_console_export_initializes_rich_console_on_demand(self):
        console = app_log.console
        self.assertIsNotNone(console)
        self.assertIs(console, app_log.get_console())

    def test_startup_output_renders_environment_ready_and_elapsed_units(self):
        plain_buf = io.StringIO()
        with redirect_stdout(plain_buf):
            startup_output.show_environment([
                ("Software / 软件", "App v1.0  |  Python 3.12.10  |  Torch 2.9.1+cu128"),
                ("Compute / 计算", "CUDA 12.8  |  RTX 4090 24 GB"),
            ])
            startup_output.show_ready(
                "http://127.0.0.1:12333/",
                tensorboard_url="http://127.0.0.1:12333/tensorboard/",
                tensorboard_state="starting",
                log_path=Path("logs/anima.log"),
            )
        plain = plain_buf.getvalue()
        self.assertNotIn("\x1b[", plain)
        self.assertIn("Environment / 运行环境", plain)
        self.assertIn("READY / 服务已就绪", plain)
        self.assertIn("TensorBoard    http://127.0.0.1:12333/tensorboard/\n", plain)
        self.assertNotIn("Starting in background", plain)

        tty_buf = _FakeTty()
        with (
            redirect_stdout(tty_buf),
            patch.dict(os.environ, {}, clear=False),
            patch.object(app_log, "_enable_windows_vt", return_value=True),
        ):
            os.environ.pop("NO_COLOR", None)
            os.environ.pop("TERM", None)
            startup_output.show_environment([("Compute / 计算", "CUDA 12.8  |  RTX 4090 24 GB")])
            startup_output.show_ready(
                "http://127.0.0.1:12333/",
                tensorboard_url="http://127.0.0.1:12333/tensorboard/",
                tensorboard_state="starting",
                log_path=Path("logs/anima.log"),
            )
        ansi = tty_buf.getvalue()
        self.assertIn("\x1b[38;2;77;224;206m24 GB\x1b[0m", ansi)  # accent highlight on VRAM
        self.assertIn("\x1b[38;2;114;219;131m  READY / 服务已就绪\x1b[0m", ansi)  # success header
        self.assertIn("\x1b[38;2;98;173;255mhttp://127.0.0.1:12333/tensorboard/\x1b[0m\n", ansi)

        with patch.object(startup_output, "_STARTED_AT", 100.0):
            for now, expected in ((100.25, "250ms"), (100.9994, "999ms"), (100.9996, "1.0s"), (101.24, "1.2s")):
                with patch.object(startup_output, "monotonic", return_value=now):
                    self.assertEqual(startup_output._elapsed(), expected)

    def test_fast_launch_banner_prints_title_only_on_fast_path(self):
        fake_runtime = {"app_version": "v1.0", "torch_version": None, "backend": "CPU", "backend_type": "cpu", "gpus": []}
        self.addCleanup(startup_output.mark_banner_shown, False)

        fast_buf = _FakeTty()
        with (
            redirect_stdout(fast_buf),
            patch.dict(os.environ, {"ANIMA_FAST_LAUNCH": "1"}, clear=False),
            patch.object(app_log, "_enable_windows_vt", return_value=True),
            patch.object(startup_output, "read_fast_banner_info", return_value=fake_runtime),
        ):
            os.environ.pop("NO_COLOR", None)
            os.environ.pop("TERM", None)
            startup_output.emit_fast_startup_banner(auth_enabled=False, force=True)
        self.assertTrue(fast_buf.getvalue().startswith("\x1b[38;2;77;224;206mlora-scripts-anima\x1b[0m\n"))

        normal_buf = io.StringIO()
        with (
            redirect_stdout(normal_buf),
            patch.dict(os.environ, {}, clear=False),
            patch.object(startup_output, "read_fast_banner_info", return_value=fake_runtime),
        ):
            os.environ.pop("ANIMA_FAST_LAUNCH", None)
            startup_output.emit_fast_startup_banner(auth_enabled=False, force=True)
        self.assertFalse(normal_buf.getvalue().startswith("lora-scripts-anima\n"))

    def test_non_utf8_stdout_encoding_safety_and_ascii_spinner_degradation(self):
        class _StrictEncodedStream(io.TextIOWrapper):
            def __init__(self, encoding: str, *, tty: bool = False):
                self._raw = io.BytesIO()
                super().__init__(self._raw, encoding=encoding, errors="strict", newline="\n")
                self._tty = tty

            def isatty(self) -> bool:
                return self._tty

            def raw_bytes(self) -> bytes:
                self.flush()
                return self._raw.getvalue()

        for enc in ("cp1252", "ascii"):
            for tty in (False, True):
                with self.subTest(encoding=enc, tty=tty):
                    stream = _StrictEncodedStream(enc, tty=tty)
                    handler = app_log._AnsiConsoleHandler(stream=stream, level=logging.INFO)
                    record = logging.LogRecord("anima-trainer", logging.INFO, __file__, 1, "Loading / 正在加载", (), None)
                    with (
                        redirect_stdout(stream),
                        patch.dict(os.environ, {}, clear=False),
                        patch.object(app_log, "_enable_windows_vt", return_value=True),
                    ):
                        os.environ.pop("NO_COLOR", None)
                        os.environ.pop("TERM", None)
                        app_log.console_write("Hello / 你好\n")
                        handler.emit(record)
                        startup_output.show_step("Checking / 正在检查")
                        startup_output.finish_step()
                        startup_output.show_environment([("Software / 软件", "App v1.0")])
                        startup_output.show_ready(
                            "http://127.0.0.1:12333/",
                            tensorboard_url=None,
                            log_path=Path("logs/anima.log"),
                        )
                    text = stream.raw_bytes().decode(enc, errors="replace")
                    self.assertIn("Hello /", text)
                    self.assertIn("Loading /", text)
                    self.assertIn("READY /", text)

        gbk_tty = _StrictEncodedStream("gbk", tty=True)
        self.assertEqual(startup_output._spinner_frames(gbk_tty), startup_output._ASCII_SPINNER_FRAMES)
        with (
            redirect_stdout(gbk_tty),
            patch.dict(os.environ, {}, clear=False),
            patch.object(app_log, "_enable_windows_vt", return_value=True),
        ):
            os.environ.pop("NO_COLOR", None)
            os.environ.pop("TERM", None)
            startup_output.show_step("Checking / 正在检查")
            startup_output.finish_step()
        gbk_text = gbk_tty.raw_bytes().decode("gbk")
        self.assertIn("正在检查", gbk_text)
        self.assertIn("|", gbk_text)

        # Fallback for custom stream with missing or unknown encoding attribute.
        class _UnknownEncodingStream:
            encoding = "nonexistent-encoding-xyz"

            def __init__(self):
                self.chunks = []

            def write(self, text: str) -> int:
                text.encode("ascii")
                self.chunks.append(text)
                return len(text)

            def flush(self) -> None:
                pass

        weird = _UnknownEncodingStream()
        self.assertEqual(startup_output._spinner_frames(weird), startup_output._ASCII_SPINNER_FRAMES)
        app_log._write_stream_safe(weird, "ASCII + 中文\n")
        self.assertEqual("".join(weird.chunks), "ASCII + ??\n")
