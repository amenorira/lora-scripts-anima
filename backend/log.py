import logging
from logging.handlers import RotatingFileHandler
import os
import sys
import threading

from backend.constants import LOGS_DIR

COLORS = dict(text="#E0E6ED", muted="#AAB4C0", accent="#4DE0CE",
              secondary="#62ADFF", success="#72DB83", warning="#FFD166",
              error="#FF7878", border="#7D8793", timestamp="dim cyan")

_RESET = "\x1b[0m"
_ANSI = {
    v: (f"\x1b[38;2;{int(v[1:3], 16)};{int(v[3:5], 16)};{int(v[5:7], 16)}m"
        if v.startswith("#") else "\x1b[2;36m")
    for v in COLORS.values()
}
_LEVEL_COLORS = {
    logging.DEBUG: COLORS["muted"], logging.INFO: COLORS["text"],
    logging.WARNING: COLORS["warning"], logging.ERROR: COLORS["error"],
    logging.CRITICAL: COLORS["error"],
}

_win_vt_cache: dict[int, bool] = {}
_console_lock = threading.RLock()
_before_console_write = None
_rich_console = None
_rich_console_loaded = False
_rich_console_lock = threading.Lock()


def set_before_console_write(callback) -> None:
    global _before_console_write
    _before_console_write = callback


def _write_stream_safe(stream, text: str) -> None:
    """Write text to stream with lossless UTF-8 fast path and safe fallback for non-UTF-8 encodings."""
    try:
        stream.write(text)
    except UnicodeEncodeError:
        encoding = getattr(stream, "encoding", None) or "ascii"
        try:
            safe = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
        except LookupError:
            safe = text.encode("ascii", errors="replace").decode("ascii")
        stream.write(safe)
    stream.flush()


def console_write(text: str) -> None:
    """Atomically write text to stdout under the shared console lock."""
    with _console_lock:
        if sys.stdout is not None:
            _write_stream_safe(sys.stdout, text)


def style_text(text: str, color: str | None = None, *, enabled: bool = True) -> str:
    code = _ANSI.get(color, "") if (enabled and color and text) else ""
    return f"{code}{text}{_RESET}" if code else text


def _enable_windows_vt(stream) -> bool:
    if os.environ.get("WT_SESSION") or os.environ.get("ANSICON") or os.environ.get("TERM_PROGRAM"):
        return True
    std_id = -12 if stream is sys.stderr else -11
    if std_id not in _win_vt_cache:
        ok = False
        try:
            import ctypes

            k32 = ctypes.windll.kernel32
            handle, mode = k32.GetStdHandle(std_id), ctypes.c_uint32()
            if handle not in (0, -1, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF) and k32.GetConsoleMode(handle, ctypes.byref(mode)):
                ok = bool(mode.value & 0x0004) or bool(k32.SetConsoleMode(handle, mode.value | 0x0004))
        except Exception:
            pass
        _win_vt_cache[std_id] = ok
    return _win_vt_cache[std_id]


def supports_color(stream=None) -> bool:
    target = sys.stdout if stream is None else stream
    if target is None or os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
        return False
    try:
        return bool(target.isatty()) and (_enable_windows_vt(target) if sys.platform == "win32" else True)
    except Exception:
        return False


class _ConsoleVisibilityFilter(logging.Filter):
    """Allow selected records to be kept in the file log without console noise."""

    def filter(self, record):
        return getattr(record, "console", True)


class _HttpLogFilter(logging.Filter):
    """Keep HTTP chatter quiet even if later logging setup changes the level."""

    def filter(self, record):
        return record.levelno >= logging.WARNING


class _AnsiConsoleHandler(logging.StreamHandler):
    """Zero-Rich ANSI 24-bit truecolor console handler with automatic plain-text fallback."""

    def __init__(self, stream=None, level: int = logging.INFO) -> None:
        super().__init__(stream)
        self._explicit_stream = stream
        self.setLevel(level)
        self.setFormatter(logging.Formatter("%(message)s", datefmt="%Y-%m-%d %H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            stream = self._explicit_stream if self._explicit_stream is not None else sys.stdout
            if stream is None:
                return
            color = supports_color(stream)
            fmt = self.formatter
            parts = [
                f"{style_text(fmt.formatTime(record, fmt.datefmt), COLORS['timestamp'], enabled=color)} "
                f"{style_text(f'{record.levelname:<8}', _LEVEL_COLORS.get(record.levelno, COLORS['text']), enabled=color)} "
                f"{style_text(record.getMessage(), COLORS['text'], enabled=color)}"
            ]
            if record.exc_info:
                parts.append(record.exc_text or fmt.formatException(record.exc_info))
            if record.stack_info:
                parts.append(fmt.formatStack(record.stack_info))
            line = "\n".join(parts)

            if self._explicit_stream is None and _rich_console is not None and getattr(_rich_console, "_live_stack", None):
                from rich.text import Text

                _rich_console.print(Text.from_ansi(line), highlight=False)
                return
            with _console_lock:
                if self._explicit_stream is None and _before_console_write is not None:
                    _before_console_write()
                _write_stream_safe(stream, line + self.terminator)
        except RecursionError:
            raise
        except Exception:
            self.handleError(record)


# TensorBoard proxy and Hugging Face dictionary checks share these loggers.
# Filter at the source as well as setting the level, so later logging setup
# cannot re-enable request chatter; warnings and errors remain visible.
for _quiet_logger in ("httpx", "httpcore"):
    _http_logger = logging.getLogger(_quiet_logger)
    _http_logger.setLevel(logging.WARNING)
    _http_logger.addFilter(_HttpLogFilter())

log = logging.getLogger("anima-trainer")
log.setLevel(logging.DEBUG)
# 应用日志由本模块统一输出；禁止继续传播给 uvicorn/sd-scripts 配置的 root handler，
# 否则同一条记录会以两种格式打印两遍。
log.propagate = False

_console_handler = _AnsiConsoleHandler(level=logging.INFO)
_console_handler.addFilter(_ConsoleVisibilityFilter())
_console_handler.set_name(logging.INFO)
log.handlers.clear()
log.addHandler(_console_handler)

LOGS_DIR.mkdir(parents=True, exist_ok=True)
_file_handler = RotatingFileHandler(
    LOGS_DIR / "anima.log", maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
)
_file_handler.setLevel(logging.DEBUG)
_file_handler.setFormatter(logging.Formatter(
    "%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
))
log.addHandler(_file_handler)


def get_console():
    """Lazily initialize the shared Rich Console on first demand (zero startup cost)."""
    global _rich_console, _rich_console_loaded
    if _rich_console_loaded:
        return _rich_console
    with _rich_console_lock:
        if _rich_console_loaded:
            return _rich_console
        try:
            from rich.console import Console
            from rich.pretty import install as pretty_install
            from rich.theme import Theme

            _rich_console = Console(
                style=COLORS["text"], highlight=False,
                log_time=True, log_time_format="%Y-%m-%d %H:%M:%S-%f",
                theme=Theme({
                    "log.time": COLORS["timestamp"], "logging.level.debug": COLORS["muted"],
                    "logging.level.info": COLORS["text"], "logging.level.warning": COLORS["warning"],
                    "logging.level.error": COLORS["error"], "logging.level.critical": COLORS["error"],
                    "progress.description": COLORS["text"], "progress.percentage": COLORS["accent"],
                    "progress.download": COLORS["text"], "progress.data.speed": COLORS["muted"],
                    "progress.elapsed": COLORS["muted"], "progress.remaining": COLORS["muted"],
                    "bar.back": COLORS["border"], "bar.complete": COLORS["accent"],
                    "bar.finished": COLORS["success"], "bar.pulse": COLORS["accent"],
                    "inspect.value.border": COLORS["border"],
                }),
            )
            pretty_install(console=_rich_console)
        except ModuleNotFoundError:
            _rich_console = None
        _rich_console_loaded = True
        return _rich_console


def __getattr__(name: str):
    if name == "console":
        return get_console()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
