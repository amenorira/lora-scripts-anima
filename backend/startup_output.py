import atexit
from datetime import datetime
import ipaddress
import os
from pathlib import Path
import re
import sys
import threading
from time import monotonic, time
import unicodedata

from backend.constants import LOGS_DIR, REPO_ROOT, get_root_path
from backend.log import COLORS, console_write, log, set_before_console_write, style_text, supports_color
from tools.startup_fastpath import parse_startup_started_at, read_fast_banner_info

_SPINNER_FRAMES = ("\u280b", "\u2819", "\u2839", "\u2838", "\u283c",
                   "\u2834", "\u2826", "\u2827", "\u2807", "\u280f")
_ASCII_SPINNER_FRAMES = ("|", "/", "-", "\\")
_SIZE_RE = re.compile(r"(\b\d+(?:\.\d+)?\s+(?:[KMGT]i?B)\b)")

_STARTED_AT = monotonic() - max(0.0, time() - parse_startup_started_at())
_step = _step_started = ""
_spinner_stop: threading.Event | None = None
_spinner_thread: threading.Thread | None = None
_banner_shown = False


def _timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _elapsed() -> str:
    ms = round(max(0.0, monotonic() - _STARTED_AT) * 1000)
    return f"{ms}ms" if ms < 1000 else f"{ms / 1000:.1f}s"


def _record(message: str) -> None:
    """Keep curated startup output in anima.log without printing it twice."""
    log.info(message, extra={"console": False})


def _display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _step_line(started: str, step: str, *, color: bool) -> str:
    return (
        f"{style_text(started, COLORS['timestamp'], enabled=color)}"
        f"{style_text('  > ', COLORS['accent'], enabled=color)}"
        f"{style_text(step, COLORS['text'], enabled=color)}\n"
    )


def _spinner_frame(frame: str) -> str:
    return (
        f"\r\x1b[2K{style_text(_step_started + '  ', COLORS['timestamp'])}"
        f"{style_text(frame, COLORS['accent'])}{style_text(f' {_step}  {_elapsed()}', COLORS['text'])}"
    )


def _spinner_frames(stream=None) -> tuple[str, ...]:
    target = sys.stdout if stream is None else stream
    encoding = getattr(target, "encoding", None)
    if not encoding:
        return _SPINNER_FRAMES
    try:
        "".join(_SPINNER_FRAMES).encode(encoding)
        return _SPINNER_FRAMES
    except (LookupError, UnicodeEncodeError):
        return _ASCII_SPINNER_FRAMES


def _spinner_loop(stop: threading.Event, frames: tuple[str, ...]) -> None:
    idx = 1
    while not stop.wait(0.08):
        try:
            console_write(_spinner_frame(frames[idx % len(frames)]))
        except OSError:
            break
        idx += 1


def show_step(message: str) -> None:
    """Animate the active stage on ANSI TTYs and retain previous stages as static rows."""
    global _step, _step_started, _spinner_stop, _spinner_thread
    if _spinner_stop is not None:
        finish_step()
    _record(message)
    _step, _step_started = message, _timestamp()
    if not supports_color(sys.stdout):
        console_write(_step_line(_step_started, _step, color=False))
        return
    frames = _spinner_frames(sys.stdout)
    _spinner_stop = threading.Event()
    set_before_console_write(lambda: console_write("\r\x1b[2K"))
    console_write(_spinner_frame(frames[0]))
    _spinner_thread = threading.Thread(target=_spinner_loop, args=(_spinner_stop, frames), daemon=True)
    _spinner_thread.start()


def finish_step() -> None:
    global _spinner_stop, _spinner_thread
    stop, thread = _spinner_stop, _spinner_thread
    if stop is None:
        return
    _spinner_stop = _spinner_thread = None
    stop.set()
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout=0.3)
    set_before_console_write(None)
    console_write("\r\x1b[2K" + _step_line(_step_started, _step, color=True))


atexit.register(finish_step)


def _style_environment_value(label: str, value: str, *, color: bool) -> str:
    if not color:
        return value
    styled = []
    for idx, part in enumerate(value.split("|")):
        base = COLORS["secondary"] if (label.startswith("Compute") and idx >= 1) else COLORS["text"]
        styled.append("".join(
            style_text(chunk, COLORS["accent"] if i % 2 else base)
            for i, chunk in enumerate(_SIZE_RE.split(part)) if chunk
        ))
    return style_text("|", COLORS["border"]).join(styled)


def _format_summary(title: str, rows: list[tuple[str, str]], *, style: str, color: bool) -> str:
    width = max((_display_width(label) for label, _ in rows), default=0)
    lines = [
        f"{style_text(_timestamp(), COLORS['timestamp'], enabled=color)}"
        f"{style_text('  ' + title, style, enabled=color)}"
    ]
    for label, rendered in rows:
        padded = label + " " * (width - _display_width(label))
        lines.append(f"{style_text(padded, COLORS['muted'], enabled=color)} {rendered}")
    return "\n".join(lines) + "\n"


def show_environment(sections: list[tuple[str, str]]) -> None:
    finish_step()
    _record("Runtime environment / 运行环境: " + " | ".join(f"{k}: {v}" for k, v in sections))
    color = supports_color(sys.stdout)
    rows = [(label, _style_environment_value(label, value, color=color)) for label, value in sections]
    console_write(_format_summary("Environment / 运行环境", rows, style=COLORS["accent"], color=color))


def show_ready(
    gui_url: str, *, tensorboard_url: str | None, log_path: Path,
    tensorboard_state: str = "ready", access_notice: str | None = None,
) -> None:
    finish_step()
    color = supports_color(sys.stdout)
    if not tensorboard_url or tensorboard_state == "disabled":
        tb_plain, tb_styled = "Disabled / 未启用", style_text("Disabled / 未启用", COLORS["muted"], enabled=color)
    elif tensorboard_state == "failed":
        tb_plain = tensorboard_url + "  (Unavailable / 不可用)"
        tb_styled = style_text(tb_plain, COLORS["warning"], enabled=color)
    else:
        tb_plain, tb_styled = tensorboard_url, style_text(tensorboard_url, COLORS["secondary"], enabled=color)

    elapsed = _elapsed()
    _record(f"Ready / 服务已就绪 | GUI: {gui_url} | TensorBoard: {tb_plain} | Startup: {elapsed} | Log: {log_path} | Keep this window open / 使用期间请保持此窗口开启")
    if access_notice:
        _record(access_notice)

    rows = [("GUI", style_text(gui_url, COLORS["accent"], enabled=color))]
    if access_notice:
        rows.append(("Access / 访问", style_text(access_notice, COLORS["text"], enabled=color)))
    rows += [
        ("TensorBoard", tb_styled),
        ("Startup / 启动", style_text(elapsed, COLORS["text"], enabled=color)),
        ("Log / 日志", style_text(str(log_path), COLORS["muted"], enabled=color)),
    ]
    footer = style_text("Keep this window open / 使用期间请保持此窗口开启", COLORS["muted"], enabled=color)
    console_write("\n" + _format_summary("READY / 服务已就绪", rows, style=COLORS["success"], color=color) + footer + "\n\n")


def access_notice(host: str, authenticated: bool) -> str | None:
    if authenticated:
        return ("Authentication enabled. Sign in with the configured username and password. / "
                "已启用认证。请使用启动时设置的用户名和密码登录。")
    if host.lower().rstrip(".") == "localhost":
        return None
    try:
        if ipaddress.ip_address(host).is_loopback:
            return None
    except ValueError:
        pass
    return ("Authentication off. Anyone who can reach this port can control the trainer. / "
            "未启用认证。能连接此端口的设备均可操作训练面板。")


def is_banner_shown() -> bool:
    return _banner_shown


def mark_banner_shown(shown: bool = True) -> None:
    global _banner_shown
    _banner_shown = shown


def emit_fast_startup_banner(
    *, auth_enabled: bool | None = None, tensorboard_state: str | None = None, force: bool = False,
) -> bool:
    """Render Environment + READY banners once via fast zero-torch metadata."""
    if not force and _banner_shown:
        return False

    runtime = read_fast_banner_info(REPO_ROOT)
    host, port = os.environ.get("ANIMA_HOST", "127.0.0.1"), os.environ.get("ANIMA_PORT", "12333")
    url = f"http://{'127.0.0.1' if host in {'0.0.0.0', '::'} else host}:{port}{get_root_path()}/"

    env_ver = os.environ.get("ANIMA_VERSION", "").strip()
    app_ver = env_ver if env_ver and env_ver != "unknown" else (runtime.get("app_version") or "unknown")
    software = [f"App {app_ver}", f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"]
    if runtime.get("torch_version"):
        software.append(f"Torch {runtime['torch_version']}")

    compute = [runtime.get("backend") or "unknown"]
    if gpus := (runtime.get("gpus") or []):
        first = gpus[0]
        gpu_text = f"{first.get('name', '').strip()} {first['memory_gb']} GB".strip() if first.get("memory_gb") else str(first.get("name", "")).strip()
        if gpu_text:
            compute.append(f"{gpu_text} +{len(gpus) - 1}" if len(gpus) > 1 else gpu_text)

    environment = [("Software / 软件", "  |  ".join(software)), ("Compute / 计算", "  |  ".join(compute))]
    if free_disk := os.environ.get("ANIMA_FREE_DISK_GB"):
        environment.append(("Storage / 存储", f"{free_disk} GB free / 可用"))
    if host in {"0.0.0.0", "::"}:
        environment.append(("Network / 网络", f"LAN access enabled on port {port} / 已开放局域网访问"))
    if os.environ.get("ANIMA_FAST_LAUNCH") == "1":
        console_write(style_text("lora-scripts-anima", COLORS["accent"], enabled=supports_color(sys.stdout)) + "\n")
    show_environment(environment)

    if tensorboard_state is None:
        tensorboard_state = "disabled" if os.environ.get("ANIMA_DISABLE_TENSORBOARD") == "1" else "starting"
    authenticated = (os.environ.get("ANIMA_AUTH_DIGEST") is not None) if auth_enabled is None else auth_enabled
    show_ready(
        url, tensorboard_url=url.rstrip("/") + "/tensorboard/" if tensorboard_state != "disabled" else None,
        tensorboard_state=tensorboard_state, access_notice=access_notice(host, authenticated),
        log_path=LOGS_DIR / "anima.log",
    )
    mark_banner_shown(True)
    return True
