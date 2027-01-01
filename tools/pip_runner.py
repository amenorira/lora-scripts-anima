"""Unified isolated pip/uv installer with speed-probed mirror failover and clean progress UI.

Uses Python standard library only so it can run during early bootstrap before
third-party packages are installed.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
import importlib.metadata
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

from tools.network_mirror import (
    ENV_PIP_KEEP_SESSION_TMP,
    IndexCandidate,
    PIP_MAX_SOURCE_ATTEMPTS,
    build_isolated_pip_env,
    cleanup_install_tmp_dir,
    format_selected_source_message,
    format_source_host,
    format_switch_source_message,
    get_cached_pypi_sources,
    get_cached_pytorch_sources,
    invalidate_pip_mirror_cache,
    pytorch_channel_from_url,
    resolve_pypi_sources,
    resolve_pytorch_sources,
)

EmitFn = Callable[[str], None]
ProgressFn = Callable[[dict[str, Any]], None]

_COLORS: dict[str, str] = {
    "cyan": "38;2;77;224;206",
    "green": "38;2;114;219;131",
    "yellow": "38;2;255;209;102",
    "red": "38;2;255;120;120",
    "muted": "38;2;170;180;192",
    "dim": "38;2;120;132;146",
    "text": "38;2;224;230;237",
}
_LOCAL_ERROR_PATTERNS = (
    "no space left on device", "errno 28", "not enough space on the disk", "disk full",
    "permissionerror", "access is denied", "winerror 5", "errno 13",
    "operation not permitted", "externally-managed-environment",
    "is not a supported wheel on this platform",
)
_NETWORK_ERROR_PATTERNS = (
    "timed out", "timeout", "connectionerror", "connection reset", "connection refused",
    "failed to establish a new connection", "temporary failure in name resolution",
    "name or service not known", "getaddrinfo failed", "max retries exceeded",
    "chunkedencodingerror", "incomplete read", "sslerror", "proxyerror",
    "http error 5", "status 50", "status 429", "404 client error",
    "no matching distribution found", "failed to download", "failed to fetch",
)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_DOWNLOADING_RE = re.compile(r"^\s*Downloading\s+(\S+)(?:\s+\(([^)]+)\))?", re.IGNORECASE)
_COLLECTING_RE = re.compile(r"^\s*Collecting\s+([^\s(]+)", re.IGNORECASE)
_PROGRESS_RAW_RE = re.compile(r"^\s*Progress\s+(\d+)\s+of\s+(\d+)\s*$", re.IGNORECASE)
_PROGRESS_BAR_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*([kKMGT]?i?B)\s+"
    r"(\d+(?:\.\d+)?)\s*([kKMGT]?i?B)/s(?:\s+eta\s+([0-9:]+))?",
    re.IGNORECASE,
)
_BAR_GLYPH_RE = re.compile(r"[━╸╺─]{4,}|-{8,}|\|[█▓▒░ ]+\|")
_INSTALLING_RE = re.compile(r"^\s*Installing collected packages:\s*(.+)$", re.IGNORECASE)
_SUCCESS_RE = re.compile(r"^\s*Successfully installed\s+(.+)$", re.IGNORECASE)
_SIZE_UNIT_SCALE = {
    "b": 1.0, "kb": 1e3, "kib": 1024.0, "mb": 1e6, "mib": 1024.0 ** 2,
    "gb": 1e9, "gib": 1024.0 ** 3, "tb": 1e12, "tib": 1024.0 ** 4,
}
_REPO_ROOT = Path(__file__).resolve().parents[1]
_WIN_VT_ENABLED: bool | None = None
_PIP_RAW_SUPPORT_CACHE: dict[str, bool] = {}
_EMPTY_TRANSFER: dict[str, Any] = {"downloaded": 0, "total": 0, "speed": 0.0, "pct": None}


def _env_bool(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def uv_executable() -> str | None:
    return None if _env_bool("ANIMA_NO_UV") else shutil.which("uv")


def _enable_windows_vt() -> bool:
    """Enable Windows console Virtual Terminal processing once and cache the result."""
    global _WIN_VT_ENABLED
    if _WIN_VT_ENABLED is not None:
        return _WIN_VT_ENABLED
    ok = sys.platform != "win32"
    if not ok:
        try:
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetStdHandle.argtypes, k32.GetStdHandle.restype = [wintypes.DWORD], wintypes.HANDLE
            k32.GetConsoleMode.argtypes, k32.GetConsoleMode.restype = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)], wintypes.BOOL
            k32.SetConsoleMode.argtypes, k32.SetConsoleMode.restype = [wintypes.HANDLE, wintypes.DWORD], wintypes.BOOL
            handle = k32.GetStdHandle(wintypes.DWORD(-11))
            mode = wintypes.DWORD(0)
            if handle and handle != wintypes.HANDLE(-1).value and k32.GetConsoleMode(handle, ctypes.byref(mode)):
                ok = bool((mode.value & 0x0004) or k32.SetConsoleMode(handle, mode.value | 0x0004))
        except Exception:
            ok = False
    _WIN_VT_ENABLED = ok
    return ok


def _pip_supports_raw_progress(py_exe: str) -> bool:
    """Return True if target Python's pip is >= 24.1 (supports `--progress-bar raw`)."""
    norm = os.path.normcase(os.path.abspath(py_exe))
    if norm in _PIP_RAW_SUPPORT_CACHE:
        return _PIP_RAW_SUPPORT_CACHE[norm]
    version_text = ""
    try:
        if norm == os.path.normcase(os.path.abspath(sys.executable)):
            version_text = importlib.metadata.version("pip")
        else:
            version_text = subprocess.check_output(
                [py_exe, "-m", "pip", "--version"], stderr=subprocess.DEVNULL, text=True, timeout=5
            )
    except Exception:
        pass
    m = re.search(r"(\d+)\.(\d+)", version_text or "")
    supported = bool(m and (int(m.group(1)), int(m.group(2))) >= (24, 1))
    _PIP_RAW_SUPPORT_CACHE[norm] = supported
    return supported


def _supports_color(stream=None) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    target = sys.stdout if stream is None else stream
    try:
        return bool(target and target.isatty()) and (_enable_windows_vt() if sys.platform == "win32" else True)
    except Exception:
        return False


def terminal_symbols(stream=None) -> dict[str, str]:
    target = sys.stdout if stream is None else stream
    encoding = getattr(target, "encoding", None) or ""
    can_unicode = False
    if encoding:
        try:
            "›✓✗".encode(encoding)
            can_unicode = True
        except (LookupError, UnicodeEncodeError):
            pass
    if can_unicode and sys.platform == "win32":
        can_unicode = any(os.environ.get(k) for k in ("WT_SESSION", "TERM_PROGRAM", "ANSICON", "ConEmuANSI", "TERM"))
    return {"info": "›", "ok": "✓", "warn": "!", "err": "✗"} if can_unicode else {"info": ">", "ok": "OK", "warn": "!", "err": "X"}


def style_console(text: str, color: str, *, enabled: bool | None = None, bold: bool = False) -> str:
    use_color = _supports_color() if enabled is None else enabled
    code = _COLORS.get(color) if use_color else None
    return f"\x1b[{'1;' if bold else ''}{code}m{text}\x1b[0m" if code else text


def format_duration(seconds: float) -> str:
    m, s = divmod(max(0, int(round(seconds))), 60)
    if m >= 60:
        h, m = divmod(m, 60)
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _fmt_si(value: float, total: float = 0.0, *, suffix: str = "") -> str:
    val = max(value, 0.0)
    ref = total if total > 0 else val
    for threshold, unit, fmt in ((1e9, "GB", ".2f"), (1e6, "MB", ".1f"), (1e3, "kB", ".0f"), (1.0, "B", ".0f")):
        if ref >= threshold or threshold == 1.0:
            val_str = f"{val / threshold:{fmt}}"
            return f"{val_str}/{total / threshold:{fmt}} {unit}{suffix}" if total > 0 else f"{val_str} {unit}{suffix}"
    return f"{val:.0f} B{suffix}"


def _short_package_name(raw: str) -> str:
    token = raw.strip().rsplit("/", 1)[-1].split("#", 1)[0]
    if token.lower().endswith(".whl"):
        return token.split("-", 1)[0].replace("_", "-")
    if token.lower().endswith((".tar.gz", ".zip", ".tgz")):
        stem = re.sub(r"\.(?:tar\.gz|tgz|zip)$", "", token, flags=re.IGNORECASE)
        return re.split(r"-\d", stem, maxsplit=1)[0].replace("_", "-")
    return re.split(r"[<>=!~;\[\s]", token, maxsplit=1)[0]


_KIND_STYLE = {
    "info": ("›", "cyan"),
    "ok": ("✓", "green"),
    "warn": ("!", "yellow"),
    "err": ("✗", "red"),
}


def _emit_mirror_line(kind: str, text: str, *, emit: EmitFn | None = None, is_error: bool = False) -> None:
    prefix, color = _KIND_STYLE.get(kind, ("›", "cyan"))
    if emit is not None:
        emit(f"{prefix} {text}")
        return
    stream = sys.stderr if is_error else sys.stdout
    use_color = _supports_color(stream)
    lead = style_console(terminal_symbols(stream).get(kind, ">"), color, enabled=use_color)
    body = style_console(text, "red", enabled=use_color) if kind == "err" else text
    print(f"  {lead} {body}", file=stream, flush=True)


def is_non_retryable_local_error(output_tail: str) -> bool:
    lower = (output_tail or "").lower()
    return any(p in lower for p in _LOCAL_ERROR_PATTERNS)


def _looks_like_network_or_index_error(output_tail: str) -> bool:
    lower = (output_tail or "").lower()
    return any(p in lower for p in _NETWORK_ERROR_PATTERNS)


def _strip_index_flags(args: Sequence[str]) -> tuple[list[str], str | None, str | None, bool]:
    cleaned: list[str] = []
    explicit_index = explicit_extra = None
    no_index = False
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--no-index":
            no_index = True
            cleaned.append(arg)
        elif arg in ("-i", "--index-url", "--pypi-url") and i + 1 < len(args):
            explicit_index, i = args[i + 1], i + 1
        elif arg.startswith(("--index-url=", "--pypi-url=")):
            explicit_index = arg.split("=", 1)[1]
        elif arg == "--extra-index-url" and i + 1 < len(args):
            explicit_extra, i = args[i + 1], i + 1
        elif arg.startswith("--extra-index-url="):
            explicit_extra = arg.split("=", 1)[1]
        else:
            cleaned.append(arg)
        i += 1
    return cleaned, explicit_index, explicit_extra, no_index


def _ensure_pip_progress_bar(args: Sequence[str], *, bar_mode: str = "on") -> list[str]:
    out: list[str] = []
    has_quiet = any(a in ("-q", "--quiet") or a.startswith("-qq") for a in args)
    has_bar = False
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--progress-bar" and i + 1 < len(args):
            val, i, has_bar = args[i + 1], i + 1, True
            out.extend(["--progress-bar", bar_mode if val == "on" else val])
        elif a.startswith("--progress-bar="):
            val, has_bar = a.split("=", 1)[1], True
            out.append(f"--progress-bar={bar_mode if val == 'on' else val}")
        else:
            out.append(a)
        i += 1
    if not has_quiet and not has_bar:
        out.extend(["--progress-bar", bar_mode])
    return out


def build_uv_pip_command(
    uv_bin: str,
    arguments: Sequence[str],
    *,
    python_executable: str | None = None,
    index_url: str | None = None,
    extra_index_url: str | None = None,
) -> list[str] | None:
    """Translate pip install/uninstall args to an isolated `uv pip` command."""
    if not arguments or arguments[0] not in {"install", "uninstall"}:
        return None
    subcmd = arguments[0]
    rest: list[str] = []
    if subcmd == "uninstall":
        rest = [a for a in arguments[1:] if a not in {"-y", "--yes"}]
    else:
        i = 1
        while i < len(arguments):
            a = arguments[i]
            if a in ("--upgrade-strategy", "--progress-bar"):
                i += 2
                continue
            if not a.startswith(("--upgrade-strategy=", "--progress-bar=")):
                rest.append("--no-cache" if a == "--no-cache-dir" else a)
            i += 1

    cmd = [uv_bin, "pip", subcmd, "--no-config", "--python", python_executable or sys.executable]
    if subcmd == "install":
        if not any(a == "--link-mode" or a.startswith("--link-mode=") for a in rest):
            cmd.extend(["--link-mode", "copy"])
        if index_url and "--index-url" not in rest and "-i" not in rest:
            cmd.extend(["--index-url", index_url])
        if extra_index_url and "--extra-index-url" not in rest:
            cmd.extend(["--extra-index-url", extra_index_url])
        eff = cmd + rest
        if ("--index-url" in eff or "-i" in eff) and "--extra-index-url" in eff and "--index-strategy" not in eff:
            cmd.extend(["--index-strategy", "unsafe-best-match"])
    return cmd + rest


def _pair_dual_candidates(
    primary: Sequence[IndexCandidate],
    secondary: Sequence[IndexCandidate],
    *,
    limit: int = PIP_MAX_SOURCE_ATTEMPTS,
) -> list[tuple[IndexCandidate, IndexCandidate]]:
    """Build up to *limit* progressive (primary, secondary) pairs with dual-official safety net."""
    if not primary or not secondary or limit <= 0:
        return []
    pairs: list[tuple[IndexCandidate, IndexCandidate]] = []
    seen: set[tuple[str, str]] = set()

    def _add(p: IndexCandidate, s: IndexCandidate) -> None:
        if (p.url, s.url) not in seen and len(pairs) < limit:
            seen.add((p.url, s.url))
            pairs.append((p, s))

    _add(primary[0], secondary[0])
    if len(primary) > 1:
        _add(primary[1], secondary[0])
    elif len(secondary) > 1:
        _add(primary[0], secondary[1])

    p_off = next((c for c in primary if c.is_official), None)
    s_off = next((c for c in secondary if c.is_official), None)
    if p_off is not None or s_off is not None:
        _add(p_off or primary[min(2, len(primary) - 1)], s_off or secondary[min(1, len(secondary) - 1)])

    for step in range(1, max(len(primary), len(secondary))):
        _add(primary[min(step, len(primary) - 1)], secondary[min(step, len(secondary) - 1)])
    for p in primary:
        for s in secondary:
            _add(p, s)
            if len(pairs) >= limit:
                return pairs
    return pairs


class _PipProgressParser:
    """Stateful parser turning pip output lines into structured progress and compact status."""

    def __init__(self, *, source_host: str = "") -> None:
        self.source_host = source_host
        self.stage = "connecting"
        self.download_count = self.install_total = 0
        self.current_pkg = self.eta = self.size_label = self.speed_label = ""
        self.downloaded_bytes = self.total_bytes = self.speed_bps = self._dl_started = 0.0
        self.pct: int | None = None
        self.installed_names: list[str] = []
        self.already_satisfied = self._in_metadata = False

    def feed(self, raw_line: str) -> tuple[bool, dict[str, Any] | None]:
        clean = _ANSI_ESCAPE_RE.sub("", raw_line).strip()
        if not clean:
            return True, None

        if m := _PROGRESS_RAW_RE.match(clean):
            if self._in_metadata:
                return True, None
            cur_b, tot_b = float(m.group(1)), float(m.group(2))
            now = time.monotonic()
            if self._dl_started <= 0.0 or cur_b == 0.0:
                self._dl_started = now
            self.stage = "downloading"
            self.downloaded_bytes, self.total_bytes = cur_b, tot_b
            self.speed_bps = cur_b / max(now - self._dl_started, 1e-3) if cur_b > 0 else 0.0
            self.pct = min(100, int(cur_b * 100 / tot_b)) if tot_b > 0 else None
            self.size_label = _fmt_si(cur_b, tot_b)
            self.speed_label = _fmt_si(self.speed_bps, suffix="/s") if self.speed_bps > 0 else ""
            self.eta = format_duration((tot_b - cur_b) / self.speed_bps) if tot_b > cur_b and self.speed_bps > 0 else ""
            return True, self._snapshot()

        if m := _PROGRESS_BAR_RE.search(clean):
            if self._in_metadata:
                return True, None
            cur_val, tot_val, unit, spd_val, spd_unit, eta = m.groups()
            self.stage = "downloading"
            self.downloaded_bytes = float(cur_val) * _SIZE_UNIT_SCALE.get(unit.lower(), 1.0)
            self.total_bytes = float(tot_val) * _SIZE_UNIT_SCALE.get(unit.lower(), 1.0)
            self.speed_bps = float(spd_val) * _SIZE_UNIT_SCALE.get(spd_unit.lower(), 1.0)
            self.eta, self.size_label, self.speed_label = eta or "", f"{cur_val}/{tot_val} {unit}", f"{spd_val} {spd_unit}/s"
            self.pct = min(100, int(self.downloaded_bytes * 100 / self.total_bytes)) if self.total_bytes > 0 else 0
            return True, self._snapshot()

        if _BAR_GLYPH_RE.search(clean):
            return True, None

        if m := _DOWNLOADING_RE.match(clean):
            target = m.group(1)
            self._in_metadata = target.lower().endswith(".metadata")
            if self._in_metadata:
                return False, None
            self.stage = "downloading"
            self.download_count += 1
            self.current_pkg = _short_package_name(target)
            self.downloaded_bytes = self.total_bytes = self.speed_bps = 0.0
            self.eta = self.speed_label = ""
            self.pct, self.size_label, self._dl_started = None, m.group(2) or "", time.monotonic()
            return False, self._snapshot()

        if m := _COLLECTING_RE.match(clean):
            if self.stage == "connecting":
                self.current_pkg = _short_package_name(m.group(1))
                return False, self._snapshot()
            return False, None

        if m := _INSTALLING_RE.match(clean):
            self.stage = "installing"
            self.install_total = len([p for p in m.group(1).split(",") if p.strip()])
            return False, self._snapshot()

        if m := _SUCCESS_RE.match(clean):
            self.installed_names = [p.strip() for p in m.group(1).split() if p.strip()]
            self.stage = "installed"
            return False, self._snapshot()

        if clean.lower().startswith("requirement already satisfied:"):
            self.already_satisfied = True
        return False, None

    def _snapshot(self) -> dict[str, Any]:
        ev: dict[str, Any] = {"stage": self.stage, **_EMPTY_TRANSFER}
        if self.source_host:
            ev["source"] = self.source_host
        if self.current_pkg:
            ev["package"] = self.current_pkg
        if self.download_count:
            ev["download_index"] = self.download_count
        if self.stage == "downloading" and self.total_bytes > 0:
            ev.update({"downloaded": int(self.downloaded_bytes), "total": int(self.total_bytes), "speed": self.speed_bps, "pct": self.pct})
            if self.eta:
                ev["eta"] = self.eta
        if self.install_total:
            ev["package_count"] = self.install_total
        return ev

    def compact_status_line(self, elapsed_s: float) -> str:
        if self.stage == "installing":
            count = f"{self.install_total} packages" if self.install_total > 1 else (self.current_pkg or "packages")
            return f"Installing {count}...  ({format_duration(elapsed_s)})"
        if self.stage == "downloading":
            idx_part = f"(#{self.download_count}) " if self.download_count > 1 else ""
            parts = [f"Downloading {idx_part}{self.current_pkg or 'package'}", self.size_label, self.speed_label]
            if self.eta:
                parts.append(f"eta {self.eta}")
            return "  ".join(p for p in parts if p)
        return f"Resolving {self.current_pkg or 'dependencies'}...  ({format_duration(elapsed_s)})"

    def compact_done_summary(self, elapsed_s: float) -> str:
        dur = f"({format_duration(elapsed_s)})"
        n = len(self.installed_names)
        if 1 <= n <= 3:
            return f"{', '.join(self.installed_names)} installed  {dur}"
        if n > 3:
            return f"{n} packages installed  {dur}"
        return f"Already satisfied  {dur}" if self.already_satisfied else f"Done  {dur}"


def _iter_process_segments(stream) -> Any:
    """Yield decoded text segments split on CR or LF from a binary pipe."""
    buf = bytearray()
    read_fn = getattr(stream, "read1", stream.read)
    while chunk := read_fn(4096):
        buf.extend(chunk)
        parts = re.split(rb"\r\n|\r|\n", bytes(buf))
        buf[:] = parts.pop()
        for seg in parts:
            if seg:
                yield seg.decode("utf-8", errors="replace")
    if buf:
        yield buf.decode("utf-8", errors="replace")


def _is_interactive_tty() -> bool:
    try:
        return bool(sys.stdout and sys.stderr and sys.stdout.isatty() and sys.stderr.isatty())
    except Exception:
        return False


def _exec_command(
    command: list[str],
    *,
    env: dict[str, str],
    emit: EmitFn | None = None,
    on_progress: ProgressFn | None = None,
    source_host: str = "",
    compact: bool = False,
    passthrough_tty: bool = False,
    timeout: float | None = None,
) -> tuple[int, str]:
    """Execute a pip/uv command with parsed progress (emit/compact), live TTY passthrough, or pipe passthrough."""
    run_env = {**env, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    if passthrough_tty and emit is None and not compact and _is_interactive_tty():
        if sys.platform == "win32":
            _enable_windows_vt()
        try:
            proc_res = subprocess.run(command, env=run_env, check=False, timeout=timeout)
            return proc_res.returncode, ""
        except OSError as exc:
            msg = f"[ERROR] {exc}"
            _emit_mirror_line("err", msg, emit=emit, is_error=True)
            return -1, msg

    started = time.monotonic()
    has_inline = False

    try:
        with subprocess.Popen(command, env=run_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
            assert proc.stdout is not None
            if emit is not None or compact:
                parser = _PipProgressParser(source_host=source_host)
                tail_lines: list[str] = []
                last_update = 0.0
                sym_info = terminal_symbols(sys.stdout)["info"] if compact else ""
                color_ok = _supports_color(sys.stdout) if compact else False
                for seg in _iter_process_segments(proc.stdout):
                    is_bar, event = parser.feed(seg)
                    if not is_bar:
                        clean_line = _ANSI_ESCAPE_RE.sub("", seg).rstrip()
                        if clean_line:
                            if emit is not None:
                                emit(clean_line)
                            tail_lines.append(clean_line)
                            del tail_lines[:-80]
                    now = time.monotonic()
                    if emit is not None and event is not None and on_progress is not None:
                        if (not is_bar) or (now - last_update >= 0.15) or event.get("pct") == 100:
                            last_update = now
                            on_progress(event)
                    elif compact and ((event is not None and (not is_bar or now - last_update >= 0.10)) or (not has_inline and now - started >= 0.15)):
                        last_update = now
                        text = parser.compact_status_line(now - started)
                        max_body = max(20, shutil.get_terminal_size((100, 24)).columns - 6)
                        shown = text if len(text) <= max_body else (text[: max_body - 3] + "...")
                        sys.stdout.write(f"\r\x1b[2K  {style_console(sym_info, 'cyan', enabled=color_ok)} {shown}")
                        sys.stdout.flush()
                        has_inline = True
                code = proc.wait(timeout=timeout)
                tail_text = "\n".join(tail_lines)
            else:
                tail_buf = bytearray()
                read_fn = getattr(proc.stdout, "read1", proc.stdout.read)
                out_buf = getattr(sys.stdout, "buffer", None)
                while chunk := read_fn(4096):
                    if out_buf is not None:
                        out_buf.write(chunk)
                        out_buf.flush()
                    else:
                        sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                        sys.stdout.flush()
                    tail_buf.extend(chunk)
                    del tail_buf[:-16384]
                code = proc.wait(timeout=timeout)
                tail_text = tail_buf.decode("utf-8", errors="replace")
    except OSError as exc:
        msg = f"[ERROR] {exc}"
        _emit_mirror_line("err", msg, emit=emit, is_error=True)
        return -1, msg
    finally:
        if compact and has_inline:
            sys.stdout.write("\r\x1b[2K")
            sys.stdout.flush()

    if compact:
        if code == 0:
            _emit_mirror_line("ok", parser.compact_done_summary(time.monotonic() - started))
        else:
            for line in tail_lines[-40:]:
                print(f"    {line}", file=sys.stderr, flush=True)
    return code, tail_text


def _can_prompt_interactive(interactive: bool) -> bool:
    if not interactive or _env_bool("ANIMA_NONINTERACTIVE"):
        return False
    try:
        return bool(sys.stdin and sys.stdin.isatty())
    except Exception:
        return False


def _prompt_reprobe_retry() -> bool:
    use_color = _supports_color(sys.stdout)
    print(f"  {style_console('1.', 'cyan', enabled=use_color)} Re-probe and retry / 重新测速并重试", flush=True)
    print(f"  {style_console('2.', 'muted', enabled=use_color)} Exit / 退出", flush=True)
    while True:
        try:
            raw = input("Enter option (1/2, default 1) / 请输入选项（1/2，默认 1）：").strip()
        except (EOFError, KeyboardInterrupt):
            print("", flush=True)
            return False
        if raw in ("", "1"):
            return True
        if raw == "2":
            return False


def _resolve_index_with_notice(
    label: str,
    get_cached: Callable[[], list[IndexCandidate] | None],
    resolve_fn: Callable[[bool], list[IndexCandidate]],
    *,
    force_refresh: bool = False,
    emit: EmitFn | None = None,
    on_progress: ProgressFn | None = None,
) -> list[IndexCandidate]:
    if not force_refresh and (cached := get_cached()) is not None:
        if on_progress is not None and cached:
            on_progress({"stage": "connecting", "source": format_source_host(cached[0].url), **_EMPTY_TRANSFER})
        return cached
    if on_progress is not None:
        on_progress({"stage": "probing", "source": "", **_EMPTY_TRANSFER})
    _emit_mirror_line("info", f"Selecting {label} source / 正在检测最快的 {label} 下载源...", emit=emit)
    candidates = resolve_fn(force_refresh)
    if candidates:
        _emit_mirror_line("info", format_selected_source_message(label, candidates[0]), emit=emit)
        if on_progress is not None:
            on_progress({"stage": "connecting", "source": format_source_host(candidates[0].url), **_EMPTY_TRANSFER})
    return candidates


def _emit_error(
    en_line: str,
    zh_line: str,
    *,
    emit: EmitFn | None = None,
    on_progress: ProgressFn | None = None,
    error_code: str = "",
) -> None:
    if emit is not None:
        _emit_mirror_line("err", f"{en_line} / {zh_line}", emit=emit, is_error=True)
    else:
        _emit_mirror_line("err", en_line, is_error=True)
        print(f"    {zh_line}", file=sys.stderr, flush=True)
    if on_progress is not None:
        payload: dict[str, Any] = {"stage": "error", "error_summary": f"{en_line} / {zh_line}", **_EMPTY_TRANSFER}
        if error_code:
            payload["error_code"] = error_code
        on_progress(payload)


def prepare_pypi_sources(*, interactive: bool = False, emit: EmitFn | None = None) -> bool:
    """Probe and cache PyPI sources upfront; optionally prompt to retry if all unreachable."""
    force_refresh = False
    while True:
        if _resolve_index_with_notice(
            "PyPI", get_cached_pypi_sources, lambda fr: resolve_pypi_sources(force_refresh=fr),
            force_refresh=force_refresh, emit=emit,
        ):
            return True
        _emit_error(
            "All PyPI sources are unreachable. Check your network connection.",
            "所有 PyPI 源均无法连接，请检查网络连接。",
            emit=emit, error_code="environmentInstallAllSourcesUnreachable",
        )
        if _can_prompt_interactive(interactive) and _prompt_reprobe_retry():
            invalidate_pip_mirror_cache()
            force_refresh = True
            continue
        return False


def _run_install_attempt(
    cmd_args: Sequence[str],
    *,
    py_exe: str,
    env: dict[str, str],
    uv_bin: str | None,
    index_url: str | None,
    extra_index_url: str | None,
    source_host: str,
    allow_network_uv_fallback: bool,
    use_compact: bool,
    emit: EmitFn | None,
    on_progress: ProgressFn | None,
    timeout: float | None,
) -> tuple[int, bool]:
    """Run one attempt (uv -> pip fallback when appropriate); return (exit_code, is_local_error)."""
    bar_mode = "raw" if ((emit is not None or use_compact) and _pip_supports_raw_progress(py_exe)) else "on"
    pip_cmd = [py_exe, "-m", "pip", *_ensure_pip_progress_bar(cmd_args, bar_mode=bar_mode)]
    if uv_bin and (
        uv_cmd := build_uv_pip_command(
            uv_bin, cmd_args, python_executable=py_exe, index_url=index_url, extra_index_url=extra_index_url
        )
    ):
        code, tail = _exec_command(
            uv_cmd,
            env=env,
            emit=emit,
            on_progress=on_progress,
            source_host=source_host,
            compact=False,
            passthrough_tty=(emit is None),
            timeout=timeout,
        )
        if code == 0 or is_non_retryable_local_error(tail):
            return code, (code != 0)
        if not allow_network_uv_fallback and _looks_like_network_or_index_error(tail):
            return code, False
        _emit_mirror_line("warn", "uv pip failed; falling back to pip / uv 执行失败，回退到 pip", emit=emit)

    code, tail = _exec_command(
        pip_cmd, env=env, emit=emit, on_progress=on_progress, source_host=source_host, compact=use_compact, timeout=timeout
    )
    return code, (code != 0 and is_non_retryable_local_error(tail))


def run_pip_install(
    pip_args: Sequence[str],
    *,
    python_executable: str | None = None,
    pytorch_channel: str | None = None,
    pytorch_mode: str | None = None,
    pytorch_required: Sequence[tuple[str, str]] = (),
    use_uv: bool = True,
    interactive: bool = False,
    max_attempts: int = PIP_MAX_SOURCE_ATTEMPTS,
    emit: EmitFn | None = None,
    on_progress: ProgressFn | None = None,
    compact: bool | None = None,
    cleanup_on_success: bool | None = None,
    timeout: float | None = None,
) -> int:
    """Run `pip install` (with optional `uv`) using isolated env, project-local tmp, and bounded failover."""
    py_exe = python_executable or sys.executable
    raw_args = list(pip_args[1:] if pip_args and pip_args[0] == "install" else pip_args)
    cleaned, explicit_index, explicit_extra, no_index = _strip_index_flags(raw_args)
    use_compact = False if emit is not None else (
        bool(compact) if compact is not None else (not _env_bool("ANIMA_VERBOSE_PIP")) and _supports_color(sys.stdout)
    )

    def _finish_ok() -> int:
        if cleanup_on_success is True or (cleanup_on_success is None and not _env_bool(ENV_PIP_KEEP_SESSION_TMP)):
            cleanup_install_tmp_dir()
        return 0

    ch, mode = pytorch_channel, pytorch_mode
    if ch is None and not no_index:
        if explicit_index and (found := pytorch_channel_from_url(explicit_index)):
            ch, mode, explicit_index, explicit_extra = found, mode or ("primary_index" if explicit_extra else "index_only"), None, None
        elif not explicit_index and explicit_extra and (found := pytorch_channel_from_url(explicit_extra)):
            ch, mode, explicit_extra = found, mode or "extra_index", None
    if ch and not mode:
        mode = "extra_index"

    if no_index or (explicit_index and ch is None):
        cmd_args = ["install", *(("--index-url", explicit_index) if explicit_index else ()), *(("--extra-index-url", explicit_extra) if explicit_extra else ()), *cleaned]
        code, _ = _run_install_attempt(
            cmd_args, py_exe=py_exe, env=build_isolated_pip_env(),
            uv_bin=uv_executable() if (use_uv and not no_index) else None,
            index_url=None, extra_index_url=None,
            source_host=format_source_host(explicit_index) if explicit_index else "",
            allow_network_uv_fallback=True, use_compact=use_compact, emit=emit, on_progress=on_progress, timeout=timeout,
        )
        return _finish_ok() if code == 0 else code

    limit, force_refresh = max(1, int(max_attempts)), False
    while True:
        need_pypi = not (ch and mode == "index_only")
        need_pt = bool(ch and mode in ("index_only", "extra_index", "primary_index"))
        pypi_cands = _resolve_index_with_notice(
            "PyPI", get_cached_pypi_sources, lambda fr: resolve_pypi_sources(force_refresh=fr),
            force_refresh=force_refresh, emit=emit, on_progress=on_progress,
        ) if need_pypi else []
        pt_cands = _resolve_index_with_notice(
            f"PyTorch ({ch})",
            lambda: get_cached_pytorch_sources(ch or "", required_packages=pytorch_required),
            lambda fr: resolve_pytorch_sources(ch or "", required_packages=pytorch_required, force_refresh=fr),
            force_refresh=force_refresh, emit=emit, on_progress=on_progress,
        ) if (need_pt and (not need_pypi or pypi_cands)) else []

        unreachable = "PyPI" if (need_pypi and not pypi_cands) else (f"PyTorch ({ch})" if (need_pt and not pt_cands) else None)
        if unreachable is not None:
            _emit_error(
                f"All {unreachable} sources are unreachable. Check your network connection.",
                f"所有 {unreachable} 源均无法连接，请检查网络连接。",
                emit=emit, on_progress=on_progress, error_code="environmentInstallAllSourcesUnreachable",
            )
            if _can_prompt_interactive(interactive) and _prompt_reprobe_retry():
                invalidate_pip_mirror_cache()
                force_refresh = True
                continue
            return 1

        if need_pt and need_pypi:
            pairs = _pair_dual_candidates(pt_cands, pypi_cands, limit=limit)
            attempts = [(pt.url, py.url) if mode == "primary_index" else (py.url, pt.url) for pt, py in pairs]
        elif need_pt:
            attempts = [(c.url, None) for c in pt_cands[:limit]]
        else:
            attempts = [(c.url, explicit_extra) for c in pypi_cands[:limit]]

        last_code, local_error, uv_bin, total = 1, False, uv_executable() if use_uv else None, len(attempts)
        for idx, (idx_url, extra_url) in enumerate(attempts):
            active_host = format_source_host(extra_url if (mode == "extra_index" and extra_url) else (idx_url or extra_url or ""))
            if idx > 0:
                prev = attempts[idx - 1]
                prev_host = " + ".join(format_source_host(p) for p, n in zip(prev, (idx_url, extra_url)) if p != n and p) or format_source_host(prev[0] or prev[1] or "default")
                next_host = " + ".join(format_source_host(n) for p, n in zip(prev, (idx_url, extra_url)) if p != n and n) or format_source_host(idx_url or extra_url or "default")
                _emit_mirror_line("warn", format_switch_source_message(prev_host, next_host, idx + 1, total), emit=emit)
                if on_progress is not None:
                    on_progress({"stage": "retrying", "source": next_host, "attempt": idx + 1, "total_attempts": total, **_EMPTY_TRANSFER})
            elif on_progress is not None and active_host:
                on_progress({"stage": "connecting", "source": active_host, **_EMPTY_TRANSFER})

            code, is_local = _run_install_attempt(
                ["install", *cleaned], py_exe=py_exe,
                env=build_isolated_pip_env(index_url=idx_url, extra_index_url=extra_url),
                uv_bin=uv_bin if idx == 0 else None, index_url=idx_url, extra_index_url=extra_url,
                source_host=active_host, allow_network_uv_fallback=(total == 1),
                use_compact=use_compact, emit=emit, on_progress=on_progress, timeout=timeout,
            )
            if code == 0:
                return _finish_ok()
            last_code = code
            if is_local:
                local_error = True
                break

        if local_error:
            _emit_error(
                "Installation stopped: local disk full or permission denied.",
                "检测到本地磁盘空间不足或权限受限，已停止安装。",
                emit=emit, on_progress=on_progress, error_code="environmentInstallLocalStorageError",
            )
            return last_code

        invalidate_pip_mirror_cache()
        _emit_error(
            f"Package installation failed after trying {total} source(s). Check your network connection.",
            f"已尝试 {total} 个下载源均安装失败，请检查网络连接。",
            emit=emit, on_progress=on_progress, error_code="environmentInstallAllRetriesFailed",
        )
        if _can_prompt_interactive(interactive) and _prompt_reprobe_retry():
            force_refresh = True
            continue
        return last_code


def cleanup_install_caches(*, include_rocm_wheels: bool = False) -> None:
    """Delete project-local pip/uv temp caches (and optionally installed ROCm wheel cache)."""
    cleanup_install_tmp_dir()
    if include_rocm_wheels and (rocm_cache := _REPO_ROOT / "cache" / "rocm_wheels").exists():
        shutil.rmtree(rocm_cache, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("Usage: python -m tools.pip_runner <prepare|install|cleanup> [options] [-- pip_args...]", file=sys.stderr)
        return 2
    subcmd, rest = args[0], args[1:]
    if subcmd == "prepare":
        return 0 if prepare_pypi_sources(interactive="--interactive" in rest) else 1
    if subcmd == "cleanup":
        cleanup_install_caches(include_rocm_wheels="--include-rocm" in rest)
        return 0
    if subcmd == "install":
        interactive, use_uv = False, True
        for i, tok in enumerate(rest):
            if tok == "--":
                return run_pip_install(rest[i + 1 :], use_uv=use_uv, interactive=interactive)
            if tok == "--interactive":
                interactive = True
            elif tok == "--no-uv":
                use_uv = False
            else:
                return run_pip_install(rest[i:], use_uv=use_uv, interactive=interactive)
        return run_pip_install([], use_uv=use_uv, interactive=interactive)
    print(f"Unknown command: {subcmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
