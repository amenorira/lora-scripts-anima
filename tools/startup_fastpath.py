"""Zero-subprocess startup fastpath: environment fingerprint cache, timing, and banner info.

Pure standard library; reuses ``tools.runtime_profiles`` as the single source of
truth for GPU probing, torch wheel tag parsing, site-packages, and dist-info reading.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import threading
import time

FAST_FALLBACK_EXIT_CODE = 24

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCHEMA_VERSION = 2
_ENV_CACHE = "startup_env_ok.json"
_GIT_CACHE = "git_version.json"
_CMD_TIME_RE = re.compile(r"^\s*(\d{1,2})[:.](\d{2})[:.](\d{2})(?:[.,](\d{1,3}))?\s*$")
_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_BACKEND_LABELS = {"cuda": "CUDA", "rocm": "ROCm", "cpu": "CPU"}
_WATCHED_FILES = (
    ("requirements_txt", ("requirements.txt",)),
    ("runtime_profiles_py", ("tools", "runtime_profiles.py")),
    ("ensure_runtime_py", ("tools", "ensure_runtime.py")),
    ("launch_utils_py", ("backend", "launch_utils.py")),
)


def _resolve_root(root: Path | str | None = None) -> Path:
    return _REPO_ROOT if root is None else Path(root).resolve()


def _cache_path(filename: str, root: Path | str | None = None) -> Path:
    if root is not None and Path(root).resolve() != _REPO_ROOT:
        return Path(root).resolve() / "cache" / filename
    raw = os.environ.get("ANIMA_CACHE_DIR", "").strip()
    if not raw:
        return _REPO_ROOT / "cache" / filename
    p = Path(raw).expanduser()
    return Path(os.path.normpath(str(p if p.is_absolute() else _REPO_ROOT / p))) / filename


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return ""


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def parse_startup_started_at() -> float:
    """Resolve launcher start wall-clock epoch seconds from env vars."""
    now = time.time()
    if raw_epoch := (os.environ.get("ANIMA_STARTUP_STARTED_AT") or "").strip():
        try:
            if (parsed := float(raw_epoch)) > 0:
                return parsed
        except ValueError:
            pass
    if match := _CMD_TIME_RE.match(os.environ.get("ANIMA_STARTUP_CMD_TIME") or ""):
        h, m, s = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if 0 <= h <= 23 and 0 <= m <= 59 and 0 <= s <= 59:
            frac = float(f"0.{match.group(4)}") if match.group(4) else 0.0
            lt = time.localtime(now)
            ts = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, h, m, s, lt.tm_wday, lt.tm_yday, -1)) + frac
            if ts - now > 3600.0:
                ts -= 86400.0
            return min(ts, now)
    return now


def _current_venv_root(root: Path) -> Path:
    from tools.runtime_profiles import is_venv_python, venv_root_for_python

    return venv_root_for_python(sys.executable) if is_venv_python() else (root / "venv")


def read_package_version(package_name: str, *, allow_importlib_fallback: bool = False) -> str | None:
    """Read installed wheel version from .dist-info/METADATA without importing importlib.metadata."""
    from tools.runtime_profiles import _read_dist_info_version, site_packages_for_venv

    norm = package_name.strip().lower()
    prefixes = tuple(dict.fromkeys((norm.replace("-", "_"), norm.replace("_", "-"))))
    for sp in site_packages_for_venv():
        for prefix in prefixes:
            if version := _read_dist_info_version(sp, prefix):
                return version
    if allow_importlib_fallback:
        try:
            import importlib.metadata
            return importlib.metadata.version(package_name)
        except Exception:
            return None
    return None


def read_git_head_sha(root: Path | str | None = None) -> str | None:
    """Resolve current Git HEAD SHA directly from .git files (< 0.2 ms)."""
    resolved = _resolve_root(root)
    dot_git = resolved / ".git"
    if dot_git.is_dir():
        git_dir = dot_git
    elif dot_git.is_file() and (first := _read_text(dot_git)).lower().startswith("gitdir:"):
        raw = Path(first.split(":", 1)[1].strip())
        git_dir = raw if raw.is_absolute() else (resolved / raw).resolve()
    else:
        return None
    head = _read_text(git_dir / "HEAD")
    if not head.startswith("ref:"):
        return head.lower() if _HEX_SHA_RE.match(head) else None
    ref_name = head.split(":", 1)[1].strip()
    if _HEX_SHA_RE.match(sha := _read_text(git_dir / Path(*ref_name.split("/")))):
        return sha.lower()
    for line in _read_text(git_dir / "packed-refs").splitlines():
        if line and not line.startswith(("#", "^")):
            obj_sha, _, name = line.partition(" ")
            if name.strip() == ref_name and _HEX_SHA_RE.match(obj_sha.strip()):
                return obj_sha.strip().lower()
    return None


def _version_matches_file(version: str, ver_file: str) -> bool:
    """检查 git describe / 缓存版本号的前缀是否与仓库根目录 VERSION 一致。"""
    clean_file = ver_file.strip().lstrip("v")
    if not clean_file:
        return True
    expected = f"v{clean_file}"
    return version == expected or version.startswith(f"{expected}-")


def reconcile_git_version(root: Path | str | None, git_ver: str) -> str:
    """以仓库 VERSION 文件为权威底线校准 git describe 结果（兼容 --no-tags 与浅克隆）。"""
    resolved = _resolve_root(root)
    clean = (git_ver or "").strip()
    ver_file = _read_text(resolved / "VERSION")
    if clean and clean != "<none>" and _version_matches_file(clean, ver_file):
        return clean
    head_sha = read_git_head_sha(resolved)
    if ver_file:
        expected = f"v{ver_file.lstrip('v')}"
        return f"{expected}-g{head_sha[:8]}" if head_sha else expected
    return f"commit {head_sha[:8]}" if head_sha else "dev"


def read_cached_git_version(root: Path | str | None = None) -> str | None:
    """Return cached exact git describe version if HEAD SHA and VERSION still match."""
    resolved = _resolve_root(root)
    head_sha = read_git_head_sha(resolved)
    data = _read_json(_cache_path(_GIT_CACHE, resolved)) if head_sha else None
    if data and data.get("git_head_sha") == head_sha:
        ver = str(data.get("app_version") or "").strip()
        ver_file = _read_text(resolved / "VERSION")
        if ver and ver != "<none>" and _version_matches_file(ver, ver_file):
            return ver
    return None


def record_git_version_cache(root: Path | str | None, version: str) -> None:
    clean = (version or "").strip()
    if clean and clean != "<none>" and (head_sha := read_git_head_sha(root)):
        try:
            _atomic_write_json(_cache_path(_GIT_CACHE, root), {"git_head_sha": head_sha, "app_version": clean})
        except OSError:
            pass


def read_fast_app_version(root: Path | str | None = None) -> str:
    resolved = _resolve_root(root)
    ver_file = _read_text(resolved / "VERSION")
    if not (resolved / ".git").exists():
        return f"v{ver_file}" if ver_file else "dev"
    if cached := read_cached_git_version(root):
        return cached
    head_sha = read_git_head_sha(resolved)
    if ver_file and head_sha:
        return f"v{ver_file}-g{head_sha[:8]}"
    return f"v{ver_file}" if ver_file else (f"commit {head_sha[:8]}" if head_sha else "dev")


def _file_stat_sig(path: Path) -> dict[str, int] | None:
    try:
        st = path.stat()
        return {"mtime_ns": st.st_mtime_ns, "size": st.st_size}
    except OSError:
        return None


def _compute_env_fingerprint(root: Path) -> dict | None:
    if not (sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32):
        return None
    from tools.runtime_profiles import VENV_PROFILE_MARKER, probe_fast_host_gpus, site_packages_for_venv

    sp_dirs = site_packages_for_venv()
    try:
        sp_mtime_ns = sp_dirs[0].stat().st_mtime_ns if sp_dirs else None
    except OSError:
        return None
    marker_path = _current_venv_root(root) / VENV_PROFILE_MARKER
    if sp_mtime_ns is None or not marker_path.is_file():
        return None
    import hashlib
    try:
        marker_sha = hashlib.sha256(marker_path.read_bytes()).hexdigest()
    except OSError:
        return None

    vendors = sorted({g["vendor"] for g in probe_fast_host_gpus() if g.get("vendor") and g["vendor"] != "other"})
    fp: dict = {
        "schema_version": _SCHEMA_VERSION,
        "python_executable": os.path.normcase(os.path.abspath(sys.executable)),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "site_packages_mtime_ns": sp_mtime_ns,
        "venv_profile_marker_sha256": marker_sha,
        "host_gpu_vendors": vendors,
    }
    for key, parts in _WATCHED_FILES:
        fp[key] = _file_stat_sig(root.joinpath(*parts))
    return fp


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def is_fast_env_eligible(*, for_write: bool = False) -> bool:
    """Return True if interpreter and env overrides allow reading/writing the fastpath cache."""
    if not (sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32):
        return False
    if _env_flag("ANIMA_USE_SYSTEM_PYTHON"):
        return False
    from tools.runtime_profiles import is_venv_python

    if not is_venv_python():
        return False
    if (req := os.environ.get("ANIMA_GPU_BACKEND", "").strip().lower()) and req != "auto":
        return False
    if (os.environ.get("ONNXRUNTIME_VERSION") or "").strip():
        return False
    if _env_flag("ANIMA_SKIP_RUNTIME_SYNC"):
        return False
    if not for_write and _env_flag("ANIMA_SKIP_FAST_STARTUP"):
        return False
    if for_write and _env_flag("ANIMA_SKIP_PREPARE_ONNXRUNTIME"):
        return False
    return True


def is_fast_env_valid(root: Path | None = None) -> bool:
    """Return True if current Python 3.12 64-bit environment matches the cached fingerprint."""
    if not is_fast_env_eligible(for_write=False):
        return False
    cached = _read_json(_cache_path(_ENV_CACHE, root))
    current = _compute_env_fingerprint(_resolve_root(root)) if cached else None
    return current is not None and cached is not None and all(cached.get(k) == v for k, v in current.items())


def record_fast_env_valid(root: Path | None = None) -> None:
    """Write current environment fingerprint to cache/startup_env_ok.json."""
    if not is_fast_env_eligible(for_write=True):
        return
    if (fp := _compute_env_fingerprint(_resolve_root(root))) is None:
        return
    try:
        _atomic_write_json(_cache_path(_ENV_CACHE, root), {**fp, "recorded_at": time.time()})
    except OSError:
        pass


def invalidate_fast_env_cache(root: Path | None = None) -> None:
    try:
        _cache_path(_ENV_CACHE, root).unlink(missing_ok=True)
    except OSError:
        pass


def read_fast_banner_info(root: Path | None = None) -> dict:
    """Return startup banner metadata with zero torch import and zero subprocesses (< 5 ms)."""
    from tools.runtime_profiles import parse_torch_wheel_tag, probe_fast_host_gpus, read_venv_profile_marker

    resolved = _resolve_root(root)
    torch_version = read_package_version("torch", allow_importlib_fallback=True)
    tag_backend, tag_ver = parse_torch_wheel_tag(torch_version)
    if tag_backend not in _BACKEND_LABELS:
        tag_backend = str((read_venv_profile_marker(_current_venv_root(resolved)) or {}).get("backend") or "").strip().lower()
    backend_type = tag_backend if tag_backend in _BACKEND_LABELS else "cpu"
    label = _BACKEND_LABELS[backend_type]
    vendor_filter = {"cuda": "nvidia", "rocm": "amd"}.get(backend_type)
    filtered = sorted(
        (g for g in (probe_fast_host_gpus() if vendor_filter else []) if g.get("vendor") == vendor_filter),
        key=lambda g: bool(g.get("is_integrated")),
    )
    return {
        "app_version": read_fast_app_version(root),
        "torch_version": torch_version,
        "backend": f"{label} {tag_ver}" if tag_ver else label,
        "backend_type": backend_type,
        "gpus": [
            {"name": str(g.get("name") or "Unknown GPU"), "memory_gb": round(g["vram_mb"] / 1024) if g.get("vram_mb") else 0, "is_integrated": bool(g.get("is_integrated"))}
            for g in filtered
        ],
    }
