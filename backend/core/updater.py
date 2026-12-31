"""内置应用更新服务：隔离检查、跨版本三语日志截取与启动器交接重启。

顶层仅依赖标准库与 ``backend.constants``，确保 ``backend.gui`` 在 Two-Stage ASGI
加载前读取退出码钩子时不提前导入 FastAPI / Markdown / 任务模块。
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from backend import constants

UPDATE_RESTART_EXIT_CODE = 25
OFFICIAL_REPO_SLUG = "amenorira/lora-scripts-anima"
OFFICIAL_REPO_URL = f"https://github.com/{OFFICIAL_REPO_SLUG}.git"
GITHUB_LATEST_RELEASE_API = f"https://api.github.com/repos/{OFFICIAL_REPO_SLUG}/releases/latest"

VALID_UPDATE_CHECK_INTERVALS: tuple[str, ...] = ("startup", "6h", "daily", "weekly", "off")
DEFAULT_UPDATE_CHECK_INTERVAL = "6h"
_INTERVAL_SECONDS: dict[str, float | None] = {
    "startup": 0.0,
    "6h": 6 * 3600.0,
    "daily": 24 * 3600.0,
    "weekly": 7 * 86400.0,
    "off": None,
}

# 与 tools/bootstrap_windows.ps1 中 $script:ProtectedUserRoots 保持一致
_PROTECTED_USER_ROOTS = frozenset({
    ".venv",
    "bootstrap-backups",
    "cache",
    "config",
    "git",
    "huggingface",
    "logs",
    "models",
    "output",
    "py310",
    "python",
    "venv",
    "wd14_tagger_model",
})

_DEPENDENCY_WATCH_PATHS = (
    "requirements.txt",
    "tools/ensure_runtime.py",
    "tools/runtime_profiles.py",
)

_GIT_TIMEOUT_SECONDS = 25.0
_LS_REMOTE_TIMEOUT_SECONDS = 12.0
_HTTP_TIMEOUT_SECONDS = 10.0
_ERROR_RETRY_BASE_SECONDS = 15 * 60.0
_ERROR_RETRY_MAX_SECONDS = 6 * 3600.0
_STARTUP_MAX_AUTO_RETRIES = 1
_MAX_FALLBACK_ENTRIES = 5
_MAX_COMMIT_LOG_ITEMS = 20
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1"})

_settings_lock = threading.Lock()
_update_check_interval = DEFAULT_UPDATE_CHECK_INTERVAL

_check_lock = threading.Lock()
_apply_lock = threading.Lock()
_apply_in_progress = False

_server_lock = threading.Lock()
_uvicorn_server: Any = None
_requested_exit_code: int | None = None
_startup_checked_once = False

_changelog_mem_lock = threading.Lock()
_changelog_mem_cache: dict[tuple[str, str, str], dict[str, Any]] = {}


def updater_cache_dir() -> Path:
    return constants.CACHE_DIR / "updater"


def _state_file() -> Path:
    return updater_cache_dir() / "state.json"


def _bare_repo_dir() -> Path:
    return updater_cache_dir() / "repo.git"


def _pending_restart_file() -> Path:
    return updater_cache_dir() / "pending-restart.json"


def _last_error_file() -> Path:
    return updater_cache_dir() / "last-update-error.json"


def normalize_update_check_interval(value: Any) -> str:
    raw = value.strip().lower() if isinstance(value, str) else DEFAULT_UPDATE_CHECK_INTERVAL
    return raw if raw in VALID_UPDATE_CHECK_INTERVALS else DEFAULT_UPDATE_CHECK_INTERVAL


def get_update_check_interval() -> str:
    with _settings_lock:
        return _update_check_interval


def set_update_check_interval(value: Any) -> str:
    global _update_check_interval
    normalized = normalize_update_check_interval(value)
    with _settings_lock:
        _update_check_interval = normalized
    return normalized


def register_uvicorn_server(server: Any) -> None:
    global _uvicorn_server, _requested_exit_code
    with _server_lock:
        _uvicorn_server = server
        if server is not None:
            _requested_exit_code = None


def _has_uvicorn_server() -> bool:
    with _server_lock:
        return _uvicorn_server is not None


def consume_requested_exit_code() -> int | None:
    global _requested_exit_code
    with _server_lock:
        code = _requested_exit_code
        _requested_exit_code = None
        return code


def is_managed_launcher() -> bool:
    raw = (os.environ.get("ANIMA_MANAGED_LAUNCHER") or "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def launcher_kind() -> str:
    if not is_managed_launcher():
        return ""
    kind = (os.environ.get("ANIMA_LAUNCHER_KIND") or "").strip()
    if kind:
        return kind
    return "start.bat" if os.name == "nt" else "start.sh"


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    cleaned = host.strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    return cleaned in _LOOPBACK_HOSTS


def can_trigger_update_from_request(request: Any) -> tuple[bool, str | None]:
    """权限校验：已启用 Basic Auth 或直连/转发来源均为本机回环时放行。"""
    if os.environ.get("ANIMA_AUTH_DIGEST"):
        return True, None
    client = getattr(request, "client", None)
    client_host = getattr(client, "host", None) if client is not None else None
    headers = getattr(request, "headers", None) or {}
    xff = (headers.get("x-forwarded-for") or "").strip()

    if not _is_loopback_host(client_host):
        return False, "remote_auth_required"
    if xff:
        hops = [hop.strip() for hop in xff.split(",") if hop.strip()]
        if not hops or not all(_is_loopback_host(hop) for hop in hops):
            return False, "remote_auth_required"
    return True, None


def _server_instance_id() -> str:
    from backend.core.realtime import SERVER_INSTANCE_ID

    return SERVER_INSTANCE_ID


def _read_json_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_json_file(path: Path, data: dict[str, Any]) -> None:
    from backend.utils.file_io import atomic_write_text

    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2))


def _remove_file_quiet(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def _git_env() -> dict[str, str]:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.setdefault("LC_ALL", "C")
    return env


def _run_git(
    args: list[str],
    *,
    cwd: Path | None = None,
    timeout: float = _GIT_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess:
    from backend import launch_utils

    cmd = ["git", "-c", "core.quotepath=false", *args]
    return launch_utils.run_capture_text(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=_git_env(),
        timeout=timeout,
    )


def _normalize_repo_location(raw: str | None) -> str:
    if not raw or not raw.strip():
        return ""
    value = raw.strip()
    scp_match = re.match(r"^git@([^:/\s]+):(.+)$", value, re.IGNORECASE)
    if scp_match:
        host = scp_match.group(1).lower()
        path = scp_match.group(2).replace("\\", "/").strip("/")
        if path.lower().endswith(".git"):
            path = path[:-4].rstrip("/")
        return f"{host}/{path.lower()}"
    http_match = re.match(r"^(?:https?|ssh)://(?:[^@/\s]+@)?([^/\s]+)/(.+)$", value, re.IGNORECASE)
    if http_match:
        host = http_match.group(1).lower()
        path = http_match.group(2).replace("\\", "/").strip("/")
        if path.lower().endswith(".git"):
            path = path[:-4].rstrip("/")
        return f"{host}/{path.lower()}"
    if value.lower().startswith("file://"):
        file_path = value[7:]
        if re.match(r"^/[A-Za-z]:/", file_path):
            file_path = file_path[1:]
        value = file_path
    try:
        resolved = str(Path(value).expanduser().resolve())
    except OSError:
        resolved = value
    normalized = resolved.replace("\\", "/").rstrip("/")
    if normalized.lower().endswith(".git"):
        normalized = normalized[:-4].rstrip("/")
    return normalized.lower()


def _expected_origin_location() -> str:
    override = (os.environ.get("ANIMA_UPDATE_ALLOWED_ORIGIN") or "").strip()
    return _normalize_repo_location(override or OFFICIAL_REPO_URL)


def _is_official_origin(origin_url: str | None) -> bool:
    if not origin_url:
        return False
    return _normalize_repo_location(origin_url) == _expected_origin_location()


def _is_protected_user_path(relative_path: str) -> bool:
    cleaned = relative_path.replace("\\", "/").lstrip("/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned:
        return False
    root_name = cleaned.split("/", 1)[0].lower()
    return root_name in _PROTECTED_USER_ROOTS


def _read_version_file(repo_root: Path) -> str:
    try:
        raw = (repo_root / "VERSION").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        raw = ""
    return f"v{raw}" if raw and not raw.startswith("v") else raw


def _current_local_version(repo_root: Path) -> str:
    from backend import launch_utils

    return launch_utils.app_version(repo_root, allow_subprocess=False) or "dev"


def _resolve_git_dirs(repo_root: Path) -> tuple[Path, Path] | None:
    """解析仓库的 (git_dir, common_dir)，兼容普通仓库、submodule 与 git worktree。"""
    dot_git = repo_root / ".git"
    git_dir: Path | None = None
    if dot_git.is_dir():
        git_dir = dot_git
    elif dot_git.is_file():
        try:
            text = dot_git.read_text(encoding="utf-8").strip()
            if text.lower().startswith("gitdir:"):
                raw = Path(text.split(":", 1)[1].strip())
                git_dir = raw if raw.is_absolute() else (repo_root / raw).resolve()
        except OSError:
            return None
    if git_dir is None or not git_dir.is_dir():
        return None

    common_dir = git_dir
    commondir_file = git_dir / "commondir"
    if commondir_file.is_file():
        try:
            raw_common = commondir_file.read_text(encoding="utf-8").strip()
            if raw_common:
                candidate = Path(raw_common)
                common_dir = candidate if candidate.is_absolute() else (git_dir / candidate).resolve()
        except OSError:
            pass
    return git_dir, common_dir


def _read_git_fast_metadata(repo_root: Path) -> dict[str, str]:
    """零子进程读取 HEAD 与 config 中的分支、SHA、origin 和 upstream（兼容 worktree）。"""
    meta = {"local_sha": "", "branch": "", "upstream": "", "origin_url": ""}
    dirs = _resolve_git_dirs(repo_root)
    if dirs is None:
        return meta
    git_dir, common_dir = dirs

    # 1. 解析 HEAD -> branch 与 local_sha（HEAD 在 git_dir，refs/packed-refs 在 common_dir）
    try:
        head_text = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return meta

    if head_text.startswith("ref:"):
        ref_name = head_text.split(":", 1)[1].strip()
        if ref_name.startswith("refs/heads/"):
            meta["branch"] = ref_name[len("refs/heads/"):]
        ref_rel = Path(*ref_name.split("/"))
        for base in (git_dir, common_dir) if common_dir != git_dir else (git_dir,):
            ref_file = base / ref_rel
            if ref_file.is_file():
                try:
                    meta["local_sha"] = ref_file.read_text(encoding="utf-8").strip()
                    break
                except OSError:
                    pass
        if not meta["local_sha"]:
            packed = common_dir / "packed-refs"
            if packed.is_file():
                try:
                    for line in packed.read_text(encoding="utf-8", errors="replace").splitlines():
                        if not line or line.startswith(("#", "^")):
                            continue
                        parts = line.split()
                        if len(parts) >= 2 and parts[1] == ref_name:
                            meta["local_sha"] = parts[0]
                            break
                except OSError:
                    pass
    elif re.fullmatch(r"[0-9a-fA-F]{40,64}", head_text):
        meta["local_sha"] = head_text

    # 2. 解析 common_dir/config 拿 origin url 与 branch upstream
    config_file = common_dir / "config"
    if config_file.is_file():
        try:
            section = ""
            branch_remote = ""
            branch_merge = ""
            target_branch_sec = f'branch "{meta["branch"]}"' if meta["branch"] else ""
            for raw_line in config_file.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line or line.startswith(("#", ";")):
                    continue
                if line.startswith("[") and line.endswith("]"):
                    section = line[1:-1].strip()
                    continue
                if "=" not in line:
                    continue
                key, val = (part.strip() for part in line.split("=", 1))
                key_l = key.lower()
                if section == 'remote "origin"' and key_l == "url":
                    meta["origin_url"] = val
                elif target_branch_sec and section == target_branch_sec:
                    if key_l == "remote":
                        branch_remote = val
                    elif key_l == "merge":
                        branch_merge = val
            if branch_remote and branch_merge.startswith("refs/heads/"):
                meta["upstream"] = f"{branch_remote}/{branch_merge[len('refs/heads/'):]}"
        except OSError:
            pass

    return meta


def _parse_porcelain_v2(output: str) -> dict[str, Any]:
    """解析单条 `git status --porcelain=v2 --branch --untracked-files=no` 输出。"""
    local_sha = ""
    branch = ""
    upstream = ""
    dirty: list[str] = []

    for line in output.splitlines():
        if line.startswith("# branch.oid "):
            oid = line[len("# branch.oid "):].strip()
            if oid and oid != "(initial)":
                local_sha = oid
        elif line.startswith("# branch.head "):
            head = line[len("# branch.head "):].strip()
            if head and head != "(detached)":
                branch = head
        elif line.startswith("# branch.upstream "):
            upstream = line[len("# branch.upstream "):].strip()
        elif line.startswith(("1 ", "2 ", "u ")):
            parts = line.split(" ", 8 if line.startswith("1 ") else (9 if line.startswith("2 ") else 10))
            if len(parts) < 2:
                continue
            xy = parts[1]
            idx_state = xy[0] if len(xy) >= 1 else "."
            wt_state = xy[1] if len(xy) >= 2 else "."
            raw_path = parts[-1]
            # rename/copy 格式: `<new>\t<orig>`
            rel_path = raw_path.split("\t", 1)[0].strip()
            if not rel_path:
                continue
            # 暂存区修改一律拦（与 bootstrap_windows.ps1 保持一致）；工作区修改跳过受保护用户目录
            if idx_state != ".":
                if rel_path not in dirty:
                    dirty.append(rel_path)
            elif wt_state != "." and not _is_protected_user_path(rel_path):
                if rel_path not in dirty:
                    dirty.append(rel_path)

    return {
        "local_sha": local_sha,
        "branch": branch,
        "upstream": upstream,
        "dirty_files": dirty,
    }


def _probe_local_repo(repo_root: Path, *, include_worktree: bool = True) -> dict[str, Any]:
    """探测本地仓库信息。

    ``include_worktree=False`` 走零子进程纯文件快读（用于首屏与日常状态查询）；
    ``include_worktree=True`` 最多只起 1 个 ``git status --porcelain=v2`` 子进程完成完整预检。
    """
    info: dict[str, Any] = {
        "is_git": False,
        "git_available": shutil.which("git") is not None if include_worktree else True,
        "branch": "",
        "upstream": "",
        "origin_url": "",
        "origin_official": False,
        "local_sha": "",
        "local_short_sha": "",
        "current_version": _current_local_version(repo_root),
        "version_file": _read_version_file(repo_root),
        "dirty_files": [],
        "worktree_checked": include_worktree,
        "incomplete_marker": "",
        "repo_block_reason": None,
    }

    for marker_rel in (".anima_tmp/git-update-incomplete.json", ".anima_tmp/git-repair-incomplete.json"):
        if (repo_root / marker_rel).exists():
            info["incomplete_marker"] = marker_rel
            info["repo_block_reason"] = "incomplete_recovery"
            break

    if not (repo_root / ".git").exists():
        info["is_git"] = False
        if not info["repo_block_reason"]:
            info["repo_block_reason"] = "not_git_repo"
        return info

    info["is_git"] = True
    fast_meta = _read_git_fast_metadata(repo_root)
    info["local_sha"] = fast_meta["local_sha"]
    info["branch"] = fast_meta["branch"]
    info["upstream"] = fast_meta["upstream"]
    info["origin_url"] = fast_meta["origin_url"]

    if include_worktree:
        if not info["git_available"]:
            info["repo_block_reason"] = "git_unavailable"
            return info
        status_res = _run_git([
            "-C", str(repo_root), "status",
            "--porcelain=v2", "--branch", "--untracked-files=no",
        ])
        if status_res.returncode != 0:
            info["repo_block_reason"] = "invalid_git_repo"
            return info
        parsed = _parse_porcelain_v2(status_res.stdout)
        if parsed["local_sha"]:
            info["local_sha"] = parsed["local_sha"]
        info["branch"] = parsed["branch"]
        info["upstream"] = parsed["upstream"]
        info["dirty_files"] = parsed["dirty_files"]

        if not info["origin_url"]:
            origin_res = _run_git(["-C", str(repo_root), "remote", "get-url", "origin"])
            if origin_res.returncode == 0:
                info["origin_url"] = origin_res.stdout.strip()

    info["local_short_sha"] = info["local_sha"][:7] if info["local_sha"] else ""
    info["origin_official"] = _is_official_origin(info["origin_url"])

    if info["repo_block_reason"]:
        return info
    if not info["local_sha"]:
        info["repo_block_reason"] = "invalid_git_repo"
    elif not info["origin_official"]:
        info["repo_block_reason"] = "origin_mismatch"
    elif not info["branch"]:
        info["repo_block_reason"] = "detached_head"
    elif info["upstream"] != f"origin/{info['branch']}":
        info["repo_block_reason"] = "upstream_mismatch"
    elif info["dirty_files"]:
        info["repo_block_reason"] = "dirty_worktree"
    return info


def _write_alternates(alt_file: Path, main_objects: Path) -> None:
    """强制 LF 换行写入 Git alternates（避免 Windows CRLF 导致目录名末尾出现 \\r）。"""
    alt_file.parent.mkdir(parents=True, exist_ok=True)
    expected = (main_objects.as_posix() + "\n").encode("utf-8")
    try:
        current = alt_file.read_bytes() if alt_file.is_file() else b""
    except OSError:
        current = b""
    if current != expected:
        alt_file.write_bytes(expected)


def _sync_shallow_file(common_dir: Path, bare: Path) -> None:
    """将主仓库浅克隆边界同步到隔离裸仓，防止遍历缺失父提交时报错。"""
    src = common_dir / "shallow"
    dst = bare / "shallow"
    if src.is_file():
        try:
            data = src.read_bytes()
            if not dst.is_file() or dst.read_bytes() != data:
                dst.write_bytes(data)
        except OSError:
            pass
    else:
        _remove_file_quiet(dst)


def _ensure_bare_cache_repo(repo_root: Path) -> Path:
    """确保 CACHE_DIR/updater/repo.git 存在并只读引用主仓库对象库（兼容 worktree 与浅克隆）。"""
    bare = _bare_repo_dir()
    dirs = _resolve_git_dirs(repo_root)
    common_dir = dirs[1] if dirs is not None else (repo_root / ".git")
    main_objects = (common_dir / "objects").resolve()

    if not ((bare / "HEAD").is_file() and (bare / "objects").is_dir()):
        if bare.exists():
            shutil.rmtree(bare, ignore_errors=True)
        bare.parent.mkdir(parents=True, exist_ok=True)
        res = _run_git(["init", "--bare", str(bare)])
        if res.returncode != 0:
            raise RuntimeError(f"Failed to initialize updater cache repo: {res.stderr.strip()}")

    if main_objects.is_dir():
        _write_alternates(bare / "objects" / "info" / "alternates", main_objects)
    _sync_shallow_file(common_dir, bare)
    return bare


def _normalize_locale_safe(locale: str | None) -> str:
    return locale if locale in {"zh-CN", "en-US", "ja-JP"} else "zh-CN"


def _changelog_filename_for_locale(locale: str) -> tuple[str, str]:
    selected = _normalize_locale_safe(locale)
    if selected == "zh-CN":
        return "zh-CN", "CHANGELOG.md"
    if selected == "ja-JP":
        return "ja-JP", "CHANGELOG-ja.md"
    return "en-US", "CHANGELOG-en.md"


def _read_bare_file(bare: Path, ref: str, rel_path: str) -> str | None:
    res = _run_git(["--git-dir", str(bare), "show", f"{ref}:{rel_path}"])
    if res.returncode != 0:
        return None
    return res.stdout


_CHANGELOG_H2_RE = re.compile(r"^##[ \t]+(.+?)[ \t]*$")
_CHANGELOG_TITLE_DATE_RE = re.compile(r"^(.+?)\s+-\s+\d{4}-\d{2}-\d{2}$")


def _extract_heading_version(heading: str) -> str:
    match = _CHANGELOG_TITLE_DATE_RE.match(heading)
    return (match.group(1) if match else heading).strip()


def _first_changelog_version(markdown_text: str) -> str:
    for line in markdown_text.splitlines():
        match = _CHANGELOG_H2_RE.match(line)
        if match:
            return _extract_heading_version(match.group(1).strip())
    return ""


def _slice_pending_changelog_markdown(
    remote_md: str,
    local_anchor_versions: set[str],
    max_fallback_entries: int,
) -> tuple[str, bool]:
    """按 ## 标题预先截断待更新片段，避免全量渲染整本历史更新日志。"""
    collected: list[str] = []
    section_count = 0
    in_section = False
    anchor_matched = False

    for line in remote_md.splitlines():
        match = _CHANGELOG_H2_RE.match(line)
        if match:
            ver = _extract_heading_version(match.group(1).strip())
            if ver and (ver in local_anchor_versions or ver.lstrip("v") in local_anchor_versions):
                anchor_matched = True
                break
            section_count += 1
            if not local_anchor_versions and section_count > max_fallback_entries:
                return "\n".join(collected), True
            in_section = True
        if in_section:
            collected.append(line)

    if not anchor_matched and section_count > max_fallback_entries:
        # 未命中锚点时，只保留前 max_fallback_entries 个章节再交由 Markdown 渲染
        trimmed: list[str] = []
        kept = 0
        for line in collected:
            if _CHANGELOG_H2_RE.match(line):
                kept += 1
                if kept > max_fallback_entries:
                    break
            trimmed.append(line)
        return "\n".join(trimmed), True

    return "\n".join(collected), False


def _extract_pending_changelog(
    bare: Path,
    local_ref: str,
    remote_ref: str,
    locale: str,
    local_version_file: str,
    local_short_sha: str,
    remote_short_sha: str,
) -> dict[str, Any]:
    """从隔离裸仓截取当前版本之上的跨版本三语更新日志（带内存缓存）。"""
    requested_locale = _normalize_locale_safe(locale)
    cache_key = (local_short_sha, remote_short_sha, requested_locale)
    if local_short_sha and remote_short_sha:
        with _changelog_mem_lock:
            hit = _changelog_mem_cache.get(cache_key)
        if hit is not None:
            return hit

    from backend.server.routes.docs import _parse_changelog_entries

    effective_locale, filename = _changelog_filename_for_locale(requested_locale)
    remote_md = _read_bare_file(bare, remote_ref, filename)
    if remote_md is None and filename != "CHANGELOG-en.md":
        effective_locale = "en-US"
        filename = "CHANGELOG-en.md"
        remote_md = _read_bare_file(bare, remote_ref, filename)

    local_md = _read_bare_file(bare, local_ref, filename)
    local_anchor_versions: set[str] = set()
    if local_version_file:
        local_anchor_versions.add(local_version_file)
        local_anchor_versions.add(local_version_file.lstrip("v"))
    if local_md:
        top_local = _first_changelog_version(local_md)
        if top_local:
            local_anchor_versions.add(top_local)
            local_anchor_versions.add(top_local.lstrip("v"))

    pending_entries: list[dict[str, str]] = []
    truncated = False

    if remote_md:
        pending_md, truncated = _slice_pending_changelog_markdown(
            remote_md, local_anchor_versions, _MAX_FALLBACK_ENTRIES
        )
        if pending_md.strip():
            pending_entries = _parse_changelog_entries(pending_md, locale=effective_locale)

    commits: list[dict[str, str]] = []
    log_res = _run_git([
        "--git-dir", str(bare), "log",
        "--format=%H\x1f%h\x1f%cs\x1f%s",
        f"-n{_MAX_COMMIT_LOG_ITEMS}",
        f"{local_ref}..{remote_ref}",
    ])
    if log_res.returncode == 0:
        for line in log_res.stdout.splitlines():
            parts = line.split("\x1f")
            if len(parts) == 4:
                commits.append({
                    "sha": parts[0],
                    "short_sha": parts[1],
                    "date": parts[2],
                    "subject": parts[3],
                })

    compare_url = ""
    if local_short_sha and remote_short_sha:
        compare_url = f"https://github.com/{OFFICIAL_REPO_SLUG}/compare/{local_short_sha}...{remote_short_sha}"

    result = {
        "locale": requested_locale,
        "effective_locale": effective_locale,
        "entries": pending_entries,
        "release_count": len(pending_entries),
        "truncated": truncated,
        "commits": commits,
        "compare_url": compare_url,
    }
    if local_short_sha and remote_short_sha:
        with _changelog_mem_lock:
            if len(_changelog_mem_cache) >= 12:
                _changelog_mem_cache.clear()
            _changelog_mem_cache[cache_key] = result
    return result


def _empty_changelog(locale: str) -> dict[str, Any]:
    selected = _normalize_locale_safe(locale)
    return {
        "locale": selected,
        "effective_locale": selected,
        "entries": [],
        "release_count": 0,
        "truncated": False,
        "commits": [],
        "compare_url": "",
    }


def _check_git_remote(local_info: dict[str, Any], repo_root: Path, locale: str) -> dict[str, Any]:
    """执行主仓库零写入的 Git 远端检测。"""
    branch = local_info["branch"]
    origin_url = local_info["origin_url"]
    local_sha = local_info["local_sha"]
    empty_changelog = _empty_changelog(locale)

    if not branch or not origin_url or not local_sha:
        return {
            "checked": False,
            "mode": "git",
            "has_update": False,
            "error": None,
            "ahead": 0,
            "behind": 0,
            "diverged": False,
            "remote_sha": "",
            "remote_short_sha": "",
            "target_version": local_info["current_version"],
            "deps_changed": False,
            "changed_dep_files": [],
            "changelog": empty_changelog,
        }

    # 第一步：纯只读 ls-remote（零本地写入）
    ls_res = _run_git(
        ["ls-remote", "--heads", origin_url, f"refs/heads/{branch}"],
        timeout=_LS_REMOTE_TIMEOUT_SECONDS,
    )
    if ls_res.returncode != 0:
        err_msg = (ls_res.stderr or ls_res.stdout or "git ls-remote failed").strip()
        raise RuntimeError(err_msg)

    remote_sha = ""
    for line in ls_res.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == f"refs/heads/{branch}":
            remote_sha = parts[0].strip()
            break

    if not remote_sha:
        raise RuntimeError(f"Remote branch not found: origin/{branch}")

    if remote_sha == local_sha:
        return {
            "checked": True,
            "mode": "git",
            "has_update": False,
            "error": None,
            "ahead": 0,
            "behind": 0,
            "diverged": False,
            "remote_sha": remote_sha,
            "remote_short_sha": remote_sha[:7],
            "target_version": local_info["version_file"] or local_info["current_version"],
            "deps_changed": False,
            "changed_dep_files": [],
            "changelog": empty_changelog,
        }

    # 快速检查：若远端提交已经是本地 HEAD 的祖先，则本地领先
    anc_res = _run_git(["-C", str(repo_root), "merge-base", "--is-ancestor", remote_sha, local_sha])
    if anc_res.returncode == 0:
        cnt_res = _run_git(["-C", str(repo_root), "rev-list", "--count", f"{remote_sha}..{local_sha}"])
        ahead_count = int(cnt_res.stdout.strip()) if cnt_res.returncode == 0 and cnt_res.stdout.strip().isdigit() else 1
        return {
            "checked": True,
            "mode": "git",
            "has_update": False,
            "error": None,
            "ahead": ahead_count,
            "behind": 0,
            "diverged": False,
            "remote_sha": remote_sha,
            "remote_short_sha": remote_sha[:7],
            "target_version": local_info["version_file"] or local_info["current_version"],
            "deps_changed": False,
            "changed_dep_files": [],
            "changelog": empty_changelog,
        }

    # 第二步：在 CACHE_DIR/updater/repo.git 独立裸仓内拉取远端分支对象
    bare = _ensure_bare_cache_repo(repo_root)
    local_ref = "refs/anima/local"
    remote_ref = "refs/anima/remote"

    upd = _run_git(["--git-dir", str(bare), "update-ref", local_ref, local_sha])
    if upd.returncode != 0:
        shutil.rmtree(bare, ignore_errors=True)
        bare = _ensure_bare_cache_repo(repo_root)
        upd = _run_git(["--git-dir", str(bare), "update-ref", local_ref, local_sha])
        if upd.returncode != 0:
            raise RuntimeError(f"Failed to index local HEAD in cache repo: {upd.stderr.strip()}")

    fetch_res = _run_git([
        "--git-dir", str(bare), "fetch", "--no-tags", "--force",
        origin_url, f"+refs/heads/{branch}:{remote_ref}",
    ])
    if fetch_res.returncode != 0:
        raise RuntimeError((fetch_res.stderr or fetch_res.stdout or "git fetch failed").strip())

    lr_res = _run_git([
        "--git-dir", str(bare), "rev-list", "--left-right", "--count",
        f"{local_ref}...{remote_ref}",
    ])
    if lr_res.returncode != 0:
        raise RuntimeError((lr_res.stderr or lr_res.stdout or "git rev-list failed").strip())
    ahead, behind = 0, 0
    parts = lr_res.stdout.strip().split()
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        ahead, behind = int(parts[0]), int(parts[1])

    has_update = behind > 0
    diverged = ahead > 0 and behind > 0

    remote_ver_raw = (_read_bare_file(bare, remote_ref, "VERSION") or "").strip()
    target_version = (
        (f"v{remote_ver_raw}" if remote_ver_raw and not remote_ver_raw.startswith("v") else remote_ver_raw)
        or f"commit {remote_sha[:7]}"
    )

    changed_dep_files: list[str] = []
    if has_update:
        diff_res = _run_git([
            "--git-dir", str(bare), "diff", "--name-only",
            f"{local_ref}..{remote_ref}", "--", *_DEPENDENCY_WATCH_PATHS,
        ])
        if diff_res.returncode == 0:
            changed_dep_files = [line.strip() for line in diff_res.stdout.splitlines() if line.strip()]

    changelog = (
        _extract_pending_changelog(
            bare, local_ref, remote_ref, locale,
            local_info["version_file"], local_info["local_short_sha"], remote_sha[:7],
        )
        if has_update
        else empty_changelog
    )

    return {
        "checked": True,
        "mode": "git",
        "has_update": has_update,
        "error": None,
        "ahead": ahead,
        "behind": behind,
        "diverged": diverged,
        "remote_sha": remote_sha,
        "remote_short_sha": remote_sha[:7],
        "target_version": target_version,
        "deps_changed": bool(changed_dep_files),
        "changed_dep_files": changed_dep_files,
        "changelog": changelog,
    }


def _build_zip_record(
    tag_name: str,
    html_url: str,
    published_at: str,
    etag: str,
    local_ver: str,
    locale: str,
) -> dict[str, Any]:
    has_update = bool(tag_name) and (tag_name.lstrip("v") != local_ver.lstrip("v"))
    entries: list[dict[str, str]] = []
    if has_update:
        entries.append({
            "id": f"rel-zip-{tag_name}",
            "version": tag_name,
            "date": published_at,
            "compare_url": html_url,
            "compare_label": "GitHub Release",
            "html": "",
        })
    selected = _normalize_locale_safe(locale)
    return {
        "checked": True,
        "mode": "zip",
        "etag": etag,
        "has_update": has_update,
        "error": None,
        "ahead": 0,
        "behind": 1 if has_update else 0,
        "diverged": False,
        "remote_sha": "",
        "remote_short_sha": "",
        "target_version": tag_name or local_ver,
        "release_url": html_url,
        "published_at": published_at,
        "deps_changed": False,
        "changed_dep_files": [],
        "changelog": {
            "locale": selected,
            "effective_locale": selected,
            "entries": entries,
            "release_count": len(entries),
            "truncated": False,
            "commits": [],
            "compare_url": html_url,
        },
    }


def _check_zip_release(local_info: dict[str, Any], cached: dict[str, Any] | None, locale: str) -> dict[str, Any]:
    """ZIP 解压（无 .git）兜底：带 ETag 缓存的轻量 GitHub Releases API 查询。"""
    import urllib.error
    import urllib.request

    headers = {
        "User-Agent": "lora-scripts-anima/updater",
        "Accept": "application/vnd.github+json",
    }
    prev_etag = (cached or {}).get("etag") if isinstance(cached, dict) else None
    if isinstance(prev_etag, str) and prev_etag:
        headers["If-None-Match"] = prev_etag

    local_ver = (local_info["version_file"] or local_info["current_version"] or "").strip()
    req = urllib.request.Request(GITHUB_LATEST_RELEASE_API, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT_SECONDS) as resp:
            etag = resp.headers.get("ETag") or ""
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        if exc.code == 304 and isinstance(cached, dict) and cached.get("mode") == "zip":
            return _build_zip_record(
                str(cached.get("target_version") or ""),
                str(cached.get("release_url") or f"https://github.com/{OFFICIAL_REPO_SLUG}/releases"),
                str(cached.get("published_at") or ""),
                str(cached.get("etag") or ""),
                local_ver,
                locale,
            )
        raise RuntimeError(f"GitHub Releases HTTP {exc.code}") from None

    tag_name = str(payload.get("tag_name") or "").strip()
    html_url = str(payload.get("html_url") or f"https://github.com/{OFFICIAL_REPO_SLUG}/releases").strip()
    published_at = str(payload.get("published_at") or "")[:10]
    return _build_zip_record(tag_name, html_url, published_at, etag, local_ver, locale)


async def collect_blocking_tasks() -> list[dict[str, str]]:
    """收集当前会阻断应用更新的活跃任务（自动去重）。"""
    from backend.core.realtime import realtime_tasks
    from backend.tasks import tm

    blockers: list[dict[str, str]] = []
    seen: set[str] = set()
    has_realtime_reg = False

    for task in tm.training_dump():
        if task.get("status") in {"CREATED", "RUNNING"}:
            tid = str(task.get("id") or "training")
            key = f"training:{tid}"
            if key not in seen:
                seen.add(key)
                blockers.append({"kind": "training", "id": tid, "title": str(task.get("name") or tid)})

    try:
        rt_items = await realtime_tasks.snapshot()
    except Exception:
        rt_items = []

    for item in rt_items:
        status = str(item.get("status") or "").upper()
        if status in {"FINISHED", "FAILED", "TERMINATED", "STOPPED", "CANCELLED"}:
            continue
        kind = str(item.get("kind") or "task")
        if kind == "regularization":
            has_realtime_reg = True
        tid = str(item.get("task_id") or "")
        key = f"{kind}:{tid}"
        if key in seen:
            continue
        seen.add(key)
        data = item.get("data") if isinstance(item.get("data"), dict) else {}
        title = str(data.get("model_id") or data.get("filename") or kind)
        blockers.append({"kind": kind, "id": tid, "title": title})

    if not has_realtime_reg and tm.regularization_active():
        blockers.append({"kind": "regularization", "id": "regularization", "title": "regularization"})

    return blockers


def _read_post_restart_state(local_info: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """读取上次更新失败信息与刚更新完成的通知状态，并自动清理过期残留。"""
    last_error = _read_json_file(_last_error_file())
    pending = _read_json_file(_pending_restart_file())
    just_updated: dict[str, Any] | None = None

    if pending:
        current_sha = local_info.get("local_sha") or ""
        from_sha = str(pending.get("from_sha") or "")
        to_sha = str(pending.get("to_sha") or "")
        from_boot_id = str(pending.get("from_boot_id") or "")
        cur_boot_id = _server_instance_id()

        if current_sha and ((to_sha and current_sha == to_sha) or (from_sha and current_sha != from_sha)):
            just_updated = {
                "from_version": str(pending.get("from_version") or ""),
                "to_version": local_info.get("version_file") or local_info.get("current_version") or str(pending.get("to_version") or ""),
                "updated_at": pending.get("requested_at"),
            }
        elif last_error or (from_boot_id and from_boot_id != cur_boot_id):
            # 已重启但代码未推进（如用户取消或中途失败），清理过期交接文件防止后续误报
            _remove_file_quiet(_pending_restart_file())

    return last_error, just_updated


def dismiss_notices() -> None:
    _remove_file_quiet(_last_error_file())
    _remove_file_quiet(_pending_restart_file())


def _cache_matches_local(cached: dict[str, Any] | None, local_info: dict[str, Any]) -> bool:
    if not isinstance(cached, dict):
        return False
    local_ver = local_info.get("version_file") or local_info.get("current_version") or ""
    if local_info.get("is_git"):
        local_sha = local_info.get("local_sha") or ""
        if not local_sha or cached.get("local_sha") != local_sha:
            return False
        local_branch = local_info.get("branch") or ""
        if (cached.get("branch") or "") != local_branch:
            return False
        if local_ver and cached.get("local_version") and cached.get("local_version") != local_ver:
            return False
        return True
    return bool(local_ver) and cached.get("local_version") == local_ver


def _is_cache_fresh(
    cached: dict[str, Any] | None,
    interval: str,
    *,
    local_info: dict[str, Any] | None = None,
) -> bool:
    if not isinstance(cached, dict) or not cached.get("checked_at"):
        return False
    err = cached.get("error")
    if err and err != "git_unavailable":
        return False
    info = local_info if local_info is not None else _probe_local_repo(constants.REPO_ROOT, include_worktree=False)
    if not _cache_matches_local(cached, info):
        return False
    seconds = _INTERVAL_SECONDS.get(interval)
    if seconds is None:
        return True
    if interval == "startup":
        return _startup_checked_once
    age = time.time() - float(cached.get("checked_at") or 0)
    return 0 <= age < seconds


def _error_retry_cooldown_seconds(consecutive_errors: int) -> float:
    count = max(1, int(consecutive_errors))
    return min(_ERROR_RETRY_MAX_SECONDS, _ERROR_RETRY_BASE_SECONDS * (2 ** (count - 1)))


def _should_defer_background_retry(
    cached: dict[str, Any] | None,
    interval: str,
    *,
    local_info: dict[str, Any] | None = None,
    now: float | None = None,
    startup_auto_failures: int = 0,
) -> bool:
    """后台自动轮询的失败退避判定（不影响手动检查与点击更新，也不改变 _is_cache_fresh 语义）。"""
    if not isinstance(cached, dict):
        return False
    err = cached.get("error")
    if not err or err == "git_unavailable":
        return False
    info = local_info if local_info is not None else _probe_local_repo(constants.REPO_ROOT, include_worktree=False)
    if not _cache_matches_local(cached, info):
        return False
    if interval == "startup":
        if startup_auto_failures <= 0:
            return False
        if startup_auto_failures > _STARTUP_MAX_AUTO_RETRIES:
            return True
        backoff_count = startup_auto_failures
    else:
        try:
            backoff_count = max(1, int(cached.get("consecutive_errors") or 1))
        except (TypeError, ValueError):
            backoff_count = 1
    raw_err_at = cached.get("last_error_at")
    if not isinstance(raw_err_at, (int, float)) or isinstance(raw_err_at, bool):
        return False
    current_time = time.time() if now is None else float(now)
    elapsed = current_time - float(raw_err_at)
    return 0.0 <= elapsed < _error_retry_cooldown_seconds(backoff_count)


def _build_status_payload(
    local_info: dict[str, Any],
    cached: dict[str, Any] | None,
    *,
    locale: str,
    blocking_tasks: list[dict[str, str]],
    request_allowed: bool,
    request_block_reason: str | None,
    manual_override: bool = False,
    applying: bool | None = None,
) -> dict[str, Any]:
    interval = get_update_check_interval()
    suppressed = (interval == "off") and not manual_override
    last_error, just_updated = _read_post_restart_state(local_info)
    local_ver = local_info["version_file"] or local_info["current_version"]
    is_applying = _apply_in_progress if applying is None else applying

    # 若缓存对应的本地 commit / 分支 / ZIP 版本已变化，自动作废旧缓存
    effective_cache = cached if _cache_matches_local(cached, local_info) else None

    has_update = bool((effective_cache or {}).get("has_update")) and not suppressed
    behind = int((effective_cache or {}).get("behind") or 0) if not suppressed else 0
    ahead = int((effective_cache or {}).get("ahead") or 0) if not suppressed else 0
    diverged = bool((effective_cache or {}).get("diverged")) if not suppressed else False
    deps_changed = bool((effective_cache or {}).get("deps_changed")) if not suppressed else False
    changed_dep_files = list((effective_cache or {}).get("changed_dep_files") or []) if not suppressed else []

    managed = is_managed_launcher()
    dev_mode = os.environ.get("ANIMA_DEV") == "1"
    server_controllable = _has_uvicorn_server() and not dev_mode

    apply_block_reason: str | None = None
    if not has_update:
        apply_block_reason = "up_to_date"
    elif not request_allowed:
        apply_block_reason = request_block_reason or "remote_auth_required"
    elif local_info.get("repo_block_reason"):
        apply_block_reason = str(local_info["repo_block_reason"])
    elif diverged:
        apply_block_reason = "branch_diverged"
    elif not managed or not server_controllable:
        apply_block_reason = "not_managed_launcher"
    elif blocking_tasks:
        apply_block_reason = "active_tasks"
    elif is_applying:
        apply_block_reason = "update_in_progress"

    can_apply = apply_block_reason is None

    changelog = (
        (effective_cache or {}).get("changelog")
        if not suppressed and isinstance((effective_cache or {}).get("changelog"), dict)
        else _empty_changelog(locale)
    )

    if (
        has_update
        and (effective_cache or {}).get("mode") == "git"
        and changelog.get("locale") != _normalize_locale_safe(locale)
        and (_bare_repo_dir() / "HEAD").is_file()
    ):
        try:
            changelog = _extract_pending_changelog(
                _bare_repo_dir(),
                "refs/anima/local",
                "refs/anima/remote",
                locale,
                local_info["version_file"],
                local_info["local_short_sha"],
                str((effective_cache or {}).get("remote_short_sha") or ""),
            )
        except Exception:
            pass

    return {
        "boot_id": _server_instance_id(),
        "interval": interval,
        "suppressed": suppressed,
        "checked": bool((effective_cache or {}).get("checked")) and not suppressed,
        "checked_at": (effective_cache or {}).get("checked_at") if not suppressed else None,
        "mode": (effective_cache or {}).get("mode") or ("git" if local_info["is_git"] else "zip"),
        "has_update": has_update,
        "current_version": local_ver,
        "display_version": local_info["current_version"],
        "target_version": (effective_cache or {}).get("target_version") if has_update else local_ver,
        "is_git": local_info["is_git"],
        "branch": local_info["branch"],
        "upstream": local_info["upstream"],
        "origin_official": local_info["origin_official"],
        "local_short_sha": local_info["local_short_sha"],
        "remote_short_sha": (effective_cache or {}).get("remote_short_sha") or "",
        "ahead": ahead,
        "behind": behind,
        "diverged": diverged,
        "dirty_files": local_info["dirty_files"],
        "incomplete_marker": local_info["incomplete_marker"],
        "managed_launcher": managed and server_controllable,
        "launcher_kind": launcher_kind() if (managed and server_controllable) else "",
        "can_apply": can_apply,
        "apply_block_reason": apply_block_reason,
        "repo_block_reason": local_info["repo_block_reason"],
        "request_allowed": request_allowed,
        "blocking_tasks": blocking_tasks,
        "deps_changed": deps_changed,
        "changed_dep_files": changed_dep_files,
        "release_url": (effective_cache or {}).get("release_url") or f"https://github.com/{OFFICIAL_REPO_SLUG}/releases",
        "changelog": changelog,
        "check_error": (effective_cache or {}).get("error") if not suppressed else None,
        "last_update_error": last_error,
        "just_updated": just_updated,
        "applying": is_applying,
    }


def _run_check_sync(
    *,
    force: bool = False,
    locale: str = "zh-CN",
    repo_root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    global _startup_checked_once
    from backend.log import log

    root = repo_root or constants.REPO_ROOT
    interval = get_update_check_interval()

    with _check_lock:
        local_info = _probe_local_repo(root, include_worktree=True)
        local_ver = local_info["version_file"] or local_info["current_version"]
        cached = _read_json_file(_state_file())

        if interval == "off" and not force:
            return local_info, cached

        if not force and _is_cache_fresh(cached, interval, local_info=local_info):
            return local_info, cached

        result: dict[str, Any] = {}
        err_msg: str | None = None
        try:
            if local_info["is_git"]:
                if not local_info["git_available"]:
                    result = {"checked": False, "mode": "git", "has_update": False, "error": "git_unavailable"}
                elif (
                    not local_info["origin_official"]
                    or not local_info["branch"]
                    or local_info["upstream"] != f"origin/{local_info['branch']}"
                ):
                    result = {"checked": False, "mode": "git", "has_update": False, "error": None}
                else:
                    result = _check_git_remote(local_info, root, locale)
            else:
                result = _check_zip_release(local_info, cached, locale)
        except Exception as exc:
            log.info("Update check failed / 检查更新失败: %s", exc)
            err_msg = str(exc)

        if err_msg is not None:
            prev_errors = 0
            if cached and _cache_matches_local(cached, local_info):
                try:
                    prev_errors = max(0, int(cached.get("consecutive_errors") or 0))
                except (TypeError, ValueError):
                    prev_errors = 0
            next_errors = prev_errors + 1
            if cached and cached.get("checked") is True and _cache_matches_local(cached, local_info):
                record = {
                    **cached,
                    "error": err_msg,
                    "last_error_at": time.time(),
                    "consecutive_errors": next_errors,
                }
            else:
                record = {
                    "checked": False,
                    "mode": "git" if local_info["is_git"] else "zip",
                    "has_update": False,
                    "error": err_msg,
                    "checked_at": None,
                    "last_error_at": time.time(),
                    "consecutive_errors": next_errors,
                    "local_sha": local_info["local_sha"],
                    "local_version": local_ver,
                    "branch": local_info["branch"],
                }
        else:
            record = {
                **result,
                "checked_at": time.time(),
                "local_sha": local_info["local_sha"],
                "local_version": local_ver,
                "branch": local_info["branch"],
            }
            _startup_checked_once = True

        try:
            _write_json_file(_state_file(), record)
        except OSError as exc:
            log.warning("Failed to write updater cache / 写入更新缓存失败: %s", exc)
        return local_info, record


async def get_status(
    *,
    locale: str = "zh-CN",
    request: Any = None,
    manual_override: bool = False,
    preflight: bool = False,
) -> dict[str, Any]:
    blocking = await collect_blocking_tasks()
    allowed, reason = can_trigger_update_from_request(request) if request is not None else (True, None)

    def _compute() -> dict[str, Any]:
        local_info = _probe_local_repo(constants.REPO_ROOT, include_worktree=preflight)
        cached = _read_json_file(_state_file())
        return _build_status_payload(
            local_info,
            cached,
            locale=locale,
            blocking_tasks=blocking,
            request_allowed=allowed,
            request_block_reason=reason,
            manual_override=manual_override,
        )

    return await asyncio.to_thread(_compute)


async def check_updates(
    *,
    force: bool = False,
    locale: str = "zh-CN",
    request: Any = None,
) -> dict[str, Any]:
    blocking = await collect_blocking_tasks()
    allowed, reason = can_trigger_update_from_request(request) if request is not None else (True, None)

    def _compute() -> dict[str, Any]:
        local_info, record = _run_check_sync(force=force, locale=locale)
        return _build_status_payload(
            local_info,
            record,
            locale=locale,
            blocking_tasks=blocking,
            request_allowed=allowed,
            request_block_reason=reason,
            manual_override=force,
        )

    return await asyncio.to_thread(_compute)


async def apply_update(*, locale: str = "zh-CN", request: Any = None) -> tuple[bool, dict[str, Any], str]:
    """执行最终预检、写入交接文件并安排优雅退出（exit code 25）。"""
    global _apply_in_progress, _requested_exit_code
    from backend.log import log

    allowed, auth_reason = can_trigger_update_from_request(request) if request is not None else (True, None)
    if not allowed:
        return False, {"reason": auth_reason or "remote_auth_required"}, "Remote update requires localhost or --auth / 远程触发更新需使用本机访问或开启 --auth 认证"

    if not is_managed_launcher() or os.environ.get("ANIMA_DEV") == "1" or not _has_uvicorn_server():
        return False, {"reason": "not_managed_launcher"}, "Launcher supervision is unavailable / 当前运行模式不支持网页内自动重启，请手动更新并重启"

    with _apply_lock:
        if _apply_in_progress:
            return False, {"reason": "update_in_progress"}, "Update is already in progress / 更新正在进行中"
        _apply_in_progress = True

    try:
        blocking = await collect_blocking_tasks()
        if blocking:
            return False, {"reason": "active_tasks", "blocking_tasks": blocking}, "Active tasks are running / 当前存在运行中的任务，请等待结束后再更新"

        def _preflight() -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
            li, rec = _run_check_sync(force=True, locale=locale)
            pl = _build_status_payload(
                li,
                rec,
                locale=locale,
                blocking_tasks=blocking,
                request_allowed=allowed,
                request_block_reason=auth_reason,
                manual_override=True,
                applying=False,
            )
            return li, rec, pl

        local_info, record, payload = await asyncio.to_thread(_preflight)
        if payload.get("check_error"):
            return False, {"reason": "check_failed", "status": payload}, f"Update check failed / 检查更新失败: {payload['check_error']}"
        if not payload["has_update"]:
            return False, {"reason": "up_to_date", "status": payload}, "Already up to date / 当前已是最新版本"
        if payload["repo_block_reason"]:
            return False, {"reason": payload["repo_block_reason"], "status": payload}, f"Repository is not ready for update / 当前仓库状态不允许自动更新: {payload['repo_block_reason']}"
        if payload["diverged"]:
            return False, {"reason": "branch_diverged", "status": payload}, "Local branch has diverged from remote / 本地分支已与远端分叉，请手动处理"

        blocking_after = await collect_blocking_tasks()
        if blocking_after:
            blocked_status = await asyncio.to_thread(
                _build_status_payload,
                local_info,
                record,
                locale=locale,
                blocking_tasks=blocking_after,
                request_allowed=allowed,
                request_block_reason=auth_reason,
                manual_override=True,
                applying=False,
            )
            return False, {"reason": "active_tasks", "blocking_tasks": blocking_after, "status": blocked_status}, "Active tasks are running / 当前存在运行中的任务，请等待结束后再更新"

        with _server_lock:
            server = _uvicorn_server
        if server is None:
            return False, {"reason": "not_managed_launcher"}, "Server graceful restart hook is unavailable / 当前运行模式不支持自动重启"

        handoff = {
            "from_version": payload["current_version"],
            "to_version": payload["target_version"],
            "from_sha": local_info["local_sha"],
            "to_sha": (record or {}).get("remote_sha") or "",
            "from_boot_id": _server_instance_id(),
            "requested_at": time.time(),
        }
        await asyncio.to_thread(_write_json_file, _pending_restart_file(), handoff)
        await asyncio.to_thread(_remove_file_quiet, _last_error_file())

        if payload["deps_changed"]:
            await asyncio.to_thread(_remove_file_quiet, constants.CACHE_DIR / "startup_env_ok.json")

        with _server_lock:
            server = _uvicorn_server
            if server is None:
                return False, {"reason": "not_managed_launcher"}, "Server graceful restart hook is unavailable / 当前运行模式不支持自动重启"
            _requested_exit_code = UPDATE_RESTART_EXIT_CODE

        loop = asyncio.get_running_loop()

        def _trigger_shutdown() -> None:
            log.debug("Graceful update restart exit code: %d", UPDATE_RESTART_EXIT_CODE)
            log.info(
                "Applying update %s -> %s; stopping server to update and restart in this window... / "
                "正在应用更新 %s -> %s，正在停止当前服务并在此窗口自动更新重启……",
                handoff["from_version"], handoff["to_version"],
                handoff["from_version"], handoff["to_version"],
            )
            server.should_exit = True

        loop.call_later(0.25, _trigger_shutdown)
        return True, {
            "boot_id": _server_instance_id(),
            "exit_code": UPDATE_RESTART_EXIT_CODE,
            "from_version": handoff["from_version"],
            "target_version": handoff["to_version"],
            "deps_changed": payload["deps_changed"],
            "changed_dep_files": payload["changed_dep_files"],
        }, ""
    finally:
        with _server_lock:
            exiting = _requested_exit_code == UPDATE_RESTART_EXIT_CODE
        if not exiting:
            with _apply_lock:
                _apply_in_progress = False


class BackgroundUpdateScheduler:
    """后台按用户配置的频率（startup / 6h / daily / weekly / off）执行只读检查。"""

    def __init__(self) -> None:
        self._task: asyncio.Task[None] | None = None
        self._startup_auto_failures: int = 0

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._startup_auto_failures = 0
        self._task = asyncio.create_task(self._loop(), name="anima-update-checker")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def _run_cycle(self) -> bool:
        interval = get_update_check_interval()
        if interval == "off":
            return False

        def _needs_check() -> bool:
            cached = _read_json_file(_state_file())
            local_info = _probe_local_repo(constants.REPO_ROOT, include_worktree=False)
            if _is_cache_fresh(cached, interval, local_info=local_info):
                return False
            if _should_defer_background_retry(
                cached,
                interval,
                local_info=local_info,
                startup_auto_failures=self._startup_auto_failures,
            ):
                return False
            return True

        if not await asyncio.to_thread(_needs_check):
            return False

        _, record = await asyncio.to_thread(_run_check_sync, force=False, locale="zh-CN")
        err = (record or {}).get("error")
        if err and err != "git_unavailable":
            if interval == "startup":
                self._startup_auto_failures += 1
        else:
            self._startup_auto_failures = 0
        return True

    async def _loop(self) -> None:
        from backend.log import log

        await asyncio.sleep(5.0)
        while True:
            try:
                await self._run_cycle()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.debug("Background update check skipped: %s", exc)
            await asyncio.sleep(300.0)


update_scheduler = BackgroundUpdateScheduler()
