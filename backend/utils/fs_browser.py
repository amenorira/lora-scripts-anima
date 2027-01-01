"""内置文件/文件夹浏览器的后端目录导航、快捷根发现与异步统计工具。

设计原则：
- 目录浏览（list_directory）仅执行单层轻量 scandir + stat，确保任意目录毫秒级响应；
- 数据集图片/打标统计拆分至 collect_dir_stats，由前端渲染列表后异步补齐；
- 返回路径复用 constants.to_logical_path(preserve_symlinks=True)，项目内保持简洁相对路径，
  项目外保留绝对路径，与原生文件选择器及训练路径解析完全一致。
"""

from __future__ import annotations

from collections import deque
import concurrent.futures
import ctypes
import os
import re
import sys
import time
from pathlib import Path
from typing import Iterable

from backend import constants as _constants
from backend.utils.file_io import is_link_or_junction
from backend.utils.image_formats import SOURCE_IMAGE_EXTENSIONS

_SUBSET_DIR_RE = re.compile(r"^\d+_.+")
_RUN_DIR_TIMESTAMP_RE = re.compile(r"_\d{8}_\d{6}_[0-9a-fA-F]{6,}$")
_RUN_MARKER_FILES = ("run_info.txt", "task_meta.json", "output_dir.txt")

_COMMON_SKIP_DIRS = {
    ".ipynb_checkpoints",
    ".DS_Store",
    "__pycache__",
}
_WIN_ROOT_SKIP_DIRS = {
    "$recycle.bin",
    "system volume information",
    "recovery",
    "config.msi",
    "msocache",
    "documents and settings",
    "perflogs",
    "$winreagent",
}
_POSIX_ROOT_SKIP_DIRS = {
    "proc",
    "sys",
    "dev",
    "run",
    "snap",
}
_STATE_SCAN_SKIP_DIRS = {"sample", "log", "logs"}
_INVALID_WINDOWS_CHARS = set('<>:"/\\|?*')

_DATASET_STATS_MAX_ENTRIES = 5000
_DATASET_STATS_TIMEOUT_SEC = 1.5
_MAX_STATS_BATCH = 40
_MAX_DIR_MODE_REF_FILES = 120
_MAX_NON_RECURSIVE_ENTRIES = 2000


def default_storage_roots() -> dict[str, Path]:
    return {
        "models": _constants.SD_MODELS_DIR,
        "train": _constants.TRAIN_DIR,
        "output": _constants.OUTPUT_DIR,
        "config": _constants.CONFIG_DIR,
        "repo": _constants.REPO_ROOT,
    }


def to_picker_path(path: str | Path) -> str:
    """复用项目可逆逻辑路径转换，不穿透符号链接目录（项目根本身返回完整路径避免孤立的 "."）。"""
    res = _constants.to_logical_path(path, preserve_symlinks=True)
    return Path(path).as_posix() if res == "." else res


def validate_folder_name(raw_name: object) -> str:
    """校验单个新建目录名称（不含分隔符、路径穿越或控制字符）。"""
    if not isinstance(raw_name, str):
        raise ValueError("名称不能为空")
    name = raw_name.strip()
    if not name or name in {".", ".."} or ".." in name:
        raise ValueError("名称无效")
    if any(ch in _INVALID_WINDOWS_CHARS or ch == "\x00" for ch in name):
        raise ValueError("名称包含非法字符")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        raise ValueError("名称不能包含控制字符")
    if name.endswith("."):
        raise ValueError("名称不能以点号结尾")
    return name


def resolve_browse_path(
    raw: str | None,
    *,
    roots: dict[str, Path] | None = None,
    default_dir: Path | None = None,
) -> Path:
    """将逻辑路径或绝对路径规范化为本地 Path（不主动 resolve 穿透符号链接）。"""
    storage = roots or default_storage_roots()
    text = (raw or "").strip() if isinstance(raw, str) else ""
    if "\x00" in text:
        raise ValueError("无效路径")
    if not text:
        return default_dir or storage["train"]

    # Windows 盘符写法：补全 "D:"，拒绝无斜杠的盘符相对路径如 "D:foo" 及无盘符单斜杠路径如 "/models"
    if sys.platform == "win32":
        if len(text) >= 2 and text[1] == ":" and text[0].isalpha():
            if len(text) == 2:
                text = text + "\\"
            elif text[2] not in ("/", "\\"):
                raise ValueError("无效路径")
        elif text.startswith(("/", "\\")) and not text.startswith(("\\\\", "//")):
            raise ValueError("无效路径")

    candidate = Path(text).expanduser()
    if candidate.is_absolute():
        return Path(os.path.normpath(str(candidate)))

    # 逻辑前缀映射：./models / models / ./train / output / config
    normalized = text.replace("\\", "/")
    if normalized.startswith("./"):
        normalized = normalized[2:]
    parts = [p for p in normalized.split("/") if p and p != "."]
    logical_map = {
        "models": storage["models"],
        "train": storage["train"],
        "output": storage["output"],
        "config": storage["config"],
    }
    if parts and parts[0] in logical_map:
        mapped = logical_map[parts[0]].joinpath(*parts[1:])
        return Path(os.path.normpath(str(mapped)))

    return Path(os.path.normpath(str(storage["repo"] / candidate)))


def _match_logical_root(path: Path, roots: dict[str, Path]) -> tuple[str, Path, Path] | None:
    """若 path 落在四大存储根之一内，优先做不穿透符号链接的匹配，再回退 resolve 匹配。"""
    order = ("output", "models", "train", "config")
    for key in order:
        base = roots[key]
        try:
            rel = path.relative_to(base)
            return key, base, rel
        except ValueError:
            continue
    try:
        resolved = path.resolve()
    except OSError:
        return None
    for key in order:
        base = roots[key]
        try:
            rel = resolved.relative_to(base.resolve())
            return key, base, rel
        except (ValueError, OSError):
            continue
    return None


def build_breadcrumbs(path: Path, roots: dict[str, Path]) -> list[dict[str, str]]:
    """构造面包屑列表：项目内从逻辑根起始，项目外从盘符或 / 起始。"""
    matched = _match_logical_root(path, roots)
    if matched is not None:
        key, base, rel = matched
        crumbs = [{"label": key, "path": to_picker_path(base)}]
        acc = base
        for part in rel.parts:
            acc = acc / part
            crumbs.append({"label": part, "path": to_picker_path(acc)})
        return crumbs

    # 项目外绝对路径
    crumbs: list[dict[str, str]] = []
    parts = path.parts
    if not parts:
        return [{"label": str(path), "path": to_picker_path(path)}]

    acc = Path(parts[0])
    first_raw = parts[0].replace("\\", "/")
    first_label = first_raw.rstrip("/") if (len(first_raw) >= 2 and first_raw[1] == ":") else first_raw
    crumbs.append({"label": first_label, "path": acc.as_posix()})
    for part in parts[1:]:
        acc = acc / part
        crumbs.append({"label": part, "path": acc.as_posix()})
    return crumbs


def _parent_browse_path(path: Path) -> str | None:
    """返回上一级路径；项目逻辑根可以继续向上浏览真实父目录，磁盘根目录返回 None。"""
    parent = path.parent
    if parent == path:
        return None
    return to_picker_path(parent)


def _list_windows_drives() -> list[dict[str, str]]:
    drives: list[dict[str, str]] = []
    try:
        buf = ctypes.create_unicode_buffer(256)
        length = ctypes.windll.kernel32.GetLogicalDriveStringsW(len(buf), buf)
        raw_list = [d for d in buf[:length].split("\x00") if d] if length else []
    except Exception:
        raw_list = [f"{chr(c)}:\\" for c in range(ord("A"), ord("Z") + 1) if os.path.exists(f"{chr(c)}:\\")]

    for raw in raw_list:
        p = Path(raw)
        try:
            if not p.exists():
                continue
        except OSError:
            continue
        posix = p.as_posix()
        label = posix.rstrip("/") + "/"
        drives.append({"id": posix, "label": label, "path": posix})
    return drives


def _list_posix_external_roots() -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen: set[str] = set()

    def _add(label: str, path: Path, *, kind: str = "") -> None:
        try:
            if not path.exists() or not path.is_dir():
                return
            key = str(path)
            if key in seen:
                return
            seen.add(key)
            item = {"id": key, "label": label, "path": key}
            if kind:
                item["kind"] = kind
            items.append(item)
        except OSError:
            return

    home = Path.home()
    _add("~", home, kind="home")
    for candidate in ("/workspace", "/root/autodl-tmp", "/mnt", "/media", "/Volumes", "/data"):
        p = Path(candidate)
        if p != home:
            _add(candidate, p)
    _add("/", Path("/"))
    return items


def list_fs_roots(roots: dict[str, Path] | None = None) -> dict:
    """返回项目存储根与本机其他位置。"""
    storage = roots or default_storage_roots()
    project_roots: list[dict] = []
    for key in ("models", "train", "output", "config"):
        p = storage[key]
        try:
            exists = p.exists() and p.is_dir()
        except OSError:
            exists = False
        project_roots.append({
            "key": key,
            "label": key,
            "path": to_picker_path(p),
            "real_path": p.as_posix(),
            "exists": exists,
        })

    if sys.platform == "win32":
        external_roots = _list_windows_drives()
        try:
            home = Path.home()
            if home.exists() and home.is_dir():
                home_posix = home.as_posix()
                external_roots.insert(0, {"id": home_posix, "label": home.name or "Home", "path": home_posix, "kind": "home"})
        except OSError:
            pass
    else:
        external_roots = _list_posix_external_roots()

    return {
        "project_roots": project_roots,
        "external_roots": external_roots,
    }


def _should_skip_dir(name: str, current_dir: Path) -> bool:
    if name.startswith(".") or name in _COMMON_SKIP_DIRS:
        return True
    low = name.lower()
    if sys.platform == "win32" and current_dir.parent == current_dir and low in _WIN_ROOT_SKIP_DIRS:
        return True
    if sys.platform != "win32" and str(current_dir) == "/" and low in _POSIX_ROOT_SKIP_DIRS:
        return True
    return False


def _is_run_dir(dir_path: Path, name: str, *, is_state: bool = False) -> bool:
    if is_state or _RUN_DIR_TIMESTAMP_RE.search(name):
        return True
    for marker in _RUN_MARKER_FILES:
        try:
            if (dir_path / marker).is_file():
                return True
        except OSError:
            continue
    return False


def _dir_entry(entry_path: Path, name: str, mtime: float, *, rel_dir: str = "", is_run_dir: bool = False, is_state: bool = False) -> dict:
    return {
        "name": name,
        "path": to_picker_path(entry_path),
        "type": "dir",
        "ext": "",
        "size_bytes": 0,
        "mtime": mtime,
        "rel_dir": rel_dir,
        "is_subset": bool(_SUBSET_DIR_RE.match(name)),
        "is_run_dir": is_run_dir,
        "is_state": is_state,
    }


def _file_entry(entry_path: str | Path, name: str, ext: str, size_bytes: int, mtime: float, *, rel_dir: str = "") -> dict:
    return {
        "name": name,
        "path": to_picker_path(entry_path),
        "type": "file",
        "ext": ext,
        "size_bytes": size_bytes,
        "mtime": mtime,
        "rel_dir": rel_dir,
        "is_subset": False,
        "is_run_dir": False,
        "is_state": False,
    }


def _list_response(target: Path, logical_current: str, storage: dict[str, Path], *, exists: bool, entries: list[dict], dir_summary: dict | None = None, truncated: bool = False) -> dict:
    return {
        "exists": exists,
        "current_path": logical_current,
        "parent_path": _parent_browse_path(target),
        "breadcrumbs": build_breadcrumbs(target, storage),
        "dir_summary": dir_summary,
        "entries": entries,
        "truncated": truncated,
    }


def list_directory(
    raw_path: str | None,
    *,
    mode: str = "file",
    exts: Iterable[str] | None = None,
    show_all: bool = False,
    recursive: bool = False,
    roots: dict[str, Path] | None = None,
    max_entries: int = 6000,
    max_results: int = 800,
    max_depth: int = 6,
) -> dict:
    """单层或受限递归列出目录条目，毫秒级返回。"""
    storage = roots or default_storage_roots()
    target = resolve_browse_path(raw_path, roots=storage)
    logical_current = to_picker_path(target)

    if not target.exists():
        # 若请求的是尚未创建的项目存储根本身，返回空可浏览状态
        matched_root = _match_logical_root(target, storage)
        is_uncreated_root = matched_root is not None and not matched_root[2].parts
        return _list_response(target, logical_current, storage, exists=is_uncreated_root, entries=[])

    if not target.is_dir():
        raise ValueError("目标路径不是目录")

    allowed_exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in (exts or []) if e}
    detect_runs = mode == "dest-dir"
    state_checker = None
    if detect_runs or mode == "state" or recursive:
        try:
            from backend.monitor.artifacts import _is_training_state_dir as state_checker
        except Exception:
            state_checker = None

    items: list[dict] = []
    truncated = False
    dir_summary: dict | None = None

    if not recursive:
        dir_count = 0
        file_count = 0
        file_limit = _MAX_NON_RECURSIVE_ENTRIES if mode == "file" else _MAX_DIR_MODE_REF_FILES
        collect_summary = mode == "dir"
        summary_scanned = 0
        img_stems: list[str] = []
        txt_stems: set[str] = set()
        try:
            with os.scandir(target) as it:
                for entry in it:
                    name = entry.name
                    if name.startswith("."):
                        continue
                    try:
                        is_dir = entry.is_dir(follow_symlinks=True)
                    except OSError:
                        continue
                    if is_dir:
                        if _should_skip_dir(name, target):
                            continue
                        if dir_count >= _MAX_NON_RECURSIVE_ENTRIES:
                            truncated = True
                            if file_count >= file_limit and (not collect_summary or summary_scanned >= 4000):
                                break
                            continue
                        try:
                            mtime = entry.stat(follow_symlinks=True).st_mtime
                        except OSError:
                            mtime = 0.0
                        entry_path = Path(entry.path)
                        is_state = bool(state_checker and state_checker(entry_path))
                        is_run = bool(detect_runs and _is_run_dir(entry_path, name, is_state=is_state))
                        dir_count += 1
                        items.append(_dir_entry(entry_path, name, mtime, is_run_dir=is_run, is_state=is_state))
                    else:
                        stem, ext_raw = os.path.splitext(name)
                        ext = ext_raw.lower()
                        try:
                            if not entry.is_file(follow_symlinks=True):
                                continue
                        except OSError:
                            continue
                        if collect_summary and summary_scanned < 4000 and not name.startswith("__"):
                            summary_scanned += 1
                            if ext == ".txt":
                                txt_stems.add(os.path.normcase(stem))
                            elif ext in SOURCE_IMAGE_EXTENSIONS:
                                img_stems.append(os.path.normcase(stem))
                        if mode == "file" and not show_all and allowed_exts and ext not in allowed_exts:
                            continue
                        if file_count >= file_limit:
                            truncated = True
                            if dir_count >= _MAX_NON_RECURSIVE_ENTRIES and (not collect_summary or summary_scanned >= 4000):
                                break
                            continue
                        try:
                            st = entry.stat(follow_symlinks=True)
                        except OSError:
                            continue
                        file_count += 1
                        items.append(_file_entry(entry.path, name, ext, st.st_size, st.st_mtime))
        except PermissionError as exc:
            raise PermissionError(f"没有访问该目录的权限：{logical_current}") from exc
        if img_stems:
            captioned = sum(1 for s in img_stems if s in txt_stems)
            dir_summary = {"images": len(img_stems), "captioned": captioned}
    else:
        # 受限递归检索（供勾选「含子目录」时使用）
        visited = 0
        seen_dirs: set[Path] = set()
        pending: deque[tuple[Path, int, str]] = deque([(target, 0, "")])
        while pending and visited < max_entries and len(items) < max_results:
            cur_dir, depth, rel_prefix = pending.popleft()
            try:
                resolved = cur_dir.resolve()
                if resolved in seen_dirs:
                    continue
                seen_dirs.add(resolved)
            except OSError:
                continue

            subdirs: list[tuple[Path, int, str]] = []
            try:
                with os.scandir(cur_dir) as it:
                    for entry in it:
                        visited += 1
                        if visited > max_entries:
                            truncated = True
                            break
                        name = entry.name
                        if name.startswith("."):
                            continue
                        try:
                            is_dir = entry.is_dir(follow_symlinks=True)
                        except OSError:
                            continue
                        if is_dir:
                            if _should_skip_dir(name, cur_dir):
                                continue
                            sub_path = Path(entry.path)
                            sub_rel = f"{rel_prefix}/{name}" if rel_prefix else name
                            is_state = bool(state_checker and state_checker(sub_path))
                            if mode != "file":
                                try:
                                    mtime = entry.stat(follow_symlinks=True).st_mtime
                                except OSError:
                                    mtime = 0.0
                                is_run = bool(detect_runs and _is_run_dir(sub_path, name, is_state=is_state))
                                items.append(_dir_entry(sub_path, name, mtime, rel_dir=rel_prefix, is_run_dir=is_run, is_state=is_state))
                                if len(items) >= max_results:
                                    truncated = True
                                    break
                            if depth < max_depth:
                                if is_state or (mode == "state" and name.lower() in _STATE_SCAN_SKIP_DIRS):
                                    continue
                                subdirs.append((sub_path, depth + 1, sub_rel))
                        elif mode == "file":
                            ext = os.path.splitext(name)[1].lower()
                            if not show_all and allowed_exts and ext not in allowed_exts:
                                continue
                            try:
                                if not entry.is_file(follow_symlinks=True):
                                    continue
                                st = entry.stat(follow_symlinks=True)
                            except OSError:
                                continue
                            items.append(_file_entry(entry.path, name, ext, st.st_size, st.st_mtime, rel_dir=rel_prefix))
                            if len(items) >= max_results:
                                truncated = True
                                break
            except OSError:
                continue
            pending.extend(subdirs)

    return _list_response(target, logical_current, storage, exists=True, entries=items, dir_summary=dir_summary, truncated=truncated)


def dataset_folder_stats(
    folder: Path,
    *,
    max_entries: int = _DATASET_STATS_MAX_ENTRIES,
    timeout_sec: float = _DATASET_STATS_TIMEOUT_SEC,
    include_subsets: bool = True,
    follow_dir_symlinks: bool = True,
) -> dict:
    """递归统计数据集目录的图片数、已打标数（可选含直接子集数，带条目与时间上限）。"""
    images = 0
    captioned = 0
    subsets = 0
    visited = 0
    truncated = False
    deadline = time.monotonic() + timeout_sec
    seen_dirs: set[Path] = set()
    pending: list[tuple[Path, int]] = [(folder, 0)]

    while pending:
        if visited >= max_entries or time.monotonic() >= deadline:
            truncated = True
            break
        current, depth = pending.pop()
        try:
            resolved_cur = current.resolve()
            if resolved_cur in seen_dirs:
                continue
            seen_dirs.add(resolved_cur)
        except OSError:
            continue
        file_names: list[str] = []
        txt_stems: set[str] = set()
        subdirs: list[tuple[Path, int]] = []
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if entry.name.startswith((".", "__")):
                        continue
                    visited += 1
                    if visited > max_entries:
                        truncated = True
                        break
                    try:
                        if entry.is_file(follow_symlinks=True):
                            stem, ext = os.path.splitext(entry.name)
                            ext_low = ext.lower()
                            if ext_low == ".txt":
                                txt_stems.add(os.path.normcase(stem))
                            elif ext_low in SOURCE_IMAGE_EXTENSIONS:
                                file_names.append(os.path.normcase(stem))
                        elif entry.is_dir(follow_symlinks=follow_dir_symlinks):
                            if include_subsets and depth == 0 and _SUBSET_DIR_RE.match(entry.name):
                                subsets += 1
                            subdirs.append((Path(entry.path), depth + 1))
                    except OSError:
                        continue
        except OSError:
            continue
        for stem in file_names:
            images += 1
            if stem in txt_stems:
                captioned += 1
        if truncated:
            break
        pending.extend(reversed(subdirs))

    res = {"images": images, "captioned": captioned}
    if include_subsets:
        res["subsets"] = subsets
    if truncated:
        res["truncated"] = True
    return res


def collect_dir_stats(
    raw_paths: list[str],
    *,
    roots: dict[str, Path] | None = None,
) -> dict[str, dict]:
    """批量异步统计数据集目录元数据，上限每次 40 个。"""
    storage = roots or default_storage_roots()
    targets: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for raw in (raw_paths or [])[:_MAX_STATS_BATCH]:
        if not isinstance(raw, str) or not raw.strip() or raw in seen:
            continue
        seen.add(raw)
        try:
            p = resolve_browse_path(raw, roots=storage)
            if p.exists() and p.is_dir():
                targets.append((raw, p))
        except (ValueError, OSError):
            continue

    if not targets:
        return {}

    def _one(pair: tuple[str, Path]) -> tuple[str, dict]:
        raw_key, folder = pair
        return raw_key, dataset_folder_stats(folder)

    if len(targets) == 1:
        k, v = _one(targets[0])
        return {k: v}

    workers = min(4, len(targets))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fs-stats") as pool:
        return dict(pool.map(_one, targets))


def create_directory_anywhere(
    parent_raw: str | None,
    name_raw: object,
    *,
    roots: dict[str, Path] | None = None,
) -> tuple[int, dict]:
    """在任意合法已存在父目录（或尚未创建的项目存储根）下创建子目录。"""
    storage = roots or default_storage_roots()
    try:
        name = validate_folder_name(name_raw)
    except ValueError as exc:
        return 400, {"status": "error", "message": str(exc)}

    try:
        display_parent = resolve_browse_path(parent_raw, roots=storage, default_dir=storage["train"])
    except (ValueError, OSError) as exc:
        return 400, {"status": "error", "message": str(exc)}

    try:
        parent_resolved = display_parent.resolve()
    except OSError as exc:
        return 400, {"status": "error", "message": f"父路径无效：{exc}"}

    if not parent_resolved.exists():
        project_root_paths: set[Path] = set()
        for k in ("models", "train", "output", "config"):
            try:
                project_root_paths.add(storage[k].resolve())
            except OSError:
                continue
        if parent_resolved in project_root_paths:
            try:
                parent_resolved.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                return 500, {"status": "error", "message": f"无法创建父目录：{exc}"}
        else:
            return 400, {"status": "error", "message": "父目录不存在"}

    if not parent_resolved.is_dir():
        return 400, {"status": "error", "message": "父路径不是目录"}

    target = parent_resolved / name
    if target.exists() or is_link_or_junction(target):
        return 409, {"status": "error", "message": "目录已存在"}

    try:
        target_resolved = target.resolve()
    except OSError as exc:
        return 400, {"status": "error", "message": f"目标路径无效：{exc}"}

    if target_resolved.parent != parent_resolved:
        return 403, {"status": "error", "message": "目标路径越界"}

    try:
        target.mkdir(exist_ok=False)
    except FileExistsError:
        return 409, {"status": "error", "message": "目录已存在"}
    except PermissionError:
        return 403, {"status": "error", "message": "没有在该目录创建文件夹的权限"}
    except OSError as exc:
        return 500, {"status": "error", "message": f"创建文件夹失败：{exc}"}

    return 200, {
        "status": "success",
        "path": to_picker_path(display_parent / name),
        "name": name,
    }
