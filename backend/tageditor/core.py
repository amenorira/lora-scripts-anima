"""
Tag Editor 核心 — 文件操作、标签读写、图片扫描
"""
from __future__ import annotations

import hashlib
import os
import shutil
import threading
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from backend.training.config.storage_paths import resolve_training_path
from backend.utils.file_io import atomic_write_text, open_read
from backend.utils.image_formats import EDITOR_IMAGE_EXTENSIONS as IMAGE_EXTENSIONS

CAPTION_EXTENSIONS = (".txt", ".caption")
_dataset_locks: dict[str, threading.RLock] = {}
_dataset_locks_guard = threading.Lock()
_cache_lock = threading.RLock()


def resolve_dir(dir_path: str) -> Path:
    return resolve_training_path(dir_path)


def is_within(path: Path, root: Path, *, resolved: bool = False) -> bool:
    """Return True if path is located inside root (inclusive)."""
    if not resolved:
        path = path.resolve()
        root = root.resolve()
    return path.is_relative_to(root)


def find_caption(img_path: Path) -> Path | None:
    """查找图片对应的标签文件 (.txt / .caption)"""
    for ext in CAPTION_EXTENSIONS:
        cap = img_path.with_suffix(ext)
        if cap.exists():
            return cap
    return None


def caption_candidates(img_path: Path, *, scan: dict[str, os.DirEntry] | None = None) -> list[Path]:
    """Return existing caption files in deterministic priority order."""
    candidates = [img_path.with_suffix(ext) for ext in CAPTION_EXTENSIONS]
    if scan is None:
        return [cap for cap in candidates if cap.exists()]
    return [
        cap for cap in candidates
        if (entry := scan.get(os.path.normcase(str(cap)))) is not None
        and (not entry.is_symlink() or cap.exists())
    ]


def read_caption_snapshot(cap_path: Path) -> tuple[str, str, int]:
    """Read text and its revision from one handle; never hide unreadable files."""
    try:
        with open_read(cap_path) as handle:
            before = os.fstat(handle.fileno())
            data = handle.read()
            stat = os.fstat(handle.fileno())
    except FileNotFoundError:
        return "", "missing", 0
    if (before.st_mtime_ns, before.st_size) != (stat.st_mtime_ns, stat.st_size):
        raise OSError(f"Caption changed while reading / 读取期间标签发生变化: {cap_path}")
    digest = hashlib.sha1(data).hexdigest()
    # The editor, transaction rollback and timeline share this exact text.
    # Decode strictly so invalid UTF-8 stops editing and preserves the original file.
    text = data.decode("utf-8")
    return text, f"{stat.st_mtime_ns}:{stat.st_size}:{digest}", stat.st_mtime_ns


def caption_revision(cap_path: Path) -> str:
    """Return the same revision used by caption snapshots and save conflicts."""
    return read_caption_snapshot(cap_path)[1]


def restore_caption_state(cap_path: Path, existed: bool, text: str) -> None:
    """Restore a previously captured caption state for transaction rollback."""
    if existed:
        atomic_write_text(cap_path, text)
    else:
        cap_path.unlink(missing_ok=True)


@contextmanager
def dataset_lock(dir_path: Path):
    """Serialize writes and restores for a canonical dataset directory."""
    key = str(dir_path.resolve())
    with _dataset_locks_guard:
        lock = _dataset_locks.setdefault(key, threading.RLock())
    with lock:
        yield


def read_tags(cap_path: Path) -> str:
    """读取标签文件内容"""
    try:
        return read_caption_snapshot(cap_path)[0]
    except Exception:
        return ""


def write_tags(cap_path: Path, tags: str, create_backup: bool = False) -> bool:
    """Atomically write a caption. Legacy .bak creation is opt-in only."""
    try:
        if create_backup and cap_path.exists():
            bak_path = cap_path.with_suffix(cap_path.suffix + ".bak")
            if not bak_path.exists():
                try:
                    shutil.copy2(cap_path, bak_path)
                except Exception:
                    pass
        atomic_write_text(cap_path, tags)
        return True
    except Exception:
        return False


def build_image_entry(p: Path, base_dir: Path, *, scan: dict[str, os.DirEntry] | None = None) -> dict:
    """构建单张图片的条目字典（scan_dataset / scan_selected_images 共用）。"""
    candidates = caption_candidates(p, scan=scan)
    image = p if scan is None else scan[os.path.normcase(str(p))]
    cap = candidates[0] if candidates else None
    tags, revision, modified_ns = read_caption_snapshot(cap) if cap else ("", "missing", 0)
    try:
        rel = str(p.relative_to(base_dir)).replace("\\", "/")
    except ValueError:
        rel = p.name
    return {
        "name": p.name,
        "path": str(p),
        "rel_path": rel,
        "tags": tags,
        "has_caption": revision != "missing",
        "caption_path": str(cap) if cap else str(p.with_suffix(CAPTION_EXTENSIONS[0])),
        "caption_revision": revision,
        "caption_conflict": len(candidates) > 1,
        "modified_ns": max(image.stat().st_mtime_ns, modified_ns),
    }


def scan_dataset(dir_path: Path, recursive: bool = True) -> tuple[list[dict], list[dict]]:
    """单次扫描图片、标签文本与标签频率，避免同一目录重复遍历。"""
    images = []
    counter: Counter = Counter()
    glob_method = dir_path.rglob if recursive else dir_path.glob
    for p in glob_method("*"):
        if p.name.startswith(".") or p.suffix.lower() not in IMAGE_EXTENSIONS or not p.is_file():
            continue
        entry = build_image_entry(p, dir_path)
        counter.update(tag_list(entry["tags"]))
        images.append(entry)
    images.sort(key=lambda x: x["name"])
    tags_data = [{"tag": tag, "count": count} for tag, count in counter.most_common()]
    return images, tags_data


def dataset_disk_state(
    dir_path: Path, recursive: bool, *, scan: dict[str, os.DirEntry] | None = None,
) -> tuple[set[str], dict[str, tuple[int, int]]]:
    """List image paths and caption metadata without opening any files."""
    images = set()
    captions = {}
    directories = [dir_path]
    while directories:
        directory = directories.pop()
        try:
            children = os.scandir(directory)
        except (FileNotFoundError, PermissionError):
            if directory == dir_path:
                raise
            continue
        with children:
            for child in children:
                _, dot, suffix = child.name.rpartition(".")
                extension = dot + suffix.lower() if dot else ""
                # Keep entries only for the initial read, never for polling or writes.
                if scan is not None and (extension in IMAGE_EXTENSIONS or extension in CAPTION_EXTENSIONS):
                    scan[os.path.normcase(child.path)] = child
                if recursive and child.is_dir(follow_symlinks=False):
                    directories.append(child.path)
                    continue
                if extension in IMAGE_EXTENSIONS and not child.name.startswith(".") and child.is_file():
                    images.add(child.path)
                elif extension in CAPTION_EXTENSIONS and child.is_file():
                    try:
                        stat = child.stat()
                    except FileNotFoundError:
                        continue
                    captions[child.path] = (stat.st_mtime_ns, stat.st_size)
    return images, captions


def scan_selected_images(dir_path: Path, selected_paths: set[str]) -> list[dict]:
    """Read tags for the selected images only."""
    dir_resolved = dir_path.resolve()
    images = []
    for spath in selected_paths:
        p = Path(spath).resolve()
        if p.name.startswith(".") or p.suffix.lower() not in IMAGE_EXTENSIONS or not p.is_file():
            continue
        if not is_within(p, dir_resolved, resolved=True):
            continue
        images.append(build_image_entry(p, dir_resolved))
    images.sort(key=lambda x: x["name"])
    return images


def tag_list(tags_str: str) -> list[str]:
    """逗号分隔字符串 → 去空格的标签列表"""
    return [t.strip() for t in tags_str.lstrip("\ufeff").split(",") if t.strip()]


def tag_str(tag_list: list[str]) -> str:
    """标签列表 → 逗号分隔字符串"""
    return ", ".join(tag_list)


# ── 缓存 ────────────────────────────────────────────────────────
_scan_dataset_cache: dict[str, tuple[float, tuple[list[dict], list[dict]]]] = {}
_CACHE_TTL = 300  # seconds


def _get_cached_tags(dir_path: Path, recursive: bool = True) -> list[dict]:
    _, tags_data = get_cached_scan_dataset(dir_path, recursive=recursive)
    return tags_data


def get_cached_scan_dataset(dir_path: Path, recursive: bool = True) -> tuple[list[dict], list[dict]]:
    """返回缓存的图片与标签统计；两者始终来自同一次目录扫描。"""
    cache_key = f"{dir_path.resolve()}:{recursive}"
    now = time.time()
    with _cache_lock:
        if cache_key in _scan_dataset_cache:
            ts, data = _scan_dataset_cache[cache_key]
            if now - ts < _CACHE_TTL:
                return data
    data = scan_dataset(dir_path, recursive=recursive)
    cache_dataset_scan(dir_path, recursive, data, now)
    return data


def cache_dataset_scan(
    dir_path: Path, recursive: bool, data: tuple[list[dict], list[dict]], started_at: float,
) -> None:
    cache_key = f"{dir_path.resolve()}:{recursive}"
    with _cache_lock:
        current = _scan_dataset_cache.get(cache_key)
        if current is None or started_at >= current[0]:
            _scan_dataset_cache[cache_key] = (started_at, data)


def get_cached_scan_images(dir_path: Path, recursive: bool = True) -> list[dict]:
    """兼容旧调用：返回缓存数据集中的图片列表。"""
    images, _ = get_cached_scan_dataset(dir_path, recursive=recursive)
    return images


def _invalidate_cache(dir_path: Path, recursive: bool | None = None) -> None:
    """Invalidate caches for the given directory.
    If recursive is None, clear both recursive=True and recursive=False variants."""
    if recursive is None:
        for r in (True, False):
            cache_key = f"{dir_path.resolve()}:{r}"
            with _cache_lock:
                _scan_dataset_cache.pop(cache_key, None)
    else:
        cache_key = f"{dir_path.resolve()}:{recursive}"
        with _cache_lock:
            _scan_dataset_cache.pop(cache_key, None)


def get_autocomplete(dir_path: Path, prefix: str, limit: int = 20, recursive: bool = True) -> list[str]:
    """标签自动补全：返回以 prefix 开头的标签（按频率排序）"""
    tags_data = _get_cached_tags(dir_path, recursive=recursive)
    prefix_lower = prefix.lower()
    results = [t["tag"] for t in tags_data if t["tag"].lower().startswith(prefix_lower)]
    return results[:limit]
