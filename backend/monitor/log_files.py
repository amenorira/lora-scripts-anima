"""训练日志定位、尾部读取与索引分页。"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

from backend.constants import OUTPUT_DIR
from backend.monitor.log_parser import clean_bytes
from backend.monitor.log_index import LogIndex, extract_log_meta, get_log_index, indexed_slice
from backend.utils.file_io import read_log_tail


# ── 训练日志读取 ──────────────────────────────────────────

# 日志 tail 读取的最大字节数（实时快照读取用，约 20000+ 行）
_LOG_TAIL_BYTES = 2 * 1024 * 1024  # 2 MiB

def _tail_file(path: Path, max_bytes: int = _LOG_TAIL_BYTES) -> list[str]:
    """高效读取文件尾部内容（不加载整个文件到内存），并清理终端控制字符"""
    try:
        content = clean_bytes(read_log_tail(path, max_bytes))
        lines = content.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        return lines
    except OSError:
        return []


_log_file_cache: dict[str, tuple[float, Path]] = {}
_log_file_cache_lock = threading.Lock()
_LOG_FILE_CACHE_TTL = 10.0
_LOG_FILE_CACHE_MAX = 50  # 防止无限增长


def find_train_log_path(task_id: str, output_dir: Path | None = None, *, tracked_path: Path | None = None,
                        allow_empty: bool = False) -> Path | None:
    """查找训练日志文件路径（不读取内容）。
    优先从指定 output_dir 查找，否则扫描 output/ 子目录。结果写入路径缓存。"""
    now = time.time()
    task_id_short = task_id[:8]

    def _cache_log_path(tid: str, log_file: Path):
        """写入路径缓存（调用方需持有 _log_file_cache_lock）"""
        _log_file_cache[tid] = (now, log_file)
        if len(_log_file_cache) > _LOG_FILE_CACHE_MAX:
            oldest_key = min(_log_file_cache, key=lambda k: _log_file_cache[k][0])
            del _log_file_cache[oldest_key]

    # 先查缓存
    with _log_file_cache_lock:
        if task_id in _log_file_cache:
            cache_time, cached_path = _log_file_cache[task_id]
            if now - cache_time < _LOG_FILE_CACHE_TTL and cached_path.exists():
                return cached_path
            if tracked_path is None:
                tracked_path = cached_path

    def find_in(run_dir: Path) -> Path | None:
        empty_fallback: Path | None = None
        for log_file in sorted(run_dir.glob(f"train_{task_id_short}*.log"),
                               key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                size = log_file.stat().st_size
            except OSError:
                continue
            # 已跟踪文件被清空也要交给索引检测截断。
            if log_file == tracked_path or size > 0:
                with _log_file_cache_lock:
                    _cache_log_path(task_id, log_file)
                return log_file
            if allow_empty and empty_fallback is None:
                empty_fallback = log_file
        return empty_fallback

    if output_dir and (log_file := find_in(output_dir)):
        return log_file

    # 回退：扫描所有运行子目录
    if OUTPUT_DIR.exists():
        for run_dir in sorted(OUTPUT_DIR.iterdir(),
                              key=lambda p: p.stat().st_mtime if p.is_dir() else 0,
                              reverse=True):
            if run_dir.is_dir() and (log_file := find_in(run_dir)):
                return log_file

    return None


def find_run_log_path(run_dir_path: Path) -> Path | None:
    """在历史训练目录中查找最新的训练日志文件（不读取内容）。"""
    try:
        log_files = list(run_dir_path.glob("train_*.log"))
        if log_files:
            return max(log_files, key=lambda p: p.stat().st_mtime)
    except Exception:
        pass
    return None


@dataclass
class LiveRunLog:
    """Held by one active task and shared by its snapshots and progress stream."""
    index: LogIndex | None = None
    cursor: dict | None = None  # Only the progress stream advances the log cursor.


def empty_log_slice(offset: int = 0, limit: int = 1000, query: str = "",
                    level: str = "all", only_matches: bool = False) -> dict:
    return {
        "total": 0,
        "filtered_total": 0,
        "offset": offset,
        "limit": limit,
        "generation": 0,
        "lines": [],
        "query": query,
        "level": level if level in ("all", "warn", "error") else "all",
        "only_matches": bool(only_matches),
        "match_indices": [],
        "matches_truncated": False,
        **extract_log_meta(),
    }


def read_log_slice(log_path: Path | None, offset: int = 0, limit: int = 1000,
                   query: str = "", tail: bool = False, *, tail_cursor: tuple[int, int] | None = None,
                   live: LiveRunLog | None = None, level: str = "all",
                   only_matches: bool = False, match_idx: int | None = None,
                   anchor_line: int | None = None) -> dict:
    """读取日志文件的指定行区间（分页）+ 可选级别筛选与全文件搜索。"""
    empty = empty_log_slice(offset, limit, query, level, only_matches)
    try:
        if not log_path:
            return empty
        index = get_log_index(log_path)
        if live is not None:
            live.index = index
        return indexed_slice(
            log_path, offset, limit, query, tail,
            index=index, tail_cursor=tail_cursor,
            level=level, only_matches=only_matches, match_idx=match_idx,
            anchor_line=anchor_line,
        )
    except FileNotFoundError:
        return empty
