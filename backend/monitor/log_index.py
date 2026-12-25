"""Bounded, incremental byte indexes for normalized training-log rows.

Only offsets and compact severity/error indexes are retained. The last two
logical rows are re-read on append to handle incomplete records and terminal
separators at the end of the file. Full-file searches run outside index.lock
so live log tailing never stalls on a slow search scan.
"""
from __future__ import annotations

from array import array
from bisect import bisect_left
from collections import OrderedDict
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
import os
import re
import threading
from weakref import WeakValueDictionary

from backend.monitor.log_parser import clean_bytes, record_frame_offsets, MAX_SEARCH_MATCHES


_RECORD_RE = re.compile(
    r"^(?:(?:\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:[.,]\d+)?|\[\d{2}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\])\s+|\s*)"
    r"(DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL|FATAL)\s+(.*)$"
)
_SOURCE_TAIL_RE = re.compile(r"^(.*\S)[ \t]+([\w.-]+\.py:\d+)$")
_PIPE_WARN_RE = re.compile(r"(?:^\s*\[[^\s\]]+\]|\|[^|\r\n]*)-WARNING:\s*(.+)$")
_PY_WARN_RE = re.compile(
    r"(?:^|:\s*)(?:Syntax|User|Future|Deprecation|PendingDeprecation|Runtime|Resource|Import|Bytes|Unicode)Warning:\s*(.*)$"
)
_GLOG_WARN_RE = re.compile(r"^[ \t]*W\d{4}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?\s+(.*)$")
_TRACEBACK_START_RE = re.compile(r"^\s*Traceback \(most recent call last\):", re.IGNORECASE)
_EXC_LINE_RE = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit)(?::.*)?$")
_STANDALONE_ERR_RE = re.compile(
    r"(?i:CUDA out of memory|OutOfMemoryError|exited with code [1-9])|^[ \t]*[A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit):"
)
_FAST_SEVERITY_MARKERS_LOWER = (
    b"warn", b"error", b"critical", b"fatal", b"traceback",
    b"exception:", b"interrupt:", b"exit:", b"out of memory", b"exited with code",
)


@dataclass
class LogIndex:
    stamp: tuple = ()
    generation: int = 0
    offsets: array = field(default_factory=lambda: array("Q"))
    tail: bytes = b""
    search: tuple = ()
    warn_indices: array = field(default_factory=lambda: array("I"))
    warn_event_rows: array = field(default_factory=lambda: array("I"))
    error_indices: array = field(default_factory=lambda: array("I"))
    error_event_rows: array = field(default_factory=lambda: array("I"))
    error_summaries: list[tuple[int, str]] = field(default_factory=list)
    last_warn_run: tuple[int, int, str] = (-2, -2, "")
    last_error_run: tuple[int, int, str] = (-2, -2, "")
    in_traceback_row: int = -2
    last_tb_range: tuple[int, int] = (-2, -2)
    lock: object = field(default_factory=threading.RLock)


_indexes: OrderedDict[str, LogIndex] = OrderedDict()
_open_indexes: WeakValueDictionary[str, LogIndex] = WeakValueDictionary()
_lock = threading.RLock()
_generations = count(1)
_SEARCH_CHUNK_BYTES = 512 * 1024
_SPARSE_COALESCE_GAP = 64 * 1024
_SPARSE_SEARCH_BATCH = 512

LOG_META_DEFAULTS: dict[str, object] = {
    "warn_count": 0,
    "warn_lines": 0,
    "error_count": 0,
    "error_lines": 0,
    "error_line": None,
    "error_headline": "",
    "file_size": 0,
    "file_name": "",
}


def extract_log_meta(source: dict | None = None, *, prefix: str = "") -> dict:
    """Copy normalized log metadata fields with optional key prefix."""
    src = source or {}
    return {f"{prefix}{key}": src.get(key, default) for key, default in LOG_META_DEFAULTS.items()}


def get_log_index(path: Path) -> LogIndex:
    """Reuse a live reader's index even after it leaves the four-file cache."""
    key = str(path.resolve())
    with _lock:
        index = _open_indexes.get(key)
        if index is None:
            index = _open_indexes[key] = LogIndex()
        _indexes[key] = index
        _indexes.move_to_end(key)
        while len(_indexes) > 4:
            _indexes.popitem(last=False)
        return index


def _trim_array(arr: array, limit: int) -> None:
    if not arr:
        return
    pos = bisect_left(arr, limit)
    if pos < len(arr):
        del arr[pos:]


def _trim_dedup_run(
    run: tuple[int, int, str],
    changed_row: int,
    indices: array,
    event_rows: array,
    extractor,
    handle,
    prev_slice: tuple[int, int] | None,
    *,
    allow_restore: bool = True,
) -> tuple[int, int, str]:
    start, end, body = run
    if start >= 0 and start < changed_row <= end + 1:
        return (start, changed_row - 1, body)
    if start >= changed_row:
        # If the trimmed tail discarded a later run (e.g. A, A, B -> rescan from second A),
        # restore the preceding row's body so consecutive identical entries stay deduped.
        if (
            allow_restore
            and changed_row > 0
            and indices
            and indices[-1] == changed_row - 1
            and handle is not None
            and prev_slice is not None
        ):
            handle.seek(prev_slice[0])
            raw_prev = handle.read(max(0, prev_slice[1] - prev_slice[0]))
            prev_body = extractor(clean_bytes(raw_prev.rstrip(b"\r\n")))
            if prev_body is not None:
                prev_start = event_rows[-1] if event_rows else (changed_row - 1)
                return (prev_start, changed_row - 1, prev_body)
        return (-2, -2, "")
    return run


def _trim_severity_state(index: LogIndex, changed_row: int, handle=None, prev_slice: tuple[int, int] | None = None) -> None:
    _trim_array(index.warn_indices, changed_row)
    _trim_array(index.warn_event_rows, changed_row)
    _trim_array(index.error_indices, changed_row)
    _trim_array(index.error_event_rows, changed_row)
    if index.error_summaries:
        index.error_summaries = [item for item in index.error_summaries if item[0] < changed_row]
    tb_start, tb_end = index.last_tb_range
    if tb_start >= 0 and tb_start < changed_row <= tb_end + 1:
        index.in_traceback_row = changed_row - 1
        index.last_tb_range = (tb_start, changed_row - 1)
    elif tb_start >= changed_row:
        index.in_traceback_row = -2
        index.last_tb_range = (-2, -2)
    elif index.in_traceback_row >= changed_row:
        index.in_traceback_row = -2

    index.last_warn_run = _trim_dedup_run(
        index.last_warn_run, changed_row, index.warn_indices, index.warn_event_rows,
        _extract_warning_body, handle, prev_slice,
    )
    index.last_error_run = _trim_dedup_run(
        index.last_error_run, changed_row, index.error_indices, index.error_event_rows,
        _extract_error_body, handle, prev_slice,
        allow_restore=index.in_traceback_row != changed_row - 1,
    )


def _reset_severity_state(index: LogIndex) -> None:
    index.warn_indices = array("I")
    index.warn_event_rows = array("I")
    index.error_indices = array("I")
    index.error_event_rows = array("I")
    index.error_summaries = []
    index.last_warn_run = (-2, -2, "")
    index.last_error_run = (-2, -2, "")
    index.in_traceback_row = -2
    index.last_tb_range = (-2, -2)


def _strip_source_tail(msg: str) -> str:
    m = _SOURCE_TAIL_RE.match(msg)
    return m.group(1).strip() if m else msg.strip()


def _extract_non_record_warning_body(line: str) -> str | None:
    m = _PIPE_WARN_RE.search(line)
    if m:
        return _strip_source_tail(m.group(1))
    m = _PY_WARN_RE.search(line)
    if m:
        return _strip_source_tail(m.group(1)) or line.strip()
    m = _GLOG_WARN_RE.match(line)
    if m:
        return _strip_source_tail(m.group(1))
    return None


def _extract_warning_body(line: str) -> str | None:
    rec = _RECORD_RE.match(line)
    if rec:
        if rec.group(1) in ("WARNING", "WARN"):
            return _strip_source_tail(rec.group(2))
        return None
    return _extract_non_record_warning_body(line)


def _extract_error_body(line: str) -> str | None:
    rec = _RECORD_RE.match(line)
    if rec:
        if rec.group(1) in ("ERROR", "CRITICAL", "FATAL"):
            return _strip_source_tail(rec.group(2))
        return None
    if _TRACEBACK_START_RE.match(line) or _extract_non_record_warning_body(line) is not None:
        return None
    if _STANDALONE_ERR_RE.search(line):
        return line.strip()
    return None


def _record_warning_row(index: LogIndex, row_idx: int, body: str) -> None:
    index.warn_indices.append(row_idx)
    w_start, w_end, w_body = index.last_warn_run
    if w_end == row_idx - 1 and w_body == body:
        index.last_warn_run = (w_start, row_idx, body)
    else:
        index.warn_event_rows.append(row_idx)
        index.last_warn_run = (row_idx, row_idx, body)


def _record_error_row(index: LogIndex, row_idx: int, body: str) -> None:
    index.error_indices.append(row_idx)
    e_start, e_end, e_body = index.last_error_run
    if e_end == row_idx - 1 and e_body == body:
        index.last_error_run = (e_start, row_idx, body)
    else:
        index.error_event_rows.append(row_idx)
        index.last_error_run = (row_idx, row_idx, body)
        _record_error_headline(index, row_idx, body)


def _record_error_headline(index: LogIndex, row_idx: int, text: str, *, from_traceback: bool = False) -> None:
    headline = " ".join(text.split())[:220]
    if not headline:
        return
    if from_traceback and index.last_tb_range[0] >= 0:
        # Match the traceback anchor regardless of stack depth so the final exception upgrades it.
        anchor_row = index.last_tb_range[0]
        for i in range(len(index.error_summaries) - 1, -1, -1):
            if index.error_summaries[i][0] == anchor_row:
                index.error_summaries[i] = (anchor_row, headline)
                return
        # If an ERROR line immediately preceded Traceback, prev_is_err merged them under that ERROR anchor.
        if (
            index.error_summaries
            and index.error_event_rows
            and index.error_summaries[-1][0] == index.error_event_rows[-1] <= anchor_row
        ):
            merged_anchor = index.error_summaries[-1][0]
            index.error_summaries[-1] = (merged_anchor, headline)
            return
    index.error_summaries.append((row_idx, headline))
    if len(index.error_summaries) > 32:
        del index.error_summaries[:-32]


def _classify_row(index: LogIndex, row_idx: int, raw_slice: bytes) -> None:
    in_tb = index.in_traceback_row == row_idx - 1
    if not in_tb:
        stripped = raw_slice.lstrip()
        if not stripped or stripped.startswith((b"steps:", b"Sampling:")):
            return
        is_glog_warn = len(stripped) > 1 and stripped[0] == 87 and 48 <= stripped[1] <= 57
        if not is_glog_warn:
            raw_lower = raw_slice.lower()
            if not any(marker in raw_lower for marker in _FAST_SEVERITY_MARKERS_LOWER):
                return

    line = clean_bytes(raw_slice.rstrip(b"\r\n"))
    if not line.strip():
        index.in_traceback_row = -2
        return

    rec = _RECORD_RE.match(line)
    if rec:
        lvl = rec.group(1)
        body = _strip_source_tail(rec.group(2))
        if lvl in ("WARNING", "WARN"):
            index.in_traceback_row = -2
            _record_warning_row(index, row_idx, body)
            return
        if lvl in ("ERROR", "CRITICAL", "FATAL"):
            index.in_traceback_row = -2
            _record_error_row(index, row_idx, body)
            return
        # INFO / DEBUG terminates any active traceback block.
        index.in_traceback_row = -2
        return

    if _TRACEBACK_START_RE.match(line):
        prev_is_err = bool(index.error_indices and index.error_indices[-1] == row_idx - 1)
        index.error_indices.append(row_idx)
        if not prev_is_err:
            index.error_event_rows.append(row_idx)
            _record_error_headline(index, row_idx, line.strip())
        index.in_traceback_row = row_idx
        index.last_tb_range = (row_idx, row_idx)
        return

    if in_tb:
        if line[0] in (" ", "\t"):
            index.error_indices.append(row_idx)
            index.in_traceback_row = row_idx
            if index.last_tb_range[0] >= 0:
                index.last_tb_range = (index.last_tb_range[0], row_idx)
            return
        if _EXC_LINE_RE.match(line.strip()):
            index.error_indices.append(row_idx)
            index.in_traceback_row = -2
            _record_error_headline(index, row_idx, line.strip(), from_traceback=True)
            return
        index.in_traceback_row = -2

    warn_body = _extract_non_record_warning_body(line)
    if warn_body is not None:
        _record_warning_row(index, row_idx, warn_body)
        return

    if _STANDALONE_ERR_RE.search(line):
        _record_error_row(index, row_idx, line.strip())


def _sync_index_locked(handle, index: LogIndex) -> tuple[int, int]:
    """Incrementally sync byte offsets and severity index under index.lock."""
    stat = os.fstat(handle.fileno())
    stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    if index.stamp == stamp:
        return len(index.offsets), stat.st_size

    previous = index.stamp
    append = bool(previous and previous[:2] == stamp[:2] and stamp[2] > previous[2])
    if append:
        handle.seek(max(0, previous[2] - len(index.tail)))
        append = handle.read(len(index.tail)) == index.tail
    start = 0
    changed_row = 0
    if append and index.offsets:
        changed_row = max(0, len(index.offsets) - 2)
        start = index.offsets[changed_row]
        prev_slice = (index.offsets[changed_row - 1], start) if changed_row > 0 else None
        del index.offsets[changed_row:]
        _trim_severity_state(index, changed_row, handle, prev_slice)
    else:
        index.offsets = array("Q")
        index.generation = next(_generations)
        _reset_severity_state(index)

    handle.seek(start)
    position = start
    offsets = index.offsets
    while position < stat.st_size:
        raw = handle.readline(stat.st_size - position)
        if not raw:
            break
        if b"\r" not in raw.removesuffix(b"\n").removesuffix(b"\r"):
            row_idx = len(offsets)
            offsets.append(position)
            _classify_row(index, row_idx, raw)
        else:
            rels = list(record_frame_offsets(raw))
            for i, relative in enumerate(rels):
                row_idx = len(offsets)
                offsets.append(position + relative)
                next_rel = rels[i + 1] if i + 1 < len(rels) else len(raw)
                _classify_row(index, row_idx, raw[relative:next_rel])
        position += len(raw)

    index.stamp = stamp
    handle.seek(max(0, stat.st_size - 128))
    index.tail = handle.read(128)
    if append and index.search:
        needle, level_key, matches, truncated, scanned = index.search
        kept = [n for n in matches if n < changed_row]
        # A capped result is still complete up to its first omitted
        # match if the changed tail starts beyond that boundary.
        if not (truncated and scanned < changed_row):
            index.search = (needle, level_key, kept, False, min(scanned, changed_row))
    else:
        index.search = ()
    return len(index.offsets), stat.st_size


def _read_contiguous_rows(handle, offsets: array, file_size: int, start: int, end: int) -> list[str]:
    total = len(offsets)
    if start >= end or total == 0:
        return []
    base = offsets[start]
    stop = offsets[end] if end < total else file_size
    handle.seek(base)
    buf = handle.read(stop - base)
    return [
        clean_bytes(
            buf[offsets[n] - base : (offsets[n + 1] if n + 1 < total else file_size) - base].rstrip(b"\r\n")
        )
        for n in range(start, end)
    ]


def _read_sparse_rows(handle, offsets: array, file_size: int, row_indices: list[int]) -> list[str]:
    total = len(offsets)
    if not row_indices or total == 0:
        return []
    result: list[str] = []
    i = 0
    count_rows = len(row_indices)
    while i < count_rows:
        group_start = i
        base = offsets[row_indices[i]]
        group_end_byte = offsets[row_indices[i] + 1] if row_indices[i] + 1 < total else file_size
        i += 1
        while i < count_rows:
            r = row_indices[i]
            r_start = offsets[r]
            r_stop = offsets[r + 1] if r + 1 < total else file_size
            if r_start - group_end_byte > _SPARSE_COALESCE_GAP or r_stop - base > _SEARCH_CHUNK_BYTES:
                break
            group_end_byte = r_stop
            i += 1
        handle.seek(base)
        buf = handle.read(group_end_byte - base)
        for idx in range(group_start, i):
            r = row_indices[idx]
            r_start = offsets[r] - base
            r_stop = (offsets[r + 1] if r + 1 < total else file_size) - base
            result.append(clean_bytes(buf[r_start:r_stop].rstrip(b"\r\n")))
    return result


def _scan_search_all(handle, offsets: array, file_size: int, needle: str,
                     matches: list[int], scanned: int) -> tuple[list[int], bool, int]:
    total = len(offsets)
    truncated = False
    chunk_start = scanned
    while chunk_start < total:
        base = offsets[chunk_start]
        chunk_end = chunk_start + 1
        while chunk_end < total:
            next_stop = offsets[chunk_end + 1] if chunk_end + 1 < total else file_size
            if next_stop - base > _SEARCH_CHUNK_BYTES:
                break
            chunk_end += 1
        stop = offsets[chunk_end] if chunk_end < total else file_size
        handle.seek(base)
        buf = handle.read(stop - base)
        for n in range(chunk_start, chunk_end):
            row_stop = offsets[n + 1] if n + 1 < total else file_size
            line = clean_bytes(buf[offsets[n] - base : row_stop - base].rstrip(b"\r\n"))
            if needle in line.lower():
                if len(matches) == MAX_SEARCH_MATCHES:
                    return matches, True, n
                matches.append(n)
            scanned = n + 1
        chunk_start = chunk_end
    return matches, truncated, scanned


def _scan_search_pool(handle, offsets: array, file_size: int, needle: str,
                      pool: list[int], matches: list[int], scanned: int) -> tuple[list[int], bool, int]:
    pos = bisect_left(pool, scanned)
    total_pool = len(pool)
    while pos < total_pool:
        batch = pool[pos : pos + _SPARSE_SEARCH_BATCH]
        lines = _read_sparse_rows(handle, offsets, file_size, batch)
        for row_idx, line in zip(batch, lines):
            if needle in line.lower():
                if len(matches) == MAX_SEARCH_MATCHES:
                    return matches, True, row_idx
                matches.append(row_idx)
        pos += len(batch)
    return matches, False, len(offsets)


def _level_pool_locked(index: LogIndex, level: str) -> list[int] | None:
    if level == "error":
        return list(index.error_indices)
    if level == "warn":
        return list(index.warn_indices)
    return None


def _meta_locked(path: Path, index: LogIndex, file_size: int) -> dict:
    err_line = None
    err_headline = ""
    if index.error_summaries:
        err_row, err_headline = index.error_summaries[-1]
        err_line = err_row + 1
    return {
        "warn_count": len(index.warn_event_rows),
        "warn_lines": len(index.warn_indices),
        "error_count": len(index.error_event_rows),
        "error_lines": len(index.error_indices),
        "error_line": err_line,
        "error_headline": err_headline,
        "file_size": file_size,
        "file_name": path.name,
    }


def indexed_slice(
    path: Path,
    offset: int,
    limit: int,
    query: str,
    tail: bool,
    *,
    index: LogIndex,
    tail_cursor=None,
    level: str = "all",
    only_matches: bool = False,
    match_idx: int | None = None,
    anchor_line: int | None = None,
) -> dict:
    level_key = level if level in ("all", "warn", "error") else "all"
    limit = max(1, limit)
    needle = query.lower() if query else ""

    need_search_scan = False
    matches: list[int] = []
    truncated = False
    scanned = 0

    with index.lock:
        with path.open("rb") as handle:
            total, file_size = _sync_index_locked(handle, index)
            generation = index.generation
            meta = _meta_locked(path, index, file_size)
            pool = _level_pool_locked(index, level_key)

            if needle:
                if index.search and index.search[0] == needle and index.search[1] == level_key:
                    _, _, cached, truncated, scanned = index.search
                    matches = list(cached)
                if not truncated and scanned < total:
                    need_search_scan = True

            if not need_search_scan:
                # Fast path: no full-file search needed, read the slice directly.
                return _build_slice_result(
                    handle, index.offsets, file_size, total, generation, offset, limit,
                    query, tail, tail_cursor, level_key, only_matches, match_idx,
                    pool, matches, truncated, meta, anchor_line=anchor_line,
                )

            # Snapshot offsets and stamp so full-file disk search runs completely outside index.lock.
            snap_stamp = index.stamp
            offsets_snap = array("Q", index.offsets)

    # Phase 2: lock-free disk search against the immutable snapshot.
    with path.open("rb") as handle:
        if pool is None:
            matches, truncated, scanned = _scan_search_all(handle, offsets_snap, file_size, needle, matches, scanned)
        else:
            matches, truncated, scanned = _scan_search_pool(handle, offsets_snap, file_size, needle, pool, matches, scanned)

        result = _build_slice_result(
            handle, offsets_snap, file_size, total, generation, offset, limit,
            query, tail, tail_cursor, level_key, only_matches, match_idx,
            pool, matches, truncated, meta, anchor_line=anchor_line,
        )

    with index.lock:
        if index.generation == generation and index.stamp == snap_stamp:
            index.search = (needle, level_key, list(matches), truncated, scanned)

    return result


def _build_slice_result(
    handle,
    offsets: array,
    file_size: int,
    total: int,
    generation: int,
    offset: int,
    limit: int,
    query: str,
    tail: bool,
    tail_cursor,
    level_key: str,
    only_matches: bool,
    match_idx: int | None,
    pool: list[int] | None,
    matches: list[int],
    truncated: bool,
    meta: dict,
    *,
    anchor_line: int | None = None,
) -> dict:
    is_only_matches = bool(query and only_matches)
    active_pool = matches if is_only_matches else pool
    filtered_total = len(active_pool) if active_pool is not None else total

    if match_idx is not None and matches:
        clamped_idx = max(0, min(match_idx, len(matches) - 1))
        if is_only_matches:
            target_pos = clamped_idx
        elif active_pool is not None:
            target_pos = bisect_left(active_pool, matches[clamped_idx])
        else:
            target_pos = matches[clamped_idx]
        offset = max(0, min(max(0, filtered_total - limit), target_pos - limit // 3))
    elif anchor_line is not None and filtered_total > 0:
        target_row = max(0, anchor_line - 1)
        if active_pool is not None:
            target_pos = min(bisect_left(active_pool, target_row), filtered_total - 1)
        else:
            target_pos = min(target_row, filtered_total - 1)
        offset = max(0, min(max(0, filtered_total - limit), target_pos - limit // 3))
    elif tail:
        start = (tail_cursor[0] if tail_cursor and tail_cursor[1] == generation else 0) if active_pool is None else 0
        offset = max(start, filtered_total - limit, 0)
    else:
        offset = max(0, min(offset, filtered_total))

    end = min(filtered_total, offset + limit)
    if active_pool is not None:
        selected = active_pool[offset:end]
        lines = _read_sparse_rows(handle, offsets, file_size, selected)
    else:
        selected = None
        lines = _read_contiguous_rows(handle, offsets, file_size, offset, end)

    result = {
        "total": total,
        "filtered_total": filtered_total,
        "offset": offset,
        "limit": limit,
        "lines": lines,
        "generation": generation,
        "query": query,
        "level": level_key if active_pool is not None else "all",
        "only_matches": is_only_matches,
        "match_indices": matches,
        "matches_truncated": truncated,
        **meta,
    }
    if selected is not None:
        result["line_numbers"] = [r + 1 for r in selected]
    return result
