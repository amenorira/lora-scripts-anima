"""Bounded, incremental byte indexes for normalized training-log rows.

Only offsets are retained. The last two logical rows are re-read on append
to handle incomplete records and terminal separators at the end of the file.
"""
from array import array
from collections import OrderedDict
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
import os
import threading
from weakref import WeakValueDictionary

from backend.monitor.log_parser import clean_bytes, record_frame_offsets, MAX_SEARCH_MATCHES


@dataclass
class LogIndex:
    stamp: tuple = ()
    generation: int = 0
    offsets: array = field(default_factory=lambda: array("Q"))
    tail: bytes = b""
    search: tuple = ()
    lock: object = field(default_factory=threading.RLock)


_indexes: OrderedDict[str, LogIndex] = OrderedDict()
_open_indexes: WeakValueDictionary[str, LogIndex] = WeakValueDictionary()
_lock = threading.RLock()
_generations = count(1)
_SEARCH_CHUNK_BYTES = 512 * 1024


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


def indexed_slice(path: Path, offset: int, limit: int, query: str, tail: bool, *, index: LogIndex,
                  tail_cursor=None) -> dict:
    with index.lock:
        with path.open("rb") as handle:
            stat = os.fstat(handle.fileno())
            stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            if index.stamp != stamp:
                previous = index.stamp
                append = previous and previous[:2] == stamp[:2] and stamp[2] > previous[2]
                if append:
                    handle.seek(max(0, previous[2] - len(index.tail)))
                    append = handle.read(len(index.tail)) == index.tail
                start = 0
                changed_row = 0
                if append and index.offsets:
                    changed_row = max(0, len(index.offsets) - 2)
                    start = index.offsets[changed_row]
                    del index.offsets[changed_row:]
                if not append:
                    index.offsets = array("Q")
                    index.generation = next(_generations)
                handle.seek(start)
                position = start
                while position < stat.st_size:
                    raw = handle.readline(stat.st_size - position)
                    if not raw:
                        break
                    if b"\r" not in raw.removesuffix(b"\n").removesuffix(b"\r"):
                        index.offsets.append(position)
                    else:
                        for relative in record_frame_offsets(raw):
                            index.offsets.append(position + relative)
                    position += len(raw)
                index.stamp = stamp
                handle.seek(max(0, stat.st_size - 128))
                index.tail = handle.read(128)
                if append and index.search:
                    needle, matches, truncated, scanned = index.search
                    kept = [n for n in matches if n < changed_row]
                    # A capped result is still complete up to its first omitted
                    # match if the changed tail starts beyond that boundary.
                    if not (truncated and scanned < changed_row):
                        index.search = (needle, kept, False, min(scanned, changed_row))
                else:
                    index.search = ()

            total = len(index.offsets)
            limit = max(1, limit)
            if tail:
                start = tail_cursor[0] if tail_cursor and tail_cursor[1] == index.generation else 0
                offset = max(start, total - limit, 0)
            else:
                offset = max(0, min(offset, total))
            end = min(total, offset + limit)

            offsets = index.offsets
            file_size = stat.st_size
            lines: list[str] = []
            if offset < end:
                base = offsets[offset]
                stop = offsets[end] if end < total else file_size
                handle.seek(base)
                buf = handle.read(stop - base)
                lines = [
                    clean_bytes(
                        buf[offsets[n] - base : (offsets[n + 1] if n + 1 < total else file_size) - base].rstrip(b"\r\n")
                    )
                    for n in range(offset, end)
                ]
            matches = []
            truncated = False
            if query:
                needle = query.lower()
                scanned = 0
                if index.search and index.search[0] == needle:
                    _, cached, truncated, scanned = index.search
                    matches = list(cached)
                if not truncated:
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
                                    truncated = True
                                    scanned = n
                                    break
                                matches.append(n)
                            scanned = n + 1
                        if truncated:
                            break
                        chunk_start = chunk_end
                index.search = (needle, matches, truncated, scanned)
            return {"total": total, "offset": offset, "limit": limit, "lines": lines, "generation": index.generation,
                    "query": query, "match_indices": matches, "matches_truncated": truncated}
