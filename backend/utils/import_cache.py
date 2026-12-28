"""Thread-safe, batch-coalesced wrapper around ``importlib.invalidate_caches()``.

CPython <= 3.12's ``PathFinder.invalidate_caches()`` deletes ``None`` entries
(such as the default non-existent ``python312.zip`` path on Windows) via
``del sys.path_importer_cache[name]`` without holding a lock, which raises
``KeyError`` when concurrent worker threads invalidate caches at the same time.

This module serializes cache invalidation across threads, batches concurrent
waiters into a single follow-up invalidation while preserving linearizability
(every call observes a full invalidation that started after the call began),
and safely handles external concurrent mutations of ``sys.path_importer_cache``.
"""

from __future__ import annotations

import importlib
from importlib.machinery import PathFinder
import os
import sys
import threading
import time

_cond = threading.Condition()
_in_progress = False
_owner_tid: int | None = None
_started_gen = 0
_completed_gen = 0


def _is_abs_cache_key(name: object) -> bool:
    """Match CPython ``_bootstrap_external._path_isabs`` semantics safely."""
    if not isinstance(name, str) or not name:
        return False
    bootstrap_external = getattr(importlib, "_bootstrap_external", None)
    path_isabs = getattr(bootstrap_external, "_path_isabs", None)
    if callable(path_isabs):
        return bool(path_isabs(name))
    if os.name == "nt":
        drive, rest = os.path.splitdrive(name)
        return bool(drive) and rest.startswith(("\\", "/"))
    return os.path.isabs(name)


def _invalidate_path_finder_safely() -> None:
    """Mirror ``PathFinder.invalidate_caches()`` without racing on ``del``."""
    for name, entry_finder in list(sys.path_importer_cache.items()):
        if entry_finder is None or not _is_abs_cache_key(name):
            sys.path_importer_cache.pop(name, None)
            continue
        invalidate = getattr(entry_finder, "invalidate_caches", None)
        if callable(invalidate):
            invalidate()

    bootstrap_external = getattr(importlib, "_bootstrap_external", None)
    namespace_path = getattr(bootstrap_external, "_NamespacePath", None)
    if namespace_path is not None and hasattr(namespace_path, "_epoch"):
        namespace_path._epoch += 1

    from importlib.metadata import MetadataPathFinder

    MetadataPathFinder.invalidate_caches()


def _fallback_invalidate_caches() -> None:
    """Safely invalidate meta-path finders without racing on ``del``."""
    for finder in list(sys.meta_path):
        if finder is PathFinder:
            _invalidate_path_finder_safely()
            continue
        invalidate = getattr(finder, "invalidate_caches", None)
        if not callable(invalidate):
            continue
        try:
            invalidate()
        except (KeyError, RuntimeError):
            pass


def _run_invalidate_caches_safely(max_attempts: int = 4) -> None:
    for attempt in range(max_attempts):
        try:
            importlib.invalidate_caches()
            return
        except (KeyError, RuntimeError):
            if attempt + 1 >= max_attempts:
                _fallback_invalidate_caches()
                return
            time.sleep(0.001)


def invalidate_import_caches() -> None:
    """Invalidate Python import caches safely across concurrent threads."""
    global _in_progress, _owner_tid, _started_gen, _completed_gen
    tid = threading.get_ident()
    with _cond:
        if _in_progress and _owner_tid == tid:
            # Guard against re-entrant custom meta_path finders deadlocking themselves.
            return
        target_gen = _started_gen + 1
        while _completed_gen < target_gen:
            if not _in_progress:
                _in_progress = True
                _owner_tid = tid
                _started_gen += 1
                my_gen = _started_gen
                break
            _cond.wait()
        else:
            return

    succeeded = False
    try:
        _run_invalidate_caches_safely()
        succeeded = True
    finally:
        with _cond:
            _in_progress = False
            _owner_tid = None
            if succeeded:
                _completed_gen = my_gen
            _cond.notify_all()
