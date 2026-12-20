"""Dataset-scoped, paginated Tag Editor sessions."""
from __future__ import annotations

import hashlib
import os
import re
import threading
import time
import uuid
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

from backend.tageditor.core import (
    build_image_entry, cache_dataset_scan, dataset_disk_state, resolve_dir, tag_list,
)
from backend.image_preview import build_image_preview_url


@dataclass(frozen=True)
class DatasetSession:
    id: str
    directory: Path
    recursive: bool
    generation: int
    revision: str
    images: tuple[dict, ...]
    image_by_rel_path: dict[str, dict]
    tags: tuple[dict, ...]
    created_at: float
    accessed_at: float
    image_paths: frozenset[str]
    caption_metadata: dict[str, tuple[int, int]]
    unreadable_paths: tuple[str, ...] = ()
    changed_images: tuple[dict, ...] = ()
    removed_paths: tuple[str, ...] = ()
    queries: OrderedDict = field(default_factory=OrderedDict, compare=False, repr=False)
    override_queries: OrderedDict = field(default_factory=OrderedDict, compare=False, repr=False)


def _image_index(images: tuple[dict, ...]) -> dict[str, dict]:
    return {
        str(item.get("rel_path", "")).replace("\\", "/"): item
        for item in images
    }


def _image_directory(item: dict) -> str:
    return str(item.get("rel_path", item.get("name", ""))).replace("\\", "/").rpartition("/")[0]


def session_image_payload(session_id: str, item: dict) -> dict:
    rel_path = item["rel_path"]
    version = str(item.get("modified_ns", ""))
    return {
        **item,
        "thumbnail": build_image_preview_url(
            scope="dataset", session_id=session_id, path=rel_path, variant="thumb", size=320, version=version,
        ),
        "preview": build_image_preview_url(
            scope="dataset", session_id=session_id, path=rel_path, variant="preview", size=960, version=version,
        ),
    }


def _dataset_revision(images: tuple[dict, ...]) -> str:
    digest = hashlib.sha1()
    for item in images:
        digest.update(str(item.get("rel_path", "")).encode("utf-8", errors="ignore"))
        digest.update(b"\0")
        digest.update(str(item.get("caption_revision", "missing")).encode("ascii", errors="ignore"))
        digest.update(b"\0")
    return digest.hexdigest()


def _caption_stem(path: str) -> str:
    return os.path.normcase(path.rpartition(".")[0])


_PARALLEL_READ_THRESHOLD = 64


def _read_session_images(
    directory: Path, paths: set[str], *, scan: dict[str, os.DirEntry] | None = None,
) -> tuple[dict[str, dict], tuple[str, ...]]:
    ordered = sorted(paths)
    images: dict[str, dict] = {}
    unreadable: list[str] = []

    def _load(path: str) -> tuple[str, dict | None]:
        try:
            return path, build_image_entry(Path(path), directory, scan=scan)
        except (OSError, UnicodeError):
            return path, None

    if len(ordered) >= _PARALLEL_READ_THRESHOLD:
        workers = min(8, os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for path, entry in executor.map(_load, ordered):
                if entry is None:
                    unreadable.append(path)
                else:
                    images[path] = entry
    else:
        for path in ordered:
            _, entry = _load(path)
            if entry is None:
                unreadable.append(path)
            else:
                images[path] = entry
    return images, tuple(unreadable)


def _query_depends_on_tags(
    search: str,
    quick_filter: str,
    include_tags: tuple[str, ...],
    exclude_tags: tuple[str, ...],
    sort_by: str,
    sort_by2: str,
) -> bool:
    return bool(
        search
        or quick_filter == "notag"
        or any(include_tags)
        or any(exclude_tags)
        or sort_by == "tagCount"
        or sort_by2 == "tagCount"
    )


def _overrides_digest(caption_overrides: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for path, text in sorted(caption_overrides.items()):
        path_bytes = str(path).encode("utf-8", errors="surrogatepass")
        text_bytes = str(text).encode("utf-8", errors="surrogatepass")
        digest.update(f"{len(path_bytes)}:".encode("ascii"))
        digest.update(path_bytes)
        digest.update(f":{len(text_bytes)}:".encode("ascii"))
        digest.update(text_bytes)
        digest.update(b"\n")
    return digest.hexdigest()


def _tag_counts(counts: Counter) -> list[dict]:
    return [{"tag": tag, "count": count} for tag, count in counts.most_common() if count > 0]


def _refresh_changed_images(
    old: DatasetSession, image_paths: set[str], caption_metadata: dict[str, tuple[int, int]],
    *, force: bool, saved_paths: tuple[str, ...] = (),
) -> tuple[list[dict], list[dict], tuple[str, ...]]:
    changed_stems = {
        _caption_stem(path) for path, metadata in caption_metadata.items()
        if metadata != old.caption_metadata.get(path)
    }
    changed_stems.update(_caption_stem(path) for path in old.caption_metadata.keys() - caption_metadata.keys())
    # A save may keep the same timestamp and size. Include same-stem siblings too.
    changed_stems.update(map(_caption_stem, saved_paths))
    added_paths = image_paths - old.image_paths
    removed_paths = old.image_paths - image_paths
    affected_paths = image_paths if force else added_paths | (image_paths & set(old.unreadable_paths))
    if changed_stems and not force:
        affected_paths.update(path for path in image_paths if _caption_stem(path) in changed_stems)

    updates, unreadable = _read_session_images(old.directory, affected_paths)
    counts = Counter({item["tag"]: item["count"] for item in old.tags})
    images = []
    for item in old.images:
        path = item["path"]
        if path in removed_paths:
            counts.subtract(tag_list(item["tags"]))
            continue
        replacement = updates.pop(path, item)
        if replacement["tags"] != item["tags"]:
            counts.subtract(tag_list(item["tags"]))
            counts.update(tag_list(replacement["tags"]))
        images.append(replacement)
    for item in updates.values():
        counts.update(tag_list(item["tags"]))
        images.append(item)
    if updates:
        images.sort(key=lambda item: item["name"])
    return images, _tag_counts(counts), unreadable


class DatasetDirectoryError(ValueError):
    def __init__(self, directory: str):
        super().__init__(f"Directory does not exist or is not a directory / 目录不存在或不是目录: {directory}")
        self.directory = directory


class DatasetSessionService:
    def __init__(self, max_sessions: int = 12, ttl_seconds: int = 1800):
        self.max_sessions = max_sessions
        self.ttl_seconds = ttl_seconds
        self._sessions: dict[str, DatasetSession] = {}
        self._lock = threading.RLock()

    def create(self, directory: str, recursive: bool = True) -> DatasetSession:
        path = resolve_dir(directory)
        if not path.exists() or not path.is_dir():
            raise DatasetDirectoryError(directory)
        started_at = time.time()
        scan = {}
        image_paths, caption_metadata = dataset_disk_state(path, recursive, scan=scan)
        entries, unreadable = _read_session_images(path, image_paths, scan=scan)
        images = sorted(entries.values(), key=lambda item: item["name"])
        tags = _tag_counts(Counter(tag for item in images for tag in tag_list(item["tags"])))
        if not unreadable:
            cache_dataset_scan(path, recursive, (images, tags), started_at)
        image_snapshot = tuple(images)
        now = time.time()
        session = DatasetSession(
            id=uuid.uuid4().hex,
            directory=path,
            recursive=recursive,
            generation=1,
            revision=_dataset_revision(image_snapshot),
            images=image_snapshot,
            image_by_rel_path=_image_index(image_snapshot),
            tags=tuple(dict(item) for item in tags),
            created_at=now,
            accessed_at=now,
            image_paths=frozenset(image_paths),
            caption_metadata=caption_metadata,
            unreadable_paths=unreadable,
        )
        with self._lock:
            self._prune_locked(now)
            self._sessions[session.id] = session
        return session

    def get(self, session_id: str) -> DatasetSession:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or time.time() - session.accessed_at > self.ttl_seconds:
                self._sessions.pop(session_id, None)
                raise KeyError(session_id)
            refreshed = replace(session, accessed_at=time.time())
            self._sessions[session_id] = refreshed
            return refreshed

    def refresh(
        self, session_id: str, *, since_generation: int | None = None, saved_paths: tuple[str, ...] = (),
    ) -> DatasetSession | None:
        old = self.get(session_id)
        if since_generation is not None and since_generation != old.generation:
            # Keep the last update available until the browser acknowledges it.
            if not saved_paths and since_generation == old.generation - 1:
                return old
            raise KeyError(session_id)
        started_at = time.time()
        image_paths, caption_metadata = dataset_disk_state(old.directory, old.recursive)
        force = since_generation is None
        if (not force and not saved_paths and not old.unreadable_paths
                and image_paths == old.image_paths and caption_metadata == old.caption_metadata):
            return None
        images, tags, unreadable = _refresh_changed_images(old, image_paths, caption_metadata, force=force, saved_paths=saved_paths)
        image_snapshot = tuple(images)
        image_index = _image_index(image_snapshot)
        changed_images = tuple(item for path, item in image_index.items() if item != old.image_by_rel_path.get(path))
        removed_paths = tuple(item["path"] for path, item in old.image_by_rel_path.items() if path not in image_index)
        unchanged = not force and not (changed_images or removed_paths) and unreadable == old.unreadable_paths
        now = time.time()
        refreshed = DatasetSession(
            id=old.id,
            directory=old.directory,
            recursive=old.recursive,
            generation=old.generation + 1,
            revision=_dataset_revision(image_snapshot),
            images=image_snapshot,
            image_by_rel_path=image_index,
            tags=tuple(dict(item) for item in tags),
            created_at=old.created_at,
            accessed_at=now,
            image_paths=frozenset(image_paths),
            caption_metadata=caption_metadata,
            unreadable_paths=unreadable,
            changed_images=changed_images,
            removed_paths=removed_paths,
        )
        with self._lock:
            current = self._sessions.get(session_id)
            if current is None:
                raise KeyError(session_id)
            if current.generation != old.generation:
                if saved_paths:
                    raise KeyError(session_id)  # A concurrent scan may predate the write.
                return current
            if unchanged:
                self._sessions[session_id] = replace(
                    current, image_paths=frozenset(image_paths), caption_metadata=caption_metadata, accessed_at=now,
                )
                return None
            self._sessions[session_id] = refreshed
            if not unreadable:
                cache_dataset_scan(old.directory, old.recursive, (images, tags), started_at)
        return refreshed

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def invalidate_dataset(self, directory: Path, *, keep: str = "") -> None:
        root = directory.resolve()
        with self._lock:
            stale = [sid for sid, session in self._sessions.items() if session.directory == root and sid != keep]
            for sid in stale:
                self._sessions.pop(sid, None)

    def page(self, session_id: str, *, page: int = 1, page_size: int = 60,
             search: str = "", use_regex: bool = False, quick_filter: str = "all",
             include_tags: tuple[str, ...] = (), exclude_tags: tuple[str, ...] = (),
             tag_logic: str = "AND", sort_by: str = "name", sort_asc: bool = True,
             sort_by2: str = "", sort_asc2: bool = True, group_by_dir: bool = False,
             caption_overrides: dict[str, str] | None = None) -> dict:
        session = self.get(session_id)
        query = (search, use_regex, quick_filter, tuple(include_tags), tuple(exclude_tags),
                 tag_logic, sort_by, sort_asc, sort_by2, sort_asc2, group_by_dir)
        use_override_cache = bool(caption_overrides) and _query_depends_on_tags(
            search, quick_filter, query[3], query[4], sort_by, sort_by2,
        )
        result = None
        if use_override_cache:
            override_key = (query, _overrides_digest(caption_overrides))
            with self._lock:
                result = session.override_queries.get(override_key)
                if result is not None:
                    session.override_queries.move_to_end(override_key)
            if result is None:
                # 请求内的工作正文只参与查询，不修改扫描基线、修订号或共享查询缓存。
                working = replace(session, images=tuple(
                    {**item, "tags": caption_overrides[item["path"]]} if item["path"] in caption_overrides else item
                    for item in session.images
                ))
                items = self._filter_images(working, *query)
                directory_counts = dict(Counter(map(_image_directory, items))) if group_by_dir else {}
                result = items, directory_counts
                with self._lock:
                    session.override_queries[override_key] = result
                    session.override_queries.move_to_end(override_key)
                    while len(session.override_queries) > 4:
                        session.override_queries.popitem(last=False)
        else:
            with self._lock:
                result = session.queries.get(query)
                if result is not None:
                    session.queries.move_to_end(query)
            if result is None:
                items = self._filter_images(session, *query)
                directory_counts = dict(Counter(map(_image_directory, items))) if group_by_dir else {}
                result = items, directory_counts
                with self._lock:
                    session.queries[query] = result
                    session.queries.move_to_end(query)
                    while len(session.queries) > 4:
                        session.queries.popitem(last=False)
        items, directory_counts = result
        total = len(items)
        page_size = max(30, min(page_size, 240))
        total_pages = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(page, total_pages))
        start = (page - 1) * page_size
        page_items = items[start:start + page_size]
        if caption_overrides and not use_override_cache:
            page_items = [
                {**item, "tags": caption_overrides[item["path"]]} if item["path"] in caption_overrides else item
                for item in page_items
            ]
        return {
            "items": [session_image_payload(session_id, item) for item in page_items],
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "directory_counts": directory_counts,
            "generation": session.generation,
            "revision": session.revision,
        }

    @staticmethod
    def _filter_images(session, search, use_regex, quick_filter, include_tags,
                       exclude_tags, tag_logic, sort_by, sort_asc, sort_by2, sort_asc2,
                       group_by_dir=False):
        items = list(session.images)
        if quick_filter == "notag":
            items = [item for item in items if not str(item.get("tags", "")).lstrip("\ufeff").strip()]
        if search:
            if use_regex:
                try:
                    pattern = re.compile(search, re.IGNORECASE)
                except re.error as exc:
                    raise ValueError(str(exc)) from exc
                items = [item for item in items if pattern.search(str(item.get("rel_path", item.get("name", "")))) or pattern.search(str(item.get("tags", "")))]
            else:
                needle = search.lower()
                items = [item for item in items if needle in str(item.get("rel_path", item.get("name", ""))).lower() or needle in str(item.get("tags", "")).lower()]
        wanted = tuple(tag.lower() for tag in include_tags if tag)
        excluded = tuple(tag.lower() for tag in exclude_tags if tag)
        if wanted or excluded:
            filtered = []
            for item in items:
                values = set(tag_list(str(item.get("tags", "")).lower()))
                include_ok = not wanted or (all(tag in values for tag in wanted) if tag_logic == "AND" else any(tag in values for tag in wanted))
                exclude_ok = not excluded or all(tag not in values for tag in excluded)
                if include_ok and exclude_ok:
                    filtered.append(item)
            items = filtered

        def sort_value(item: dict, field: str):
            if field == "tagCount":
                return len(tag_list(str(item.get("tags", ""))))
            if field == "modified":
                return int(item.get("modified_ns", 0))
            return str(item.get("rel_path", item.get("name", ""))).lower()

        # 稳定排序：唯一路径只作为最后的平局规则，不能覆盖二级排序。
        items.sort(key=lambda item: str(item.get("path", "")))
        if sort_by2:
            items.sort(key=lambda item: sort_value(item, sort_by2), reverse=not sort_asc2)
        items.sort(key=lambda item: sort_value(item, sort_by), reverse=not sort_asc)
        if group_by_dir:
            # 分页前归组；稳定排序保留每个目录内的主、次排序。
            items.sort(key=_image_directory)
        return tuple(items)

    def _prune_locked(self, now: float) -> None:
        expired = [sid for sid, session in self._sessions.items() if now - session.accessed_at > self.ttl_seconds]
        for sid in expired:
            self._sessions.pop(sid, None)
        if len(self._sessions) < self.max_sessions:
            return
        oldest = sorted(self._sessions.values(), key=lambda item: item.accessed_at)
        for session in oldest[:len(self._sessions) - self.max_sessions + 1]:
            self._sessions.pop(session.id, None)


dataset_sessions = DatasetSessionService()
