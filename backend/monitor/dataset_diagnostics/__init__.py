"""Incremental per-sample loss analyzer and safe preview resolver."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import stat as stat_module
import threading
import urllib.parse
from array import array
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

from backend.constants import REPO_ROOT, with_root_path
from backend.image_preview import IMAGE_EXTENSIONS
from backend.monitor.run_control import read_object
from .index import (
    PROFILE_BINS,
    Codes,
    DIMENSIONS,
    LossIndex,
    SampleRows,
    ZONES,
    deweight_losses,
    epoch_metrics,
)
from .metadata import (
    CONVERGING_CUMULATIVE_DROP,
    CONVERGING_SLOPE_THRESHOLD,
    HIGH_RESIDUAL_THRESHOLD,
    LOSS_FILE,
    LOW_RESIDUAL_THRESHOLD,
    MANIFEST_FILE,
    MIN_CONVERGING_SLOPE_THRESHOLD,
    _IMAGE_ID_RE,
    _MAX_DETAIL_SAMPLES,
    _MAX_METADATA_PREVIEW_BYTES,
    _SCRIPT_PROFILE_MAP,
    _align_subset_cursor,
    _build_canonical_dir_roots,
    _build_dir_lookup,
    _build_subset_lookup,
    _build_subset_metadata,
    _canonical_path,
    _caption_config_for_row,
    _caption_extension,
    _case_key,
    _dataset_config,
    _dataset_config_path,
    _decode_json_dict,
    _detect_profile,
    _deweight_scheme_for,
    _expected_images_count,
    _extract_bucket_ar_error,
    _extract_sampling_config,
    _file_revision,
    _finite_float,
    _image_id_for_key,
    _lookup_dir_info,
    _manifest_matches_run,
    _match_canonical_roots,
    _match_manifest_and_trust,
    _metadata_caption_preview,
    _metadata_revision,
    _normalize_image_key,
    _normalize_metadata_key,
    _opt_float,
    _opt_int,
    _opt_resolution_str,
    _opt_subset_offset,
    _opt_timestep_bound,
    _path_name_matches,
    _read_caption_preview,
    _read_image_dimensions,
    _read_metadata_revision,
    _resolve_relative_path,
    _resolve_subset_label,
    _row_is_reg,
    _run_config,
    _sidecar_candidates,
    _split_dir_lookup,
    _split_image_key,
    _subset_key,
    _timestep_scale,
    _unique_dataset_image_weight,
)
from .detail import (
    _build_image_trajectory,
    _detail_sample,
    _truncate_detail_samples,
    read_dataset_diagnostic_image,
    resolve_loss_sample_image,
)

if TYPE_CHECKING:
    import numpy as np

_MAX_CACHED_FILES = 4
_MAX_INDEX_LRU = 4
_MAX_CACHED_SAMPLES = 500_000
_MAX_LOCAL_STAT_CACHE = 50_000
_BATCH_SCANDIR_MIN_FILES = 16

_cache_lock = threading.Lock()
_file_cache: OrderedDict[str, "_LossFileState"] = OrderedDict()
_state_token_counter = itertools.count(1)
_local_stat_lock = threading.Lock()
_local_stat_cache: OrderedDict[str, tuple[tuple[int, int], dict[str, tuple[str | None, str]]]] = OrderedDict()


def _local_image_candidate(raw_key: str) -> Path | None:
    text = str(raw_key or "").strip()
    if not text:
        return None
    try:
        candidate = Path(text)
        if not candidate.is_absolute():
            candidate = REPO_ROOT / candidate
        if candidate.suffix.lower() not in IMAGE_EXTENSIONS:
            return None
        return candidate
    except (OSError, RuntimeError, ValueError):
        return None


def _resolve_local_image_with_stat(raw_key: str) -> tuple[Path | None, str]:
    candidate = _local_image_candidate(raw_key)
    if candidate is None:
        return None, ""
    try:
        resolved = candidate.resolve(strict=True)
        if resolved.suffix.lower() not in IMAGE_EXTENSIONS:
            return None, ""
        st = resolved.stat()
        if not stat_module.S_ISREG(st.st_mode):
            return None, ""
        return resolved, f"{st.st_mtime_ns}-{st.st_size}"
    except (OSError, RuntimeError, ValueError):
        return None, ""


def _drop_local_stat_bucket(state_path: str, max_token: int | None = None) -> None:
    with _local_stat_lock:
        if max_token is None:
            _local_stat_cache.pop(state_path, None)
            return
        bucket = _local_stat_cache.get(state_path)
        if bucket is not None and bucket[0][0] <= max_token:
            _local_stat_cache.pop(state_path, None)


def _store_local_stat_entries(
    state_path: str,
    cache_epoch: tuple[int, int],
    entries: dict[str, tuple[str | None, str]],
) -> None:
    if not entries:
        return
    with _local_stat_lock:
        bucket = _local_stat_cache.get(state_path)
        if bucket is not None:
            bucket_epoch, items = bucket
            if cache_epoch < bucket_epoch:
                return
            if cache_epoch > bucket_epoch:
                items = {}
                _local_stat_cache[state_path] = (cache_epoch, items)
            _local_stat_cache.move_to_end(state_path)
        else:
            items = {}
            _local_stat_cache[state_path] = (cache_epoch, items)

        for raw_key, value in entries.items():
            items.pop(raw_key, None)
            items[raw_key] = value

        total = sum(len(b[1]) for b in _local_stat_cache.values())
        while total > _MAX_LOCAL_STAT_CACHE and _local_stat_cache:
            oldest_path, (_, oldest_items) = next(iter(_local_stat_cache.items()))
            if not oldest_items:
                _local_stat_cache.popitem(last=False)
                continue
            excess = total - _MAX_LOCAL_STAT_CACHE
            if excess >= len(oldest_items):
                _local_stat_cache.popitem(last=False)
                total -= len(oldest_items)
            else:
                for key in list(oldest_items)[:excess]:
                    del oldest_items[key]
                total -= excess


def _stat_local_image_cached(
    state_path: str,
    raw_key: str,
    cache_epoch: tuple[int, int],
) -> tuple[Path | None, str]:
    """Stat local image outside state.lock, cached per state_path and current (state_token, generation)."""
    with _local_stat_lock:
        bucket = _local_stat_cache.get(state_path)
        if bucket is not None and bucket[0] == cache_epoch:
            cached = bucket[1].get(raw_key)
            if cached is not None:
                _local_stat_cache.move_to_end(state_path)
                resolved_str, version = cached
                return (Path(resolved_str) if resolved_str else None), version
    resolved, version = _resolve_local_image_with_stat(raw_key)
    resolved_str = str(resolved) if resolved is not None else None
    _store_local_stat_entries(state_path, cache_epoch, {raw_key: (resolved_str, version)})
    return resolved, version


def _scan_local_image_dir(
    parent_dir: Path,
    items: list[tuple[str, Path]],
) -> dict[str, tuple[str | None, str]]:
    """Resolve and stat multiple images sharing a parent directory via one os.scandir."""
    out: dict[str, tuple[str | None, str]] = {}
    try:
        resolved_dir = parent_dir.resolve(strict=True)
        if not resolved_dir.is_dir():
            return {raw_key: (None, "") for raw_key, _ in items}
        exact_entries: dict[str, tuple[str | None, str]] = {}
        folded_candidates: set[str] = set()
        symlinks: set[str] = set()
        folded_symlinks: set[str] = set()
        with os.scandir(resolved_dir) as dir_iter:
            for entry in dir_iter:
                name = entry.name
                if os.path.splitext(name)[1].lower() not in IMAGE_EXTENSIONS:
                    continue
                try:
                    is_link = entry.is_symlink()
                except OSError:
                    is_link = True
                if is_link:
                    symlinks.add(name)
                    if os.name == "nt":
                        folded_symlinks.add(name.casefold())
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                    if not stat_module.S_ISREG(st.st_mode):
                        continue
                    val = (str(resolved_dir / name), f"{st.st_mtime_ns}-{st.st_size}")
                except OSError:
                    symlinks.add(name)
                    if os.name == "nt":
                        folded_symlinks.add(name.casefold())
                    continue
                exact_entries[name] = val
                if os.name == "nt":
                    folded_candidates.add(name.casefold())
    except (FileNotFoundError, NotADirectoryError):
        return {raw_key: (None, "") for raw_key, _ in items}
    except (OSError, RuntimeError, ValueError):
        for raw_key, _ in items:
            resolved, version = _resolve_local_image_with_stat(raw_key)
            out[raw_key] = (str(resolved) if resolved is not None else None, version)
        return out

    for raw_key, candidate in items:
        fname = candidate.name
        is_symlink = fname in symlinks or (os.name == "nt" and fname.casefold() in folded_symlinks)
        if is_symlink:
            resolved, version = _resolve_local_image_with_stat(raw_key)
            out[raw_key] = (str(resolved) if resolved is not None else None, version)
            continue
        found = exact_entries.get(fname)
        if found is not None:
            out[raw_key] = found
        elif os.name == "nt" and (fname.casefold() in folded_candidates or "~" in fname):
            resolved, version = _resolve_local_image_with_stat(raw_key)
            out[raw_key] = (str(resolved) if resolved is not None else None, version)
        else:
            out[raw_key] = (None, "")
    return out


def _stat_local_images_batch(
    state_path: str,
    raw_keys: Iterable[str],
    cache_epoch: tuple[int, int],
) -> dict[str, tuple[str | None, str]]:
    """Batch-stat local images outside state.lock using per-directory os.scandir on cache misses."""
    results: dict[str, tuple[str | None, str]] = {}
    misses: list[str] = []
    seen_misses: set[str] = set()
    with _local_stat_lock:
        bucket = _local_stat_cache.get(state_path)
        if bucket is not None and bucket[0] == cache_epoch:
            _local_stat_cache.move_to_end(state_path)
            items = bucket[1]
            for raw_key in raw_keys:
                if raw_key in results:
                    continue
                cached = items.get(raw_key)
                if cached is not None:
                    results[raw_key] = cached
                elif raw_key not in seen_misses:
                    seen_misses.add(raw_key)
                    misses.append(raw_key)
        else:
            for raw_key in raw_keys:
                if raw_key not in seen_misses:
                    seen_misses.add(raw_key)
                    misses.append(raw_key)

    if not misses:
        return results

    resolved_misses: dict[str, tuple[str | None, str]] = {}
    dir_groups: dict[str, tuple[Path, list[tuple[str, Path]]]] = {}
    for raw_key in misses:
        candidate = _local_image_candidate(raw_key)
        if candidate is None:
            resolved_misses[raw_key] = (None, "")
            continue
        parent = candidate.parent
        parent_key = os.path.normpath(str(parent))
        group = dir_groups.get(parent_key)
        if group is None:
            dir_groups[parent_key] = (parent, [(raw_key, candidate)])
        else:
            group[1].append((raw_key, candidate))

    for parent_dir, group_items in dir_groups.values():
        if len(group_items) >= _BATCH_SCANDIR_MIN_FILES:
            resolved_misses.update(_scan_local_image_dir(parent_dir, group_items))
        else:
            for raw_key, _ in group_items:
                resolved, version = _resolve_local_image_with_stat(raw_key)
                resolved_misses[raw_key] = (str(resolved) if resolved is not None else None, version)

    _store_local_stat_entries(state_path, cache_epoch, resolved_misses)
    results.update(resolved_misses)
    return results


class _LossFileState:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.stat_key: tuple[int, int] | None = None
        self.mtime: int | None = None
        self.lock = threading.Lock()
        self.state_token = next(_state_token_counter)
        self.local_generation = 0
        self.reset()

    def reset(self) -> None:
        self.offset = 0
        self.tail = b""
        self.sample_count = 0
        self.runs: dict[str, SampleRows] = {}
        self.current_run_id = None
        self.image_registry = {}
        self.images_by_key = {}
        self.images = []
        self.structure_codes = Codes()
        self.structures = []
        self.epochs = Codes()
        self.epoch_images = array("I")
        self.epoch_numbers = array("q")
        self.groups = {name: Codes() for name in DIMENSIONS}
        self.dir_canonical: dict[str, str] = {}
        self.index_key = None
        self.index = None
        self.index_lru: OrderedDict[tuple[Any, ...], tuple[tuple[Any, Any], int, LossIndex]] = OrderedDict()
        self.cached_revision = None
        self.cached_summary = None
        self.summary_lru: OrderedDict[tuple[Any, ...], tuple[str, dict[str, Any]]] = OrderedDict()
        self.local_generation += 1
        _drop_local_stat_bucket(str(self.path), max_token=self.state_token)
        self.metadata_revision = None
        self.reg_mask_version = 0
        self.structure_labels = []
        self.dir_lookup: dict[str, dict[str, dict[str, Any]]] = {"train": {}, "reg": {}}
        self.subset_lookup: dict[tuple[int, int], dict[str, Any]] = {}
        self.train_dirs: set[str] = set()
        self.reg_dirs: set[str] = set()
        self.canonical_dir_roots: list[tuple[str, bool]] = []
        self.dir_reg_cache: dict[tuple[str, bool], bool | None] = {}
        self.reg_scope_cache: dict[tuple[Any, ...], tuple[int, int, bool, bool]] = {}
        self.reg_mask_cache: dict[tuple[int, int, str], np.ndarray] = {}
        self.edges_cache: dict[tuple[str, str], tuple[int, dict[str, int], tuple[float | None, float | None]]] = {}

    def sync(self) -> None:
        try:
            st = self.path.stat()
        except OSError:
            if self.stat_key is not None:
                self.stat_key, self.mtime = None, None
                self.reset()
            return
        identity = (st.st_dev, st.st_ino)
        if (self.stat_key != identity or st.st_size < self.offset
                or (st.st_size == self.offset and self.mtime != st.st_mtime_ns)):
            self.stat_key = identity
            self.reset()
        self.mtime = st.st_mtime_ns

        if st.st_size == self.offset:
            return

        try:
            with self.path.open("rb") as stream:
                if self.tail:
                    stream.seek(self.offset - len(self.tail))
                    if stream.read(len(self.tail)) != self.tail:
                        self.reset()
                stream.seek(self.offset)
                while self.offset < st.st_size:
                    line = stream.readline(st.st_size - self.offset)
                    if not line:
                        break
                    if not line.endswith(b"\n"):
                        # Incomplete line currently being flushed; retry on next poll.
                        break
                    self.tail = line[-128:]
                    self.offset += len(line)
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(row, dict):
                        continue
                    if "image" not in row:
                        rid = row.get("run_id")
                        if isinstance(rid, str) and rid:
                            self.current_run_id = rid
                            if rid not in self.runs:
                                self.runs[rid] = SampleRows()
                        continue
                    self.add_row(row, line)
        except OSError:
            pass

    def add_row(self, row, source):
        raw_key = row.get("image")
        if not isinstance(raw_key, str) or not raw_key:
            return
        image_key = _normalize_image_key(raw_key)
        if not image_key:
            return
        lookup_key = _case_key(image_key)
        image = self.images_by_key.get(lookup_key)
        if image is None:
            image_id = _image_id_for_key(lookup_key)
            name, directory, directory_label = _split_image_key(image_key)
            if directory:
                dir_canon = self.dir_canonical.setdefault(_case_key(directory), directory)
                if dir_canon != directory:
                    directory = dir_canon
                    _, _, directory_label = _split_image_key(f"{directory}/{name}")
            image = {"index": len(self.images), "key": image_key, "image_id": image_id, "structures": [],
                     "name": name, "directory": directory, "dir_label": directory_label}
            self.images_by_key[lookup_key] = image
            self.image_registry[image_id] = image
            self.images.append(image)

        dataset = _opt_int(row.get("dataset"))
        subset = _opt_int(row.get("subset"))
        width = _opt_int(row.get("width"))
        height = _opt_int(row.get("height"))
        batch = _opt_int(row.get("batch_size"))
        weight = _finite_float(row.get("loss_weight"))
        image_idx = image["index"]
        structure = self.structure_codes.get((image_idx, dataset, subset, width, height, batch, weight))
        if structure == len(self.structures):
            image["structures"].append(structure)
            self.structures.append((
                image_idx,
                self.groups["resolution"].get(f"{width}x{height}" if width is not None and height is not None else "(unknown)"),
                self.groups["subset"].get(f"{dataset}-{subset}" if dataset is not None and subset is not None else "(unknown)"),
                self.groups["batch_size"].get(str(batch) if batch is not None else "(unknown)"),
                self.groups["directory"].get(image["directory"] or "(root)"),
            ))
        step, epoch = _opt_int(row.get("step")), _opt_int(row.get("epoch"))
        step = step if step is not None and 0 <= step < 2**63 else None
        epoch = epoch if epoch is not None and 0 <= epoch < 2**63 else None
        epoch_id = self.epochs.get((image_idx, epoch))
        if epoch_id == len(self.epoch_images):
            self.epoch_images.append(image_idx)
            self.epoch_numbers.append(epoch if epoch is not None else -1)
        run_id = self.current_run_id or "(unknown)"
        bucket = self.runs.get(run_id)
        if bucket is None:
            bucket = self.runs[run_id] = SampleRows()
        bucket.append(image_idx, structure, epoch_id, step, _finite_float(row.get("timestep")), _finite_float(row.get("loss")), source)
        self.sample_count += 1

    def select(self, requested):
        if requested == "all":
            return "all", self.runs
        if requested not in self.runs:
            requested = next(reversed(self.runs), "")
        return requested, {requested: self.runs[requested]} if requested else {}

    def indexed(
        self,
        run_id,
        runs,
        bins,
        scale,
        *,
        deweight_scheme: str | None = None,
        reg_mode: str = "all",
        allowed_structures: np.ndarray | None = None,
        reg_mask_version: int = 0,
    ):
        if allowed_structures is None:
            edges = LossIndex.edges_of(runs)
        else:
            edge_key = (run_id, reg_mode)
            prev = self.edges_cache.get(edge_key)
            if (
                prev is not None
                and prev[0] == reg_mask_version
                and set(prev[1]).issubset(runs)
                and all(prev[1].get(rid, 0) <= len(rows) for rid, rows in runs.items())
            ):
                if len(prev[1]) == len(runs) and all(prev[1].get(rid, 0) == len(rows) for rid, rows in runs.items()):
                    edges = prev[2]
                else:
                    edges = LossIndex.edges_of(
                        runs, allowed_structures=allowed_structures, offsets=prev[1], prev_edges=prev[2],
                    )
                    self.edges_cache[edge_key] = (
                        reg_mask_version,
                        {rid: len(rows) for rid, rows in runs.items()},
                        edges,
                    )
            else:
                edges = LossIndex.edges_of(runs, allowed_structures=allowed_structures)
                self.edges_cache[edge_key] = (
                    reg_mask_version,
                    {rid: len(rows) for rid, rows in runs.items()},
                    edges,
                )
        slot_key = (run_id, bins, scale, deweight_scheme, reg_mode)
        cached = self.index_lru.get(slot_key)
        if cached is not None and cached[0] == edges and cached[1] == reg_mask_version:
            index = cached[2]
            self.index_lru.move_to_end(slot_key)
        else:
            index = LossIndex(bins, edges, scale, deweight_scheme=deweight_scheme)
            self.index_lru[slot_key] = (edges, reg_mask_version, index)
            self.index_lru.move_to_end(slot_key)
            while len(self.index_lru) > _MAX_INDEX_LRU:
                self.index_lru.popitem(last=False)
        index.extend(runs, self.structures, self.epoch_numbers, allowed_structures=allowed_structures)
        self.index = index
        self.index_key = (*slot_key, edges, reg_mask_version)
        return index

    def sample_metadata(self, structure):
        image, dataset, subset, width, height, batch, weight = self.structure_codes.keys[structure]
        entry = self.images[image]
        return {"image": entry["key"], "image_id": entry["image_id"], "dataset": dataset, "subset": subset,
                "width": width, "height": height, "batch_size": batch, "loss_weight": weight}

    def image_samples(self, runs, image):
        for bucket in runs.values():
            for row_index in bucket.image_rows.get(image["index"], ()):
                step, epoch_id = bucket.step[row_index], bucket.epoch[row_index]
                timestep, loss = bucket.timestep[row_index], bucket.loss[row_index]
                yield {**self.sample_metadata(bucket.structure[row_index]),
                       "structure": bucket.structure[row_index],
                       "step": step if step >= 0 else None, "epoch": self.epochs.keys[epoch_id][1], "epoch_id": epoch_id,
                       "timestep": timestep if math.isfinite(timestep) else None,
                       "loss": loss if math.isfinite(loss) else None}


def _get_loss_state(loss_path: Path) -> _LossFileState:
    cache_key = str(loss_path)
    evicted: list[tuple[str, int]] = []
    with _cache_lock:
        state = _file_cache.get(cache_key)
        if state is None:
            state = _LossFileState(loss_path)
            _file_cache[cache_key] = state
            while len(_file_cache) > _MAX_CACHED_FILES:
                evicted_key, oldest = _file_cache.popitem(last=False)
                evicted.append((evicted_key, oldest.state_token))
        else:
            _file_cache.move_to_end(cache_key)
    for evicted_key, evicted_token in evicted:
        _drop_local_stat_bucket(evicted_key, max_token=evicted_token)
    return state


def _trim_loss_cache() -> None:
    evicted: list[tuple[str, int]] = []
    with _cache_lock:
        total = sum(state.sample_count for state in _file_cache.values())
        while total > _MAX_CACHED_SAMPLES and len(_file_cache) > 1:
            evicted_key, oldest = _file_cache.popitem(last=False)
            total -= oldest.sample_count
            evicted.append((evicted_key, oldest.state_token))
    for evicted_key, evicted_token in evicted:
        _drop_local_stat_bucket(evicted_key, max_token=evicted_token)


def has_dataset_diagnostics(run_path: Path) -> bool:
    """Fast stat-only check for run detail and live snapshot payloads."""
    try:
        return (run_path / "log" / ".run-control" / LOSS_FILE).is_file()
    except OSError:
        return False


def clear_dataset_diagnostics_cache() -> None:
    with _cache_lock:
        _file_cache.clear()
    with _local_stat_lock:
        _local_stat_cache.clear()
    _read_metadata_revision.cache_clear()


def _converging_slope_threshold(epoch_from: int | None, epoch_to: int | None) -> float:
    if epoch_from is None or epoch_to is None or epoch_to <= epoch_from:
        return CONVERGING_SLOPE_THRESHOLD
    span = epoch_to - epoch_from
    return -min(
        abs(CONVERGING_SLOPE_THRESHOLD),
        max(abs(MIN_CONVERGING_SLOPE_THRESHOLD), round(CONVERGING_CUMULATIVE_DROP / span, 6)),
    )


def _classify_image(
    *,
    count: int,
    comparable_count: int,
    non_finite_count: int,
    mean_residual: float | None,
    slope: float | None,
    min_count: int,
    converging_slope: float = CONVERGING_SLOPE_THRESHOLD,
) -> str:
    if non_finite_count > 0:
        return "non_finite"
    if count < min_count:
        return "insufficient"
    if comparable_count < min_count or mean_residual is None:
        return "insufficient_reference"
    if mean_residual >= HIGH_RESIDUAL_THRESHOLD:
        if slope is not None and slope <= converging_slope:
            return "learning"
        return "attention"
    if mean_residual <= LOW_RESIDUAL_THRESHOLD:
        return "easy"
    return "normal"


def _pick_notable_group(
    groups_by_dim: dict[str, list[dict[str, Any]]],
    min_count: int,
) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    best_score = 0.0
    for dim in ("subset", "resolution", "directory"):
        items = groups_by_dim.get(dim) or []
        if len(items) < 2:
            continue
        for item in items:
            if item["key"] == "(unknown)":
                continue
            if item.get("comparable_count", item["count"]) < min_count or item["images"] < 2:
                continue
            if item.get("mean_residual") is None:
                continue
            res = float(item["mean_residual"])
            if res < 0.12:
                continue
            score = res * math.log1p(item["images"])
            if score > best_score:
                best_score = score
                best = {
                    "dimension": dim,
                    "key": item["key"],
                    "label": item["label"],
                    "mean_residual": res,
                    "images": item["images"],
                }
    return best


def _analysis_revision(
    state, runs, run_id, profile, bins, min_samples, record,
    reg_mode: str = "all", deweight_scheme: str | None = None,
    *, metadata_revision=None,
):
    metadata = metadata_revision if metadata_revision is not None else _metadata_revision(state, record)
    selections = tuple((key, rows.digest.hexdigest()) for key, rows in runs.items())
    tail = (reg_mode, deweight_scheme)
    head = (str(state.path), selections, tuple(state.runs), run_id, profile, bins, min_samples, record.get("run_dir", ""))
    data_metadata = metadata[1:] if isinstance(metadata, tuple) else metadata
    return (
        hashlib.sha256(repr((*head, metadata, *tail)).encode()).hexdigest(),
        hashlib.sha256(repr((*head, data_metadata, *tail)).encode()).hexdigest(),
    )


def _unavailable(reason, known_revision, **details):
    revision = hashlib.sha256(repr((reason, details)).encode()).hexdigest()
    if revision == known_revision:
        return {"revision": revision, "unchanged": True}
    return {"available": False, "reason": reason, "revision": revision, **details}


def _timestep_table(index, means, distinct, eligible):
    start, end = index.edges
    if start is None or end is None:
        return []
    width = index.width
    return [
        {"bin": b, "timestep_from": start + width * b, "timestep_to": start + width * (b + 1) if width else end,
         "count": int(index.counts[b]), "images": distinct[b],
         "comparable_count": int(index.counts[b]) if eligible[b] else 0, "mean_loss": float(means[b])}
        for b in range(index.num_bins) if index.counts[b]
    ]


def _stats_at(totals, index):
    return _stats_values(*(float(values[index]) for values in totals))


def _stats_values(count, loss, compared, residual):
    return {
        "count": int(count), "comparable_count": int(compared),
        "mean_loss": loss / count if count else None,
        "mean_residual": residual / compared if compared else None,
    }


def _reg_status(members):
    if True in members and False in members:
        return None
    if True in members:
        return True
    return False if members == {False} else None


def _structure_labels(state, revision, manifest, record, *, allow_config: bool = True, fallback_to_key: bool = False):
    cache_key = (revision[1:] if isinstance(revision, tuple) else revision, bool(manifest), allow_config, fallback_to_key)
    if getattr(state, "metadata_revision", None) != cache_key:
        state.metadata_revision = cache_key
        state.subset_lookup, state.reg_dirs, state.train_dirs = _build_subset_metadata(manifest, record, allow_config=allow_config)
        state.dir_lookup = _build_dir_lookup(manifest)
        state.canonical_dir_roots = _build_canonical_dir_roots(state.reg_dirs, state.train_dirs)
        state.dir_reg_cache = {}
        state.reg_scope_cache.clear()
        state.reg_mask_cache.clear()
        state.edges_cache.clear()
        state.structure_labels = []
        state.reg_mask_version += 1
    train_dirs = getattr(state, "train_dirs", set())
    canonical_roots = getattr(state, "canonical_dir_roots", None)
    dir_match_cache = getattr(state, "dir_reg_cache", None)
    for structure in range(len(state.structure_labels), len(state.structures)):
        row = state.sample_metadata(structure)
        sub_label = _resolve_subset_label(row, state.subset_lookup, fallback_to_key=fallback_to_key)
        is_reg = _row_is_reg(
            row, state.subset_lookup, state.reg_dirs, state.dir_lookup, sub_label,
            train_dirs=train_dirs, canonical_roots=canonical_roots, dir_match_cache=dir_match_cache,
        )
        state.structure_labels.append((sub_label, is_reg))
    return state.structure_labels


def _compute_reg_scope(
    state: _LossFileState,
    runs: dict[str, SampleRows],
    labels: list[tuple[str, bool | None]],
    requested_reg_mode: str,
    *,
    selected: str = "",
    need_mask: bool = True,
) -> tuple[str, np.ndarray | None, int, int, bool]:
    """Compute full-run train/reg image counts and effective filter mask for reg_mode."""
    req_mode = requested_reg_mode if requested_reg_mode in ("all", "exclude", "only") else "all"
    scope_key = (
        selected,
        tuple((rid, len(rows.structures_seen)) for rid, rows in runs.items()),
        state.reg_mask_version,
    )
    cached_scope = state.reg_scope_cache.get(scope_key)
    if cached_scope is not None:
        train_images_total, reg_images_total, has_reg_images, has_train_rows = cached_scope
    else:
        run_structures: set[int] = set()
        for rows in runs.values():
            run_structures.update(rows.structures_seen)
        img_regs: dict[int, set[bool | None]] = defaultdict(set)
        for structure in run_structures:
            img_idx = state.structures[structure][0]
            img_regs[img_idx].add(labels[structure][1])
        reg_images_total = sum(1 for regs in img_regs.values() if True in regs)
        train_images_total = sum(1 for regs in img_regs.values() if any(flag is not True for flag in regs))
        has_reg_images = reg_images_total > 0
        has_train_rows = train_images_total > 0
        if len(state.reg_scope_cache) >= 16:
            state.reg_scope_cache.clear()
        state.reg_scope_cache[scope_key] = (train_images_total, reg_images_total, has_reg_images, has_train_rows)

    if not has_reg_images:
        return "all", None, train_images_total, reg_images_total, False
    if req_mode == "exclude":
        if not has_train_rows:
            return "all", None, train_images_total, reg_images_total, has_reg_images
        effective = "exclude"
    elif req_mode == "only":
        effective = "only"
    else:
        return "all", None, train_images_total, reg_images_total, has_reg_images

    if not need_mask:
        return effective, None, train_images_total, reg_images_total, has_reg_images

    mask_key = (len(state.structures), state.reg_mask_version, effective)
    allowed = state.reg_mask_cache.get(mask_key)
    if allowed is None:
        import numpy as np

        if effective == "exclude":
            allowed = np.array([labels[s][1] is not True for s in range(len(state.structures))], dtype=bool)
        else:
            allowed = np.array([labels[s][1] is True for s in range(len(state.structures))], dtype=bool)
        allowed.setflags(write=False)
        for old_key in [k for k in state.reg_mask_cache if k[2] == effective]:
            state.reg_mask_cache.pop(old_key, None)
        state.reg_mask_cache[mask_key] = allowed
    return effective, allowed, train_images_total, reg_images_total, has_reg_images


def _pair_sort_key(key: str, sep: str) -> tuple[int, int, int, str]:
    if isinstance(key, str) and key.count(sep) == 1:
        left, right = key.split(sep, 1)
        if left.isdigit() and right.isdigit():
            return 0, int(left), int(right), key
    return 1, 0, 0, str(key)


def _resolution_sort_key(key: str) -> tuple[int, int, int, str]:
    """Match sd-scripts BucketManager.sort(): numeric (width, height) ascending."""
    return _pair_sort_key(key, "x")


def _subset_sort_key(key: str) -> tuple[int, int, int, str]:
    """Match sd-scripts subset registration order: numeric (dataset, subset) ascending."""
    return _pair_sort_key(key, "-")


def _subset_item_sort_key(item: dict[str, Any]) -> tuple[int, int, int, int, str]:
    """Match sd-scripts registration order within non-reg / reg groups, placing reg subsets last and (unknown) after all."""
    unknown_rank, ds_idx, sub_idx, raw_key = _subset_sort_key(item["key"])
    reg_rank = 1 if item.get("is_reg") is True else 0
    return unknown_rank, reg_rank, ds_idx, sub_idx, raw_key


def _group_tables(state, index, means, eligible, labels, by_image=None):
    anomalies = {dim: defaultdict(lambda: [0, 0]) for dim in ("resolution", "subset", "directory")}
    for img in (by_image or ()):
        is_nf = img.get("status") == "non_finite" or int(img.get("non_finite_count") or 0) > 0
        is_att = img.get("status") == "attention"
        if not is_nf and not is_att:
            continue
        idx_pos = 0 if is_nf else 1
        for key in (img.get("resolutions") or [img.get("resolution")]):
            if key:
                anomalies["resolution"][key][idx_pos] += 1
        for key in (img.get("subsets") or [img.get("subset")]):
            if key:
                anomalies["subset"][key][idx_pos] += 1
        dir_key = img.get("directory") or "(root)"
        anomalies["directory"][dir_key][idx_pos] += 1

    dir_lookup = getattr(state, "dir_lookup", {}) or {}
    by_dimension = {}
    for column, dimension in enumerate(DIMENSIONS, start=1):
        group_codes = state.groups[dimension].keys
        totals = index.totals(dimension, len(group_codes), means, eligible)
        slopes = index.group_slopes(dimension, len(group_codes)) if dimension in ("resolution", "subset", "directory") else None
        images = defaultdict(set)
        subset_regs = defaultdict(set)
        subset_labels = defaultdict(Counter)
        weight_sums = defaultdict(float)
        weight_counts = defaultdict(int)
        for structure, count in index.all_structures.items():
            meta = state.structures[structure]
            image, group = meta[0], meta[column]
            images[group].add(image)
            if dimension == "subset":
                label, is_reg = labels[structure]
                subset_labels[group][label] += count
                subset_regs[group].add(is_reg)
                lw = state.structure_codes.keys[structure][6]
                if lw is not None:
                    weight_sums[group] += lw * count
                    weight_counts[group] += count
        table = []
        for group, members in images.items():
            key = group_codes[group]
            item = {"key": key, "label": key, "images": len(members), **_stats_at(totals, group)}
            if slopes is not None:
                nf_cnt, att_cnt = anomalies[dimension].get(key, (0, 0))
                item["non_finite_count"] = int(nf_cnt)
                item["attention_count"] = int(att_cnt)
                item["slope"] = _finite_float(float(slopes[group]))
            if dimension == "subset":
                item.update(label=subset_labels[group].most_common(1)[0][0], is_reg=_reg_status(subset_regs[group]))
                sub_info = None
                if key.count("-") == 1:
                    ds_idx, sub_idx = key.split("-", 1)
                    if ds_idx.isdigit() and sub_idx.isdigit():
                        sub_info = state.subset_lookup.get((int(ds_idx), int(sub_idx)))
                if sub_info:
                    if sub_info.get("img_count"):
                        item["expected_images"] = sub_info["img_count"]
                    if sub_info.get("num_repeats"):
                        item["num_repeats"] = sub_info["num_repeats"]
                    if sub_info.get("timestep_offset") is not None:
                        item["timestep_offset"] = sub_info["timestep_offset"]
                    if sub_info.get("aug_flags"):
                        item["aug_flags"] = sub_info["aug_flags"]
                else:
                    dir_info = _lookup_dir_info(dir_lookup, item["label"], item.get("is_reg"))
                    if dir_info:
                        if dir_info.get("img_count"):
                            item["expected_images"] = dir_info["img_count"]
                        if dir_info.get("num_repeats"):
                            item["num_repeats"] = dir_info["num_repeats"]
                        if item.get("is_reg") is None and dir_info.get("is_reg") is not None:
                            item["is_reg"] = dir_info["is_reg"]
                if weight_counts[group] > 0:
                    avg_lw = weight_sums[group] / weight_counts[group]
                    if abs(avg_lw - 1.0) > 1e-4:
                        item["loss_weight"] = round(avg_lw, 4)
            elif dimension == "directory":
                item.update(label=state.images[next(iter(members))]["dir_label"] or key, full_path=key)
            elif dimension == "batch_size" and key != "(unknown)":
                item["label"] = f"bs {key}"
            table.append(item)
        by_dimension[dimension] = table
    by_dimension["resolution"].sort(key=lambda item: _resolution_sort_key(item["key"]))
    by_dimension["batch_size"].sort(key=lambda item: int(item["key"]) if item["key"].isdigit() else math.inf)
    by_dimension["subset"].sort(key=_subset_item_sort_key)
    by_dimension["directory"].sort(key=lambda item: (
        item["mean_residual"] is None, -(item["mean_residual"] or 0), item["key"],
    ))
    return by_dimension


def _preview_fields_from_stat(
    image_id: str,
    encoded_run_dir: str,
    stat_entry: tuple[str | None, str] | None,
) -> dict[str, str]:
    if not encoded_run_dir or not stat_entry or not stat_entry[0]:
        return {"thumb_url": "", "preview_url": ""}
    version = stat_entry[1]
    suffix = f"{image_id}&run_dir={encoded_run_dir}"
    if version:
        suffix = f"{suffix}&v={version}"
    return {
        "thumb_url": with_root_path(f"/api/image-preview?scope=loss_sample&variant=thumb&path={suffix}"),
        "preview_url": with_root_path(f"/api/image-preview?scope=loss_sample&variant=preview&path={suffix}"),
    }


def _image_stats(
    state, index, entry, labels, stats, epoch_stats, zone_stats, min_samples,
    *, converging_slope: float | None = None,
):
    resolutions, subsets, subset_labels = Counter(), Counter(), Counter()
    reg = set()
    for structure in entry["structures"]:
        count = index.all_structures.get(structure, 0)
        if not count:
            continue
        _, resolution, subset, _, _ = state.structures[structure]
        label, is_reg = labels[structure]
        resolutions[state.groups["resolution"].keys[resolution]] += count
        subsets[state.groups["subset"].keys[subset]] += count
        subset_labels[label] += count
        reg.add(is_reg)
    non_finite = index.non_finite.get(entry["index"], 0)
    epochs, _, slope, slope_ep_from, slope_ep_to = epoch_stats
    slope = _finite_float(float(slope))
    ep_from, ep_to = int(slope_ep_from), int(slope_ep_to)
    img_converging_slope = (
        converging_slope
        if converging_slope is not None
        else (
            _converging_slope_threshold(ep_from, ep_to)
            if ep_from >= 0 and ep_to >= ep_from
            else CONVERGING_SLOPE_THRESHOLD
        )
    )
    return {
        "image_id": entry["image_id"], "image": entry["key"], "name": entry["name"],
        "directory": entry["directory"], "dir_label": entry["dir_label"] or "(root)",
        "resolution": resolutions.most_common(1)[0][0], "resolutions": sorted(resolutions),
        "subset": subsets.most_common(1)[0][0], "subsets": sorted(subsets),
        "subset_label": subset_labels.most_common(1)[0][0], "is_reg": _reg_status(reg),
        **stats, "non_finite_count": non_finite,
        "epochs": int(epochs), "slope": slope, "converging_slope": img_converging_slope,
        "noise_zones": {zone: values if values["count"] else None for zone, values in zone_stats.items()},
        "status": _classify_image(count=stats["count"], comparable_count=stats["comparable_count"],
                                  non_finite_count=non_finite, mean_residual=stats["mean_residual"],
                                  slope=slope, min_count=min_samples, converging_slope=img_converging_slope),
        "thumb_url": "", "preview_url": "",
    }


def _overview_images(
    state, index, means, eligible, labels, zones, min_samples,
):
    size = len(state.images)
    totals = index.totals("image", size, means, eligible)
    total, _, compared, residual, slope_compared, slope_residual = index.epoch_totals(state.epoch_numbers)
    epochs = epoch_metrics(
        size, state.epoch_images, state.epoch_numbers, total, compared, residual, slope_compared, slope_residual,
    )

    images = [
        _image_stats(
            state, index, entry, labels, _stats_at(totals, image),
            [column[image] for column in epochs],
            {zone: _stats_at(zones, image * len(ZONES) + z) for z, zone in enumerate(ZONES)},
            min_samples,
        )
        for image, entry in enumerate(state.images)
        if totals[0][image] or index.non_finite.get(image)
    ]
    images.sort(key=lambda image: (
        not image["non_finite_count"], image["mean_residual"] is None,
        -(image["mean_residual"] or 0), -image["count"], image["image_id"],
    ))
    return images


def _profile_series(counts_vec: np.ndarray, loss_vec: np.ndarray) -> dict[str, list]:
    counts_list = [int(v) for v in counts_vec.tolist()]
    means_list = [
        (float(loss_vec[b] / counts_list[b]) if counts_list[b] > 0 else None)
        for b in range(PROFILE_BINS)
    ]
    return {"counts": counts_list, "mean_loss": means_list}


def _build_timestep_profile(
    state: _LossFileState,
    index: LossIndex,
    by_image: list[dict[str, Any]],
    means: np.ndarray | None = None,
    eligible: np.ndarray | None = None,
    sampling_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    bins = index.profile_bins(state.epoch_numbers)
    if not bins:
        return {"num_bins": PROFILE_BINS, "bins": [], "by_status": {}, "by_group": {}}

    by_group: dict[str, dict[str, Any]] = {}
    for dimension in DIMENSIONS:
        codes = state.groups[dimension].keys
        dim_counts, dim_loss = index.profile_matrix(dimension, len(codes))
        dim_zones = (
            index.dim_zone_totals(dimension, len(codes), means, eligible)
            if (means is not None and eligible is not None and len(codes))
            else None
        )
        dim_map: dict[str, Any] = {}
        for g_idx, code in enumerate(codes):
            if int(dim_counts[g_idx].sum()) > 0:
                series = _profile_series(dim_counts[g_idx], dim_loss[g_idx])
                if dim_zones is not None:
                    series["noise_zones"] = {
                        zone: (_stats_at(dim_zones, g_idx * len(ZONES) + z) if dim_zones[0][g_idx * len(ZONES) + z] else None)
                        for z, zone in enumerate(ZONES)
                    }
                dim_map[code] = series
        if dim_map:
            by_group[dimension] = dim_map

    img_counts, img_loss = index.profile_matrix("image", len(state.images))
    buckets: dict[str, list[int]] = {
        key: [] for key in ("non_finite", "attention", "learning", "normal", "easy", "unqualified")
    }
    for item in by_image:
        entry = state.image_registry.get(item["image_id"])
        if not entry:
            continue
        idx = entry["index"]
        status = item["status"]
        if item.get("non_finite_count", 0) > 0 or status == "non_finite":
            buckets["non_finite"].append(idx)
        if status in ("insufficient", "insufficient_reference"):
            buckets["unqualified"].append(idx)
        elif status in buckets and status != "non_finite":
            buckets[status].append(idx)

    by_status: dict[str, Any] = {}
    for preset, indices in buckets.items():
        if not indices:
            continue
        counts_sum = img_counts[indices].sum(axis=0)
        if int(counts_sum.sum()) > 0:
            by_status[preset] = _profile_series(counts_sum, img_loss[indices].sum(axis=0))

    profile_out: dict[str, Any] = {
        "num_bins": PROFILE_BINS, "bins": bins, "by_status": by_status, "by_group": by_group,
    }
    sampling_name = str((sampling_config or {}).get("timestep_sampling") or "")
    if sampling_name in ("flux_shift", "krea2_shift") and state.subset_lookup and any(
        info.get("timestep_offset") is not None for info in state.subset_lookup.values()
    ):
        res_keys = state.groups["resolution"].keys
        sub_keys = state.groups["subset"].keys
        joint_counts: dict[tuple[str, float], int] = defaultdict(int)
        has_nonzero_offset = False
        for structure_id, count in index.finite_structures.items():
            if count <= 0:
                continue
            _, res_id, sub_id, _, _ = state.structures[structure_id]
            res_raw = res_keys[res_id] if 0 <= res_id < len(res_keys) else ""
            if "x" not in res_raw:
                continue
            w_str, h_str = res_raw.split("x", 1)
            if not (w_str.isdigit() and h_str.isdigit()):
                continue
            w_val, h_val = int(w_str), int(h_str)
            if w_val <= 0 or h_val <= 0:
                continue
            sub_key = sub_keys[sub_id] if 0 <= sub_id < len(sub_keys) else ""
            offset = 0.0
            if isinstance(sub_key, str) and sub_key.count("-") == 1:
                ds_s, sub_s = sub_key.split("-", 1)
                if ds_s.isdigit() and sub_s.isdigit():
                    sub_info = state.subset_lookup.get((int(ds_s), int(sub_s)))
                    if sub_info and sub_info.get("timestep_offset") is not None:
                        offset = round(float(sub_info["timestep_offset"]), 6)
                        if abs(offset) > 1e-9:
                            has_nonzero_offset = True
                        else:
                            offset = 0.0
            joint_counts[(f"{w_val},{h_val}", offset)] += int(count)
        if has_nonzero_offset and joint_counts:
            profile_out["resolution_offsets"] = [
                {"resolution": res, "offset": off, "count": cnt}
                for (res, off), cnt in sorted(
                    joint_counts.items(),
                    key=lambda item: (_pair_sort_key(item[0][0], ","), item[0][1]),
                )
            ]

    return profile_out


def _render_overview(
    state, index, revision, profile, run_id, min_samples,
    *, available_runs, manifest_matches, active_manifest, sampling_config, labels,
    effective_reg_mode: str, train_images_total: int, reg_images_total: int, has_reg_images: bool,
):
    training = active_manifest.get("training") if isinstance(active_manifest, dict) else None
    num_processes = (_opt_int(training.get("num_processes")) if isinstance(training, dict) else None) or 1
    means, distinct, eligible = index.baseline()
    zones = index.totals("zone", len(state.images) * len(ZONES), means, eligible)
    converging_slope = _converging_slope_threshold(index.epoch_from, index.epoch_to)
    by_image = _overview_images(
        state, index, means, eligible, labels, zones, min_samples,
    )
    groups = _group_tables(state, index, means, eligible, labels, by_image=by_image)
    timestep_profile = _build_timestep_profile(
        state, index, by_image, means=means, eligible=eligible, sampling_config=sampling_config,
    )
    counts = Counter(item["status"] for item in by_image)
    qualified = sum(item["comparable_count"] >= min_samples for item in by_image)
    has_slope = any(item["slope"] is not None for item in by_image)
    total_non_finite = sum(index.non_finite.values())
    total_finite = int(index.counts.sum())
    total_comparable = int(index.counts[eligible].sum())
    images_expected = _expected_images_count(state, effective_reg_mode) if manifest_matches else None
    bucket_ar_error = _extract_bucket_ar_error(active_manifest)
    if total_non_finite:
        verdict = {"code": "non_finite", "tone": "danger"}
    elif qualified == 0:
        verdict = {"code": "early", "tone": "neutral"}
    elif counts["attention"]:
        severe = any(item["status"] == "attention" and item["mean_residual"] >= 0.35 for item in by_image)
        verdict = {"code": "attention", "tone": "danger" if severe else "warn"}
    elif not has_slope:
        verdict = {"code": "early_ok", "tone": "neutral"}
    else:
        verdict = {"code": "balanced", "tone": "ok"}
    zone_totals = tuple(values.reshape(-1, len(ZONES)).sum(axis=0) for values in zones)
    total_in_zones = sum(zone_totals[0])
    zone_extras = index.profile_zone_extras(state.epoch_numbers)
    noise_zones = {
        zone: {
            **_stats_at(zone_totals, z),
            "share": float(zone_totals[0][z] / total_in_zones) if total_in_zones else 0.0,
            **zone_extras.get(zone, {}),
        }
        for z, zone in enumerate(ZONES)
    }
    return {
        "revision": revision, "available": True, "profile": profile, "run_id": run_id,
        "reg_mode": effective_reg_mode,
        "available_runs": available_runs, "timestep_scale": index.scale, "sampling_config": sampling_config,
        "verdict": verdict, "notable_group": _pick_notable_group(groups, min_samples),
        "thresholds": {
            "high_residual": HIGH_RESIDUAL_THRESHOLD, "low_residual": LOW_RESIDUAL_THRESHOLD,
            "converging_slope": converging_slope, "min_count": min_samples, "num_bins": index.num_bins,
        },
        "summary": {
            "samples": total_finite, "non_finite_total": total_non_finite,
            "comparable_count": total_comparable, "unknown_timestep_count": int(index.counts[-1]),
            "images_total": len(by_image), "images_expected": images_expected,
            "train_images_total": train_images_total, "reg_images_total": reg_images_total,
            "images_qualified": qualified, "images_skipped": len(by_image) - qualified,
            "step_from": index.step_from, "step_to": index.step_to, "epoch_from": index.epoch_from, "epoch_to": index.epoch_to,
            "mean_loss": float(index.loss.sum() / total_finite) if total_finite else None,
            "has_slope": has_slope, "has_reg_images": has_reg_images,
            "loss_deweighted": bool(index.deweight_scheme),
            "multi_gpu_partial": num_processes > 1, "num_processes": num_processes,
            "bucket_ar_error": bucket_ar_error,
            "counts": {key: counts[key] for key in (
                "attention", "learning", "easy", "normal", "non_finite", "insufficient", "insufficient_reference",
            )},
        },
        "noise_zones": noise_zones, "by_timestep": _timestep_table(index, means, distinct, eligible),
        "timestep_profile": timestep_profile,
        **{f"by_{dimension}": table for dimension, table in groups.items()}, "by_image": by_image,
    }


def _round_opt(value: float | None, digits: int = 6) -> float | None:
    return round(float(value), digits) if value is not None else None


def _compact_noise_zones(noise_zones: dict[str, Any] | None) -> dict[str, list[Any]] | None:
    if not noise_zones:
        return None
    out: dict[str, list[Any]] = {}
    for zone in ZONES:
        vals = noise_zones.get(zone)
        if vals:
            out[zone] = [
                vals["count"],
                vals["comparable_count"],
                _round_opt(vals["mean_loss"]),
                _round_opt(vals["mean_residual"]),
            ]
    return out or None


def _build_compact_overview_images(
    raw_images: list[dict[str, Any]],
    stat_map: dict[str, tuple[str | None, str]],
    encoded_run_dir: str,
    *,
    meta_scope: tuple[Any, ...],
    known_meta_token: str = "",
) -> dict[str, Any]:
    """Encode by_image compactly and omit static per-image metadata when unchanged."""
    hasher = hashlib.sha1()
    hasher.update(repr(meta_scope).encode("utf-8", errors="ignore"))
    for item in sorted(raw_images, key=lambda img: img["image_id"]):
        st = stat_map.get(item["image"])
        thumb_v = (st[1] or True) if (encoded_run_dir and st and st[0]) else ""
        hasher.update(
            repr((
                item["image_id"], item["image"], item["name"], item["directory"], item["dir_label"],
                item["resolution"], tuple(item["resolutions"]), item["subset"], tuple(item["subsets"]),
                item["subset_label"], item["is_reg"], thumb_v,
            )).encode("utf-8", errors="ignore")
        )
    meta_token = hasher.hexdigest()[:24]

    compact_dynamic = [
        [
            item["image_id"],
            item["count"],
            item["comparable_count"],
            _round_opt(item["mean_loss"]),
            _round_opt(item["mean_residual"]),
            item["non_finite_count"],
            item["epochs"],
            _round_opt(item["slope"]),
            _round_opt(item["converging_slope"]),
            item["status"],
            _compact_noise_zones(item["noise_zones"]),
        ]
        for item in raw_images
    ]
    if known_meta_token and known_meta_token == meta_token:
        return {
            "compact": True,
            "meta_token": meta_token,
            "image_meta_unchanged": True,
            "by_image": compact_dynamic,
        }

    dir_idx_map: dict[tuple[str, str], int] = {}
    dirs: list[list[str]] = []
    sub_label_idx_map: dict[str, int] = {}
    sub_labels: list[str] = []
    res_idx_map: dict[str, int] = {}
    res_table: list[str] = []
    sub_idx_map: dict[str, int] = {}
    sub_table: list[str] = []

    def _intern_dir(directory: str, dir_label: str) -> int:
        key = (directory, dir_label)
        idx = dir_idx_map.get(key)
        if idx is None:
            idx = len(dirs)
            dir_idx_map[key] = idx
            dirs.append([directory, dir_label])
        return idx

    def _intern(mapping: dict[str, int], table: list[str], value: str) -> int:
        idx = mapping.get(value)
        if idx is None:
            idx = len(table)
            mapping[value] = idx
            table.append(value)
        return idx

    image_meta: list[list[Any]] = []
    for item in raw_images:
        directory = item["directory"]
        name = item["name"]
        d_idx = _intern_dir(directory, item["dir_label"])
        r_idx = _intern(res_idx_map, res_table, item["resolution"])
        s_idx = _intern(sub_idx_map, sub_table, item["subset"])
        sl_idx = _intern(sub_label_idx_map, sub_labels, item["subset_label"])
        is_reg = item["is_reg"]
        reg_code = 1 if is_reg is True else (0 if is_reg is False else None)
        st = stat_map.get(item["image"])
        thumb_v = (st[1] if st[1] else True) if (encoded_run_dir and st and st[0]) else ""
        resolutions = item["resolutions"]
        extra_res = [_intern(res_idx_map, res_table, r) for r in resolutions] if (len(resolutions) != 1 or resolutions[0] != item["resolution"]) else None
        subsets = item["subsets"]
        extra_sub = [_intern(sub_idx_map, sub_table, s) for s in subsets] if (len(subsets) != 1 or subsets[0] != item["subset"]) else None
        expected_key = f"{directory}/{name}" if directory else name
        raw_override = item["image"] if item["image"] != expected_key else None
        entry: list[Any] = [name, d_idx, r_idx, s_idx, sl_idx, reg_code, thumb_v]
        if extra_res is not None or extra_sub is not None or raw_override is not None:
            entry.append(extra_res)
        if extra_sub is not None or raw_override is not None:
            entry.append(extra_sub)
        if raw_override is not None:
            entry.append(raw_override)
        image_meta.append(entry)

    return {
        "compact": True,
        "meta_token": meta_token,
        "image_meta_unchanged": False,
        "image_tables": {
            "dirs": dirs,
            "sub_labels": sub_labels,
            "res": res_table,
            "subs": sub_table,
            "preview_run_dir": encoded_run_dir,
        },
        "image_meta": image_meta,
        "by_image": compact_dynamic,
    }


def analyze_dataset_diagnostics(
    record: dict[str, Any] | None,
    *,
    min_count: int = 3,
    num_bins: int = 10,
    run_id: str = "",
    is_active: bool = False,
    known_revision: str = "",
    refresh_local: bool = False,
    reg_mode: str = "all",
    compact: bool = False,
    known_meta_token: str = "",
) -> dict[str, Any]:
    if not record:
        return _unavailable("no_run", known_revision)
    profile = _detect_profile(record)
    if profile == "krea2-lora":
        return _unavailable("unsupported_engine", known_revision, profile=profile)
    loss_path = Path(record["run_path"]) / "log" / ".run-control" / LOSS_FILE
    if not loss_path.is_file():
        return _unavailable("waiting" if is_active else "not_recorded", known_revision, profile=profile)
    req_reg_mode = reg_mode if reg_mode in ("all", "exclude", "only") else "all"
    state = _get_loss_state(loss_path)
    try:
        with state.lock:
            state.sync()
            selected, runs = state.select(run_id)
            if not any(len(rows) for rows in runs.values()):
                return _unavailable("waiting" if is_active else "empty", known_revision,
                                    profile=profile, available_runs=list(state.runs), run_id=selected)
            ctx = _prepare_analysis_context(
                state, runs, selected, profile, num_bins, min_count, record, req_reg_mode,
                refresh_local=refresh_local, need_mask=False,
            )
            bins, min_samples = ctx["bins"], ctx["min_samples"]
            available_runs, manifest_matches = ctx["available_runs"], ctx["manifest_matches"]
            config_trusted, active_manifest = ctx["config_trusted"], ctx["active_manifest"]
            sampling_config, deweight_scheme = ctx["sampling_config"], ctx["deweight_scheme"]
            manifest_cwd, labels = ctx["manifest_cwd"], ctx["labels"]
            effective_reg_mode, _, train_total, reg_total, has_reg = ctx["reg_scope"]
            revision, data_revision = ctx["revision"], ctx["data_revision"]
            if revision == known_revision:
                return {"revision": revision, "unchanged": True}
            summary_key = (selected, profile, bins, min_samples, effective_reg_mode, deweight_scheme)
            cached = state.summary_lru.get(summary_key)
            if cached is not None and cached[0] == data_revision:
                summary = cached[1]
                state.summary_lru.move_to_end(summary_key)
            else:
                allowed_structures = None
                if effective_reg_mode in ("exclude", "only"):
                    _, allowed_structures, _, _, _ = _compute_reg_scope(
                        state, runs, labels, effective_reg_mode, selected=selected, need_mask=True,
                    )
                index = state.indexed(
                    selected, runs, bins, _timestep_scale(profile),
                    deweight_scheme=deweight_scheme, reg_mode=effective_reg_mode,
                    allowed_structures=allowed_structures, reg_mask_version=state.reg_mask_version,
                )
                summary = _render_overview(
                    state, index, revision, profile, selected, min_samples,
                    available_runs=available_runs, manifest_matches=manifest_matches,
                    active_manifest=active_manifest, sampling_config=sampling_config, labels=labels,
                    effective_reg_mode=effective_reg_mode, train_images_total=train_total,
                    reg_images_total=reg_total, has_reg_images=has_reg,
                )
                state.summary_lru[summary_key] = (data_revision, summary)
                state.summary_lru.move_to_end(summary_key)
                while len(state.summary_lru) > _MAX_INDEX_LRU:
                    state.summary_lru.popitem(last=False)
            state.cached_summary = summary
            state.cached_revision = data_revision
            state_path_str = str(state.path)
            cache_epoch = (state.state_token, state.local_generation)
            run_dir = record.get("run_dir", "")
            raw_images = summary["by_image"]
    finally:
        _trim_loss_cache()

    stat_map = _stat_local_images_batch(
        state_path_str,
        (item["image"] for item in raw_images),
        cache_epoch,
    )
    encoded_run_dir = urllib.parse.quote_plus(run_dir) if run_dir else ""
    if compact:
        compact_fields = _build_compact_overview_images(
            raw_images,
            stat_map,
            encoded_run_dir,
            meta_scope=(cache_epoch, encoded_run_dir, selected, effective_reg_mode),
            known_meta_token="" if refresh_local else known_meta_token,
        )
        return {**summary, "revision": revision, **compact_fields}
    enriched_images = [
        {**item, **_preview_fields_from_stat(item["image_id"], encoded_run_dir, stat_map.get(item["image"]))}
        for item in raw_images
    ]
    return {**summary, "revision": revision, "by_image": enriched_images}


def _prepare_analysis_context(
    state, runs, selected, profile, num_bins, min_count, record, req_reg_mode, *, refresh_local: bool, need_mask: bool,
):
    if refresh_local:
        state.local_generation += 1
    bins = max(2, min(30, int(num_bins)))
    min_samples = max(1, min(100, int(min_count)))
    manifest = read_object(state.path.with_name(MANIFEST_FILE))
    available_runs = list(state.runs)
    manifest_matches, config_trusted, active_manifest = _match_manifest_and_trust(manifest, selected, available_runs)
    sampling_config = _extract_sampling_config(active_manifest, record, allow_config=config_trusted, profile=profile)
    deweight_scheme = _deweight_scheme_for(profile, sampling_config)
    manifest_cwd = active_manifest.get("cwd") if isinstance(active_manifest, dict) else None
    metadata_revision = _metadata_revision(state, record, manifest_cwd=manifest_cwd)
    labels = _structure_labels(
        state, metadata_revision, active_manifest, record,
        allow_config=config_trusted, fallback_to_key=not config_trusted,
    )
    reg_scope = _compute_reg_scope(state, runs, labels, req_reg_mode, selected=selected, need_mask=need_mask)
    revision, data_revision = _analysis_revision(
        state, runs, selected, profile, bins, min_samples, record,
        reg_scope[0], deweight_scheme, metadata_revision=metadata_revision,
    )
    return {
        "bins": bins, "min_samples": min_samples, "available_runs": available_runs,
        "manifest_matches": manifest_matches, "config_trusted": config_trusted,
        "active_manifest": active_manifest, "sampling_config": sampling_config,
        "deweight_scheme": deweight_scheme, "manifest_cwd": manifest_cwd,
        "metadata_revision": metadata_revision, "labels": labels,
        "reg_scope": reg_scope, "revision": revision, "data_revision": data_revision,
    }
