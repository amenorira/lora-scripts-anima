"""训练样本、输出文件扫描与短期缓存。"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, quote_plus

from backend.constants import with_root_path
from backend.image_preview import build_image_preview_url
from backend.utils.image_formats import SAMPLE_IMAGE_EXTENSIONS as IMAGE_EXTENSIONS

from backend.monitor.checkpoints import LORA_EXTENSIONS, parse_checkpoint
from backend.monitor.run_registry import resolve_internal_run_dir, resolve_run_dir_path
from backend.monitor.sample_loss import enrich_sample_loss
from backend.monitor.sample_metadata import (
    legacy_sample_metadata, parse_sample_filename, read_sample_records, sample_manifest_version,
)
from backend.training.checkpoint_state import (
    SAVE_IN_PROGRESS, STATE_INVENTORY, has_fsdp_files, is_distributed_state_member, resumable_state,
)

# 隐藏 / 缓存目录名前缀与名称，扫描时一律跳过（避免 .ipynb_checkpoints、__pycache__ 等污染）
_HIDDEN_PREFIXES = (".", "__")


def _is_hidden(name: str) -> bool:
    """判断目录/文件名是否为隐藏或缓存项（.开头 或 __开头）。"""
    return name.startswith(_HIDDEN_PREFIXES)


def _iter_files(root: Path, *, recursive: bool = True, state_members: bool = False):
    """Reuse directory entries for type and stat, pruning hidden directories."""
    pending = [(root, "")]
    while pending:
        directory, prefix = pending.pop()
        children = []
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    if _is_hidden(entry.name) and not (state_members and entry.is_file(follow_symlinks=False)
                                                       and is_distributed_state_member(Path(entry.path))):
                        continue
                    try:
                        if entry.is_file():
                            yield entry, prefix + entry.name
                        elif recursive and not entry.is_symlink() and entry.is_dir():
                            children.append((entry.path, prefix + entry.name + "/"))
                    except OSError:
                        continue
        except OSError:
            pass
        pending.extend(reversed(children))


def _preview_sort_key(path: Path, stat) -> tuple[int, int, int, int, str]:
    """Return a stable generation-order key for trainer sample filenames."""
    # Sorting ignores seed, so an ambiguous three-digit suffix can be treated as a frame.
    sample = parse_sample_filename(path.name, frame_suffix=True)
    if sample:
        order = int(sample["timestamp"]), sample["stage_value"], sample["prompt_index"]
    else:
        order = int(datetime.fromtimestamp(stat.st_mtime).strftime("%Y%m%d%H%M%S")), -1, -1
    return (*order, stat.st_mtime_ns, path.as_posix().lower())


# ── 预览样本 ──────────────────────────────────────────────

_previews_cache_lock = threading.Lock()
_previews_cache: OrderedDict[str, tuple[float, str, list[dict]]] = OrderedDict()
_PREVIEWS_CACHE_TTL = 5.0
_PREVIEWS_CACHE_MAX_RUNS = 8


def invalidate_previews_cache() -> None:
    """Drop preview listings after output mutations, using the cache's own lock."""
    with _previews_cache_lock:
        _previews_cache.clear()


def _store_previews(cache_key: str, result: list[dict], metadata_version: str) -> None:
    with _previews_cache_lock:
        _previews_cache[cache_key] = (time.time(), metadata_version, result)
        _previews_cache.move_to_end(cache_key)
        while len(_previews_cache) > _PREVIEWS_CACHE_MAX_RUNS:
            _previews_cache.popitem(last=False)


def newest_previews(
    output_dir: str | None = None,
    limit: int = 0,
    force_refresh: bool = False,
    run_dir: str = "",
    *,
    bypass_ttl: bool = False,
) -> list[dict]:
    """扫描最新的训练样本图（扁平结构：run_dir/sample/ → run_dir/；兼容旧 outputs/sample/）

    limit: 返回的最新样本数量上限；0 表示返回全部（按训练生成顺序升序，最新在末尾）。
    force_refresh: True 时跳过 5s 缓存并驱逐批次文档/解析缓存，用于手动强制刷新。
    bypass_ttl: True 时仅绕过 5s TTL 检查新文件与新 manifest，不驱逐未变动的批次缓存。
    """
    now = time.time()
    skip_ttl = bool(force_refresh or bypass_ttl)
    metadata_version = sample_manifest_version(output_dir, force_refresh=skip_ttl) if output_dir else ""
    cache_key = f"{run_dir}|{output_dir or ''}"
    with _previews_cache_lock:
        cached = _previews_cache.get(cache_key)
        if not skip_ttl and cached and cached[1] == metadata_version and now - cached[0] < _PREVIEWS_CACHE_TTL:
            _previews_cache.move_to_end(cache_key)
            return cached[2][-limit:] if limit else cached[2]

    if not output_dir:
        _store_previews(cache_key, [], metadata_version)
        return []
    try:
        od = Path(output_dir).resolve()
    except OSError:
        _store_previews(cache_key, [], metadata_version)
        return []

    ordered = []
    seen: set[Path] = set()
    for prefix, recursive in (("sample/", True), ("outputs/sample/", True), ("", False), ("outputs/", False)):
        for entry, relative in _iter_files(od / prefix, recursive=recursive):
            if os.path.splitext(entry.name)[1].lower() not in IMAGE_EXTENSIONS:
                continue
            path = Path(entry.path)
            if path in seen:
                continue
            seen.add(path)
            try:
                ordered.append((path, entry.stat(), prefix + relative))
            except OSError:
                continue
    ordered.sort(key=lambda item: _preview_sort_key(item[0], item[1]))
    # All variants share the same path and run. Keep the query order and
    # escaping of build_image_preview_url so existing browser caches still hit.
    original = build_image_preview_url(scope="artifact", variant="original")
    inspect = build_image_preview_url(scope="artifact", variant="inspect")
    thumb = build_image_preview_url(scope="artifact", variant="thumb")
    run_query = f"&run_dir={quote_plus(run_dir)}" if run_dir else ""
    metadata = with_root_path(f"/api/monitor/preview-metadata?run_dir={quote(run_dir, safe='')}")
    result = []
    for p, stat, rel in ordered:
        version = f"{stat.st_mtime_ns}-{stat.st_size}"
        query = f"&path={quote_plus(rel)}{run_query}"
        result.append({
            "name": p.name,
            "path": rel,
            "url": f"{original}{query}&v={version}",
            "inspect_url": f"{inspect}{query}&v={version}",
            "thumb_url": f"{thumb}{query}&size=320&v={version}",
            "metadata_url": f"{metadata}&path={quote(rel, safe='/')}&v={version}",
            "size": stat.st_size,
            "version": version,
        })
    # Manual refresh retries failed/partial reads even when file stamps match.
    previous = {item["path"]: item for item in cached[2]} if not force_refresh and cached and cached[1] == metadata_version else {}
    recorded, unresolved = {}, {}
    for item in result:
        prior = previous.get(item["path"])
        if prior and prior["version"] == item["version"]:
            prior_sample = prior["sample"]
            if prior_sample.get("metadata_source") != "recorded":
                if not skip_ttl:
                    # Retry negative lookups on manifest changes, bypass_ttl, or manual refresh.
                    continue
            elif prior_sample.get("step_source") != "log" and (
                not skip_ttl or prior_sample.get("batch_status") not in {"running", "unknown"}
            ):
                recorded[item["path"]] = dict(prior_sample)
                continue
        unresolved[item["path"]] = item["version"]
    if unresolved:
        recorded.update(read_sample_records(od, unresolved, force_refresh=force_refresh))
    for item in result:
        item["sample"] = recorded.get(item["path"]) or legacy_sample_metadata(item["name"], item["path"])
        item["sample"]["metadata_version"] = metadata_version
    enrich_sample_loss(result, od, run_dir)
    for item in result:
        sample = item["sample"]
        if sample.get("step_source") == "event":
            sample["metadata_version"] += ":event:" + sample["batch_id"]
        elif sample.get("step_source") == "log":
            # The recovered value can appear after the image; unrelated log
            # appends must not continuously invalidate realtime previews.
            call_digest = hashlib.sha256(sample["batch_id"].encode("utf-8")).hexdigest()[:24]
            sample["metadata_version"] += f":log-call:{call_digest}:log-step:{sample['step']}"
            if sample.get("metadata_source") == "filename" and isinstance(sample.get("params", {}).get("prompt"), str):
                prompt_digest = hashlib.sha256(sample["params"]["prompt"].encode("utf-8")).hexdigest()[:24]
                sample["metadata_version"] += f":log-prompt:{prompt_digest}"
    _store_previews(cache_key, result, metadata_version)
    return result[-limit:] if limit else result


# 日志/元数据文件在输出列表中归为"其他"分类，便于前端区分模型/样本/配置/日志
META_FILES = {"config.toml", "training.yaml", "run_info.txt", "output_dir.txt", "prompts.txt", "result.json",
               "error.log", "task_meta.json"}
CONFIG_EXTENSIONS = {".toml", ".yaml", ".yml", ".json"}
_RE_STATE_STEP = re.compile(r"-step(?P<step>\d+)-state$", re.IGNORECASE)
_RE_STATE_EPOCH = re.compile(r"-(?P<epoch>\d{6})-state$", re.IGNORECASE)


def _is_training_state_dir(path: Path) -> bool:
    """Identify an accelerate/sd-scripts training state directory."""
    try:
        return (path / "train_state.json").is_file() or (
            path.name.lower().endswith("-state") and (
                (path / SAVE_IN_PROGRESS).is_file() or (path / STATE_INVENTORY).is_file()
                or (path / "pytorch_model").is_dir()
                or ((path / "random_states_0.pkl").is_file() and (
                    (path / "optimizer.bin").is_file() or has_fsdp_files(path.iterdir())
                ))
            )
        )
    except OSError:
        return False


def _parse_state_dir(path: Path, name: str) -> dict:
    """Extract step/epoch info from a training state directory name or train_state.json."""
    m = _RE_STATE_STEP.search(name)
    if m:
        return {"ckpt_type": "step", "ckpt_epoch": None, "ckpt_step": int(m.group("step"))}
    m = _RE_STATE_EPOCH.search(name)
    epoch = int(m.group("epoch")) if m else None
    step = None
    try:
        data = json.loads((path / "train_state.json").read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for value in (data.get("global_step"), data.get("current_step")):
                if type(value) is int and value >= 0:
                    step = value
                    break
    except (OSError, ValueError):
        pass
    kind = "epoch" if epoch is not None else "step" if step is not None else None
    return {"ckpt_type": kind, "ckpt_epoch": epoch, "ckpt_step": step}


def _dir_summary(path: Path, dir_stat) -> tuple[int, float]:
    """Compute total byte size and latest mtime for a directory archive."""
    total_size = 0
    latest_mtime = dir_stat.st_mtime
    for child, _ in _iter_files(path, state_members=True):
        try:
            st = child.stat()
        except OSError:
            continue
        total_size += st.st_size
        if st.st_mtime > latest_mtime:
            latest_mtime = st.st_mtime
    return total_size, latest_mtime


def _iter_output_entries(root: Path):
    """Yield files and whole training-state directories without descending into state folders."""
    pending = [(root, "")]
    while pending:
        directory, prefix = pending.pop()
        children = []
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    if _is_hidden(entry.name):
                        continue
                    try:
                        if entry.is_file():
                            yield entry, prefix + entry.name, False
                        elif not entry.is_symlink() and entry.is_dir():
                            if _is_training_state_dir(Path(entry.path)):
                                yield entry, prefix + entry.name, True
                            else:
                                children.append((entry.path, prefix + entry.name + "/"))
                    except OSError:
                        continue
        except OSError:
            pass
        pending.extend(reversed(children))


def _output_entries(run_dir: str):
    """计数与文件列表共用目录范围及隐藏项规则。"""
    return _iter_output_entries(resolve_run_dir_path(run_dir))


def read_output_summary(run_dir: str) -> dict:
    """轻量总数与模型变更签名；不读取样本/日志等文件的元数据或解析检查点。"""
    count, image_count, models = 0, 0, []
    for entry, rel, is_dir in _output_entries(run_dir):
        count += 1
        if is_dir:
            continue
        suffix = os.path.splitext(entry.name)[1].lower()
        if suffix in IMAGE_EXTENSIONS:
            image_count += 1
        elif suffix in LORA_EXTENSIONS:
            stat = entry.stat()
            models.append((rel, stat.st_size, stat.st_mtime_ns))
    return {"count": count, "image_count": image_count, "models": sorted(models)}


def list_output_files(run_dir: str, internal_dir: Path | None = None) -> list[dict]:
    """列出已由调用方验证的产物目录，路径统一相对该目录返回。"""
    protected_meta: Path | None = None
    try:
        resolved_internal = Path(internal_dir).resolve() if internal_dir is not None else resolve_internal_run_dir(run_dir)
        if resolved_internal is not None:
            protected_meta = (resolved_internal / "task_meta.json").resolve()
    except OSError:
        protected_meta = None

    result = []
    for file, rel, is_dir in _output_entries(run_dir):
        stat = file.stat()
        if is_dir:
            dir_path = Path(file.path)
            total_size, latest_mtime = _dir_summary(dir_path, stat)
            state_entry = {
                "name": file.name,
                "path": rel,
                "size": total_size,
                "mtime": latest_mtime,
                "is_lora": False,
                "is_dir": True,
                "category": "state",
                "resumable": resumable_state(dir_path, internal_dir),
                "deletable": True,
            }
            state_entry.update(_parse_state_dir(dir_path, file.name))
            result.append(state_entry)
            continue
        suffix = os.path.splitext(file.name)[1].lower()
        is_lora = suffix in LORA_EXTENSIONS
        is_image = suffix in IMAGE_EXTENSIONS
        if is_lora:
            category = "model"
        elif is_image:
            category = "sample"
        elif suffix in CONFIG_EXTENSIONS:
            category = "config"
        elif file.name in META_FILES or suffix in {".log", ".txt"}:
            category = "log"
        elif "events.out.tfevents" in file.name or suffix == ".tfevents":
            category = "tensorboard"
        else:
            category = "other"
        is_protected_meta = False
        if protected_meta is not None:
            try:
                if (
                    os.path.normcase(file.name) == os.path.normcase(protected_meta.name)
                    or "~" in file.name
                    or file.is_symlink()
                ):
                    is_protected_meta = Path(file.path).resolve() == protected_meta
            except OSError:
                is_protected_meta = False
        entry = {
            "name": file.name,
            "path": rel,
            "size": stat.st_size,
            "mtime": stat.st_mtime,
            "is_lora": is_lora,
            "category": category,
            "deletable": not is_protected_meta,
        }
        # 模型文件：从文件名解析 checkpoint 编号（loss 由路由层注入，需 TB series）
        if is_lora:
            info = parse_checkpoint(file.name)
            if info:
                entry["ckpt_type"] = info["type"]
                entry["ckpt_epoch"] = info["epoch_no"]
                entry["ckpt_step"] = info["step"]
            else:
                entry["ckpt_type"] = None
                entry["ckpt_epoch"] = None
                entry["ckpt_step"] = None
                entry["ckpt_loss"] = None
        result.append(entry)
    # 模型文件优先，其次续训状态、样本、配置、日志，最后其他；同类按修改时间倒序
    cat_order = {"model": 0, "state": 1, "sample": 2, "config": 3, "log": 4, "tensorboard": 5, "other": 6}
    result.sort(key=lambda f: (cat_order.get(f["category"], 9), -f["mtime"]))
    return result
