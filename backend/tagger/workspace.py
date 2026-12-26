"""Tagger execution and resource orchestration, with stable workspace API exports."""
from __future__ import annotations

from contextlib import ExitStack
import threading
import time
import uuid
from collections import OrderedDict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from queue import Full, Queue
from typing import TYPE_CHECKING, Any

from backend.log import log
from backend.tagger import captioning, api_engine
from backend.tagger.errors import TaggerNotFoundError, TaggerRuntimeError, TaggerUserError
from backend.tagger.interrogator import available_interrogators, split_str
from backend.tagger.interrogators.base import Interrogator
from backend.tagger.registry import MODEL_SPEC_BY_ID, invalidate_install_cache
from backend.utils.file_io import atomic_write_text, read_text
from backend.tasks import gpu_inference_lock, tm

if TYPE_CHECKING:
    from PIL import Image
from backend.tagger.workspace_tasks import (
    _touch_task,
    _task_log,
    _record_task_item,
    _finish_task,
    task_snapshot,
    task_items,
    task_check_prompt,
    cancel_task,
    latest_active_task_id,
)
from backend.tagger.workspace_sources import (
    scan_source,
    register_upload,
    source_item,
    _get_source,
    _annotation_states,
    annotations,
    annotation_detail,
    caption_plan,
    source_items,
)
from backend.tagger.workspace_state import (
    _MAX_LOGS,
    _ACTIVE_TASK_STATUSES,
    _sources,
    _sources_lock,
    _tasks,
    _tasks_lock,
    _direct_tagger,
    _cleanup,
)


def _busy_locked() -> bool:
    return bool(_direct_tagger) or any(task["status"] in _ACTIVE_TASK_STATUSES for task in _tasks.values())


def claim_direct_tagger(owner: str, *, remote=False, cancel_event=None) -> None:
    """One synchronous Tagger request, sharing the batch gate without a new task."""
    with _tasks_lock:
        if _busy_locked():
            raise TaggerRuntimeError("taggerAnotherTaskRunning", "Another Tagger task is running / 已有反推任务正在运行")
        claim = tm.claim_dataset_reader if remote else tm.claim_external
        if not claim(owner):
            raise TaggerRuntimeError("taggerResourceBusy", "Resource is busy / 训练、打标、生成任务或目录重命名正在运行")
        _direct_tagger.update(owner=owner, remote=remote, cancel_event=cancel_event, phase="preparing")


def release_direct_tagger(owner: str) -> None:
    with _tasks_lock:
        if _direct_tagger.get("owner") != owner:
            return
        release = tm.release_dataset_reader if _direct_tagger["remote"] else tm.release_external
        release(owner)
        _direct_tagger.clear()


def preview_state() -> dict:
    with _tasks_lock:
        return {"active": bool(_direct_tagger.get("remote")), "request_id": _direct_tagger.get("owner", "") if _direct_tagger.get("remote") else "",
                "phase": _direct_tagger.get("phase", "idle") if _direct_tagger.get("remote") else "idle",
                "tagger_busy": _busy_locked()}


def cancel_preview(request_id: str) -> bool:
    with _tasks_lock:
        if _direct_tagger.get("owner") != request_id or not _direct_tagger.get("remote"):
            return False
        _direct_tagger["cancel_event"].set()
        _direct_tagger["phase"] = "cancelling"
        return True


def prepare_preview(payload: dict) -> dict:
    """Register cancellation before dispatching the synchronous worker."""
    request_id = str(payload.get("request_id") or uuid.uuid4().hex)
    if len(request_id) > 80:
        raise ValueError("Invalid request ID")
    cancel = threading.Event()
    claim_direct_tagger(request_id, remote=True, cancel_event=cancel)
    return {"request_id": request_id, "cancel_event": cancel}


def preview_caption(payload: dict, request: dict | None = None) -> dict:
    request = prepare_preview(payload) if request is None else request
    request_id, cancel = request["request_id"], request["cancel_event"]
    try:
        if cancel.is_set():
            raise InterruptedError("cancelled")
        token = str(payload.get("source_token") or "")
        source = _get_source(token)
        if source["kind"] not in {"file", "upload"}:
            raise TaggerUserError("taggerPreviewSingleImageOnly", "Preview requires a single image / 预览请选择单张图片")
        path = source_item(token, int(payload.get("index", 0)))
        # Preview consumes prompts and candidates, not batch output filenames.
        settings = {key: value for key, value in (payload.get("captioning") or {}).items()
                    if key in {"candidates", "knowledge", "knowledge_file", "prompt_source", "prompt_text", "prompt_file", "separator", "output_format"}}
        options = captioning.validate_options({**settings, "overwrite": True, "reference_extension": "", "dir_knowledge_name": "", "knowledge_suffix": ""})
        config = captioning.validate_config(payload.get("api") or {}, options)
        with _tasks_lock:
            if cancel.is_set():
                raise InterruptedError("cancelled")
            _direct_tagger["phase"] = "running"
        return captioning.preview(config, path, options, cancel_event=cancel)
    finally:
        release_direct_tagger(request_id)


def training_active() -> bool:
    return any(task.get("status") in {"CREATED", "RUNNING"} for task in tm.dump())


def has_active_tagger_task() -> bool:
    with _tasks_lock:
        return _busy_locked()


def _load_local_model(model_id: str, options: dict) -> None:
    interrogator = available_interrogators[model_id]
    with gpu_inference_lock:
        if getattr(interrogator, "model", None) is None:
            if model_id == "pixai-tagger-v1.0":
                interrogator.load(precision=options.get("precision", "auto"))
            else:
                interrogator.load()
        elif model_id == "pixai-tagger-v1.0":
            interrogator._configure_precision(options.get("precision", "auto"))


def _local_tags(model_id: str, image: Image.Image, options: dict, *, full_categories: bool = False) -> tuple[list[str], dict]:
    interrogator = available_interrogators[model_id]
    spec = MODEL_SPEC_BY_ID[model_id]
    # Explicit global thresholds retain the legacy API semantics. Otherwise
    # clients omitting UI presets still receive the model's recommended defaults.
    explicit_threshold = "threshold" in options or "character_threshold" in options
    category_thresholds = {} if explicit_threshold else dict(spec.threshold_presets.get("macro", {}))
    category_thresholds.update(options.get("category_thresholds") or {})
    category_enabled = dict(options.get("category_enabled") or {})
    for category, enabled in category_enabled.items():
        if enabled is False:
            category_thresholds[str(category)] = 1.01
    threshold = float(options.get("threshold", 0.35))
    character_threshold = float(options.get("character_threshold", 0.6))
    include_categories = full_categories or options.get("include_categories", True)
    inference = {}
    if model_id == "pixai-tagger-v1.0":
        inference["precision"] = options.get("precision", "auto")
    if not include_categories and spec.threshold_categories:
        # Prune only scores below every applicable floor. The final category
        # rules, stable ordering and user additions still run in postprocess_tags.
        floors = [threshold, character_threshold]
        floors.extend(value for value in category_thresholds.values() if value is not None)
        inference["min_score"] = min(floors)
    with gpu_inference_lock:
        raw = interrogator.interrogate(image, **inference)
    categories = {
        key: {
            "label": key,
            "tags": [[name, float(score)] for name, score in (values if full_categories else values[:200])],
            "total": len(values),
            "truncated": not full_categories and len(values) > 200,
        }
        for key, values in raw.items() if values
    } if include_categories else {}
    add_rating_tag = (
        category_enabled.get("rating", True)
        if "rating" in spec.threshold_categories
        else bool(options.get("add_rating_tag", False))
    )
    add_model_tag = spec.supports_model_tag and bool(options.get("add_model_tag", False))
    tags = Interrogator.postprocess_tags(
        raw,
        threshold, character_threshold,
        category_thresholds,
        add_rating_tag,
        add_model_tag,
        split_str(str(options.get("additional_tags", ""))),
        split_str(str(options.get("exclude_tags", ""))),
        False,
        False,
        bool(options.get("replace_underscore", True)),
        split_str(str(options.get("replace_underscore_excludes", ""))),
        bool(options.get("escape_tag", False)),
    )
    return list(tags), categories


def _existing_caption(path: Path) -> str:
    return read_text(path, errors="ignore").strip() if path.is_file() else ""


def _write_caption(path: Path, tags: list[str], conflict: str, remove_duplicated: bool = True,
                   *, cancel_event: threading.Event | None = None) -> str:
    if not tags:
        return "skipped"
    output = path.with_suffix(".txt")
    existing = _existing_caption(output)
    if existing and conflict == "ignore":
        return "skipped"
    generated = ", ".join(tags)
    if existing and conflict == "prepend":
        combined = [part.strip() for part in f"{existing}, {generated}".split(",") if part.strip()]
        if remove_duplicated:
            combined = list(OrderedDict.fromkeys(combined))
        generated = ", ".join(combined)
    atomic_write_text(output, generated, cancel_event=cancel_event)
    return "success"


def _caption_one(task: dict, config, path: Path, runtime: dict) -> dict:
    try:
        return captioning.process(config, path, runtime, cancel_event=task["cancel_event"])
    except api_engine.ApiAuthError:
        raise
    except InterruptedError:
        return {"status": "aborted"}
    except Exception as exc:
        if runtime["options"].get("verbose"):
            log.exception("MOSS caption failed / MOSS 描述生成失败")
        return {"status": "failed", "error": f"{type(exc).__name__}: {api_engine.redact_secret(str(exc), config.api_key)[:2000]}"}


def _run_api_task(task: dict, paths: list[Path], options: dict, config) -> None:
    settings = options["captioning"]
    phase = "caption_check" if settings["dry_run"] else "caption_export" if settings["mode"] == "export" else "api_request"
    with task["lock"]:
        task["started_at"] = time.time()
        task["status"] = "cancelling" if task["cancel_event"].is_set() else "running"
        task["phase"] = phase
        _touch_task(task)
    _task_log(task, "api_start" if phase == "api_request" else phase, "phase", total=len(paths), model=config.model,
              endpoint=config.base_url, concurrency=config.concurrency)
    error = ""
    try:
        root = Path(task["source_root"])
        runtime = captioning.prepare_runtime(settings, root)
        with ExitStack() as stack:
            if settings["mode"] == "generate" and not settings["dry_run"]:
                runtime["client"] = stack.enter_context(api_engine.create_client(config))
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=config.concurrency, thread_name_prefix=f"moss-{task['id']}"))
            pending = {}
            source = iter(enumerate(paths))

            def fill_pending():
                while len(pending) < config.concurrency and not task["cancel_event"].is_set():
                    try:
                        index, path = next(source)
                    except StopIteration:
                        break
                    with task["lock"]:
                        task["items"][index]["status"] = "running"
                        task["items_version"] += 1
                        task["current_file"] = path.name
                        _touch_task(task)
                    pending[pool.submit(_caption_one, task, config, path, runtime)] = index

            fill_pending()
            while pending:
                completed, _ = wait(tuple(pending), timeout=.1, return_when=FIRST_COMPLETED)
                for future in completed:
                    index = pending.pop(future)
                    try:
                        outcome = future.result()
                    except api_engine.ApiAuthError as exc:
                        error = f"API authentication failed / API 鉴权失败: {api_engine.redact_secret(str(exc), config.api_key)[:500]}"
                        _record_task_item(task, index, {"status": "failed", "error": error})
                        task["cancel_event"].set()
                        continue
                    if outcome["status"] != "aborted":
                        _record_task_item(task, index, outcome)
                fill_pending()
    except Exception as exc:
        log.exception("MOSS task failed / MOSS 任务失败")
        error = api_engine.redact_secret(str(exc), config.api_key)[:2000]
    finally:
        with task["lock"]:
            cancelled = task["cancel_event"].is_set() or task["current"] < task["total"]
        _finish_task(task, "error" if error else "cancelled" if cancelled else "done", error)


def _start_image_prefetch(paths: list[Path], skip_existing: bool, stop_event: threading.Event) -> tuple[Queue, threading.Thread]:
    pending: Queue = Queue(maxsize=2)

    def _put(value) -> bool:
        while not stop_event.is_set():
            try:
                pending.put(value, timeout=0.1)
                return True
            except Full:
                continue
        return False

    def _producer() -> None:
        for index, path in enumerate(paths):
            if stop_event.is_set():
                break
            try:
                caption = path.with_suffix(".txt")
                existing = _existing_caption(caption) if skip_existing else None
                image = None
                if not existing:
                    from PIL import Image

                    with Image.open(path) as opened:
                        image = opened.copy()
                if not _put((index, path, image, None, existing)):
                    return
            except Exception as exc:
                if not _put((index, path, None, exc, None)):
                    return
        _put(None)

    thread = threading.Thread(target=_producer, daemon=True, name="tagger-image-prefetch")
    thread.start()
    return pending, thread


def _run_task(task: dict, paths: list[Path], options: dict, conflict: str, write_captions: bool) -> None:
    def set_phase(phase: str) -> None:
        with task["lock"]:
            if task["cancel_event"].is_set():
                raise InterruptedError("cancelled")
            task["phase"] = phase
            _touch_task(task)

    with task["lock"]:
        task["started_at"] = time.time()
        task["status"] = "cancelling" if task["cancel_event"].is_set() else "running"
        task["phase"] = "cancelling" if task["cancel_event"].is_set() else "created"
        _touch_task(task)
    spec = None
    prefetch_stop = threading.Event()
    producer = None
    first_inference_done = False
    final_status = "done"
    final_error = ""
    from PIL import UnidentifiedImageError

    try:
        spec = MODEL_SPEC_BY_ID[task["model_id"]]
        _task_log(task, "start", "phase", total=len(paths), model=spec.name)
        pending, producer = _start_image_prefetch(paths, write_captions and conflict == "ignore", prefetch_stop)
        while True:
            prefetched = pending.get()
            if prefetched is None:
                break
            index, path, image, decode_error, existing_text = prefetched
            if task["cancel_event"].is_set():
                if image is not None:
                    image.close()
                final_status = "cancelled"
                break
            if existing_text:
                tags = [part.strip() for part in existing_text.split(",") if part.strip()]
                result = {
                    "index": index,
                    "name": path.name,
                    "path": str(path),
                    "tags": tags,
                    "text": existing_text,
                    "categories": {},
                }
                _record_task_item(task, index, {"status": "skipped", "tag_count": len(tags), "result": result})
                continue
            with task["lock"]:
                task["current_file"] = path.name
                task["items"][index]["status"] = "running"
                task["items_version"] += 1
                _touch_task(task)
            writing = False
            try:
                if decode_error:
                    raise decode_error
                if not task["model_ready"]:
                    set_phase("loading_model")
                    _task_log(task, "loading", "phase", model=spec.name)
                    started = time.perf_counter()
                    _load_local_model(spec.id, options)
                    invalidate_install_cache(spec.id)
                    with task["lock"]:
                        task["model_ready"] = True
                    set_phase("first_inference")
                    _task_log(task, "ready", model=spec.name, elapsed=f"{time.perf_counter() - started:.1f}")
                    if spec.id == "pixai-tagger-v1.0":
                        label = available_interrogators[spec.id].precision_label
                        _task_log(task, "precision", precision=label, requested=options.get("precision", "auto"))
                set_phase("inference" if first_inference_done else "first_inference")
                started = time.perf_counter()
                if not first_inference_done:
                    _task_log(task, "first_inference", "phase", name=path.name)
                tags, categories = _local_tags(spec.id, image, options, full_categories=not write_captions)
                if task["cancel_event"].is_set():
                    raise InterruptedError("cancelled")
                if not first_inference_done:
                    first_inference_done = True
                    _task_log(task, "first_inference_done", elapsed=f"{time.perf_counter() - started:.1f}")
                result = {
                    "index": index,
                    "name": path.name,
                    "path": str(path),
                    "tags": tags,
                    "text": ", ".join(tags),
                    "categories": categories,
                }
                outcome = "success"
                if write_captions:
                    set_phase("writing")
                    writing = True
                    outcome = _write_caption(
                        path,
                        tags,
                        conflict,
                        bool(options.get("remove_duplicated", False)),
                        cancel_event=task["cancel_event"],
                    )
                item = {"status": outcome, "tag_count": len(tags), "result": result}
                if write_captions and not tags:
                    item["event"] = "empty_tags"
                _record_task_item(task, index, item)
            except InterruptedError:
                if not task["cancel_event"].is_set():
                    raise
                final_status = "cancelled"
                break
            except UnidentifiedImageError:
                _record_task_item(task, index, {"status": "failed", "error": "Unsupported image / 不支持的图片"})
            except Exception as exc:
                message = f"{type(exc).__name__}: {str(exc)[:240]}"
                _record_task_item(task, index, {"status": "failed", "error": message})
                if writing and isinstance(exc, OSError):
                    raise RuntimeError(
                        f"Caption write failed / 标签写入失败: {path.with_suffix('.txt')}: {message}"
                    ) from exc
                if "out of memory" in str(exc).lower() or (
                    "cuda" in str(exc).lower() and "memory" in str(exc).lower()
                ):
                    raise RuntimeError(
                        "CUDA out of memory during ONNX inference. Close other GPU applications."
                    ) from exc
            finally:
                if image is not None:
                    image.close()
        if task["cancel_event"].is_set():
            final_status = "cancelled"
    except Exception as exc:
        log.exception("Tagger workspace task failed / 打标工作区任务失败")
        final_status = "error"
        final_error = str(exc)[:500]
    finally:
        prefetch_stop.set()
        if producer is not None:
            producer.join()
        if spec is not None and options.get("unload_model_after"):
            try:
                with gpu_inference_lock:
                    if available_interrogators[task["model_id"]].unload():
                        _task_log(task, "unloaded", model=spec.name)
            except Exception:
                log.exception("Failed to unload tagger model / 打标模型卸载失败")
        _finish_task(task, final_status, final_error)


def create_task(payload: dict) -> str:
    _cleanup()
    engine = str(payload.get("engine") or "onnx")
    if engine not in {"onnx", "pytorch", "api"}:
        raise TaggerUserError("taggerUnknownEngine", "Unknown engine / 未知引擎")
    options = dict(payload.get("options") or {})
    config = None
    if engine == "api":
        options["captioning"] = captioning.validate_options(options.get("captioning") or {})
        config = captioning.validate_config(dict(payload.get("api") or {}), options["captioning"])
        model_id = f"api:{config.model}"
    else:
        if training_active():
            raise TaggerRuntimeError("taggerGpuBusy", "Training or generation is using the GPU / 训练或正则生成任务正在使用 GPU")
        model_id = str(payload.get("model_id") or "")
        if model_id not in MODEL_SPEC_BY_ID:
            raise TaggerUserError("taggerUnknownModel", "Unknown model / 未知模型", model=model_id)
        engine = MODEL_SPEC_BY_ID[model_id].engine
    if has_active_tagger_task():
        raise TaggerRuntimeError("taggerAnotherTaskRunning", "Another Tagger task is running / 已有反推任务正在运行")
    source_token = str(payload.get("source_token") or "")
    conflict = str(payload.get("conflict") or "ignore")
    if conflict not in {"ignore", "copy", "prepend"}:
        raise TaggerUserError("taggerInvalidConflictAction", "Invalid caption conflict action / 无效的标签冲突策略")
    with _sources_lock:
        source = _sources.get(source_token)
        if not source:
            raise TaggerUserError("taggerSourceExpired", "Source expired or not found / 输入源已过期或不存在")
    source_kind = source["kind"]
    source_root = source["root"]
    overview_source_token = source.get("overview_source_token", source_token)
    if engine == "api" and source_kind != "folder":
        raise TaggerUserError("taggerMossRequiresDirectory", "MOSS requires an image directory / MOSS 标注请选择图片目录")
    if engine == "api":
        with source["annotation_lock"]:
            paths = list(source["paths"])
            if not paths:
                raise TaggerUserError("taggerNoSupportedImages", "No supported images found / 没有找到支持的图片")
            # The uncached scan checks every parent and follows reparse points.
            states, _ = _annotation_states(source, options["captioning"])
        captioning.validate_output_targets(paths, options["captioning"], states)
    else:
        paths = list(source["paths"])
        if not paths:
            raise TaggerUserError("taggerNoSupportedImages", "No supported images found / 没有找到支持的图片")
        if bool(payload.get("write_captions", source_kind == "folder")):
            targets = []
            resolve = captioning.batch_resolver()
            for path in paths:
                target = captioning.related_file(path, path.with_suffix(".txt"), resolve=resolve)
                if conflict == "ignore":
                    try:
                        if _existing_caption(target):
                            continue
                    except OSError:
                        pass  # Inference records unreadable captions per image.
                targets.append(target)
            captioning.validate_write_targets(paths, targets, resolve=resolve)
    if model_id == "pixai-tagger-v1.0":
        from backend.tagger.interrogators.pixai import PixAITaggerInterrogator

        PixAITaggerInterrogator.validate_precision(options.get("precision", "auto"))
    write_captions = not options["captioning"]["dry_run"] if engine == "api" else bool(payload.get("write_captions", source_kind == "folder"))
    task_id = uuid.uuid4().hex[:12]
    task = {
        "id": task_id,
        "status": "created",
        "phase": "created",
        "source_token": source_token,
        "source_kind": source_kind,
        "source_root": source_root,
        "overview_source_token": overview_source_token,
        "model_id": model_id,
        "engine": engine,
        "api_payload": dict(payload.get("api") or {}) if engine == "api" else None,
        "total": len(paths),
        "current": 0,
        "items_version": 0,
        "success": 0,
        "skipped": 0,
        "failed": 0,
        "written": 0,
        "reused": 0,
        "checked": 0,
        "plan": {"requests": 0, "reused": 0, "skipped": 0, "writes": 0},
        "current_file": "",
        "items": [{"name": path.name, "path": str(path), "status": "pending"} for path in paths],
        "logs": deque(maxlen=_MAX_LOGS),
        "lock": threading.RLock(),
        "cancel_event": threading.Event(),
        "started_at": 0.0,
        "updated_at": time.time(),
        "snapshot_revision": 0,
        "error_detail": None,
        "options": options,
        "conflict": conflict,
        "write_captions": write_captions,
        "resource_claim": None,
        "dataset_claim": None,
    }
    if engine != "api":
        task.update(current_result=None, results={}, model_ready=False)
    with _tasks_lock:
        if _busy_locked():
            raise TaggerRuntimeError("taggerAnotherTaskRunning", "Another Tagger task is running / 已有反推任务正在运行")
        if engine != "api" or write_captions:
            owner = f"tagger:{task_id}"
            if not tm.claim_external(owner):
                raise TaggerRuntimeError("taggerResourceBusy", "Training, tagging or generation task is active / 训练、打标或正则生成任务正在运行")
            task["resource_claim"] = owner
        else:
            owner = f"tagger-reader:{task_id}"
            if not tm.claim_dataset_reader(owner):
                raise TaggerRuntimeError("taggerDatasetRenaming", "Dataset folders are being renamed / 数据集目录正在重命名")
            task["dataset_claim"] = owner
        _tasks[task_id] = task
    try:
        if engine == "api":
            threading.Thread(
                target=_run_api_task,
                args=(task, paths, options, config),
                daemon=True,
                name=f"tagger-{task_id}",
            ).start()
        else:
            threading.Thread(
                target=_run_task,
                args=(task, paths, options, conflict, write_captions),
                daemon=True,
                name=f"tagger-{task_id}",
            ).start()
    except Exception:
        with _tasks_lock:
            _tasks.pop(task_id, None)
        if task["resource_claim"]:
            tm.release_external(task["resource_claim"])
        if task["dataset_claim"]:
            tm.release_dataset_reader(task["dataset_claim"])
        raise
    return task_id


def retry_failed_task(task_id: str) -> str:
    with _tasks_lock:
        previous = _tasks.get(task_id)
    if not previous:
        raise TaggerNotFoundError("taggerTaskNotFound", "Task not found / 任务不存在")
    with previous["lock"]:
        failed_paths = [
            Path(item["path"])
            for item in previous["items"]
            if item.get("status") == "failed"
        ]
        engine = previous.get("engine", "onnx")
        model_id = previous["model_id"]
        options = dict(previous.get("options") or {})
        conflict = previous.get("conflict", "ignore")
        write_captions = bool(previous.get("write_captions", True))
        api_payload = dict(previous.get("api_payload") or {}) if engine == "api" else None
        source_root = previous["source_root"]
        source_kind = previous["source_kind"]
        overview_source_token = previous.get("overview_source_token", previous["source_token"])
        if previous["status"] in _ACTIVE_TASK_STATUSES:
            raise TaggerUserError("taggerWaitTaskFinish", "Wait for the task to finish / 请等待任务结束后重试")
    if not failed_paths:
        raise TaggerUserError("taggerNoFailedItems", "No failed items to retry / 没有可重试的失败项")
    token = uuid.uuid4().hex[:16]
    with _sources_lock:
        _sources[token] = {
            "token": token,
            "root": source_root,
            "kind": source_kind,
            "recursive": True,
            "paths": tuple(failed_paths),
            "created_at": time.time(),
            "subset": True,
            "overview_source_token": overview_source_token,
            "caption_options": captioning.output_options(options.get("captioning"), (options.get("captioning") or {}).get("caption_extension", ".txt")),
            "annotation_lock": threading.RLock(),
            "annotation_cache": {},
        }
    payload: dict[str, Any] = {
        "source_token": token,
        "options": options,
        "conflict": conflict,
        "write_captions": write_captions,
    }
    if engine == "api":
        payload["engine"] = "api"
        payload["api"] = api_payload
    else:
        payload["model_id"] = model_id
    return create_task(payload)
