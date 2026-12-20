"""Stateful orchestration for LoRA Resize: LRU SVD cache, GPU/task locking, and background tasks."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
import copy
from dataclasses import dataclass, field
import threading
import time
from pathlib import Path
from typing import Any, Callable
import uuid

from backend import constants as _constants
from backend.lora_resize.checkpoint import build_default_output_filename
from backend.lora_resize.common import (
    DEFAULT_SVD_LOWRANK_NITER,
    MAX_RANK,
    MAX_SVD_LOWRANK_NITER,
    SAVE_PRECISIONS,
    SUPPORTED_EXTS,
    SVD_METHODS,
    NoResizableLayersError,
    ResizeCancelledError,
    TargetExistsError,
    TorchUnavailableError,
    UnsafeCheckpointError,
    _import_torch,
    is_safetensors_path,
    normalize_dynamic_method,
    to_display_path,
    validate_dynamic_param,
    validate_ranks,
)
from backend.lora_resize.core import resize_lora_file
from backend.lora_resize.inspection import analyze_lora_spectrum, inspect_lora_file
from backend.tasks import gpu_inference_lock, tm
from backend.utils.devices import query_torch_gpu_report

_MAX_ANALYSIS_CACHE = 4
_MAX_TASK_HISTORY = 24
_MAX_LOG_LINES = 2000
_ACTIVE_STATUSES = ("created", "running")

_ERROR_MAP: tuple[tuple[type[Exception], str, int], ...] = (
    (TorchUnavailableError, "loraResizeTorchUnavailable", 503),
    (UnsafeCheckpointError, "loraResizeUnsafePickle", 400),
    (NoResizableLayersError, "loraResizeUnsupportedOnly", 400),
    (TargetExistsError, "loraResizeTargetExists", 409),
    (FileNotFoundError, "loraResizeFileNotFound", 404),
    (ValueError, "loraResizeInvalidParams", 400),
)


@dataclass
class _TaskState:
    task_id: str
    task_type: str
    status: str = "running"
    model_path: str | None = None
    resolved_path: str | None = None
    progress: dict[str, Any] = field(default_factory=lambda: {"current": 0, "total": 0, "percent": 0.0, "current_layer": ""})
    logs: list[str] = field(default_factory=list)
    error: str | None = None
    error_code: str | None = None
    analysis_id: str | None = None
    result: dict[str, Any] | None = None
    published: bool = False
    output_fingerprint: tuple[int, int, int, int] | None = None
    output_superseded: bool = False
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    publish_lock: threading.Lock = field(default_factory=threading.Lock)


_lock = threading.RLock()
_analysis_by_key: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
_analysis_by_id: dict[str, tuple[Any, ...]] = {}
_tasks: OrderedDict[str, _TaskState] = OrderedDict()
_gpu_report_cache: dict[str, Any] | None = None


class LoraResizeError(Exception):
    """Structured error carrying a camelCase error_code and HTTP status code."""

    def __init__(self, error_code: str, message: str, status_code: int = 400, data: dict[str, Any] | None = None):
        super().__init__(message)
        self.error_code = error_code
        self.status_code = status_code
        self.data = dict(data) if data else {}


def _map_exception(exc: Exception) -> tuple[str, int]:
    for exc_type, code, status in _ERROR_MAP:
        if isinstance(exc, exc_type):
            return code, status
    return "loraResizeInternalError", 500


def _get_gpu_report() -> dict[str, Any]:
    global _gpu_report_cache
    with _lock:
        cached = _gpu_report_cache
    if cached is not None:
        return cached
    try:
        report = query_torch_gpu_report()
    except Exception:
        return {"torch_version": None, "backend": "CPU", "gpus": []}
    if report.get("torch_version") is not None:
        with _lock:
            _gpu_report_cache = report
    return report


def get_defaults() -> dict[str, Any]:
    """Return UI defaults and available compute devices (multi-GPU aware)."""
    report = _get_gpu_report()
    gpus = list(report.get("gpus") or [])
    raw_backend_label = str(report.get("backend") or "").strip()
    raw_backend_type = str(report.get("backend_type") or "").strip().lower()
    if raw_backend_type in {"cuda", "rocm", "cpu"}:
        backend = raw_backend_type
    elif raw_backend_label.lower().startswith("rocm"):
        backend = "rocm"
    elif raw_backend_label.lower().startswith("cuda") or gpus:
        backend = "cuda"
    else:
        backend = "cpu"
    backend_label = raw_backend_label or (
        "ROCm" if backend == "rocm" else ("CUDA" if backend == "cuda" else "CPU")
    )

    devices: list[dict[str, Any]] = []
    multi = len(gpus) > 1
    device_tag = "CUDA" if backend == "cuda" else "GPU"
    for g in gpus:
        idx = int(g.get("index", 0))
        name = g.get("name") or ""
        prefix = f"{device_tag}:{idx}" if multi else device_tag
        devices.append({
            "id": f"cuda:{idx}" if multi else "cuda",
            "label": f"{prefix} ({name})" if name else prefix,
            "name": name,
            "index": idx,
            "memory_gb": g.get("memory_gb"),
            "backend": backend,
        })
    default_device = devices[0]["id"] if devices else "cpu"
    devices.append({"id": "cpu", "label": "CPU", "name": "CPU", "index": None, "backend": "cpu"})
    return {
        "cuda_available": bool(gpus),
        "gpu_available": bool(gpus),
        "backend": backend,
        "backend_label": backend_label,
        "gpu_name": gpus[0]["name"] if gpus else None,
        "devices": devices,
        "default_device": default_device,
        "default_output_dir": to_display_path(_constants.OUTPUT_DIR),
        "svd_methods": list(SVD_METHODS),
        "dynamic_methods": ["fixed", "sv_fro", "sv_cumulative", "sv_ratio"],
        "save_precisions": ["fp16", "bf16", "float"],
        "default_svd_lowrank_niter": DEFAULT_SVD_LOWRANK_NITER,
    }


def clean_path_input(raw: Any) -> str:
    text = str(raw or "").strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    return text


def _resolve_existing_model(model_path: str) -> Path:
    raw = clean_path_input(model_path)
    if not raw:
        raise LoraResizeError("loraResizeInvalidParams", "model_path is required / 请先选择 LoRA 模型文件")
    try:
        resolved = _constants.resolve_project_path(raw)
    except (ValueError, OSError) as exc:
        raise LoraResizeError("loraResizeInvalidParams", f"Invalid model path: {exc}") from exc
    if not resolved.is_file():
        raise LoraResizeError("loraResizeFileNotFound", f"Model file not found: {raw}", status_code=404)
    if resolved.suffix.lower() not in SUPPORTED_EXTS:
        raise LoraResizeError("loraResizeInvalidParams", f"Unsupported model format '{resolved.suffix}'. Supported: .safetensors, .pt, .pth, .ckpt")
    return resolved


def _resolve_compute_device(device: str | None) -> str:
    cleaned = str(device).strip() if device else ""
    if cleaned == "cpu":
        return "cpu"
    try:
        torch = _import_torch()
    except TorchUnavailableError as exc:
        raise LoraResizeError("loraResizeTorchUnavailable", str(exc), status_code=503) from exc
    if not cleaned:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if cleaned == "cuda" or cleaned.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise LoraResizeError("loraResizeCudaUnavailable", "GPU is not available / 当前环境不可用 GPU")
        if cleaned == "cuda":
            return "cuda"
        try:
            gpu_idx = int(cleaned.split(":", 1)[1].strip())
        except ValueError as exc:
            raise LoraResizeError("loraResizeInvalidParams", f"Invalid GPU device: {cleaned}") from exc
        count = torch.cuda.device_count()
        if gpu_idx < 0 or gpu_idx >= count:
            raise LoraResizeError("loraResizeCudaUnavailable", f"GPU device {cleaned} is unavailable (detected {count} GPU(s))")
        return f"cuda:{gpu_idx}"
    raise LoraResizeError("loraResizeInvalidParams", f"Unsupported device: {cleaned}")


def inspect_model(model_path: str) -> dict[str, Any]:
    resolved = _resolve_existing_model(model_path)
    try:
        return inspect_lora_file(resolved)
    except Exception as exc:
        code, status = _map_exception(exc)
        raise LoraResizeError(code, str(exc), status_code=status) from exc


def _preflight_safetensors_layers(resolved: Path) -> None:
    if not is_safetensors_path(resolved):
        return
    try:
        info = inspect_lora_file(resolved)
    except Exception as exc:
        code, status = _map_exception(exc)
        raise LoraResizeError(code, str(exc), status_code=status) from exc
    if info.get("total_layers", 0) <= 0:
        raise LoraResizeError("loraResizeUnsupportedOnly", "No resizable standard LoRA layers found in this file / 该文件不包含可调整的标准 LoRA 层")


def _analysis_cache_key(resolved_path: Path, svd_method: str, svd_lowrank_niter: int, device: str) -> tuple[Any, ...]:
    st = resolved_path.stat()
    eff_niter = None if svd_method == "qr" else svd_lowrank_niter
    canon_dev = "cuda:0" if device == "cuda" else device
    return (str(resolved_path), st.st_mtime_ns, st.st_size, svd_method, eff_niter, canon_dev)


def _store_analysis(cache_key: tuple[Any, ...], payload: dict[str, Any]) -> None:
    with _lock:
        old = _analysis_by_key.pop(cache_key, None)
        if old is not None:
            _analysis_by_id.pop(old["analysis_id"], None)
        _analysis_by_key[cache_key] = payload
        _analysis_by_id[payload["analysis_id"]] = cache_key
        while len(_analysis_by_key) > _MAX_ANALYSIS_CACHE:
            _, evicted = _analysis_by_key.popitem(last=False)
            _analysis_by_id.pop(evicted["analysis_id"], None)


def get_analysis(analysis_id: str) -> dict[str, Any]:
    with _lock:
        cache_key = _analysis_by_id.get(str(analysis_id or "").strip())
        if cache_key is None or cache_key not in _analysis_by_key:
            raise LoraResizeError("loraResizeAnalysisNotFound", "Analysis not found or expired / 分析结果不存在或已过期", status_code=404)
        _analysis_by_key.move_to_end(cache_key)
        return copy.deepcopy(_analysis_by_key[cache_key])


def _has_active_task_locked() -> bool:
    return any(state.status in _ACTIVE_STATUSES for state in _tasks.values())


def _reserve_task_slot(
    task_type: str, eff_device: str, *, model_path: str, resolved_path: str | None = None,
) -> tuple[_TaskState, str | None]:
    task_id = uuid.uuid4().hex[:12]
    claim_owner = f"lora-resize:{task_id}" if eff_device.startswith("cuda") else None
    with _lock:
        if _has_active_task_locked():
            raise LoraResizeError("loraResizeTaskRunning", "Another LoRA resize or analysis task is already running / 已有 LoRA 调整或分析任务正在运行", status_code=409)
        if claim_owner is not None and not tm.claim_external(claim_owner):
            raise LoraResizeError(
                "loraResizeTrainingActive",
                "GPU is currently in use by training or another task. Switch computation device to CPU or wait for it to finish / 当前 GPU 正在被训练或其他任务占用，请切换为 CPU 或等待完成",
                status_code=409,
            )
        state = _TaskState(task_id=task_id, task_type=task_type, model_path=model_path, resolved_path=resolved_path)
        _tasks[task_id] = state
        while len(_tasks) > _MAX_TASK_HISTORY:
            evict_id = next((tid for tid, st in _tasks.items() if st.status not in _ACTIVE_STATUSES), None)
            if evict_id is None:
                break
            _tasks.pop(evict_id, None)
    return state, claim_owner


def _append_log(task_id: str, line: str) -> None:
    with _lock:
        state = _tasks.get(task_id)
        if state is None:
            return
        state.logs.append(line)
        if len(state.logs) > _MAX_LOG_LINES:
            del state.logs[: len(state.logs) - _MAX_LOG_LINES]
        state.updated_at = time.time()


def _update_progress(task_id: str, current: int, total: int, current_layer: str) -> None:
    percent = round((current / total) * 100.0, 1) if total > 0 else 0.0
    with _lock:
        state = _tasks.get(task_id)
        if state is None:
            return
        state.progress = {
            "current": int(current),
            "total": int(total),
            "percent": min(100.0, max(0.0, percent)),
            "current_layer": str(current_layer or ""),
        }
        state.updated_at = time.time()


def _spawn_worker(state: _TaskState, claim_owner: str | None, eff_device: str, work: Callable[[], None]) -> None:
    def _runner() -> None:
        gpu_ctx = gpu_inference_lock if eff_device.startswith("cuda") else nullcontext()
        try:
            with gpu_ctx:
                work()
        except Exception as exc:
            if isinstance(exc, ResizeCancelledError):
                _append_log(state.task_id, str(exc))
                status, code = "cancelled", "cancelled"
            else:
                _append_log(state.task_id, f"Error / 错误: {exc}")
                status, code = "failed", _map_exception(exc)[0]
            with _lock:
                cur = _tasks.get(state.task_id)
                if cur is not None:
                    cur.status, cur.error, cur.error_code, cur.updated_at = status, str(exc), code, time.time()
        finally:
            if claim_owner is not None:
                tm.release_external(claim_owner)

    try:
        threading.Thread(target=_runner, daemon=True, name=f"lora-resize-{state.task_type}-{state.task_id}").start()
    except BaseException:
        with _lock:
            _tasks.pop(state.task_id, None)
        if claim_owner is not None:
            tm.release_external(claim_owner)
        raise


def start_analyze(
    *,
    model_path: str,
    svd_method: str = "qr",
    svd_lowrank_niter: int | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    resolved = _resolve_existing_model(model_path)
    method = (str(svd_method).strip() or "qr") if svd_method is not None else "qr"
    if method not in SVD_METHODS:
        valid_methods = ", ".join(sorted(SVD_METHODS))
        raise LoraResizeError(
            "loraResizeInvalidParams",
            f"Invalid svd_method: {method}. Valid values: {valid_methods} / svd_method 无效：{method}，可选值：{valid_methods}",
        )
    eff_niter = DEFAULT_SVD_LOWRANK_NITER if svd_lowrank_niter is None else int(svd_lowrank_niter)
    if eff_niter < 0 or eff_niter > MAX_SVD_LOWRANK_NITER:
        raise LoraResizeError("loraResizeInvalidParams", f"svd_lowrank_niter must be in [0, {MAX_SVD_LOWRANK_NITER}]")

    eff_device = _resolve_compute_device(device)
    cache_key = _analysis_cache_key(resolved, method, eff_niter, eff_device)
    with _lock:
        cached = _analysis_by_key.get(cache_key)
        if cached is not None:
            _analysis_by_key.move_to_end(cache_key)
            cached_copy = copy.deepcopy(cached)
            cached_copy["device"] = eff_device
            return {"task_id": None, "analysis_id": cached_copy["analysis_id"], "status": "done", "cached": True, "analysis": cached_copy}

    _preflight_safetensors_layers(resolved)
    state, claim_owner = _reserve_task_slot("analyze", eff_device, model_path=to_display_path(resolved), resolved_path=str(resolved))
    tid = state.task_id

    def _work() -> None:
        _append_log(tid, f"Analyzing SVD spectrum ({method}, device={eff_device}) / 正在分析 SVD 谱（{method}，device={eff_device}）")
        payload = analyze_lora_spectrum(
            resolved,
            svd_method=method,
            svd_lowrank_niter=eff_niter,
            device=eff_device,
            progress_cb=lambda c, t, layer: _update_progress(tid, c, t, layer),
            cancel_check=state.cancel_event.is_set,
        )
        with _lock:
            if state.cancel_event.is_set():
                raise ResizeCancelledError("Analysis cancelled / 分析已取消")
            _store_analysis(cache_key, payload)
            _append_log(tid, f"SVD analysis complete: {payload['total_layers']} layers in {payload['elapsed_sec']:.2f}s / SVD 分析完成：{payload['total_layers']} 层，耗时 {payload['elapsed_sec']:.2f}s")
            cur = _tasks.get(tid)
            if cur is not None:
                cur.status, cur.analysis_id, cur.updated_at = "done", payload["analysis_id"], time.time()

    _spawn_worker(state, claim_owner, eff_device, _work)
    return {
        "task_id": tid,
        "analysis_id": None,
        "status": "running",
        "cached": False,
        "analysis": None,
        "model_path": state.model_path,
        "resolved_path": state.resolved_path,
    }


def _resolve_save_target(
    *,
    source_path: Path,
    save_to: str | None,
    output_dir: str | None,
    output_filename: str | None,
    new_rank: int = 32,
    dynamic_method: str | None = None,
    dynamic_param: float | None = None,
    save_precision: str | None = None,
) -> Path:
    default_ext = source_path.suffix.lower() if source_path.suffix.lower() in SUPPORTED_EXTS else ".safetensors"
    raw_save = clean_path_input(save_to)
    if raw_save:
        target = _constants.resolve_project_path(raw_save)
    else:
        raw_dir, raw_name = clean_path_input(output_dir), clean_path_input(output_filename)
        if not raw_name:
            raw_name = build_default_output_filename(
                source_path, new_rank=new_rank, dynamic_method=dynamic_method, dynamic_param=dynamic_param, save_precision=save_precision
            )
        else:
            if "/" in raw_name or "\\" in raw_name or raw_name in (".", ".."):
                raise LoraResizeError("loraResizeInvalidParams", "output_filename must be a plain filename / 输出文件名不能包含路径分隔符")
            if Path(raw_name).suffix.lower() not in SUPPORTED_EXTS:
                raw_name = f"{raw_name}{default_ext}"
        target = ((_constants.resolve_project_path(raw_dir) if raw_dir else source_path.parent.resolve()) / raw_name).resolve()

    if target.suffix.lower() not in SUPPORTED_EXTS:
        raise LoraResizeError("loraResizeInvalidParams", f"Unsupported output extension '{target.suffix}'. Supported: .safetensors, .pt, .pth, .ckpt")
    return target


def start_execute(
    *,
    model_path: str,
    save_to: str | None = None,
    output_dir: str | None = None,
    output_filename: str | None = None,
    new_rank: int = 16,
    new_conv_rank: int | None = None,
    save_precision: str | None = None,
    device: str | None = None,
    verbose: bool = False,
    dynamic_method: str | None = None,
    dynamic_param: float | None = None,
    svd_method: str = "qr",
    svd_lowrank_niter: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    resolved_src = _resolve_existing_model(model_path)
    try:
        norm_dynamic = normalize_dynamic_method(dynamic_method)
        validated_param = validate_dynamic_param(norm_dynamic, dynamic_param)
    except ValueError as exc:
        raise LoraResizeError("loraResizeInvalidParams", str(exc)) from exc

    rank_int = int(new_rank)
    conv_rank_int = int(new_conv_rank) if new_conv_rank is not None else None
    niter_int = int(svd_lowrank_niter) if svd_lowrank_niter is not None else None
    norm_precision = (str(save_precision).strip() or None) if save_precision is not None else None
    method = (str(svd_method).strip() or "qr") if svd_method is not None else "qr"
    try:
        validate_ranks(rank_int, conv_rank_int)
    except ValueError as exc:
        raise LoraResizeError("loraResizeInvalidParams", f"rank must be in [1, {MAX_RANK}]") from exc
    if norm_precision not in SAVE_PRECISIONS:
        valid_precisions = ", ".join(sorted(p for p in SAVE_PRECISIONS if p is not None))
        raise LoraResizeError(
            "loraResizeInvalidParams",
            f"Invalid save_precision: {norm_precision}. Valid values: {valid_precisions} (or omit) / save_precision 无效：{norm_precision}，可选值：{valid_precisions}（或留空）",
        )
    if method not in SVD_METHODS:
        valid_methods = ", ".join(sorted(SVD_METHODS))
        raise LoraResizeError(
            "loraResizeInvalidParams",
            f"Invalid svd_method: {method}. Valid values: {valid_methods} / svd_method 无效：{method}，可选值：{valid_methods}",
        )
    if niter_int is not None and not (0 <= niter_int <= MAX_SVD_LOWRANK_NITER):
        raise LoraResizeError("loraResizeInvalidParams", f"svd_lowrank_niter must be in [0, {MAX_SVD_LOWRANK_NITER}]")

    resolved_dst = _resolve_save_target(
        source_path=resolved_src, save_to=save_to, output_dir=output_dir, output_filename=output_filename,
        new_rank=rank_int, dynamic_method=norm_dynamic, dynamic_param=validated_param, save_precision=norm_precision,
    )
    if resolved_dst == resolved_src:
        raise LoraResizeError(
            "loraResizeOverwriteSourceForbidden",
            "Output path matches the source file. Change the output directory or filename / 输出路径不能与源模型文件相同，请修改输出目录或文件名",
            status_code=409,
        )
    allow_overwrite = bool(overwrite)
    if resolved_dst.exists() and not allow_overwrite:
        display_dst = to_display_path(resolved_dst)
        raise LoraResizeError(
            "loraResizeTargetExists",
            f"Target file already exists: {display_dst} / 目标文件已存在",
            status_code=409,
            data={"save_to": display_dst, "resolved_save_to": str(resolved_dst)},
        )

    eff_device = _resolve_compute_device(device)
    _preflight_safetensors_layers(resolved_src)
    state, claim_owner = _reserve_task_slot("execute", eff_device, model_path=to_display_path(resolved_src), resolved_path=str(resolved_src))
    tid = state.task_id

    def _on_published(published_path: Path) -> None:
        resolved_pub = str(published_path.resolve())
        try:
            st = published_path.stat()
            fp: tuple[int, int, int, int] | None = (int(st.st_size), int(st.st_mtime_ns), int(st.st_dev), int(st.st_ino))
        except OSError:
            fp = None
        with _lock:
            for other_id, other in _tasks.items():
                saved = other.result.get("resolved_save_to") if (other_id != tid and other.task_type == "execute" and isinstance(other.result, dict)) else None
                if saved:
                    try:
                        if str(Path(saved).resolve()) == resolved_pub:
                            other.output_superseded = True
                    except OSError:
                        pass
            cur = _tasks.get(tid)
            if cur is not None:
                cur.published, cur.output_fingerprint = True, fp

    def _work() -> None:
        result = resize_lora_file(
            model_path=resolved_src, save_to=resolved_dst, new_rank=rank_int, new_conv_rank=conv_rank_int,
            save_precision=norm_precision, device=eff_device, verbose=bool(verbose),
            dynamic_method=norm_dynamic, dynamic_param=validated_param, svd_method=method,
            svd_lowrank_niter=niter_int, overwrite=allow_overwrite,
            progress_cb=lambda c, t, layer: _update_progress(tid, c, t, layer),
            log_cb=lambda line: _append_log(tid, line),
            cancel_event=state.cancel_event, publish_lock=state.publish_lock, on_published=_on_published,
        )
        with _lock:
            cur = _tasks.get(tid)
            if cur is not None:
                cur.status, cur.result, cur.updated_at = "done", result, time.time()

    _spawn_worker(state, claim_owner, eff_device, _work)
    return {"task_id": tid, "status": "running", "save_to": to_display_path(resolved_dst)}


def task_snapshot(task_id: str, *, include_analysis: bool = True) -> dict[str, Any]:
    with _lock:
        state = _tasks.get(str(task_id or "").strip())
        if state is None:
            raise LoraResizeError("loraResizeTaskNotFound", f"Task not found: {task_id}", status_code=404)
        analysis_copy = None
        if include_analysis and state.analysis_id:
            cache_key = _analysis_by_id.get(state.analysis_id)
            if cache_key is not None and cache_key in _analysis_by_key:
                analysis_copy = copy.deepcopy(_analysis_by_key[cache_key])
        return {
            "task_id": state.task_id, "task_type": state.task_type, "status": state.status,
            "model_path": state.model_path, "resolved_path": state.resolved_path, "progress": dict(state.progress), "logs": list(state.logs),
            "error": state.error, "error_code": state.error_code, "analysis_id": state.analysis_id,
            "analysis": analysis_copy, "result": copy.deepcopy(state.result) if state.result is not None else None,
            "updated_at": state.updated_at,
        }


def latest_task_snapshot(*, include_analysis: bool = False) -> dict[str, Any] | None:
    with _lock:
        if not _tasks:
            return None
        active_id = next((tid for tid in reversed(_tasks) if _tasks[tid].status in _ACTIVE_STATUSES), None)
        return task_snapshot(active_id or next(reversed(_tasks)), include_analysis=include_analysis)


def get_completed_output_path(task_id: str) -> Path:
    tid = str(task_id or "").strip()
    if not tid:
        raise LoraResizeError("loraResizeInvalidParams", "task_id is required / 缺少任务 ID")
    with _lock:
        state = _tasks.get(tid)
        if state is None:
            raise LoraResizeError("loraResizeTaskNotFound", f"Task not found: {tid}", status_code=404)
        if state.task_type != "execute" or state.status != "done" or not isinstance(state.result, dict):
            raise LoraResizeError("loraResizeInvalidParams", "Task has no completed output file / 该任务尚未生成可下载的输出文件")
        if state.output_superseded:
            raise LoraResizeError("loraResizeOutputReplaced", "Output file was overwritten by a later task / 该任务的输出文件已被后续任务覆盖", status_code=409)
        raw_path, fingerprint = state.result.get("resolved_save_to"), state.output_fingerprint
    if not raw_path:
        raise LoraResizeError("loraResizeFileNotFound", "Output file path unavailable / 输出文件路径不可用", status_code=404)
    target = Path(raw_path).resolve()
    if not target.is_file():
        raise LoraResizeError("loraResizeFileNotFound", "Output file no longer exists / 输出文件不存在", status_code=404)
    if fingerprint is not None:
        fp_size, fp_mtime_ns, fp_dev, fp_ino = fingerprint
        try:
            st = target.stat()
        except OSError as exc:
            raise LoraResizeError("loraResizeFileNotFound", "Output file no longer exists / 输出文件不存在", status_code=404) from exc
        if st.st_size != fp_size or st.st_mtime_ns != fp_mtime_ns or (fp_ino and st.st_ino and (st.st_dev != fp_dev or st.st_ino != fp_ino)):
            raise LoraResizeError("loraResizeOutputReplaced", "Output file was modified or replaced after this task completed / 该任务的输出文件已被覆盖或修改", status_code=409)
    return target


def resolve_reveal_target(*, task_id: str | None = None, path: str | None = None) -> Path:
    tid = str(task_id or "").strip()
    if tid:
        return get_completed_output_path(tid)
    cleaned = clean_path_input(path)
    if not cleaned:
        raise LoraResizeError("loraResizeInvalidParams", "task_id or path is required / 请提供任务 ID 或输出路径")
    try:
        candidate = _constants.resolve_project_path(cleaned)
    except (ValueError, OSError) as exc:
        raise LoraResizeError("loraResizeInvalidParams", f"Invalid path: {exc}") from exc

    known_outputs: set[Path] = set()
    with _lock:
        for state in _tasks.values():
            saved = state.result.get("resolved_save_to") if (state.task_type == "execute" and state.status == "done" and isinstance(state.result, dict)) else None
            if saved:
                try:
                    known_outputs.add(Path(saved).resolve())
                except OSError:
                    pass
    if candidate not in known_outputs and not candidate.is_relative_to(_constants.OUTPUT_DIR.resolve()):
        raise LoraResizeError("loraResizeInvalidParams", "Path is outside allowed output locations / 路径不在允许的输出目录范围内")
    if not (candidate.is_file() or candidate.is_dir()):
        raise LoraResizeError("loraResizeFileNotFound", "Target file not found / 目标文件不存在", status_code=404)
    return candidate


def cancel_task(task_id: str | None = None) -> dict[str, Any]:
    with _lock:
        target_id = str(task_id or "").strip() or next((tid for tid in reversed(_tasks) if _tasks[tid].status in _ACTIVE_STATUSES), "")
        state = _tasks.get(target_id) if target_id else None
        if state is None or state.status not in _ACTIVE_STATUSES or state.published:
            return {"cancelled": False, "task_id": target_id or None}

    state.cancel_event.set()
    with state.publish_lock:
        with _lock:
            cur = _tasks.get(target_id)
            return {
                "cancelled": bool(cur is not None and not cur.published and cur.status not in ("done", "failed")),
                "task_id": target_id or None,
            }


def clear_task_state() -> dict[str, Any]:
    with _lock:
        if _has_active_task_locked():
            raise LoraResizeError("loraResizeTaskRunning", "Cannot clear logs while a task is running / 任务运行中无法清空日志", status_code=409)
        cleared_ids = list(_tasks.keys())
        _tasks.clear()
        return {"cleared": True, "cleared_task_ids": cleared_ids}


def clear_caches_for_test() -> None:
    global _gpu_report_cache
    with _lock:
        _analysis_by_key.clear()
        _analysis_by_id.clear()
        _tasks.clear()
        _gpu_report_cache = None
