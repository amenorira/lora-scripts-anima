"""FastAPI routes for the LoRA Resize (rank adjustment & dynamic SVD) tool."""
from __future__ import annotations

import asyncio
import math
from typing import Any, Callable

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse, JSONResponse

from backend.core.realtime import realtime_tasks
from backend.lora_resize import MAX_RANK, MAX_SVD_LOWRANK_NITER, service
from backend.lora_resize.service import LoraResizeError
from backend.server.models import APIResponseFail, APIResponseSuccess
from backend.utils.reveal import can_reveal_output as _can_reveal_output, reveal_in_explorer

router = APIRouter(prefix="/lora-resize")


def _bad_param(msg: str) -> LoraResizeError:
    return LoraResizeError("loraResizeInvalidParams", msg)


def _str(body: dict[str, Any], key: str, *, required: bool = False, default: str | None = None) -> str | None:
    val = body.get(key)
    if val is None or (isinstance(val, str) and not val.strip()):
        if required:
            raise _bad_param(f"{key} is required")
        return default
    if not isinstance(val, str):
        raise _bad_param(f"{key} must be a string")
    return val


def _bool(body: dict[str, Any], key: str, default: bool = False) -> bool:
    val = body.get(key)
    if val is None:
        return default
    if not isinstance(val, bool):
        raise _bad_param(f"{key} must be a boolean")
    return val


def _int(body: dict[str, Any], key: str, *, default: int | None = None, lo: int, hi: int) -> int | None:
    val = body.get(key)
    if val is None or (isinstance(val, str) and not val.strip()):
        return default
    if isinstance(val, bool):
        raise _bad_param(f"{key} must be an integer")
    if isinstance(val, int):
        num = val
    elif isinstance(val, str):
        try:
            num = int(val.strip())
        except ValueError as exc:
            raise _bad_param(f"{key} must be an integer") from exc
    else:
        raise _bad_param(f"{key} must be an integer")
    if num < lo or num > hi:
        raise _bad_param(f"{key} must be in [{lo}, {hi}]")
    return num


def _float(body: dict[str, Any], key: str) -> float | None:
    val = body.get(key)
    if val is None or (isinstance(val, str) and not val.strip()):
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        raise _bad_param(f"{key} must be a number")
    try:
        num = float(val.strip() if isinstance(val, str) else val)
    except ValueError as exc:
        raise _bad_param(f"{key} must be a number") from exc
    if not math.isfinite(num):
        raise _bad_param(f"{key} must be finite")
    return num


def _error_response(exc: LoraResizeError) -> JSONResponse:
    payload: dict[str, Any] = {"errorCode": exc.error_code, **exc.data}
    return JSONResponse(status_code=exc.status_code, content=APIResponseFail(message=str(exc), data=payload).model_dump())


def _internal_error_response(exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content=APIResponseFail(message=str(exc), data={"errorCode": "loraResizeInternalError"}).model_dump())


async def _json_body(request: Request) -> dict[str, Any]:
    try:
        raw = await request.json()
    except Exception as exc:
        raise _bad_param("Invalid JSON body / 请求 JSON 格式无效") from exc
    if not isinstance(raw, dict):
        raise _bad_param("Request body must be a JSON object / 请求体必须是 JSON 对象")
    return raw


async def _run(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return APIResponseSuccess(data=await asyncio.to_thread(fn, *args, **kwargs))
    except LoraResizeError as exc:
        return _error_response(exc)
    except Exception as exc:
        return _internal_error_response(exc)


@router.get("/defaults")
async def get_defaults(request: Request):
    can_reveal = _can_reveal_output(request)
    return await _run(lambda: {**service.get_defaults(), "can_reveal": can_reveal})


@router.post("/inspect")
async def inspect_model(request: Request):
    try:
        path = _str(await _json_body(request), "model_path", required=True)
    except LoraResizeError as exc:
        return _error_response(exc)
    return await _run(service.inspect_model, path)


@router.post("/analyze")
async def start_analyze(request: Request):
    try:
        body = await _json_body(request)
        result = await asyncio.to_thread(
            service.start_analyze,
            model_path=_str(body, "model_path", required=True),
            svd_method=_str(body, "svd_method", default="qr"),
            svd_lowrank_niter=_int(body, "svd_lowrank_niter", lo=0, hi=MAX_SVD_LOWRANK_NITER),
            device=_str(body, "device"),
        )
        task_id = result.get("task_id")
        if task_id:
            await realtime_tasks.register(
                task_id, "lora_resize_analyze", lambda tid=task_id: service.task_snapshot(tid, include_analysis=False)
            )
        return APIResponseSuccess(data=result)
    except LoraResizeError as exc:
        return _error_response(exc)
    except Exception as exc:
        return _internal_error_response(exc)


@router.get("/analysis/{analysis_id}")
async def get_analysis(analysis_id: str):
    return await _run(service.get_analysis, analysis_id)


@router.post("/execute")
async def start_execute(request: Request):
    try:
        body = await _json_body(request)
        result = await asyncio.to_thread(
            service.start_execute,
            model_path=_str(body, "model_path", required=True),
            save_to=_str(body, "save_to"),
            output_dir=_str(body, "output_dir"),
            output_filename=_str(body, "output_filename"),
            new_rank=_int(body, "new_rank", default=16, lo=1, hi=MAX_RANK),
            new_conv_rank=_int(body, "new_conv_rank", lo=1, hi=MAX_RANK),
            save_precision=_str(body, "save_precision"),
            device=_str(body, "device"),
            verbose=_bool(body, "verbose"),
            dynamic_method=_str(body, "dynamic_method"),
            dynamic_param=_float(body, "dynamic_param"),
            svd_method=_str(body, "svd_method", default="qr"),
            svd_lowrank_niter=_int(body, "svd_lowrank_niter", lo=0, hi=MAX_SVD_LOWRANK_NITER),
            overwrite=_bool(body, "overwrite"),
        )
        task_id = result["task_id"]
        await realtime_tasks.register(
            task_id, "lora_resize_execute", lambda tid=task_id: service.task_snapshot(tid, include_analysis=False)
        )
        return APIResponseSuccess(data=result)
    except LoraResizeError as exc:
        return _error_response(exc)
    except Exception as exc:
        return _internal_error_response(exc)


@router.post("/reveal")
async def reveal_output(request: Request):
    origin = request.headers.get("origin")
    if not _can_reveal_output(request) or (origin and origin != f"{request.url.scheme}://{request.url.netloc}"):
        return _error_response(LoraResizeError("monitorRevealUnavailable", "Reveal in Explorer is only available on local Windows sessions / 仅本地 Windows 会话支持打开所在文件夹", status_code=403))
    try:
        body = await _json_body(request)
        target = await asyncio.to_thread(service.resolve_reveal_target, task_id=_str(body, "task_id"), path=_str(body, "path"))
        reveal_in_explorer(target)
        return APIResponseSuccess(data={"revealed": True, "path": str(target)})
    except LoraResizeError as exc:
        return _error_response(exc)
    except Exception as exc:
        return _internal_error_response(exc)


@router.get("/download")
async def download_output(task_id: str = Query("")):
    try:
        target = await asyncio.to_thread(service.get_completed_output_path, task_id)
        return FileResponse(path=str(target), filename=target.name, media_type="application/octet-stream")
    except LoraResizeError as exc:
        return _error_response(exc)
    except Exception as exc:
        return _internal_error_response(exc)


@router.get("/task")
async def get_latest_task():
    return await _run(service.latest_task_snapshot, include_analysis=False)


@router.get("/tasks/{task_id}")
async def get_task(task_id: str, include_analysis: bool = True):
    return await _run(service.task_snapshot, task_id, include_analysis=include_analysis)


@router.post("/tasks/{task_id}/cancel")
async def cancel_task(task_id: str):
    return await _run(service.cancel_task, task_id)


@router.post("/cancel")
async def cancel_active_task():
    return await _run(service.cancel_task, None)


@router.post("/clear")
async def clear_task_state():
    try:
        res = await asyncio.to_thread(service.clear_task_state)
        realtime_tasks.unregister(*(res.get("cleared_task_ids") or ()))
        return APIResponseSuccess(data={"cleared": True})
    except LoraResizeError as exc:
        return _error_response(exc)
    except Exception as exc:
        return _internal_error_response(exc)
