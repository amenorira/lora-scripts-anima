"""Tagger API routes."""

import asyncio
import os
import uuid
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from backend.async_utils import settled_to_thread
from backend.constants import TAGGER_CACHE_DIR
from backend.core.realtime import SERVER_INSTANCE_ID, realtime_tasks
from backend.log import log
from backend.server.models import APIResponseFail, APIResponseSuccess, TaggerInterrogateRequest
from backend.tagger.errors import TaggerUserError, error_data


def __getattr__(name: str):
    if name in ("available_interrogators", "LegacyBatch"):
        from backend.tagger import interrogator

        value = getattr(interrogator, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _lazy(name: str):
    g = globals()
    return g[name] if name in g else __getattr__(name)


def _ws():
    from backend.tagger import workspace

    return workspace


router = APIRouter()
_legacy_batches: dict[str, Any] = {}


@router.get("/tagger/api/caption-template")
async def caption_template():
    from backend.tagger import captioning

    return APIResponseSuccess(data={"prompt": captioning.upstream.DEFAULT_PROMPT})


def _copy_upload(stream, target: Path) -> None:
    written = 0
    with target.open("wb") as output:
        while chunk := stream.read(1024 * 1024):
            written += len(chunk)
            if written > 100 * 1024 * 1024:
                raise TaggerUserError("taggerUploadTooLarge", "Image exceeds the 100 MB upload limit / 图片超过 100 MB 限制")
            output.write(chunk)


def _verify_image(path: Path) -> None:
    from PIL import Image

    with Image.open(path) as image:
        image.verify()


@router.post("/interrogate")
async def run_interrogate(req: TaggerInterrogateRequest):
    ws = _ws()
    task_id = str(uuid.uuid4())[:8]
    owner = f"legacy-tagger:{task_id}"
    try:
        ws.claim_direct_tagger(owner)
    except RuntimeError as exc:
        return APIResponseFail(message=str(exc), data=error_data(exc))
    batch = _lazy("LegacyBatch")()
    _legacy_batches[task_id] = batch

    async def _run_claimed():
        try:
            await settled_to_thread(batch.run, req)
        finally:
            ws.release_direct_tagger(owner)

    try:
        await realtime_tasks.register(task_id, "tagger", batch.snapshot,
                                      on_expire=lambda: _legacy_batches.pop(task_id, None))
        asyncio.create_task(_run_claimed())
    except BaseException:
        realtime_tasks.unregister(task_id)
        _legacy_batches.pop(task_id, None)
        ws.release_direct_tagger(owner)
        raise
    return APIResponseSuccess(data={"task_id": task_id})


@router.post("/interrogate/stop")
async def stop_interrogate(task_id: str):
    """Cancel a running tagger task."""
    if batch := _legacy_batches.get(task_id):
        batch.cancel()
        return APIResponseSuccess(data={"message": "Task cancelled / 任务已取消"})
    return APIResponseFail(
        message="Task not found / 任务不存在",
        data={"errorCode": "taggerTaskNotFound", "errorParams": {}},
    )


@router.get("/tagger/models")
async def list_tagger_models():
    """List local model capabilities and installation state."""
    from backend.tagger.registry import model_payload

    return APIResponseSuccess(data=await asyncio.to_thread(model_payload))


@router.post("/tagger/source/scan")
async def tagger_scan_source(request: Request):
    try:
        body = await request.json()
        result = await asyncio.to_thread(
            _ws().scan_source,
            str(body.get("path") or ""),
            bool(body.get("recursive", True)),
            str(body.get("caption_extension", ".txt") or ""),
            body.get("caption_options"),
        )
        return APIResponseSuccess(data=result)
    except Exception as exc:
        return APIResponseFail(message=str(exc), data=error_data(exc))


@router.post("/tagger/uploads")
async def tagger_upload(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        return APIResponseFail(
            message="File is not an image / 文件不是图片",
            data={"errorCode": "taggerNotAnImage", "errorParams": {}},
        )
    suffix = Path(file.filename or "upload.png").suffix.lower() or ".png"
    upload_dir = TAGGER_CACHE_DIR / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = upload_dir / f"{uuid.uuid4().hex}{suffix}"
    temporary = target.with_suffix(target.suffix + ".partial")
    try:
        await asyncio.to_thread(_copy_upload, file.file, temporary)
        await asyncio.to_thread(os.replace, temporary, target)
        await asyncio.to_thread(_verify_image, target)
        result = await asyncio.to_thread(_ws().register_upload, target)
        return APIResponseSuccess(data=result)
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        data = error_data(exc) or {"errorCode": "taggerUploadFailed", "errorParams": {"detail": str(exc)[:240]}}
        return APIResponseFail(message=f"Upload failed / 上传失败: {str(exc)[:240]}", data=data)


@router.get("/tagger/source/{source_token}/items")
async def list_tagger_source_items(source_token: str, offset: int = 0, limit: int = 120):
    try:
        return APIResponseSuccess(data=await asyncio.to_thread(_ws().source_items, source_token, offset, limit))
    except Exception as exc:
        return APIResponseFail(message=str(exc), data=error_data(exc))


def annotation_options(caption_extension: str = ".txt", reference_extension: str = ".txt",
                       sidecar_suffix: str = "_caption.json", separator: str = "---===---", output_format: str = "multi") -> dict:
    return dict(caption_extension=caption_extension, reference_extension=reference_extension,
                sidecar_suffix=sidecar_suffix, separator=separator, output_format=output_format)


@router.get("/tagger/source/{source_token}/annotations")
async def list_annotations(source_token: str, offset: int = 0, limit: int = 60, status: str = "all", q: str = "",
                           refresh: bool = False, task_id: str = "", cached: bool = False, options: dict = Depends(annotation_options)):
    try:
        return APIResponseSuccess(data=await asyncio.to_thread(_ws().annotations, source_token, offset, limit, status, q, refresh, options, task_id, cached))
    except Exception as exc:
        return APIResponseFail(message=str(exc), data=error_data(exc))


@router.get("/tagger/source/{source_token}/annotations/{index}")
async def get_annotation(source_token: str, index: int, options: dict = Depends(annotation_options)):
    try:
        return APIResponseSuccess(data=await asyncio.to_thread(_ws().annotation_detail, source_token, index, options))
    except Exception as exc:
        return APIResponseFail(message=str(exc), data=error_data(exc))


@router.post("/tagger/source/{source_token}/caption-plan")
async def get_caption_plan(source_token: str, request: Request):
    try:
        options = await request.json()
        return APIResponseSuccess(data=await asyncio.to_thread(_ws().caption_plan, source_token, options))
    except Exception as exc:
        return APIResponseFail(message=str(exc), data=error_data(exc))


@router.get("/tagger/caption/preview-state")
async def caption_preview_state():
    return APIResponseSuccess(data=_ws().preview_state())


@router.post("/tagger/caption/preview-cancel")
async def cancel_caption_preview(request: Request):
    body = await request.json()
    return APIResponseSuccess(data={"cancelling": _ws().cancel_preview(str(body.get("request_id") or ""))})


@router.post("/tagger/caption/preview")
async def caption_preview(request: Request):
    ws = _ws()
    body = await request.json()
    preview = None
    try:
        preview = ws.prepare_preview(body)
        return APIResponseSuccess(data=await settled_to_thread(ws.preview_caption, body, preview))
    except InterruptedError:
        return APIResponseFail(
            message="Preview cancelled / 预览已取消",
            data={"errorCode": "taggerPreviewCancelled", "errorParams": {}},
        )
    except Exception as exc:
        message = str(exc)
        key = str((body.get("api") or {}).get("api_key") or "")
        if key:
            message = message.replace(key, "[redacted]")
        return APIResponseFail(message=message[:2000], data=error_data(exc))
    finally:
        # settled_to_thread waits for the worker's HTTP client before releasing.
        if preview is not None:
            ws.release_direct_tagger(preview["request_id"])


@router.post("/tagger/tasks")
async def start_tagger_workspace_task(request: Request):
    ws = _ws()
    try:
        body = await request.json()
        task_id = await asyncio.to_thread(ws.create_task, body)
        await realtime_tasks.register(
            task_id,
            "tagger",
            lambda task_id=task_id: ws.task_snapshot(task_id),
        )
        return APIResponseSuccess(data={"task_id": task_id})
    except Exception as exc:
        return APIResponseFail(message=str(exc), data=error_data(exc))


@router.get("/tagger/tasks/{task_id}/status")
async def get_tagger_workspace_task(task_id: str):
    snapshot = await asyncio.to_thread(_ws().task_snapshot, task_id)
    if snapshot.get("status") == "error" and snapshot.get("error_detail", "").startswith("Task not found"):
        return APIResponseFail(
            message=snapshot["error_detail"],
            data={"server_instance_id": SERVER_INSTANCE_ID, "errorCode": "taggerTaskNotFound", "errorParams": {}},
        )
    return APIResponseSuccess(data={**snapshot, "server_instance_id": SERVER_INSTANCE_ID})


@router.post("/tagger/tasks/{task_id}/cancel")
async def stop_tagger_workspace_task(task_id: str):
    if _ws().cancel_task(task_id):
        return APIResponseSuccess(data={"message": "Task cancellation requested"})
    return APIResponseFail(
        message="Task not found / 任务不存在",
        data={"errorCode": "taggerTaskNotFound", "errorParams": {}},
    )


@router.post("/tagger/tasks/{task_id}/retry")
async def retry_tagger_workspace_task(task_id: str):
    ws = _ws()
    try:
        new_task_id = await asyncio.to_thread(ws.retry_failed_task, task_id)
        await realtime_tasks.register(
            new_task_id,
            "tagger",
            lambda task_id=new_task_id: ws.task_snapshot(task_id),
        )
        return APIResponseSuccess(data={"task_id": new_task_id, "server_instance_id": SERVER_INSTANCE_ID})
    except Exception as exc:
        data = {"server_instance_id": SERVER_INSTANCE_ID}
        if coded := error_data(exc):
            data.update(coded)
        return APIResponseFail(message=str(exc), data=data)


@router.get("/tagger/tasks/{task_id}/items")
async def list_tagger_workspace_items(task_id: str, offset: int = 0, limit: int = 120, failed_only: bool = False):
    try:
        return APIResponseSuccess(data=await asyncio.to_thread(_ws().task_items, task_id, offset, limit, failed_only))
    except Exception as exc:
        return APIResponseFail(message=str(exc), data=error_data(exc))


@router.get("/tagger/tasks/{task_id}/check-prompt")
async def get_check_prompt(task_id: str):
    try:
        return APIResponseSuccess(data=_ws().task_check_prompt(task_id))
    except Exception as exc:
        return APIResponseFail(message=str(exc), data=error_data(exc))


@router.get("/tagger/tasks/active")
async def active_tagger_workspace_task():
    return APIResponseSuccess(data={"task_id": _ws().latest_active_task_id()})



@router.post("/tagger/single")
async def tagger_single_image(
    file: UploadFile = File(...),
    interrogator_model: str = Form(...),
):
    """Single-image tag inference. Returns all categories with raw confidence scores."""
    from PIL import Image, UnidentifiedImageError

    if not file.content_type or not file.content_type.startswith("image/"):
        return APIResponseFail(
            message="File is not an image / 文件不是图片",
            data={"errorCode": "taggerNotAnImage", "errorParams": {}},
        )

    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents))
    except UnidentifiedImageError:
        return APIResponseFail(
            message="Cannot identify image format / 无法识别图片格式",
            data={"errorCode": "taggerUnidentifiedImage", "errorParams": {}},
        )
    except Exception as exc:
        return APIResponseFail(
            message=f"Failed to read image / 图片读取失败: {str(exc)[:200]}",
            data={"errorCode": "taggerReadImageFailed", "errorParams": {"detail": str(exc)[:200]}},
        )

    interrogator = _lazy("available_interrogators").get(interrogator_model)
    if interrogator is None:
        image.close()
        return APIResponseFail(
            message=f"Unknown model: {interrogator_model} / 未知模型: {interrogator_model}",
            data={"errorCode": "taggerUnknownModel", "errorParams": {"model": interrogator_model}},
        )

    ws = _ws()
    owner = f"single-tagger:{uuid.uuid4().hex}"
    try:
        ws.claim_direct_tagger(owner)
    except RuntimeError as exc:
        image.close()
        return APIResponseFail(message=str(exc), data=error_data(exc))

    try:
        from backend.tasks import gpu_inference_lock

        def _infer():
            with gpu_inference_lock:
                return interrogator.interrogate(image)

        tags = await settled_to_thread(_infer)
    except Exception as exc:
        log.exception("Single-image inference failed / 单张推理失败")
        return APIResponseFail(
            message=f"Inference failed / 推理失败: {str(exc)[:200]}",
            data={"errorCode": "taggerInferenceFailed", "errorParams": {"detail": str(exc)[:200]}},
        )
    finally:
        ws.release_direct_tagger(owner)
        image.close()

    categories = {
        category: [[tag_name, round(confidence, 4)] for tag_name, confidence in tag_list if confidence >= 0.01]
        for category, tag_list in tags.items()
    }
    categories = {category: tag_list for category, tag_list in categories.items() if tag_list}
    labels = {category: category for category in categories}
    return APIResponseSuccess(data={
        "model": interrogator_model,
        "categories": categories,
        "labels": labels,
    })


@router.post("/tagger/api/test")
async def tagger_api_test(request: Request):
    """Verify connectivity and fetch models using the selected API protocol."""
    from backend.tagger import api_engine

    body = await request.json()
    try:
        models = await asyncio.to_thread(
            api_engine.list_models,
            str(body.get("base_url") or ""),
            str(body.get("api_key") or os.environ.get("OPENAI_API_KEY") or "none"),
            str(body.get("protocol") or api_engine.PROTOCOL_CHAT),
        )
        return APIResponseSuccess(data={"models": models[:100], "count": len(models)})
    except Exception as exc:
        return APIResponseFail(message=str(exc), data=error_data(exc))
