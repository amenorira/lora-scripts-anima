"""Unified, capability-scoped image preview endpoint."""
from __future__ import annotations

import asyncio
import mimetypes
import os
import stat as stat_module
from pathlib import Path
from weakref import WeakKeyDictionary

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse, Response

from backend.image_preview import (
    IMAGE_EXTENSIONS,
    get_cached_preview_path,
    lookup_cached_preview_path,
    normalize_variant,
    preview_etag,
)

router = APIRouter()
_PREVIEW_RENDER_CONCURRENCY = 3
_render_semaphores: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = WeakKeyDictionary()


def _render_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _render_semaphores.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(_PREVIEW_RENDER_CONCURRENCY)
        _render_semaphores[loop] = sem
    return sem


def _resolve_dataset_image(session_id: str, relative_path: str) -> Path | None:
    from backend.tageditor.sessions import dataset_sessions

    if not session_id or not relative_path or Path(relative_path).is_absolute():
        return None
    try:
        session = dataset_sessions.get(session_id)
    except KeyError:
        return None
    normalized = relative_path.replace("\\", "/")
    item = session.image_by_rel_path.get(normalized)
    if not item:
        return None
    candidate = Path(str(item.get("path", ""))).resolve()
    try:
        candidate.relative_to(session.directory.resolve())
    except ValueError:
        return None
    return candidate


async def serve_preview_file(
    source: Path,
    *,
    variant: str,
    size: int | None = None,
    request: Request | None = None,
    orient: bool = True,
):
    def _prepare() -> tuple[Path, str, str, os.stat_result]:
        normalized = normalize_variant(variant)
        resolved = source.resolve()
        st = resolved.stat()
        if not stat_module.S_ISREG(st.st_mode) or resolved.suffix.lower() not in IMAGE_EXTENSIONS:
            raise FileNotFoundError(resolved)
        tag = preview_etag(resolved, normalized, size, orient=orient, stat=st)
        return resolved, normalized, tag, st

    try:
        source, variant, etag, file_stat = await asyncio.to_thread(_prepare)
    except (FileNotFoundError, OSError, ValueError):
        return PlainTextResponse("", status_code=404)

    versioned = bool(request and (request.query_params.get('v') or request.query_params.get('version')))
    headers = {
        # URLs without a file revision must revalidate when an image is replaced.
        "Cache-Control": "private, max-age=86400, immutable" if versioned else "private, no-cache",
        "ETag": f'"{etag}"',
    }
    if request and request.headers.get("if-none-match") == headers["ETag"]:
        return Response(status_code=304, headers=headers)
    if variant == "original":
        media_type = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
        return FileResponse(source, media_type=media_type, headers=headers)
    if request is not None and await request.is_disconnected():
        return Response(status_code=499)
    try:
        rendered = await asyncio.to_thread(
            lookup_cached_preview_path, source, variant, size, orient=orient, stat=file_stat
        )
    except (FileNotFoundError, OSError, ValueError):
        rendered = None
    if rendered is None:
        async with _render_semaphore():
            if request is not None and await request.is_disconnected():
                return Response(status_code=499)
            try:
                rendered = await asyncio.to_thread(get_cached_preview_path, source, variant, size, orient=orient)
            except Exception:
                return PlainTextResponse("", status_code=500)
    return FileResponse(rendered, media_type="image/webp", headers=headers)


@router.get("/image-preview")
async def image_preview(
    request: Request,
    scope: str = Query(...),
    variant: str = Query("preview"),
    path: str = Query(""),
    run_dir: str = Query(""),
    session_id: str = Query(""),
    source_token: str = Query(""),
    index: int = Query(-1),
    size: int | None = Query(None, ge=64, le=4096),
):
    """Serve thumb/preview/inspect/original variants from a scoped image capability."""
    source: Path | None = None
    if scope == "artifact":
        from backend.monitor.run_registry import resolve_artifact_file

        source = await asyncio.to_thread(resolve_artifact_file, run_dir, path)
    elif scope == "dataset":
        source = await asyncio.to_thread(_resolve_dataset_image, session_id, path)
    elif scope == "crop":
        from backend.training.datasets.crop_preview import resolve_preview_image

        source = resolve_preview_image(session_id, path)
    elif scope == "tagger":
        from backend.tagger.workspace import source_item

        try:
            source = await asyncio.to_thread(source_item, source_token, index)
        except (KeyError, IndexError, ValueError):
            source = None
    elif scope == "loss_sample":
        from backend.monitor.dataset_diagnostics import resolve_loss_sample_image

        source = await asyncio.to_thread(resolve_loss_sample_image, run_dir, path)
    if source is None:
        return PlainTextResponse("", status_code=404)
    return await serve_preview_file(source, variant=variant, size=size, request=request, orient=scope != "crop")
