"""HTTP routes for the built-in application updater."""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from backend.core import updater
from backend.server.models import APIResponseFail, APIResponseSuccess

router = APIRouter()


def _no_store(body, status_code: int = 200) -> JSONResponse:
    return JSONResponse(
        content=body.model_dump(),
        status_code=status_code,
        headers={"Cache-Control": "no-store"},
    )


@router.get("/updater/status")
async def get_updater_status(
    request: Request,
    locale: str = Query("zh-CN"),
    reveal: bool = Query(False),
    preflight: bool = Query(False),
):
    data = await updater.get_status(
        locale=locale,
        request=request,
        manual_override=reveal,
        preflight=preflight,
    )
    return _no_store(APIResponseSuccess(data=data))


@router.post("/updater/check")
async def trigger_updater_check(request: Request):
    force = True
    locale = "zh-CN"
    try:
        payload = await request.json()
        if isinstance(payload, dict):
            if "force" in payload:
                force = bool(payload["force"])
            if isinstance(payload.get("locale"), str) and payload["locale"].strip():
                locale = payload["locale"].strip()
    except Exception:
        pass
    data = await updater.check_updates(force=force, locale=locale, request=request)
    return _no_store(APIResponseSuccess(data=data))


@router.post("/updater/apply")
async def apply_update_and_restart(request: Request):
    locale = "zh-CN"
    try:
        payload = await request.json()
        if isinstance(payload, dict) and isinstance(payload.get("locale"), str) and payload["locale"].strip():
            locale = payload["locale"].strip()
    except Exception:
        pass
    ok, data, message = await updater.apply_update(locale=locale, request=request)
    if not ok:
        return _no_store(APIResponseFail(message=message or "Update blocked", data=data), status_code=409)
    return _no_store(APIResponseSuccess(data=data))


@router.post("/updater/dismiss-notice")
async def dismiss_updater_notice(request: Request):
    allowed, reason = updater.can_trigger_update_from_request(request)
    if not allowed:
        return _no_store(
            APIResponseFail(message="Remote dismiss requires localhost or --auth", data={"reason": reason}),
            status_code=403,
        )
    await asyncio.to_thread(updater.dismiss_notices)
    return _no_store(APIResponseSuccess(data={"dismissed": True}))
