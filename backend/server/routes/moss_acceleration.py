"""Optional MOSS encoder kernels, isolated from the managed venv."""
import asyncio

from fastapi import APIRouter, Request

from backend.core.install_jobs import InstallJobs
from backend.utils.import_cache import invalidate_import_caches

router = APIRouter()
install_jobs = InstallJobs("moss-acceleration")


@router.get("/moss-acceleration/status")
async def status() -> dict:
    from tools import moss_acceleration

    def _run():
        invalidate_import_caches()
        return moss_acceleration.current_status()

    return await asyncio.to_thread(_run)


@router.post("/moss-acceleration/enabled")
async def enabled(request: Request) -> dict:
    from tools import moss_acceleration

    try:
        body = await request.json()
        value = body.get("enabled") if isinstance(body, dict) else None
        if not isinstance(value, bool):
            return {
                "success": False,
                "message": "enabled must be boolean / enabled 必须为布尔值",
                "error_code": "environmentInvalidToggleRequest",
            }
        result = await asyncio.to_thread(moss_acceleration.set_enabled, value)
        return {"success": True, "data": result}
    except RuntimeError as exc:
        return {"success": False, "message": str(exc), "error_code": "environmentMossVerifyRequired"}
    except (ValueError, OSError) as exc:
        return {
            "success": False,
            "message": str(exc),
            "error_code": "environmentMossToggleFailed",
            "error_details": str(exc),
        }


@router.post("/moss-acceleration/install")
async def install() -> dict:
    from tools import moss_acceleration

    return await install_jobs.start(moss_acceleration.install)
