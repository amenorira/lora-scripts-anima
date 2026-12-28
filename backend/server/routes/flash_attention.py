"""FlashAttention installation and status endpoints."""
import asyncio

from fastapi import APIRouter

from backend.core.install_jobs import InstallJobs
from backend.utils.import_cache import invalidate_import_caches

router = APIRouter()
install_jobs = InstallJobs("flash-attn")


def _fa_env() -> dict:
    from backend.utils.accelerator import get_accelerator_capabilities
    from tools import flash_attention

    return flash_attention.environment_from_capabilities(get_accelerator_capabilities())


@router.get("/flash-attn/status")
async def status() -> dict:
    from tools import flash_attention

    def _run():
        invalidate_import_caches()
        return flash_attention.current_status(env=_fa_env())

    return await asyncio.to_thread(_run)


@router.post("/flash-attn/install")
async def install() -> dict:
    from tools import flash_attention

    return await install_jobs.start(lambda emit: flash_attention.install(emit, env=_fa_env()))
