import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.gzip import GZipMiddleware

from backend.server.api import router as api_router
from backend.server.auth import BasicAuthMiddleware, WS_TOKEN_TTL, issue_ws_token
from backend.server.bootstrap_asgi import (
    CachePolicyMiddleware,
    DEV_CORS_KWARGS,
    FRONTEND_DIR,
    GZIP_KWARGS,
    UIStaticFiles,
    anima_ui_redirect_url,
    apply_cache_policy,
    ensure_web_mimetypes,
    render_versioned_index,
)
from backend.server.routes.training import router as training_router
from backend.tensorboard.service import service as tensorboard
from backend.server.proxy import router as proxy_router
from backend.monitor.routes import router as monitor_router
from backend.tageditor import router as tageditor_router
from backend.utils.asyncio_errors import windows_disconnect_handler
from backend.monitor.monitor import task_monitor
from backend.server.routes.realtime import router as realtime_router
from backend.startup_output import access_notice as _access_notice, emit_fast_startup_banner, is_banner_shown


class SPAStaticFiles(StaticFiles):
    """SPA 静态托管：路径不存在时回退版本化 index.html，交给前端路由处理。"""

    async def get_response(self, path: str, scope):
        ensure_web_mimetypes()
        try:
            return await super().get_response(path, scope)
        except HTTPException as ex:
            if ex.status_code == 404 and self.directory is not None:
                try:
                    content = await asyncio.to_thread(render_versioned_index, Path(self.directory))
                except FileNotFoundError:
                    raise ex
                if scope.get("method", "GET").upper() == "HEAD":
                    return Response(
                        b"",
                        media_type="text/html; charset=utf-8",
                        headers={"Content-Length": str(len(content))},
                    )
                return HTMLResponse(content)
            raise


async def report_runtime_banner() -> None:
    if is_banner_shown():
        return
    emit_fast_startup_banner(
        auth_enabled=auth_digest is not None,
        tensorboard_state=tensorboard.status(),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    with windows_disconnect_handler():
        async with _application_lifespan(app):
            yield


@asynccontextmanager
async def _application_lifespan(app: FastAPI):
    from backend.server.ui_state import sync_download_source, sync_update_check_interval
    try:
        await asyncio.to_thread(sync_download_source)
        await asyncio.to_thread(sync_update_check_interval)
    except Exception as exc:
        from backend.log import log
        log.warning("Failed to hydrate UI state settings / 从界面配置同步设置失败: %s", exc)
    from backend.regularization.service import recover
    await asyncio.to_thread(recover)

    from backend.core.updater import update_scheduler
    from backend.server.startup_warmup import warmup_manager
    warmup_manager.start(
        enable_tensorboard=os.environ.get("ANIMA_DISABLE_TENSORBOARD") != "1",
        tensorboard_port=int(os.environ.get("ANIMA_TENSORBOARD_PORT", "0")),
    )
    update_scheduler.start()
    try:
        await task_monitor.start()
        from backend.regularization import service as regularization
        from backend.core.realtime import realtime_tasks
        for run in await asyncio.to_thread(regularization.runs):
            if run["status"] in {"created", "running", "stopping"}:
                task_id = run["task_id"]
                await realtime_tasks.register(
                    task_id, "regularization",
                    lambda task_id=task_id: regularization.task_snapshot(task_id),
                )
        await report_runtime_banner()
        yield
    finally:
        try:
            await update_scheduler.stop()
        finally:
            try:
                await task_monitor.stop()
            finally:
                try:
                    await warmup_manager.stop()
                finally:
                    from backend.server.routes.system import shutdown_picker_executor

                    shutdown_picker_executor()


app = FastAPI(lifespan=lifespan)
app.include_router(proxy_router)
app.include_router(realtime_router)

# 压缩文本型响应（静态 JS/CSS、字段注册表 JSON 等）；解压后字节不变
app.add_middleware(GZipMiddleware, **GZIP_KWARGS)

auth_digest = os.environ.get("ANIMA_AUTH_DIGEST")
app.add_middleware(CachePolicyMiddleware, auth_enabled=auth_digest is not None)

if auth_digest is not None:
    app.add_middleware(BasicAuthMiddleware, digest=auth_digest)

# 最后注册，使开发模式的 CORS 先处理浏览器预检，实际请求继续经过认证。
if os.environ.get("ANIMA_DEV") == "1":
    app.add_middleware(CORSMiddleware, **DEV_CORS_KWARGS)


@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


@app.post("/api/auth/ws-token")
async def create_ws_token():
    if auth_digest is None:
        return JSONResponse(
            {"token": "", "auth_enabled": False, "expires_in": 0},
            headers={"Cache-Control": "no-store"},
        )
    return JSONResponse(
        {
            "token": issue_ws_token(auth_digest, ttl=WS_TOKEN_TTL),
            "auth_enabled": True,
            "expires_in": WS_TOKEN_TTL,
        },
        headers={"Cache-Control": "no-store"},
    )


app.include_router(api_router, prefix="/api")
app.include_router(training_router, prefix="/api")
app.include_router(monitor_router, prefix="/api")
app.include_router(tageditor_router, prefix="/api")


@app.get("/anima-ui")
@app.get("/anima-ui/")
@app.get("/anima-ui/index.html")
async def redirect_anima_ui_entry(request: Request):
    return RedirectResponse(url=anima_ui_redirect_url(request.scope), status_code=307)


# Anima UI（SPA 前端）：静态资源 + 回退（锚定到仓库根目录而非当前工作目录）
app.mount("/anima-ui", UIStaticFiles(directory=str(FRONTEND_DIR), html=False), name="anima-ui")


@app.get("/")
@app.get("/index.html")
def serve_index():
    return HTMLResponse(render_versioned_index(FRONTEND_DIR))


async def serve_favicon():
    return FileResponse(FRONTEND_DIR / "assets" / "favicon-64.png")


app.add_api_route("/favicon.png", serve_favicon, methods=["GET"], response_class=FileResponse)
app.mount("/", SPAStaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")
