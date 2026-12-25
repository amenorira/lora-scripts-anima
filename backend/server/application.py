import asyncio
import hashlib
import ipaddress
import mimetypes
import os
from pathlib import Path
import re
import sys
from contextlib import asynccontextmanager

import fastapi.middleware.cors as fastapi_cors
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import Headers, MutableHeaders, URL
from starlette.exceptions import HTTPException
from starlette.middleware.gzip import DEFAULT_EXCLUDED_CONTENT_TYPES, GZipMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.server.api import router as api_router
from backend.server.auth import BasicAuthMiddleware, WS_TOKEN_TTL, get_route_path, issue_ws_token
from backend.server.routes.training import router as training_router
from backend.tensorboard.service import PREFIX, service as tensorboard
from backend.server.proxy import router as proxy_router
from backend.monitor.routes import router as monitor_router
from backend.tageditor import router as tageditor_router
from backend.utils.devices import check_torch_gpu
from backend.utils.asyncio_errors import windows_disconnect_handler
from backend.monitor.monitor import task_monitor
from backend.monitor.history import scan_history
from backend.server.routes.realtime import router as realtime_router
from backend.training.shape_preview import warm_up as warm_shape_preview
from backend.constants import LOGS_DIR, get_root_path, normalize_root_path, with_root_path
from backend.startup_output import show_environment, show_ready, show_step

# Windows 注册表常把 .js 映射成 text/plain，导致浏览器拒执行模块脚本
mimetypes.add_type(ext=".js", type="text/javascript")
mimetypes.add_type(ext=".css", type="text/css")

FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"
_PUBLIC_CACHE_RE = re.compile(r"\bpublic\b", re.IGNORECASE)
_INDEX_ASSET = re.compile(
    rb'<(?:script src|link rel="(?:stylesheet|preload)" href)="anima-ui/'
    rb'((?:css|js)/(?:[\w-]+/)*[\w.-]+\.(?:js|css))(?=")'
)
_ASSET_CACHE = "private, max-age=31536000, immutable"


def _asset_query(content: bytes) -> bytes:
    return b"v=" + hashlib.sha256(content).hexdigest()[:24].encode("ascii")


def _version_asset(match: re.Match[bytes]) -> bytes:
    path = FRONTEND_DIR / match[1].decode("ascii")
    try:
        return match[0] + b"?" + _asset_query(path.read_bytes())
    except OSError:
        return match[0]


class UIStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope: Scope):
        response = await super().get_response(path, scope)
        query = scope.get("query_string", b"")
        if not (scope["method"] == "GET" and isinstance(response, FileResponse) and path.endswith((".css", ".js"))
                and query.startswith(b"v=") and "range" not in Headers(scope=scope)):
            return response
        # Hash the actual response bytes. During an update the URL may refer to an older version.
        content = await asyncio.to_thread(Path(response.path).read_bytes)
        if query == _asset_query(content):
            response.headers["Cache-Control"] = _ASSET_CACHE
        response.headers["Content-Length"] = str(len(content))
        return Response(content, headers=response.headers)


class SPAStaticFiles(StaticFiles):
    """SPA 静态托管：路径不存在时回退 index.html，交给前端路由处理。"""

    async def get_response(self, path: str, scope):
        try:
            return await super().get_response(path, scope)
        except HTTPException as ex:
            if ex.status_code == 404:
                index_response = await super().get_response("index.html", scope)
                return index_response
            raise


def _access_notice(host: str, authenticated: bool) -> str | None:
    if authenticated:
        return ("Authentication enabled. Sign in with the configured username and password. / "
                "已启用认证。请使用启动时设置的用户名和密码登录。")
    if host.lower().rstrip(".") == "localhost":
        return None
    try:
        if ipaddress.ip_address(host).is_loopback:
            return None
    except ValueError:
        pass  # A hostname may also be reachable from other machines.
    return ("Authentication off. Anyone who can reach this port can control the trainer. / "
            "未启用认证。能连接此端口的设备均可操作训练面板。")


async def report_runtime_banner() -> None:
    runtime = await asyncio.to_thread(check_torch_gpu) or {}

    host = os.environ.get("ANIMA_HOST", "127.0.0.1")
    port = os.environ.get("ANIMA_PORT", "12333")
    root_path = get_root_path()
    browser_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    url = f"http://{browser_host}:{port}{root_path}/"

    software = [
        f"App {os.environ.get('ANIMA_VERSION', 'unknown')}",
        f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    ]
    if runtime.get("torch_version"):
        software.append(f"Torch {runtime['torch_version']}")
    compute = [runtime.get("backend", "unknown")]
    gpus = runtime.get("gpus", [])
    if gpus:
        first_gpu = gpus[0]
        gpu_text = f"{first_gpu['name']} {first_gpu['memory_gb']} GB"
        if len(gpus) > 1:
            gpu_text += f" +{len(gpus) - 1}"
        compute.append(gpu_text)
    environment = [
        ("Software / 软件", "  |  ".join(software)),
        ("Compute / 计算", "  |  ".join(compute)),
    ]
    free_disk = os.environ.get("ANIMA_FREE_DISK_GB")
    if free_disk:
        environment.append(("Storage / 存储", f"{free_disk} GB free / 可用"))
    if host in {"0.0.0.0", "::"}:
        environment.append(("Network / 网络", f"LAN access enabled on port {port} / 已开放局域网访问"))
    show_environment(environment)

    if tensorboard.status() == "starting":
        show_step("Starting TensorBoard / 正在启动 TensorBoard")
        await tensorboard.wait_started()
    state = tensorboard.status()
    tensorboard_url = url.rstrip("/") + PREFIX + "/" if state != "disabled" else None
    show_ready(
        url,
        tensorboard_url=tensorboard_url,
        tensorboard_state=state,
        access_notice=_access_notice(host, auth_digest is not None),
        log_path=LOGS_DIR / "anima.log",
    )


async def warm_startup_caches() -> None:
    """Optional disk scans and training imports run after the ready banner."""
    from backend.log import log
    from tools.network_mirror import warm_up_hf_endpoint
    results = await asyncio.gather(
        asyncio.to_thread(scan_history, refresh=True),
        asyncio.to_thread(warm_up_hf_endpoint),
        return_exceptions=True,
    )
    for name, result in zip(("history", "hf endpoint"), results):
        if isinstance(result, Exception):
            log.warning("Startup cache warm-up failed / 启动缓存预热失败 (%s): %s", name, result)


@asynccontextmanager
async def lifespan(app: FastAPI):
    with windows_disconnect_handler():
        async with _application_lifespan(app):
            yield


@asynccontextmanager
async def _application_lifespan(app: FastAPI):
    cache_task = None
    shape_cache_task = None
    from backend.server.ui_state import sync_download_source
    try:
        await asyncio.to_thread(sync_download_source)
    except Exception as exc:
        from backend.log import log
        log.warning("Failed to hydrate download source from UI state / 从界面配置同步下载源失败: %s", exc)
    from backend.regularization.service import recover
    await asyncio.to_thread(recover)
    tensorboard.start(
        enabled=os.environ.get("ANIMA_DISABLE_TENSORBOARD") != "1",
        port=int(os.environ.get("ANIMA_TENSORBOARD_PORT", "0")),
    )
    try:
        await task_monitor.start()
        from backend.regularization import service as regularization
        from backend.core.realtime import realtime_tasks
        for run in await asyncio.to_thread(regularization.runs):
            if run["status"] in {"created", "running", "stopping"}:
                task_id = run["task_id"]
                await realtime_tasks.register(task_id, "regularization", lambda task_id=task_id: regularization.task_snapshot(task_id))
        shape_cache_task = asyncio.create_task(warm_shape_preview())
        await report_runtime_banner()
        cache_task = asyncio.create_task(warm_startup_caches())
        yield
    finally:
        from backend.log import log
        if shape_cache_task is not None and not shape_cache_task.done():
            shape_cache_task.cancel()
        try:
            await task_monitor.stop()
        finally:
            try:
                await tensorboard.stop()
            finally:
                try:
                    if cache_task is not None:
                        try:
                            if not cache_task.done():
                                try:
                                    await asyncio.wait_for(asyncio.shield(cache_task), timeout=0.5)
                                except asyncio.TimeoutError:
                                    cache_task.cancel()
                                    await cache_task
                            else:
                                await cache_task
                        except asyncio.CancelledError:
                            pass
                        except Exception as exc:
                            log.debug("Startup cache warm-up error during shutdown: %s", exc)
                finally:
                    try:
                        if shape_cache_task is not None:
                            try:
                                await shape_cache_task
                            except asyncio.CancelledError:
                                pass
                            except Exception as exc:
                                log.debug("Shape preview warm-up error during shutdown: %s", exc)
                    finally:
                        from backend.training.shape_preview import close_preview_pool
                        close_preview_pool()


app = FastAPI(lifespan=lifespan)
app.include_router(proxy_router)
app.include_router(realtime_router)

# 压缩文本型响应（静态 JS/CSS、字段注册表 JSON 等）；解压后字节不变
app.add_middleware(
    GZipMiddleware, minimum_size=1024, compresslevel=3,
    exclude_content_types=DEFAULT_EXCLUDED_CONTENT_TYPES + ("application/octet-stream", "image/jxl"),
)

_IMMUTABLE_PREVIEW_PATHS = {"/api/image-preview", "/api/monitor/preview-metadata"}
_REGULARIZATION_PREVIEW_RE = re.compile(r"^/api/regularization/(?:plans|runs)/[^/]+/preview/\d+$")

# 下载安装的词典内容文件带内容哈希，可长期缓存；manifest 仍需校验。
_DICTIONARY_ASSET_PREFIX = "/api/tageditor/dictionary/asset/"


def apply_cache_policy(url: URL, headers: MutableHeaders, *, auth_enabled: bool = False) -> None:
    """按资源类型分级缓存策略：

    - 生成类预览保留自身的缓存头和 ETag（启用认证时降级 public 为 private）
    - 健康检查与认证令牌响应一律禁止缓存（no-store）
    - 带内容哈希的词典内容文件长期缓存；manifest 保持 revalidate
    - /api/ 一律 revalidate（no-cache），稳定注册表靠各自 ETag 应答 304
    - 入口与普通前端资源每次重新校验，只有内容哈希匹配的脚本和样式可长期缓存
    - 图片/字体/图标短缓存；未版本化的 JS/CSS 不缓存
    - 启用认证时所有原本为 public 的静态资源缓存头降级为 private，防止共享代理缓存受保护内容
    """
    path = url.path
    if path in {"/healthz", "/api/auth/ws-token", "/api/ui-state"}:
        headers["Cache-Control"] = "no-store"
        return
    if path in _IMMUTABLE_PREVIEW_PATHS or _REGULARIZATION_PREVIEW_RE.match(path):
        if auth_enabled and "cache-control" in headers:
            headers["Cache-Control"] = _PUBLIC_CACHE_RE.sub("private", headers["Cache-Control"])
        return
    visibility = "private" if auth_enabled else "public"
    if path.startswith(_DICTIONARY_ASSET_PREFIX):
        if url.query and not path.endswith("/manifest.json"):
            headers["Cache-Control"] = f"{visibility}, max-age=31536000, immutable"
        else:
            headers["Cache-Control"] = "no-cache, max-age=0"
    elif path.startswith("/api/"):
        headers["Cache-Control"] = "no-cache, max-age=0"
    elif path.startswith("/anima-ui/") and path.endswith((".js", ".css")) and headers.get("cache-control") == _ASSET_CACHE:
        return
    elif path.startswith("/anima-ui/") or headers.get("content-type", "").startswith("text/html"):
        headers["Cache-Control"] = "no-cache, max-age=0"
    elif path.endswith((".png", ".ico", ".svg", ".woff2")):
        headers["Cache-Control"] = f"{visibility}, max-age=3600"
    elif path.endswith((".js", ".css")):
        headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    elif auth_enabled and "cache-control" in headers:
        headers["Cache-Control"] = _PUBLIC_CACHE_RE.sub("private", headers["Cache-Control"])


class CachePolicyMiddleware:
    """直接修改响应头，避免 BaseHTTPMiddleware 将正常断连报为无响应异常。"""

    def __init__(self, app: ASGIApp, *, auth_enabled: bool = False) -> None:
        self.app = app
        self.auth_enabled = auth_enabled

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Strip root_path so route-based cache rules work identically behind subpath proxies.
        app_scope = {**scope, "root_path": "", "path": get_route_path(scope)}
        url = URL(scope=app_scope)

        async def send_with_cache_policy(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                apply_cache_policy(url, headers, auth_enabled=self.auth_enabled)
                if message["status"] >= 400 and (
                    url.path.startswith(_DICTIONARY_ASSET_PREFIX)
                    or _REGULARIZATION_PREVIEW_RE.match(url.path)
                ):
                    headers["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, send_with_cache_policy)


auth_digest = os.environ.get("ANIMA_AUTH_DIGEST")
app.add_middleware(CachePolicyMiddleware, auth_enabled=auth_digest is not None)

if auth_digest is not None:
    app.add_middleware(BasicAuthMiddleware, digest=auth_digest)

# 最后注册，使开发模式的 CORS 先处理浏览器预检，实际请求继续经过认证。
if os.environ.get("ANIMA_DEV") == "1":
    app.add_middleware(
        fastapi_cors.CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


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
    scope_root = normalize_root_path(request.scope.get("root_path"))
    target = f"{scope_root}/" if scope_root else (with_root_path("/") or "/")
    if request.url.query:
        target = f"{target}?{request.url.query}"
    return RedirectResponse(url=target, status_code=307)


# Anima UI（SPA 前端）：静态资源 + 回退（锚定到仓库根目录而非当前工作目录）
app.mount("/anima-ui", UIStaticFiles(directory=str(FRONTEND_DIR), html=False), name="anima-ui")


@app.get("/")
@app.get("/index.html")
def serve_index():
    html = (FRONTEND_DIR / "index.html").read_bytes()
    return HTMLResponse(_INDEX_ASSET.sub(_version_asset, html))


async def serve_favicon():
    return FileResponse(FRONTEND_DIR / "assets" / "favicon-64.png")


app.add_api_route("/favicon.png", serve_favicon, methods=["GET"], response_class=FileResponse)


app.mount("/", SPAStaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")
