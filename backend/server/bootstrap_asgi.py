"""Two-stage ultra-fast ASGI shell and shared pure-Starlette static/cache primitives."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
import hashlib
import importlib
import mimetypes
import os
from pathlib import Path
import re

from starlette.datastructures import Headers, MutableHeaders, URL
from starlette.exceptions import HTTPException
from starlette.middleware.gzip import DEFAULT_EXCLUDED_CONTENT_TYPES, GZipMiddleware
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.constants import normalize_root_path, with_root_path
from backend.log import log
from backend.server.auth import BasicAuthMiddleware, get_route_path
from backend.startup_output import emit_fast_startup_banner
from backend.utils.asyncio_errors import windows_disconnect_handler

FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"
_INDEX_ASSET = re.compile(
    rb'<(?:script src|link rel="(?:stylesheet|preload)" href)="anima-ui/'
    rb'((?:css|js)/(?:[\w-]+/)*[\w.-]+\.(?:js|css))(?=")'
)
_ASSET_CACHE = "private, max-age=31536000, immutable"
_PUBLIC_CACHE_RE = re.compile(r"\bpublic\b", re.IGNORECASE)
_IMMUTABLE_PREVIEW_PATHS = {"/api/image-preview", "/api/monitor/preview-metadata"}
_REGULARIZATION_PREVIEW_RE = re.compile(r"^/api/regularization/(?:plans|runs)/[^/]+/preview/\d+$")
_DICTIONARY_ASSET_PREFIX = "/api/tageditor/dictionary/asset/"
GZIP_KWARGS = dict(
    minimum_size=1024, compresslevel=3,
    exclude_content_types=DEFAULT_EXCLUDED_CONTENT_TYPES + ("application/octet-stream", "image/jxl"),
)
DEV_CORS_KWARGS = dict(
    allow_origin_regex=r"^https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
_UNSET = object()
_mimetypes_ready = False


def ensure_web_mimetypes() -> None:
    """Register .js/.css MIME overrides lazily (avoids ~45 ms Windows registry scan at import)."""
    global _mimetypes_ready
    if not _mimetypes_ready:
        # Windows 注册表常把 .js 映射成 text/plain，导致浏览器拒执行模块脚本
        mimetypes.add_type(ext=".js", type="text/javascript")
        mimetypes.add_type(ext=".css", type="text/css")
        _mimetypes_ready = True


def _asset_query(content: bytes) -> bytes:
    return b"v=" + hashlib.sha256(content).hexdigest()[:24].encode("ascii")


def render_versioned_index(frontend_dir: Path) -> bytes:
    html = (frontend_dir / "index.html").read_bytes()

    def _version_asset(match: re.Match[bytes]) -> bytes:
        try:
            return match[0] + b"?" + _asset_query((frontend_dir / match[1].decode("ascii")).read_bytes())
        except OSError:
            return match[0]

    return _INDEX_ASSET.sub(_version_asset, html)


def anima_ui_redirect_url(scope: Scope) -> str:
    scope_root = normalize_root_path(scope.get("root_path"))
    target = f"{scope_root}/" if scope_root else (with_root_path("/") or "/")
    query = scope.get("query_string", b"").decode("latin-1")
    return f"{target}?{query}" if query else target


class UIStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope: Scope):
        ensure_web_mimetypes()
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


def apply_cache_policy(url: URL, headers: MutableHeaders, *, auth_enabled: bool = False) -> None:
    """按资源类型分级缓存策略（供启动壳与完整 FastAPI 共享）。"""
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
        headers["Cache-Control"] = (
            f"{visibility}, max-age=31536000, immutable"
            if (url.query and not path.endswith("/manifest.json")) else "no-cache, max-age=0"
        )
    elif path.startswith("/api/"):
        headers["Cache-Control"] = "no-cache, max-age=0"
    elif path.startswith("/anima-ui/") and path.endswith((".js", ".css")) and headers.get("cache-control") == _ASSET_CACHE:
        return
    elif path == "/anima-ui" or path.startswith("/anima-ui/") or headers.get("content-type", "").startswith("text/html"):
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
        self.app, self.auth_enabled = app, auth_enabled

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        url = URL(scope={**scope, "root_path": "", "path": get_route_path(scope)})

        async def send_with_cache_policy(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers, status = MutableHeaders(scope=message), message["status"]
                if status >= 500 or headers.get("cache-control") == "no-store":
                    headers["Cache-Control"] = "no-store"
                else:
                    apply_cache_policy(url, headers, auth_enabled=self.auth_enabled)
                    if status >= 400 and (
                        url.path.startswith(_DICTIONARY_ASSET_PREFIX) or _REGULARIZATION_PREVIEW_RE.match(url.path)
                    ):
                        headers["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, send_with_cache_policy)


def _is_fast_path(scope: Scope) -> bool:
    if scope["type"] != "http":
        return False
    method, path = scope.get("method", "GET").upper(), get_route_path(scope)
    if path == "/healthz":
        return method in {"GET", "HEAD"}
    if path in {"/", "/index.html", "/favicon.png", "/anima-ui", "/anima-ui/", "/anima-ui/index.html"}:
        return method == "GET"
    return path.startswith("/anima-ui/") and method in {"GET", "HEAD"}


class BootstrapASGI:
    """Serve fast static/healthz responses immediately while loading FastAPI in the background."""

    def __init__(self, *, auth_digest=_UNSET, frontend_dir: Path | None = None, app_loader=None) -> None:
        self._auth_digest = os.environ.get("ANIMA_AUTH_DIGEST") if auth_digest is _UNSET else auth_digest
        self._frontend_dir = frontend_dir or FRONTEND_DIR
        self._app_loader = app_loader or (lambda: importlib.import_module("backend.server.application"))
        self._ui_static = UIStaticFiles(directory=str(self._frontend_dir), html=False)
        self._full_app: ASGIApp | None = None
        self._full_lifespan = self._load_task = self._ready = None
        self._lifespan_active = self._shutting_down = self._load_failed = False

        shell: ASGIApp = CachePolicyMiddleware(
            GZipMiddleware(self._serve_shell, **GZIP_KWARGS), auth_enabled=self._auth_digest is not None
        )
        if self._auth_digest is not None:
            shell = BasicAuthMiddleware(shell, digest=self._auth_digest)
        if os.environ.get("ANIMA_DEV") == "1":
            from starlette.middleware.cors import CORSMiddleware

            shell = CORSMiddleware(shell, **DEV_CORS_KWARGS)
        self._shell_app = shell

    def _ready_event(self) -> asyncio.Event:
        if self._ready is None:
            self._ready = asyncio.Event()
        return self._ready

    async def _load_full_app(self) -> None:
        try:
            app_module = await asyncio.to_thread(self._app_loader)
            if self._shutting_down:
                return
            full_app = app_module.app
            if self._lifespan_active:
                cm = app_module._application_lifespan(full_app)
                await cm.__aenter__()
                self._full_lifespan = cm  # Always let lifespan.shutdown own uncancelled __aexit__.
                if self._shutting_down:
                    return
            self._full_app = full_app
        except BaseException as exc:
            if not isinstance(exc, asyncio.CancelledError):
                self._load_failed = True
                log.exception("Failed to load full FastAPI application / 加载完整应用失败")
        finally:
            self._ready_event().set()

    async def _serve_shell(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = get_route_path(scope) if scope["type"] == "http" else ""
        if self._load_failed:
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1011})
            elif path == "/healthz" and scope.get("method", "GET").upper() in {"GET", "HEAD"}:
                resp = (Response(status_code=503, media_type="application/json")
                        if scope.get("method", "GET").upper() == "HEAD"
                        else JSONResponse({"status": "error"}, status_code=503))
                await resp(scope, receive, send)
            else:
                await PlainTextResponse("Application failed to initialize / 应用初始化失败", status_code=500)(scope, receive, send)
            return

        if not _is_fast_path(scope):
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1011})
            else:
                await PlainTextResponse("Application failed to initialize / 应用初始化失败", status_code=500)(scope, receive, send)
            return

        if path == "/healthz":
            resp = (Response(status_code=200, media_type="application/json")
                    if scope.get("method", "GET").upper() == "HEAD" else JSONResponse({"status": "ok"}))
            await resp(scope, receive, send)
        elif path in {"/", "/index.html"}:
            await HTMLResponse(await asyncio.to_thread(render_versioned_index, self._frontend_dir))(scope, receive, send)
        elif path == "/favicon.png":
            await FileResponse(self._frontend_dir / "assets" / "favicon-64.png")(scope, receive, send)
        elif path in {"/anima-ui", "/anima-ui/", "/anima-ui/index.html"}:
            await RedirectResponse(url=anima_ui_redirect_url(scope), status_code=307)(scope, receive, send)
        else:
            try:
                await self._ui_static({**scope, "root_path": "", "path": path[len("/anima-ui"):]}, receive, send)
            except HTTPException as exc:
                await PlainTextResponse(str(exc.detail), status_code=exc.status_code)(scope, receive, send)

    async def _handle_lifespan(self, scope: Scope, receive: Receive, send: Send) -> None:
        stack = ExitStack()
        while True:
            msg_type = (await receive())["type"]
            if msg_type == "lifespan.startup":
                try:
                    stack.enter_context(windows_disconnect_handler())
                    self._lifespan_active = True
                    self._shutting_down = False
                    self._load_failed = False
                    self._ready = asyncio.Event()
                    emit_fast_startup_banner(auth_enabled=self._auth_digest is not None)
                    self._load_task = asyncio.create_task(self._load_full_app())
                except BaseException as exc:
                    stack.close()
                    await send({"type": "lifespan.startup.failed", "message": str(exc)})
                    raise
                await send({"type": "lifespan.startup.complete"})
            elif msg_type == "lifespan.shutdown":
                self._shutting_down = True
                try:
                    if self._load_task is not None and not self._load_task.done():
                        self._load_task.cancel()
                        try:
                            await self._load_task
                        except asyncio.CancelledError:
                            pass
                    if self._full_lifespan is not None:
                        cm, self._full_lifespan = self._full_lifespan, None
                        await cm.__aexit__(None, None, None)
                except BaseException as exc:
                    await send({"type": "lifespan.shutdown.failed", "message": str(exc)})
                    raise
                finally:
                    self._full_app = self._load_task = None
                    self._lifespan_active = False
                    self._ready_event().set()
                    stack.close()
                await send({"type": "lifespan.shutdown.complete"})
                return

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._handle_lifespan(scope, receive, send)
            return
        if (full_app := self._full_app) is not None:
            await full_app(scope, receive, send)
            return
        if _is_fast_path(scope) or self._load_failed:
            await self._shell_app(scope, receive, send)
            return
        if self._load_task is None and not self._shutting_down:
            self._load_task = asyncio.create_task(self._load_full_app())
        await self._ready_event().wait()
        await (self._full_app or self._shell_app)(scope, receive, send)


_app: BootstrapASGI | None = None


def __getattr__(name: str):
    global _app
    if name == "app":
        _app = _app or BootstrapASGI()
        return _app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
