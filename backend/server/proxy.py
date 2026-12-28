"""Same-origin TensorBoard gateway. The upstream owns the path prefix."""
from html import escape
import math
import os

from fastapi import APIRouter, Request
from starlette.background import BackgroundTask
from starlette.requests import ClientDisconnect
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response, StreamingResponse

from backend.constants import normalize_root_path
from backend.server.auth import get_route_path
from backend.tensorboard.service import PREFIX, service

router = APIRouter()

_HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "trailers", "transfer-encoding", "upgrade",
})


def _request_root_path(request: Request) -> str:
    return normalize_root_path(
        request.scope.get("root_path") or os.environ.get("ANIMA_ROOT_PATH", "")
    )


def _headers(headers):
    excluded = _HOP_BY_HOP | {
        token.strip().lower() for token in headers.get("connection", "").split(",")
    }
    return [(key.lower(), value) for key, value in headers.raw
            if key.decode("latin-1").lower() not in excluded]


_UNAVAILABLE_TEXT = {
    "zh-CN": {
        "starting": "TensorBoard 正在启动，请稍候…",
        "disabled": "TensorBoard 未启用",
        "failed": "TensorBoard 不可用",
        "retry": "重新检查",
        "timeout": "连接失败或超时，请重试",
    },
    "ja-JP": {
        "starting": "TensorBoard を起動しています。しばらくお待ちください…",
        "disabled": "TensorBoard は無効です",
        "failed": "TensorBoard を利用できません",
        "retry": "再確認",
        "timeout": "接続に失敗したかタイムアウトしました。再試行してください",
    },
    "en-US": {
        "starting": "TensorBoard is starting…",
        "disabled": "TensorBoard is disabled",
        "failed": "TensorBoard is unavailable",
        "retry": "Retry",
        "timeout": "Connection failed or timed out",
    },
}


def _preferred_locale(request: Request) -> str:
    header = request.headers.get("accept-language", "")
    candidates: list[tuple[float, int, str]] = []
    for index, raw in enumerate(header.split(",")):
        parts = [p.strip() for p in raw.split(";") if p.strip()]
        if not parts:
            continue
        tag = parts[0].lower().split("-", 1)[0]
        q = 1.0
        for param in parts[1:]:
            if param.lower().startswith("q="):
                try:
                    q = float(param[2:].strip())
                except ValueError:
                    q = 0.0
                break
        if not math.isfinite(q) or q <= 0:
            continue
        if tag == "zh":
            candidates.append((q, -index, "zh-CN"))
        elif tag == "ja":
            candidates.append((q, -index, "ja-JP"))
        elif tag == "en":
            candidates.append((q, -index, "en-US"))
    if not candidates:
        return "en-US"
    candidates.sort(reverse=True)
    return candidates[0][2]


def _unavailable(request, state, detail="", *, detail_key=""):
    locale = _preferred_locale(request)
    texts = _UNAVAILABLE_TEXT[locale]
    message = texts[state]
    resolved_detail = texts[detail_key] if detail_key else detail
    headers = {"Cache-Control": "no-store", "Vary": "Accept-Language"}
    req_path = get_route_path(request.scope) or request.url.path
    if req_path == PREFIX + "/":
        refresh = '<meta http-equiv="refresh" content="1">' if state == "starting" else ""
        return HTMLResponse(
            f'<!doctype html><html lang="{locale}"><meta charset="utf-8">' + refresh +
            '<title>TensorBoard</title><style>body{font:16px system-ui;padding:40px;'
            'background:#16181d;color:#e8e8e8}a{color:#8bcaff}p{line-height:1.6}</style>'
            '<h1>TensorBoard</h1><p>' + message + '</p><p>' + escape(resolved_detail) +
            f'</p><a href="./">{texts["retry"]}</a></html>',
            status_code=503, headers=headers,
        )
    return PlainTextResponse(message + "\n" + resolved_detail, status_code=503, headers=headers)


async def _forward(request: Request):
    state = service.status()
    if state == "starting":
        state = await service.wait_ready(timeout=1.5)
    if state != "ready":
        return _unavailable(request, state, service.error)
    client = service.client
    if client is None:
        return _unavailable(request, "failed", service.error)
    import httpx

    root = _request_root_path(request)
    rel_path = request.scope.get("path") or request.url.path
    # TensorBoard is started with --path_prefix={root}{PREFIX}; forward the
    # matching prefixed path when behind a subpath proxy.
    if root and rel_path != root and not rel_path.startswith(root + "/"):
        upstream_path = root + rel_path
    else:
        upstream_path = rel_path
    target = httpx.URL(path=upstream_path, query=request.url.query.encode("utf-8"))
    headers = [(k, v) for k, v in _headers(request.headers) if k.lower() != b"host"]
    upstream_request = client.build_request(
        request.method,
        target,
        headers=headers,
        content=request.stream() if request.method not in {"GET", "HEAD"} else None,
    )
    try:
        upstream = await client.send(upstream_request, stream=True)
    except ClientDisconnect:
        # 浏览器刷新、切页或 SSH 转发中断时，请求体可能在转发期间被取消。
        # 这是正常的客户端取消，不应打印成未处理的 ASGI 异常。
        return Response(status_code=499)
    except httpx.RequestError:
        return _unavailable(request, "failed", detail_key="timeout")
    response = StreamingResponse(
        upstream.aiter_raw(), status_code=upstream.status_code,
        background=BackgroundTask(upstream.aclose),
    )
    response.raw_headers = _headers(upstream.headers)
    # TB may produce absolute redirects. Keep browser navigation on the public origin
    # and preserve any subpath proxy prefix (root_path / ANIMA_ROOT_PATH).
    location = upstream.headers.get("location")
    if location:
        url = httpx.URL(location)
        internal = url.host == client.base_url.host and url.port == client.base_url.port
        if internal or (not url.host and location.startswith("/")):
            path = url.raw_path.decode("ascii")
            tb_prefix = root + PREFIX
            if url.path != tb_prefix and not url.path.startswith(tb_prefix + "/"):
                if url.path == PREFIX or url.path.startswith(PREFIX + "/"):
                    path = root + path
                else:
                    path = tb_prefix + path
            response.headers["location"] = path + ("#" + url.fragment if url.fragment else "")
    return response


async def _legacy_redirect(request: Request):
    path = request.path_params.get("path", "")
    query = "?" + request.url.query if request.url.query else ""
    root = _request_root_path(request)
    return RedirectResponse(root + PREFIX + "/" + path + query, status_code=307)


async def _tensorboard_status(request: Request):
    del request
    return JSONResponse(
        {
            "status": "success",
            "data": {
                "state": service.status(),
                "error": service.error or "",
            },
        },
        headers={"Cache-Control": "no-store"},
    )


router.add_route("/api/tensorboard/status", _tensorboard_status, ["GET"])
router.add_route(PREFIX + "/{path:path}", _forward, ["GET", "HEAD", "POST"])
router.add_route(PREFIX, _legacy_redirect, ["GET", "HEAD", "POST"])
# Existing bookmarks retain a single redirect, not a second proxy implementation.
router.add_route("/proxy/tensorboard/{path:path}", _legacy_redirect, ["GET", "HEAD", "POST"])
router.add_route("/proxy/tensorboard", _legacy_redirect, ["GET", "HEAD", "POST"])
