from base64 import b64encode
from contextlib import closing, redirect_stderr
import hashlib
from io import StringIO
import os
from pathlib import Path
import re
import runpy
import tempfile
import unittest
from unittest.mock import DEFAULT, patch

from fastapi.testclient import TestClient
import httpx
from starlette.datastructures import MutableHeaders, URL
from starlette.websockets import WebSocketDisconnect

from backend import gui
from backend.server import application, auth, proxy


def _make_digest(credential: str = "user:secret") -> str:
    return hashlib.sha256(credential.encode("utf-8")).hexdigest()


def _basic_headers(credential: str = "user:secret") -> dict[str, str]:
    return {"Authorization": "Basic " + b64encode(credential.encode("utf-8")).decode("ascii")}


class AuthHealthzAndWsTokenTests(unittest.TestCase):
    def test_ws_token_issue_verify_expiry_and_tamper(self):
        digest = _make_digest("admin:pass123")
        other_digest = _make_digest("admin:other")

        token = auth.issue_ws_token(digest, ttl=300)
        self.assertTrue(auth.verify_ws_token(token, digest))
        self.assertFalse(auth.verify_ws_token(token, other_digest))

        exp, nonce, sig = token.split(".")
        # Tamper signature
        bad_sig = ("0" if sig[0] != "0" else "1") + sig[1:]
        self.assertFalse(auth.verify_ws_token(f"{exp}.{nonce}.{bad_sig}", digest))
        # Tamper expiry
        self.assertFalse(auth.verify_ws_token(f"{int(exp) + 10}.{nonce}.{sig}", digest))
        # Malformed tokens
        for bad in ("", "not-a-token", "a.b", "abc.def.ghi", "123..sig"):
            self.assertFalse(auth.verify_ws_token(bad, digest), bad)

        # Expired token
        expired = auth.issue_ws_token(digest, ttl=0)
        self.assertFalse(auth.verify_ws_token(expired, digest))
        with patch.object(auth.time, "time", return_value=int(exp) + 1):
            self.assertFalse(auth.verify_ws_token(token, digest))

    def test_healthz_unauthenticated_and_ws_token_flow_when_auth_enabled(self):
        credential = "训练员:páss:word"
        digest = _make_digest(credential)
        headers = {"Authorization": "basic " + b64encode(credential.encode("utf-8")).decode("ascii")}
        wrong = _basic_headers("user:wrong")
        with patch.dict(os.environ, ANIMA_AUTH_DIGEST=digest):
            app = runpy.run_path(application.__file__)["app"]

        with closing(TestClient(app)) as client:
            for path in ("/", "/anima-ui/index.html", "/api/docs", "/tensorboard/", "/api/health"):
                resp = client.get(path)
                self.assertEqual(resp.status_code, 401, path)
                self.assertIn('charset="UTF-8"', resp.headers["WWW-Authenticate"])
            self.assertEqual(client.post("/api/auth/ws-token").status_code, 401)
            self.assertEqual(client.get("/", headers=wrong).status_code, 401)

            hz = client.get("/healthz")
            self.assertEqual((hz.status_code, hz.json(), hz.headers.get("cache-control")), (200, {"status": "ok"}, "no-store"))

            self.assertEqual(client.get("/", headers=headers).status_code, 200)
            self.assertEqual(client.get("/api/health", headers=headers).json()["status"], "ok")
            token_resp = client.post("/api/auth/ws-token", headers=headers)
            self.assertEqual((token_resp.status_code, token_resp.headers.get("cache-control")), (200, "no-store"))
            payload = token_resp.json()
            self.assertEqual((payload["auth_enabled"], payload["expires_in"]), (True, auth.WS_TOKEN_TTL))
            token = payload["token"]
            self.assertTrue(auth.verify_ws_token(token, digest))

            for ws_target, ws_hdrs in (("/ws/realtime", headers), (f"/ws/realtime?token={token}", {})):
                with client.websocket_connect(ws_target, headers=ws_hdrs) as ws:
                    ws.send_json({"op": "hello"})
                    self.assertEqual(ws.receive_json()["op"], "ready")

            expired_token = auth.issue_ws_token(digest, ttl=-1)
            for ws_target, ws_hdrs in (
                ("/ws/realtime", {}), ("/ws/realtime", wrong),
                ("/ws/realtime?token=tampered.token.value", {}), (f"/ws/realtime?token={expired_token}", {}),
            ):
                with self.assertRaises(WebSocketDisconnect) as closed:
                    with client.websocket_connect(ws_target, headers=ws_hdrs):
                        self.fail("Unauthorized WS should be rejected")
                self.assertEqual(closed.exception.code, 1008)

    def test_basic_auth_middleware_matches_healthz_and_ws_token_with_subpath_root_path(self):
        import asyncio

        digest = _make_digest("user:secret")
        token = auth.issue_ws_token(digest, ttl=300)
        called_scopes = []

        async def downstream(scope, receive, send):
            called_scopes.append(scope)
            if scope["type"] == "http":
                await send({"type": "http.response.start", "status": 200, "headers": []})
                await send({"type": "http.response.body", "body": b"ok"})
            else:
                await send({"type": "websocket.accept"})

        middleware = auth.BasicAuthMiddleware(downstream, digest)

        async def run_scope(scope):
            messages = []

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(msg):
                messages.append(msg)

            await middleware(scope, receive, send)
            return messages

        # 1. /proxy/12333/healthz with root_path="/proxy/12333" is allowed unauthenticated
        hz_msgs = asyncio.run(run_scope({
            "type": "http",
            "method": "GET",
            "root_path": "/proxy/12333",
            "path": "/proxy/12333/healthz",
            "headers": [],
            "query_string": b"",
        }))
        self.assertEqual(hz_msgs[0]["status"], 200)

        # 2. Prefix collision /proxy/123339/healthz MUST NOT match /healthz
        bad_prefix_msgs = asyncio.run(run_scope({
            "type": "http",
            "method": "GET",
            "root_path": "/proxy/12333",
            "path": "/proxy/123339/healthz",
            "headers": [],
            "query_string": b"",
        }))
        self.assertEqual(bad_prefix_msgs[0]["status"], 401)

        # 3. /proxy/12333/ws/realtime with root_path="/proxy/12333" and valid ?token= (incl. percent-encoded key) is authorized
        for qs in (f"token={token}&foo=1", f"%74oken={token}&foo=1"):
            ws_msgs = asyncio.run(run_scope({
                "type": "websocket",
                "root_path": "/proxy/12333",
                "path": "/proxy/12333/ws/realtime",
                "headers": [],
                "query_string": qs.encode("ascii"),
            }))
            self.assertEqual(ws_msgs[0]["type"], "websocket.accept")
            self.assertEqual(called_scopes[-1]["query_string"], b"foo=1")

        # 4. /proxy/12333/ws/realtime without valid token closes with 1008
        ws_denied = asyncio.run(run_scope({
            "type": "websocket",
            "root_path": "/proxy/12333",
            "path": "/proxy/12333/ws/realtime",
            "headers": [],
            "query_string": b"token=invalid.token.sig",
        }))
        self.assertEqual(ws_denied[0], {"type": "websocket.close", "code": 1008})

    def test_listen_without_auth_allows_normal_access_and_ws_token_endpoint(self):
        with patch.dict(os.environ, ANIMA_HOST="0.0.0.0", clear=False):
            os.environ.pop("ANIMA_AUTH_DIGEST", None)
            app = runpy.run_path(application.__file__)["app"]

        with closing(TestClient(app)) as client:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/api/health").json()["status"], "ok")
            self.assertEqual((client.get("/healthz").status_code, client.get("/healthz").json()), (200, {"status": "ok"}))
            resp = client.post("/api/auth/ws-token")
            self.assertEqual((resp.status_code, resp.headers.get("cache-control"), resp.json()),
                             (200, "no-store", {"token": "", "auth_enabled": False, "expires_in": 0}))
            with client.websocket_connect("/ws/realtime") as socket:
                socket.send_json({"op": "hello"})
                self.assertEqual(socket.receive_json()["op"], "ready")

    def test_dev_auth_allows_cors_preflight_and_checks_api_credentials(self):
        args = gui.build_parser().parse_args(["--dev", "--auth", "user:secret"])
        origin, path = "http://localhost:3000", "/api/health"
        with patch.dict(os.environ, ANIMA_DEV="1", ANIMA_AUTH_DIGEST=args.auth_digest):
            app = runpy.run_path(application.__file__)["app"]
        with closing(TestClient(app)) as client:
            pf_hdrs = {"Access-Control-Request-Method": "GET", "Access-Control-Request-Headers": "Authorization"}
            preflight = client.options(path, headers={"Origin": origin, **pf_hdrs})
            self.assertEqual((preflight.status_code, preflight.headers["access-control-allow-origin"]), (200, origin))
            self.assertIn("authorization", preflight.headers["access-control-allow-headers"].lower())

            self.assertEqual(client.options(path, headers={"Origin": origin}).status_code, 401)
            denied = client.get(path, headers={"Origin": origin})
            self.assertEqual((denied.status_code, denied.headers["access-control-allow-origin"]), (401, origin))
            allowed = client.get(path, headers={"Origin": origin}, auth=("user", "secret"))
            self.assertEqual((allowed.status_code, allowed.headers["access-control-allow-origin"], allowed.headers["access-control-allow-credentials"]), (200, origin, "true"))

            evil = {"Origin": "https://evil.example"}
            self.assertNotIn("access-control-allow-origin", client.options(path, headers={**evil, **pf_hdrs}).headers)
            self.assertNotIn("access-control-allow-origin", client.get(path, headers=evil, auth=("user", "secret")).headers)


class CachePolicyAndStaticRootTests(unittest.TestCase):
    def test_only_content_matched_scripts_and_styles_are_cached_across_updates(self):
        from fastapi import FastAPI

        with tempfile.TemporaryDirectory() as directory, patch.object(application, "FRONTEND_DIR", Path(directory)):
            root = Path(directory)
            (root / "js").mkdir()
            (root / "css").mkdir()
            script = root / "js" / "app.js"
            script.write_bytes(b"one")
            (root / "css" / "app.css").write_bytes(b"body{}")
            html = b'<link rel="stylesheet" href="anima-ui/css/app.css"><script src="anima-ui/js/app.js" defer></script>'
            (root / "index.html").write_bytes(html)
            app = FastAPI()
            app.add_middleware(application.CachePolicyMiddleware, auth_enabled=True)
            app.get("/")(application.serve_index)
            app.mount("/anima-ui", application.UIStaticFiles(directory=directory))
            with closing(TestClient(app, root_path="/proxy", base_url="http://testserver/proxy/")) as client:
                entry = client.get("./")
                self.assertIn("no-cache", entry.headers["cache-control"])
                self.assertEqual(re.sub(rb"\?v=[a-f0-9]+", b"", entry.content), html)
                css_url, js_url = re.findall(r'"(anima-ui/.+?\?v=[a-f0-9]+)"', entry.text)
                for url in (css_url, js_url):
                    response = client.get(url)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.headers["cache-control"], "private, max-age=31536000, immutable")
                self.assertEqual(client.get(js_url, headers={"Range": "bytes=0-1"}).content, b"on")
                before = script.stat()
                script.write_bytes(b"two")
                os.utime(script, ns=(before.st_atime_ns, before.st_mtime_ns))
                updated = client.get("./").text
                self.assertIn(css_url, updated)
                self.assertNotIn(js_url, updated)
                for url in (js_url, "anima-ui/js/app.js", "anima-ui/js/app.js?v=other"):
                    response = client.get(url)
                    self.assertEqual(response.content, b"two")
                    self.assertIn("no-cache", response.headers["cache-control"])

    def test_spa_fallback_returns_versioned_index_html(self):
        from fastapi import FastAPI

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "js").mkdir()
            (root / "js" / "app.js").write_bytes(b"console.log('ok');")
            html = b'<script src="anima-ui/js/app.js"></script><script src="anima-ui/js/missing.js"></script>'
            index_file = root / "index.html"
            index_file.write_bytes(html)
            app = FastAPI()
            app.add_middleware(application.CachePolicyMiddleware, auth_enabled=False)
            app.mount("/", application.SPAStaticFiles(directory=directory, html=True))
            expected = application.render_versioned_index(root)
            with closing(TestClient(app)) as client:
                fallback = client.get("/some-spa-route")
                self.assertEqual(fallback.status_code, 200)
                self.assertIn("no-cache", fallback.headers["cache-control"])
                self.assertEqual(fallback.content, expected)
                self.assertRegex(fallback.text, r'anima-ui/js/app\.js\?v=[a-f0-9]{24}')
                self.assertIn('anima-ui/js/missing.js"', fallback.text)

                head = client.head("/some-spa-route")
                self.assertEqual(head.status_code, 200)
                self.assertEqual(head.content, b"")
                self.assertIn("text/html", head.headers["content-type"])
                self.assertEqual(head.headers["content-length"], str(len(expected)))
                self.assertIn("no-cache", head.headers["cache-control"])

                self.assertEqual(client.post("/some-spa-route").status_code, 405)

                for path in ("/js/", "/missing.png", "/missing.js"):
                    resp = client.get(path)
                    self.assertEqual(resp.status_code, 200)
                    self.assertIn("no-cache", resp.headers["cache-control"])
                    self.assertEqual(resp.content, expected)

                index_file.unlink()
                self.assertEqual(client.get("/some-spa-route").status_code, 404)

    def test_gzip_keeps_binary_downloads_intact_and_compresses_text(self):
        from fastapi import FastAPI, Response

        middleware = next(m for m in application.app.user_middleware if m.cls is application.GZipMiddleware)
        probe = FastAPI(middleware=[middleware])

        @probe.get("/")
        def data(media: str):
            return Response(b"x" * 4096, media_type=media)

        with closing(TestClient(probe)) as client:
            for media in ("application/octet-stream", "image/jxl", "image/jpeg", "application/zip", "application/json"):
                with self.subTest(media=media):
                    response = client.get("/", params={"media": media}, headers={"Accept-Encoding": "gzip"})
                    self.assertEqual(response.content, b"x" * 4096)
                    if media == "application/json":
                        self.assertEqual(response.headers["content-encoding"], "gzip")
                    else:
                        self.assertNotIn("content-encoding", response.headers)
                        self.assertEqual(response.headers["content-length"], "4096")

    def test_static_cache_control_downgrades_public_to_private_when_auth_enabled(self):
        # Auth disabled: favicon uses public cache
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ANIMA_AUTH_DIGEST", None)
            app_public = runpy.run_path(application.__file__)["app"]
        with closing(TestClient(app_public)) as client:
            resp = client.get("/favicon.png")
            self.assertEqual(resp.status_code, 200)
            self.assertIn("public", resp.headers["cache-control"])

        # Auth enabled: favicon downgrades to private cache
        digest = _make_digest("user:secret")
        with patch.dict(os.environ, ANIMA_AUTH_DIGEST=digest):
            app_private = runpy.run_path(application.__file__)["app"]
        with closing(TestClient(app_private)) as client:
            resp = client.get("/favicon.png", headers=_basic_headers("user:secret"))
            self.assertEqual(resp.status_code, 200)
            self.assertIn("private", resp.headers["cache-control"])
            self.assertNotIn("public", resp.headers["cache-control"])
            entry = client.get("/", headers=_basic_headers("user:secret"))
            url = re.search(r'href="(anima-ui/css/[^"]+\?v=[a-f0-9]+)"', entry.text)[1]
            self.assertEqual(client.get(url).status_code, 401)
            stylesheet = client.get(url, headers=_basic_headers("user:secret"))
            self.assertEqual(stylesheet.headers["cache-control"], "private, max-age=31536000, immutable")

    def test_apply_cache_policy_downgrades_dictionary_and_preview_headers(self):
        dict_headers = MutableHeaders()
        application.apply_cache_policy(
            URL("http://test/api/tageditor/dictionary/asset/pack.bin?v=123"),
            dict_headers,
            auth_enabled=True,
        )
        self.assertEqual(dict_headers["cache-control"], "private, max-age=31536000, immutable")

        preview_headers = MutableHeaders({"Cache-Control": "public, max-age=86400, immutable"})
        application.apply_cache_policy(
            URL("http://test/api/image-preview?path=a.png"),
            preview_headers,
            auth_enabled=True,
        )
        self.assertEqual(preview_headers["cache-control"], "private, max-age=86400, immutable")

        reg_headers = MutableHeaders({"Cache-Control": "public, max-age=86400, immutable"})
        application.apply_cache_policy(
            URL("http://test/api/regularization/runs/reg_demo/preview/1?variant=thumb&v=100-200"),
            reg_headers,
            auth_enabled=True,
        )
        self.assertEqual(reg_headers["cache-control"], "private, max-age=86400, immutable")

    def test_regularization_preview_cache_policy_headers_and_404_no_store(self):
        from fastapi import FastAPI
        from PIL import Image
        from backend.regularization import service as reg_service
        from backend.server.routes.regularization import router as reg_router

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            img = root / "sample.png"
            Image.new("RGB", (64, 64), "blue").save(img)

            probe = FastAPI()
            probe.add_middleware(application.CachePolicyMiddleware, auth_enabled=True)
            probe.include_router(reg_router, prefix="/api")

            def fake_source_preview(token: str, index: int) -> Path:
                if token == "tok1" and index == 0:
                    return img
                raise ValueError("Source not found")

            def fake_result_image(key: str, index: int) -> Path:
                if key == "reg_demo" and index == 1:
                    return img
                raise ValueError("Image not available")

            with patch.object(reg_service, "source_preview", side_effect=fake_source_preview), \
                    patch.object(reg_service, "result_image", side_effect=fake_result_image), \
                    closing(TestClient(probe)) as client:
                for base_path in (
                    "/api/regularization/plans/tok1/preview/0",
                    "/api/regularization/runs/reg_demo/preview/1",
                ):
                    with self.subTest(path=base_path):
                        versioned = client.get(f"{base_path}?variant=thumb&v=12345-678")
                        self.assertEqual(versioned.status_code, 200)
                        self.assertEqual(versioned.headers["cache-control"], "private, max-age=86400, immutable")

                        unversioned = client.get(f"{base_path}?variant=thumb")
                        self.assertEqual(unversioned.status_code, 200)
                        self.assertEqual(unversioned.headers["cache-control"], "private, no-cache")

                for missing_path in (
                    "/api/regularization/plans/tok1/preview/99?variant=thumb&v=12345-678",
                    "/api/regularization/runs/reg_missing/preview/1?variant=thumb&v=12345-678",
                ):
                    with self.subTest(missing=missing_path):
                        missing = client.get(missing_path)
                        self.assertEqual(missing.status_code, 404)
                        self.assertEqual(missing.headers["cache-control"], "no-store")

    def test_lifespan_shutdown_cancels_background_warmup_and_closes_preview_pool(self):
        import asyncio
        from fastapi import FastAPI
        from backend.training import shape_preview
        from backend.server.startup_warmup import warmup_manager

        events: list[str] = []
        cache_started = asyncio.Event()
        shape_started = asyncio.Event()

        async def slow_cache():
            cache_started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                events.append("cache_cancelled")
                raise

        async def slow_shape():
            shape_started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                events.append("shape_cancelled")
                raise

        async def noop_async(*_a, **_kw):
            return None

        async def ready_tb(*_a, **_kw):
            return "ready"

        async def stop_tb():
            events.append("tb_stop")

        async def stop_monitor():
            events.append("monitor_stop")

        async def exercise():
            with (
                patch("backend.regularization.service.recover"),
                patch("backend.regularization.service.runs", return_value=[]),
                patch.object(application.tensorboard, "start"),
                patch.object(application.tensorboard, "wait_ready", side_effect=ready_tb),
                patch.object(application.tensorboard, "stop", side_effect=stop_tb),
                patch.object(application.task_monitor, "start", side_effect=noop_async),
                patch.object(application.task_monitor, "stop", side_effect=stop_monitor),
                patch.object(application, "report_runtime_banner", side_effect=noop_async),
                patch.object(warmup_manager, "_run_torch_probe", side_effect=noop_async),
                patch.object(warmup_manager, "_run_io_warmup", side_effect=slow_cache),
                patch.object(shape_preview, "warm_up", side_effect=slow_shape),
                patch.object(shape_preview, "close_preview_pool", side_effect=lambda: events.append("close_pool")),
            ):
                async with application._application_lifespan(FastAPI()):
                    await asyncio.wait_for(asyncio.gather(cache_started.wait(), shape_started.wait()), timeout=2.0)

        asyncio.run(exercise())
        self.assertIn("cache_cancelled", events)
        self.assertIn("shape_cancelled", events)
        self.assertIn("monitor_stop", events)
        self.assertIn("tb_stop", events)
        self.assertIn("close_pool", events)
        self.assertLess(events.index("shape_cancelled"), events.index("close_pool"))

    def test_lifespan_shutdown_swallows_background_warmup_exceptions(self):
        import asyncio
        from fastapi import FastAPI
        from backend.training import shape_preview
        from backend.server.startup_warmup import warmup_manager

        closed = []

        async def broken_cache():
            raise RuntimeError("cache boom")

        async def broken_shape():
            raise RuntimeError("shape boom")

        async def noop_async(*_a, **_kw):
            return None

        async def ready_tb(*_a, **_kw):
            return "ready"

        async def exercise():
            with (
                patch("backend.regularization.service.recover"),
                patch("backend.regularization.service.runs", return_value=[]),
                patch.object(application.tensorboard, "start"),
                patch.object(application.tensorboard, "wait_ready", side_effect=ready_tb),
                patch.object(application.tensorboard, "stop", side_effect=noop_async),
                patch.object(application.task_monitor, "start", side_effect=noop_async),
                patch.object(application.task_monitor, "stop", side_effect=noop_async),
                patch.object(application, "report_runtime_banner", side_effect=noop_async),
                patch.object(warmup_manager, "_run_torch_probe", side_effect=noop_async),
                patch.object(warmup_manager, "_run_io_warmup", side_effect=broken_cache),
                patch.object(shape_preview, "warm_up", side_effect=broken_shape),
                patch.object(shape_preview, "close_preview_pool", side_effect=lambda: closed.append(True)),
            ):
                async with application._application_lifespan(FastAPI()):
                    await asyncio.sleep(0)

        asyncio.run(exercise())
        self.assertEqual(closed, [True])


class RootPathAndProxyTests(unittest.TestCase):
    def test_tensorboard_forward_rewrites_location_with_root_path(self):
        captured_urls = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured_urls.append(request.url.path)
            if request.url.path.endswith("/tensorboard/rel"):
                return httpx.Response(302, headers={"Location": "/runs#scalars"}, stream=httpx.ByteStream(b""))
            if request.url.path.endswith("/tensorboard/prefixed"):
                return httpx.Response(
                    302,
                    headers={"Location": "http://127.0.0.1:6006/proxy/12333/tensorboard/runs?b=2#tab"},
                    stream=httpx.ByteStream(b""),
                )
            return httpx.Response(
                302,
                headers={"Location": "http://127.0.0.1:6006/tensorboard/runs?a=1#tab"},
                stream=httpx.ByteStream(b""),
            )

        fake_client = httpx.AsyncClient(
            base_url="http://127.0.0.1:6006/",
            transport=httpx.MockTransport(handler),
        )
        with patch.dict(os.environ, ANIMA_ROOT_PATH="/proxy/12333"):
            os.environ.pop("ANIMA_AUTH_DIGEST", None)
            app = runpy.run_path(application.__file__)["app"]
            with (
                patch.object(proxy.service, "status", return_value="ready"),
                patch.object(proxy.service, "client", fake_client),
                closing(TestClient(app, root_path="/proxy/12333")) as client,
            ):
                r1 = client.get("/tensorboard/abs", follow_redirects=False)
                self.assertEqual(r1.status_code, 302)
                self.assertEqual(r1.headers["location"], "/proxy/12333/tensorboard/runs?a=1#tab")

                r2 = client.get("/tensorboard/rel", follow_redirects=False)
                self.assertEqual(r2.status_code, 302)
                self.assertEqual(r2.headers["location"], "/proxy/12333/tensorboard/runs#scalars")

                r3 = client.get("/tensorboard/prefixed", follow_redirects=False)
                self.assertEqual(r3.status_code, 302)
                self.assertEqual(r3.headers["location"], "/proxy/12333/tensorboard/runs?b=2#tab")

        # Upstream TensorBoard is started with --path_prefix=/proxy/12333/tensorboard.
        self.assertEqual(
            captured_urls,
            [
                "/proxy/12333/tensorboard/abs",
                "/proxy/12333/tensorboard/rel",
                "/proxy/12333/tensorboard/prefixed",
            ],
        )

    def test_tensorboard_unavailable_page_respects_accept_language(self):
        from starlette.requests import Request

        def make_request(accept_language: str) -> Request:
            return Request({
                "type": "http",
                "method": "GET",
                "path": "/tensorboard/",
                "root_path": "",
                "query_string": b"",
                "headers": [(b"accept-language", accept_language.encode("ascii"))],
            })

        for accept_lang, state, detail_key, expected_lang in (
            ("ja-JP,ja;q=0.9,en-US;q=0.8", "starting", None, "ja-JP"),
            ("zh-CN,zh;q=0.9", "disabled", None, "zh-CN"),
            ("en-US,en;q=0.9", "failed", "timeout", "en-US"),
            # Three-letter tags like jav/zha and malformed q=nan must not mismatch ja/zh.
            ("jav,zha;q=0.9,ja;q=nan", "starting", None, "en-US"),
        ):
            with self.subTest(accept_lang=accept_lang, state=state):
                resp = proxy._unavailable(make_request(accept_lang), state, detail_key=detail_key)
                self.assertEqual(resp.status_code, 503)
                self.assertIn(f'<html lang="{expected_lang}">', resp.body.decode("utf-8"))

    def test_tensorboard_status_endpoint_reports_state_with_no_store(self):
        from fastapi import FastAPI

        sub_app = FastAPI()
        sub_app.include_router(proxy.router)
        with (
            patch.object(proxy.service, "status", return_value="starting"),
            patch.object(proxy.service, "error", ""),
            closing(TestClient(sub_app)) as client,
        ):
            resp = client.get("/api/tensorboard/status")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("cache-control"), "no-store")
        self.assertEqual(resp.json(), {"status": "success", "data": {"state": "starting", "error": ""}})


class GuiStartupHardeningTests(unittest.TestCase):
    def _launch_with_mocks(self, cli_args, *, port_available=True, fallback_port=30001, env=None):
        import backend.constants as constants

        args = gui.build_parser().parse_args(["--skip-prepare-environment", *cli_args])
        try:
            with (
                patch.dict(os.environ, env or {}, clear=False),
                patch("backend.user_defaults.ensure_user_defaults"),
                patch.object(gui, "app_version", return_value="test"),
                patch.multiple(
                    gui, show_step=DEFAULT, finish_step=DEFAULT,
                    check_environment=DEFAULT, _report_optional_accelerators=DEFAULT,
                ),
                patch.object(gui, "check_port_available", return_value=port_available),
                patch.object(gui, "find_available_ports", return_value=fallback_port) as finder,
                patch("uvicorn.Config") as config_cls,
                patch("uvicorn.Server") as server_cls,
                patch("uvicorn.run") as serve,
            ):
                server_cls.return_value.started = True
                gui.launch(args)
                return (serve if "--dev" in cli_args else config_cls), finder, dict(os.environ)
        finally:
            constants.refresh_storage_paths()

    def test_strict_port_and_explicit_port_fail_fast(self):
        for cli_args, env in (
            (["--strict-port"], {}),
            (["--port", "12333"], {}),
            ([], {"ANIMA_STRICT_PORT": "1"}),
        ):
            with self.subTest(cli_args=cli_args, env=env):
                with self.assertRaises(SystemExit) as raised:
                    self._launch_with_mocks(cli_args, port_available=False, env=env)
                self.assertEqual(raised.exception.code, 1)

    def test_cloud_env_vars_auth_file_scrubbing_and_uvicorn_tuning(self):
        with tempfile.TemporaryDirectory() as tmp:
            auth_file = Path(tmp) / "creds.txt"
            auth_file.write_text("cloud:s3cr3t\n", encoding="utf-8")
            data_dir = Path(tmp) / "data"

            serve, _, env_after = self._launch_with_mocks(
                [
                    "--data-dir", str(data_dir),
                    "--root-path", "proxy/12333/",
                    "--forwarded-allow-ips", "127.0.0.1,10.0.0.1",
                    "--auth-file", str(auth_file),
                ],
                env={"ANIMA_AUTH": "should:be-scrubbed"},
            )
            self.assertEqual(env_after["ANIMA_DATA_DIR"], str(data_dir.resolve()))
            self.assertEqual(env_after["ANIMA_ROOT_PATH"], "/proxy/12333")
            self.assertEqual(env_after["ANIMA_AUTH_DIGEST"], _make_digest("cloud:s3cr3t"))
            self.assertNotIn("ANIMA_AUTH", env_after)

            kwargs = serve.call_args.kwargs
            self.assertEqual(kwargs["root_path"], "/proxy/12333")
            self.assertTrue(kwargs["proxy_headers"])
            self.assertEqual(kwargs["forwarded_allow_ips"], "127.0.0.1,10.0.0.1")
            self.assertEqual(kwargs["ws_ping_interval"], 25.0)
            self.assertEqual(kwargs["ws_ping_timeout"], 60.0)
            self.assertEqual(kwargs["timeout_keep_alive"], 65)

    def test_invalid_credentials_fail_without_echoing_the_value(self):
        for value in ("", "private-value", "private-value:", ":private-value"):
            with self.subTest(value=value), redirect_stderr(StringIO()) as error:
                with self.assertRaises(SystemExit) as raised:
                    gui.build_parser().parse_args(["--auth", value])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn("username:password", error.getvalue())
                self.assertNotIn("private-value", error.getvalue())

    def test_launch_bind_and_auth_settings(self):
        cases = [
            ([], "127.0.0.1", False),
            (["--listen"], "0.0.0.0", False),
            (["--host", "192.0.2.1"], "192.0.2.1", False),
            (["--auth", "user:secret"], "127.0.0.1", True),
            (["--listen", "--auth", "user:secret"], "0.0.0.0", True),
            (["--host", "192.0.2.1", "--auth", "user:secret", "--dev"], "192.0.2.1", True),
        ]
        for flags, host, authenticated in cases:
            with self.subTest(flags=flags):
                target, _, env_after = self._launch_with_mocks(flags, env={"ANIMA_AUTH_DIGEST": "stale"})
                self.assertEqual((target.call_args.kwargs["host"], env_after["ANIMA_HOST"]), (host, host))
                self.assertEqual(target.call_args.kwargs.get("reload", False), "--dev" in flags)
                self.assertEqual("ANIMA_AUTH_DIGEST" in env_after, authenticated)
                if authenticated:
                    self.assertEqual(env_after["ANIMA_AUTH_DIGEST"], _make_digest("user:secret"))

    def test_access_notice_uses_the_effective_host(self):
        for host in ("localhost", "127.0.0.1", "127.0.0.2", "::1"):
            self.assertIsNone(application._access_notice(host, False))
        for host in ("0.0.0.0", "::", "192.0.2.1", "trainer.lan"):
            self.assertIsNotNone(application._access_notice(host, False))
        self.assertIsNotNone(application._access_notice("127.0.0.1", True))
        self.assertNotEqual(
            application._access_notice("0.0.0.0", False),
            application._access_notice("127.0.0.1", True),
        )

    def test_anima_auth_env_var_hashed_and_cleared(self):
        serve, _, env_after = self._launch_with_mocks([], env={"ANIMA_AUTH": "envuser:envpass"})
        self.assertEqual(env_after["ANIMA_AUTH_DIGEST"], _make_digest("envuser:envpass"))
        self.assertNotIn("ANIMA_AUTH", env_after)
        self.assertEqual(serve.call_args.kwargs["forwarded_allow_ips"], "127.0.0.1")


if __name__ == "__main__":
    unittest.main()
