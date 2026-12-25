"""Tests for two-stage BootstrapASGI: import isolation, BasicAuth guard, queueing, and shutdown."""
from __future__ import annotations

import asyncio
from base64 import b64encode
from contextlib import asynccontextmanager
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from starlette.responses import JSONResponse
from starlette.testclient import TestClient
from starlette.websockets import WebSocket, WebSocketDisconnect

from backend import startup_output
from backend.server.auth import BasicAuthMiddleware
from backend.server.bootstrap_asgi import BootstrapASGI


def _make_digest(credential: str = "user:secret") -> str:
    return hashlib.sha256(credential.encode("utf-8")).hexdigest()


def _basic_headers(credential: str = "user:secret") -> dict[str, str]:
    return {"Authorization": "Basic " + b64encode(credential.encode("utf-8")).decode("ascii")}


def _make_fake_frontend(root: Path) -> Path:
    for sub in ("js", "css", "assets"):
        (root / sub).mkdir(parents=True)
    (root / "js" / "app.js").write_bytes(b"console.log('ok');")
    (root / "css" / "app.css").write_bytes(b"body{color:#fff}")
    (root / "assets" / "favicon-64.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (root / "index.html").write_bytes(
        b'<link rel="stylesheet" href="anima-ui/css/app.css">'
        b'<script src="anima-ui/js/app.js" defer></script>'
    )
    return root


def _make_fake_full_module(events: list[str], *, auth_digest: str | None = None):
    async def inner(scope, receive, send):
        if scope["type"] == "websocket":
            ws = WebSocket(scope, receive, send)
            await ws.accept()
            await ws.send_json({"ok": True})
            await ws.close()
            return
        await JSONResponse({"path": scope["path"], "source": "full"})(scope, receive, send)

    full_app = BasicAuthMiddleware(inner, digest=auth_digest) if auth_digest else inner

    @asynccontextmanager
    async def fake_lifespan(_app):
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    return SimpleNamespace(app=full_app, _application_lifespan=fake_lifespan)


class BootstrapAsgiTests(unittest.TestCase):
    def test_bootstrap_asgi_top_level_imports_stay_lightweight(self):
        code = (
            "import sys, backend.server.bootstrap_asgi; "
            "forbidden = [m for m in ('fastapi', 'pydantic', 'httpx', 'numpy', 'rich', 'torch', "
            "'backend.server.application') if m in sys.modules]; "
            "assert not forbidden, f'Forbidden modules loaded: {forbidden}'"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_basic_auth_guard_cannot_be_bypassed_during_bootstrap_window(self):
        digest, headers, release, events = _make_digest("admin:s3cr3t"), _basic_headers("admin:s3cr3t"), threading.Event(), []

        def blocked_loader():
            release.wait(timeout=5.0)
            return _make_fake_full_module(events, auth_digest=digest)

        with tempfile.TemporaryDirectory() as td:
            bootstrap = BootstrapASGI(auth_digest=digest, frontend_dir=_make_fake_frontend(Path(td)), app_loader=blocked_loader)
            try:
                with patch("backend.server.bootstrap_asgi.emit_fast_startup_banner"), TestClient(bootstrap) as client:
                    hz = client.get("/healthz")
                    self.assertEqual((hz.status_code, hz.json(), hz.headers["cache-control"]), (200, {"status": "ok"}, "no-store"))
                    self.assertEqual(client.head("/healthz").status_code, 200)

                    for path in ("/", "/index.html", "/favicon.png", "/anima-ui", "/anima-ui/", "/anima-ui/js/app.js", "/anima-ui/missing.js"):
                        denied = client.get(path, follow_redirects=False)
                        self.assertEqual(denied.status_code, 401, path)
                        self.assertIn('Basic realm="Anima"', denied.headers["www-authenticate"])
                        self.assertEqual(denied.headers["cache-control"], "no-store")

                    entry = client.get("/", headers=headers)
                    self.assertEqual(entry.status_code, 200)
                    self.assertIn("no-cache", entry.headers["cache-control"])
                    js_url = re.search(r'src="(anima-ui/js/app\.js\?v=[a-f0-9]+)"', entry.text)[1]

                    asset = client.get(f"/{js_url}", headers=headers)
                    self.assertEqual((asset.status_code, asset.headers["cache-control"]), (200, "private, max-age=31536000, immutable"))
                    self.assertIn("javascript", asset.headers["content-type"])

                    fav = client.get("/favicon.png", headers=headers)
                    self.assertEqual(fav.status_code, 200)
                    self.assertIn("private", fav.headers["cache-control"])

                    redir = client.get("/anima-ui?tab=train", headers=headers, follow_redirects=False)
                    self.assertEqual((redir.status_code, redir.headers["location"]), (307, "/?tab=train"))
                    self.assertEqual(client.get("/anima-ui/missing.js", headers=headers).status_code, 404)

                    release.set()
                    api_ok = client.get("/api/ping", headers=headers)
                    self.assertEqual((api_ok.status_code, api_ok.json()), (200, {"path": "/api/ping", "source": "full"}))
                    self.assertEqual(client.get("/api/ping").status_code, 401)
            finally:
                release.set()
        self.assertEqual(events, ["enter", "exit"])

    def test_queued_api_and_ws_requests_wait_and_handoff_without_double_auth_stripping(self):
        digest = _make_digest("user:pw")
        auth_header = [(b"authorization", _basic_headers("user:pw")["Authorization"].encode("ascii"))]
        release, events = threading.Event(), []

        def slow_loader():
            release.wait(timeout=5.0)
            return _make_fake_full_module(events, auth_digest=digest)

        async def exercise():
            with tempfile.TemporaryDirectory() as td:
                bootstrap = BootstrapASGI(auth_digest=digest, frontend_dir=_make_fake_frontend(Path(td)), app_loader=slow_loader)
                life_in, life_out = asyncio.Queue(), asyncio.Queue()
                await life_in.put({"type": "lifespan.startup"})
                with patch("backend.server.bootstrap_asgi.emit_fast_startup_banner"):
                    life_task = asyncio.create_task(bootstrap({"type": "lifespan"}, life_in.get, life_out.put))
                    self.assertEqual((await asyncio.wait_for(life_out.get(), timeout=2.0))["type"], "lifespan.startup.complete")

                async def run_scope(scope, incoming=None):
                    sent, queue = [], list(incoming or [])

                    async def recv():
                        return queue.pop(0) if queue else {"type": "http.request", "body": b"", "more_body": False}

                    await bootstrap(scope, recv, lambda msg: asyncio.sleep(0, result=sent.append(msg)))
                    return sent

                base_http = {"type": "http", "method": "GET", "path": "/api/version", "root_path": "", "query_string": b""}
                base_ws = {"type": "websocket", "path": "/ws/realtime", "root_path": "", "query_string": b""}
                tasks = [
                    asyncio.create_task(run_scope({**base_http, "headers": auth_header})),
                    asyncio.create_task(run_scope({**base_http, "headers": []})),
                    asyncio.create_task(run_scope({**base_ws, "headers": auth_header}, [{"type": "websocket.connect"}])),
                    asyncio.create_task(run_scope({**base_ws, "headers": []}, [{"type": "websocket.connect"}])),
                ]
                await asyncio.sleep(0.03)
                self.assertTrue(all(not t.done() for t in tasks))

                release.set()
                res_ok, res_unauth, ws_ok, ws_unauth = await asyncio.wait_for(asyncio.gather(*tasks), timeout=3.0)
                self.assertEqual((res_ok[0]["status"], json.loads(res_ok[1]["body"])["source"]), (200, "full"))
                self.assertEqual(res_unauth[0]["status"], 401)
                self.assertEqual((ws_ok[0]["type"], json.loads(ws_ok[1]["text"])), ("websocket.accept", {"ok": True}))
                self.assertEqual(ws_unauth[0], {"type": "websocket.close", "code": 1008})

                await life_in.put({"type": "lifespan.shutdown"})
                self.assertEqual((await asyncio.wait_for(life_out.get(), timeout=2.0))["type"], "lifespan.shutdown.complete")
                await life_task

        try:
            asyncio.run(exercise())
        finally:
            release.set()
        self.assertEqual(events, ["enter", "exit"])

    def test_shutdown_during_lifespan_load_still_runs_full_aexit_cleanly(self):
        events: list[str] = []

        async def exercise():
            entered = asyncio.Event()

            @asynccontextmanager
            async def slow_exit_lifespan(_app):
                events.append("enter")
                entered.set()
                try:
                    yield
                finally:
                    await asyncio.sleep(0.02)
                    events.append("exit")

            fake_mod = SimpleNamespace(app=JSONResponse({"ok": True}), _application_lifespan=slow_exit_lifespan)
            with tempfile.TemporaryDirectory() as td:
                bootstrap = BootstrapASGI(auth_digest=None, frontend_dir=_make_fake_frontend(Path(td)), app_loader=lambda: fake_mod)
                life_in, life_out = asyncio.Queue(), asyncio.Queue()
                await life_in.put({"type": "lifespan.startup"})
                with patch("backend.server.bootstrap_asgi.emit_fast_startup_banner"):
                    life_task = asyncio.create_task(bootstrap({"type": "lifespan"}, life_in.get, life_out.put))
                    self.assertEqual((await asyncio.wait_for(life_out.get(), timeout=2.0))["type"], "lifespan.startup.complete")
                    await asyncio.wait_for(entered.wait(), timeout=2.0)
                    await life_in.put({"type": "lifespan.shutdown"})
                    self.assertEqual((await asyncio.wait_for(life_out.get(), timeout=2.0))["type"], "lifespan.shutdown.complete")
                    await life_task

        asyncio.run(exercise())
        self.assertEqual(events, ["enter", "exit"])

    def test_loader_failure_returns_401_unauth_and_500_auth_without_hanging(self):
        digest, headers = _make_digest("user:pw"), _basic_headers("user:pw")
        with tempfile.TemporaryDirectory() as td:
            bootstrap = BootstrapASGI(
                auth_digest=digest, frontend_dir=_make_fake_frontend(Path(td)),
                app_loader=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            )
            with patch("backend.server.bootstrap_asgi.emit_fast_startup_banner"), \
                    patch("backend.server.bootstrap_asgi.log.exception"), TestClient(bootstrap) as client:
                self.assertEqual(client.get("/api/health").status_code, 401)
                err = client.get("/api/health", headers=headers)
                self.assertEqual((err.status_code, err.headers["cache-control"]), (500, "no-store"))

                hz = client.get("/healthz")
                self.assertEqual((hz.status_code, hz.json(), hz.headers["cache-control"]), (503, {"status": "error"}, "no-store"))
                hz_head = client.head("/healthz")
                self.assertEqual((hz_head.status_code, hz_head.content, hz_head.headers["cache-control"]), (503, b"", "no-store"))

                self.assertEqual((client.get("/").status_code, client.get("/").headers["cache-control"]), (401, "no-store"))
                root_err = client.get("/", headers=headers)
                self.assertEqual((root_err.status_code, root_err.headers["cache-control"]), (500, "no-store"))
                asset_err = client.get("/anima-ui/js/app.js", headers=headers)
                self.assertEqual((asset_err.status_code, asset_err.headers["cache-control"]), (500, "no-store"))

                for req_headers, code in (({}, 1008), (headers, 1011)):
                    with self.assertRaises(WebSocketDisconnect) as closed:
                        with client.websocket_connect("/ws/realtime", headers=req_headers):
                            self.fail("WS should be closed")
                    self.assertEqual(closed.exception.code, code)

    def test_banner_is_not_printed_twice_between_bootstrap_and_application(self):
        from backend.server import application

        startup_output.mark_banner_shown(False)
        self.addCleanup(startup_output.mark_banner_shown, False)
        with patch.object(startup_output, "show_environment") as env_mock, \
                patch.object(startup_output, "show_ready") as ready_mock:
            self.assertTrue(startup_output.emit_fast_startup_banner(auth_enabled=False))
            asyncio.run(application.report_runtime_banner())
        env_mock.assert_called_once()
        ready_mock.assert_called_once()


if __name__ == "__main__":
    unittest.main()
