"""Own the internal TensorBoard process; only /tensorboard/ is public."""
from __future__ import annotations

import asyncio
from contextlib import suppress
import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

from backend.constants import CACHE_DIR, CONFIG_DIR, LOGS_DIR, OUTPUT_DIR, REPO_ROOT, get_root_path

PREFIX = "/tensorboard"
_WATCH_STDIN_ENV = "ANIMA_TB_WATCH_STDIN"
_WIN32_FILE_TYPE_PIPE = 3
_WIN32_STDIN_POLL_INTERVAL = 0.2


def _path_prefix() -> str:
    return f"{get_root_path()}{PREFIX}"


def _force_kill_process_tree(proc: subprocess.Popen) -> None:
    try:
        from backend.tasks import kill_proc_tree

        kill_proc_tree(proc.pid)
        proc.wait(timeout=2)
        return
    except Exception:
        pass
    with suppress(OSError):
        proc.kill()
    with suppress(OSError, subprocess.TimeoutExpired):
        proc.wait(timeout=2)


def _watch_parent_stdin_posix(fd: int) -> None:
    """Exit immediately when the parent's stdin pipe closes (normal stop or parent death)."""
    # Read the raw OS fd directly instead of sys.stdin.buffer to avoid holding
    # BufferedReader's lock during normal interpreter shutdown.
    try:
        while os.read(fd, 1):
            pass
    except OSError:
        pass
    os._exit(0)


def _start_parent_stdin_watcher() -> threading.Thread | None:
    if os.environ.get(_WATCH_STDIN_ENV) != "1":
        return None
    stdin = sys.stdin
    if stdin is None:
        return None
    try:
        fd = stdin.fileno()
    except (AttributeError, OSError, ValueError):
        return None
    if sys.platform == "win32":
        import ctypes
        import msvcrt

        # Resolve the raw OS handle synchronously so the watcher never touches UCRT fd 0
        # or holds the pipe's FILE_OBJECT.Lock via blocking ReadFile, which deadlocks
        # numpy/OpenBLAS DllMain when querying STD_INPUT_HANDLE under the loader lock.
        try:
            handle = ctypes.c_void_p(msvcrt.get_osfhandle(fd))
        except OSError:
            return None
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetFileType.argtypes = [ctypes.c_void_p]
        kernel32.GetFileType.restype = ctypes.c_uint32
        kernel32.PeekNamedPipe.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        kernel32.PeekNamedPipe.restype = ctypes.c_int
        if kernel32.GetFileType(handle) != _WIN32_FILE_TYPE_PIPE:
            return None

        def _watch_win32() -> None:
            avail = ctypes.c_uint32(0)
            while kernel32.PeekNamedPipe(handle, None, 0, None, ctypes.byref(avail), None):
                time.sleep(_WIN32_STDIN_POLL_INTERVAL)
            os._exit(0)

        target = _watch_win32
        args = ()
    else:
        target = _watch_parent_stdin_posix
        args = (fd,)
    watcher = threading.Thread(
        target=target,
        args=args,
        name="tensorboard-parent-stdin-watch",
        daemon=True,
    )
    watcher.start()
    return watcher


class TensorBoardService:
    def __init__(self):
        self.process = None
        self.client = None
        self.state = "disabled"
        self.error = ""
        self._task = None
        self._endpoint = None
        self._ready_event: asyncio.Event | None = None

    def _notify_settled(self) -> None:
        if self._ready_event is not None:
            self._ready_event.set()

    def start(self, *, enabled=True, port=0, logdir=None, log_path=None):
        self.error = ""
        if not enabled:
            self.state = "disabled"
            self._notify_settled()
            return
        self.state = "starting"
        self._ready_event = asyncio.Event()
        self._task = asyncio.create_task(self._start(port, logdir, log_path))

    async def _start(self, port, logdir, log_path):
        from backend.log import log

        try:
            log_path = Path(log_path or LOGS_DIR / "tensorboard.log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            # Keep the atomic endpoint handshake on local CACHE_DIR rather than
            # a potentially FUSE/network LOGS_DIR, cleaning up only our own path.
            endpoint_dir = CACHE_DIR / "tensorboard"
            endpoint_dir.mkdir(parents=True, exist_ok=True)
            fd, endpoint_name = tempfile.mkstemp(
                prefix=".tensorboard-endpoint-", suffix=".txt", dir=endpoint_dir
            )
            os.close(fd)
            os.unlink(endpoint_name)
            endpoint = Path(endpoint_name)
            self._endpoint = endpoint
            tb_prefix = _path_prefix()
            env = os.environ.copy()
            env[_WATCH_STDIN_ENV] = "1"
            popen_kwargs = {
                "cwd": REPO_ROOT,
                "env": env,
                "stdin": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
            }
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            # The child inherits its own handle; the parent need not retain it.
            with log_path.open("ab", buffering=0) as output:
                self.process = subprocess.Popen(
                    [sys.executable, "-B", "-m", "backend.tensorboard.service", str(endpoint),
                     str(port), str(logdir or OUTPUT_DIR)],
                    stdout=output, **popen_kwargs,
                )
            # Import httpx off the event loop so module load overlaps TB boot without stalling requests.
            httpx = await asyncio.to_thread(importlib.import_module, "httpx")

            deadline = asyncio.get_running_loop().time() + 60
            while asyncio.get_running_loop().time() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(f"TensorBoard exited ({self.process.returncode})")
                if endpoint.exists():
                    if self.client is None:
                        base_url = httpx.URL(endpoint.read_text(encoding="utf-8").strip()).copy_with(path="/")
                        # Internal TensorBoard binds plain HTTP on 127.0.0.1; skipping SSL context
                        # setup avoids ~1s Windows root certificate store loading on startup.
                        self.client = httpx.AsyncClient(
                            base_url=base_url,
                            trust_env=False,
                            verify=base_url.scheme != "http",
                            timeout=httpx.Timeout(120, connect=5, pool=10),
                            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                        )
                    try:
                        response = await self.client.get(tb_prefix + "/data/environment", timeout=2)
                        response.raise_for_status()
                        response.json()
                        self._cleanup_endpoint()
                        self.state = "ready"
                        self._notify_settled()
                        log.info("TensorBoard internal URL: %s", self.client.base_url,
                                 extra={"console": False})
                        return
                    except httpx.HTTPError:
                        pass
                await asyncio.sleep(0.03)
            raise RuntimeError("TensorBoard startup timed out (60s)")
        except Exception as exc:
            self.state = "failed"
            self.error = f"{exc}. See logs/tensorboard.log / 请查看 logs/tensorboard.log"
            self._notify_settled()
            log.warning("TensorBoard unavailable / TensorBoard 不可用: %s", self.error)
            await self._cleanup()
        finally:
            self._notify_settled()

    async def wait_started(self):
        """Wait for the bounded startup attempt, including failure cleanup."""
        if self._task is not None:
            await self._task

    async def wait_ready(self, timeout: float = 1.5) -> str:
        """Wait briefly for TensorBoard to become ready (or fail/disable)."""
        state = self.status()
        if state != "starting":
            return state
        event = self._ready_event
        if event is None:
            return state
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass
        return self.status()

    def status(self):
        if self.state == "ready" and self.process is not None and self.process.poll() is not None:
            self.state = "failed"
            self.error = "TensorBoard exited / TensorBoard 已退出。See logs/tensorboard.log"
        return self.state

    async def _cleanup(self):
        client, self.client = self.client, None
        try:
            if client is not None:
                await client.aclose()
        finally:
            if self.process is not None:
                if self.process.stdin is not None:
                    with suppress(OSError):
                        self.process.stdin.close()
                if self.process.poll() is None:
                    with suppress(OSError, subprocess.TimeoutExpired):
                        await asyncio.to_thread(self.process.wait, timeout=3)
                if self.process.poll() is None:
                    await asyncio.to_thread(_force_kill_process_tree, self.process)
                self.process = None
            self._cleanup_endpoint()

    def _cleanup_endpoint(self):
        if self._endpoint is None:
            return
        # The child may have stopped between writing the URL and replacing the
        # final file. Remove that instance's pending publication as well.
        for path in (self._endpoint, Path(str(self._endpoint) + ".tmp")):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        self._endpoint = None

    async def stop(self):
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        await self._cleanup()
        self.state = "disabled"
        self._notify_settled()
        self._ready_event = None


service = TensorBoardService()

_INITIAL_RELOAD_WAIT_SECONDS = 15.0
_PRIORITY_RELOAD_BUDGET_SECONDS = 2.5
_PRIORITY_PUBLISH_TIMEOUT_SECONDS = 10.0


def _read_selected_runs(config_dir: Path | None = None) -> set[str]:
    """Read runs currently checked in ui_state.json's tb-run-selection (best-effort)."""
    import json

    state_file = (config_dir or CONFIG_DIR) / "ui_state.json"
    try:
        entries = json.loads(state_file.read_text(encoding="utf-8")).get("entries") or {}
        tb_settings = entries.get("anima-tensorboard-settings")
        if isinstance(tb_settings, str):
            tb_settings = json.loads(tb_settings)
        if not isinstance(tb_settings, dict):
            return set()
        selection = tb_settings.get("tb-run-selection")
        if isinstance(selection, str):
            selection = json.loads(selection)
        if not isinstance(selection, dict):
            return set()
        selected: set[str] = set()
        for runs in (selection.get("experiments") or {}).values():
            if not isinstance(runs, dict):
                continue
            for key, checked in runs.items():
                if checked is True and isinstance(key, str) and "/" in key:
                    selected.add(os.path.normpath(key.split("/", 1)[1]))
        return selected
    except Exception:
        return set()


def _run_latest_mtime(path: str | None) -> float:
    if not path:
        return 0.0
    try:
        latest = 0.0
        with os.scandir(path) as entries:
            for entry in entries:
                if "tfevents" in entry.name:
                    try:
                        latest = max(latest, entry.stat().st_mtime)
                    except OSError:
                        pass
        return latest if latest > 0.0 else os.stat(path).st_mtime
    except OSError:
        return 0.0


def _order_initial_runs(
    items: list[tuple[str, object]],
    paths: dict[str, str],
    selected_runs: set[str],
) -> tuple[list[tuple[str, object]], set[str]]:
    """Order runs so saved checked runs reload first, followed by newest runs by mtime."""
    selected_present = {name for name, _ in items if os.path.normpath(name) in selected_runs}
    ordered = sorted(
        items,
        key=lambda item: (
            item[0] not in selected_present,
            -_run_latest_mtime(paths.get(item[0])),
            item[0],
        ),
    )
    return ordered, selected_present


def _is_gated_data_path(path: str, prefix: str) -> bool:
    rel = path.removeprefix(prefix) if prefix and path.startswith(prefix) else path
    if rel in {"/data/environment", "/data/anima_reload_state"} or rel.endswith((".js", ".css")):
        return False
    return rel.startswith("/data/") or "/data/" in rel


def _wrap_wsgi_initial_reload(wsgi_app, prefix: str, priority_reload_done, full_reload_done=None):
    """Expose /data/anima_reload_state and hold initial data reads until Phase 1 finishes.

    Phase 1 reloads checked/newest runs first so charts render in seconds
    instead of stalling on all historical runs; Phase 2 finishes remaining runs
    in the background and flips /data/anima_reload_state to complete=true.
    """
    complete_event = full_reload_done if full_reload_done is not None else priority_reload_done

    def app(environ, start_response):
        path = environ.get("PATH_INFO", "")
        rel = path.removeprefix(prefix) if prefix and path.startswith(prefix) else path
        if rel == "/data/anima_reload_state":
            body = b'{"complete":true}' if complete_event.is_set() else b'{"complete":false}'
            start_response(
                "200 OK",
                [
                    ("Content-Type", "application/json"),
                    ("Cache-Control", "no-store"),
                    ("Content-Length", str(len(body))),
                ],
            )
            return [body]
        if not priority_reload_done.is_set() and _is_gated_data_path(path, prefix):
            priority_reload_done.wait(timeout=_INITIAL_RELOAD_WAIT_SECONDS)
        return wsgi_app(environ, start_response)

    return app


def _serve():
    """TensorBoard binds port 0 itself, then publishes its actual bound URL."""
    _start_parent_stdin_watcher()
    import logging
    from tensorboard import default, program
    from tensorboard.backend.event_processing import data_ingester, directory_watcher, plugin_event_multiplexer
    from backend.tensorboard.run_order import newest_first_plugins
    from backend.tensorboard.timesteps import TimestepPlugin
    from backend.tensorboard.assets import build_assets_provider

    endpoint, port, logdir = sys.argv[1:]
    tb_prefix = _path_prefix()

    priority_reload_done = threading.Event()
    full_reload_done = threading.Event()
    first_reload_started = False
    selected_runs = _read_selected_runs()
    orig_add = plugin_event_multiplexer.EventMultiplexer.AddRunsFromDirectory
    orig_reload = plugin_event_multiplexer.EventMultiplexer.Reload

    def _add_runs_guarded(self, *args, **kwargs):
        try:
            return orig_add(self, *args, **kwargs)
        except Exception:
            priority_reload_done.set()
            full_reload_done.set()
            raise

    def _priority_first_reload(self):
        nonlocal first_reload_started
        if first_reload_started:
            return orig_reload(self)
        first_reload_started = True
        try:
            self._reload_called = True
            with self._accumulators_mutex:
                items = list(self._accumulators.items())
                paths = dict(getattr(self, "_paths", {}))
            ordered, selected_present = _order_initial_runs(items, paths, selected_runs)
            names_to_delete = set()
            loaded_selected: set[str] = set()
            loaded_count = 0
            started_at = time.monotonic()
            tb_logger = logging.getLogger("tensorboard")
            for name, accumulator in ordered:
                try:
                    accumulator.Reload()
                except (OSError, IOError) as exc:
                    tb_logger.error("Unable to reload accumulator %r: %s", name, exc)
                except directory_watcher.DirectoryDeletedError:
                    names_to_delete.add(name)
                loaded_count += 1
                if name in selected_present:
                    loaded_selected.add(name)
                if not priority_reload_done.is_set():
                    selected_ready = bool(selected_present) and loaded_selected == selected_present
                    budget_hit = loaded_count >= 1 and (time.monotonic() - started_at) >= _PRIORITY_RELOAD_BUDGET_SECONDS
                    if selected_ready or budget_hit or loaded_count >= len(ordered):
                        priority_reload_done.set()
            if names_to_delete:
                with self._accumulators_mutex:
                    for name in names_to_delete:
                        tb_logger.warning("Deleting accumulator %r", name)
                        self._accumulators.pop(name, None)
            return self
        finally:
            plugin_event_multiplexer.EventMultiplexer.AddRunsFromDirectory = orig_add
            plugin_event_multiplexer.EventMultiplexer.Reload = orig_reload
            priority_reload_done.set()
            full_reload_done.set()

    plugin_event_multiplexer.EventMultiplexer.AddRunsFromDirectory = _add_runs_guarded
    plugin_event_multiplexer.EventMultiplexer.Reload = _priority_first_reload

    def _server_factory(wsgi_app, flags):
        if not isinstance(getattr(board, "_ingester", None), data_ingester.LocalDataIngester):
            priority_reload_done.set()
            full_reload_done.set()
        gated = _wrap_wsgi_initial_reload(wsgi_app, tb_prefix, priority_reload_done, full_reload_done)
        return program.create_port_scanning_werkzeug_server(gated, flags)

    board = program.TensorBoard(
        plugins=[*newest_first_plugins(default.get_plugins()), TimestepPlugin],
        assets_zip_provider=build_assets_provider(tb_prefix),
        server_class=_server_factory,
    )
    board.configure(argv=["tensorboard", "--host", "127.0.0.1", "--port", port,
                          "--logdir", logdir, "--path_prefix", tb_prefix])
    url = board.launch()
    # Wait briefly for Phase 1 (checked/newest runs) before publishing readiness so
    # proxy.py serves a clear waiting page instead of TB's blank loading screen.
    priority_reload_done.wait(timeout=_PRIORITY_PUBLISH_TIMEOUT_SECONDS)
    # Atomic publication: the parent never observes a partial URL.
    pending = Path(endpoint + ".tmp")
    pending.write_text(url, encoding="utf-8")
    os.replace(pending, endpoint)
    threading.Event().wait()


if __name__ == "__main__":
    _serve()
