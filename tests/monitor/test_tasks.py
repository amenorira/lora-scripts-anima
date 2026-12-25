import asyncio
import json
import threading
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from backend.core.realtime import (
    RealtimeHub,
    RealtimeTaskRegistry,
    _normalize_status,
    _server_tracked_summary,
    task_topic,
)
from backend.tasks import TaskManager, TaskStatus
from backend.training.execution import supervisor
from tests.helpers import stub_supervisor


class RealtimeTaskTests(unittest.IsolatedAsyncioTestCase):
    async def test_terminal_snapshot_is_sent_once_and_reused_until_expiry(self):
        hub = RealtimeHub()
        registry = RealtimeTaskRegistry(hub)
        provider = Mock(side_effect=[
            {"status": "running", "current": 1},
            OSError("temporarily unavailable"),
            {"status": "finished", "current": 2},
        ])
        cleanup = Mock()
        await registry.register("install", "install", provider, on_expire=cleanup)
        with patch("backend.core.realtime.time.time", return_value=100) as clock:
            for _ in range(6):
                await registry.poll()
            snapshot = await registry.snapshot()
            self.assertEqual(provider.call_count, 3)
            _, replay, resync = await hub.subscribe(task_topic("install"))
            self.assertFalse(resync)
            self.assertEqual([event["payload"]["status"] for event in replay], ["CREATED", "RUNNING", "FINISHED"])
            self.assertEqual(replay[-1]["payload"], snapshot[0])
            self.assertEqual(snapshot[0]["terminal_at"], 100)
            self.assertEqual(snapshot[0]["data"]["current"], 2)
            # Mutating returned snapshot must not corrupt stored terminal payload or replay history.
            snapshot[0]["data"]["current"] = 999
            self.assertEqual((await registry.snapshot())[0]["data"]["current"], 2)
            self.assertEqual(replay[-1]["payload"]["data"]["current"], 2)
            cleanup.assert_not_called()
            clock.return_value = 701
            await registry.poll()
            self.assertEqual(await registry.snapshot(), [])
            cleanup.assert_called_once_with()

    async def test_server_tracked_task_summary_dedups_volatile_fields_and_strips_logs(self):
        hub = RealtimeHub()
        registry = RealtimeTaskRegistry(hub)
        provider = Mock(side_effect=[
            {
                "status": "running",
                "elapsed": 1.0,
                "logs": ["line 1"],
                "lines": "line 1",
                "plan": {"items": [1, 2, 3]},
                "caption_options": {"prompt": "secret"},
                "current_result": {"tags": ["a"]},
                "analysis": {"layers": [1]},
                "model_path": "models/a.safetensors",
                "progress": {"filename": "a.safetensors", "file_total": 2, "file_index": 0, "downloaded": 100, "total": 1000, "speed": 10.5, "percent": 10.0, "batch": ["a", "b"]},
            },
            # Only volatile elapsed + logs change: task:<id> should emit task.progress, server must dedup.
            {
                "status": "running",
                "elapsed": 2.0,
                "logs": ["line 1", "line 2"],
                "lines": "line 1\nline 2",
                "model_path": "models/a.safetensors",
                "progress": {"filename": "a.safetensors", "file_total": 2, "file_index": 0, "downloaded": 100, "total": 1000, "speed": 10.5, "percent": 10.0, "batch": ["a", "b"]},
            },
            # Meaningful progress change: server should emit updated compact summary.
            {
                "status": "running",
                "elapsed": 3.0,
                "logs": ["line 1", "line 2"],
                "model_path": "models/a.safetensors",
                "progress": {"filename": "a.safetensors", "file_total": 2, "file_index": 0, "downloaded": 500, "total": 1000, "speed": 12.0, "percent": 50.0},
            },
            {
                "status": "done",
                "elapsed": 4.0,
                "logs": ["done"],
                "model_path": "models/a.safetensors",
                "result": {"save_to": "output/resized.safetensors", "extra": "omitted"},
            },
        ])
        # Register and poll with zero subscribers on "server" to verify unconditional publish.
        with patch("backend.core.realtime.time.time", return_value=250.0):
            await registry.register("dl-1", "model-download", provider)
            for _ in range(4):
                await registry.poll()

        _, task_replay, task_resync = await hub.subscribe(task_topic("dl-1"))
        _, server_replay, server_resync = await hub.subscribe("server")
        self.assertFalse(task_resync)
        self.assertFalse(server_resync)
        # task:<id> receives CREATED, RUNNING (status), progress (elapsed/logs), progress (50%), FINISHED.
        self.assertEqual([e["type"] for e in task_replay], ["task.status", "task.status", "task.progress", "task.progress", "task.status"])
        # server receives CREATED, RUNNING (10%), RUNNING (50%), FINISHED — the elapsed/logs-only tick is deduped.
        self.assertEqual([e["type"] for e in server_replay], ["server.tracked_task"] * 4)
        self.assertEqual([e["payload"]["status"] for e in server_replay], ["CREATED", "RUNNING", "RUNNING", "FINISHED"])

        first_running = server_replay[1]["payload"]["data"]
        for stripped in ("elapsed", "logs", "lines", "plan", "caption_options", "current_result", "analysis"):
            self.assertNotIn(stripped, first_running)
        self.assertEqual(first_running["model_path"], "models/a.safetensors")
        self.assertEqual(first_running["progress"], {
            "filename": "a.safetensors",
            "file_total": 2,
            "file_index": 0,
            "downloaded": 100,
            "total": 1000,
            "speed": 10.5,
            "percent": 10.0,
        })
        self.assertEqual(server_replay[2]["payload"]["data"]["progress"]["percent"], 50.0)
        finished = server_replay[3]["payload"]
        self.assertEqual(finished["terminal_at"], 250.0)
        self.assertEqual(finished["data"]["result"], {"save_to": "output/resized.safetensors"})

    async def test_poll_ignores_unregistered_in_flight_and_samples_terminal_at_per_task(self):
        hub = RealtimeHub()
        registry = RealtimeTaskRegistry(hub)
        entered = threading.Event()
        release = threading.Event()

        def blocking_provider():
            entered.set()
            release.wait(5)
            return {"status": "running", "current": 5}

        await registry.register("t-race", "tagger", blocking_provider)
        poll_task = asyncio.create_task(registry.poll())
        await asyncio.to_thread(entered.wait, 5)

        with patch("backend.core.realtime.time.time", return_value=300.0):
            registry.unregister("t-race")
        release.set()
        await poll_task

        task_queue, task_replay, _ = await hub.subscribe(task_topic("t-race"))
        _, server_replay, _ = await hub.subscribe("server")
        # Stale in-flight snapshot must not publish after unregister.
        self.assertEqual([e["payload"]["status"] for e in task_replay], ["CREATED"])
        self.assertEqual([e["payload"]["status"] for e in server_replay], ["CREATED", "CANCELLED"])
        self.assertEqual(server_replay[-1]["payload"]["terminal_at"], 300.0)
        # Task topic was marked terminal so pruning reclaims it after TTL.
        await hub.unsubscribe(task_topic("t-race"), task_queue)
        with patch("backend.core.realtime.time.time", return_value=901.0):
            await hub.prune()
        _, after_prune, _ = await hub.subscribe(task_topic("t-race"))
        self.assertEqual(after_prune, [])

        # Per-task terminal_at sampling: second task gets later timestamp after first task finishes.
        clock = [400.0]

        def first_done():
            clock[0] += 5.0
            return {"status": "done"}

        def second_done():
            clock[0] += 7.0
            return {"status": "done"}

        with patch("backend.core.realtime.time.time", side_effect=lambda: clock[0]):
            await registry.register("t1", "tagger", first_done)
            await registry.register("t2", "tagger", second_done)
            await registry.poll()
        snap = {item["task_id"]: item for item in await registry.snapshot()}
        self.assertEqual(snap["t1"]["terminal_at"], 405.0)
        self.assertEqual(snap["t2"]["terminal_at"], 412.0)

        # Unregistering an already-terminal task does not emit CANCELLED.
        before_count = len((await hub.subscribe("server"))[1])
        registry.unregister("t1")
        after_count = len((await hub.subscribe("server"))[1])
        self.assertEqual(after_count, before_count)

    def test_normalize_status_done_with_empty_or_pending_status_respects_failure(self):
        self.assertEqual(_normalize_status({"status": "", "done": True, "success": False}), "FAILED")
        self.assertEqual(_normalize_status({"status": "pending", "done": True, "returncode": 2}), "FAILED")
        self.assertEqual(_normalize_status({"status": "", "done": True, "success": True}), "FINISHED")
        self.assertEqual(_normalize_status({"status": "idle", "done": False}), "CREATED")


class RealtimeTrackedSummaryTests(unittest.TestCase):
    def test_server_tracked_summary_preserves_assembled_and_all_backend_status_contract_keys(self):
        # Model download assembling progress must survive summary projection and change dedup signature.
        asm_a = _server_tracked_summary({
            "task_id": "dl-1",
            "kind": "model-download",
            "status": "RUNNING",
            "data": {
                "elapsed": 1.0,
                "log": ["assembling"],
                "progress": {
                    "filename": "krea.safetensors",
                    "file_index": 0,
                    "file_total": 2,
                    "downloaded": 1000,
                    "assembled": 250,
                    "total": 1000,
                    "speed": 150.0,
                    "phase": "assembling",
                    "batch": ["krea.safetensors", "vae.safetensors"],
                    "source": "modelscope.cn",
                },
            },
        })
        asm_b = _server_tracked_summary({
            "task_id": "dl-1",
            "kind": "model-download",
            "status": "RUNNING",
            "data": {
                "elapsed": 2.0,
                "progress": {
                    "filename": "krea.safetensors",
                    "file_index": 0,
                    "file_total": 2,
                    "downloaded": 1000,
                    "assembled": 640,
                    "total": 1000,
                    "speed": 150.0,
                    "phase": "assembling",
                },
            },
        })
        self.assertEqual(asm_a["data"]["progress"]["assembled"], 250)
        self.assertEqual(asm_b["data"]["progress"]["assembled"], 640)
        self.assertNotIn("batch", asm_a["data"]["progress"])
        self.assertNotIn("source", asm_a["data"]["progress"])
        self.assertNotIn("elapsed", asm_a["data"])
        self.assertNotEqual(
            json.dumps(asm_a, sort_keys=True),
            json.dumps(asm_b, sort_keys=True),
        )

        # Contract lock across all remaining tracked task families consumed by backend-status.js.
        contracts = (
            (
                {"task_id": "reg-1", "kind": "regularization", "status": "RUNNING",
                 "data": {"completed": 2, "excluded": 1, "total": 10, "step": 5, "steps": 20, "updated_at": 9.0}},
                {"completed": 2, "excluded": 1, "total": 10, "step": 5, "steps": 20},
            ),
            (
                {"task_id": "tag-1", "kind": "tagger", "status": "RUNNING",
                 "data": {"current": 4, "total": 12, "model_id": "wd-eva02-v3", "logs": ["x"], "plan": {"a": 1}}},
                {"current": 4, "total": 12, "model_id": "wd-eva02-v3"},
            ),
            (
                {"task_id": "rs-1", "kind": "lora_resize_execute", "status": "FINISHED", "terminal_at": 90.0,
                 "data": {"model_path": "a.safetensors", "resolved_path": "/abs/a.safetensors",
                          "progress": {"current": 3, "total": 10, "percent": 30.0, "current_layer": "blk.0"},
                          "result": {"save_to": "out.safetensors", "resolved_save_to": "/abs/out.safetensors", "extra": 1},
                          "analysis": {"layers": []}}},
                {"model_path": "a.safetensors", "resolved_path": "/abs/a.safetensors",
                 "progress": {"current": 3, "total": 10, "percent": 30.0},
                 "result": {"save_to": "out.safetensors", "resolved_save_to": "/abs/out.safetensors"}},
            ),
            (
                {"task_id": "fa-1", "kind": "flash-attn-install", "status": "RUNNING",
                 "data": {"lines": "log", "progress": {"stage": "downloading", "downloaded": 25, "total": 100, "speed": 1024, "percent": 25}}},
                {"progress": {"stage": "downloading", "downloaded": 25, "total": 100, "speed": 1024, "percent": 25}},
            ),
        )
        for raw, expected_data in contracts:
            with self.subTest(kind=raw["kind"]):
                summary = _server_tracked_summary(raw)
                self.assertEqual(summary["data"], expected_data)


class TaskStateMachineTests(unittest.TestCase):
    def _process(self, returncode=0):
        process = Mock()
        process.pid = 1234
        process.args = ["trainer"]
        process.returncode = returncode
        process.communicate.return_value = (b"", b"")
        process.wait.return_value = returncode
        return process

    def test_stop_during_preparation_keeps_slot_until_owner_settles(self):
        manager = TaskManager()
        reserved = manager.reserve_task()
        manager.terminate_task(reserved.task_id)
        self.assertIs(reserved.status, TaskStatus.CREATED)
        self.assertTrue(reserved.stop_requested)
        self.assertIsNone(manager.reserve_task())
        self.assertFalse(manager.begin_dataset_mutation())
        with self.assertRaises(RuntimeError):
            reserved.configure_reserved(["trainer"])
        manager.release_reserved(reserved)
        self.assertIsNotNone(manager.reserve_task())

    def test_failed_stop_keeps_slot_and_can_be_retried(self):
        manager = TaskManager()
        task = manager.create_task(["trainer"])
        with patch("backend.tasks.subprocess.Popen", return_value=self._process()):
            task.execute()
        with patch("backend.tasks.kill_proc_tree", side_effect=OSError("busy")):
            with self.assertRaises(OSError):
                task.terminate()
        # 父进程先退出，也不能掩盖进程树清理失败或向调用方报告成功。
        with self.assertRaisesRegex(RuntimeError, "termination incomplete"):
            task.communicate()
        task.complete_work()
        self.assertIs(task.status, TaskStatus.RUNNING)
        self.assertIsNone(manager.create_task(["replacement"]))
        with patch("backend.tasks.kill_proc_tree") as kill:
            task.terminate()
        kill.assert_called_once_with(task.process.pid, processes=task._process_tree)
        self.assertIs(task.status, TaskStatus.TERMINATED)

    def test_supervisor_finalization_precedes_results_and_preserves_stop_or_process_failure(self):
        async def scenario(directory, outcome):
            manager = TaskManager()
            reserved = manager.reserve_task()
            process = self._process(3 if outcome == "process" else 0)
            entered, release = threading.Event(), threading.Event()
            finalized, callbacks = [], []
            worker_futures = []
            loop = asyncio.get_running_loop()
            submit = loop.run_in_executor

            def capture_worker(executor, func, *args):
                future = submit(executor, func, *args)
                if getattr(func, "__name__", "") == "_run":
                    worker_futures.append(future)
                return future

            def finalize_result(status):
                finalized.append(status)
                entered.set()
                if not release.wait(5):
                    raise TimeoutError("finalization was not released")
                if outcome == "exception":
                    raise OSError("validation denied")
                return "Cache files do not match / 缓存文件不匹配"

            def communicate(**_kwargs):
                if outcome == "stop":
                    reserved.terminate()
                return b"", b""

            process.communicate.side_effect = communicate
            with stub_supervisor(), \
                 patch.object(loop, "run_in_executor", side_effect=capture_worker), \
                 patch("backend.tasks.subprocess.Popen", return_value=process), \
                 patch("backend.tasks.kill_proc_tree"):
                response = supervisor.run_train(
                    "config.toml", run_dir=directory, reserved_task=reserved,
                    finalize_result=finalize_result, on_complete=callbacks.append,
                )
                self.assertEqual(response["status"], "success")
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                    self.assertIs(reserved.status, TaskStatus.RUNNING)
                    self.assertFalse((Path(directory) / "result.json").exists())
                    self.assertIsNone(manager.reserve_task())
                    self.assertFalse(manager.begin_dataset_mutation())
                finally:
                    release.set()
                await asyncio.wait_for(worker_futures[0], 5)

            expected = "terminated" if outcome == "stop" else "failed"
            result = json.loads((Path(directory) / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["status"], expected)
            self.assertEqual(result["exit_code"], process.returncode)
            self.assertEqual(callbacks, [expected])
            self.assertEqual(finalized, [expected if outcome in ("stop", "process") else "completed"])
            error = {
                "process": "exit code 3",
                "stop": "Training terminated",
                "exception": "validation denied",
            }.get(outcome, "缓存文件不匹配")
            self.assertIn(error, result["error"])
            self.assertIs(reserved.status, TaskStatus.TERMINATED if outcome == "stop" else TaskStatus.FAILED)
            self.assertIsNotNone(manager.reserve_task())

        for outcome in ("invalid", "exception", "process", "stop"):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as directory:
                asyncio.run(scenario(directory, outcome))

    def test_supervisor_resolves_hf_endpoint_off_event_loop_respects_override_and_cancel(self):
        class _SyncFuture:
            def cancelled(self):
                return False

            def exception(self):
                return None

            def add_done_callback(self, cb):
                cb(self)

        class _SyncLoop:
            def run_in_executor(self, _executor, func, *args):
                func(*args)
                return _SyncFuture()

        # 1) Normal launch resolves HF_ENDPOINT in worker _run(), NOT in _build_train_env().
        with tempfile.TemporaryDirectory() as directory:
            manager = TaskManager()
            reserved = manager.reserve_task()
            proc = self._process(0)
            seen_env: dict[str, str] = {}

            def capture_popen(_cmd, *, env, **_kw):
                seen_env.update(env)
                return proc

            with stub_supervisor(), \
                 patch.object(supervisor.asyncio, "get_running_loop", return_value=_SyncLoop()), \
                 patch.object(supervisor, "_ensure_train_hf_endpoint", side_effect=lambda env: {**env, "HF_ENDPOINT": "https://hf-mirror.com"}) as ensure_hf, \
                 patch("backend.tasks.subprocess.Popen", side_effect=capture_popen):
                resp = supervisor.run_train("cfg.toml", run_dir=directory, reserved_task=reserved)
            self.assertEqual(resp["status"], "success")
            ensure_hf.assert_called_once()
            self.assertEqual(seen_env.get("HF_ENDPOINT"), "https://hf-mirror.com")

        # 2) Explicit extra_env HF_ENDPOINT skips probing and preserves caller override.
        with tempfile.TemporaryDirectory() as directory:
            manager = TaskManager()
            reserved = manager.reserve_task()
            proc = self._process(0)
            seen_env = {}

            def capture_popen2(_cmd, *, env, **_kw):
                seen_env.update(env)
                return proc

            with stub_supervisor(), \
                 patch.object(supervisor.asyncio, "get_running_loop", return_value=_SyncLoop()), \
                 patch.object(supervisor, "_ensure_train_hf_endpoint") as ensure_hf, \
                 patch("backend.tasks.subprocess.Popen", side_effect=capture_popen2):
                resp = supervisor.run_train(
                    "cfg.toml", run_dir=directory, reserved_task=reserved,
                    extra_env={"HF_ENDPOINT": "https://explicit.invalid"},
                )
            self.assertEqual(resp["status"], "success")
            ensure_hf.assert_not_called()
            self.assertEqual(seen_env.get("HF_ENDPOINT"), "https://explicit.invalid")

        # 3) Stop requested during HF endpoint probe settles cleanly as terminated without spawning.
        with tempfile.TemporaryDirectory() as directory:
            manager = TaskManager()
            reserved = manager.reserve_task()

            def cancel_during_probe(env):
                reserved.terminate()
                return {**env, "HF_ENDPOINT": "https://hf-mirror.com"}

            with stub_supervisor(), \
                 patch.object(supervisor.asyncio, "get_running_loop", return_value=_SyncLoop()), \
                 patch.object(supervisor, "_ensure_train_hf_endpoint", side_effect=cancel_during_probe), \
                 patch("backend.tasks.subprocess.Popen") as popen:
                resp = supervisor.run_train("cfg.toml", run_dir=directory, reserved_task=reserved)
            self.assertEqual(resp["status"], "success")
            popen.assert_not_called()
            result = json.loads((Path(directory) / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "terminated")
            self.assertIs(reserved.status, TaskStatus.TERMINATED)

    def test_regularization_resolves_hf_endpoint_outside_lock_before_launch(self):
        from backend.regularization import service as reg_service

        lock_depth = 0
        lock_states: list[bool] = []

        class _TrackedLock:
            def __enter__(self):
                nonlocal lock_depth
                lock_depth += 1
                return self

            def __exit__(self, *args):
                nonlocal lock_depth
                lock_depth -= 1

        def fake_prepare_env():
            lock_states.append(lock_depth > 0)
            return {"HF_ENDPOINT": "https://hf-mirror.com"}

        # start(), resume(), and mutate(regenerate) resolve env outside _lock; mutate(exclude) skips it.
        with patch.object(reg_service, "_lock", _TrackedLock()), \
             patch.object(reg_service, "recover"), \
             patch.object(reg_service, "_prepare_worker_env", side_effect=fake_prepare_env) as prep:
            with self.assertRaises(ValueError):
                reg_service.start("missing-token")
            with self.assertRaises(ValueError):
                reg_service.resume("bad/key")
            with self.assertRaises(ValueError):
                reg_service.mutate("bad/key", 1, "exclude")
            with self.assertRaises(ValueError):
                reg_service.mutate("bad/key", 1, "regenerate")
        self.assertEqual(prep.call_count, 3)
        self.assertEqual(lock_states, [False, False, False])

        # _launch applies pre-resolved worker_env onto task.environ before execute.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manager = TaskManager()
            task = manager.reserve_task()
            proc = self._process(0)
            manifest = {"task_id": "prev", "items": [], "settings": {}, "master_seed": 1}
            with patch.object(reg_service.storage, "save_manifest"), \
                 patch.object(reg_service.threading, "Thread"), \
                 patch("psutil.Process", return_value=Mock(create_time=Mock(return_value=1.0))), \
                 patch("backend.tasks.subprocess.Popen", return_value=proc):
                reg_service._launch(task, root, manifest, {"HF_ENDPOINT": "https://hf-mirror.com", "KEEP": "1"})
            self.assertEqual(task.environ.get("HF_ENDPOINT"), "https://hf-mirror.com")
            self.assertEqual(task.environ.get("KEEP"), "1")
            self.assertEqual(task.environ.get("PYTHONUNBUFFERED"), "1")
            reg_service._tasks.pop(task.task_id, None)


if __name__ == "__main__":
    unittest.main()
