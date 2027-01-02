import asyncio
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.core.realtime import RealtimeHub, RealtimeTaskRegistry, offer_realtime
from backend.monitor import monitor
from backend.server.routes import realtime


class RealtimeReplayTests(unittest.TestCase):
    def test_stopped_training_replay_expires_with_other_terminal_tasks(self):
        async def scenario():
            hub = RealtimeHub()
            with patch("backend.core.realtime.time.time", return_value=100):
                await hub.publish("task:train", "task.status", {"status": "STOPPED"})
            with patch("backend.core.realtime.time.time", return_value=701):
                await hub.prune()
            _, replay, _ = await hub.subscribe("task:train")
            self.assertEqual(replay, [])

        asyncio.run(scenario())

    def test_publish_during_subscribe_has_no_replay_gap_or_duplicate(self):
        async def scenario():
            hub = RealtimeHub()

            async def publish():
                for tick in range(24):
                    await hub.publish("task:train", "task.log", {"tick": tick})
                    await asyncio.sleep(0)

            async def subscribe():
                await asyncio.sleep(0)
                return await hub.subscribe("task:train")

            _, (queue, replay, resync) = await asyncio.gather(publish(), subscribe())
            events = replay + [queue.get_nowait() for _ in range(queue.qsize())]
            self.assertFalse(resync)
            self.assertEqual([event["seq"] for event in events], list(range(1, 25)))

        asyncio.run(scenario())

    def test_hardware_resume_uses_latest_sample_and_large_log_replay_resyncs_only_its_topic(self):
        hub = RealtimeHub()

        async def seed():
            for tick in range(90):
                await hub.publish("hardware", "hardware.sample", {"tick": tick})
                await hub.publish("task:train", "task.log", {"tick": tick})

        asyncio.run(seed())
        self.assertEqual(len(hub._history["hardware"]), 1)
        app = FastAPI()
        app.include_router(realtime.router)
        with patch.object(realtime, "realtime_hub", hub), TestClient(app) as client:
            with client.websocket_connect("/ws/realtime") as socket:
                socket.send_json({"op": "hello"})
                self.assertEqual(socket.receive_json()["op"], "ready")
                socket.send_json({"op": "subscribe", "topics": ["hardware"], "resume": {"hardware": 1}})
                sample = socket.receive_json()
                self.assertEqual((sample["topic"], sample["seq"]), ("hardware", 90))
                socket.send_json({"op": "subscribe", "topics": ["task:train"], "resume": {"task:train": 1}})
                marker = socket.receive_json()
                self.assertEqual(marker["op"], "resync_required")
                self.assertEqual(marker["topics"], ["task:train"])

    def test_connection_overflow_preserves_all_discarded_topics(self):
        queue = asyncio.Queue(maxsize=3)
        queue.put_nowait({"op": "event", "topic": "task:a"})
        queue.put_nowait({"op": "event", "topic": "task:b"})
        queue.put_nowait({"op": "resync_required", "topics": ["artifacts"]})
        offer_realtime(queue, {"op": "event", "topic": "hardware"})
        marker = queue.get_nowait()
        self.assertEqual(marker["topics"], ["artifacts", "task:a", "task:b"])
        self.assertEqual(queue.get_nowait()["topic"], "hardware")

    def test_subscribe_resume_zero_after_prune_replays_new_topic_without_resync(self):
        async def scenario():
            hub = RealtimeHub()
            with patch("backend.core.realtime.time.time", return_value=100):
                for tick in range(5):
                    await hub.publish("task:old", "task.progress", {"tick": tick})
                await hub.publish("task:old", "task.status", {"status": "FINISHED"})
            with patch("backend.core.realtime.time.time", return_value=701):
                await hub.prune()
            await hub.publish("task:new", "task.status", {"status": "CREATED"})
            await hub.publish("task:new", "task.progress", {"tick": 1})

            _, replay, resync = await hub.subscribe("task:new", resume_seq=0)
            self.assertFalse(resync)
            self.assertEqual([e["seq"] for e in replay], [7, 8])

            # Non-zero cursor predating the topic's start still forces resync.
            _, stale_replay, stale_resync = await hub.subscribe("task:new", resume_seq=3)
            self.assertTrue(stale_resync)
            self.assertEqual(stale_replay, [])

            # Once history actually evicts the first event, resume_seq=0 must resync.
            for tick in range(260):
                await hub.publish("task:new", "task.progress", {"tick": tick})
            _, evicted_replay, evicted_resync = await hub.subscribe("task:new", resume_seq=0)
            self.assertTrue(evicted_resync)
            self.assertEqual(evicted_replay, [])

        asyncio.run(scenario())

    def test_snapshot_to_server_subscribe_replays_tracked_task_with_zero_subscribers(self):
        async def scenario():
            hub = RealtimeHub()
            registry = RealtimeTaskRegistry(hub)
            cursors = await hub.cursors()
            with patch("backend.core.realtime.time.time", return_value=500.0):
                await registry.register("job-1", "tagger", lambda: {"status": "done", "total": 10, "current": 10})
                await registry.poll()
            _, replay, resync = await hub.subscribe("server", resume_seq=cursors.get("server", 0))
            self.assertFalse(resync)
            self.assertEqual([e["type"] for e in replay], ["server.tracked_task", "server.tracked_task"])
            self.assertEqual([e["payload"]["status"] for e in replay], ["CREATED", "FINISHED"])
            self.assertEqual(replay[-1]["payload"]["terminal_at"], 500.0)

        asyncio.run(scenario())

    def test_ws_ready_metadata_ping_id_echo_and_invalid_topics_guard(self):
        hub = RealtimeHub()
        app = FastAPI()
        app.include_router(realtime.router)
        with (
            patch.object(realtime, "realtime_hub", hub),
            patch.object(realtime, "_server_remote_env", return_value=True),
            patch.object(realtime, "_server_headless", return_value=True),
            patch.object(realtime, "_server_wsl", return_value=False),
            TestClient(app) as client,
        ):
            with client.websocket_connect("/ws/realtime") as socket:
                socket.send_json({"op": "hello"})
                ready = socket.receive_json()
                self.assertEqual(ready["op"], "ready")
                self.assertEqual(ready["server_platform"], realtime.sys.platform)
                self.assertIs(ready["server_remote_env"], True)
                self.assertIs(ready["server_headless"], True)
                self.assertIs(ready["server_wsl"], False)

                socket.send_json({"op": "ping", "ping_id": 7})
                pong_int = socket.receive_json()
                self.assertEqual(pong_int["op"], "pong")
                self.assertEqual(pong_int["ping_id"], 7)

                socket.send_json({"op": "ping", "ping_id": "abc"})
                self.assertEqual(socket.receive_json()["ping_id"], "abc")

                socket.send_json({"op": "ping", "ping_id": True})
                self.assertNotIn("ping_id", socket.receive_json())

                socket.send_json({"op": "ping"})
                self.assertNotIn("ping_id", socket.receive_json())

                # Malformed topics (non-list and unhashable items) must not crash the socket.
                socket.send_json({"op": "subscribe", "topics": "server"})
                err1 = socket.receive_json()
                self.assertEqual((err1["op"], err1["code"]), ("error", "invalid_topic"))

                socket.send_json({"op": "subscribe", "topics": [{"bad": 1}]})
                err2 = socket.receive_json()
                self.assertEqual((err2["op"], err2["code"]), ("error", "invalid_topic"))

                socket.send_json({"op": "unsubscribe", "topics": [{"bad": 1}]})
                socket.send_json({"op": "ping", "ping_id": 99})
                self.assertEqual(socket.receive_json()["ping_id"], 99)


class RealtimeServerEnvTests(unittest.TestCase):
    def test_server_env_detection_matrix(self):
        with patch.dict(realtime.os.environ, {}, clear=True), patch.object(realtime.os.path, "exists", return_value=False):
            with patch.object(realtime.sys, "platform", "win32"):
                self.assertFalse(realtime._server_wsl())
                self.assertFalse(realtime._server_headless())
                self.assertFalse(realtime._server_remote_env())

            with patch.object(realtime.sys, "platform", "linux"):
                # Headless Linux without markers.
                self.assertFalse(realtime._server_wsl())
                self.assertTrue(realtime._server_headless())
                self.assertFalse(realtime._server_remote_env())

            with patch.object(realtime.sys, "platform", "linux"), \
                 patch.dict(realtime.os.environ, {"DISPLAY": ":0"}, clear=True), \
                 patch.object(realtime.os.path, "exists", return_value=True):
                # Desktop Linux with DISPLAY is not headless, so fs markers do not force remote_env.
                self.assertFalse(realtime._server_headless())
                self.assertFalse(realtime._server_remote_env())

            with patch.object(realtime.sys, "platform", "linux"), \
                 patch.dict(realtime.os.environ, {"WSL_DISTRO_NAME": "Ubuntu"}, clear=True), \
                 patch.object(realtime.os.path, "exists", return_value=True):
                # WSL is not headless and fs markers do not force remote_env.
                self.assertTrue(realtime._server_wsl())
                self.assertFalse(realtime._server_headless())
                self.assertFalse(realtime._server_remote_env())

            with patch.object(realtime.sys, "platform", "linux"), \
                 patch.object(realtime.os.path, "exists", side_effect=lambda p: p == "/root/autodl-tmp"):
                self.assertTrue(realtime._server_headless())
                self.assertTrue(realtime._server_remote_env())

            with patch.object(realtime.sys, "platform", "linux"), \
                 patch.object(realtime.os.path, "exists", side_effect=lambda p: p == "/.dockerenv"):
                self.assertTrue(realtime._server_headless())
                self.assertTrue(realtime._server_remote_env())

            # Whitespace-only env vars must be ignored.
            with patch.object(realtime.sys, "platform", "win32"), \
                 patch.dict(realtime.os.environ, {"SSH_CONNECTION": "   ", "COLAB_GPU": "\t"}, clear=True):
                self.assertFalse(realtime._server_remote_env())

            # Cloud/SSH env vars including COLAB_GPU="0" trigger remote_env.
            for key, value in (
                ("SSH_CONNECTION", "1.2.3.4 1234 5.6.7.8 22"),
                ("SSH_TTY", "/dev/pts/0"),
                ("COLAB_RELEASE_TAG", "release-colab-2026"),
                ("COLAB_GPU", "0"),
                ("RUNPOD_POD_ID", "pod-1"),
                ("JUPYTER_SERVER_ROOT", "/workspace"),
            ):
                with self.subTest(key=key), \
                     patch.object(realtime.sys, "platform", "win32"), \
                     patch.dict(realtime.os.environ, {key: value}, clear=True):
                    self.assertTrue(realtime._server_remote_env())

    def test_http_state_and_snapshot_expose_server_metadata_and_server_now(self):
        async def scenario():
            with (
                patch.object(realtime.tm, "training_dump", return_value=[]),
                patch.object(realtime.tm, "regularization_active", return_value=False),
                patch.object(realtime, "_server_remote_env", return_value=True),
                patch.object(realtime, "_server_headless", return_value=False),
                patch.object(realtime, "_server_wsl", return_value=True),
                patch.object(realtime, "gpu_info", return_value={}),
                patch.object(realtime, "system_info", return_value={}),
                patch.object(realtime, "build_live_monitor_snapshot", new_callable=AsyncMock, return_value={}),
                patch.object(realtime.realtime_tasks, "snapshot", new_callable=AsyncMock, return_value=[]),
            ):
                state_resp = await realtime.realtime_state()
                snap_resp = await realtime.realtime_snapshot()

            for payload in (state_resp["data"], snap_resp["data"]):
                server = payload["server"]
                self.assertEqual(server["platform"], realtime.sys.platform)
                self.assertIs(server["remote_env"], True)
                self.assertIs(server["headless"], False)
                self.assertIs(server["wsl"], True)
            self.assertIsInstance(snap_resp["data"]["server_now"], float)
            self.assertGreaterEqual(snap_resp["data"]["server_now"], snap_resp["data"]["started_at"])

        asyncio.run(scenario())


class MonitorSamplingTests(unittest.IsolatedAsyncioTestCase):
    async def test_slow_training_read_does_not_delay_other_sampling_or_overlap(self):
        instance = monitor.TaskMonitor()
        instance._sample_interval = 0.01
        training_started, hardware_sampled, tracked_sampled = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def slow_read(_task_id):
            training_started.set()
            await asyncio.Event().wait()

        with (patch.object(monitor.tm, "training_dump", return_value=[{"id": "train", "status": "RUNNING"}]),
              patch.object(monitor.realtime_hub, "publish", new_callable=AsyncMock),
              patch.object(monitor.realtime_hub, "prune", new_callable=AsyncMock),
              patch.object(monitor.realtime_tasks, "poll", new_callable=AsyncMock, side_effect=tracked_sampled.set),
              patch.object(instance, "_collect_hardware", new_callable=AsyncMock, side_effect=hardware_sampled.set),
              patch.object(instance, "_collect_task_data", new_callable=AsyncMock, side_effect=slow_read) as read):
            await instance.start()
            tasks = list(instance._tasks)
            try:
                await asyncio.wait_for(training_started.wait(), 1)
                await asyncio.wait_for(hardware_sampled.wait(), 1)
                await asyncio.wait_for(tracked_sampled.wait(), 1)
                await asyncio.sleep(0.03)
                self.assertEqual(read.await_count, 1)
            finally:
                await instance.stop()
            self.assertTrue(all(task.done() for task in tasks))

    async def test_monitor_detail_does_not_read_the_tracked_task_snapshot(self):
        detail = {"detail": True}
        with (patch.object(realtime.tm, "training_dump", return_value=[]),
              patch.object(realtime, "build_live_monitor_snapshot", new_callable=AsyncMock, return_value=detail),
              patch.object(realtime.realtime_tasks, "snapshot", new_callable=AsyncMock) as tracked):
            result = await realtime.realtime_monitor_detail()
        self.assertEqual(result["data"]["monitor"], detail)
        tracked.assert_not_awaited()

    async def test_training_terminal_status_follows_the_final_data_read(self):
        instance = monitor.TaskMonitor()
        order = []

        async def collect(_task_id):
            order.append("final-data")

        async def publish(_topic, event_type, _payload):
            order.append(event_type)

        with (patch.object(monitor.tm, "training_dump", return_value=[{"id": "train", "status": "FINISHED"}]),
              patch.object(instance, "_collect_task_data", side_effect=collect),
              patch.object(monitor.realtime_hub, "publish", side_effect=publish)):
            await instance._check_all_tasks()
            await instance._check_all_tasks()
        self.assertEqual(order, ["final-data", "task.status", "server.tasks", "task.result"])

    async def test_collect_task_data_reads_tensorboard_before_publishing_progress_and_log(self):
        instance = monitor.TaskMonitor()
        order = []

        async def collect_tb(*_args, **_kwargs):
            order.append("tb-read-and-publish")

        async def publish(_topic, event_type, _payload):
            order.append(event_type)

        delta = {"lines": ["steps:  10%|#| 10/100 [00:10<01:30, 1.00s/it, avr_loss=0.1]"],
                 "offset": 0, "total": 1, "reset": False, "truncated": False}
        with (patch.object(monitor, "find_run_record_by_task_id", return_value=None),
              patch.object(monitor.tm, "get_task", return_value=None),
              patch.object(instance, "_read_log_delta", return_value=delta),
              patch.object(instance, "_collect_tb_incremental", side_effect=collect_tb),
              patch.object(instance, "_collect_artifact_update", new_callable=AsyncMock),
              patch.object(instance, "_update_console_progress"),
              patch.object(monitor.realtime_hub, "publish", side_effect=publish)):
            await instance._collect_task_data("task-sync")
        self.assertEqual(order, ["tb-read-and-publish", "task.progress", "task.log"])

    async def test_effective_sample_interval_offloads_on_change_and_ttl(self):
        instance = monitor.TaskMonitor()
        instance._sample_interval = 1.0
        loop_tid = threading.get_ident()
        seen: list[tuple[Path | None, int]] = []
        clock = [100.0]

        def fake_resolve(run_dir=None, *, default=1.0):
            seen.append((run_dir, threading.get_ident()))
            return 2.0 if run_dir is not None else default

        with patch.object(monitor, "resolve_monitor_interval", side_effect=fake_resolve), \
             patch.object(monitor, "time", SimpleNamespace(monotonic=lambda: clock[0], time=time.time)):
            self.assertEqual(await instance._effective_sample_interval(), 1.0)
            self.assertEqual(await instance._effective_sample_interval(), 1.0)
            self.assertEqual(len(seen), 1)

            # Changing _active_run_dir triggers a threaded refresh immediately.
            run_a = Path("output/run_a")
            instance._active_run_dir = run_a
            self.assertEqual(await instance._effective_sample_interval(), 2.0)
            self.assertEqual(len(seen), 2)

            # Advancing past TTL triggers another threaded refresh.
            clock[0] += instance._INTERVAL_REFRESH_TTL + 1.0
            self.assertEqual(await instance._effective_sample_interval(), 2.0)
            self.assertEqual(len(seen), 3)

        for _, tid in seen:
            self.assertNotEqual(tid, loop_tid)

    async def test_collect_artifact_update_uses_bypass_ttl_and_lightweight_preview_signature(self):
        instance = monitor.TaskMonitor()
        record = {"artifact_available": True, "artifact_path": "output/demo", "run_dir": "output/demo"}
        preview_v1 = [{
            "path": "sample/a.png", "version": "100-10",
            "sample": {
                "metadata_version": "mv1", "metadata_source": "recorded",
                "sample_origin": "scheduled", "prompt_label": "Prompt 1",
                "params": {"prompt": "hi"},
            },
        }]
        preview_v2 = [{
            "path": "sample/a.png", "version": "100-10",
            "sample": {
                "metadata_version": "mv2", "metadata_source": "recorded",
                "sample_origin": "scheduled", "prompt_label": "Prompt 1",
                "params": {"prompt": "hi"},
            },
        }]
        # Same metadata_version, but delayed manual command completion / epoch_loss update.
        preview_v3 = [{
            "path": "sample/a.png", "version": "100-10",
            "sample": {
                "metadata_version": "mv2", "metadata_source": "recorded",
                "sample_origin": "manual", "prompt_label": "a cute cat",
                "params": {"prompt": "a cute cat"},
                "epoch_loss": {"value": 0.123, "epoch": 1},
            },
        }]
        preview_calls: list[tuple] = []

        def fake_previews(root, limit, force_refresh, run_dir, *, bypass_ttl=False):
            preview_calls.append((force_refresh, bypass_ttl))
            if len(preview_calls) <= 2:
                return preview_v1
            if len(preview_calls) <= 4:
                return preview_v2
            return preview_v3

        outputs = {"count": 1, "models": [], "image_count": 1}
        clock = [10.0]

        def next_tick() -> float:
            clock[0] += 10.0
            return clock[0]

        with (
            patch.object(monitor.realtime_hub, "subscriber_count", new_callable=AsyncMock, return_value=1),
            patch.object(monitor.realtime_hub, "publish", new_callable=AsyncMock) as publish,
            patch.object(monitor.tm, "get_task", return_value=None),
            patch.object(monitor, "read_output_summary", return_value=outputs),
            patch.object(monitor, "newest_previews", side_effect=fake_previews),
            patch.object(monitor, "time", SimpleNamespace(monotonic=next_tick, time=time.time)),
        ):
            # Two consecutive polls stabilize signature and publish once.
            await instance._collect_artifact_update("t1", record)
            await instance._collect_artifact_update("t1", record)
            self.assertEqual(publish.await_count, 1)
            self.assertEqual(instance._last_artifact_signature["t1"][3], (monitor._preview_signature_item(preview_v1[0]),))

            # Metadata version change is detected via the lightweight tuple signature.
            await instance._collect_artifact_update("t1", record)
            await instance._collect_artifact_update("t1", record)
            self.assertEqual(publish.await_count, 2)
            self.assertTrue(publish.await_args.args[2]["previews_changed"])
            self.assertEqual(instance._last_artifact_signature["t1"][3], (monitor._preview_signature_item(preview_v2[0]),))

            # Same metadata_version with manual origin / prompt / epoch_loss update must still publish.
            await instance._collect_artifact_update("t1", record)
            await instance._collect_artifact_update("t1", record)
            self.assertEqual(publish.await_count, 3)
            self.assertTrue(publish.await_args.args[2]["previews_changed"])
            self.assertEqual(instance._last_artifact_signature["t1"][3], (monitor._preview_signature_item(preview_v3[0]),))

        # Auto-polling must never pass force_refresh=True.
        self.assertTrue(all(force_refresh is False for force_refresh, _ in preview_calls))
