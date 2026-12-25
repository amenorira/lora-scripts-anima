"""In-memory realtime transport shared by WebSocket clients.

The application deliberately keeps this layer independent from deployment
topology.  It only deals with small JSON events produced inside this FastAPI
process; files and all request/response operations stay on HTTP.
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 1
SERVER_INSTANCE_ID = uuid.uuid4().hex
SERVER_STARTED_AT = time.time()

_MAX_HISTORY_EVENTS = 256
_MAX_HISTORY_BYTES = 5 * 1024 * 1024
_MAX_TOTAL_HISTORY_BYTES = 32 * 1024 * 1024
_MAX_TERMINAL_TOPICS = 128
_MAX_SUBSCRIBER_QUEUE = 64
_TERMINAL_TASK_TTL = 600.0
_TERMINAL_TASK_STATUSES = {"FINISHED", "FAILED", "TERMINATED", "STOPPED"}
_SERVER_TRACKED_DATA_KEYS = (
    "model_id",
    "model_path",
    "resolved_path",
    "completed",
    "total",
    "excluded",
    "step",
    "steps",
    "current",
    "done",
    "success",
    "stage",
    "phase",
    "error",
)
_SERVER_TRACKED_PROGRESS_KEYS = (
    "filename",
    "downloaded",
    "assembled",
    "total",
    "speed",
    "percent",
    "file_index",
    "file_total",
    "file_count",
    "stage",
    "phase",
    "current",
    "completed",
    "step",
    "steps",
)
_SERVER_TRACKED_RESULT_KEYS = ("save_to", "resolved_save_to")
_MAX_TASK_LOG_ITEMS = 100
_MAX_TASK_LOG_CHARS = 48 * 1024
_MAX_TASK_PAYLOAD_BYTES = 64 * 1024


def task_topic(task_id: str) -> str:
    """Return the canonical realtime topic for any long-running task."""
    return f"task:{task_id}"


def offer_realtime(queue: asyncio.Queue, event: dict) -> None:
    """Replace an overflowed batch with a resync marker and the newest event."""
    # Both queue operations run synchronously on the owning event loop.
    if queue.full():
        dropped_topics: set[str] = set()
        global_resync = False
        while not queue.empty():
            dropped = queue.get_nowait()
            if dropped.get("op") == "event":
                dropped_topic = dropped.get("topic")
                if dropped_topic:
                    dropped_topics.add(dropped_topic)
                else:
                    global_resync = True
            elif dropped.get("op") == "resync_required":
                affected = dropped.get("topics") or []
                if affected:
                    dropped_topics.update(affected)
                else:
                    global_resync = True
        if global_resync or dropped_topics:
            queue.put_nowait({"op": "resync_required", "topics": [] if global_resync else sorted(dropped_topics),
                              "reason": "slow_consumer", "server_instance_id": SERVER_INSTANCE_ID})
    queue.put_nowait(event)


def _json_size(value: dict[str, Any]) -> int:
    try:
        return len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"))
    except Exception:
        return 0


def _compact_task_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Keep third-party task snapshots safe for a small JSON realtime frame.

    Existing job implementations keep their useful in-memory logs unchanged;
    this transport adapter sends only their newest bounded tail.  It applies to
    both WebSocket events and the bootstrap snapshot so a stalled remote link
    never receives an unbounded installation/tagging log in one response.
    """
    result = dict(snapshot)
    truncated = False
    for key in ("log", "logs", "lines"):
        value = result.get(key)
        if isinstance(value, list):
            values = value[-_MAX_TASK_LOG_ITEMS:]
            compacted = []
            for item in values:
                if isinstance(item, dict):
                    compacted.append(item)
                    continue
                text = str(item)
                if len(text) > 4096:
                    text = text[-4096:]
                    truncated = True
                compacted.append(text)
            if len(value) != len(compacted):
                truncated = True
            result[key] = compacted
        elif isinstance(value, str) and len(value) > _MAX_TASK_LOG_CHARS:
            result[key] = value[-_MAX_TASK_LOG_CHARS:]
            truncated = True
    if _json_size(result) > _MAX_TASK_PAYLOAD_BYTES:
        # Trim oversized diagnostics to scalar task identity and progress fields.
        # Mark that part of the payload was omitted.
        retained: dict[str, Any] = {}
        for key, value in result.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                text = value[-4096:] if isinstance(value, str) and len(value) > 4096 else value
                retained[key] = text
            elif key in {"progress", "error", "error_detail"} and isinstance(value, dict):
                retained[key] = {
                    nested_key: nested_value
                    for nested_key, nested_value in value.items()
                    if isinstance(nested_value, (str, int, float, bool)) or nested_value is None
                }
        result = retained
        truncated = True
    if truncated:
        result["realtime_truncated"] = True
    return copy.deepcopy(result)


def _is_summary_scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool)) or value is None


def _server_tracked_summary(payload: dict[str, Any]) -> dict[str, Any]:
    """Project a tracked-task payload into a compact summary for the ``server`` topic."""
    raw_data = payload.get("data")
    data: dict[str, Any] = {}
    if isinstance(raw_data, dict):
        for key in _SERVER_TRACKED_DATA_KEYS:
            if key in raw_data and _is_summary_scalar(raw_data[key]):
                data[key] = raw_data[key]
        raw_progress = raw_data.get("progress")
        if isinstance(raw_progress, dict):
            progress = {
                key: raw_progress[key]
                for key in _SERVER_TRACKED_PROGRESS_KEYS
                if key in raw_progress and _is_summary_scalar(raw_progress[key])
            }
            if progress:
                data["progress"] = progress
        raw_result = raw_data.get("result")
        if isinstance(raw_result, dict):
            result = {
                key: raw_result[key]
                for key in _SERVER_TRACKED_RESULT_KEYS
                if key in raw_result and _is_summary_scalar(raw_result[key])
            }
            if result:
                data["result"] = result
    summary: dict[str, Any] = {
        "task_id": payload["task_id"],
        "kind": payload["kind"],
        "status": payload["status"],
        "data": data,
    }
    if "terminal_at" in payload and payload["terminal_at"] is not None:
        summary["terminal_at"] = payload["terminal_at"]
    return summary


class RealtimeHub:
    """Topic fan-out with bounded event replay.

    Events are process-local. When ``SERVER_INSTANCE_ID`` changes, clients
    must request a fresh snapshot. All state changes run without suspension
    on the server's event loop.
    """

    def __init__(self) -> None:
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = defaultdict(set)
        self._history: dict[str, deque[dict[str, Any]]] = defaultdict(deque)
        self._history_sizes: dict[str, deque[int]] = defaultdict(deque)
        self._history_bytes: dict[str, int] = defaultdict(int)
        self._next_seq: dict[str, int] = defaultdict(int)
        self._topic_start_seq: dict[str, int] = {}
        self._terminal_topics: dict[str, float] = {}
        self._sequence_floor = 0

    def _prune(self) -> None:
        """Live subscriptions keep their sequence."""
        now = time.time()
        removable = [(topic, ended) for topic, ended in self._terminal_topics.items()
                     if not self._subscribers.get(topic)]
        removable.sort(key=lambda item: item[1])
        overflow = max(0, len(removable) - _MAX_TERMINAL_TOPICS)
        for index, (topic, ended) in enumerate(removable):
            if index >= overflow and now - ended <= _TERMINAL_TASK_TTL:
                continue
            self._sequence_floor = max(self._sequence_floor, self._next_seq.pop(topic, 0))
            self._topic_start_seq.pop(topic, None)
            self._history.pop(topic, None)
            self._history_sizes.pop(topic, None)
            self._history_bytes.pop(topic, None)
            self._terminal_topics.pop(topic, None)

    async def prune(self) -> None:
        self._prune()

    def mark_terminal(self, topic: str, ended_at: float | None = None) -> None:
        """Record a task topic as terminal so ``_prune`` can reclaim it after TTL."""
        if not topic.startswith("task:"):
            return
        if topic not in self._next_seq and topic not in self._history:
            return
        self._terminal_topics.setdefault(topic, time.time() if ended_at is None else ended_at)
        if len(self._terminal_topics) > _MAX_TERMINAL_TOPICS:
            self._prune()

    def publish_nowait(self, topic: str, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Publish one canonical event synchronously without blocking a producer."""
        emitted_at = time.time()
        seq = self._next_seq.get(topic, self._sequence_floor) + 1
        self._next_seq[topic] = seq
        self._topic_start_seq.setdefault(topic, seq)
        event: dict[str, Any] = {
            "op": "event",
            "topic": topic,
            "seq": seq,
            "type": event_type,
            "emitted_at": emitted_at,
            "payload": payload,
        }
        history = self._history[topic]
        sizes = self._history_sizes[topic]
        event_size = _json_size(event)
        history.append(event)
        sizes.append(event_size)
        self._history_bytes[topic] += event_size
        while history and (
            len(history) > (1 if topic == "hardware" else _MAX_HISTORY_EVENTS)
            or self._history_bytes[topic] > _MAX_HISTORY_BYTES
        ):
            history.popleft()
            self._history_bytes[topic] -= sizes.popleft()

        if topic.startswith("task:") and event_type in {"task.status", "task.result"}:
            if payload.get("status") in _TERMINAL_TASK_STATUSES:
                self._terminal_topics.setdefault(topic, emitted_at)
                if len(self._terminal_topics) > _MAX_TERMINAL_TOPICS:
                    self._prune()
            else:
                self._terminal_topics.pop(topic, None)

        # Enforce capacity at its only growth point; the monitor owns TTL scans.
        total = sum(self._history_bytes.values())
        if total > _MAX_TOTAL_HISTORY_BYTES:
            for oldest_topic in sorted(self._history, key=lambda key: self._history[key][0]["emitted_at"] if self._history[key] else emitted_at):
                history = self._history[oldest_topic]
                sizes = self._history_sizes[oldest_topic]
                while history and total > _MAX_TOTAL_HISTORY_BYTES:
                    history.popleft()
                    size = sizes.popleft()
                    self._history_bytes[oldest_topic] -= size
                    total -= size

        subscribers = list(self._subscribers.get(topic, ()))

        for queue in subscribers:
            offer_realtime(queue, event)
        return event

    async def publish(self, topic: str, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Publish one canonical event without ever blocking a producer."""
        return self.publish_nowait(topic, event_type, payload)

    async def subscribe(
        self,
        topic: str,
        resume_seq: int = 0,
    ) -> tuple[asyncio.Queue[dict[str, Any]], list[dict[str, Any]], bool]:
        """Subscribe and return ``(queue, replay, resync_required)``."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=_MAX_SUBSCRIBER_QUEUE)
        try:
            resume_seq = max(0, int(resume_seq))
        except (TypeError, ValueError):
            resume_seq = 0

        history = self._history.get(topic, deque())
        latest_seq = self._next_seq.get(topic, 0)
        start_seq = self._topic_start_seq.get(topic, 1)
        replay: list[dict[str, Any]] = []
        resync_required = bool(resume_seq and not latest_seq)

        if latest_seq:
            if resume_seq > latest_seq:
                resync_required = True
            elif topic == "hardware" and history:
                # Hardware is a latest-value stream; intermediate samples
                # are not needed to reconstruct the current display.
                replay = [history[-1]] if latest_seq > resume_seq else []
            elif history:
                oldest_seq = history[0]["seq"]
                if resume_seq == 0 and oldest_seq == start_seq:
                    replay = list(history)
                elif resume_seq < oldest_seq - 1:
                    resync_required = True
                else:
                    replay = [event for event in history if event["seq"] > resume_seq]
            elif latest_seq > resume_seq:
                resync_required = True

        self._subscribers[topic].add(queue)
        return queue, replay, resync_required

    async def unsubscribe(self, topic: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        subscribers = self._subscribers.get(topic)
        if not subscribers:
            return
        subscribers.discard(queue)
        if not subscribers:
            self._subscribers.pop(topic, None)

    async def subscriber_count(self, topic: str) -> int:
        return len(self._subscribers.get(topic, ()))

    async def cursors(self) -> dict[str, int]:
        """Return the latest sequence for every topic in this process.

        Bootstrap captures these cursors before reading state. The browser
        uses them to replay events with later sequence numbers.
        """
        return dict(self._next_seq)


def _normalize_status(snapshot: dict[str, Any]) -> str:
    """Map heterogeneous in-process job state fields to one task status set."""
    raw = str(snapshot.get("status") or "").strip().lower()
    if raw in {"running", "installing", "downloading", "loading"}:
        return "RUNNING"
    if raw in {"done", "finished", "success", "completed"}:
        return "FINISHED"
    if raw in {"cancelled", "terminated", "stopped"}:
        return "TERMINATED"
    if raw in {"error", "failed", "failure"}:
        return "FAILED"
    if snapshot.get("done"):
        if snapshot.get("success") is False or snapshot.get("returncode") not in (None, 0):
            return "FAILED"
        return "FINISHED"
    if raw in {"created", "pending", "queued", "idle", ""}:
        return "CREATED"
    return "RUNNING"


@dataclass
class _TrackedTask:
    task_id: str
    kind: str
    snapshot_provider: Callable[[], dict[str, Any]]
    on_expire: Callable[[], None] | None = None
    last_status: str | None = None
    last_signature: str | None = None
    last_server_signature: str | None = None
    terminal_at: float | None = None
    terminal_payload: dict[str, Any] | None = None

    async def read_payload(self) -> dict[str, Any] | None:
        if self.terminal_payload is not None:
            return copy.deepcopy(self.terminal_payload)
        try:
            data = _compact_task_snapshot(await asyncio.to_thread(self.snapshot_provider))
        except Exception:
            logger.debug("Realtime task snapshot failed: %s", self.task_id, exc_info=True)
            return None
        return {
            "task_id": self.task_id,
            "kind": self.kind,
            "status": _normalize_status(data),
            "data": data,
        }


class RealtimeTaskRegistry:
    """Bridges existing in-memory long-job progress objects into realtime.

    Job implementations remain unchanged and do not need to know how clients
    are connected.  The monitor polls their already-existing in-memory status
    once per second and emits only changed snapshots.
    """

    def __init__(self, hub: RealtimeHub) -> None:
        self._hub = hub
        self._tasks: dict[str, _TrackedTask] = {}

    async def _publish_server_tracked(
        self,
        tracked: _TrackedTask,
        payload: dict[str, Any],
        *,
        force: bool = False,
    ) -> None:
        summary = _server_tracked_summary(payload)
        signature = json.dumps(summary, ensure_ascii=False, sort_keys=True, default=str)
        if not force and signature == tracked.last_server_signature:
            return
        tracked.last_server_signature = signature
        await self._hub.publish("server", "server.tracked_task", summary)

    async def register(
        self,
        task_id: str,
        kind: str,
        snapshot_provider: Callable[[], dict[str, Any]],
        *,
        on_expire: Callable[[], None] | None = None,
    ) -> None:
        tracked = _TrackedTask(task_id, kind, snapshot_provider, on_expire)
        self._tasks[task_id] = tracked
        initial_payload = {"task_id": task_id, "kind": kind, "status": "CREATED", "data": {}}
        await self._hub.publish(
            task_topic(task_id),
            "task.status",
            initial_payload,
        )
        await self._publish_server_tracked(tracked, initial_payload)

    async def poll(self) -> None:
        tasks = list(self._tasks.values())

        for tracked in tasks:
            if tracked.terminal_at is not None:
                if time.time() - tracked.terminal_at > _TERMINAL_TASK_TTL:
                    if self._tasks.get(tracked.task_id) is not tracked:
                        continue
                    del self._tasks[tracked.task_id]
                    if tracked.on_expire:
                        await asyncio.to_thread(tracked.on_expire)
                continue
            payload = await tracked.read_payload()
            if payload is None or self._tasks.get(tracked.task_id) is not tracked:
                continue
            status = payload["status"]
            topic = task_topic(tracked.task_id)
            if status in _TERMINAL_TASK_STATUSES:
                observed_at = time.time()
                terminal_payload = copy.deepcopy(payload)
                terminal_payload["terminal_at"] = observed_at
                tracked.terminal_at = observed_at
                tracked.terminal_payload = terminal_payload
                tracked.last_status = status
                await self._hub.publish(topic, "task.status", copy.deepcopy(terminal_payload))
                await self._publish_server_tracked(tracked, terminal_payload, force=True)
                continue
            signature = json.dumps(payload["data"], ensure_ascii=False, sort_keys=True, default=str)
            if status != tracked.last_status:
                await self._hub.publish(topic, "task.status", payload)
                await self._publish_server_tracked(tracked, payload)
            elif signature != tracked.last_signature:
                await self._hub.publish(topic, "task.progress", payload)
                await self._publish_server_tracked(tracked, payload)
            tracked.last_status = status
            tracked.last_signature = signature

    def unregister(self, *task_ids: str) -> None:
        for task_id in task_ids:
            tracked = self._tasks.pop(task_id, None)
            if tracked is None or tracked.terminal_at is not None:
                continue
            now = time.time()
            self._hub.mark_terminal(task_topic(task_id), now)
            summary = _server_tracked_summary({
                "task_id": tracked.task_id,
                "kind": tracked.kind,
                "status": "CANCELLED",
                "data": {},
                "terminal_at": now,
            })
            self._hub.publish_nowait("server", "server.tracked_task", summary)

    async def snapshot(self) -> list[dict[str, Any]]:
        tasks = list(self._tasks.values())

        result: list[dict[str, Any]] = []
        for tracked in tasks:
            payload = await tracked.read_payload()
            if payload is not None:
                result.append(payload)
        return result


realtime_hub = RealtimeHub()
realtime_tasks = RealtimeTaskRegistry(realtime_hub)
