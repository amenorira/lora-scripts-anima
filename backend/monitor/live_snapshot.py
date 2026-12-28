"""Assemble monitor snapshots independently of HTTP and WebSocket routes."""
from __future__ import annotations

import asyncio
from pathlib import Path

from backend.monitor.artifacts import newest_previews, read_output_summary
from backend.monitor.dataset_diagnostics import has_dataset_diagnostics
from backend.monitor.log_files import LiveRunLog, extract_log_meta, find_run_log_path, read_log_slice
from backend.monitor.monitor import task_monitor
from backend.monitor.run_control import read_object, reported_progress
from backend.monitor.run_registry import find_run_record_by_task_id, read_run_config
from backend.monitor.training import (
    extract_train_params,
    has_activity_clear,
    has_training_loop_started,
    parse_activity_update,
    parse_log_progress,
    read_tensorboard_loss,
)


STATE_LABELS = {
    "RUNNING": "Training / 训练中",
    "FINISHED": "Finished / 已完成",
    "TERMINATED": "Terminated / 已终止",
    "CREATED": "Pending / 等待启动",
}


def read_run_log_progress(run_path: Path, limit: int, live: LiveRunLog | None = None) -> dict:
    """Share normalized tail rows and progress between live and historical detail."""
    page = read_log_slice(find_run_log_path(run_path), limit=limit, tail=True, live=live)
    native = reported_progress(read_object(run_path / "log" / ".run-control" / "status.json"))
    return {
        "log_total": page["total"],
        "log_lines": page["lines"],
        **extract_log_meta(page, prefix="log_"),
        **parse_log_progress(page["lines"], native),
    }


async def build_live_monitor_snapshot(
    *,
    tasks: list[dict],
    detail: bool = True,
    preview_limit: int = 36,
) -> dict:
    """Bootstrap live state; compact snapshots skip disk-heavy detail reads."""
    active_statuses = {"CREATED", "RUNNING"}
    active = next((item for item in reversed(tasks) if item.get("status") in active_statuses), None)
    active_task_id = active.get("id", "") if active else ""
    live_log = task_monitor.live_log(active_task_id) if detail and active and active["status"] == "RUNNING" else None
    record = await asyncio.to_thread(find_run_record_by_task_id, active_task_id) if active_task_id else None
    run_path = Path(record["run_path"]) if record else None
    artifact_path = Path(record["artifact_path"]) if record else None

    # A restarted backend must not revive an unowned run from disk.
    active_status = active.get("status", "UNKNOWN") if active else ""
    effective_preview_limit = 0 if preview_limit == 0 else max(1, min(preview_limit, 300))
    need_active_detail = bool(active and detail)

    async def _noop(value):
        return value

    (
        tb_loss,
        has_diag,
        output_summary,
        train_config,
        previews,
        log_progress,
    ) = await asyncio.gather(
        asyncio.to_thread(read_tensorboard_loss, downsample_to=500, run_dir=str(run_path)) if detail and run_path else _noop([]),
        asyncio.to_thread(has_dataset_diagnostics, run_path) if detail and run_path else _noop(False),
        asyncio.to_thread(read_output_summary, str(artifact_path)) if need_active_detail and record and record["artifact_available"] else _noop(None),
        asyncio.to_thread(read_run_config, run_path) if need_active_detail and run_path else _noop({}),
        asyncio.to_thread(
            newest_previews,
            str(artifact_path) if record and record["artifact_available"] else None,
            effective_preview_limit, False, record["run_dir"] if record else "",
        ) if need_active_detail else _noop(None),
        asyncio.to_thread(read_run_log_progress, run_path, 1000, live_log) if live_log and run_path else _noop(None),
    )

    result = {
        "gpu": None, "system": None, "tensorboard_loss": tb_loss, "detail": detail,
        "state": "IDLE", "state_label": "Idle / 空闲",
        "step": 0, "total_steps": 0, "percent": 0, "loss": None, "lr": None,
        "epoch": None, "steps_per_epoch": None, "eta": None, "speed": None,
        "has_error": False, "error_msg": None,
        "sampling": None, "activity": None, "non_fatal_warning": None,
        "run_dir": record["run_dir"] if record else "",
        "gpu_processes": record.get("gpu_processes") if record else None,
        "output_dir": record["run_dir"] if record else "",
        "artifact_dir": record["artifact_dir"] if record else "",
        "artifact_available": bool(record and record["artifact_available"]),
        "artifact_external": bool(record and record["artifact_external"]),
        "preview_enabled": record["preview_enabled"] if record else None,
        "log_timestep_loss": (record.get("extra") or {}).get("log_timestep_loss") if record else None,
        "has_dataset_diagnostics": has_diag,
        "log_total": 0, "output_count": 0,
    }
    if not active:
        return result

    result["active_task"] = active
    result["state"] = active_status
    result["state_label"] = STATE_LABELS.get(active_status, active_status)
    result["all_tasks"] = [task for task in tasks if task.get("status") in active_statuses]
    if not detail:
        return result

    if output_summary is not None:
        result["output_count"] = output_summary["count"]
    # Zero explicitly requests all compact metadata; image bytes load separately.
    result["previews"] = previews
    result["training_profile"] = train_config.get("model_train_type") or ((record or {}).get("extra") or {}).get("profile_id", "")
    result["train_params"] = extract_train_params(train_config, result["training_profile"])
    if log_progress is not None:
        result.update(log_progress)
    if active_status == "RUNNING":
        latest = task_monitor.latest_progress(active_task_id)
        result["sampling"] = latest.get("sampling")
        if latest.get("steps_per_epoch") and not result.get("steps_per_epoch"):
            result["steps_per_epoch"] = latest.get("steps_per_epoch")
        if "activity" in latest:
            result["activity"] = latest.get("activity")
        elif result.get("sampling") is None:
            log_lines = (log_progress or {}).get("log_lines") or []
            compiled = bool(train_config.get("compile") or train_config.get("torch_compile"))
            parsed_act = parse_activity_update(
                log_lines,
                compiled=compiled,
            )
            if parsed_act is None and not (isinstance(result.get("step"), int) and result["step"] > 0):
                if has_activity_clear(log_lines):
                    parsed_act = None
                elif has_training_loop_started(log_lines):
                    parsed_act = {"phase": "compiling" if compiled else "warming_up", "current": None, "total": None, "percent": None, "unit": ""}
                else:
                    parsed_act = {"phase": "starting", "current": None, "total": None, "percent": None, "unit": ""}
            result["activity"] = parsed_act
        if "non_fatal_warning" in latest:
            result["non_fatal_warning"] = latest.get("non_fatal_warning")
    elif active_status == "CREATED":
        result["activity"] = {"phase": "starting", "current": None, "total": None, "percent": None, "unit": ""}
    return result
