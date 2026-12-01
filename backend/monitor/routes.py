"""
训练监控 API 路由

  GET  /api/monitor/history        — 历史训练记录
  GET  /api/monitor/run-detail     — 指定训练的图表 + 日志 + 配置
  GET  /api/monitor/log-slice      — 完整训练日志分页读取
  GET  /api/monitor/log-download   — 下载完整训练日志
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
from ipaddress import ip_address
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from backend.monitor.run_control import ControlRequest, saved_training_state

from backend.monitor.training import (
    read_tensorboard_loss,
    extract_train_params,
)
from backend.monitor.artifacts import (
    newest_previews, list_output_files, read_output_summary,
)
from backend.monitor.checkpoints import enrich_model_files_with_loss
from backend.monitor.dataset_diagnostics import (
    analyze_dataset_diagnostics,
    has_dataset_diagnostics,
    read_dataset_diagnostic_image,
)
from backend.training.checkpoint_state import is_distributed_state_member
from backend.monitor.history import scan_history, summarize_run_config
from backend.monitor.log_files import find_run_log_path, find_train_log_path, read_log_slice
from backend.monitor.live_snapshot import read_run_log_progress
from backend.monitor.monitor import task_monitor
from backend.monitor.run_registry import (
    read_run_config,
    find_run_record_by_task_id,
    load_run_record,
    mark_run_deleted,
    RunDeletionError,
    normalize_run_status,
    resolve_artifact_file,
    resolve_internal_run_dir,
    reusable_prompt_file,
)
from backend.training.config.training_config import (
    MAX_TRAINING_CONFIG_BYTES,
    TRAINING_CONFIG_NAME,
    TrainingConfigError,
    extract_training_form,
    parse_training_config_text,
)
from backend.tasks import tm
from backend.training.config.config_import import infer_training_profile, import_native_training_form
from backend.utils.file_io import is_link_or_junction, read_text

router = APIRouter()

# run-detail 仅回传日志尾部行数（与前端 LOG.MAX_LINES 对齐）；完整日志经
# /monitor/log-slice 分页拉取，避免大日志全量回传撑爆响应。
_LOG_DETAIL_TAIL_LINES = 5000


def _read_train_result(run_dir_path: Path, *, allow_mtime_fallback: bool = True) -> dict | None:
    """读取 run 目录的 result.json；缺失或损坏时返回 None。"""
    result_file = run_dir_path / "result.json"
    if not result_file.exists():
        return None
    try:
        result = json.loads(result_file.read_text(encoding="utf-8"))
        if not isinstance(result, dict):
            return None
        if (
            allow_mtime_fallback
            and not result.get("ended_at")
            and normalize_run_status(result.get("status")) != "unknown"
        ):
            result["ended_at"] = datetime.fromtimestamp(
                result_file.stat().st_mtime, timezone.utc
            ).isoformat(timespec="seconds")
        return result
    except Exception:
        return None


def _resolve_run_record(run_dir: str = "", task_id: str = "") -> dict | None:
    if run_dir:
        return load_run_record(run_dir)
    if task_id:
        return find_run_record_by_task_id(task_id)
    return None


def _resolve_monitor_log_path(run_dir: str = "", task_id: str = "") -> Path | None:
    """仅通过已登记的内部运行目录定位日志。"""
    record = _resolve_run_record(run_dir, task_id)
    if not record:
        return None
    run_path = Path(record["run_path"])
    if task_id:
        return find_train_log_path(task_id, run_path)
    return find_run_log_path(run_path)


@router.get("/monitor/loss")
async def monitor_loss(run_dir: str = Query("")):
    record = await asyncio.to_thread(load_run_record, run_dir) if run_dir else None
    if run_dir and record is None:
        return {"status": "success", "data": []}
    data = await asyncio.to_thread(
        read_tensorboard_loss,
        run_dir=str(record["run_path"]) if record else None,
    )
    return {"status": "success", "data": data}


@router.get("/monitor/previews")
async def monitor_previews(
    task_id: str = Query(""),
    run_dir: str = Query(""),
    refresh: int = Query(0),
    # 0 means the complete metadata list. Media bytes are never included here.
    limit: int = Query(0, ge=0),
):
    record = await asyncio.to_thread(_resolve_live_record, task_id, run_dir)
    output_dir = str(record["artifact_path"]) if record and record["artifact_available"] else None
    data = await asyncio.to_thread(
        newest_previews,
        output_dir,
        limit,
        bool(refresh),
        record["run_dir"] if record else "",
    )
    return {
        "status": "success",
        "data": data,
        "meta": {
            "artifact_dir": record["artifact_dir"] if record else "",
            "artifact_available": bool(record and record["artifact_available"]),
            "preview_enabled": record["preview_enabled"] if record else None,
        },
    }


def _resolve_live_record(task_id: str = "", run_dir: str = "") -> dict | None:
    """通过内部 run_dir 或活动 task_id 定位运行记录。"""
    if run_dir:
        return load_run_record(run_dir)
    tid = task_id or ""
    if not tid:
        tasks = tm.training_dump()
        for t in reversed(tasks):
            if t.get("status") == "RUNNING":
                tid = t.get("id", "")
                break
    return find_run_record_by_task_id(tid) if tid else None


@router.get("/monitor/control/{task_id}")
async def training_control_state(task_id: str, prompts: bool = False):
    task = tm.get_task(task_id)
    if task is None or task.control is None:
        return {"state": None, "allowed": [], "command": None}
    return await asyncio.to_thread(task.control.view, prompts=prompts)


@router.post("/monitor/control/{task_id}")
async def training_control_command(task_id: str, request: ControlRequest):
    task = tm.get_task(task_id)
    item = task.snapshot() if task else {}
    if item.get("kind", "training") != "training" or item.get("status") not in ("CREATED", "RUNNING"):
        raise HTTPException(409, "unavailable")
    if request.action == "force":
        await asyncio.to_thread(task.terminate)
        return {"state": "terminating", "allowed": [], "command": None}
    if not task.control or task.stop_requested or item["status"] != "RUNNING":
        raise HTTPException(409, "unavailable")
    try:
        return await asyncio.to_thread(task.control.submit, request, task.environ)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/monitor/history")
async def monitor_history(refresh: bool = False):
    """训练记录：运行中任务 + 历史训练记录"""
    history = await asyncio.to_thread(scan_history, refresh=refresh)

    # 获取当前运行中任务
    tasks = tm.training_dump()
    active_ids = {task.get("id") for task in tasks if task.get("status") in {"CREATED", "RUNNING"}}
    history = [item for item in history if not item.get("task_id") or item["task_id"] not in active_ids]
    running = next(
        (task for task in reversed(tasks) if task.get("status") in {"CREATED", "RUNNING"}),
        None,
    )

    # 仅为当前活跃任务补充训练参数与进度摘要；终态任务由 history 列表负责展示。
    if running:
        running = dict(running)
        task_id = running.get("id", "")
        record = await asyncio.to_thread(find_run_record_by_task_id, task_id)
        train_config = await asyncio.to_thread(read_run_config, record["run_path"]) if record else {}
        summary = summarize_run_config(train_config, record)
        running["name"] = train_config.get("output_name") or (Path(record["run_path"]).name if record else "")
        running["model"] = summary["model"]
        running["lr"] = summary["lr"]
        running["dim"] = summary["dim"]
        running["alpha"] = summary["alpha"]
        running["epochs"] = summary["epochs"]
        running["steps"] = summary["steps"]
        running["duration_mode"] = summary["duration_mode"]
        running["dataset"] = summary["dataset"]
        running["profile_id"] = summary["profile_id"]
        running["profile_label"] = summary["profile_label"]
        running["network"] = summary["network"]
        running["optimizer"] = summary["optimizer"]
        running["run_dir"] = record["run_dir"] if record else ""
        running["artifact_dir"] = record["artifact_dir"] if record else train_config.get("output_dir", "")
        running["artifact_available"] = bool(record["artifact_available"]) if record else True
        running["artifact_external"] = bool(record and record["artifact_external"])
        running["preview_enabled"] = record["preview_enabled"] if record else None
        started_raw = (record.get("created_at") if record else None) or running.get("created_at") or ""
        if started_raw:
            try:
                started_dt = datetime.fromisoformat(str(started_raw))
                if started_dt.tzinfo is not None:
                    started_dt = started_dt.astimezone()
                running["time"] = started_dt.strftime("%Y-%m-%d %H:%M")
            except ValueError:
                running["time"] = ""
        else:
            running["time"] = ""
        progress = task_monitor.latest_progress(task_id) if task_id else {}
        if not progress and record and running.get("status") == "RUNNING":
            try:
                progress = await asyncio.to_thread(
                    read_run_log_progress,
                    Path(record["run_path"]),
                    200,
                    task_monitor.live_log(task_id),
                )
            except OSError:
                progress = {}
        for key in ("step", "total_steps", "percent", "epoch", "elapsed", "eta"):
            if key in progress and progress[key] is not None:
                running[key] = progress[key]
    return {"status": "success", "data": {"running": running, "history": history}}


@router.post("/monitor/history/delete")
async def delete_history_run(request: Request):
    """删除内部历史/日志，始终保留模型、断点和 sample/。"""
    try:
        body = await request.json()
    except Exception:
        return {"status": "error", "message": "Invalid request body", "error_code": "invalidJson"}
    run_dir = body.get("run_dir", "") if isinstance(body, dict) else ""
    if not isinstance(run_dir, str) or not run_dir:
        return {"status": "error", "message": "run_dir is required", "error_code": "monitorRunNotFound"}

    record = await asyncio.to_thread(load_run_record, run_dir, include_deleted=True, use_local_fallback=False)
    if not record:
        return {"status": "error", "message": "Run directory not found / 目录不存在", "error_code": "monitorRunNotFound"}
    tid = record.get("task_id")
    if tid and any(t.get("id") == tid and t.get("status") in {"CREATED", "RUNNING"} for t in tm.training_dump()):
        return {"status": "error", "message": "Cannot delete a running task / 无法删除运行中的任务", "error_code": "monitorRunActive"}
    try:
        if not await asyncio.to_thread(mark_run_deleted, run_dir):
            return {"status": "error", "message": "Failed to delete history / 删除历史失败", "error_code": "monitorDeleteFailed"}
    except RunDeletionError as exc:
        return {"status": "error", "message": str(exc), "error_code": "monitorCleanupFailed",
                "error_details": "\n".join(exc.failures), "data": {"retryable": True}}
    except OSError as exc:
        return {"status": "error", "message": str(exc), "error_code": "monitorDeleteFailed",
                "error_details": str(exc), "data": {"retryable": True}}

    # 失效历史缓存
    from backend.monitor.history import invalidate_history_cache
    invalidate_history_cache()
    return {
        "status": "success",
        "message": "History deleted; artifacts preserved / 历史已删除，模型产物已保留",
        "data": {"artifact_dir": record["artifact_dir"], "artifacts_preserved": True},
    }


@router.get("/monitor/run-detail")
async def monitor_run_detail(run_dir: str = Query("")):
    """获取指定历史训练的详情：Loss/LR 图表 + 日志 + 配置参数 + 预览样本。
    run_dir 为相对于项目根的路径（如 output/my_lora_20260527-143021）"""
    if not run_dir:
        return {"status": "error", "message": "run_dir is required", "error_code": "monitorRunNotFound"}

    record = await asyncio.to_thread(load_run_record, run_dir)
    if not record:
        return {"status": "error", "message": "Run directory not found / 训练目录不存在", "error_code": "monitorRunNotFound"}
    abs_run_dir = Path(record["run_path"])
    artifact_dir = Path(record["artifact_path"])

    result: dict = {
        "run_dir": record["run_dir"],
        "task_id": record.get("task_id"),
        "gpu_processes": record.get("gpu_processes"),
        "artifact_dir": record["artifact_dir"],
        "artifact_available": record["artifact_available"],
        "artifact_external": record["artifact_external"],
        "preview_enabled": record["preview_enabled"],
        "imported": record["imported"],
        "log_timestep_loss": (record.get("extra") or {}).get("log_timestep_loss"),
    }

    def _read_meta_files(run_dir_path: Path) -> tuple[dict | None, str | None]:
        train_result = _read_train_result(run_dir_path, allow_mtime_fallback=not record["imported"])
        run_info = None
        info_file = run_dir_path / "run_info.txt"
        if info_file.exists():
            try:
                run_info = info_file.read_text(encoding="utf-8")
            except Exception:
                pass
        return train_result, run_info

    async def _noop(value):
        return value

    task = tm.get_task(record["task_id"]) if record.get("task_id") else None
    active = task is not None and task.snapshot()["status"] in {"CREATED", "RUNNING"}
    live_log = task_monitor.live_log(record["task_id"]) if active else None
    need_saved_state = record["artifact_available"] and not active

    (
        params,
        tb_loss,
        previews,
        output_summary,
        has_diag,
        log_progress,
        (train_result, run_info),
        saved_state,
    ) = await asyncio.gather(
        asyncio.to_thread(read_run_config, abs_run_dir),
        asyncio.to_thread(read_tensorboard_loss, run_dir=str(abs_run_dir)),
        asyncio.to_thread(
            newest_previews,
            str(artifact_dir) if record["artifact_available"] else None,
            0,
            False,
            record["run_dir"],
        ),
        asyncio.to_thread(read_output_summary, str(artifact_dir)) if record["artifact_available"] else _noop(None),
        asyncio.to_thread(has_dataset_diagnostics, abs_run_dir),
        asyncio.to_thread(read_run_log_progress, abs_run_dir, _LOG_DETAIL_TAIL_LINES, live_log),
        asyncio.to_thread(_read_meta_files, abs_run_dir),
        asyncio.to_thread(
            saved_training_state, abs_run_dir / "log" / ".run-control", artifact_dir, abs_run_dir
        ) if need_saved_state else _noop(None),
    )

    # ── 配置参数 ──
    if params:
        result["config"] = params
        result["training_profile"] = params.get("model_train_type") or (record.get("extra") or {}).get("profile_id", "")
        result["train_params"] = extract_train_params(params, (record.get("extra") or {}).get("profile_id", ""))

    # ── TensorBoard Loss/LR 图表 ──
    result["tensorboard_loss"] = tb_loss

    # ── 预览样本（扁平结构：run_dir/sample/，兼容旧 outputs/sample/）──
    result["previews"] = previews

    # ── 输出文件计数（轻量目录扫描；让前端 tab 徽标与日志/样本计数一样
    #    首屏即有，避免懒加载完成后按钮宽度变化引起指示条错位）──
    if output_summary is not None:
        result["output_count"] = output_summary["count"]
    result["has_dataset_diagnostics"] = has_diag

    result.update(log_progress)

    # ── result.json（训练结果）──
    if train_result is not None:
        result["train_result"] = train_result
    if saved_state is not None:
        result.update(saved_state)
    if run_info is not None:
        result["run_info"] = run_info

    return {"status": "success", "data": result}


@router.get("/monitor/log-slice")
async def monitor_log_slice(
    run_dir: str = Query(""),
    task_id: str = Query(""),
    offset: int = Query(0, ge=0),
    limit: int = Query(1000, ge=1, le=2000),
    q: str = Query(""),
    tail: bool = Query(False),
):
    """完整日志分页 / 搜索（前端「完整日志」模式用）。

    run_dir（历史训练目录，相对路径）或 task_id（实时任务）二选一定位日志文件。
    返回磁盘日志的指定行区间 + 可选全文件搜索匹配行号，使前端可在不把整文件
    载入 DOM 的前提下浏览/搜索任意位置。文件为训练期间的快照，前端按需手动刷新。
    tail=True 时定位到文件末尾（实时任务首次进入、未知 total 时用）。
    """
    if not run_dir and not task_id:
        return {"status": "error", "message": "run_dir or task_id is required", "error_code": "monitorLogSourceMissing"}

    log_path = await asyncio.to_thread(_resolve_monitor_log_path, run_dir, task_id)
    if not log_path:
        return {"status": "error", "message": "Log file not found / 日志文件未找到", "error_code": "monitorLogNotFound"}

    data = await asyncio.to_thread(read_log_slice, log_path, offset, limit, q, tail)
    return {"status": "success", "data": data}


@router.get("/monitor/log-download")
async def monitor_log_download(run_dir: str = Query(""), task_id: str = Query("")):
    """下载完整训练日志（实时任务或历史 run 均可）。"""
    from backend.monitor.log_download import snapshot_response

    if not run_dir and not task_id:
        return JSONResponse(status_code=400, content={"status": "error", "message": "run_dir or task_id is required", "error_code": "monitorLogSourceMissing"})

    try:
        log_path = await asyncio.to_thread(_resolve_monitor_log_path, run_dir, task_id)
        if log_path is not None:
            return await asyncio.to_thread(snapshot_response, log_path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc),
                            "error_code": "monitorLogAccessFailed", "error_details": str(exc)})
    return JSONResponse(status_code=404, content={"status": "error", "message": "Log file not found / 日志文件未找到", "error_code": "monitorLogNotFound"})


@router.get("/monitor/preview-metadata")
async def monitor_preview_metadata(
    run_dir: str = Query(""),
    path: str = Query(""),
    request: Request = None,
):
    """Read display-safe PNG text/EXIF metadata without loading the original image."""
    import hashlib
    import stat as stat_module
    import urllib.parse
    from fastapi.responses import Response

    if not run_dir or not path:
        return {"status": "error", "message": "run_dir and path are required", "error_code": "monitorPreviewNotFound"}
    decoded = urllib.parse.unquote(path)
    p = await asyncio.to_thread(resolve_artifact_file, run_dir, decoded)
    if not p:
        return {"status": "error", "message": "File not found / 文件不存在", "error_code": "monitorPreviewNotFound"}
    try:
        file_stat = await asyncio.to_thread(p.stat)
        if not stat_module.S_ISREG(file_stat.st_mode):
            return {"status": "error", "message": "File not found / 文件不存在", "error_code": "monitorPreviewNotFound"}
    except FileNotFoundError:
        return {"status": "error", "message": "File not found / 文件不存在", "error_code": "monitorPreviewNotFound"}
    except OSError as exc:
        return {"status": "error", "message": f"Metadata read failed: {exc}",
                "error_code": "monitorMetadataReadFailed", "error_details": str(exc)}
    etag = hashlib.sha1(
        f"{p}|{file_stat.st_mtime_ns}|{file_stat.st_size}|metadata".encode("utf-8", errors="ignore")
    ).hexdigest()
    headers = {
        "Cache-Control": "private, max-age=86400, immutable",
        "ETag": f'"{etag}"',
    }
    if request and request.headers.get("if-none-match") == headers["ETag"]:
        return Response(status_code=304, headers=headers)

    def _read_metadata() -> dict:
        from PIL import Image

        with Image.open(p) as image:
            png_text: dict[str, str] = {}
            for key, value in image.info.items():
                if key in {"icc_profile", "exif", "gamma", "dpi"}:
                    continue
                if isinstance(value, (str, int, float, bool)):
                    text = str(value)
                    png_text[str(key)] = text[:8192]
            exif: dict[str, str] = {}
            if image.info.get("exif"):
                try:
                    for key, value in image.getexif().items():
                        exif[str(key)] = str(value)[:8192]
                except Exception:
                    pass
            return {
                "format": image.format,
                "width": image.width,
                "height": image.height,
                "mode": image.mode,
                "png_text": png_text,
                "exif": exif,
            }

    try:
        data = await asyncio.to_thread(_read_metadata)
    except FileNotFoundError:
        return {"status": "error", "message": "File not found / 文件不存在", "error_code": "monitorPreviewNotFound"}
    except Exception as exc:
        return {"status": "error", "message": f"Metadata read failed: {exc}",
                "error_code": "monitorMetadataReadFailed", "error_details": str(exc)}
    return JSONResponse({"status": "success", "data": data}, headers=headers)


def _can_reveal_output(request: Request | None) -> bool:
    if os.name != "nt" or request is None or not request.client:
        return False
    try:
        peer = ip_address(request.client.host)
        server = request.scope.get("server")
        return peer.is_loopback or bool(server and peer == ip_address(server[0]))
    except ValueError:
        return False


@router.get("/monitor/outputs")
async def monitor_outputs(run_dir: str = Query(""), task_id: str = Query(""), request: Request = None):
    """获取训练运行的输出文件列表。

    优先按 run_dir 解析（live 模式前端传 monitorData.output_dir，历史模式传 selectedRunDir）；
    若仅提供 task_id，则通过 task_meta.json 反查 run 目录。
    """
    record = await asyncio.to_thread(_resolve_run_record, run_dir, task_id)
    if not record:
        return {"status": "error", "message": "Run directory not found / 运行目录不存在", "error_code": "monitorRunNotFound"}
    if not record["artifact_available"]:
        return {
            "status": "error",
            "message": "Artifact directory unavailable / 产物目录不可用",
            "error_code": "monitorArtifactUnavailable",
            "data": {"artifact_dir": record["artifact_dir"], "artifact_available": False},
        }
    artifact_dir = Path(record["artifact_path"])
    internal_dir = Path(record["run_path"])
    # 并发读取文件列表 + TensorBoard loss series，再合并给模型文件注入 ckpt_loss
    files, tb_series = await asyncio.gather(
        asyncio.to_thread(list_output_files, str(artifact_dir), internal_dir),
        asyncio.to_thread(read_tensorboard_loss, downsample_to=0, run_dir=str(internal_dir)),
    )
    await asyncio.to_thread(enrich_model_files_with_loss, files, tb_series, str(internal_dir))
    return {
        "status": "success",
        "data": files,
        "meta": {
            "artifact_dir": record["artifact_dir"],
            "artifact_available": True,
            "can_reveal": _can_reveal_output(request),
        },
    }


@router.get("/monitor/dataset-diagnostics")
async def monitor_dataset_diagnostics(
    run_dir: str = Query(""),
    task_id: str = Query(""),
    min_count: int = Query(3, ge=1, le=100),
    bins: int = Query(10, ge=2, le=30),
    run_id: str = Query(""),
    known_revision: str = Query("", max_length=128),
    refresh_local: bool = Query(False),
    reg_mode: str = Query("all"),
    compact: bool = Query(False),
    known_meta_token: str = Query("", max_length=128),
):
    """Per-sample loss diagnostics (residuals, slopes, groups, and per-image breakdown)."""
    record = await asyncio.to_thread(_resolve_live_record, task_id, run_dir)
    is_active = False
    if record and record.get("task_id"):
        tid = record["task_id"]
        is_active = any(
            t.get("id") == tid and t.get("status") in {"CREATED", "RUNNING"}
            for t in tm.training_dump()
        )
    data = await asyncio.to_thread(
        analyze_dataset_diagnostics,
        record,
        min_count=min_count,
        num_bins=bins,
        run_id=run_id,
        is_active=is_active,
        known_revision=known_revision,
        refresh_local=refresh_local,
        reg_mode=reg_mode,
        compact=compact,
        known_meta_token=known_meta_token,
    )
    return await asyncio.to_thread(JSONResponse, {"status": "success", "revision": data["revision"], "data": data})


@router.get("/monitor/dataset-diagnostics/image")
async def monitor_dataset_diagnostic_image(
    run_dir: str = Query(""),
    task_id: str = Query(""),
    image_id: str = Query(""),
    min_count: int = Query(3, ge=1, le=100),
    bins: int = Query(10, ge=2, le=30),
    run_id: str = Query(""),
    refresh_local: bool = Query(False),
    reg_mode: str = Query("all"),
    include_local: bool = Query(True),
    include_profile: bool = Query(True),
    detail_mode: str = Query("full"),
):
    """Detailed per-epoch / per-timestep loss trace and local caption for a single training image."""
    record = await asyncio.to_thread(_resolve_live_record, task_id, run_dir)
    if not record or not image_id:
        return JSONResponse(
            status_code=404,
            content={"status": "error", "message": "Image diagnostics not found", "error_code": "monitorDatasetImageNotFound"},
        )
    detail = await asyncio.to_thread(
        read_dataset_diagnostic_image,
        record,
        image_id=image_id,
        min_count=min_count,
        num_bins=bins,
        run_id=run_id,
        refresh_local=refresh_local,
        reg_mode=reg_mode,
        include_local=include_local,
        include_profile=include_profile,
        detail_mode=detail_mode,
    )
    if not detail:
        return JSONResponse(
            status_code=404,
            content={"status": "error", "message": "Image diagnostics not found", "error_code": "monitorDatasetImageNotFound"},
        )
    return {"status": "success", "data": detail}


def _raise_walk_error(exc: OSError) -> None:
    raise exc


def _output_archive_files(root: Path, selections: list[str]):
    root = root.resolve()
    seen = set()

    def visible_target(path, *, state_member=False):
        try:
            target = path.resolve(strict=True)
        except (OSError, RuntimeError):
            return None
        if not target.is_relative_to(root):
            return None
        parts = target.relative_to(root).parts
        if state_member and target == path:
            parts = parts[:-1]
        if not any(p.startswith((".", "__")) for p in parts):
            return target
        return None

    for selection in selections:
        rel = Path(selection)
        if rel.anchor or any(part.startswith((".", "__")) for part in rel.parts):
            continue
        target = visible_target(root / rel)
        if target is None:
            continue
        if target.is_file():
            if rel not in seen:
                seen.add(rel)
                yield target, rel
            continue
        for directory, dirs, names in os.walk(target, onerror=_raise_walk_error):
            parent = Path(directory)
            # Prune hidden directories, symlinks and Windows junctions before descent.
            dirs[:] = [d for d in dirs if not d.startswith((".", "__")) and visible_target(parent / d) == parent / d]
            for name in names:
                child = parent / name
                hidden = name.startswith((".", "__"))
                if hidden and (child.is_symlink() or not is_distributed_state_member(child)):
                    continue
                member = rel / child.relative_to(target)
                source = visible_target(child, state_member=hidden)
                if source is not None and source.is_file() and member not in seen:
                    seen.add(member)
                    yield source, member


@router.get("/monitor/outputs/download")
async def download_outputs(run_dir: str = Query(""), task_id: str = Query(""), files: str = "",
                           path: Annotated[list[str] | None, Query()] = None):
    """流式打包下载全部或选定产物（O(1) 内存、无临时 ZIP 文件）。每个 path 表示一条完整路径，files 兼容旧版客户端。"""
    import urllib.parse
    from backend.utils.zip_stream import streaming_zip_response

    record = await asyncio.to_thread(_resolve_run_record, run_dir, task_id)
    if not record:
        return {"status": "error", "message": "Run directory not found / 运行目录不存在", "error_code": "monitorRunNotFound"}
    if not record["artifact_available"]:
        return {"status": "error", "message": "Artifact directory unavailable / 产物目录不可用", "error_code": "monitorArtifactUnavailable"}
    rd = Path(record["artifact_path"])

    if path is not None:
        file_list = [item for item in path if item]
    else:
        file_list = [urllib.parse.unquote(f.strip()) for f in files.split(",") if f.strip()] if files else ["."]

    zip_name = f"{rd.name}_outputs.zip"

    try:
        archive_entries = await asyncio.to_thread(lambda: list(_output_archive_files(rd, file_list)))
        if not archive_entries:
            return {"status": "error", "message": "No files to download / 无可下载文件", "error_code": "monitorNoDownloadableFiles"}
    except OSError as e:
        failed_path = getattr(e, "filename", None)
        detail = f"{failed_path}: {e}" if failed_path and str(failed_path) not in str(e) else str(e)
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "message": f"Unreadable output directory or file / 产物目录或文件不可读: {detail}",
                "error_code": "monitorDownloadFailed",
                "error_details": detail,
            },
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "message": f"Failed to create zip: {str(e)}",
                "error_code": "monitorDownloadFailed",
                "error_details": str(e),
            },
        )

    return streaming_zip_response(archive_entries, zip_name, compress_text=True)


@router.post("/monitor/outputs/reveal")
def reveal_output(request: Request, run_dir: str, path: str):
    origin = request.headers.get("origin")
    if not _can_reveal_output(request) or (origin and origin != f"{request.url.scheme}://{request.url.netloc}"):
        return JSONResponse({"status": "error", "error_code": "monitorRevealUnavailable"}, status_code=403)
    relative = Path(path)
    if relative.anchor or not relative.parts or any(part.startswith((".", "__")) or ":" in part for part in relative.parts):
        return {"status": "error", "error_code": "monitorInvalidPath"}
    target = resolve_artifact_file(run_dir, relative, preserve_entry=True)
    if target is None:
        return {"status": "error", "error_code": "monitorInvalidPath"}
    if not (target.is_file() or target.is_dir()):
        return {"status": "error", "error_code": "monitorFileNotFound"}
    try:
        explorer = Path(os.environ["SystemRoot"]) / "explorer.exe"
        os.startfile(str(explorer), arguments=f'/select,"{target}"')
    except OSError:
        return {"status": "error", "error_code": "monitorRevealFailed"}
    return {"status": "success"}


@router.get("/monitor/outputs/download-file")
async def download_single_output(run_dir: str = Query(""), path: str = Query("")):
    """下载单个输出文件（直接返回原始文件，无需打包 zip）。"""
    import mimetypes
    from fastapi.responses import FileResponse

    if not run_dir or not path:
        return {"status": "error", "message": "run_dir and path are required", "error_code": "monitorInvalidDownloadRequest"}

    def _resolve_output_file() -> tuple[Path | None, bool]:
        resolved = resolve_artifact_file(run_dir, path)
        if not resolved:
            return None, False
        return resolved, resolved.is_file()

    p, exists = await asyncio.to_thread(_resolve_output_file)
    if not p:
        return {"status": "error", "message": "Invalid path / 无效路径", "error_code": "monitorInvalidPath"}
    if not exists:
        return {"status": "error", "message": "File not found / 文件不存在", "error_code": "monitorFileNotFound"}

    if p.suffix.lower() == '.log':
        from backend.monitor.log_download import snapshot_response
        return await asyncio.to_thread(snapshot_response, p)
    mt = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
    return FileResponse(p, media_type=mt, filename=p.name)


def _collect_active_run_dirs() -> list[Path]:
    """Collect resolved run_path and artifact_path directories for all active tasks."""
    active_dirs: list[Path] = []
    seen: set[Path] = set()
    for task_data in tm.training_dump():
        if task_data.get("status") not in {"CREATED", "RUNNING"}:
            continue
        active_id = task_data.get("id")
        if not active_id:
            continue
        active_record = find_run_record_by_task_id(active_id)
        if not active_record:
            continue
        for raw_dir in (active_record.get("run_path"), active_record.get("artifact_path")):
            if not raw_dir:
                continue
            try:
                resolved_dir = Path(raw_dir).resolve()
            except OSError:
                continue
            if resolved_dir not in seen:
                seen.add(resolved_dir)
                active_dirs.append(resolved_dir)
    return active_dirs


def _is_run_active(record: dict) -> bool:
    """Return True if this run (or another active task sharing its run/artifact dir) is active."""
    active_tasks = [t for t in tm.training_dump() if t.get("status") in {"CREATED", "RUNNING"}]
    if not active_tasks:
        return False
    tid = record.get("task_id")
    if tid and any(t.get("id") == tid for t in active_tasks):
        return True
    try:
        run_path = Path(record["run_path"]).resolve()
        artifact_path = Path(record["artifact_path"]).resolve() if record.get("artifact_available") else None
    except OSError:
        return False
    for task_data in active_tasks:
        active_id = task_data.get("id")
        if not active_id:
            continue
        active_record = find_run_record_by_task_id(active_id)
        if not active_record:
            continue
        try:
            if Path(active_record["run_path"]).resolve() == run_path:
                return True
            if (
                artifact_path is not None
                and active_record.get("artifact_available")
                and Path(active_record["artifact_path"]).resolve() == artifact_path
            ):
                return True
        except OSError:
            continue
    return False


def _entry_byte_size(path: Path) -> int:
    """Measure exact bytes of a regular file or directory tree without following symlinks."""
    if path.is_file() and not path.is_symlink():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    if path.is_dir() and not path.is_symlink():
        total = 0
        for dirpath, _dirnames, filenames in os.walk(path, followlinks=False):
            for fname in filenames:
                child = Path(dirpath) / fname
                try:
                    st = child.lstat()
                    if not os.path.islink(child):
                        total += st.st_size
                except OSError:
                    continue
        return total
    return 0


def _has_symlink_ancestor(root: Path, entry: Path) -> bool:
    try:
        rel = entry.relative_to(root)
    except ValueError:
        return True
    current = root
    for part in rel.parts:
        current = current / part
        if is_link_or_junction(current):
            return True
    return False


@router.post("/monitor/outputs/delete")
async def delete_output_artifacts(request: Request):
    """安全删除指定历史运行的选定产物文件或状态目录（禁止删除运行中任务产物）。"""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"status": "error", "message": "Invalid JSON body", "error_code": "invalidJson"})
    if not isinstance(body, dict):
        return JSONResponse(status_code=400, content={"status": "error", "message": "Invalid request body", "error_code": "invalidJson"})

    run_dir = body.get("run_dir", "")
    files = body.get("files")
    if not isinstance(run_dir, str) or not run_dir.strip():
        return JSONResponse(status_code=400, content={"status": "error", "message": "run_dir is required", "error_code": "monitorRunNotFound"})
    if not isinstance(files, list) or not files:
        return JSONResponse(status_code=400, content={"status": "error", "message": "files must be a non-empty list", "error_code": "monitorInvalidPath"})

    internal_dir = await asyncio.to_thread(resolve_internal_run_dir, run_dir)
    if internal_dir is None:
        return JSONResponse(status_code=404, content={"status": "error", "message": "Run directory not found / 训练目录不存在", "error_code": "monitorRunNotFound"})

    record = await asyncio.to_thread(load_run_record, run_dir)
    if not record:
        return JSONResponse(status_code=404, content={"status": "error", "message": "Run directory not found / 训练目录不存在", "error_code": "monitorRunNotFound"})
    if not record.get("artifact_available"):
        return JSONResponse(status_code=404, content={"status": "error", "message": "Artifact directory unavailable / 产物目录不可用", "error_code": "monitorArtifactUnavailable"})

    if await asyncio.to_thread(_is_run_active, record):
        return JSONResponse(
            status_code=409,
            content={
                "status": "error",
                "message": "Cannot delete outputs of a running task / 无法删除运行中任务的产物",
                "error_code": "monitorRunActive",
            },
        )

    def _validate_and_delete() -> tuple[int, dict]:
        artifact_root = Path(record["artifact_path"]).resolve()
        protected_meta = (Path(record["run_path"]).resolve() / "task_meta.json").resolve()
        validated: list[tuple[str, Path]] = []
        seen_paths: set[Path] = set()

        for raw_entry in files:
            if not isinstance(raw_entry, str) or not raw_entry.strip() or "\x00" in raw_entry:
                return 400, {"status": "error", "message": "Invalid file path / 无效文件路径", "error_code": "monitorInvalidPath"}
            rel_text = raw_entry.strip().replace("\\", "/")
            rel = Path(rel_text)
            if rel.is_absolute() or rel.drive or rel.root or not rel.parts or any(part == ".." for part in rel.parts):
                return 400, {"status": "error", "message": f"Invalid relative path: {raw_entry}", "error_code": "monitorInvalidPath"}

            raw_target = artifact_root / rel
            if _has_symlink_ancestor(artifact_root, raw_target) or is_link_or_junction(raw_target):
                return 400, {"status": "error", "message": f"Symlink paths are not allowed: {raw_entry}", "error_code": "monitorInvalidPath"}
            try:
                resolved = raw_target.resolve()
            except (OSError, ValueError, RuntimeError):
                return 400, {"status": "error", "message": f"Path escapes artifact directory: {raw_entry}", "error_code": "monitorInvalidPath"}
            if resolved == artifact_root or not resolved.is_relative_to(artifact_root):
                return 400, {"status": "error", "message": "Refusing to delete artifact root directory / 禁止删除产物根目录", "error_code": "monitorInvalidPath"}
            if resolved == protected_meta:
                return 400, {"status": "error", "message": "Cannot delete internal run metadata / 禁止删除内部运行元数据", "error_code": "monitorInvalidPath"}

            if resolved not in seen_paths:
                seen_paths.add(resolved)
                validated.append((rel_text, resolved))

        active_dirs = _collect_active_run_dirs()
        if active_dirs:
            for _rel_text, target in validated:
                if any(
                    target.is_relative_to(active_dir) or active_dir.is_relative_to(target)
                    for active_dir in active_dirs
                ):
                    return 409, {
                        "status": "error",
                        "message": "Cannot delete outputs of a running task / 无法删除运行中任务的产物",
                        "error_code": "monitorRunActive",
                    }

        deleted: list[str] = []
        errors: list[dict] = []
        freed_bytes = 0

        for rel_text, target in validated:
            if not target.exists():
                errors.append({"file": rel_text, "error": "File not found / 文件不存在"})
                continue
            size_before = _entry_byte_size(target)
            try:
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
                deleted.append(rel_text)
                freed_bytes += size_before
            except OSError as exc:
                errors.append({"file": rel_text, "error": str(exc)})

        if deleted:
            from backend.monitor.artifacts import _previews_cache, _previews_cache_lock
            from backend.monitor.history import invalidate_history_cache

            invalidate_history_cache()
            with _previews_cache_lock:
                _previews_cache.clear()

        return 200, {
            "status": "success",
            "deleted": deleted,
            "freed_bytes": freed_bytes,
            "errors": errors,
        }

    status_code, payload = await asyncio.to_thread(_validate_and_delete)
    if status_code != 200:
        return JSONResponse(status_code=status_code, content=payload)
    return payload


@router.get("/monitor/snapshot")
async def get_snapshot(task_id: str = Query("")):
    """Get training config snapshot for a task."""
    from backend.monitor.snapshot import get_config_snapshot
    
    if not task_id:
        return {"status": "error", "message": "task_id required", "error_code": "monitorConfigNotFound"}
    
    snapshot = get_config_snapshot(task_id)
    if snapshot:
        return {"status": "success", "data": snapshot}
    else:
        return {"status": "error", "message": "Snapshot not found", "error_code": "monitorConfigNotFound"}


@router.get("/monitor/config-from-run")
async def get_config_from_run(run_dir: str = Query("")):
    """Get training config content from a run directory."""
    if not run_dir:
        return {"status": "error", "message": "run_dir required", "error_code": "monitorRunNotFound"}
    
    record = await asyncio.to_thread(load_run_record, run_dir)
    if not record:
        return {"status": "error", "message": "Run directory not found", "error_code": "monitorRunNotFound"}
    if record.get("deletion_pending"):
        return {"status": "error", "message": "Cleanup incomplete; retry deletion / 此记录已部分清理，请重试删除", "error_code": "monitorCleanupPending"}
    abs_run_dir = Path(record["run_path"])
    
    def _read_run_config_files():
        config_file = abs_run_dir / "config.toml"
        if not config_file.exists():
            return None
        training_file = abs_run_dir / TRAINING_CONFIG_NAME
        if training_file.exists():
            try:
                try:
                    if training_file.stat().st_size > MAX_TRAINING_CONFIG_BYTES:
                        raise TrainingConfigError("Training YAML is too large", code="configFileTooLarge")
                    content = read_text(training_file)
                except (OSError, UnicodeDecodeError) as exc:
                    raise TrainingConfigError(f"Invalid training YAML: {exc}") from exc
                document = parse_training_config_text(content)
                params = extract_training_form(document)
                return content, params, "yaml", document["schema_version"], None
            except TrainingConfigError as exc:
                yaml_warning = str(exc)
                content = config_file.read_text(encoding="utf-8")
                params = read_run_config(config_file.parent)
                return content, params, "toml", None, yaml_warning
        content = config_file.read_text(encoding="utf-8")
        params = read_run_config(config_file.parent)
        return content, params, "toml", None, None

    try:
        loaded = await asyncio.to_thread(_read_run_config_files)
        if loaded is None:
            return {"status": "error", "message": "Config file not found", "error_code": "monitorConfigNotFound"}
        content, params, config_format, schema_version, yaml_warning = loaded
        reuse_error = None
        reuse_error_code = None
        reuse_error_params = None
        reusable_params = None
        try:
            if config_format == "toml":
                reusable_params = import_native_training_form(params, profile_id=infer_training_profile(params, record))
            else:
                from backend.training.config.network_config import extract_network_form, validate_network_preset
                reusable_params = dict(params)
                if reusable_params.get("model_train_type") == "krea2-lora":
                    reusable_params = extract_network_form(reusable_params)
                validate_network_preset(reusable_params)
            prompt_key = "prompt_file" if str(reusable_params.get("prompt_file") or "").strip() else "sample_prompts"
            prompt_file = reusable_params.get(prompt_key)
            if isinstance(prompt_file, str) and prompt_file.strip():
                reusable_params[prompt_key] = await asyncio.to_thread(reusable_prompt_file, record, prompt_file)
            # Copy as a new run. Resuming is an explicit action on the training page.
            reusable_params["resume"] = ""
            if config_format == "toml" or params.get("resume") or not reusable_params.get("output_dir"):
                reusable_params["output_dir"] = record["output_base_dir"]
        except ValueError as exc:
            reusable_params = None
            reuse_error = str(exc)
            reuse_error_code = getattr(exc, "code", None)
            reuse_error_params = getattr(exc, "params", None)
        profile_id = params.get("model_train_type") or (record.get("extra") or {}).get("profile_id") or (reusable_params or {}).get("model_train_type", "")
        return {
            "status": "success",
            "data": {
                "content": content,
                "params": params,
                "training_profile": profile_id,
                "train_params": extract_train_params(params, profile_id),
                "reuse_params": reusable_params,
                "reuse_error": reuse_error,
                "reuse_error_code": reuse_error_code,
                "reuse_error_params": reuse_error_params,
                "name": params.get("output_name", abs_run_dir.name),
                "config_format": config_format,
                "schema_version": schema_version,
                "config_warning": yaml_warning,
                "run_dir": record["run_dir"],
                "artifact_dir": record["artifact_dir"],
                "artifact_available": record["artifact_available"],
                "artifact_external": record["artifact_external"],
                "preview_enabled": record["preview_enabled"],
            }
        }
    except Exception as e:
        return {"status": "error", "message": str(e), "error_code": "monitorConfigReadFailed", "error_details": str(e)}
