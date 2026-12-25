"""
Tag Editor API 路由
  
  GET  /api/tageditor/images?dir=...         — 列出图片+标签
  GET  /api/tageditor/tags?dir=...           — 标签频率统计
  GET  /api/tageditor/stats?dir=...          — 数据集统计概览
  GET  /api/tageditor/autocomplete?dir=...   — 标签自动补全
  POST /api/tageditor/filter                 — 按标签过滤
  POST /api/tageditor/save                   — 保存单张标签
  POST /api/tageditor/save-all               — 批量保存
  POST /api/tageditor/batch                  — 批量操作（支持 scope=selected）
  POST /api/tageditor/restore-backup         — 还原备份
  GET  /api/tageditor/download-zip?dir=...   — 下载 zip
  POST /api/tageditor/snapshots              — 创建还原点快照
  GET  /api/tageditor/snapshots              — 列出所有快照
  POST /api/tageditor/snapshots/{sid}/restore — 还原指定快照
  DELETE /api/tageditor/snapshots/{sid}       — 删除指定快照
  GET  /api/tageditor/dictionary             — 词典安装状态与进度
  POST /api/tageditor/dictionary/install     — 下载并构建词典（后台线程）
  GET  /api/tageditor/dictionary/asset/{name} — 词典静态资源
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import APIRouter, Body, Query
from fastapi.responses import FileResponse, JSONResponse

from backend.utils.zip_stream import streaming_zip_response

from backend.tageditor.core import (
    resolve_dir, find_caption, read_tags, read_caption_snapshot, write_tags,
    scan_selected_images, get_autocomplete, IMAGE_EXTENSIONS,
    _invalidate_cache,
    get_cached_scan_images, get_cached_scan_dataset, tag_list,
)
from backend.tageditor.operations import apply_operation
from backend.tageditor.repository import save_caption_transaction, restore_legacy_backups, restore_timeline_event, TimelineConflict
from backend.tageditor.sessions import dataset_sessions, DatasetDirectoryError, DatasetSession, session_image_payload
from backend.tageditor.snapshots import create_snapshot, list_snapshots, restore_snapshot, delete_snapshot, clear_all_snapshots
from backend.tageditor.timeline import timeline_store

router = APIRouter()


# ── Helper ───────────────────────────────────────────────────────

def _resolve_target_images(data: dict, dir_path: Path) -> tuple[list[dict], str | None]:
    """根据批量操作作用域解析目标图片，并约束路径位于数据集目录内。"""
    scope = data.get("scope", "all")
    if scope in {"selected", "filtered"}:
        selected_paths = data.get("selected_paths", [])
        if not selected_paths:
            message = "未选中任何图片" if scope == "selected" else "筛选结果为空"
            return [], message
        return scan_selected_images(dir_path, set(selected_paths)), None
    if scope == "all":
        return get_cached_scan_images(dir_path, data.get("recursive", True)), None
    return [], "无效的批量操作作用域"


def _valid_directory(raw_path: str) -> Path | None:
    if not raw_path:
        return None
    path = resolve_dir(raw_path)
    return path if path.exists() and path.is_dir() else None


# ══════════════════════════════════════════════════════════════════
#  API 端点
# ══════════════════════════════════════════════════════════════════

@router.get("/tageditor/images")
async def list_images(dir: str = Query(""), recursive: bool = Query(True)):
    """列出数据集目录下的所有图片及其标签"""
    if not dir:
        return {"status": "error", "message": "Dataset directory path required / 请指定数据集目录路径"}

    dir_path = _valid_directory(dir)
    if dir_path is None:
        return {"status": "error", "message": f"Directory does not exist / 目录不存在: {dir}"}

    images, tags = await asyncio.to_thread(get_cached_scan_dataset, dir_path, recursive)
    dir_name = dir_path.name or str(dir_path)

    return {
        "status": "success",
        "data": {"dir": str(dir_path), "dir_name": dir_name,
                  "count": len(images), "images": images, "tags": tags}
    }


@router.get("/tageditor/tags")
async def get_tag_stats(dir: str = Query(""), recursive: bool = Query(True)):
    """获取所有标签及其出现频率"""
    if not dir:
        return {"status": "error", "message": "Dataset directory path required / 请指定数据集目录路径"}

    dir_path = _valid_directory(dir)
    if dir_path is None:
        return {"status": "error", "message": f"Directory does not exist / 目录不存在: {dir}"}

    images, tags_data = await asyncio.to_thread(get_cached_scan_dataset, dir_path, recursive)
    total_images = len(images)

    return {"status": "success", "data": {"tags": tags_data, "total_images": total_images}}


@router.post("/tageditor/sessions")
async def create_dataset_session(data: dict):
    """Create an immutable dataset scan session and return its first page."""
    try:
        session = await asyncio.to_thread(dataset_sessions.create, data.get("dir", ""), data.get("recursive", True))
        page = await asyncio.to_thread(
            dataset_sessions.page,
            session.id,
            page=1,
            page_size=int(data.get("page_size", 60)),
        )
        retained_paths = data.get("retained_paths")
        if isinstance(retained_paths, list) and retained_paths:
            paths = {path for path in retained_paths if isinstance(path, str)}
            paths.difference_update(item["path"] for item in page["items"])
            page["retained_items"] = [
                session_image_payload(session.id, item) for item in session.images if item["path"] in paths
            ]
        return {
            "status": "success",
            "data": {
                "session_id": session.id,
                "dir": str(session.directory),
                "dir_name": session.directory.name or str(session.directory),
                "recursive": session.recursive,
                "count": len(session.images),
                "no_tag_count": sum(1 for item in session.images if not str(item.get("tags", "")).lstrip("\ufeff").strip()),
                "tags": list(session.tags),
                "unreadable_paths": session.unreadable_paths,
                **page,
            },
        }
    except DatasetDirectoryError as exc:
        return {"status": "error", "message": str(exc), "error_code": "tageditor_invalid_directory",
                "error_params": {"directory": exc.directory}}
    except ValueError as exc:
        return {"status": "error", "message": str(exc)}


@router.get("/tageditor/sessions/{session_id}/images")
@router.post("/tageditor/sessions/{session_id}/images")
async def get_dataset_session_page(
    session_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(60, ge=30, le=240),
    search: str = Query(""),
    use_regex: bool = Query(False),
    quick_filter: str = Query("all"),
    include_tags: str = Query(""),
    exclude_tags: str = Query(""),
    tag_logic: str = Query("AND"),
    sort_by: str = Query("name"),
    sort_asc: bool = Query(True),
    sort_by2: str = Query(""),
    sort_asc2: bool = Query(True),
    group_by_dir: bool = Query(False),
    caption_overrides: dict[str, str] | None = Body(None),
):
    try:
        data = await asyncio.to_thread(
            dataset_sessions.page,
            session_id,
            page=page,
            page_size=page_size,
            search=search,
            use_regex=use_regex,
            quick_filter=quick_filter,
            include_tags=tuple(tag for tag in include_tags.split("\x1f") if tag),
            exclude_tags=tuple(tag for tag in exclude_tags.split("\x1f") if tag),
            tag_logic=tag_logic,
            sort_by=sort_by,
            sort_asc=sort_asc,
            sort_by2=sort_by2,
            sort_asc2=sort_asc2,
            group_by_dir=group_by_dir,
            caption_overrides=caption_overrides,
        )
        return {"status": "success", "data": data}
    except KeyError:
        return {"status": "error", "code": "session_expired", "message": "Session expired / 数据集会话已过期"}
    except ValueError as exc:
        return {"status": "error", "message": str(exc)}


def _session_update(session: DatasetSession, *, include_changes: bool = True) -> dict:
    data = {
        "session_id": session.id, "generation": session.generation,
        "revision": session.revision, "count": len(session.images),
    }
    if include_changes:
        data.update(
            tags=list(session.tags),
            no_tag_count=sum(1 for item in session.images if not item["tags"].lstrip("\ufeff").strip()),
            changed_images=session.changed_images,
            removed_paths=session.removed_paths,
            unreadable_paths=session.unreadable_paths,
        )
    return data


@router.post("/tageditor/sessions/{session_id}/refresh")
async def refresh_dataset_session(session_id: str, since_generation: int | None = Query(None, ge=1)):
    try:
        session = await asyncio.to_thread(dataset_sessions.refresh, session_id, since_generation=since_generation)
        if session is None:
            return {"status": "success", "data": None}
        return {"status": "success", "data": _session_update(session, include_changes=since_generation is not None)}
    except KeyError:
        return {"status": "error", "code": "session_expired", "message": "Session expired / 数据集会话已过期"}
    except (OSError, UnicodeError):
        return {"status": "error", "code": "dataset_unreadable"}


@router.delete("/tageditor/sessions/{session_id}")
async def close_dataset_session(session_id: str):
    return {"status": "success", "data": {"closed": dataset_sessions.delete(session_id)}}


@router.get("/tageditor/stats")
async def get_dataset_stats(dir: str = Query(""), recursive: bool = Query(True)):
    """数据集统计概览：图片总数、标签总数、有/无标签文件的图片数"""
    if not dir:
        return {"status": "error", "message": "Dataset directory path required / 请指定数据集目录路径"}

    dir_path = _valid_directory(dir)
    if dir_path is None:
        return {"status": "error", "message": f"Directory does not exist / 目录不存在: {dir}"}

    images, tags_data = await asyncio.to_thread(get_cached_scan_dataset, dir_path, recursive)
    total = len(images)
    with_caption = sum(1 for i in images if i.get("has_caption"))
    without_caption = total - with_caption

    return {
        "status": "success",
        "data": {
            "total_images": total,
            "with_caption": with_caption,
            "without_caption": without_caption,
            "unique_tags": len(tags_data),
        }
    }


@router.get("/tageditor/autocomplete")
async def tag_autocomplete(
    dir: str = Query(""),
    prefix: str = Query(""),
    limit: int = Query(20),
    recursive: bool = Query(True),
):
    """标签自动补全"""
    if not dir or not prefix:
        return {"status": "success", "data": {"suggestions": []}}

    dir_path = _valid_directory(dir)
    if dir_path is None:
        return {"status": "success", "data": {"suggestions": []}}

    suggestions = await asyncio.to_thread(get_autocomplete, dir_path, prefix, limit, recursive)
    return {"status": "success", "data": {"suggestions": suggestions}}


@router.post("/tageditor/filter")
async def filter_images(data: dict):
    """Legacy filter: exact tag case, tag-only search and simultaneous ALL/ANY groups.

    These semantics differ from session search; keep this public compatibility route.
    """
    dir_path = data.get("dir", "")
    if not dir_path:
        return {"status": "error", "message": "Dataset directory path required / 请指定数据集目录路径"}

    d = _valid_directory(dir_path)
    if d is None:
        return {"status": "error", "message": "Directory does not exist / 目录不存在"}

    include_tags = set(data.get("include_tags", []))
    include_any = set(data.get("include_any_tags", []))
    exclude_tags = set(data.get("exclude_tags", []))
    search_text = (data.get("search", "") or "").strip().lower()

    images = await asyncio.to_thread(get_cached_scan_images, d, data.get("recursive", True))
    matched = []

    for img in images:
        tags = set(tag_list(img.get("tags", "")))
        if include_tags and not include_tags.issubset(tags):
            continue
        if include_any and include_any.isdisjoint(tags):
            continue
        if exclude_tags and not exclude_tags.isdisjoint(tags):
            continue
        if search_text:
            if not any(search_text in t.lower() for t in tags):
                continue
        matched.append(img)

    return {"status": "success", "data": {"dir": str(d), "count": len(matched),
                                           "total": len(images), "images": matched}}


def _save_captions(directory: Path, items: list[dict], data: dict, label: str) -> dict:
    result = save_caption_transaction(directory, items, writer=write_tags, label=label)
    if not result["saved"]:
        return result
    _invalidate_cache(directory)
    session_id = data.get("session_id")
    generation = data.get("since_generation")
    keep = ""
    if isinstance(session_id, str) and session_id and isinstance(generation, int) and generation > 0:
        try:
            if dataset_sessions.get(session_id).directory == directory:
                session = dataset_sessions.refresh(
                    session_id, since_generation=generation, saved_paths=tuple(result["saved_paths"]),
                )
                if session is not None and not session.unreadable_paths:
                    result["session_update"] = _session_update(session)
                    keep = session.id
        except (KeyError, OSError, ValueError):
            # The write already committed. Fall back to normal session recovery.
            pass
    dataset_sessions.invalidate_dataset(directory, keep=keep)
    return result


@router.post("/tageditor/save")
async def save_image_tags(data: dict):
    """保存单张图片的标签"""
    img_path = data.get("path", "")
    dir_path = _valid_directory(data.get("dir", ""))
    if not img_path or dir_path is None:
        return {"status": "error", "message": "Invalid image path or dataset directory / 图片路径或数据集目录无效"}
    result = await asyncio.to_thread(
        _save_captions,
        dir_path,
        [{"path": img_path, "tags": data.get("tags", ""), "expected_revision": data.get("expected_revision")}],
        data, "保存单张标签",
    )
    if result["saved"] == 0 and (result["failed"] or result["conflicts"]):
        return {"status": "error", "message": (result["failed"] or result["conflicts"])[0]["reason"], "data": result}
    return {"status": "success", "message": "Saved / 已保存", "data": result}


@router.post("/tageditor/save-all")
async def save_all_tags(data: dict):
    """批量保存所有修改过的标签

    payload 必须附带有效的 dir（数据集目录），用于路径归属校验。
    """
    images = data.get("images", [])
    if not images:
        return {"status": "error", "message": "No data / 无数据"}
    dir_str = data.get("dir", "")
    dataset_dir = _valid_directory(dir_str)
    if dataset_dir is None:
        return {"status": "error", "message": "A valid dataset directory path is required / 请指定有效的数据集目录路径"}
    result = await asyncio.to_thread(_save_captions, dataset_dir, images, data, f"保存 {len(images)} 张图片的标签")
    return {"status": "success", "data": result}


async def _resolve_batch_context(data: dict) -> tuple[dict | None, Path | None, str, dict, list[dict]]:
    """批量操作的公共前置：解析参数、校验目录、解析目标图片。

    返回 (error_response, d, operation, args, target_images)。
    error_response 非 None 时直接返回它即可，其余字段无效。
    """
    dir_path = data.get("dir", "")
    operation = data.get("operation", "")
    args = data.get("args", {})
    if not dir_path or not operation:
        return {"status": "error", "message": "Missing parameter / 缺少参数"}, None, "", {}, []

    d = _valid_directory(dir_path)
    if d is None:
        return {"status": "error", "message": "Directory does not exist / 目录不存在"}, None, "", {}, []

    target_images, err = await asyncio.to_thread(_resolve_target_images, data, d)
    if err:
        return {"status": "error", "message": err}, None, "", {}, []

    return None, d, operation, args, target_images


@router.post("/tageditor/batch")
async def batch_edit_tags(data: dict):
    """批量操作图片标签"""
    error, d, operation, args, target_images = await _resolve_batch_context(data)
    if error is not None:
        return error

    fresh_scan = data.get("scope", "all") in {"selected", "filtered"}

    def _apply_batch() -> tuple[list[dict], list[str]]:
        changes = []
        operation_errors: list[str] = []
        for img in target_images:
            img_path_str = img.get("path", "")
            if not img_path_str:
                continue
            if fresh_scan and "tags" in img and "caption_revision" in img:
                tags = img["tags"]
                revision = img["caption_revision"]
            else:
                p = Path(img_path_str)
                cap = find_caption(p) or p.with_suffix(".txt")
                try:
                    tags, revision, _ = read_caption_snapshot(cap)
                except (OSError, UnicodeError) as exc:
                    operation_errors.append(f"{img.get('name', '?')}: {exc}")
                    continue
            new_tags, operation_error = apply_operation(tags, operation, args)
            if operation_error:
                operation_errors.append(f"{img.get('name', '?')}: {operation_error}")
                continue
            if new_tags != tags:
                changes.append({"path": img_path_str, "tags": new_tags, "expected_revision": revision})
        return changes, operation_errors

    changes, errors = await asyncio.to_thread(_apply_batch)
    result = await asyncio.to_thread(
        save_caption_transaction,
        d,
        changes,
        writer=write_tags,
        event_type="batch",
        label=f"批量操作: {operation}",
    ) if changes else {"saved": 0, "failed": [], "conflicts": [], "timeline_event": None}
    modified = int(result.get("saved", 0))
    errors.extend(item["reason"] for item in result.get("failed", []))
    errors.extend(item["reason"] for item in result.get("conflicts", []))

    if modified > 0:
        _invalidate_cache(d, None)
        dataset_sessions.invalidate_dataset(d)
    return {"status": "success", "data": {"modified": modified, "errors": errors, "timeline_event": result.get("timeline_event")}}


@router.post("/tageditor/batch/preview")
async def preview_batch_edit(data: dict):
    """预览批量操作（不实际执行）"""
    error, d, operation, args, target_images = await _resolve_batch_context(data)
    if error is not None:
        return error

    fresh_scan = data.get("scope", "all") in {"selected", "filtered"}

    def _build_preview() -> list[dict]:
        preview_items = []
        for img in target_images:
            cap_path = img.get("path", "")
            if not cap_path:
                continue
            if fresh_scan and "tags" in img:
                tags = img["tags"]
            else:
                cap = find_caption(Path(cap_path))
                tags = read_tags(cap) if cap else ""
            new_tags, operation_error = apply_operation(tags, operation, args)
            if operation_error:
                continue
            if new_tags != tags:
                preview_items.append({
                    "path": img.get("path"),
                    "name": img.get("name"),
                    "old_tags": tags,
                    "new_tags": new_tags,
                })
        return preview_items

    preview_data = await asyncio.to_thread(_build_preview)

    return {"status": "success", "data": {"modified_count": len(preview_data), "preview": preview_data}}


@router.post("/tageditor/restore-backup")
async def restore_from_backup(data: dict):
    """从 .bak 备份还原标签文件"""
    dir_path = data.get("dir", "")
    if not dir_path:
        return {"status": "error", "message": "Dataset directory path required / 请指定数据集目录路径"}

    d = _valid_directory(dir_path)
    if d is None:
        return {"status": "error", "message": "Directory does not exist / 目录不存在"}
    try:
        result = await asyncio.to_thread(restore_legacy_backups, d)
    except Exception as exc:
        return {"status": "error", "message": str(exc)}
    finally:
        # A failed rollback can leave changed files; discard snapshots on failure too.
        _invalidate_cache(d, None)
        dataset_sessions.invalidate_dataset(d)
    return {"status": "success", "data": result}


@router.get("/tageditor/download-zip")
async def download_dataset_zip(dir: str = Query("")):
    """流式下载数据集目录为 zip（O(1) 内存，图片使用 ZIP_STORED，标注文本使用 DEFLATE）。"""
    if not dir:
        return {"status": "error", "message": "Dataset directory path required / 请指定数据集目录路径"}

    dir_path = resolve_dir(dir)
    if not dir_path.exists() or not dir_path.is_dir():
        return {"status": "error", "message": "Directory does not exist / 目录不存在"}

    dir_name = dir_path.name or "dataset"

    def _collect_dataset_files(root: Path) -> list[tuple[Path, str]]:
        resolved_root = root.resolve()
        collected: list[tuple[Path, str]] = []
        seen: set[str] = set()
        for img in root.rglob("*"):
            if img.suffix.lower() not in IMAGE_EXTENSIONS or img.name.startswith(".") or not img.is_file():
                continue
            try:
                resolved_img = img.resolve()
                rel_parts = resolved_img.relative_to(resolved_root).parts
            except (OSError, ValueError):
                continue
            if any(part.startswith((".", "__")) for part in rel_parts):
                continue
            arcname = "/".join(rel_parts)
            if arcname not in seen:
                seen.add(arcname)
                collected.append((resolved_img, arcname))
            cap = find_caption(img)
            if cap:
                try:
                    resolved_cap = cap.resolve()
                    cap_parts = resolved_cap.relative_to(resolved_root).parts
                except (OSError, ValueError):
                    continue
                if any(part.startswith((".", "__")) for part in cap_parts):
                    continue
                cap_arc = "/".join(cap_parts)
                if cap_arc not in seen:
                    seen.add(cap_arc)
                    collected.append((resolved_cap, cap_arc))
        return collected

    files_to_zip = await asyncio.to_thread(_collect_dataset_files, dir_path)
    return streaming_zip_response(files_to_zip, f"{dir_name}.zip", compress_text=True)


@router.get("/tageditor/timeline")
async def api_list_timeline(dataset_dir: str = Query(...), limit: int = Query(100, ge=1, le=500)):
    directory = _valid_directory(dataset_dir)
    if directory is None:
        return {"status": "error", "message": "Directory does not exist / 目录不存在"}
    events = await asyncio.to_thread(timeline_store.list, directory, limit)
    return {"status": "success", "data": events}


@router.post("/tageditor/timeline/{event_id}/restore")
async def api_restore_timeline(event_id: str, dataset_dir: str = Query(...)):
    directory = _valid_directory(dataset_dir)
    if directory is None:
        return {"status": "error", "message": "Directory does not exist / 目录不存在"}
    try:
        result = await asyncio.to_thread(restore_timeline_event, directory, event_id)
        return {"status": "success", "data": result}
    except KeyError:
        return {"status": "error", "message": "Timeline event not found / 时间线事件不存在"}
    except TimelineConflict as exc:
        return {"status": "error", "message": str(exc), "error_code": "tageditor_timeline_conflict",
                "error_params": {"count": exc.count}}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}
    finally:
        _invalidate_cache(directory, None)
        dataset_sessions.invalidate_dataset(directory)


@router.delete("/tageditor/timeline/{event_id}")
async def api_delete_timeline(event_id: str, dataset_dir: str = Query(...)):
    directory = _valid_directory(dataset_dir)
    if directory is None:
        return {"status": "error", "message": "Directory does not exist / 目录不存在"}
    deleted = await asyncio.to_thread(timeline_store.delete, event_id, directory)
    return {"status": "success", "data": {"deleted": deleted}}


@router.delete("/tageditor/timeline")
async def api_clear_timeline(dataset_dir: str = Query(...)):
    directory = _valid_directory(dataset_dir)
    if directory is None:
        return {"status": "error", "message": "Directory does not exist / 目录不存在"}
    cleared = await asyncio.to_thread(timeline_store.clear, directory)
    return {"status": "success", "data": {"cleared": cleared}}


@router.post("/tageditor/snapshots")
async def api_create_snapshot(dataset_dir: str = Query(...)):
    try:
        directory = _valid_directory(dataset_dir)
        if directory is None:
            return {"status": "error", "message": "Directory does not exist / 目录不存在"}
        meta = await asyncio.to_thread(create_snapshot, str(directory))
        return {"status": "success", "data": meta}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@router.get("/tageditor/snapshots")
async def api_list_snapshots(dataset_dir: str = Query(...)):
    try:
        directory = _valid_directory(dataset_dir)
        if directory is None:
            return {"status": "error", "message": "Directory does not exist / 目录不存在"}
        snaps = await asyncio.to_thread(list_snapshots, str(directory))
        return {"status": "success", "data": snaps}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@router.post("/tageditor/snapshots/{sid}/restore")
async def api_restore_snapshot(sid: str, dataset_dir: str = Query(...)):
    try:
        directory = _valid_directory(dataset_dir)
        if directory is None:
            return {"status": "error", "message": "Directory does not exist / 目录不存在"}
        ok = await asyncio.to_thread(restore_snapshot, str(directory), sid)
        if ok:
            _invalidate_cache(directory, None)
            dataset_sessions.invalidate_dataset(directory)
            return {"status": "success", "message": "Snapshot restored"}
        return {"status": "error", "message": "Snapshot not found"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@router.delete("/tageditor/snapshots/{sid}")
async def api_delete_snapshot(sid: str, dataset_dir: str = Query(...)):
    try:
        directory = _valid_directory(dataset_dir)
        if directory is None:
            return {"status": "error", "message": "Directory does not exist / 目录不存在"}
        await asyncio.to_thread(delete_snapshot, str(directory), sid)
        return {"status": "success", "message": "Snapshot deleted"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@router.delete("/tageditor/snapshots-all")
async def api_clear_all_snapshots(dataset_dir: str = Query(...)):
    """清空所有快照（C5）"""
    try:
        directory = _valid_directory(dataset_dir)
        if directory is None:
            return {"status": "error", "message": "Directory does not exist / 目录不存在"}
        n = await asyncio.to_thread(clear_all_snapshots, str(directory))
        return {"status": "success", "message": f"Cleared {n} snapshots", "data": {"cleared": n}}
    except Exception as e:
        return {"status": "error", "message": str(e)}


# ── 词典（Danbooru 中文）─────────────────────────────────────────
# 数据不进仓库：这里负责下载与构建，浏览器按静态文件加载，查询在 Worker 里完成。

@router.get("/tageditor/dictionary")
async def dictionary_status():
    """词典是否已安装、数据版本、体积，以及正在进行的安装进度。"""
    from backend.tageditor import dictionary

    return {"status": "success", "data": await asyncio.to_thread(dictionary.status)}


@router.get("/tageditor/dictionary/update")
async def dictionary_update(force: bool = False):
    from backend.tageditor import dictionary

    return {"status": "success", "data": await asyncio.to_thread(dictionary.check_update, force)}


@router.post("/tageditor/dictionary/install")
async def dictionary_install(data: dict | None = None):
    """下载并构建词典。force=true 时重新下载数据源（更新用）。"""
    from backend.tageditor import dictionary

    force = bool((data or {}).get("force"))
    result = await asyncio.to_thread(dictionary.start_install, force)
    return {"status": "success", "data": result}


@router.get("/tageditor/dictionary/asset/{name}")
async def dictionary_asset(name: str):
    """词典静态资源；文件名限定在已安装词典的清单里，避免路径穿越。"""
    from backend.tageditor import dictionary

    path = await asyncio.to_thread(dictionary.asset_path, name)
    if path is None:
        return JSONResponse({"status": "error", "message": "Dictionary asset not found"}, status_code=404)
    return FileResponse(path, media_type="application/json")
