"""Core local-server routes that are unrelated to training or environment setup."""

import asyncio
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import threading
from pathlib import Path

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse

from backend import constants as _constants
from backend.constants import (
    CONFIG_DIR,
    OUTPUT_DIR,
    REPO_ROOT,
    SD_MODELS_DIR,
    SD_SCRIPTS_DIR,
    TRAIN_DIR,
    VENDOR_ROOT,
)
from backend.server import ui_state
from backend.server.models import APIResponse, APIResponseFail, APIResponseSuccess
from backend.tasks import tm
from backend.utils.devices import printable_devices
from backend.utils import fs_browser
from backend.utils.file_io import existing_ancestor, is_link_or_junction
from backend.utils.image_formats import SOURCE_IMAGE_EXTENSIONS
from backend.utils.native_picker import (
    end_session as end_native_picker_session,
    is_available as native_picker_is_available,
    open_directory_selector,
    open_file_selector,
    try_begin_session as try_begin_native_picker_session,
)

router = APIRouter()

# Windows COM IFileOpenDialog 需要运行在 STA 单线程中；固定单工作线程执行器
# 确保弹窗调用与 COM 初始化隔离在独立线程，不阻塞主事件循环。
_picker_executor: concurrent.futures.ThreadPoolExecutor | None = None
_picker_executor_lock = threading.Lock()
_git_version_cache: str | None = None
_sd_scripts_version_lock = threading.Lock()


def _get_picker_executor() -> concurrent.futures.ThreadPoolExecutor:
    global _picker_executor
    with _picker_executor_lock:
        if _picker_executor is None:
            _picker_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="native-picker"
            )
        return _picker_executor


def shutdown_picker_executor() -> None:
    global _picker_executor
    with _picker_executor_lock:
        executor, _picker_executor = _picker_executor, None
    if executor is not None:
        executor.shutdown(wait=False, cancel_futures=True)


def _git_version() -> str:
    global _git_version_cache
    if _git_version_cache is not None:
        return _git_version_cache
    from backend import launch_utils

    _git_version_cache = launch_utils.app_version(REPO_ROOT)
    return _git_version_cache


@router.get("/health")
async def health_check():
    """Lightweight connectivity check with training and generation activity."""
    from backend.core.realtime import SERVER_INSTANCE_ID

    tasks = tm.training_dump()
    active_task = next(
        (task for task in tasks if task.get("status") in {"CREATED", "RUNNING"}),
        None,
    )
    version = await asyncio.to_thread(_git_version)
    return {
        "status": "ok",
        "boot_id": SERVER_INSTANCE_ID,
        "version": version,
        "training_active": active_task is not None,
        "regularization_active": tm.regularization_active(),
        "task_id": active_task["id"] if active_task else None,
    }


@router.get("/version")
async def get_version():
    version = await asyncio.to_thread(_git_version)
    return APIResponseSuccess(data={"version": version})


_fields_payload_cache: dict[str, tuple[str, bytes]] = {}
_fields_payload_lock = threading.Lock()


def _fields_payload() -> tuple[str, bytes]:
    """Process-stable fields JSON + strong ETag (body hash).

    Serialize the registry once per process and return 304 to clients with
    a matching ETag to save the ~88 KB transfer.
    """
    global _fields_payload_cache
    with _fields_payload_lock:
        cached = _fields_payload_cache.get("v1")
        if cached is not None:
            return cached
        from backend.training.fields.field_registry import get_fields_json

        body = json.dumps(
            {"status": "success", "message": None, "data": get_fields_json()},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        etag = '"' + hashlib.sha1(body).hexdigest() + '"'
        _fields_payload_cache = {"v1": (etag, body)}
        return etag, body


@router.get("/fields")
async def get_fields(request: Request):
    """返回训练字段定义（前端表单渲染 + 后端白名单共用同一数据源）"""
    etag, body = await asyncio.to_thread(_fields_payload)
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag})
    return Response(content=body, media_type="application/json", headers={"ETag": etag})


def _to_picker_path(path) -> str:
    """选择器返回路径：复用可逆逻辑路径转换，不穿透符号链接目录，不可逆时保留绝对路径。"""
    return _constants.to_logical_path(path, preserve_symlinks=True)


@router.get("/file_picker_available")
async def file_picker_available():
    """本地系统文件选择器是否可用（仅 Windows 启用，其余平台使用内置文件浏览器）。"""
    return APIResponseSuccess(data={"available": native_picker_is_available()})


@router.get("/pick_file")
async def pick_file(
    picker_type: str, title: str = "", file_type_label: str = "", all_files_label: str = ""
):
    if not native_picker_is_available():
        return APIResponseFail(message="unavailable / 不可用")
    file_types = None
    if picker_type != "folder":
        pattern = {
            "model-file": "*.safetensors;*.ckpt;*.pt;*.pth",
            "text-file": "*.txt;*.md",
            "image-file": ";".join("*" + ext for ext in SOURCE_IMAGE_EXTENSIONS),
        }.get(picker_type)
        if pattern is None:
            return APIResponseFail(message=f"Invalid picker_type / 无效的选择器类型: {picker_type}")
        file_types = [
            (file_type_label or pattern, pattern),
            (all_files_label or "*.*", "*.*"),
        ]

    if not try_begin_native_picker_session():
        return APIResponse(status="busy")

    def _run_picker() -> str:
        try:
            if picker_type == "folder":
                return open_directory_selector("", title)
            return open_file_selector("", title, file_types)
        finally:
            # 必须在工作线程弹窗真正退出后释放会话锁，防止浏览器刷新/断连取消协程时提前释锁。
            end_native_picker_session()

    try:
        coro = asyncio.get_running_loop().run_in_executor(_get_picker_executor(), _run_picker)
    except Exception:
        end_native_picker_session()
        raise

    result = await coro
    if result == "":
        return APIResponseFail(message="cancelled / 已取消")

    return APIResponseSuccess(data={"path": _to_picker_path(result)})


_TEXT_FILE_EXTS = {".txt", ".md", ".json", ".toml", ".yaml", ".yml"}
_MODEL_FILE_EXTS = {".safetensors", ".ckpt", ".pt", ".pth"}
_STATE_SCAN_SKIP_DIRS = {"sample", "log", "logs"}


def _list_state_dirs(output_root: Path) -> list[dict]:
    """Scan OUTPUT_DIR for valid resumable training state directories."""
    if not output_root.exists():
        return []
    from backend.monitor.artifacts import _dir_summary, _is_training_state_dir, _parse_state_dir
    from backend.training.checkpoint_state import resumable_state

    try:
        resolved_root = output_root.resolve()
    except OSError:
        return []

    results: list[dict] = []
    seen: set[Path] = set()
    pending: list[tuple[Path, int]] = [(output_root, 0)]
    while pending:
        current, depth = pending.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if entry.name.startswith((".", "__")):
                        continue
                    try:
                        if entry.is_symlink() or not entry.is_dir():
                            continue
                        dir_path = Path(entry.path)
                        resolved_dir = dir_path.resolve()
                        if not resolved_dir.is_relative_to(resolved_root) or resolved_dir in seen:
                            continue
                    except OSError:
                        continue

                    if _is_training_state_dir(dir_path):
                        seen.add(resolved_dir)
                        run_dir_hint = dir_path.parent if dir_path.parent != output_root else None
                        if not resumable_state(dir_path, run_dir_hint):
                            continue
                        try:
                            dir_stat = entry.stat()
                            total_size, latest_mtime = _dir_summary(dir_path, dir_stat)
                        except OSError:
                            continue
                        parsed = _parse_state_dir(dir_path, dir_path.name)
                        try:
                            run_name = (
                                dir_path.parent.relative_to(output_root).as_posix()
                                if dir_path.parent != output_root
                                else ""
                            )
                        except ValueError:
                            run_name = dir_path.parent.name if dir_path.parent != output_root else ""
                        results.append({
                            "name": dir_path.name,
                            "path": _to_picker_path(dir_path),
                            "size": total_size,
                            "size_bytes": total_size,
                            "mtime": latest_mtime,
                            "run_name": run_name,
                            "step": parsed.get("ckpt_step"),
                            "epoch": parsed.get("ckpt_epoch"),
                        })
                    elif depth < 3 and entry.name.lower() not in _STATE_SCAN_SKIP_DIRS:
                        pending.append((dir_path, depth + 1))
        except OSError:
            continue

    results.sort(key=lambda item: -float(item.get("mtime") or 0))
    return results


def _list_text_files(roots: tuple[Path, ...], *, max_entries: int = 5000, max_results: int = 500) -> list[dict]:
    """Scan CONFIG_DIR and TRAIN_DIR for text/prompt/knowledge files."""
    results: list[dict] = []
    seen_files: set[Path] = set()
    visited = 0

    for root in roots:
        if not root.exists():
            continue
        try:
            resolved_root = root.resolve()
        except OSError:
            continue
        pending: list[Path] = [root]
        while pending and visited < max_entries and len(results) < max_results:
            current = pending.pop()
            subdirs: list[Path] = []
            try:
                with os.scandir(current) as entries:
                    for entry in entries:
                        if entry.name.startswith((".", "__")):
                            continue
                        visited += 1
                        if visited > max_entries:
                            break
                        try:
                            if entry.is_symlink():
                                continue
                            if entry.is_file():
                                if current == root and (
                                    entry.name == ui_state.STATE_FILENAME
                                    or entry.name.startswith(f"{ui_state.STATE_FILENAME}.corrupt.")
                                ):
                                    continue
                                ext = os.path.splitext(entry.name)[1].lower()
                                if ext not in _TEXT_FILE_EXTS:
                                    continue
                                file_path = Path(entry.path)
                                resolved_file = file_path.resolve()
                                if not resolved_file.is_relative_to(resolved_root) or resolved_file in seen_files:
                                    continue
                                seen_files.add(resolved_file)
                                st = entry.stat()
                                results.append({
                                    "path": _to_picker_path(file_path),
                                    "name": file_path.name,
                                    "size": st.st_size,
                                    "size_bytes": st.st_size,
                                    "mtime": st.st_mtime,
                                })
                                if len(results) >= max_results:
                                    break
                            elif entry.is_dir():
                                sub_path = Path(entry.path)
                                if sub_path.resolve().is_relative_to(resolved_root):
                                    subdirs.append(sub_path)
                        except OSError:
                            continue
            except OSError:
                continue
            pending.extend(reversed(subdirs))

    results.sort(key=lambda item: -float(item.get("mtime") or 0))
    return results


def _writable_roots(*, include_output: bool) -> tuple[Path, ...]:
    """Return allowed writable storage roots (TRAIN_DIR/SD_MODELS_DIR/CONFIG_DIR already follow DATA_DIR)."""
    roots: list[Path] = [TRAIN_DIR, SD_MODELS_DIR, CONFIG_DIR]
    if include_output:
        roots.append(OUTPUT_DIR)
    return tuple(roots)


def _resolve_writable_dir(
    raw_dir: str,
    *,
    allowed_roots: tuple[Path, ...],
    default_dir: Path,
) -> tuple[Path, Path]:
    """Resolve a target directory and strictly enforce confinement within allowed_roots."""
    text = (raw_dir or "").strip() if isinstance(raw_dir, str) else ""
    if "\x00" in text:
        raise ValueError("Invalid path / 无效路径")
    if not text:
        display_path = default_dir
    else:
        candidate = Path(text).expanduser()
        if candidate.is_absolute():
            display_path = candidate
        else:
            parts = candidate.parts
            logical_map = {
                "models": SD_MODELS_DIR,
                "train": TRAIN_DIR,
                "output": OUTPUT_DIR,
                "config": CONFIG_DIR,
            }
            if parts and parts[0] in logical_map:
                display_path = logical_map[parts[0]].joinpath(*parts[1:])
            else:
                display_path = REPO_ROOT / candidate
        display_path = Path(os.path.normpath(str(display_path)))

    resolved = display_path.resolve()
    allowed_resolved = [root.resolve() for root in allowed_roots]
    if not any(resolved.is_relative_to(root) for root in allowed_resolved):
        raise PermissionError("Path is outside allowed writable directories / 路径超出允许的可写目录")
    return display_path, resolved


def _collect_storage_volumes() -> list[dict]:
    """Probe disk space for output, models, and train, deduplicating identical mounts."""
    volumes: list[dict] = []
    by_device: dict[int, dict] = {}
    for key, path in (("output", OUTPUT_DIR), ("models", SD_MODELS_DIR), ("train", TRAIN_DIR)):
        try:
            probe = existing_ancestor(path)
            dev = os.stat(probe).st_dev
            usage = shutil.disk_usage(probe)
        except OSError:
            continue
        existing = by_device.get(dev)
        if existing is not None:
            existing["keys"].append(key)
            continue
        entry = {
            "key": key,
            "keys": [key],
            "path": _to_picker_path(path),
            "free_bytes": usage.free,
            "total_bytes": usage.total,
        }
        by_device[dev] = entry
        volumes.append(entry)
    return volumes


def _list_output_dirs(output_root: Path) -> list[dict]:
    """List OUTPUT_DIR itself and its direct non-hidden subdirectories for output directory selection."""
    if not output_root.exists() or not output_root.is_dir():
        return []
    try:
        resolved_root = output_root.resolve()
        root_mtime = output_root.stat().st_mtime
    except OSError:
        return []

    results: list[dict] = [{
        "path": _to_picker_path(output_root),
        "name": output_root.name or "output",
        "size": 0,
        "size_bytes": 0,
        "mtime": root_mtime,
    }]

    subdirs: list[dict] = []
    try:
        with os.scandir(output_root) as entries:
            for entry in entries:
                if entry.name.startswith((".", "__")):
                    continue
                try:
                    if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                        continue
                    folder = Path(entry.path)
                    if not folder.resolve().is_relative_to(resolved_root):
                        continue
                    mtime = entry.stat(follow_symlinks=False).st_mtime
                except OSError:
                    continue
                subdirs.append({
                    "path": _to_picker_path(folder),
                    "name": entry.name,
                    "size": 0,
                    "size_bytes": 0,
                    "mtime": mtime,
                })
    except OSError:
        return results

    subdirs.sort(key=lambda item: (-item["mtime"], item["name"].lower()))
    results.extend(subdirs)
    return results


@router.get("/get_files")
async def get_files(pick_type) -> APIResponse:
    from backend.regularization.storage import OUTPUT_ROOT as REGULARIZATION_OUTPUT_ROOT

    pick_preset = {
        "model-file": {"type": "file", "path": SD_MODELS_DIR, "exts": _MODEL_FILE_EXTS, "skip_output_noise": False},
        "model-saved-file": {"type": "file", "path": OUTPUT_DIR, "exts": _MODEL_FILE_EXTS, "skip_output_noise": True},
        "train-dir": {"type": "folder", "path": TRAIN_DIR, "exts": None, "skip_output_noise": False},
        "reg-dir": {"type": "folder", "path": REGULARIZATION_OUTPUT_ROOT, "exts": None, "skip_output_noise": False},
    }
    # 目录选择器里无意义的杂项目录
    hidden_dir_names = {".ipynb_checkpoints", ".DS_Store"}

    def list_path_or_files(preset_info):
        path = Path(preset_info["path"])
        file_type = preset_info["type"]
        exts = preset_info["exts"]
        skip_output_noise = bool(preset_info.get("skip_output_noise"))
        result_list = []

        if not path.exists():
            return result_list

        if file_type == "file":
            is_training_state_dir = None
            if skip_output_noise:
                from backend.monitor.artifacts import _is_training_state_dir as is_training_state_dir
            pending: list[Path] = [path]
            while pending:
                current = pending.pop()
                subdirs: list[Path] = []
                try:
                    with os.scandir(current) as entries:
                        for entry in entries:
                            try:
                                if entry.is_dir(follow_symlinks=False):
                                    if entry.name.startswith((".", "__")):
                                        continue
                                    if skip_output_noise:
                                        if entry.name.lower() in _STATE_SCAN_SKIP_DIRS:
                                            continue
                                        sub_path = Path(entry.path)
                                        if is_training_state_dir is not None and is_training_state_dir(sub_path):
                                            continue
                                        subdirs.append(sub_path)
                                    else:
                                        subdirs.append(Path(entry.path))
                                    continue
                                if exts is not None and os.path.splitext(entry.name)[1].lower() not in exts:
                                    continue
                                if not entry.is_file():
                                    continue
                                st = entry.stat()
                            except OSError:
                                continue
                            result_list.append({
                                "path": _to_picker_path(entry.path),
                                "name": entry.name,
                                "size": f"{round(st.st_size / (1024**3), 2)} GB",
                                "size_bytes": st.st_size,
                                "mtime": st.st_mtime,
                            })
                except OSError:
                    continue
                pending.extend(reversed(subdirs))
        elif file_type == "folder":
            folder_entries: list[tuple[Path, str, float]] = []
            try:
                with os.scandir(path) as entries:
                    for dir_entry in entries:
                        if dir_entry.name in hidden_dir_names:
                            continue
                        try:
                            if not dir_entry.is_dir():
                                continue
                            mtime = dir_entry.stat().st_mtime
                        except OSError:
                            continue
                        folder_entries.append((Path(dir_entry.path), dir_entry.name, mtime))
            except OSError:
                return result_list

            def _build_folder_item(item: tuple[Path, str, float]) -> dict:
                folder, name, mtime = item
                result = {
                    "path": _to_picker_path(folder),
                    "name": name,
                    "size": 0,
                    "size_bytes": 0,
                    "mtime": mtime,
                }
                result.update(fs_browser.dataset_folder_stats(folder, include_subsets=False, follow_dir_symlinks=False))
                return result

            if len(folder_entries) <= 1:
                result_list = [_build_folder_item(item) for item in folder_entries]
            else:
                workers = min(4, len(folder_entries))
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=workers,
                    thread_name_prefix="picker-scan",
                ) as pool:
                    result_list = list(pool.map(_build_folder_item, folder_entries))

        return result_list

    if pick_type == "state-dir":
        dirs = await asyncio.to_thread(_list_state_dirs, OUTPUT_DIR)
        return APIResponseSuccess(data={"files": dirs})

    if pick_type == "text-file":
        dirs = await asyncio.to_thread(_list_text_files, (CONFIG_DIR, TRAIN_DIR))
        return APIResponseSuccess(data={"files": dirs})

    if pick_type == "output-dir":
        dirs = await asyncio.to_thread(_list_output_dirs, OUTPUT_DIR)
        return APIResponseSuccess(data={"files": dirs})

    if pick_type not in pick_preset:
        return APIResponseFail(message="Invalid request / 无效请求")

    dirs = await asyncio.to_thread(list_path_or_files, pick_preset[pick_type])
    return APIResponseSuccess(data={"files": dirs})


@router.post("/files/mkdir")
async def create_directory(request: Request):
    """Create a folder inside an allowed writable storage root."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"status": "error", "message": "Invalid JSON body / 请求 JSON 格式无效"})
    if not isinstance(body, dict):
        return JSONResponse(status_code=400, content={"status": "error", "message": "Invalid request body / 请求体无效"})

    parent_raw = body.get("parent", "")
    name_raw = body.get("name", "")
    if parent_raw is not None and not isinstance(parent_raw, str):
        return JSONResponse(status_code=400, content={"status": "error", "message": "Invalid parent path / 父目录无效"})

    try:
        name = fs_browser.validate_folder_name(name_raw)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(exc)})

    allowed_roots = _writable_roots(include_output=True)
    try:
        display_parent, parent_resolved = _resolve_writable_dir(
            parent_raw or "",
            allowed_roots=allowed_roots,
            default_dir=TRAIN_DIR,
        )
    except PermissionError as exc:
        return JSONResponse(status_code=403, content={"status": "error", "message": str(exc)})
    except (ValueError, OSError) as exc:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(exc)})

    def _create_dir() -> tuple[int, dict]:
        allowed_resolved = [root.resolve() for root in allowed_roots]
        if not parent_resolved.exists():
            if parent_resolved in allowed_resolved:
                parent_resolved.mkdir(parents=True, exist_ok=True)
            else:
                return 400, {"status": "error", "message": "Parent directory does not exist / 父目录不存在"}
        if not parent_resolved.is_dir():
            return 400, {"status": "error", "message": "Parent path is not a directory / 父路径不是目录"}

        target = parent_resolved / name
        target_resolved = target.resolve()
        if (
            target_resolved.parent != parent_resolved
            or not any(target_resolved.is_relative_to(root) for root in allowed_resolved)
        ):
            return 403, {"status": "error", "message": "Target path escapes allowed root / 目标路径越界"}
        if target.exists() or is_link_or_junction(target):
            return 409, {"status": "error", "message": "Folder already exists / 目录已存在"}

        target.mkdir(exist_ok=False)
        return 200, {
            "status": "success",
            "path": _to_picker_path(display_parent / name),
            "name": name,
        }

    try:
        status_code, payload = await asyncio.to_thread(_create_dir)
    except OSError as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": f"Failed to create folder: {exc}"})
    if status_code != 200:
        return JSONResponse(status_code=status_code, content=payload)
    return payload


def _fs_browser_roots() -> dict[str, Path]:
    return {
        "models": SD_MODELS_DIR,
        "train": TRAIN_DIR,
        "output": OUTPUT_DIR,
        "config": CONFIG_DIR,
        "repo": REPO_ROOT,
    }


@router.get("/fs/roots")
async def fs_roots():
    """返回内置文件浏览器的项目存储根与本机其他位置。"""
    data = await asyncio.to_thread(fs_browser.list_fs_roots, _fs_browser_roots())
    return APIResponseSuccess(data=data)


@router.get("/fs/list")
async def fs_list(
    path: str = "",
    mode: str = "file",
    exts: str = "",
    show_all: bool = False,
    recursive: bool = False,
    include_roots: bool = False,
):
    """列出单个目录（或受限递归）的文件与子目录，仅做轻量 stat 保证秒开。"""
    if mode not in {"file", "dir", "dest-dir", "state"}:
        return JSONResponse(status_code=400, content={"status": "error", "message": f"Invalid mode: {mode}"})
    roots = _fs_browser_roots()
    ext_list = [e.strip() for e in exts.split(",") if e.strip()] if exts else None
    try:
        data = await asyncio.to_thread(
            fs_browser.list_directory,
            path,
            mode=mode,
            exts=ext_list,
            show_all=show_all,
            recursive=recursive,
            roots=roots,
        )
        if include_roots:
            data["roots"] = await asyncio.to_thread(fs_browser.list_fs_roots, roots)
    except PermissionError as exc:
        return JSONResponse(status_code=403, content={"status": "error", "message": str(exc)})
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(exc)})
    except OSError as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": f"无法读取目录：{exc}"})
    return APIResponseSuccess(data=data)


@router.post("/fs/dir_stats")
async def fs_dir_stats(request: Request):
    """批量异步统计数据集文件夹的图片、打标与子集数。"""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"status": "error", "message": "Invalid JSON body"})
    paths = body.get("paths") if isinstance(body, dict) else None
    if not isinstance(paths, list):
        return JSONResponse(status_code=400, content={"status": "error", "message": "paths must be a list"})
    stats = await asyncio.to_thread(fs_browser.collect_dir_stats, paths, roots=_fs_browser_roots())
    return APIResponseSuccess(data={"stats": stats})


@router.post("/fs/mkdir")
async def fs_mkdir(request: Request):
    """内置文件浏览器建目录接口：支持项目内外任意合法已存在目录，与原生选择器对等。"""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(status_code=400, content={"status": "error", "message": "Invalid JSON body"})
    if not isinstance(body, dict):
        return JSONResponse(status_code=400, content={"status": "error", "message": "Invalid request body"})
    parent_raw = body.get("parent", "")
    name_raw = body.get("name", "")
    if parent_raw is not None and not isinstance(parent_raw, str):
        return JSONResponse(status_code=400, content={"status": "error", "message": "父目录参数无效"})
    status_code, payload = await asyncio.to_thread(
        fs_browser.create_directory_anywhere,
        parent_raw,
        name_raw,
        roots=_fs_browser_roots(),
    )
    if status_code != 200:
        return JSONResponse(status_code=status_code, content=payload)
    return payload


@router.get("/storage/space")
async def storage_space():
    """Return free/total disk space for output, models, and train mounts (deduplicated by device)."""
    volumes = await asyncio.to_thread(_collect_storage_volumes)
    return {"status": "success", "volumes": volumes}


@router.get("/graphic_cards")
async def list_available_cards() -> APIResponse:
    if not printable_devices:
        from backend.utils import devices

        await asyncio.to_thread(devices.wait_for_probe, 10.0)
    if not printable_devices:
        return APIResponse(status="pending")

    return APIResponseSuccess(data={"cards": printable_devices})


@router.get("/system/capabilities")
async def system_capabilities(force_refresh: bool = False, refresh_packages: bool = False) -> dict:
    """返回当前加速后端（CUDA / ROCm / CPU）、显卡列表与运行时能力快照。"""
    from backend.utils.accelerator import get_accelerator_capabilities

    return await asyncio.to_thread(
        get_accelerator_capabilities, force_refresh=force_refresh, refresh_packages=refresh_packages
    )


_sd_scripts_version_cache: dict | None = None


def _read_sd_scripts_version() -> dict:
    """读取 vendor/sd-scripts 的本地版本信息。"""
    global _sd_scripts_version_cache
    with _sd_scripts_version_lock:
        if _sd_scripts_version_cache is not None:
            return _sd_scripts_version_cache
        info, cacheable = _probe_sd_scripts_version()
        if cacheable:
            _sd_scripts_version_cache = info
        return info


def _probe_sd_scripts_version() -> tuple[dict, bool]:
    sd_root = SD_SCRIPTS_DIR
    track_file = VENDOR_ROOT / ".sd-scripts-version"
    info: dict = {
        "local_commit": None,
        "local_branch": None,
        "sync_date": None,
        "repo": "kohya-ss/sd-scripts",
        "tag": None,
        "version_source": "unknown",
    }

    if (sd_root / ".git").exists():
        from backend import launch_utils

        def _git(*args: str) -> str:
            try:
                res = launch_utils.run_capture_text(["git", "-C", str(sd_root), *args], timeout=5)
                return res.stdout.strip() if res.returncode == 0 else ""
            except Exception:
                return ""

        if commit := _git("rev-parse", "--short", "HEAD"):
            info["local_commit"], info["version_source"] = commit, "git"
        if (branch := _git("rev-parse", "--abbrev-ref", "HEAD")) and branch != "HEAD":
            info["local_branch"] = branch
        if (tag_desc := _git("describe", "--tags", "--always")) and (not info["local_commit"] or not tag_desc.startswith(info["local_commit"])):
            info["tag"] = tag_desc.split("-", 1)[0]
        if sync_date := _git("log", "-1", "--format=%ci"):
            info["sync_date"] = sync_date
        if match := re.search(r"github\.com[:/]([^/]+/[^/]+?)(?:\.git)?$", _git("remote", "get-url", "origin")):
            info["repo"] = match.group(1)
        return info, bool(info["local_commit"])

    cacheable = True
    if track_file.exists():
        import datetime
        import tomllib

        try:
            upstream = tomllib.loads(track_file.read_text(encoding="utf-8-sig")).get("upstream", {})
            if isinstance(upstream, dict):
                for src, dst in (("repo", "repo"), ("branch", "local_branch"), ("commit", "local_commit"),
                                 ("sync_date", "sync_date"), ("tag", "tag")):
                    val = upstream.get(src)
                    if src == "sync_date" and isinstance(val, (datetime.date, datetime.datetime)):
                        val = val.isoformat()
                    if not isinstance(val, str) or not val or (src == "commit" and val == "UNKNOWN"):
                        continue
                    if src == "repo" and (len(parts := val.split("/")) != 2 or not all(parts)):
                        continue
                    info[dst] = val
            if info["local_commit"]:
                info["version_source"] = "tracking_file"
                return info, True
        except Exception:
            cacheable = False

    if sd_root.is_dir() and (sd_root / "setup.py").exists():
        info["version_source"] = "inferred"

    return info, cacheable


@router.get("/sd-scripts/status")
async def sd_scripts_status() -> dict:
    """返回 sd-scripts 训练核心的本地版本信息（仅本地，不查询上游）。"""
    info = await asyncio.to_thread(_read_sd_scripts_version)
    repo = info.get("repo") if isinstance(info.get("repo"), str) else ""
    parts = repo.split("/")
    owner, repo_name = parts if len(parts) == 2 and all(parts) else ("kohya-ss", "sd-scripts")
    return {"local": info, "repo_url": f"https://github.com/{owner}/{repo_name}"}


def _ui_state_response(body: APIResponse, status_code: int = 200) -> JSONResponse:
    return JSONResponse(
        content=body.model_dump(),
        status_code=status_code,
        headers={"Cache-Control": "no-store"},
    )


@router.get("/ui-state")
async def get_ui_state():
    """读取持久化在 CONFIG_DIR/ui_state.json 的界面与表单配置。"""
    data = await asyncio.to_thread(ui_state.load_ui_state)
    return _ui_state_response(APIResponseSuccess(data=data))


async def _save_ui_state(request: Request, *, replace: bool) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return _ui_state_response(APIResponseFail(message="Invalid JSON body / 无效的 JSON 请求体"), 400)
    if not isinstance(payload, dict):
        return _ui_state_response(APIResponseFail(message="Payload must be a JSON object / 请求体必须是 JSON 对象"), 400)
    try:
        data = await asyncio.to_thread(
            ui_state.patch_ui_state,
            payload.get("entries" if replace else "set"),
            None if replace else payload.get("remove"),
            replace=replace,
            only_if_missing=replace and bool(payload.get("only_if_missing")),
        )
    except ValueError as exc:
        return _ui_state_response(APIResponseFail(message=str(exc)), 400)
    except OSError as exc:
        return _ui_state_response(APIResponseFail(message=f"Failed to save UI state / 保存界面配置失败: {exc}"), 500)
    return _ui_state_response(APIResponseSuccess(data=data))


@router.patch("/ui-state")
async def update_ui_state(request: Request):
    """增量更新界面与表单配置（写入 CONFIG_DIR/ui_state.json）。"""
    return await _save_ui_state(request, replace=False)


@router.put("/ui-state")
async def replace_ui_state(request: Request):
    """写入完整界面与表单配置（支持仅在配置文件不存在时初始化迁移）。"""
    return await _save_ui_state(request, replace=True)
