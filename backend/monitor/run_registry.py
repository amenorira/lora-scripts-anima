"""训练运行目录注册与安全路径解析。

内部 ``run_dir`` 始终位于项目 ``output/`` 下，保存配置、日志和 TensorBoard
事件；``artifact_dir`` 可以位于任意盘符，保存模型、断点和原始预览图。
所有外部文件访问都必须先通过这里登记的映射，避免监控接口直接接受任意绝对路径。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tomllib
import threading
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.constants import AUTOSAVE_DIR, CONFIG_DIR, OUTPUT_DIR, REPO_ROOT
from backend.training.checkpoint_state import state_resume_status
from backend.utils.file_io import atomic_write_json


log = logging.getLogger(__name__)

RUN_META_NAME = "task_meta.json"
RUN_SCHEMA_VERSION = 2
_task_paths: dict[str, Path] = {}
_task_paths_lock = threading.RLock()
_delete_lock = threading.Lock()


class RunDeletionError(OSError):
    """Monitoring files remain; keep the record visible for a retry."""

    def __init__(self, failures: list[str]):
        self.failures = tuple(failures)
        super().__init__("Some files could not be removed / 部分文件无法删除: " + ", ".join(failures))


def normalize_run_status(value: Any) -> str:
    return {
        "completed": "completed", "finished": "completed",
        "failed": "failed", "error": "failed", "timeout": "failed",
        "terminated": "terminated", "stopped": "stopped",
    }.get(str(value or "").lower(), "unknown")


def _invalidate_history() -> None:
    from backend.monitor.history import invalidate_history_cache
    invalidate_history_cache()


def _remember_task_path(task_id: str, path: Path) -> None:
    with _task_paths_lock:
        _task_paths.pop(task_id, None)
        _task_paths[task_id] = path
        while len(_task_paths) > 200:
            _task_paths.pop(next(iter(_task_paths)))

_CONTROL_FILES = {
    "config.toml",
    "training.yaml",
    "run_info.txt",
    "output_dir.txt",
    "prompts.txt",
    "result.json",
    "error.log",
}


def _map_relative_storage_path(value: Path) -> Path:
    """将逻辑相对路径映射到对应存储根目录（兼容软链接与外部 OUTPUT_DIR / CONFIG_DIR）。"""
    parts = value.parts
    if parts and parts[0] == "output":
        return OUTPUT_DIR.joinpath(*parts[1:])
    if parts and parts[0] == "config":
        return CONFIG_DIR.joinpath(*parts[1:])
    return REPO_ROOT / value


def resolve_user_path(path: str | Path) -> Path:
    """将用户路径解析为绝对路径；相对路径以项目根目录或逻辑存储根目录为基准。"""
    value = Path(path).expanduser()
    if not value.is_absolute():
        if value.parts and value.parts[0] == "output":
            value = OUTPUT_DIR.joinpath(*value.parts[1:])
        else:
            value = REPO_ROOT / value
    return value.resolve()


def _resolve_internal_run_dir_with_rel(run_dir: str | Path) -> tuple[Path, str] | None:
    """解析并验证内部运行目录必须严格位于 OUTPUT_DIR 下，返回 (resolved, posix_rel)。"""
    if not str(run_dir or "").strip():
        return None
    value = Path(run_dir).expanduser()
    if not value.is_absolute():
        if value.parts and value.parts[0] == "output":
            value = OUTPUT_DIR.joinpath(*value.parts[1:])
        else:
            value = REPO_ROOT / value
    try:
        output_root = OUTPUT_DIR.resolve()
        resolved = value.resolve()
        rel = resolved.relative_to(output_root)
        if not rel.parts:
            return None
        return resolved, rel.as_posix()
    except (OSError, ValueError):
        return None


def resolve_internal_run_dir(run_dir: str | Path) -> Path | None:
    """解析并验证内部运行目录必须严格位于 OUTPUT_DIR 下（拒绝根目录本身及越界路径）。"""
    resolved = _resolve_internal_run_dir_with_rel(run_dir)
    return resolved[0] if resolved is not None else None


def resolve_run_dir_path(run_dir: str | Path) -> Path:
    """优先解析内部运行目录，否则按通用用户路径解析。"""
    return resolve_internal_run_dir(run_dir) or resolve_user_path(run_dir)


def run_dir_ref(run_dir: str | Path) -> str:
    """返回供 API/前端使用的规范逻辑运行目录（output/<subpath>）。"""
    resolved = _resolve_internal_run_dir_with_rel(run_dir)
    if resolved is None:
        raise ValueError(f"Invalid internal run directory: {run_dir}")
    return f"output/{resolved[1]}"


def artifact_dir_ref(artifact: Path) -> str:
    """返回供记录存储的产物目录：OUTPUT_DIR 或项目内存相对路径，项目外存绝对路径。

    产物目录位于 OUTPUT_DIR 内（如默认 ``./output``、软链接 output/ 或外部 ANIMA_OUTPUT_DIR）
    时以逻辑 ``output/<subpath>`` 存储，保证运行目录在机器间迁移后仍可解析；
    跨盘/项目外目录保留绝对路径。
    """
    resolved_artifact = artifact.resolve()
    output_root = OUTPUT_DIR.resolve()
    try:
        rel = resolved_artifact.relative_to(output_root).as_posix()
        return "output" if rel == "." else f"output/{rel}"
    except ValueError:
        pass
    root = REPO_ROOT.resolve()
    try:
        resolved_artifact.relative_to(root)
    except ValueError:
        return str(resolved_artifact)
    return os.path.relpath(resolved_artifact, root).replace("\\", "/")


def write_output_dir_reference(run_dir: str | Path, artifact_dir: str | Path) -> None:
    """在项目内运行目录写入实际模型产物位置，便于直接从文件管理器定位。"""
    try:
        reference_path = Path(run_dir) / "output_dir.txt"
        reference_path.write_text(
            "Artifact directory / 模型产物目录\n"
            "Models, checkpoints, training states, and previews are saved here.\n"
            "模型、检查点、训练状态和预览图保存在此处。\n"
            "\n"
            f"{artifact_dir}\n",
            encoding="utf-8",
        )
    except OSError as e:
        log.warning(f"Failed to write output_dir.txt / 写入失败: {e}")


def write_run_record(
    run_dir: str | Path,
    *,
    artifact_dir: str | Path,
    task_id: str | None = None,
    output_base_dir: str | Path | None = None,
    autosave_file: str | Path | None = None,
    imported: bool = False,
    extra: dict[str, Any] | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """写入版本化运行记录并返回记录内容。"""
    internal = resolve_internal_run_dir(run_dir)
    if internal is None:
        raise ValueError(f"run_dir must be inside output/: {run_dir}")
    internal.mkdir(parents=True, exist_ok=True)
    artifact = resolve_user_path(artifact_dir)

    record = {
        "schema_version": RUN_SCHEMA_VERSION,
        "task_id": task_id,
        "run_dir": run_dir_ref(internal),
        "artifact_dir": artifact_dir_ref(artifact),
        "output_base_dir": str(output_base_dir) if output_base_dir is not None else str(artifact.parent),
        "autosave_file": str(autosave_file) if autosave_file else "",
        "created_at": created_at or datetime.now().isoformat(),
        "imported": bool(imported),
        "deleted": False,
        "extra": extra or {},
    }
    if imported:
        record["imported_at"] = datetime.now().isoformat()
    atomic_write_json(internal / RUN_META_NAME, record)
    _invalidate_history()
    if task_id:
        _remember_task_path(task_id, internal)
    return record


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def _config_output_dir(run_dir: Path) -> str | None:
    value = read_run_config(run_dir).get("output_dir")
    return str(value) if value else None


@lru_cache(maxsize=32)
def _read_config_revision(path: Path, mtime_ns: int, size: int) -> dict:
    with path.open("rb") as handle:
        return tomllib.load(handle)


@lru_cache(maxsize=64)
def _read_meta_revision(path: Path, revision: tuple[int, int, int, int]) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def read_run_config(run_dir: str | Path) -> dict:
    """Read this run's immutable config; never substitute another run's autosave."""
    return _read_config_file(Path(run_dir) / "config.toml")


def _read_config_file(path: Path) -> dict:
    try:
        stat = path.stat()
        return _read_config_revision(path, stat.st_mtime_ns, stat.st_size)
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        log.warning("Cannot read run configuration / 无法读取运行配置 %s: %s", path, exc)
        return {}


def _preview_enabled(run_dir: Path, extra: dict[str, Any]) -> bool | None:
    """Recover Krea 2 records created before preview metadata was accurate."""
    enabled = extra.get("preview_enabled")
    if enabled is not False or extra.get("profile_id") != "krea2-lora" or extra.get("operation") == "krea2_cache":
        return enabled
    if "sample_prompts" in extra:
        return bool(extra["sample_prompts"])
    config = read_run_config(run_dir)
    if not config:
        return None
    # The Krea launcher writes this field only when sampling is enabled.
    return bool(config.get("sample_prompts"))


def _run_dir_holds_artifacts(run_dir: Path) -> bool:
    """运行目录自身是否承载训练产物（整个运行目录被拷贝/搬迁的场景）。

    与 ``artifacts.LORA_EXTENSIONS`` 保持一致；此处不能导入 artifacts（循环依赖），
    故内联模型扩展名集合。只有运行目录内确实存在模型或预览产物
    才认为发生了整体搬迁，避免误修"产物目录暂不可用"的正常记录。
    """
    if not run_dir.is_dir():
        return False
    if (run_dir / "sample").is_dir():
        return True
    return any(run_dir.glob("*.safetensors")) or any(run_dir.glob("*.pt")) or any(run_dir.glob("*.pth"))


def _repair_artifact_location(run_dir: Path, meta: dict[str, Any], artifact: Path) -> None:
    """将运行记录中的产物目录修复为本机真实位置（原子写、幂等）。"""
    atomic_write_json(run_dir / RUN_META_NAME, {**meta, "artifact_dir": artifact_dir_ref(artifact)})
    write_output_dir_reference(run_dir, artifact)


def load_run_record(
    run_dir: str | Path,
    *,
    include_deleted: bool = False,
    use_local_fallback: bool = True,
) -> dict[str, Any] | None:
    """读取运行记录，并兼容没有 v2 metadata 的旧项目内运行。"""
    resolved_pair = _resolve_internal_run_dir_with_rel(run_dir)
    if resolved_pair is None:
        return None
    internal, rel_posix = resolved_pair
    if not internal.is_dir():
        return None
    canonical_run_dir = f"output/{rel_posix}"

    meta_path = internal / RUN_META_NAME
    try:
        stat = meta_path.stat()
        meta = _read_meta_revision(meta_path, (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        meta = {}
    extra = meta.get("extra") if isinstance(meta.get("extra"), dict) else {}
    if meta.get("deleted") and not include_deleted:
        return None

    artifact_raw = meta.get("artifact_dir")
    if not artifact_raw:
        artifact_raw = extra.get("output_dir")
    if not artifact_raw:
        artifact_raw = _config_output_dir(internal)
    if not artifact_raw:
        artifact = internal
    elif isinstance(artifact_raw, str) and artifact_raw.replace("\\", "/").rstrip("/") == canonical_run_dir:
        artifact = internal
    else:
        try:
            artifact = resolve_user_path(artifact_raw)
        except (OSError, ValueError):
            artifact = Path(artifact_raw)

    # 运行目录可能整体迁移到本机 output/。原产物目录失效且运行目录
    # 已包含训练产物时，将实际位置写回运行记录。
    artifact_available = artifact.is_dir()
    if not artifact_available and use_local_fallback and not meta.get("deleted"):
        if _run_dir_holds_artifacts(internal):
            artifact = internal
            artifact_available = True
            if not meta.get("deletion_pending"):
                # Keep the source identity when permanently relocating a copied run.
                meta = {**meta, "source_artifact_dir": meta.get("source_artifact_dir") or str(artifact_raw)}
                _repair_artifact_location(internal, meta, artifact)
        elif any(path.is_dir() and not path.is_symlink() and state_resume_status(path, internal) != "incomplete"
                 for path in internal.glob("*-state")):
            # A copied state is usable locally even if the original drive reconnects later.
            artifact = internal
            artifact_available = True

    output_base = meta.get("output_base_dir")
    if not output_base:
        output_base = str(artifact.parent) if artifact != internal else str(OUTPUT_DIR)

    try:
        schema_version = int(meta.get("schema_version") or 1)
    except (TypeError, ValueError):
        schema_version = 1
    gpu_ids = extra.get("gpu_ids")
    gpu_processes = None
    if isinstance(gpu_ids, list):
        gpu_processes = max(1, len(gpu_ids))
    elif "gpu_ids" in extra and gpu_ids is None:
        gpu_processes = 1
    return {
        **meta,
        "extra": extra,
        "schema_version": schema_version,
        "gpu_processes": gpu_processes,
        "task_id": meta.get("task_id"),
        "run_dir": canonical_run_dir,
        "run_path": internal,
        "artifact_dir": str(artifact),
        "artifact_path": artifact,
        "artifact_available": artifact_available,
        "artifact_external": artifact != internal,
        "preview_enabled": _preview_enabled(internal, extra),
        "output_base_dir": str(output_base),
        "deleted": bool(meta.get("deleted", False)),
        "imported": bool(meta.get("imported", False)),
    }


def iter_run_records(*, include_deleted: bool = False) -> list[dict[str, Any]]:
    if not OUTPUT_DIR.exists():
        return []
    records: list[dict[str, Any]] = []
    for candidate in OUTPUT_DIR.iterdir():
        if not candidate.is_dir() or candidate.name.startswith((".", "__")):
            continue
        try:
            record = load_run_record(candidate, include_deleted=include_deleted)
        except (OSError, TypeError, ValueError) as exc:
            log.warning("Skipping unreadable run record %s: %s", candidate, exc)
            continue
        if record:
            records.append(record)
    return records


def find_run_record_by_task_id(task_id: str) -> dict[str, Any] | None:
    if not task_id:
        return None
    with _task_paths_lock:
        path = _task_paths.get(task_id)
    if path:
        record = load_run_record(path)
        if record and record.get("task_id") == task_id:
            return record
        with _task_paths_lock:
            _task_paths.pop(task_id, None)
    for record in iter_run_records():
        if record.get("task_id") == task_id:
            _remember_task_path(task_id, Path(record["run_path"]))
            return record
    return None


def resolve_artifact_file(run_dir: str | Path, relative_path: str | Path, *, preserve_entry: bool = False) -> Path | None:
    """在已登记产物目录内安全解析相对文件路径。"""
    record = load_run_record(run_dir)
    if not record:
        return None
    relative = Path(relative_path)
    if relative.is_absolute():
        return None
    root = record["artifact_path"]
    try:
        entry = root / relative
        candidate = entry.resolve()
        candidate.relative_to(root)
    except (OSError, ValueError, RuntimeError):
        return None
    return entry if preserve_entry else candidate


def mark_run_deleted(run_dir: str | Path) -> bool:
    """删除内部监控数据但保留模型、断点和 sample/，并写入防重导标记。"""
    with _delete_lock:
        try:
            return _delete_run_files(run_dir)
        finally:
            _invalidate_history()


def _run_prompt_snapshot(run_dir: Path, config: dict) -> Path | None:
    """Recognize launcher-owned prompt files, including paths saved before a move."""
    prompt = Path(str(config.get("sample_prompts") or "").replace("\\", "/"))
    if prompt.name not in {"prompts.json", "prompts.txt"}:
        return None
    local = run_dir / prompt.name
    log = Path(str(config.get("logging_dir") or "").replace("\\", "/"))
    if prompt == local or (log.name == "log" and log.parent != Path(".") and prompt.parent == log.parent):
        return local
    return None


def reusable_prompt_file(record: dict, source: str) -> str:
    raw = source.strip().replace("\\", "/")
    candidate = Path(raw).expanduser()
    if candidate.is_absolute():
        if candidate.is_file():
            return source
    elif (REPO_ROOT / candidate).is_file() or _map_relative_storage_path(candidate).is_file():
        return source
    run_dir = Path(record["run_path"])
    config = read_run_config(run_dir)
    locations = [run_dir]
    if record.get("imported") and record["artifact_available"]:
        # Earlier legacy imports left the JSON snapshot in the original run.
        locations.append(Path(record["artifact_path"]))
    for directory in locations:
        snapshot = _run_prompt_snapshot(directory, config)
        if snapshot and snapshot.is_file():
            return str(snapshot)
    return source


def _delete_run_files(run_dir: str | Path) -> bool:
    # Keep the registered location through partial cleanup and after the disk reconnects.
    record = load_run_record(run_dir, include_deleted=True, use_local_fallback=False)
    if not record:
        return False
    if record.get("deleted"):
        return True
    internal = Path(record["run_path"])
    artifact = Path(record["artifact_path"])
    tombstone = {
        key: value for key, value in record.items()
        if key not in {"run_path", "artifact_path", "artifact_available"}
    }
    started_at = record.get("snapshot_time") or record.get("created_at")
    if record.get("imported") and not record.get("imported_at"):
        tombstone["imported_at"] = record.get("created_at") or datetime.now().isoformat()
        config_path = internal / "config.toml"
        if config_path.is_file():
            started_at = datetime.fromtimestamp(config_path.stat().st_mtime).isoformat()
    # Persist enough to display and retry a partially cleaned record, including
    # when config.toml was removed before another file failed.
    tombstone.update({
        "deletion_pending": True,
        "deletion_config": record.get("deletion_config") or read_run_config(internal),
        "deletion_result": record.get("deletion_result") or _load_json(internal / "result.json") or {},
        "created_at": started_at or datetime.fromtimestamp(internal.stat().st_mtime).isoformat(),
    })
    if artifact == internal and not tombstone.get("source_artifact_dir"):
        # Recover the source of a run relocated before the registry preserved it.
        source = record["extra"].get("legacy_source") or tombstone["deletion_config"].get("output_dir")
        if source:
            tombstone["source_artifact_dir"] = source
    atomic_write_json(internal / RUN_META_NAME, tombstone)
    failures = []
    files = _CONTROL_FILES
    snapshot = _run_prompt_snapshot(internal, tombstone["deletion_config"])
    if snapshot:
        files = files | {snapshot.name}
    for name in files:
        try:
            (internal / name).unlink(missing_ok=True)
        except OSError:
            failures.append(name)
    for log_file in internal.glob("train_*.log"):
        try:
            log_file.unlink(missing_ok=True)
        except OSError:
            failures.append(log_file.name)
    for directory in (internal / "log", internal / "logs"):
        if directory.is_dir():
            try:
                shutil.rmtree(directory)
            except OSError:
                failures.append(directory.name)
    if failures:
        tombstone["deletion_errors"] = failures
        atomic_write_json(internal / RUN_META_NAME, tombstone)
        raise RunDeletionError(failures)
    for key in ("deletion_pending", "deletion_config", "deletion_result", "deletion_errors"):
        tombstone.pop(key, None)
    tombstone.update({
        "schema_version": RUN_SCHEMA_VERSION,
        "run_dir": run_dir_ref(internal),
        "artifact_dir": artifact_dir_ref(artifact),
        "deleted": True,
        "deleted_at": datetime.now().isoformat(),
    })
    atomic_write_json(internal / RUN_META_NAME, tombstone)
    return True


def _safe_import_name(artifact_dir: Path) -> str:
    base = "".join(c if c.isalnum() or c in "._-" else "_" for c in artifact_dir.name).strip("._-")
    base = base or "imported_run"
    candidate = OUTPUT_DIR / base
    if not candidate.exists():
        return base
    existing = load_run_record(candidate, include_deleted=True)
    if existing and Path(existing["artifact_path"]).resolve() == artifact_dir.resolve():
        return base
    digest = hashlib.sha1(str(artifact_dir.resolve()).encode("utf-8", errors="ignore")).hexdigest()[:8]
    return f"{base}_imported_{digest}"


def _copy_legacy_control_files(source: Path, destination: Path, autosave: Path, params: dict) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    snapshot = _run_prompt_snapshot(source, read_run_config(source) or params)
    for name in _CONTROL_FILES | ({snapshot.name} if snapshot else set()):
        source_file = source / name
        if source_file.is_file():
            try:
                shutil.copy2(source_file, destination / name)
            except OSError:
                pass
    if not (destination / "config.toml").exists():
        try:
            shutil.copy2(autosave, destination / "config.toml")
        except OSError:
            pass
    for log_file in source.glob("train_*.log"):
        try:
            shutil.copy2(log_file, destination / log_file.name)
        except OSError:
            pass
    source_log = source / "log"
    destination_log = destination / "log"
    if source_log.is_dir():
        for file in source_log.rglob("*"):
            if not file.is_file():
                continue
            try:
                relative = file.relative_to(source_log)
                target = destination_log / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists() or target.stat().st_size != file.stat().st_size:
                    shutil.copy2(file, target)
            except OSError:
                continue


def import_legacy_external_runs(limit: int = 50) -> dict[str, int]:
    """从 autosave 幂等导入旧的项目外运行记录，不复制模型和预览图。"""
    stats = {"imported": 0, "skipped": 0, "unavailable": 0}
    if not AUTOSAVE_DIR.exists():
        return stats
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    known_artifacts: set[str] = set()
    for record in iter_run_records(include_deleted=True):
        source = record.get("source_artifact_dir") or record["extra"].get("legacy_source")
        if not source and (record["deleted"] or record.get("deletion_pending")) and record["artifact_path"] == record["run_path"]:
            # Old markers may only identify the original output through their launch metadata or autosave.
            source = record["extra"].get("output_dir")
            if not source and record.get("autosave_file"):
                autosave_raw = Path(record["autosave_file"]).expanduser()
                candidates = (
                    (autosave_raw,)
                    if autosave_raw.is_absolute()
                    else (REPO_ROOT / autosave_raw, _map_relative_storage_path(autosave_raw))
                )
                for autosave in candidates:
                    try:
                        if autosave.resolve().parent == AUTOSAVE_DIR.resolve():
                            source = _read_config_file(autosave).get("output_dir")
                            break
                    except OSError:
                        continue
        for location in (record["artifact_path"], source):
            if location:
                try:
                    known_artifacts.add(os.path.normcase(str(resolve_user_path(location))))
                except (OSError, ValueError):
                    continue

    configs = sorted(
        AUTOSAVE_DIR.glob("*.toml"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )[:limit]
    for autosave in configs:
        try:
            with autosave.open("rb") as handle:
                params = tomllib.load(handle)
        except (OSError, tomllib.TOMLDecodeError):
            stats["skipped"] += 1
            continue
        output_dir = params.get("output_dir")
        if not output_dir:
            stats["skipped"] += 1
            continue
        try:
            artifact = resolve_user_path(str(output_dir))
            artifact.relative_to(OUTPUT_DIR.resolve())
            stats["skipped"] += 1
            continue
        except ValueError:
            pass
        except OSError:
            stats["unavailable"] += 1
            continue

        key = os.path.normcase(str(artifact))
        if key in known_artifacts:
            stats["skipped"] += 1
            continue
        if not artifact.is_dir():
            stats["unavailable"] += 1
            continue

        internal = OUTPUT_DIR / _safe_import_name(artifact)
        _copy_legacy_control_files(artifact, internal, autosave, params)
        old_meta = _load_json(artifact / RUN_META_NAME) or {}
        old_extra = old_meta.get("extra") if isinstance(old_meta.get("extra"), dict) else {}
        source_config = artifact / "config.toml"
        started_at = old_meta.get("created_at") or old_meta.get("snapshot_time") or datetime.fromtimestamp(
            (source_config if source_config.is_file() else autosave).stat().st_mtime
        ).isoformat()
        write_run_record(
            internal,
            artifact_dir=artifact,
            task_id=old_meta.get("task_id"),
            output_base_dir=str(artifact.parent),
            autosave_file=autosave,
            imported=True,
            extra={**old_extra, "legacy_source": str(artifact)},
            created_at=started_at,
        )
        known_artifacts.add(key)
        stats["imported"] += 1
    return stats
