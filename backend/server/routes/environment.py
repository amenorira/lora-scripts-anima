"""Environment-management routes and their in-memory background jobs."""

import asyncio
import importlib
import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Request

from backend.constants import REPO_ROOT, SD_MODELS_DIR
from backend.core.install_jobs import InstallJobs
from backend.core.realtime import realtime_tasks
from backend.log import log
from backend.server.routes.flash_attention import router as flash_attention_router
from backend.server.routes.moss_acceleration import router as moss_acceleration_router


def package_version(name: str) -> str | None:
    import importlib.metadata

    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

router = APIRouter()
router.include_router(flash_attention_router)
router.include_router(moss_acceleration_router)

# ── Generic pip-install jobs ─────────────────────────────────

_xformers_jobs = InstallJobs("xformers", log_lines=20)
_triton_jobs = InstallJobs("triton", log_lines=20)


def _pip_install(emit, cmd: list[str], max_retries: int = 2) -> int:
    """Stream pip output into the shared task log, retrying only automatic mirrors on the default index."""
    from tools.network_mirror import select_pip_index, upgrade_http_pip_mirror_env

    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    no_index = any(arg.split("=", 1)[0] == "--no-index" for arg in cmd)
    has_explicit_index = any(arg.split("=", 1)[0] in {"--index-url", "--pypi-url", "-i"} for arg in cmd)
    if not no_index:
        env, _ = upgrade_http_pip_mirror_env(env, include_index_url=not has_explicit_index)
    auto_index = None
    if not no_index and not has_explicit_index:
        inherited = env.get("ANIMA_AUTO_PIP_INDEX_URL")
        auto_index = inherited if inherited and inherited == env.get("PIP_INDEX_URL") else select_pip_index(env=env)
        if auto_index:
            env["PIP_INDEX_URL"] = auto_index

    for attempt in range(max_retries + 1):
        if attempt == 1 and auto_index:
            env.pop("PIP_INDEX_URL")
            emit(message="[RETRY] Falling back to pip's configured or default index. / 自动镜像安装失败，回退到 pip 的配置源或默认源。")
        if attempt:
            emit(message=f"[RETRY] Attempt {attempt + 1}/{max_retries + 1}...")
        try:
            # Text mode translates progress updates ending in CR. The context waits for pip
            # even if consuming its output fails, before the installer releases the claim.
            with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  encoding="utf-8", errors="replace") as process:
                for line in process.stdout:
                    emit(message=line.rstrip("\r\n"))
            code = process.returncode
        except OSError as exc:
            emit(message=f"[ERROR] {exc}")
            code = -1
        if not code or attempt == max_retries:
            return code
        emit(message=f"[RETRY] Failed with code {code}, retrying in {2 ** attempt}s...")
        time.sleep(2 ** attempt)


# ── Anima model downloads ─────────────────────────────────────

_download_jobs: dict[str, dict] = {}
_download_jobs_lock = threading.Lock()


def _remove_download_job(job_id: str) -> None:
    with _download_jobs_lock:
        _download_jobs.pop(job_id, None)


def _download_job_snapshot(job_id: str) -> dict:
    with _download_jobs_lock:
        job = _download_jobs.get(job_id)
        if job:
            return {
                "status": "finished" if job.get("done") and job.get("success") is not False else ("error" if job.get("done") else "running"),
                "progress": dict(job.get("progress", {})),
                "log": list(job.get("log", [])),
                "done": job.get("done", False),
                "success": job.get("success"),
                "elapsed": time.time() - job.get("start", 0),
            }
    return {
        "status": "error",
        "done": True,
        "error_code": "environmentJobNotFound",
        "progress": {
            "phase": "error",
            "error": "Job not found / 任务不存在",
            "error_code": "environmentJobNotFound",
        },
        "log": [],
    }


class _UnknownDownloadTargetError(RuntimeError):
    def __init__(self, group: str | None, only_file: str | None) -> None:
        self.group = group or "-"
        self.only_file = only_file or "-"
        super().__init__(
            f"Unknown model or group / 未知模型或分组: group={self.group}, file={self.only_file}"
        )


def _start_download_job(only_file: str | None = None, group: str | None = None) -> str | None:
    """启动训练模型下载后台线程，已有下载任务时返回 None。"""
    from backend.utils.downloader import download_progress
    from tools.download_models import download_model_files, select_model_files

    files = select_model_files(group=group, file=only_file)
    if not files:
        raise _UnknownDownloadTargetError(group, only_file)

    job_id = uuid4().hex[:12]
    shared_progress: dict = {"group": group or "all"}
    log_lines: deque[str] = deque(maxlen=50)
    with _download_jobs_lock:
        if any(not job.get("done") for job in _download_jobs.values()):
            return None
        _download_jobs[job_id] = {
            "start": time.time(),
            "done": False,
            "progress": shared_progress,
            "log": log_lines,
            "only_file": only_file,
            "group": group,
        }

    def _run():
        def _on_log(message: str):
            with _download_jobs_lock:
                log_lines.append(message)
            try:
                log.info(f"[model-dl] {message}")
            except Exception:
                pass

        try:
            with download_progress(shared_progress, _download_jobs_lock) as on_progress:
                paths = download_model_files(
                    dest_dir=SD_MODELS_DIR, progress=shared_progress, files=files,
                    on_log=_on_log, on_progress=on_progress, progress_lock=_download_jobs_lock,
                )
            success = any(path != Path(".") for path in paths) if only_file else all(path != Path(".") for path in paths)
            with _download_jobs_lock:
                _download_jobs[job_id]["done"] = True
                _download_jobs[job_id]["success"] = success
                shared_progress.setdefault("phase", "done" if success else "error")
        except Exception as exc:
            with _download_jobs_lock:
                log_lines.append(f"[ERROR] {exc}")
                shared_progress.update({
                    "phase": "error",
                    "error": str(exc),
                    "error_code": "environmentModelDownloadFailed",
                    "error_details": str(exc),
                })
                _download_jobs[job_id]["done"] = True
                _download_jobs[job_id]["success"] = False

    try:
        threading.Thread(target=_run, daemon=True).start()
    except RuntimeError:
        with _download_jobs_lock:
            _download_jobs.pop(job_id, None)
        raise
    return job_id


@router.get("/anima-model/status")
async def anima_model_status() -> dict:
    """扫描 models/ 目录，返回全部训练模型的下载状态。"""
    from tools.download_models import list_local_model_files

    files = await asyncio.to_thread(list_local_model_files, SD_MODELS_DIR)
    try:
        dest_dir_rel = SD_MODELS_DIR.relative_to(REPO_ROOT).as_posix() + "/"
    except ValueError:
        dest_dir_rel = str(SD_MODELS_DIR).replace("\\", "/").rstrip("/") + "/"
    for file in files:
        file["dest_path"] = dest_dir_rel + file.get("filename", "")
    return {"files": files, "dest_dir": dest_dir_rel}


@router.post("/anima-model/download")
async def anima_model_download(request: Request) -> dict:
    """启动后台模型下载。可按 group 批量下载，或按 group + file 下载单个文件。"""
    only_file = None
    group = None
    try:
        body = await request.json()
        only_file = body.get("file") or None
        group = body.get("group") or None
    except Exception:
        pass
    try:
        job_id = await asyncio.to_thread(_start_download_job, only_file, group)
    except _UnknownDownloadTargetError as exc:
        return {
            "success": False,
            "message": str(exc),
            "error_code": "environmentUnknownModel",
            "error_params": {"group": exc.group, "file": exc.only_file},
        }
    except Exception as exc:
        return {
            "success": False,
            "message": str(exc),
            "error_code": "environmentDownloadStartFailed",
            "error_details": str(exc),
        }
    if job_id is None:
        return {"success": False, "message": "A download is already running / 已有下载任务进行中", "error_code": "environmentDownloadBusy"}
    await realtime_tasks.register(
        job_id,
        "model-download",
        lambda job_id=job_id: _download_job_snapshot(job_id),
        on_expire=lambda: _remove_download_job(job_id),
    )
    return {"success": True, "job_id": job_id}


# ── xformers and Triton ───────────────────────────────────────

_XF_BLOCKED = {
    "rocm_unsupported": (
        "environmentXformersRocmNotNeeded",
        "xFormers is not needed on AMD ROCm; PyTorch built-in SDPA (AOTriton) attention acceleration is used by default. / "
        "AMD ROCm 无需安装 xFormers，训练默认使用 PyTorch 内置 SDPA（AOTriton）注意力加速。",
    ),
}
_TRITON_BLOCKED = {
    "bundled_with_rocm": (
        "Linux ROCm bundles pytorch-triton-rocm with PyTorch; installing PyPI triton would overwrite it. / "
        "Linux ROCm 已随 PyTorch 内置 pytorch-triton-rocm，禁止通过 pip 安装以避免覆盖破坏环境。"
    ),
    "rocm_windows_unsupported": "Triton is not supported on Windows ROCm. / Windows ROCm 暂不支持安装 Triton。",
}
_TRITON_NOTES = {
    "bundled_with_rocm": (
        "Triton (pytorch-triton-rocm) is bundled with Linux ROCm PyTorch and should not be installed from PyPI / "
        "Triton（pytorch-triton-rocm）随 Linux ROCm PyTorch 一并分发，无需从 PyPI 单独安装"
    ),
    "rocm_windows_unsupported": (
        "Standalone dynamic Triton compilation is not yet available on Windows ROCm (built-in SDPA / AOTriton attention still works) / "
        "Windows ROCm 暂不提供独立的 Triton 动态编译包（不影响内置 SDPA / AOTriton 注意力加速）"
    ),
    "no_gpu": "No GPU detected; Triton installation is unavailable / 未检测到可用 GPU，无法安装 Triton",
}
_TRITON_RANGES = (("2.12.1", ">=3.7.1,<3.8"), ("2.12", ">=3.7,<3.8"), ("2.10", ">=3.6,<3.7"), ("2.9", ">=3.5,<3.6"))


def _cuda_version_no_import(torch_version: str | None, caps: dict) -> str | None:
    if torch_version:
        from tools.runtime_profiles import parse_torch_wheel_tag

        backend, ver = parse_torch_wheel_tag(torch_version)
        if backend == "cuda" and ver:
            return ver
    return caps.get("backend_version") if caps.get("backend") == "cuda" else None


def _xformers_status_sync() -> dict:
    from backend.utils.accelerator import get_accelerator_capabilities

    importlib.invalidate_caches()
    caps = get_accelerator_capabilities()
    xf_cap = caps.get("capabilities", {}).get("xformers", {})
    backend, backend_label = str(caps.get("backend") or "cpu"), str(caps.get("backend_label") or "CPU")
    version, torch_version = package_version("xformers"), package_version("torch")
    return {
        "supported": xf_cap.get("supported"), "installed": version is not None, "version": version,
        "backend": backend, "backend_label": backend_label,
        "can_install": bool(xf_cap.get("can_install", False)), "reason": xf_cap.get("reason"),
        "env": {
            "python_tag": f"cp{sys.version_info.major}{sys.version_info.minor}",
            "torch_ver": torch_version, "cuda_ver": _cuda_version_no_import(torch_version, caps),
            "backend": backend, "backend_label": backend_label,
        },
    }


@router.get("/xformers/status")
async def xformers_status() -> dict:
    return await asyncio.to_thread(_xformers_status_sync)


@router.post("/xformers/install")
async def xformers_install() -> dict:
    status = await asyncio.to_thread(_xformers_status_sync)
    if not status.get("can_install"):
        reason = status.get("reason") or "unsupported_backend"
        code, message = _XF_BLOCKED.get(
            reason,
            ("environmentXformersCudaRequired",
             "xFormers installation requires an NVIDIA CUDA GPU environment. / 安装 xFormers 需要 NVIDIA CUDA GPU 环境。"),
        )
        return {"success": False, "reason": reason, "error_code": code, "message": message}

    from tools.ensure_runtime import XFORMERS

    command = [sys.executable, "-m", "pip", "install", "--upgrade", "--force-reinstall",
               "--no-deps", "--progress-bar", "on", f"xformers=={XFORMERS}"]
    torch_ver = await asyncio.to_thread(package_version, "torch")
    cuda = _cuda_version_no_import(torch_ver, {}) or (status.get("env") or {}).get("cuda_ver")
    if cuda:
        command.extend(["--index-url", f"https://download.pytorch.org/whl/cu{cuda.replace('.', '')}"])
    return await _xformers_jobs.start(_pip_install, cmd=command, message="Installation started / 安装已启动")


def _matching_triton_spec(torch_version: str | None = None) -> str:
    """Return the Triton minor range matched to the active PyTorch version."""
    from packaging.version import InvalidVersion, Version
    from tools.ensure_runtime import TORCH, baseline_triton_spec

    try:
        version = Version(str(package_version("torch") if torch_version is None else torch_version).split("+")[0])
    except InvalidVersion:
        return ""
    if version == Version(TORCH.split("+")[0]):
        return baseline_triton_spec()
    return next((spec for minimum, spec in _TRITON_RANGES if version >= Version(minimum)), "")


def _triton_status_sync() -> dict:
    from backend.utils.accelerator import _triton_candidates, get_accelerator_capabilities

    importlib.invalidate_caches()
    caps = get_accelerator_capabilities()
    triton_cap = caps.get("capabilities", {}).get("triton", {})
    backend, backend_label = str(caps.get("backend") or "cpu"), str(caps.get("backend_label") or "CPU")
    can_install, reason = bool(triton_cap.get("can_install", False)), triton_cap.get("reason")
    pkg_name = pkg_ver = None
    for candidate in _triton_candidates(backend, sys.platform):
        if (ver := package_version(candidate)) is not None:
            pkg_name, pkg_ver = candidate, ver
            break
    platform_note = None
    if pkg_ver is None:
        platform_note = _TRITON_NOTES.get(reason)
        if platform_note is None and sys.platform == "win32":
            spec = _matching_triton_spec()
            platform_note = (
                "Triton not installed. Windows: install VC++ Redist first, then install "
                f"{f'triton-windows{spec}' if spec else 'a compatible triton-windows version'} matched to the active PyTorch version / "
                "Triton 未安装。Windows 需先安装 VC++ Redistributable，然后在环境管理页安装与当前 PyTorch 匹配的 "
                f"{f'triton-windows{spec}' if spec else '兼容版本的 triton-windows'}"
            )
        elif platform_note is None:
            platform_note = "Triton not installed. Linux: pip install triton / Triton 未安装。Linux 用户: pip install triton"
    return {
        "supported": triton_cap.get("supported"), "installed": pkg_ver is not None,
        "version": pkg_ver, "package": pkg_name, "platform_note": platform_note,
        "backend": backend, "backend_label": backend_label, "can_install": can_install, "reason": reason,
    }


@router.get("/triton/status")
async def triton_status() -> dict:
    return await asyncio.to_thread(_triton_status_sync)


@router.post("/triton/install")
async def triton_install() -> dict:
    status = await asyncio.to_thread(_triton_status_sync)
    if not status.get("can_install"):
        reason = status.get("reason") or "unsupported_backend"
        message = _TRITON_BLOCKED.get(
            reason,
            "Triton installation requires an NVIDIA CUDA GPU environment. / 安装 Triton 需要 NVIDIA CUDA GPU 环境。",
        )
        return {"success": False, "reason": reason, "error_code": "environmentTritonUnsupportedBackend", "message": message}
    triton_version = await asyncio.to_thread(_matching_triton_spec)
    package = ("triton-windows" if sys.platform == "win32" else "triton") + triton_version
    return await _triton_jobs.start(
        _pip_install, cmd=[sys.executable, "-m", "pip", "install", "-U", "--progress-bar", "on", package],
        message=f"Installing {package} / 正在安装 {package}...",
    )
