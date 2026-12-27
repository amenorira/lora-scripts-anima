"""Shared Torch GPU inventory populated by the background probe or local fallback."""
from __future__ import annotations

import copy
import threading
from typing import Any

from backend.log import log

printable_devices: list[str] = []
torch_gpus: tuple[dict, ...] = ()
_device_lock = threading.Lock()
_last_report: dict[str, Any] | None = None
_last_generation: int = -1


def _normalize_report(report: dict[str, Any]) -> dict[str, Any]:
    gpus = [dict(gpu) for gpu in (report.get("gpus") or [])]
    # 只调整显示顺序，index 始终保留 PyTorch 的逻辑编号。
    gpus.sort(key=lambda gpu: bool(gpu.get("is_integrated")))
    normalized = dict(report)
    normalized["gpus"] = gpus
    normalized.setdefault("torch_version", None)
    normalized.setdefault("backend", "CPU")
    normalized.setdefault("backend_type", "cpu")
    normalized.setdefault("vendor", "cpu")
    return normalized


def _log_torch_gpu_report(report: dict[str, Any]) -> None:
    if report.get("torch_error"):
        log.error("Could not load torch / 无法加载 Torch: %s", report["torch_error"])
        return
    torch_version = report.get("torch_version")
    if not torch_version:
        return

    log.info("Torch %s", torch_version, extra={"console": False})
    backend_type = report.get("backend_type", "cpu")
    cuda_available = report.get("cuda_available")
    if cuda_available is None:
        cuda_available = bool(report.get("gpus")) or backend_type in {"cuda", "rocm"}
    if not cuda_available:
        log.warning("Torch is not able to use GPU. GUI will work, training requires GPU. / Torch 无法使用 GPU，界面可正常使用，但训练需要显卡。")
        if "cpu" in str(torch_version):
            log.warning("You are using torch CPU version. Training will not work. / 当前使用 CPU 版 PyTorch，无法训练。")
        return

    if backend_type == "rocm":
        hip_ver = report.get("hip_version") or str(report.get("backend") or "").removeprefix("ROCm ").strip()
        log.info("Torch backend: AMD ROCm HIP %s", hip_ver, extra={"console": False})
    elif backend_type == "cuda":
        cuda_ver = report.get("cuda_version") or str(report.get("backend") or "").removeprefix("CUDA ").strip()
        cudnn_ver = report.get("cudnn_version")
        log.info(
            "Torch backend: NVIDIA CUDA %s cuDNN %s",
            cuda_ver,
            cudnn_ver if cudnn_ver is not None else "N/A",
            extra={"console": False},
        )

    mismatch = report.get("profile_mismatch")
    if isinstance(mismatch, dict) and mismatch.get("installed") and mismatch.get("expected"):
        installed, expected = mismatch["installed"], mismatch["expected"]
        log.warning(
            "Torch %s differs from the pinned build %s; training may fail. "
            "Re-run start.bat / start.sh to repair automatically. / "
            "Torch %s 与项目指定版本 %s 不一致，训练可能失败：重新运行 start.bat / start.sh 可自动修复。",
            installed, expected, installed, expected,
        )

    for gpu in sorted(report.get("gpus") or [], key=lambda item: item.get("index", 0)):
        vram_mib = gpu.get("vram_mib")
        if vram_mib is None and gpu.get("memory_gb") is not None:
            vram_mib = round(gpu["memory_gb"] * 1024)
        log.info(
            "Torch detected GPU %s: %s, VRAM %s MiB, arch %s.%s, cores %s",
            gpu.get("index"), gpu.get("name"), vram_mib,
            gpu.get("major"), gpu.get("minor"), gpu.get("cores"),
            extra={"console": False},
        )


def _probe_torch_gpu() -> dict[str, Any]:
    """Single source of truth: delegate local probing to accelerator.probe_all_runtime_info()."""
    from backend.utils import accelerator

    return _normalize_report(accelerator.probe_all_runtime_info()["runtime_report"])


def wait_for_probe(timeout: float = 10.0) -> dict[str, Any] | None:
    """Wait for an in-flight background GPU probe; returns immediately if already settled."""
    with _device_lock:
        if _last_report is not None:
            return copy.deepcopy(_last_report)
    from backend.utils import accelerator

    accelerator.wait_pending_probe(timeout=timeout)
    with _device_lock:
        return copy.deepcopy(_last_report) if _last_report is not None else None


def clear_torch_gpu_cache() -> None:
    global torch_gpus, _last_report, _last_generation
    with _device_lock:
        torch_gpus = ()
        printable_devices[:] = []
        _last_report = None
        _last_generation = -1


def apply_torch_gpu_report(report: dict[str, Any], *, generation: int | None = None) -> dict[str, Any]:
    """Thread-safely publish a Torch GPU probe report and emit file-only diagnostics."""
    global torch_gpus, _last_report, _last_generation
    normalized = _normalize_report(report)
    with _device_lock:
        if generation is not None and generation < _last_generation:
            return copy.deepcopy(_last_report) if _last_report is not None else normalized
        if generation is not None:
            _last_generation = generation
        torch_gpus = tuple(normalized["gpus"])
        printable_devices[:] = [
            f"GPU {g['index']}: {g['name']} ({g['memory_gb']} GB)" for g in torch_gpus
        ]
        _last_report = copy.deepcopy(normalized)
    _log_torch_gpu_report(normalized)
    return normalized


def query_torch_gpu_report() -> dict[str, Any]:
    """Thread-safe, side-effect-free GPU probe (reuses cached or in-flight background probe)."""
    waited = wait_for_probe(timeout=10.0)
    if waited is not None:
        return waited
    return _probe_torch_gpu()


def check_torch_gpu() -> dict[str, Any]:
    from backend.utils import accelerator

    gen = accelerator.current_cache_generation()
    info = accelerator.probe_all_runtime_info()
    # Also populate capabilities snapshot on local fallback so we never import torch twice.
    if accelerator.apply_capabilities_snapshot(
        info["capabilities"], expected_generation=gen, hw_fp=info.get("hw_fp")
    ):
        return apply_torch_gpu_report(info["runtime_report"], generation=gen)
    return _normalize_report(info["runtime_report"])


def default_gpu_index() -> int:
    return torch_gpus[0]["index"] if torch_gpus else 0
