"""Unified accelerator capability detection for NVIDIA CUDA, AMD ROCm, and CPU."""

from __future__ import annotations

import copy
import importlib
import json
from pathlib import Path
import re
import sys
import threading
from typing import Any, Callable
import warnings

from tools.runtime_profiles import (
    is_integrated_gpu_name,
    select_profile,
    torch_version_matches_profile,
)


_cache_lock = threading.Lock()
_cached_capabilities: dict[str, Any] | None = None
_cache_generation = 0
_pending_probe_waiter: Callable[[float | None], Any] | None = None
_pending_probe_timeout: float = 15.0


def _package_version(name: str) -> str | None:
    import importlib.metadata

    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _find_bnb_shared_libs(patterns: tuple[str, ...]) -> list[Path]:
    """Locate bitsandbytes native libraries matching any glob pattern."""
    import importlib.metadata

    try:
        dist = importlib.metadata.distribution("bitsandbytes")
    except importlib.metadata.PackageNotFoundError:
        return []

    found: list[Path] = []
    seen: set[Path] = set()
    try:
        pkg_dir = Path(dist.locate_file("bitsandbytes"))
    except Exception:
        pkg_dir = None

    if pkg_dir and pkg_dir.is_dir():
        for pattern in patterns:
            for path in pkg_dir.glob(pattern):
                if path.is_file() and path not in seen:
                    seen.add(path)
                    found.append(path)

    if not found and dist.files:
        for rel in dist.files:
            rel_name = Path(str(rel)).name
            if any(Path(rel_name).match(pattern) for pattern in patterns):
                candidate = Path(dist.locate_file(rel))
                if candidate.is_file() and candidate not in seen:
                    seen.add(candidate)
                    found.append(candidate)
    return found


def _clean_rocm_arch(raw_arch: Any) -> str | None:
    if not raw_arch:
        return None
    text = str(raw_arch).strip()
    if not text:
        return None
    return text.split(":", 1)[0].strip() or None


def _parse_cuda_sm(arch: str | None) -> tuple[int, int] | None:
    if not arch:
        return None
    m = re.fullmatch(r"sm_(\d+)(\d)", arch.strip().lower())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _rocm_fp8_scaled_mm_dtype_for_arch(arch: str | None) -> str | None:
    if not arch:
        return None
    low = arch.strip().lower()
    # RDNA4 (gfx120x) and CDNA4 (gfx95x) support native e4m3fn FP8 scaled_mm.
    if low.startswith("gfx120") or low.startswith("gfx95"):
        return "e4m3fn"
    # CDNA3 (gfx940/941/942) uses e4m3fnuz FP8 format.
    if low.startswith("gfx94"):
        return "e4m3fnuz"
    # RDNA3 (gfx11xx) and older lack native FP8 scaled_mm hardware.
    return None


def _rocm_arch_supports_bf16(arch: str | None) -> bool:
    if not arch:
        return False
    low = arch.strip().lower()
    return low.startswith(("gfx90a", "gfx94", "gfx95", "gfx11", "gfx12"))


def _clean_backend_version(raw: Any) -> str | None:
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return text.split("-", 1)[0].strip() or text


def preferred_discrete_gpu_indices(gpus: list[dict[str, Any]] | None = None) -> list[int]:
    """Return indices of discrete GPUs, falling back to all GPUs if only iGPUs exist."""
    items = gpus if gpus is not None else get_accelerator_capabilities().get("gpus", [])
    if not items:
        return []
    discrete = [int(g["index"]) for g in items if not g.get("is_integrated")]
    if discrete:
        return discrete
    return [int(g["index"]) for g in items]


def _detect_flash_attn(backend: str, target_gpus: list[dict[str, Any]]) -> dict[str, Any]:
    installed = _package_version("flash-attn") is not None
    if backend == "cpu":
        return {"supported": False, "installed": installed, "can_install": False, "reason": "no_gpu"}
    if backend == "rocm":
        return {"supported": False, "installed": installed, "can_install": False, "reason": "rocm_use_sdpa"}

    # CUDA backend requires sm_80+
    sms = [_parse_cuda_sm(g.get("arch")) for g in target_gpus]
    supported = bool(sms) and all(sm is not None and sm[0] >= 8 for sm in sms)
    if not supported:
        return {
            "supported": False,
            "installed": installed,
            "can_install": False,
            "reason": "gpu_arch_unsupported",
        }

    can_install = False
    reason: str | None = None
    try:
        from tools import flash_attention as fa_mod

        status = fa_mod.current_status()
        can_install = bool(status.get("can_install"))
        if not can_install:
            reason = "no_matching_wheel"
    except Exception:
        can_install = False
        reason = "probe_unavailable"
    return {"supported": True, "installed": installed, "can_install": can_install, "reason": reason}


def _detect_xformers(backend: str) -> dict[str, Any]:
    installed = _package_version("xformers") is not None
    if backend == "cuda":
        return {"supported": True, "installed": installed, "can_install": True, "reason": None}
    if backend == "rocm":
        return {"supported": False, "installed": installed, "can_install": False, "reason": "rocm_unsupported"}
    return {"supported": False, "installed": installed, "can_install": False, "reason": "no_gpu"}


def _detect_triton(backend: str, platform_name: str) -> dict[str, Any]:
    if backend == "rocm" and platform_name == "linux":
        candidates = ("pytorch-triton-rocm", "triton")
    elif backend == "rocm" and platform_name == "win32":
        candidates = ("pytorch-triton-rocm", "triton-windows", "triton")
    elif platform_name == "win32":
        candidates = ("triton-windows", "triton")
    else:
        candidates = ("triton", "triton-windows", "pytorch-triton-rocm")

    pkg_name: str | None = None
    pkg_ver: str | None = None
    for candidate in candidates:
        ver = _package_version(candidate)
        if ver is not None:
            pkg_name = candidate
            pkg_ver = ver
            break

    installed = pkg_ver is not None
    if backend == "rocm" and platform_name == "linux":
        return {
            "supported": True,
            "installed": installed,
            "can_install": False,
            "package": pkg_name,
            "version": pkg_ver,
            "reason": "bundled_with_rocm",
        }
    if backend == "rocm" and platform_name == "win32":
        return {
            "supported": False,
            "installed": installed,
            "can_install": False,
            "package": pkg_name,
            "version": pkg_ver,
            "reason": "rocm_windows_unsupported",
        }
    if backend == "cuda":
        supported = platform_name in {"win32", "linux"}
        return {
            "supported": supported,
            "installed": installed,
            "can_install": supported,
            "package": pkg_name,
            "version": pkg_ver,
            "reason": None if supported else "platform_unsupported",
        }
    return {
        "supported": False,
        "installed": installed,
        "can_install": False,
        "package": pkg_name,
        "version": pkg_ver,
        "reason": "no_gpu",
    }


def _detect_moss_accel(backend: str) -> dict[str, Any]:
    if backend == "rocm":
        return {"supported": False, "can_install": False, "reason": "rocm_unsupported"}
    if backend == "cpu":
        return {"supported": False, "can_install": False, "reason": "no_gpu"}
    try:
        from tools import moss_acceleration as moss_mod

        status = moss_mod.current_status()
        return {
            "supported": True,
            "can_install": bool(status.get("can_install")),
            "reason": status.get("reason"),
        }
    except Exception:
        return {"supported": True, "can_install": False, "reason": "probe_unavailable"}


def _parse_major_minor(version: str | None) -> tuple[int, int] | None:
    if not version:
        return None
    m = re.match(r"^\s*(\d+)(?:\.(\d+))?", str(version))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2) or 0)


def _rocm_bnb_lib_matches_hip(path: Path, hip_version: str | None) -> bool:
    """Return True if a libbitsandbytes_rocm*.so filename matches the active HIP major version."""
    m = re.fullmatch(r"libbitsandbytes_rocm(\d+)\.so", path.name)
    if not m:
        # Unversioned libbitsandbytes_rocm.so (e.g. custom source build)
        return path.name == "libbitsandbytes_rocm.so"
    hip_mm = _parse_major_minor(hip_version)
    if hip_mm is None:
        return True
    digits = m.group(1)
    # Match bitsandbytes.cextension._split_cuda_version for ROCm (1-digit major for 6/7/...).
    lib_major = int(digits[:1]) if len(digits) >= 2 else int(digits)
    return lib_major == hip_mm[0]


def _verify_bnb_rocm_native_library() -> tuple[bool, str | None]:
    """Verify bitsandbytes actually loaded a real ROCm GPU native library (not mock/CPU fallback)."""
    try:
        cext = importlib.import_module("bitsandbytes.cextension")
    except Exception:
        return False, "rocm_library_load_failed"

    lib = getattr(cext, "lib", None)
    if lib is None:
        return False, "rocm_library_load_failed"

    mock_cls = getattr(cext, "ErrorHandlerMockBNBNativeLibrary", None)
    if (mock_cls is not None and isinstance(lib, mock_cls)) or type(lib).__name__ == "ErrorHandlerMockBNBNativeLibrary":
        return False, "rocm_library_load_failed"

    if not bool(getattr(lib, "compiled_with_cuda", False)):
        return False, "rocm_cpu_fallback"

    return True, None


def _detect_bitsandbytes(
    backend: str,
    platform_name: str,
    backend_version: str | None = None,
) -> dict[str, Any]:
    if backend == "cpu":
        return {"supported": False, "available": False, "reason": "no_gpu"}

    bnb_ver = _package_version("bitsandbytes")

    if backend == "cuda":
        if not bnb_ver:
            return {"supported": True, "available": False, "reason": "not_installed"}
        suffix = ".dll" if platform_name == "win32" else ".so"
        libs = _find_bnb_shared_libs((f"libbitsandbytes_cuda*{suffix}",))
        if libs:
            return {"supported": True, "available": True, "reason": None}
        return {"supported": True, "available": False, "reason": "cuda_library_missing"}

    if backend == "rocm" and platform_name == "linux":
        if not bnb_ver:
            return {"supported": True, "available": False, "reason": "not_installed"}
        libs = _find_bnb_shared_libs(("libbitsandbytes_rocm*.so",))
        if not libs:
            return {"supported": True, "available": False, "reason": "rocm_library_missing"}
        matching_libs = [lib for lib in libs if _rocm_bnb_lib_matches_hip(lib, backend_version)]
        if not matching_libs:
            return {"supported": True, "available": False, "reason": "rocm_version_mismatch"}
        ok, reason = _verify_bnb_rocm_native_library()
        if not ok:
            return {"supported": True, "available": False, "reason": reason}
        return {"supported": True, "available": True, "reason": None}

    if backend == "rocm" and platform_name == "win32":
        if bnb_ver and _find_bnb_shared_libs(("libbitsandbytes_rocm*.dll",)):
            return {"supported": True, "available": True, "reason": None}
        return {"supported": False, "available": False, "reason": "rocm_windows_unsupported"}

    return {"supported": False, "available": False, "reason": "platform_unsupported"}


def _onnx_providers(backend: str, platform_name: str) -> list[str]:
    if backend == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if backend == "rocm" and platform_name == "win32":
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    if backend == "rocm" and platform_name == "linux":
        return ["MIGraphXExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _json_scalar(value: Any) -> int | str | None:
    return value if value is None or isinstance(value, (int, str)) else str(value)


def _collect_runtime_and_capabilities() -> tuple[dict[str, Any], dict[str, Any]]:
    """Import torch once and collect both the devices runtime report and capabilities snapshot."""
    plat = sys.platform
    torch_mod: Any = None
    torch_version: str | None = None
    torch_error: str | None = None
    gpu_available = False
    cuda_ver: str | None = None
    hip_ver: str | None = None

    try:
        import torch as _torch

        torch_mod = _torch
        torch_version = getattr(_torch, "__version__", None)
        version_ns = getattr(_torch, "version", None)
        cuda_ver = getattr(version_ns, "cuda", None) if version_ns is not None else None
        hip_ver = getattr(version_ns, "hip", None) if version_ns is not None else None
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"cudaGetDeviceCount\(\) returned cudaErrorNotSupported.*",
                category=UserWarning,
            )
            gpu_available = bool(_torch.cuda.is_available())
    except Exception as exc:
        torch_error = str(exc)

    if gpu_available and (hip_ver or (torch_version and "+rocm" in torch_version.lower())):
        vendor, backend, torch_device_type, visible_devices_env = "amd", "rocm", "cuda", "HIP_VISIBLE_DEVICES"
        backend_version = _clean_backend_version(hip_ver)
        backend_label = f"ROCm {backend_version}" if backend_version else "ROCm"
    elif gpu_available and (cuda_ver or (torch_version and "+cu" in torch_version.lower())):
        vendor, backend, torch_device_type, visible_devices_env = "nvidia", "cuda", "cuda", "CUDA_VISIBLE_DEVICES"
        backend_version = _clean_backend_version(cuda_ver)
        backend_label = f"CUDA {backend_version}" if backend_version else "CUDA"
    else:
        vendor, backend, torch_device_type, visible_devices_env = "cpu", "cpu", "cpu", "CUDA_VISIBLE_DEVICES"
        backend_version, backend_label = None, "CPU"

    cudnn_version: int | str | None = None
    if backend == "cuda" and torch_mod is not None:
        try:
            cudnn_ns = getattr(getattr(torch_mod, "backends", None), "cudnn", None)
            if cudnn_ns is not None and cudnn_ns.is_available():
                cudnn_version = _json_scalar(cudnn_ns.version())
        except Exception:
            pass

    profile_mismatch: dict[str, str] | None = None
    if backend in {"cuda", "rocm"} and torch_version:
        try:
            expected = select_profile(requested_backend=backend, platform_name=plat)
            if expected and not torch_version_matches_profile(torch_version, expected.torchvision, expected):
                profile_mismatch = {"installed": str(torch_version), "expected": str(expected.torch)}
        except Exception:
            pass

    gpus: list[dict[str, Any]] = []
    runtime_gpus: list[dict[str, Any]] = []
    if gpu_available and torch_mod is not None:
        try:
            count = int(torch_mod.cuda.device_count())
        except Exception:
            count = 0
        for pos in range(count):
            try:
                props = torch_mod.cuda.get_device_properties(pos)
            except Exception:
                continue
            name = str(getattr(props, "name", f"GPU {pos}"))
            total_mem = getattr(props, "total_memory", 0) or 0
            memory_gb = round(total_mem / (1024**3))
            major, minor = getattr(props, "major", None), getattr(props, "minor", None)
            if backend == "rocm":
                arch = _clean_rocm_arch(getattr(props, "gcnArchName", None))
            else:
                arch = f"sm_{major}{minor}" if isinstance(major, int) and isinstance(minor, int) else None
            base_gpu = {
                "index": pos,
                "name": name,
                "memory_gb": memory_gb,
                "arch": arch,
                "is_integrated": is_integrated_gpu_name(name, vendor),
            }
            gpus.append(base_gpu)
            runtime_gpus.append({
                **base_gpu,
                "pci_bus_id": _json_scalar(getattr(props, "pci_bus_id", None)),
                "vram_mib": round(total_mem / 1024 / 1024),
                "major": _json_scalar(major),
                "minor": _json_scalar(minor),
                "cores": _json_scalar(getattr(props, "multi_processor_count", None)),
            })

    runtime_gpus.sort(key=lambda gpu: bool(gpu["is_integrated"]))
    raw_backend = (
        f"ROCm {hip_ver}" if backend == "rocm" and hip_ver
        else f"CUDA {cuda_ver}" if backend == "cuda" and cuda_ver
        else backend_label
    )
    runtime_report: dict[str, Any] = {
        "torch_version": torch_version,
        "torch_error": torch_error,
        "cuda_available": gpu_available,
        "backend": raw_backend,
        "backend_type": backend,
        "vendor": vendor,
        "cuda_version": cuda_ver,
        "hip_version": hip_ver,
        "cudnn_version": cudnn_version,
        "profile_mismatch": profile_mismatch,
        "gpus": runtime_gpus,
    }

    target_indices = set(preferred_discrete_gpu_indices(gpus))
    target_gpus = [g for g in gpus if g["index"] in target_indices] if target_indices else gpus

    # BF16 support
    bf16 = False
    if backend in {"cuda", "rocm"} and torch_mod is not None:
        bf16_fn = getattr(torch_mod.cuda, "is_bf16_supported", None)
        if callable(bf16_fn):
            try:
                bf16 = bool(bf16_fn())
            except Exception:
                bf16 = False
        else:
            if backend == "cuda":
                sms = [_parse_cuda_sm(g.get("arch")) for g in target_gpus]
                bf16 = bool(sms) and all(sm is not None and sm[0] >= 8 for sm in sms)
            else:
                bf16 = bool(target_gpus) and all(_rocm_arch_supports_bf16(g.get("arch")) for g in target_gpus)

    # TF32 support: NVIDIA sm_80+ only; always False on ROCm and CPU
    tf32 = False
    if backend == "cuda" and target_gpus:
        sms = [_parse_cuda_sm(g.get("arch")) for g in target_gpus]
        tf32 = bool(sms) and all(sm is not None and sm[0] >= 8 for sm in sms)

    # FP8 software dequantization (float8_e4m3fn tensor support, including RDNA3!)
    fp8_software_dequant = bool(
        backend in {"cuda", "rocm"} and torch_mod is not None and hasattr(torch_mod, "float8_e4m3fn")
    )

    # Native FP8 scaled_mm dtype
    fp8_scaled_mm_dtype: str | None = None
    if backend == "cuda" and target_gpus:
        sms = [_parse_cuda_sm(g.get("arch")) for g in target_gpus]
        if sms and all(sm is not None and sm >= (8, 9) for sm in sms):
            fp8_scaled_mm_dtype = "e4m3fn"
    elif backend == "rocm" and target_gpus:
        dtypes = {_rocm_fp8_scaled_mm_dtype_for_arch(g.get("arch")) for g in target_gpus}
        if len(dtypes) == 1:
            only_dtype = next(iter(dtypes))
            if only_dtype is not None:
                fp8_scaled_mm_dtype = only_dtype

    # SDPA
    sdpa = False
    if backend in {"cuda", "rocm"} and torch_mod is not None:
        nn_mod = getattr(torch_mod, "nn", None)
        func_mod = getattr(nn_mod, "functional", None) if nn_mod is not None else None
        if func_mod is not None:
            sdpa = hasattr(func_mod, "scaled_dot_product_attention")
        else:
            sdpa = True

    capabilities = {
        "bf16": bf16,
        "tf32": tf32,
        "fp8_software_dequant": fp8_software_dequant,
        "fp8_scaled_mm_dtype": fp8_scaled_mm_dtype,
        "sdpa": sdpa,
        "flash_attn": _detect_flash_attn(backend, target_gpus),
        "xformers": _detect_xformers(backend),
        "triton": _detect_triton(backend, plat),
        "moss_accel": _detect_moss_accel(backend),
        "bitsandbytes_8bit": _detect_bitsandbytes(backend, plat, backend_version),
        "lycoris_kernel_backend": "torch" if backend == "rocm" else "auto",
        "multi_gpu": bool(backend == "cuda" or (backend == "rocm" and plat != "win32")),
        "onnx_providers": _onnx_providers(backend, plat),
    }

    capabilities_snapshot: dict[str, Any] = {
        "vendor": vendor,
        "backend": backend,
        "backend_version": backend_version,
        "backend_label": backend_label,
        "platform": plat,
        "torch_version": torch_version,
        "torch_device_type": torch_device_type,
        "visible_devices_env": visible_devices_env,
        "gpus": gpus,
        "capabilities": capabilities,
    }
    return runtime_report, capabilities_snapshot


def _probe_capabilities() -> dict[str, Any]:
    return _collect_runtime_and_capabilities()[1]


def probe_all_runtime_info() -> dict[str, Any]:
    """Single-shot Torch/CUDA/ROCm probe returning both runtime_report and capabilities."""
    runtime_report, capabilities_snapshot = _collect_runtime_and_capabilities()
    return {
        "runtime_report": runtime_report,
        "capabilities": capabilities_snapshot,
    }


def current_cache_generation() -> int:
    with _cache_lock:
        return _cache_generation


def register_pending_probe(
    waiter: Callable[[float | None], Any] | None,
    *,
    timeout: float = 15.0,
) -> int:
    """Register a thread-safe waiter for an in-flight probe subprocess.

    Returns the cache generation token so stale subprocess results can be ignored
    if the cache is invalidated before the subprocess completes.
    """
    global _pending_probe_waiter, _pending_probe_timeout
    with _cache_lock:
        _pending_probe_waiter = waiter
        _pending_probe_timeout = timeout
        return _cache_generation


def unregister_pending_probe(waiter: Callable[[float | None], Any]) -> None:
    """Clear the pending probe waiter if it still matches the caller's handle."""
    global _pending_probe_waiter
    with _cache_lock:
        if _pending_probe_waiter is waiter:
            _pending_probe_waiter = None


def wait_pending_probe(timeout: float | None = None) -> None:
    """Wait for any in-flight background probe without holding _cache_lock."""
    with _cache_lock:
        waiter = _pending_probe_waiter
        wait_timeout = _pending_probe_timeout if timeout is None else timeout
    if waiter is not None:
        try:
            waiter(wait_timeout)
        except Exception:
            pass


def apply_capabilities_snapshot(
    snapshot: dict[str, Any],
    *,
    expected_generation: int | None = None,
) -> bool:
    """Populate the cached capabilities snapshot from an external probe."""
    global _cached_capabilities
    with _cache_lock:
        if expected_generation is not None and expected_generation != _cache_generation:
            return False
        _cached_capabilities = copy.deepcopy(snapshot)
        return True


def clear_accelerator_cache() -> None:
    """Forget both the capability snapshot and module lookups made before installation."""
    global _cached_capabilities, _cache_generation, _pending_probe_waiter
    with _cache_lock:
        _cache_generation += 1
        _cached_capabilities = None
        _pending_probe_waiter = None
        importlib.invalidate_caches()


def get_accelerator_capabilities(*, force_refresh: bool = False) -> dict[str, Any]:
    """Return a cached snapshot of accelerator vendor, GPUs, and runtime capabilities."""
    global _cached_capabilities, _cache_generation, _pending_probe_waiter
    if not force_refresh:
        with _cache_lock:
            if _cached_capabilities is not None:
                return copy.deepcopy(_cached_capabilities)
        wait_pending_probe()
        with _cache_lock:
            if _cached_capabilities is not None:
                return copy.deepcopy(_cached_capabilities)

    with _cache_lock:
        if force_refresh:
            _cache_generation += 1
            _cached_capabilities = None
            _pending_probe_waiter = None
            importlib.invalidate_caches()
        elif _cached_capabilities is not None:
            return copy.deepcopy(_cached_capabilities)
        gen = _cache_generation

    snapshot = _probe_capabilities()
    with _cache_lock:
        if gen == _cache_generation and _cached_capabilities is None:
            _cached_capabilities = copy.deepcopy(snapshot)
    return copy.deepcopy(snapshot)


def is_rocm_backend(*, force_refresh: bool = False) -> bool:
    return get_accelerator_capabilities(force_refresh=force_refresh).get("backend") == "rocm"


def is_cuda_backend(*, force_refresh: bool = False) -> bool:
    return get_accelerator_capabilities(force_refresh=force_refresh).get("backend") == "cuda"


def _main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if "--probe-json" not in args:
        sys.stderr.write("Usage: python -B -m backend.utils.accelerator --probe-json\n")
        return 2
    orig_stdout = sys.stdout
    # Keep stray prints from torch or native extensions off stdout.
    sys.stdout = sys.stderr
    try:
        payload = probe_all_runtime_info()
    finally:
        sys.stdout = orig_stdout
    orig_stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    orig_stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
