"""Unified accelerator capability detection for NVIDIA CUDA, AMD ROCm, and CPU."""

from __future__ import annotations

import copy
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Any, Callable
import warnings

from backend.log import log
from backend.utils.import_cache import invalidate_import_caches
from tools.runtime_profiles import (
    describe_torch_backend,
    is_integrated_gpu_name,
    select_profile,
    torch_version_matches_profile,
)

_PROBE_SUBPROCESS_TIMEOUT = 30.0
_PROBE_COALESCE_TIMEOUT = 32.0

_cache_lock = threading.Lock()
_cached_capabilities: dict[str, Any] | None = None
_cache_generation = 0
# (snapshot_ref, pkg_fresh, hw_fp) where hw_fp = (torch_dist, rocm_bnb_sig, probe_ok)
_cache_meta: tuple[Any, bool, tuple[str | None, Any, bool]] | None = None
_pending_probe_waiter: Callable[[float | None], Any] | None = None
_pending_probe_timeout: float = _PROBE_COALESCE_TIMEOUT
_probe_tls = threading.local()

_TRITON_SPECS: dict[tuple[str, str], tuple[bool, bool, str | None]] = {
    ("rocm", "linux"): (True, False, "bundled_with_rocm"),
    ("rocm", "win32"): (False, False, "rocm_windows_unsupported"),
    ("cuda", "win32"): (True, True, None),
    ("cuda", "linux"): (True, True, None),
}
_ONNX_PROVIDERS = {
    ("cuda", "win32"): ["CUDAExecutionProvider", "CPUExecutionProvider"],
    ("cuda", "linux"): ["CUDAExecutionProvider", "CPUExecutionProvider"],
    ("rocm", "win32"): ["DmlExecutionProvider", "CPUExecutionProvider"],
    ("rocm", "linux"): ["MIGraphXExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"],
}


def package_version(name: str) -> str | None:
    import importlib.metadata

    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


_package_version = package_version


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


def _rocm_bnb_signature(backend: str, plat: str) -> tuple[str | None, tuple[tuple[str, int, int], ...]] | None:
    if not (backend == "rocm" and plat == "linux"):
        return None
    libs: list[tuple[str, int, int]] = []
    for path in sorted(_find_bnb_shared_libs(("libbitsandbytes_rocm*.so",))):
        try:
            st = path.stat()
            libs.append((path.name, st.st_size, st.st_mtime_ns))
        except OSError:
            continue
    return (_package_version("bitsandbytes"), tuple(libs))


def _sample_hw_fp(backend: str, plat: str, *, probe_ok: bool = True) -> tuple[str | None, Any, bool]:
    return (_package_version("torch"), _rocm_bnb_signature(backend, plat), probe_ok)


def _clean_rocm_arch(raw_arch: Any) -> str | None:
    text = str(raw_arch).strip() if raw_arch else ""
    return (text.split(":", 1)[0].strip() or None) if text else None


def _parse_cuda_sm(arch: str | None) -> tuple[int, int] | None:
    m = re.fullmatch(r"sm_(\d+)(\d)", arch.strip().lower()) if arch else None
    return (int(m.group(1)), int(m.group(2))) if m else None


def _all_cuda_sm_at_least(gpus: list[dict[str, Any]], min_sm: tuple[int, int]) -> bool:
    sms = [_parse_cuda_sm(g.get("arch")) for g in gpus]
    return bool(sms) and all(sm is not None and sm >= min_sm for sm in sms)


def _rocm_fp8_scaled_mm_dtype_for_arch(arch: str | None) -> str | None:
    low = (arch or "").strip().lower()
    if low.startswith(("gfx120", "gfx95")):
        return "e4m3fn"
    return "e4m3fnuz" if low.startswith("gfx94") else None


def preferred_discrete_gpu_indices(gpus: list[dict[str, Any]] | None = None) -> list[int]:
    """Return indices of discrete GPUs, falling back to all GPUs if only iGPUs exist."""
    items = gpus if gpus is not None else get_accelerator_capabilities().get("gpus", [])
    if not items:
        return []
    discrete = [int(g["index"]) for g in items if not g.get("is_integrated")]
    return discrete or [int(g["index"]) for g in items]


def _target_gpus(gpus: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indices = set(preferred_discrete_gpu_indices(gpus))
    return [g for g in gpus if g["index"] in indices] if indices else gpus


def _detect_flash_attn(
    backend: str,
    target_gpus: list[dict[str, Any]],
    *,
    snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    installed = _package_version("flash-attn") is not None
    if backend != "cuda":
        return {"supported": False, "installed": installed, "can_install": False,
                "reason": "rocm_use_sdpa" if backend == "rocm" else "no_gpu"}
    if not _all_cuda_sm_at_least(target_gpus, (8, 0)):
        return {"supported": False, "installed": installed, "can_install": False, "reason": "gpu_arch_unsupported"}
    try:
        from tools import flash_attention as fa_mod

        status = (
            fa_mod.current_status(env=fa_mod.environment_from_capabilities(snapshot))
            if snapshot is not None
            else fa_mod.current_status()
        )
        can_install = bool(status.get("can_install"))
        reason = None if can_install else "no_matching_wheel"
    except Exception:
        can_install, reason = False, "probe_unavailable"
    return {"supported": True, "installed": installed, "can_install": can_install, "reason": reason}


def _detect_xformers(backend: str) -> dict[str, Any]:
    installed = _package_version("xformers") is not None
    is_cuda = backend == "cuda"
    return {
        "supported": is_cuda,
        "installed": installed,
        "can_install": is_cuda,
        "reason": None if is_cuda else ("rocm_unsupported" if backend == "rocm" else "no_gpu"),
    }


def _triton_candidates(backend: str, plat: str) -> tuple[str, ...]:
    if backend == "rocm" and plat == "linux":
        return ("pytorch-triton-rocm", "triton")
    if backend == "rocm" and plat == "win32":
        return ("pytorch-triton-rocm", "triton-windows", "triton")
    if plat == "win32":
        return ("triton-windows", "triton")
    return ("triton", "triton-windows", "pytorch-triton-rocm")


def _detect_triton(backend: str, plat: str) -> dict[str, Any]:
    pkg_name = pkg_ver = None
    for candidate in _triton_candidates(backend, plat):
        if (ver := _package_version(candidate)) is not None:
            pkg_name, pkg_ver = candidate, ver
            break
    default = (False, False, "platform_unsupported" if backend == "cuda" else "no_gpu")
    supported, can_install, reason = _TRITON_SPECS.get((backend, plat), default)
    return {
        "supported": supported, "installed": pkg_ver is not None, "can_install": can_install,
        "package": pkg_name, "version": pkg_ver, "reason": reason,
    }


def _detect_moss_accel(backend: str) -> dict[str, Any]:
    if backend != "cuda":
        return {"supported": False, "can_install": False,
                "reason": "rocm_unsupported" if backend == "rocm" else "no_gpu"}
    try:
        from tools import moss_acceleration as moss_mod

        status = moss_mod.current_status()
        return {"supported": True, "can_install": bool(status.get("can_install")), "reason": status.get("reason")}
    except Exception:
        return {"supported": True, "can_install": False, "reason": "probe_unavailable"}


def _rocm_bnb_lib_matches_hip(path: Path, hip_version: str | None) -> bool:
    m = re.fullmatch(r"libbitsandbytes_rocm(\d+)\.so", path.name)
    if not m:
        return path.name == "libbitsandbytes_rocm.so"
    hip_m = re.match(r"^\s*(\d+)", str(hip_version or ""))
    if not hip_m:
        return True
    digits = m.group(1)
    return (int(digits[:1]) if len(digits) >= 2 else int(digits)) == int(hip_m.group(1))


def _verify_bnb_rocm_native_library() -> tuple[bool, str | None]:
    """Verify bitsandbytes actually loaded a real ROCm GPU native library (not mock/CPU fallback)."""
    try:
        lib = getattr(importlib.import_module("bitsandbytes.cextension"), "lib", None)
    except Exception:
        return False, "rocm_library_load_failed"
    mock_cls = getattr(sys.modules.get("bitsandbytes.cextension"), "ErrorHandlerMockBNBNativeLibrary", None)
    if lib is None or (mock_cls is not None and isinstance(lib, mock_cls)) or type(lib).__name__ == "ErrorHandlerMockBNBNativeLibrary":
        return False, "rocm_library_load_failed"
    return (True, None) if getattr(lib, "compiled_with_cuda", False) else (False, "rocm_cpu_fallback")


def _detect_bitsandbytes(backend: str, plat: str, backend_version: str | None = None) -> dict[str, Any]:
    if backend == "cpu":
        return {"supported": False, "available": False, "reason": "no_gpu"}
    bnb_ver = _package_version("bitsandbytes")
    if backend == "cuda":
        if not bnb_ver:
            return {"supported": True, "available": False, "reason": "not_installed"}
        ok = bool(_find_bnb_shared_libs((f"libbitsandbytes_cuda*{'.dll' if plat == 'win32' else '.so'}",)))
        return {"supported": True, "available": ok, "reason": None if ok else "cuda_library_missing"}
    if backend == "rocm" and plat == "linux":
        if not bnb_ver:
            return {"supported": True, "available": False, "reason": "not_installed"}
        libs = _find_bnb_shared_libs(("libbitsandbytes_rocm*.so",))
        if not libs:
            return {"supported": True, "available": False, "reason": "rocm_library_missing"}
        if not any(_rocm_bnb_lib_matches_hip(lib, backend_version) for lib in libs):
            return {"supported": True, "available": False, "reason": "rocm_version_mismatch"}
        ok, reason = _verify_bnb_rocm_native_library()
        return {"supported": True, "available": ok, "reason": reason}
    if backend == "rocm" and plat == "win32":
        ok = bool(bnb_ver and _find_bnb_shared_libs(("libbitsandbytes_rocm*.dll",)))
        return {"supported": ok, "available": ok, "reason": None if ok else "rocm_windows_unsupported"}
    return {"supported": False, "available": False, "reason": "platform_unsupported"}


def _detect_package_capabilities(snapshot: dict[str, Any], *, keep_rocm_bnb: bool = False) -> None:
    backend = str(snapshot.get("backend") or "cpu")
    plat = str(snapshot.get("platform") or sys.platform)
    caps = snapshot["capabilities"]
    target = _target_gpus(snapshot.get("gpus") or [])
    caps["flash_attn"] = _detect_flash_attn(backend, target, snapshot=snapshot)
    caps["xformers"] = _detect_xformers(backend)
    caps["triton"] = _detect_triton(backend, plat)
    caps["moss_accel"] = _detect_moss_accel(backend)
    if not (keep_rocm_bnb and backend == "rocm" and plat == "linux" and "bitsandbytes_8bit" in caps):
        caps["bitsandbytes_8bit"] = _detect_bitsandbytes(backend, plat, snapshot.get("backend_version"))


def _json_scalar(value: Any) -> int | str | None:
    return value if value is None or isinstance(value, (int, str)) else str(value)


def _cpu_fallback_snapshot(torch_error: str, plat: str | None = None) -> tuple[dict[str, Any], dict[str, Any], tuple[str | None, Any, bool]]:
    p = plat or sys.platform
    torch_dist = _package_version("torch")
    runtime_report: dict[str, Any] = {
        "torch_version": None, "torch_error": torch_error, "cuda_available": False,
        "backend": "CPU", "backend_type": "cpu", "vendor": "cpu",
        "cuda_version": None, "hip_version": None, "cudnn_version": None,
        "profile_mismatch": None, "gpus": [],
    }
    snap: dict[str, Any] = {
        "vendor": "cpu", "backend": "cpu", "backend_version": None, "backend_label": "CPU",
        "platform": p, "torch_version": None, "torch_device_type": "cpu",
        "visible_devices_env": "CUDA_VISIBLE_DEVICES", "gpus": [],
        "capabilities": {
            "bf16": False, "tf32": False, "fp8_software_dequant": False, "fp8_scaled_mm_dtype": None,
            "sdpa": False, "lycoris_kernel_backend": "auto", "multi_gpu": False,
            "onnx_providers": ["CPUExecutionProvider"],
        },
    }
    _detect_package_capabilities(snap)
    return runtime_report, snap, (torch_dist, None, False)


def _collect_runtime_and_capabilities() -> tuple[dict[str, Any], dict[str, Any], tuple[str | None, Any, bool]]:
    """Import torch once and collect runtime_report, capabilities snapshot, and hw_fp."""
    plat = sys.platform
    torch_mod: Any = None
    torch_version = torch_error = cuda_ver = hip_ver = None
    gpu_available = False
    try:
        import torch as _torch

        torch_mod = _torch
        torch_version = getattr(_torch, "__version__", None)
        version_ns = getattr(_torch, "version", None)
        cuda_ver = getattr(version_ns, "cuda", None) if version_ns is not None else None
        hip_ver = getattr(version_ns, "hip", None) if version_ns is not None else None
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"cudaGetDeviceCount\(\) returned cudaErrorNotSupported.*", category=UserWarning)
            gpu_available = bool(_torch.cuda.is_available())
    except Exception as exc:
        torch_error = str(exc)

    backend_kind, cuda_out, hip_out, backend_label = (
        describe_torch_backend(torch_version, cuda_version=cuda_ver, hip_version=hip_ver)
        if gpu_available else ("cpu", None, None, "CPU")
    )
    meta = {
        "rocm": ("amd", "rocm", "cuda", "HIP_VISIBLE_DEVICES", hip_out),
        "cuda": ("nvidia", "cuda", "cuda", "CUDA_VISIBLE_DEVICES", cuda_out),
    }.get(backend_kind, ("cpu", "cpu", "cpu", "CUDA_VISIBLE_DEVICES", None))
    vendor, backend, torch_device_type, visible_devices_env, backend_version = meta

    cudnn_version: int | str | None = None
    if backend == "cuda" and torch_mod is not None:
        try:
            cudnn_ns = getattr(getattr(torch_mod, "backends", None), "cudnn", None)
            if cudnn_ns is not None and cudnn_ns.is_available():
                cudnn_version = _json_scalar(cudnn_ns.version())
        except Exception as exc:
            log.debug("cuDNN version probe failed: %s", exc)

    profile_mismatch: dict[str, str] | None = None
    if backend in {"cuda", "rocm"} and torch_version:
        try:
            expected = select_profile(requested_backend=backend, platform_name=plat)
            if expected and not torch_version_matches_profile(torch_version, expected.torchvision, expected):
                profile_mismatch = {"installed": str(torch_version), "expected": str(expected.torch)}
        except Exception as exc:
            log.debug("Accelerator profile mismatch check failed: %s", exc)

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
            major, minor = getattr(props, "major", None), getattr(props, "minor", None)
            arch = (_clean_rocm_arch(getattr(props, "gcnArchName", None)) if backend == "rocm"
                    else f"sm_{major}{minor}" if isinstance(major, int) and isinstance(minor, int) else None)
            base_gpu = {"index": pos, "name": name, "memory_gb": round(total_mem / (1024**3)),
                        "arch": arch, "is_integrated": is_integrated_gpu_name(name, vendor)}
            gpus.append(base_gpu)
            runtime_gpus.append({
                **base_gpu, "pci_bus_id": _json_scalar(getattr(props, "pci_bus_id", None)),
                "vram_mib": round(total_mem / 1024 / 1024),
                "major": _json_scalar(major), "minor": _json_scalar(minor),
                "cores": _json_scalar(getattr(props, "multi_processor_count", None)),
            })
    runtime_gpus.sort(key=lambda gpu: bool(gpu["is_integrated"]))

    raw_backend = (f"ROCm {hip_ver}" if backend == "rocm" and hip_ver
                   else f"CUDA {cuda_ver}" if backend == "cuda" and cuda_ver else backend_label)
    runtime_report: dict[str, Any] = {
        "torch_version": torch_version, "torch_error": torch_error, "cuda_available": gpu_available,
        "backend": raw_backend, "backend_type": backend, "vendor": vendor,
        "cuda_version": cuda_ver, "hip_version": hip_ver, "cudnn_version": cudnn_version,
        "profile_mismatch": profile_mismatch, "gpus": runtime_gpus,
    }
    target = _target_gpus(gpus)
    bf16 = False
    if backend in {"cuda", "rocm"} and torch_mod is not None:
        bf16_fn = getattr(torch_mod.cuda, "is_bf16_supported", None)
        if callable(bf16_fn):
            try:
                bf16 = bool(bf16_fn())
            except Exception:
                bf16 = False
        elif backend == "cuda":
            bf16 = _all_cuda_sm_at_least(target, (8, 0))
        else:
            bf16 = bool(target) and all(str(g.get("arch") or "").lower().startswith(("gfx90a", "gfx94", "gfx95", "gfx11", "gfx12")) for g in target)

    fp8_scaled_mm_dtype: str | None = None
    if backend == "cuda" and _all_cuda_sm_at_least(target, (8, 9)):
        fp8_scaled_mm_dtype = "e4m3fn"
    elif backend == "rocm" and target:
        dtypes = {_rocm_fp8_scaled_mm_dtype_for_arch(g.get("arch")) for g in target}
        if len(dtypes) == 1:
            fp8_scaled_mm_dtype = next(iter(dtypes))

    func_mod = getattr(getattr(torch_mod, "nn", None), "functional", None) if torch_mod is not None else None
    sdpa = bool(backend in {"cuda", "rocm"} and torch_mod is not None and (
        hasattr(func_mod, "scaled_dot_product_attention") if func_mod is not None else True
    ))
    snapshot: dict[str, Any] = {
        "vendor": vendor, "backend": backend, "backend_version": backend_version,
        "backend_label": backend_label, "platform": plat, "torch_version": torch_version,
        "torch_device_type": torch_device_type, "visible_devices_env": visible_devices_env, "gpus": gpus,
        "capabilities": {
            "bf16": bf16,
            "tf32": backend == "cuda" and _all_cuda_sm_at_least(target, (8, 0)),
            "fp8_software_dequant": bool(backend in {"cuda", "rocm"} and torch_mod is not None and hasattr(torch_mod, "float8_e4m3fn")),
            "fp8_scaled_mm_dtype": fp8_scaled_mm_dtype,
            "sdpa": sdpa,
            "lycoris_kernel_backend": "torch" if backend == "rocm" else "auto",
            "multi_gpu": bool(backend == "cuda" or (backend == "rocm" and plat != "win32")),
            "onnx_providers": list(_ONNX_PROVIDERS.get((backend, plat), ["CPUExecutionProvider"])),
        },
    }
    _detect_package_capabilities(snapshot)
    torch_dist = _package_version("torch")
    from tools.runtime_profiles import parse_torch_wheel_tag

    wheel_backend, _ = parse_torch_wheel_tag(torch_dist)
    probe_ok = torch_error is None and not (backend == "cpu" and wheel_backend in {"cuda", "rocm"})
    hw_fp = (torch_dist, _rocm_bnb_signature(backend, plat), probe_ok)
    return runtime_report, snapshot, hw_fp


def parse_probe_output(stdout_bytes: bytes) -> dict[str, Any]:
    text = stdout_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        raise ValueError("Empty probe output")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        for line in reversed(text.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                data = json.loads(line)
                break
        else:
            raise
    if not isinstance(data, dict):
        raise ValueError("Probe output is not a JSON object")
    return data


def _terminate_probe(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        from backend.tasks import kill_proc_tree

        kill_proc_tree(proc.pid)
        proc.wait(timeout=2.0)
        return
    except Exception:
        pass
    try:
        proc.terminate()
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=2.0)
        except (OSError, subprocess.TimeoutExpired):
            pass
    except OSError:
        pass


def run_probe_subprocess(
    *,
    popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen,
    on_spawn: Callable[[subprocess.Popen[bytes] | None], None] | None = None,
    timeout: float = _PROBE_SUBPROCESS_TIMEOUT,
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Run one-shot accelerator probe in a subprocess so the main process never imports torch."""
    env = {**os.environ, "PYTHONUTF8": "1", "BITSANDBYTES_NOWELCOME": "1"}
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    kwargs: dict[str, Any] = {
        "cwd": Path(__file__).resolve().parents[2], "env": env,
        "stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc: subprocess.Popen[bytes] | None = None
    try:
        proc = popen([sys.executable, "-B", "-m", "backend.utils.accelerator", "--probe-json"], **kwargs)
        if on_spawn:
            on_spawn(proc)
        stdout_bytes, stderr_bytes = proc.communicate(timeout=timeout)
        if proc.returncode != 0:
            detail = stderr_bytes.decode("utf-8", errors="replace").strip()[-500:]
            raise RuntimeError(f"probe exited {proc.returncode}" + (f": {detail}" if detail else ""))
        payload = parse_probe_output(stdout_bytes)
        runtime_report, capabilities = payload.get("runtime_report"), payload.get("capabilities")
        if not isinstance(runtime_report, dict) or not isinstance(capabilities, dict):
            raise ValueError("Probe JSON missing runtime_report or capabilities")
        raw_fp = payload.get("hw_fp")
        hw_fp = tuple(raw_fp) if isinstance(raw_fp, (list, tuple)) and len(raw_fp) == 3 else None
        return runtime_report, capabilities, hw_fp
    except BaseException:
        _terminate_probe(proc)
        raise
    finally:
        if on_spawn:
            on_spawn(None)


def _normalize_hw_fp(raw_fp: Any) -> tuple[str | None, Any, bool] | None:
    if not isinstance(raw_fp, (list, tuple)) or len(raw_fp) != 3:
        return None
    torch_dist, rocm_sig, probe_ok = raw_fp
    if isinstance(rocm_sig, list) and len(rocm_sig) == 2:
        libs = tuple(tuple(item) for item in rocm_sig[1]) if isinstance(rocm_sig[1], (list, tuple)) else ()
        rocm_sig = (rocm_sig[0], libs)
    return (torch_dist, rocm_sig, bool(probe_ok))


def _probe_capabilities() -> dict[str, Any]:
    _probe_tls.meta = None
    if "torch" in sys.modules:
        runtime_report, capabilities, hw_fp = _collect_runtime_and_capabilities()
        _probe_tls.meta = (runtime_report, hw_fp)
        return capabilities
    try:
        runtime_report, capabilities, hw_fp = run_probe_subprocess()
        _probe_tls.meta = (runtime_report, _normalize_hw_fp(hw_fp))
        return capabilities
    except Exception as exc:
        log.warning("Subprocess accelerator probe failed, returning CPU fallback / 子进程硬件探测失败，暂降级为 CPU: %s", exc)
        runtime_report, capabilities, hw_fp = _cpu_fallback_snapshot(str(exc))
        _probe_tls.meta = (runtime_report, hw_fp)
        return capabilities


def probe_all_runtime_info() -> dict[str, Any]:
    """Single-shot Torch/CUDA/ROCm probe returning runtime_report, capabilities, and hw_fp."""
    runtime_report, capabilities, hw_fp = _collect_runtime_and_capabilities()
    return {"runtime_report": runtime_report, "capabilities": capabilities, "hw_fp": hw_fp}


def current_cache_generation() -> int:
    with _cache_lock:
        return _cache_generation


def register_pending_probe(
    waiter: Callable[[float | None], Any] | None,
    *,
    timeout: float = _PROBE_COALESCE_TIMEOUT,
) -> int:
    global _pending_probe_waiter, _pending_probe_timeout
    with _cache_lock:
        _pending_probe_waiter = waiter
        _pending_probe_timeout = timeout
        return _cache_generation


def unregister_pending_probe(waiter: Callable[[float | None], Any]) -> None:
    global _pending_probe_waiter
    with _cache_lock:
        if _pending_probe_waiter is waiter:
            _pending_probe_waiter = None


def _call_waiter(waiter: Callable[[float | None], Any] | None, wait_timeout: float) -> None:
    if waiter is not None:
        try:
            waiter(wait_timeout)
        except Exception as exc:
            log.debug("Pending accelerator probe failed: %s", exc)


def wait_pending_probe(timeout: float | None = None) -> None:
    with _cache_lock:
        waiter = _pending_probe_waiter
        wait_timeout = _pending_probe_timeout if timeout is None else timeout
    _call_waiter(waiter, wait_timeout)


def apply_capabilities_snapshot(
    snapshot: dict[str, Any],
    *,
    expected_generation: int | None = None,
    hw_fp: Any = None,
) -> bool:
    """Populate the cached capabilities snapshot from an external probe."""
    global _cached_capabilities, _cache_meta
    normalized_fp = _normalize_hw_fp(hw_fp)
    explicit_fp = normalized_fp is not None
    if normalized_fp is None:
        backend = str(snapshot.get("backend") or "cpu")
        plat = str(snapshot.get("platform") or sys.platform)
        normalized_fp = _sample_hw_fp(backend, plat, probe_ok=True)
    if explicit_fp:
        invalidate_import_caches()
    current_torch = _package_version("torch") if explicit_fp else normalized_fp[0]
    pkg_fresh = (current_torch == normalized_fp[0]) if explicit_fp else True
    with _cache_lock:
        if expected_generation is not None and expected_generation != _cache_generation:
            return False
        stored = copy.deepcopy(snapshot)
        _cached_capabilities = stored
        _cache_meta = (stored, pkg_fresh, normalized_fp)
        return True


def clear_accelerator_cache(*, packages_only: bool = False) -> None:
    """Invalidate cached capabilities; packages_only preserves probed GPU/Torch hardware info."""
    global _cached_capabilities, _cache_generation, _cache_meta, _pending_probe_waiter
    try:
        invalidate_import_caches()
    finally:
        with _cache_lock:
            _cache_generation += 1
            if packages_only and _cached_capabilities is not None and _cache_meta is not None and _cache_meta[0] is _cached_capabilities:
                _cache_meta = (_cached_capabilities, False, _cache_meta[2])
            else:
                _cached_capabilities = None
                _cache_meta = None
                _pending_probe_waiter = None


def _can_fast_refresh(snapshot: dict[str, Any], hw_fp: tuple[str | None, Any, bool]) -> bool:
    torch_dist, rocm_sig, probe_ok = hw_fp
    if not probe_ok or _package_version("torch") != torch_dist:
        return False
    backend = str(snapshot.get("backend") or "cpu")
    plat = str(snapshot.get("platform") or sys.platform)
    if backend == "rocm" and plat == "linux":
        if "bitsandbytes_8bit" not in (snapshot.get("capabilities") or {}):
            return False
        if _rocm_bnb_signature(backend, plat) != rocm_sig:
            return False
    return True


def get_accelerator_capabilities(*, force_refresh: bool = False, refresh_packages: bool = False) -> dict[str, Any]:
    """Return a cached snapshot of accelerator vendor, GPUs, and runtime capabilities."""
    global _cached_capabilities, _cache_generation, _cache_meta, _pending_probe_waiter, _pending_probe_timeout
    waited: set[int] = set()
    must_reprobe = force_refresh
    if force_refresh:
        invalidate_import_caches()
    while True:
        if not force_refresh:
            with _cache_lock:
                cached = copy.deepcopy(_cached_capabilities) if _cached_capabilities is not None else None
                meta = _cache_meta if (_cached_capabilities is not None and _cache_meta is not None and _cache_meta[0] is _cached_capabilities) else None
                gen = _cache_generation
                waiter = _pending_probe_waiter
                wait_timeout = _pending_probe_timeout
            if cached is not None:
                if not refresh_packages and (meta is None or meta[1]):
                    return cached
                invalidate_import_caches()
                if meta is not None and isinstance(cached.get("capabilities"), dict) and _can_fast_refresh(cached, meta[2]):
                    updated = copy.deepcopy(cached)
                    _detect_package_capabilities(updated, keep_rocm_bnb=True)
                    with _cache_lock:
                        if gen == _cache_generation and _cached_capabilities is not None:
                            stored = copy.deepcopy(updated)
                            _cached_capabilities = stored
                            _cache_meta = (stored, True, meta[2])
                            _cache_generation += 1
                    return copy.deepcopy(updated)
                must_reprobe = True
            elif waiter is not None and id(waiter) not in waited:
                waited.add(id(waiter))
                _call_waiter(waiter, wait_timeout)
                continue

        own_event: threading.Event | None = None
        own_waiter: Callable[[float | None], Any] | None = None
        pending_to_wait: tuple[Callable[[float | None], Any], float] | None = None
        recheck = False
        with _cache_lock:
            if force_refresh:
                _cache_generation += 1
                _cached_capabilities = None
                _cache_meta = None
                _pending_probe_waiter = None
            elif not must_reprobe and _cached_capabilities is not None:
                if not refresh_packages and (_cache_meta is None or _cache_meta[0] is not _cached_capabilities or _cache_meta[1]):
                    return copy.deepcopy(_cached_capabilities)
                recheck = True
            elif _pending_probe_waiter is not None and id(_pending_probe_waiter) not in waited:
                waited.add(id(_pending_probe_waiter))
                pending_to_wait = (_pending_probe_waiter, _pending_probe_timeout)
            if not recheck and pending_to_wait is None:
                if must_reprobe and not force_refresh:
                    _cache_generation += 1
                gen = _cache_generation
                if "torch" not in sys.modules and _pending_probe_waiter is None:
                    own_event = threading.Event()
                    own_waiter = own_event.wait
                    _pending_probe_waiter = own_waiter
                    _pending_probe_timeout = _PROBE_COALESCE_TIMEOUT
        if recheck:
            continue
        if pending_to_wait is not None:
            _call_waiter(*pending_to_wait)
            must_reprobe = False
            continue
        break

    try:
        _probe_tls.meta = None
        snapshot = _probe_capabilities()
        probe_meta = getattr(_probe_tls, "meta", None)
        _probe_tls.meta = None
        runtime_report, raw_fp = probe_meta if isinstance(probe_meta, tuple) else (None, None)
        hw_fp = _normalize_hw_fp(raw_fp)
        explicit_fp = hw_fp is not None
        if hw_fp is None:
            hw_fp = _sample_hw_fp(str(snapshot.get("backend") or "cpu"), str(snapshot.get("platform") or sys.platform), probe_ok=True)
        if explicit_fp:
            invalidate_import_caches()
        current_torch = _package_version("torch") if explicit_fp else hw_fp[0]
        pkg_fresh = (current_torch == hw_fp[0]) if explicit_fp else True
        committed = False
        with _cache_lock:
            if gen == _cache_generation and (_cached_capabilities is None or must_reprobe):
                stored = copy.deepcopy(snapshot)
                _cached_capabilities = stored
                _cache_meta = (stored, pkg_fresh, hw_fp)
                _cache_generation += 1
                committed = True
        if committed and runtime_report is not None and "torch" not in sys.modules:
            from backend.utils import devices

            devices.apply_torch_gpu_report(runtime_report, generation=gen)
        return copy.deepcopy(snapshot)
    finally:
        if own_event is not None:
            if own_waiter is not None:
                unregister_pending_probe(own_waiter)
            own_event.set()


def is_rocm_backend(*, force_refresh: bool = False) -> bool:
    return get_accelerator_capabilities(force_refresh=force_refresh).get("backend") == "rocm"


def is_cuda_backend(*, force_refresh: bool = False) -> bool:
    return get_accelerator_capabilities(force_refresh=force_refresh).get("backend") == "cuda"


def _main(argv: list[str] | None = None) -> int:
    if "--probe-json" not in (sys.argv[1:] if argv is None else argv):
        sys.stderr.write("Usage: python -B -m backend.utils.accelerator --probe-json\n")
        return 2
    orig_stdout = sys.stdout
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
