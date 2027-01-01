#!/usr/bin/env python
"""Accelerator runtime profiles, host GPU probing, and venv mismatch checks.

This module intentionally uses ONLY the Python 3.12 standard library so it can
be executed by the host Python interpreter before the project venv exists.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any


VENV_PROFILE_MARKER = ".anima_runtime_profile.json"
ENV_GPU_BACKEND = "ANIMA_GPU_BACKEND"
ENV_ONNXRUNTIME_VERSION = "ONNXRUNTIME_VERSION"
ENV_SKIP_PREPARE_ONNXRUNTIME = "ANIMA_SKIP_PREPARE_ONNXRUNTIME"

# onnxruntime-gpu 与 CUDA 主版本的对应表：
# 1.20.1 需 CUDA 12.x + cuDNN 9；1.27.0 需 CUDA 13 + cuDNN 9
ORT_VERSION_BY_CUDA_MAJOR: dict[str, str] = {
    "12": "1.20.1",
    "13": "1.27.0",
}

ONNX_CONFLICT_PACKAGES: tuple[str, ...] = (
    "onnxruntime",
    "onnxruntime-gpu",
    "onnxruntime-directml",
    "onnxruntime-rocm",
)

ROCM_LINUX_ACCEPTED_ORT_PACKAGES: tuple[str, ...] = (
    "onnxruntime-ep-migraphx",
    "onnxruntime-rocm",
    "onnxruntime",
)

_ROCM_WIN_BASE = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/"
MIN_SUPPORTED_TORCH = "2.9.1"
MIN_SUPPORTED_TORCHVISION = "0.24.1"


@dataclass(frozen=True)
class RuntimeProfile:
    profile_id: str
    backend: str
    vendor: str
    platform: str
    display_name: str
    torch: str
    torchvision: str
    pytorch_index: str | None = None
    xformers: str | None = None
    backend_packages: tuple[str, ...] = ()
    triton_spec_win32: str | None = None
    triton_spec_linux: str | None = None
    rocm_sdk_base: str | None = None
    rocm_sdk_urls: tuple[str, ...] = ()
    torch_urls: tuple[str, ...] = ()
    prerequisites_zh: str | None = None
    prerequisites_en: str | None = None

    def triton_spec(self, platform_name: str | None = None) -> str | None:
        plat = _normalize_platform(platform_name)
        if plat == "win32":
            return self.triton_spec_win32
        if plat == "linux":
            return self.triton_spec_linux
        return None

    def triton_version_spec(self, platform_name: str | None = None) -> str | None:
        spec = self.triton_spec(platform_name)
        if not spec:
            return None
        match = re.match(r"^[A-Za-z0-9_.-]+(.*)$", spec.strip())
        return match.group(1).strip() if match else None

    def package_spec(self, package_name: str) -> str | None:
        target = package_name.strip().lower().replace("_", "-")
        for spec in self.backend_packages:
            name = re.split(r"[<>=!~;\[\s]", spec.strip(), maxsplit=1)[0].lower().replace("_", "-")
            if name == target:
                return spec
        return None

    def to_dict(self, platform_name: str | None = None) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "backend": self.backend,
            "vendor": self.vendor,
            "platform": self.platform,
            "display_name": self.display_name,
            "torch": self.torch,
            "torchvision": self.torchvision,
            "pytorch_index": self.pytorch_index,
            "xformers": self.xformers,
            "backend_packages": list(self.backend_packages),
            "triton_spec": self.triton_spec(platform_name),
            "rocm_sdk_base": self.rocm_sdk_base,
            "rocm_sdk_urls": list(self.rocm_sdk_urls),
            "torch_urls": list(self.torch_urls),
            "prerequisites_zh": self.prerequisites_zh,
            "prerequisites_en": self.prerequisites_en,
        }


CUDA130_PROFILE = RuntimeProfile(
    profile_id="cuda130",
    backend="cuda",
    vendor="nvidia",
    platform="any",
    display_name="NVIDIA CUDA 13.0",
    torch="2.12.1+cu130",
    torchvision="0.27.1+cu130",
    pytorch_index="https://download.pytorch.org/whl/cu130",
    xformers="0.0.35",
    backend_packages=(
        "nvidia-ml-py==13.595.45",
        "bitsandbytes==0.50.2",
        "onnxruntime-gpu==1.27.0",
    ),
    triton_spec_win32="triton-windows>=3.7.1,<3.8",
    triton_spec_linux="triton==3.7.1",
)

ROCM_LINUX_PROFILE = RuntimeProfile(
    profile_id="rocm_linux",
    backend="rocm",
    vendor="amd",
    platform="linux",
    display_name="AMD ROCm 7.2 (Linux)",
    torch="2.12.1+rocm7.2",
    torchvision="0.27.1+rocm7.2",
    pytorch_index="https://download.pytorch.org/whl/rocm7.2",
    xformers=None,
    backend_packages=(
        "bitsandbytes==0.50.2",
        "onnxruntime",
    ),
    triton_spec_win32=None,
    triton_spec_linux=None,
)

ROCM_WIN_PROFILE = RuntimeProfile(
    profile_id="rocm_win",
    backend="rocm",
    vendor="amd",
    platform="win32",
    display_name="AMD ROCm 7.2.1 (Windows)",
    torch="2.9.1+rocm7.2.1",
    torchvision="0.24.1+rocm7.2.1",
    pytorch_index=None,
    xformers=None,
    backend_packages=("onnxruntime-directml",),
    triton_spec_win32=None,
    triton_spec_linux=None,
    rocm_sdk_base=_ROCM_WIN_BASE,
    rocm_sdk_urls=(
        f"{_ROCM_WIN_BASE}rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
        f"{_ROCM_WIN_BASE}rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
        f"{_ROCM_WIN_BASE}rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl",
        f"{_ROCM_WIN_BASE}rocm-7.2.1.tar.gz",
    ),
    torch_urls=(
        f"{_ROCM_WIN_BASE}torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
        f"{_ROCM_WIN_BASE}torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
    ),
    prerequisites_zh=(
        "需 Windows 11 + AMD Adrenalin 26.2.2+ 驱动 + "
        "RDNA3（RX 7900 等）/ RDNA4（RX 9070 等）/ Strix Halo（实验性支持，单卡）"
    ),
    prerequisites_en=(
        "Requires Windows 11 + AMD Adrenalin 26.2.2+ driver + "
        "RDNA3 (RX 7900, etc.) / RDNA4 (RX 9070, etc.) / Strix Halo (experimental, single-GPU)"
    ),
)

PROFILES: dict[str, RuntimeProfile] = {
    CUDA130_PROFILE.profile_id: CUDA130_PROFILE,
    ROCM_LINUX_PROFILE.profile_id: ROCM_LINUX_PROFILE,
    ROCM_WIN_PROFILE.profile_id: ROCM_WIN_PROFILE,
}


def _normalize_platform(platform_name: str | None = None) -> str:
    raw = (platform_name or sys.platform).strip().lower()
    if raw.startswith("win"):
        return "win32"
    if raw.startswith("linux"):
        return "linux"
    return raw


def get_profile(profile_id: str) -> RuntimeProfile:
    key = (profile_id or "").strip().lower()
    if key not in PROFILES:
        raise KeyError(f"Unknown runtime profile: {profile_id!r}")
    return PROFILES[key]


def list_profiles() -> tuple[RuntimeProfile, ...]:
    return tuple(PROFILES.values())


def resolve_requested_backend(requested_backend: str | None = "auto") -> str:
    raw = (requested_backend or "").strip().lower()
    if raw in ("", "auto"):
        env_val = os.environ.get(ENV_GPU_BACKEND, "").strip().lower()
        if env_val in ("cuda", "rocm"):
            return env_val
        if env_val in ("", "auto"):
            return "auto"
        raise ValueError(
            f"Unsupported {ENV_GPU_BACKEND} value: {env_val!r} (expected 'auto', 'cuda', or 'rocm')"
        )
    if raw in ("cuda", "rocm"):
        return raw
    raise ValueError(
        f"Unsupported requested_backend: {requested_backend!r} (expected 'auto', 'cuda', or 'rocm')"
    )


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def resolve_profile_backend_packages(
    profile: RuntimeProfile,
    platform_name: str | None = None,
    *,
    skip_onnxruntime: bool | None = None,
    env_version: str | None = None,
) -> list[str]:
    """Return effective backend package specs for a RuntimeProfile, applying ORT env/skip overrides."""
    skip_ort = _env_flag(ENV_SKIP_PREPARE_ONNXRUNTIME) if skip_onnxruntime is None else bool(skip_onnxruntime)
    plat = (
        "win32" if profile.profile_id == ROCM_WIN_PROFILE.profile_id
        else "linux" if profile.profile_id == ROCM_LINUX_PROFILE.profile_id
        else _normalize_platform(platform_name)
    )
    resolved: list[str] = []
    for spec in profile.backend_packages:
        pkg_name = re.split(r"[<>=!~\[\s;]", spec, maxsplit=1)[0].strip().lower().replace("_", "-")
        if pkg_name in ONNX_CONFLICT_PACKAGES:
            if skip_ort:
                continue
            default_ver = spec.split("==", 1)[1].strip() if "==" in spec else None
            _, _, ort_spec = resolve_onnxruntime_spec(
                profile.backend, plat, onnx_version=default_ver, env_version=env_version
            )
            resolved.append(ort_spec)
        else:
            resolved.append(spec)
    return resolved


def resolve_onnxruntime_spec(
    backend: str | None,
    platform_name: str | None = None,
    *,
    onnx_version: str | None = None,
    env_version: str | None = None,
    cuda_version: str | None = None,
) -> tuple[str, str | None, str]:
    """Resolve the target ONNX Runtime (package, pinned_version, requirement_spec).

    Priority for version pinning:
    1. Explicit ONNXRUNTIME_VERSION env var (or env_version override)
    2. Caller-provided onnx_version
    3. CUDA major mapping (for CUDA backend when cuda_version is known)
    """
    plat = _normalize_platform(platform_name)
    norm_backend = (backend or "").strip().lower()
    raw_env = os.environ.get(ENV_ONNXRUNTIME_VERSION) if env_version is None else env_version
    resolved_env = (raw_env or "").strip() or None
    resolved_arg = (onnx_version or "").strip() or None

    if norm_backend == "rocm":
        package = "onnxruntime-directml" if plat == "win32" else "onnxruntime"
        pinned = resolved_env or resolved_arg
    elif norm_backend == "cpu":
        package = "onnxruntime"
        pinned = resolved_env or resolved_arg
    else:
        package = "onnxruntime-gpu"
        if resolved_env:
            pinned = resolved_env
        elif resolved_arg:
            pinned = resolved_arg
        elif cuda_version:
            cuda_major = str(cuda_version).strip().split(".", 1)[0]
            pinned = ORT_VERSION_BY_CUDA_MAJOR.get(cuda_major)
        else:
            pinned = None

    spec = f"{package}=={pinned}" if pinned else package
    return package, pinned, spec


# ── GPU vendor & iGPU classification ──────────────────────────

_AMD_DISCRETE_RE = re.compile(
    r"\b("
    r"rx\s*\d{3,4}[a-z0-9]*"
    r"|pro\s+w\d{3,4}|radeon\s+pro|ai\s+pro"
    r"|instinct|mi\d{2,3}[a-z]?"
    r"|firepro|radeon\s+vii|fury|vega\s+(?:56|64|frontier)"
    r"|r[79]\s+\d{3,4}"
    r"|8060s|8050s|8040s|strix\s+halo"
    r")\b",
    re.IGNORECASE,
)

_AMD_INTEGRATED_RE = re.compile(
    r"("
    r"radeon\s*(?:\(tm\)|™)?\s*graphics\b"
    r"|\bradeon\s*(?:\(tm\)|™)?\s*(?:610m|660m|680m|740m|760m|780m|840m|860m|880m|890m)\b"
    r"|\bvega\s+(?:3|6|7|8|9|10|11)\b"
    r"|\b(?:raphael|phoenix|hawk\s+point|rembrandt|cezanne|renoir|lucienne|barcelo|picasso|raven|granite\s+ridge|krackan|strix\s+point)\b"
    r")",
    re.IGNORECASE,
)

_INTEL_DISCRETE_RE = re.compile(
    r"\barc\s+[ab]\d{3}[a-z]?\b|\barc\s+pro\s+[ab]\d{2,3}\b",
    re.IGNORECASE,
)

_VIRTUAL_ADAPTER_RE = re.compile(
    r"\b(microsoft\s+basic\s+display|microsoft\s+remote\s+display|virtual\s+display|indirect\s+display|parsec\s+virtual|citrix|vmware|virtualbox|hyper-v\s+video|idd\s+sample)\b",
    re.IGNORECASE,
)


def classify_gpu_vendor(name: str = "", pnp_id: str | None = None, pci_vendor_hex: str | None = None) -> str:
    if pci_vendor_hex:
        norm = pci_vendor_hex.strip().lower().removeprefix("0x")
        if norm == "10de":
            return "nvidia"
        if norm == "1002":
            return "amd"
        if norm == "8086":
            return "intel"

    if pnp_id:
        upper_pnp = pnp_id.upper()
        if "VEN_10DE" in upper_pnp:
            return "nvidia"
        if "VEN_1002" in upper_pnp:
            return "amd"
        if "VEN_8086" in upper_pnp:
            return "intel"

    lower = (name or "").lower()
    if any(token in lower for token in ("nvidia", "geforce", "quadro", "tesla", "rtx ", "gtx ")):
        return "nvidia"
    if any(token in lower for token in ("amd", "radeon", "instinct", "firepro", "advanced micro devices")):
        return "amd"
    if any(token in lower for token in ("intel", "uhd graphics", "iris ", "hd graphics")):
        return "intel"
    return "other"


def is_integrated_gpu_name(name: str, vendor: str) -> bool:
    if vendor == "nvidia":
        return False
    if vendor == "amd":
        if _AMD_DISCRETE_RE.search(name or ""):
            return False
        if _AMD_INTEGRATED_RE.search(name or ""):
            return True
        return False
    if vendor == "intel":
        if _INTEL_DISCRETE_RE.search(name or ""):
            return False
        return True
    return False


# ── Host GPU detection (zero third-party deps) ────────────────

def _run_probe(command: list[str], *, timeout: float = 6.0) -> str | None:
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout,
        "check": False,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        result = subprocess.run(command, **kwargs)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout


def _probe_nvidia_smi(*, include_bus_id: bool = False) -> list[dict[str, Any]]:
    exe = shutil.which("nvidia-smi")
    if not exe and sys.platform == "win32":
        candidate = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        if candidate.is_file():
            exe = str(candidate)
    if not exe:
        return []
    fields = "pci.bus_id,name,memory.total" if include_bus_id else "name,memory.total"
    out = _run_probe([exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"], timeout=5.0)
    if not out:
        return []
    gpus: list[dict[str, Any]] = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if include_bus_id and len(parts) >= 3:
            bus_id, name, mem_raw = parts[0], parts[1], parts[2]
        elif not include_bus_id and len(parts) >= 2:
            bus_id, name, mem_raw = None, parts[0], parts[1]
        else:
            continue
        vram_mb: int | None = None
        try:
            vram_mb = int(float(mem_raw))
        except ValueError:
            vram_mb = None
        gpus.append({
            "name": name,
            "vendor": "nvidia",
            "is_integrated": False,
            "vram_mb": vram_mb,
            "pnp_id": bus_id,
        })
    return gpus


def _parse_adapter_ram_mb(raw: Any) -> int | None:
    if raw is None or raw == "":
        return None
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None
    if val <= 0:
        return None
    return val // (1024 * 1024)


def _probe_windows_cim() -> list[dict[str, Any]]:
    ps_exe = shutil.which("powershell") or shutil.which("pwsh")
    if not ps_exe:
        return []
    script = (
        "Get-CimInstance Win32_VideoController | "
        "Select-Object Name,PNPDeviceID,AdapterRAM | ConvertTo-Json -Compress"
    )
    out = _run_probe([ps_exe, "-NoProfile", "-NonInteractive", "-Command", script], timeout=8.0)
    if not out or not out.strip():
        return []
    try:
        data = json.loads(out)
    except ValueError:
        return []
    items = [data] if isinstance(data, dict) else (data if isinstance(data, list) else [])
    results: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or "").strip()
        pnp_id = str(item.get("PNPDeviceID") or "").strip() or None
        if not name and not pnp_id:
            continue
        vendor = classify_gpu_vendor(name, pnp_id=pnp_id)
        if vendor == "other" and (
            _VIRTUAL_ADAPTER_RE.search(name)
            or (pnp_id and pnp_id.upper().startswith(("ROOT\\", "SWD\\")))
        ):
            continue
        results.append({
            "name": name or "Unknown GPU",
            "vendor": vendor,
            "is_integrated": is_integrated_gpu_name(name, vendor),
            "vram_mb": _parse_adapter_ram_mb(item.get("AdapterRAM")),
            "pnp_id": pnp_id,
        })
    return results


def _probe_windows_wmic() -> list[dict[str, Any]]:
    wmic_exe = shutil.which("wmic")
    if not wmic_exe:
        return []
    out = _run_probe(
        [wmic_exe, "path", "win32_VideoController", "get", "Name,PNPDeviceID,AdapterRAM", "/format:csv"],
        timeout=6.0,
    )
    if not out:
        return []
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    if len(lines) < 2:
        return []
    header = [col.strip().lower() for col in lines[0].split(",")]
    try:
        idx_name = header.index("name")
        idx_pnp = header.index("pnpdeviceid")
        idx_ram = header.index("adapterram")
    except ValueError:
        return []
    results: list[dict[str, Any]] = []
    for line in lines[1:]:
        cols = line.split(",")
        if len(cols) <= max(idx_name, idx_pnp, idx_ram):
            continue
        name = cols[idx_name].strip()
        pnp_id = cols[idx_pnp].strip() or None
        vendor = classify_gpu_vendor(name, pnp_id=pnp_id)
        if vendor == "other" and (
            _VIRTUAL_ADAPTER_RE.search(name)
            or (pnp_id and pnp_id.upper().startswith(("ROOT\\", "SWD\\")))
        ):
            continue
        results.append({
            "name": name or "Unknown GPU",
            "vendor": vendor,
            "is_integrated": is_integrated_gpu_name(name, vendor),
            "vram_mb": _parse_adapter_ram_mb(cols[idx_ram].strip()),
            "pnp_id": pnp_id,
        })
    return results


def _decode_registry_string(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, (bytes, bytearray)):
        try:
            return val.decode("utf-16-le", errors="ignore").rstrip("\x00").strip()
        except Exception:
            return ""
    return ""


def _decode_registry_memory_bytes(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return val
    if isinstance(val, (bytes, bytearray)) and len(val) in (4, 8):
        parsed = int.from_bytes(val, "little", signed=False)
        return parsed if parsed > 0 else None
    return None


_DISPLAY_CLASS_GUID = "{4d36e968-e325-11ce-bfc1-08002be10318}"
_CM_GETIDLIST_FILTER_PRESENT = 0x00000100
_CM_GETIDLIST_FILTER_CLASS = 0x00000200
_CM_LOCATE_DEVNODE_NORMAL = 0x00000000
_CM_DRP_DEVICEDESC = 0x00000001
_CM_DRP_DRIVER = 0x0000000A
_CR_SUCCESS = 0x00000000
_CR_BUFFER_SMALL = 0x0000001A


def _present_windows_display_devices() -> list[tuple[str, str | None, str]] | None:
    """Enumerate currently present Windows Display PnP devices via cfgmgr32 (~1.5 ms, zero subprocess)."""
    try:
        import ctypes
        from ctypes import wintypes

        cfg = ctypes.WinDLL("cfgmgr32")
    except (ImportError, OSError, AttributeError):
        return None

    try:
        cfg.CM_Get_Device_ID_List_SizeW.argtypes = [ctypes.POINTER(wintypes.ULONG), wintypes.LPCWSTR, wintypes.ULONG]
        cfg.CM_Get_Device_ID_List_SizeW.restype = wintypes.ULONG
        cfg.CM_Get_Device_ID_ListW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.ULONG, wintypes.ULONG]
        cfg.CM_Get_Device_ID_ListW.restype = wintypes.ULONG
        cfg.CM_Locate_DevNodeW.argtypes = [ctypes.POINTER(wintypes.DWORD), wintypes.LPCWSTR, wintypes.ULONG]
        cfg.CM_Locate_DevNodeW.restype = wintypes.ULONG
        cfg.CM_Get_DevNode_Registry_PropertyW.argtypes = [
            wintypes.DWORD, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG),
            ctypes.c_void_p, ctypes.POINTER(wintypes.ULONG), wintypes.ULONG,
        ]
        cfg.CM_Get_DevNode_Registry_PropertyW.restype = wintypes.ULONG

        flags = _CM_GETIDLIST_FILTER_CLASS | _CM_GETIDLIST_FILTER_PRESENT
        device_ids: list[str] | None = None
        for _ in range(2):
            size = wintypes.ULONG(0)
            if cfg.CM_Get_Device_ID_List_SizeW(ctypes.byref(size), _DISPLAY_CLASS_GUID, flags) != _CR_SUCCESS:
                return None
            if size.value <= 1:
                return []
            buf = ctypes.create_unicode_buffer(size.value)
            rc = cfg.CM_Get_Device_ID_ListW(_DISPLAY_CLASS_GUID, buf, size.value, flags)
            if rc == _CR_SUCCESS:
                # UTF-16 multi-string (NUL-separated, double-NUL terminated); slice instead of .value.
                device_ids = [item for item in buf[:size.value].split("\x00") if item]
                break
            if rc != _CR_BUFFER_SMALL:
                return None
        if device_ids is None:
            return None

        def _read_prop(devinst: int, prop: int) -> str:
            reg_type = wintypes.ULONG(0)
            buf_bytes = wintypes.ULONG(512)
            for _ in range(2):
                prop_buf = ctypes.create_unicode_buffer(max(1, (buf_bytes.value + 1) // 2))
                rc = cfg.CM_Get_DevNode_Registry_PropertyW(
                    devinst, prop, ctypes.byref(reg_type), prop_buf, ctypes.byref(buf_bytes), 0
                )
                if rc == _CR_SUCCESS:
                    return prop_buf.value.strip()
                if rc != _CR_BUFFER_SMALL or buf_bytes.value <= 0:
                    return ""
            return ""

        devices: list[tuple[str, str | None, str]] = []
        for dev_id in device_ids:
            devinst = wintypes.DWORD(0)
            if cfg.CM_Locate_DevNodeW(ctypes.byref(devinst), dev_id, _CM_LOCATE_DEVNODE_NORMAL) != _CR_SUCCESS:
                continue
            driver_val = _read_prop(devinst.value, _CM_DRP_DRIVER)
            sub_name: str | None = None
            if "\\" in driver_val:
                guid_part, candidate = driver_val.rsplit("\\", 1)
                if guid_part.strip().lower() == _DISPLAY_CLASS_GUID and re.fullmatch(r"\d{4}", candidate.strip()):
                    sub_name = candidate.strip()
            fallback_desc = _read_prop(devinst.value, _CM_DRP_DEVICEDESC)
            devices.append((dev_id, sub_name, fallback_desc))
        return devices
    except (OSError, AttributeError, ValueError):
        return None


def _probe_windows_registry() -> list[dict[str, Any]]:
    try:
        import winreg  # type: ignore[import-not-found]
    except ImportError:
        return []
    present = _present_windows_display_devices()
    if not present:
        return []

    class_path = rf"SYSTEM\CurrentControlSet\Control\Class\{_DISPLAY_CLASS_GUID}"
    results: list[dict[str, Any]] = []
    root = None
    try:
        try:
            root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_path)
        except OSError:
            root = None

        for dev_id, sub_name, fallback_desc in present:
            name = ""
            pnp_id = dev_id.strip() or None
            vram_mb = None
            if root is not None and sub_name:
                try:
                    with winreg.OpenKey(root, sub_name) as sub:
                        for val_name in ("DriverDesc", "HardwareInformation.AdapterString"):
                            try:
                                val, _ = winreg.QueryValueEx(sub, val_name)
                                parsed_name = _decode_registry_string(val)
                                if parsed_name:
                                    name = parsed_name
                                    break
                            except OSError:
                                continue
                        if not pnp_id:
                            try:
                                val, _ = winreg.QueryValueEx(sub, "MatchingDeviceId")
                                parsed_pnp = _decode_registry_string(val)
                                if parsed_pnp:
                                    pnp_id = parsed_pnp
                            except OSError:
                                pass
                        for mem_key in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
                            try:
                                val, _ = winreg.QueryValueEx(sub, mem_key)
                                mem_bytes = _decode_registry_memory_bytes(val)
                                if mem_bytes is not None:
                                    vram_mb = mem_bytes // (1024 * 1024)
                                    break
                            except OSError:
                                continue
                except OSError:
                    pass
            if not name:
                name = fallback_desc
            if not name and not pnp_id:
                continue
            vendor = classify_gpu_vendor(name, pnp_id=pnp_id)
            if vendor == "other" and (
                _VIRTUAL_ADAPTER_RE.search(name)
                or (pnp_id and pnp_id.upper().startswith(("ROOT\\", "SWD\\")))
            ):
                continue
            results.append({
                "name": name or "Unknown GPU",
                "vendor": vendor,
                "is_integrated": is_integrated_gpu_name(name, vendor),
                "vram_mb": vram_mb,
                "pnp_id": pnp_id,
            })
    finally:
        if root is not None:
            root.Close()
    return results


def _needs_nvidia_smi_enrichment(win_gpus: list[dict[str, Any]], *, from_registry: bool) -> bool:
    if not from_registry:
        # CIM/WMIC Win32_VideoController.AdapterRAM overflows at 4 GiB.
        return True
    for gpu in win_gpus:
        if gpu.get("vendor") != "nvidia":
            continue
        name = str(gpu.get("name") or "").strip()
        vram_mb = gpu.get("vram_mb")
        if not name or name == "Unknown GPU" or vram_mb is None or vram_mb <= 0:
            return True
    return False


def _detect_windows_gpus() -> list[dict[str, Any]]:
    win_gpus = _probe_windows_registry()
    from_registry = bool(win_gpus)
    if not win_gpus:
        win_gpus = _probe_windows_cim()
    if not win_gpus:
        win_gpus = _probe_windows_wmic()

    if not win_gpus:
        return _probe_nvidia_smi(include_bus_id=False)

    if _needs_nvidia_smi_enrichment(win_gpus, from_registry=from_registry):
        nv_gpus = _probe_nvidia_smi(include_bus_id=False)
        if nv_gpus:
            nv_indices = [i for i, g in enumerate(win_gpus) if g["vendor"] == "nvidia"]
            if nv_indices:
                for pos, nv_gpu in enumerate(nv_gpus):
                    if pos < len(nv_indices):
                        target = win_gpus[nv_indices[pos]]
                        if nv_gpu["vram_mb"] is not None:
                            target["vram_mb"] = nv_gpu["vram_mb"]
                        if nv_gpu["name"]:
                            target["name"] = nv_gpu["name"]
                    else:
                        win_gpus.append(nv_gpu)
            else:
                win_gpus = nv_gpus + win_gpus
    return win_gpus


def _probe_linux_lspci_map() -> dict[str, str]:
    lspci = shutil.which("lspci")
    if not lspci:
        return {}
    out = _run_probe([lspci, "-D"], timeout=5.0)
    if not out:
        return {}
    slot_map: dict[str, str] = {}
    for line in out.splitlines():
        m = re.match(r"^([0-9a-fA-F:.]+)\s+[^:]+:\s+(.+)$", line.strip())
        if not m:
            continue
        slot = m.group(1).lower()
        desc = m.group(2).strip()
        slot_map[slot] = desc
    return slot_map


def _probe_linux_amd_names() -> list[str]:
    for cmd in (
        ["amd-smi", "static", "--asic", "--json"],
        ["rocm-smi", "--showproductname", "--json"],
    ):
        exe = shutil.which(cmd[0])
        if not exe:
            continue
        out = _run_probe([exe, *cmd[1:]], timeout=5.0)
        if not out:
            continue
        try:
            payload = json.loads(out)
        except ValueError:
            continue
        names: list[str] = []
        if isinstance(payload, dict):
            for entry in payload.values():
                if isinstance(entry, dict):
                    for key in ("Card Series", "Card Model", "market_name", "Market Name"):
                        val = entry.get(key)
                        if isinstance(val, str) and val.strip():
                            names.append(val.strip())
                            break
        elif isinstance(payload, list):
            for entry in payload:
                if isinstance(entry, dict):
                    asic = entry.get("asic") if isinstance(entry.get("asic"), dict) else entry
                    val = asic.get("market_name") or asic.get("name")
                    if isinstance(val, str) and val.strip():
                        names.append(val.strip())
        if names:
            return names
    return []


def _normalize_pci_slot(slot: str | None) -> str | None:
    if not slot:
        return None
    s = slot.strip().lower()
    # nvidia-smi outputs 8-hex domain like 00000000:01:00.0; sysfs/lspci uses 0000:01:00.0
    m = re.match(r"^(?:0000)?([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f])$", s)
    if m:
        return m.group(1)
    return s


def _read_linux_nvidia_proc_models() -> dict[str, str]:
    models: dict[str, str] = {}
    proc_root = Path("/proc/driver/nvidia/gpus")
    if not proc_root.is_dir():
        return models
    try:
        for entry in sorted(proc_root.iterdir()):
            info_file = entry / "information"
            slot = _normalize_pci_slot(entry.name)
            if not slot or not info_file.is_file():
                continue
            try:
                for line in info_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("Model:"):
                        model = line.split(":", 1)[1].strip()
                        if model:
                            models[slot] = model
                        break
            except OSError:
                continue
    except OSError:
        pass
    return models


def _scan_linux_drm_gpus(
    *,
    lspci_map: dict[str, str] | None = None,
    nv_by_slot: dict[str, dict[str, Any]] | None = None,
    amd_names: list[str] | None = None,
    nv_proc_models: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], set[str]]:
    drm_root = Path("/sys/class/drm")
    gpus: list[dict[str, Any]] = []
    seen_slots: set[str] = set()
    if not drm_root.is_dir():
        return gpus, seen_slots

    amd_cursor = 0
    try:
        cards = sorted(
            (p for p in drm_root.iterdir() if re.fullmatch(r"card\d+", p.name)),
            key=lambda p: int(p.name[4:]),
        )
    except OSError:
        return gpus, seen_slots

    for card in cards:
        device_dir = card / "device"
        vendor_file = device_dir / "vendor"
        if not vendor_file.is_file():
            continue
        try:
            vendor_hex = vendor_file.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        vendor = classify_gpu_vendor(pci_vendor_hex=vendor_hex)

        slot: str | None = None
        uevent = device_dir / "uevent"
        if uevent.is_file():
            try:
                for line in uevent.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("PCI_SLOT_NAME="):
                        slot = _normalize_pci_slot(line.split("=", 1)[1])
                        break
            except OSError:
                pass
        if slot:
            seen_slots.add(slot)

        vram_mb: int | None = None
        vram_file = device_dir / "mem_info_vram_total"
        if vram_file.is_file():
            try:
                vram_bytes = int(vram_file.read_text(encoding="utf-8", errors="ignore").strip())
                if vram_bytes > 0:
                    vram_mb = vram_bytes // (1024 * 1024)
            except (OSError, ValueError):
                pass

        name = (lspci_map or {}).get(slot or "", "")
        if vendor == "nvidia" and slot and nv_by_slot and slot in nv_by_slot:
            nv = nv_by_slot[slot]
            if nv["name"]:
                name = nv["name"]
            if nv["vram_mb"] is not None:
                vram_mb = nv["vram_mb"]
        elif vendor == "nvidia" and not name and slot and nv_proc_models and slot in nv_proc_models:
            name = nv_proc_models[slot]
        elif vendor == "amd" and amd_names and amd_cursor < len(amd_names):
            if not name or (not _AMD_DISCRETE_RE.search(name) and not _AMD_INTEGRATED_RE.search(name)):
                name = amd_names[amd_cursor]
            amd_cursor += 1

        if not name:
            prod_file = device_dir / "product_name"
            if prod_file.is_file():
                try:
                    name = prod_file.read_text(encoding="utf-8", errors="ignore").strip()
                except OSError:
                    pass
        if not name:
            dev_hex = ""
            try:
                dev_hex = (device_dir / "device").read_text(encoding="utf-8", errors="ignore").strip()
            except OSError:
                pass
            name = f"{vendor.upper()} GPU ({vendor_hex}:{dev_hex})" if dev_hex else f"{vendor.upper()} GPU"

        gpus.append({
            "name": name,
            "vendor": vendor,
            "is_integrated": is_integrated_gpu_name(name, vendor),
            "vram_mb": vram_mb,
            "pnp_id": slot,
        })
    return gpus, seen_slots


def _detect_linux_gpus() -> tuple[list[dict[str, Any]], bool]:
    has_kfd = Path("/dev/kfd").exists()
    lspci_map = _probe_linux_lspci_map()
    nv_smi_gpus = _probe_nvidia_smi(include_bus_id=True)
    nv_by_slot = {
        _normalize_pci_slot(g.get("pnp_id")): g
        for g in nv_smi_gpus
        if _normalize_pci_slot(g.get("pnp_id"))
    }
    amd_names = _probe_linux_amd_names()
    gpus, seen_slots = _scan_linux_drm_gpus(
        lspci_map=lspci_map, nv_by_slot=nv_by_slot, amd_names=amd_names
    )

    # Include any nvidia-smi GPU not exposed via /sys/class/drm (e.g. headless containers).
    for nv in nv_smi_gpus:
        slot = _normalize_pci_slot(nv.get("pnp_id"))
        if slot and slot in seen_slots:
            continue
        gpus.append({
            "name": nv["name"],
            "vendor": "nvidia",
            "is_integrated": False,
            "vram_mb": nv["vram_mb"],
            "pnp_id": slot,
        })

    return gpus, has_kfd


def probe_fast_host_gpus(platform_name: str | None = None) -> list[dict[str, Any]]:
    """Zero-subprocess host GPU probe (Windows winreg ~0.3 ms; Linux /sys/class/drm)."""
    plat = _normalize_platform(platform_name)
    if plat == "win32":
        return _probe_windows_registry()
    if plat == "linux":
        gpus, _ = _scan_linux_drm_gpus(nv_proc_models=_read_linux_nvidia_proc_models())
        return gpus
    return []


def detect_host_gpus(platform_name: str | None = None) -> dict[str, Any]:
    """Detect host GPUs using only standard library + OS commands with timeouts."""
    plat = _normalize_platform(platform_name)
    has_kfd: bool | None = None
    if plat == "win32":
        gpus = _detect_windows_gpus()
    elif plat == "linux":
        gpus, has_kfd = _detect_linux_gpus()
    else:
        gpus = []

    has_nvidia = any(g["vendor"] == "nvidia" for g in gpus)
    has_amd = any(g["vendor"] == "amd" for g in gpus)
    has_amd_discrete = any(g["vendor"] == "amd" and not g["is_integrated"] for g in gpus)
    return {
        "gpus": gpus,
        "has_nvidia": has_nvidia,
        "has_amd": has_amd,
        "has_amd_discrete": has_amd_discrete,
        "has_kfd": has_kfd,
    }


def select_profile(
    requested_backend: str | None = "auto",
    platform_name: str | None = None,
    host_gpus: dict[str, Any] | None = None,
) -> RuntimeProfile:
    """Select the target RuntimeProfile based on requested backend, OS, and detected GPUs."""
    plat = _normalize_platform(platform_name)
    backend = resolve_requested_backend(requested_backend)

    if backend == "cuda":
        return CUDA130_PROFILE
    if backend == "rocm":
        if plat == "win32":
            return ROCM_WIN_PROFILE
        if plat == "linux":
            return ROCM_LINUX_PROFILE
        raise ValueError(f"ROCm runtime profile is not supported on platform {plat!r}")

    # Auto selection:
    # 1. NVIDIA discrete GPU always wins (even if an AMD iGPU is also present).
    # 2. Otherwise if an AMD GPU is detected, choose the OS-matched ROCm profile.
    # 3. Otherwise fall back to the default CUDA 13.0 profile.
    info = host_gpus if host_gpus is not None else detect_host_gpus(platform_name=plat)
    if info.get("has_nvidia"):
        return CUDA130_PROFILE
    if info.get("has_amd"):
        if plat == "win32":
            return ROCM_WIN_PROFILE
        if plat == "linux":
            return ROCM_LINUX_PROFILE
    return CUDA130_PROFILE


# ── Venv profile marker & installed backend detection ─────────

def venv_root_for_python(executable: str | Path | None = None) -> Path:
    """Return the venv root directory for a Python executable without dereferencing symlinks."""
    exe = Path(executable if executable is not None else sys.executable)
    if not exe.is_absolute():
        exe = Path.cwd() / exe
    parent = exe.parent
    if parent.name.lower() in {"scripts", "bin"}:
        return parent.parent
    return parent


def is_venv_python(executable: str | Path | None = None) -> bool:
    """Return True only when the Python executable belongs to a virtual environment."""
    if executable is None:
        if getattr(sys, "real_prefix", None) is not None or sys.prefix != sys.base_prefix:
            return True
        return (venv_root_for_python(sys.executable) / "pyvenv.cfg").is_file()
    return (venv_root_for_python(executable) / "pyvenv.cfg").is_file()


def read_venv_profile_marker(venv_root: str | Path) -> dict[str, Any] | None:
    marker_path = Path(venv_root) / VENV_PROFILE_MARKER
    if not marker_path.is_file():
        return None
    try:
        data = json.loads(marker_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def write_venv_profile_marker(
    venv_root: str | Path,
    profile: RuntimeProfile | str,
    torch_version: str | None = None,
) -> Path:
    from datetime import datetime, timezone

    resolved_profile = get_profile(profile) if isinstance(profile, str) else profile
    root = Path(venv_root)
    root.mkdir(parents=True, exist_ok=True)
    marker_path = root / VENV_PROFILE_MARKER
    payload = {
        "profile_id": resolved_profile.profile_id,
        "backend": resolved_profile.backend,
        "vendor": resolved_profile.vendor,
        "platform": resolved_profile.platform,
        "torch_version": torch_version or resolved_profile.torch,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    marker_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return marker_path


def _read_dist_info_version(site_packages: Path, dist_prefix: str) -> str | None:
    if not site_packages.is_dir():
        return None
    for dist_info in sorted(site_packages.glob(f"{dist_prefix}-*.dist-info")):
        metadata = dist_info / "METADATA"
        if not metadata.is_file():
            continue
        try:
            for line in metadata.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("Version:"):
                    return line.split(":", 1)[1].strip()
                if line == "":
                    break
        except OSError:
            continue
    return None


def site_packages_for_venv(venv_root: str | Path | None = None) -> list[Path]:
    """Return existing site-packages directories for a venv root or the active interpreter."""
    root = Path(venv_root) if venv_root is not None else Path(sys.prefix)
    candidates: list[Path] = [root / "Lib" / "site-packages"]
    for lib_name in ("lib", "lib64"):
        lib_dir = root / lib_name
        if lib_dir.is_dir():
            candidates.extend(sorted(lib_dir.glob("python*/site-packages")))
    existing = [p for p in candidates if p.is_dir()]
    if existing or venv_root is not None:
        return existing
    return [Path(p) for p in sys.path if p and p.lower().endswith("site-packages") and Path(p).is_dir()]


def detect_installed_torch_version(venv_root: str | Path | None = None) -> str | None:
    if venv_root is None:
        import importlib.metadata

        try:
            return importlib.metadata.version("torch")
        except importlib.metadata.PackageNotFoundError:
            return None

    for sp in site_packages_for_venv(venv_root):
        version = _read_dist_info_version(sp, "torch")
        if version:
            return version
    return None


def parse_torch_wheel_tag(version: str | None) -> tuple[str | None, str | None]:
    """Parse standard PyTorch wheel tags without importing torch.

    Returns ("cuda", "13.0"), ("rocm", "7.2.1"), ("rocm", None), ("cpu", None), or (None, None).
    """
    if not version:
        return None, None
    lower = version.strip().lower()
    cu_match = re.search(r"\+cu(\d+)", lower)
    if cu_match:
        digits = cu_match.group(1)
        formatted = f"{digits[:-1]}.{digits[-1]}" if len(digits) > 1 else digits
        return "cuda", formatted
    if re.search(r"\+cu(?=$|[^a-z])", lower):
        return "cuda", None
    rocm_match = re.search(r"\+rocm([0-9]+(?:\.[0-9]+)*)", lower)
    if rocm_match:
        return "rocm", rocm_match.group(1)
    if "+rocm" in lower:
        return "rocm", None
    if "+cpu" in lower:
        return "cpu", None
    return None, None


def describe_torch_backend(
    torch_version: str | None,
    *,
    cuda_version: str | None = None,
    hip_version: str | None = None,
    default_backend: str = "cpu",
) -> tuple[str | None, str | None, str | None, str]:
    """Normalize torch backend info into (backend, cuda_ver, hip_ver, backend_label)."""
    clean_hip = (str(hip_version).split("-", 1)[0].strip() or str(hip_version).strip() or None) if hip_version else None
    clean_cuda = str(cuda_version).strip() if cuda_version else None
    tag_backend, tag_ver = parse_torch_wheel_tag(torch_version)
    if clean_hip or tag_backend == "rocm":
        ver = clean_hip or (tag_ver if tag_backend == "rocm" else None)
        return "rocm", None, ver, f"ROCm {ver}" if ver else "ROCm"
    if clean_cuda or tag_backend == "cuda":
        ver = clean_cuda or (tag_ver if tag_backend == "cuda" else None)
        return "cuda", ver, None, f"CUDA {ver}" if ver else "CUDA"
    if tag_backend == "cpu" or default_backend == "cpu":
        return "cpu", None, None, "CPU"
    return None, None, None, ""


def _backend_from_torch_version(version: str | None) -> str | None:
    backend, _ = parse_torch_wheel_tag(version)
    return backend


def detect_installed_backend(
    venv_root: str | Path | None = None,
    installed_torch_version: str | None = None,
) -> str | None:
    """Infer the accelerator backend ('cuda', 'rocm', 'cpu', or None) of a venv."""
    torch_ver = installed_torch_version
    if torch_ver is None:
        torch_ver = detect_installed_torch_version(venv_root)

    backend = _backend_from_torch_version(torch_ver)
    if backend is not None:
        return backend

    marker_root = Path(venv_root) if venv_root is not None else (
        venv_root_for_python(sys.executable) if installed_torch_version is None else None
    )
    if marker_root is not None:
        marker = read_venv_profile_marker(marker_root)
        if marker:
            marker_backend = str(marker.get("backend") or "").strip().lower()
            if marker_backend in {"cuda", "rocm", "cpu"}:
                return marker_backend
    return None


def _backend_display(backend: str | None) -> str:
    return {
        "cuda": "NVIDIA CUDA",
        "rocm": "AMD ROCm",
        "cpu": "CPU",
    }.get(backend or "", backend or "unknown")


def _format_gpu_summary(host_info: dict[str, Any]) -> tuple[str, str]:
    gpus = host_info.get("gpus") or []
    if not gpus:
        return ("No NVIDIA or AMD GPU detected", "未检测到 NVIDIA 或 AMD 显卡")
    names = [g.get("name") or g.get("vendor", "GPU") for g in gpus]
    joined = ", ".join(names)
    return (joined, joined)


def check_venv_hardware_mismatch(
    installed_backend: str | None,
    host_info: dict[str, Any] | None,
    requested_backend: str | None = "auto",
    venv_path: str | Path | None = None,
    *,
    python_executable: str | Path | None = None,
    platform_name: str | None = None,
) -> dict[str, Any]:
    """Check whether an existing Python/venv backend conflicts with host hardware or requested backend."""
    req = resolve_requested_backend(requested_backend)
    inst = (installed_backend or "").strip().lower() or None
    info = host_info if host_info is not None else detect_host_gpus()
    has_nvidia = bool(info.get("has_nvidia"))
    has_amd = bool(info.get("has_amd"))

    if req in {"cuda", "rocm"}:
        expected_backend: str | None = req
    elif has_nvidia:
        expected_backend = "cuda"
    elif has_amd:
        expected_backend = "rocm"
    else:
        expected_backend = inst

    mismatch = False
    reason: str | None = None

    if req in {"cuda", "rocm"} and inst is not None and inst != req:
        mismatch = True
        reason = "requested_backend_conflict"
    elif req == "auto":
        if inst == "cuda" and has_amd and not has_nvidia:
            mismatch = True
            reason = "cuda_venv_on_amd_host"
        elif inst == "rocm" and has_nvidia and not has_amd:
            mismatch = True
            reason = "rocm_venv_on_nvidia_host"

    if not mismatch:
        return {
            "mismatch": False,
            "installed_backend": inst,
            "expected_backend": expected_backend,
            "reason": None,
            "message_en": "",
            "message_zh": "",
        }

    plat = _normalize_platform(platform_name) if platform_name is not None else None
    gpu_en, gpu_zh = _format_gpu_summary(info)
    inst_label = _backend_display(inst)
    exp_label = _backend_display(expected_backend)
    env_label = str(venv_path or python_executable or "venv")

    if plat == "win32":
        launcher_en = "start.bat"
        launcher_zh = "start.bat"
    elif plat == "linux":
        launcher_en = "start.sh (without --use-system-python, or pass --venv <dir>)"
        launcher_zh = "start.sh（不使用 --use-system-python，或使用 --venv <目录> 指定隔离目录）"
    else:
        launcher_en = "start.bat / start.sh (on Linux, pass --venv <dir>)"
        launcher_zh = "start.bat / start.sh（Linux 可使用 --venv <目录> 指定隔离目录）"

    message_en = (
        f"Current Python environment ({env_label}) has {inst_label} PyTorch installed, "
        f"but this machine requires {exp_label} (detected GPU: {gpu_en}). "
        f"Cross-backend in-place overwrite is not supported. "
        f"Please use an isolated project virtual environment, or back up the existing environment and re-run {launcher_en}."
    )
    message_zh = (
        f"当前 Python 环境（{env_label}）的 PyTorch 后端为 {inst_label}，但本机需要 {exp_label}（检测到显卡：{gpu_zh}）。"
        f"不支持跨后端覆盖安装。"
        f"请使用独立的项目虚拟环境，或备份现有环境后重新运行 {launcher_zh}。"
    )

    return {
        "mismatch": True,
        "installed_backend": inst,
        "expected_backend": expected_backend,
        "reason": reason,
        "message_en": message_en,
        "message_zh": message_zh,
    }


# ── Version matching & install plan formatting ────────────────

def torch_version_matches_profile(
    installed_torch: str | None,
    installed_tv: str | None,
    profile: RuntimeProfile | str,
) -> bool:
    """Check whether installed torch/torchvision versions match the target RuntimeProfile."""
    if not installed_torch or not installed_tv:
        return False
    prof = get_profile(profile) if isinstance(profile, str) else profile
    cur_torch = installed_torch.strip()
    cur_tv = installed_tv.strip()

    if prof.profile_id == "rocm_linux":
        torch_prefix = f"{prof.torch.split('+', 1)[0]}+rocm"
        tv_prefix = f"{prof.torchvision.split('+', 1)[0]}+rocm"
        return cur_torch.startswith(torch_prefix) and cur_tv.startswith(tv_prefix)

    return cur_torch == prof.torch and cur_tv == prof.torchvision


def _format_vram_human(vram_mb: int | None) -> str:
    if not vram_mb or vram_mb <= 0:
        return ""
    if vram_mb >= 1024:
        gb = vram_mb / 1024.0
        return f"{int(round(gb))} GB" if abs(gb - round(gb)) < 0.15 else f"{gb:.1f} GB"
    return f"{vram_mb} MB"


def _disk_free_info(workspace_path: Path | None = None) -> tuple[float | None, str]:
    target = workspace_path or Path(__file__).resolve().parents[1]
    probe = target
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        free_gb = shutil.disk_usage(probe).free / (1024 ** 3)
    except OSError:
        return None, ""
    drive = probe.drive or str(probe)
    return free_gb, drive


def _count_requirements_packages(workspace_path: Path | None = None) -> int:
    req_file = (workspace_path or Path(__file__).resolve().parents[1]) / "requirements.txt"
    try:
        return sum(1 for raw in req_file.read_text(encoding="utf-8").splitlines() if raw.split("#", 1)[0].strip())
    except OSError:
        return 0


def _plan_display_width(text: str) -> int:
    import unicodedata

    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def format_install_plan(
    host_info: dict[str, Any],
    profile: RuntimeProfile,
    *,
    requested_backend: str = "auto",
    platform_name: str | None = None,
    workspace_path: Path | None = None,
    use_color: bool | None = None,
) -> str:
    """Format a clear bilingual first-time install plan summarizing hardware, disk, and packages."""
    from tools.pip_runner import _supports_color, style_console

    plat = _normalize_platform(platform_name)
    gpus = host_info.get("gpus") or []
    has_nvidia = bool(host_info.get("has_nvidia"))
    has_amd = bool(host_info.get("has_amd"))
    color = _supports_color() if use_color is None else bool(use_color)

    def _s(text: str, name: str) -> str:
        return style_console(text, name, enabled=color)

    def _row(label: str, value: str, width: int) -> str:
        pad = " " * max(0, width - _plan_display_width(label))
        return f"{_s(label, 'muted')}{pad}  {value}"

    hw_rows: list[tuple[str, str]] = []
    notes: list[str] = []
    if gpus:
        for idx, gpu in enumerate(gpus):
            vendor = str(gpu.get("vendor") or "other").upper()
            name = str(gpu.get("name") or "Unknown GPU")
            kind = "iGPU" if gpu.get("is_integrated") else "dGPU"
            vram_txt = _format_vram_human(gpu.get("vram_mb"))
            vram_part = f"  {_s(vram_txt, 'cyan')}" if vram_txt else ""
            lbl = "GPU / 显卡" if idx == 0 else f"GPU {idx}"
            hw_rows.append((lbl, f"{name}{vram_part}  {_s(f'{vendor} {kind}', 'dim')}"))
        if has_nvidia and has_amd and requested_backend == "auto":
            notes.append(
                "Note: Both NVIDIA and AMD GPUs detected; prioritizing NVIDIA discrete GPU (CUDA). / "
                "提示：同时检测到 NVIDIA 与 AMD 显卡，自动优先选用 NVIDIA 独显（CUDA）。"
            )
        elif has_amd and not has_nvidia and any(g.get("is_integrated") for g in gpus) and host_info.get("has_amd_discrete"):
            notes.append(
                "Note: AMD discrete GPU and integrated GPU detected; prioritizing discrete GPU. / "
                "提示：同时检测到 AMD 独显与核显，将优先选用独立显卡。"
            )
    else:
        hw_rows.append((
            "GPU / 显卡",
            _s("No dedicated GPU detected; using default CUDA profile / 未检测到独显，使用默认 CUDA 方案", "yellow"),
        ))

    hw_rows.append((
        "Backend / 后端",
        f"{_s(profile.display_name, 'cyan')}  {_s(f'{profile.profile_id} ({requested_backend})', 'dim')}",
    ))

    free_gb, drive = _disk_free_info(workspace_path)
    if free_gb is not None:
        drive_part = f"{drive}, " if drive else ""
        if free_gb < 15.0:
            disk_val = _s(
                f"{free_gb:.1f} GB free ({drive_part}recommended 15+ GB, install needs ~6-8 GB) / 空间偏低，建议预留 15 GB 以上",
                "yellow",
            )
        else:
            disk_val = f"{_s(f'{free_gb:.1f} GB free', 'green')}  {_s(f'({drive_part}install needs ~6-8 GB)', 'dim')}"
        hw_rows.append(("Disk / 磁盘空间", disk_val))

    comp_rows: list[tuple[str, str]] = []
    if profile.rocm_sdk_urls:
        comp_rows.append(("ROCm SDK", ", ".join(url.rsplit("/", 1)[-1] for url in profile.rocm_sdk_urls)))
    size_hint = f"  {_s('(~2.6 GB)', 'dim')}" if profile.backend == "cuda" else ""
    comp_rows.append(("PyTorch", f"torch=={profile.torch}, torchvision=={profile.torchvision}{size_hint}"))
    effective_backend_pkgs = resolve_profile_backend_packages(profile, plat)
    if effective_backend_pkgs:
        comp_rows.append(("Acceleration", ", ".join(effective_backend_pkgs)))
    triton = profile.triton_spec(plat)
    if triton:
        comp_rows.append(("Triton (optional)", triton))
    elif profile.profile_id == "rocm_linux":
        comp_rows.append(("Triton", "pytorch-triton-rocm (bundled / 随 PyTorch ROCm 源附带)"))
    req_count = _count_requirements_packages(workspace_path)
    req_hint = f"  {_s(f'({req_count} packages)', 'dim')}" if req_count else ""
    comp_rows.append(("Dependencies", f"requirements.txt{req_hint}"))

    width = max((_plan_display_width(lbl) for lbl, _ in (*hw_rows, *comp_rows)), default=16)
    lines = [_row(lbl, val, width) for lbl, val in hw_rows]
    lines.extend(f"  {_s(note, 'muted')}" for note in notes)
    if profile.prerequisites_zh:
        lines.append(_row("Prerequisites", profile.prerequisites_zh, width))
    if profile.prerequisites_en:
        lines.append(_row("", _s(profile.prerequisites_en, "dim"), width))
    lines.extend(["", _s("Install Plan / 安装清单", "cyan")])
    lines.extend(_row(lbl, val, width) for lbl, val in comp_rows)
    return "\n".join(lines)


# ── CLI entrypoint ────────────────────────────────────────────

def _build_parser():
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m tools.runtime_profiles",
        description="Probe host GPUs, resolve runtime profiles, and detect venv mismatches.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    probe_parser = subparsers.add_parser("probe", help="Probe host GPUs and print selected install plan")
    probe_parser.add_argument("--backend", choices=("auto", "cuda", "rocm"), default=None)
    probe_parser.add_argument("--format", choices=("text", "json"), default="text")
    probe_parser.add_argument("--platform", default=None)

    mismatch_parser = subparsers.add_parser("check-mismatch", help="Check existing venv against host GPUs")
    mismatch_parser.add_argument("--venv", default=None, help="Path to existing venv root directory")
    mismatch_parser.add_argument("--backend", choices=("auto", "cuda", "rocm"), default=None)
    mismatch_parser.add_argument("--format", choices=("text", "json"), default="text")
    mismatch_parser.add_argument("--platform", default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    plat = _normalize_platform(args.platform)
    requested = resolve_requested_backend(args.backend)

    if args.command == "probe":
        host_info = detect_host_gpus(platform_name=plat)
        profile = select_profile(requested_backend=requested, platform_name=plat, host_gpus=host_info)
        plan_text = format_install_plan(
            host_info, profile, requested_backend=requested, platform_name=plat,
            use_color=False if args.format == "json" else None,
        )
        if args.format == "json":
            payload = {
                "requested_backend": requested,
                "platform": plat,
                "host_gpus": host_info,
                "profile": profile.to_dict(platform_name=plat),
                "plan_text": plan_text,
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(plan_text)
        return 0

    if args.command == "check-mismatch":
        venv_path: Path | None = Path(args.venv) if args.venv else (
            venv_root_for_python(sys.executable) if is_venv_python() else None
        )
        installed_backend = detect_installed_backend(venv_root=venv_path)
        host_info = detect_host_gpus(platform_name=plat)
        result = check_venv_hardware_mismatch(
            installed_backend=installed_backend,
            host_info=host_info,
            requested_backend=requested,
            venv_path=venv_path,
            python_executable=sys.executable,
            platform_name=plat,
        )
        if args.format == "json":
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif result["mismatch"]:
            print(result["message_zh"])
            print(result["message_en"])
        else:
            print(
                f"OK: venv backend ({result['installed_backend'] or 'uninitialized'}) matches host environment. / "
                f"环境匹配（当前后端：{result['installed_backend'] or '未初始化'}）。"
            )
        return 2 if result["mismatch"] else 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
