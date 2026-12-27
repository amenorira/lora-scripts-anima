"""Download, install and verify compatible FlashAttention 2 wheels."""
from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename
from packaging.version import InvalidVersion, Version

from tools.ensure_runtime import package_version
from tools.runtime_profiles import describe_torch_backend
from tools.wheel_download import fetch_wheel, verified_wheel

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "flash_attn"
CATALOG = Path(__file__).with_name("flash_attention_wheels.json")
_ROCM_SDPA_MSG = (
    "ROCm PyTorch already provides FlashAttention acceleration via built-in SDPA (AOTriton); "
    "no standalone flash-attn wheel is needed. / "
    "ROCm 版 PyTorch 已通过内置 SDPA（AOTriton）提供 FlashAttention 加速，无需单独安装此组件。"
)


@lru_cache(maxsize=1)
def _sys_tag_strings() -> tuple[str, ...]:
    return tuple(str(tag) for tag in sys_tags())


def _build_env(
    torch_str: str | None,
    torch_tag: str | None,
    *,
    backend: str,
    cuda: str | None,
    hip: str | None,
    backend_label: str,
    supported_gpu: bool,
) -> dict:
    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch": torch_str, "torch_tag": torch_tag, "cuda": cuda, "hip": hip,
        "backend": backend, "backend_label": backend_label,
        "tags": list(_sys_tag_strings()), "supported_gpu": supported_gpu,
    }


def environment_from_capabilities(caps: dict) -> dict:
    """Build the wheel-matching env dict from a cached accelerator snapshot without importing torch."""
    raw_torch = caps.get("torch_version")
    torch_str = torch_tag = None
    if raw_torch:
        raw_text = str(raw_torch)
        try:
            parsed = Version(raw_text)
            torch_str, torch_tag = str(parsed), f"{parsed.major}.{parsed.minor}"
        except InvalidVersion:
            torch_str = raw_text
            match = re.match(r"^(\d+\.\d+)", raw_text)
            torch_tag = match.group(1) if match else None
    backend = str(caps.get("backend") or "cpu")
    ver = caps.get("backend_version")
    supported_gpu = False
    if backend == "cuda":
        gpus = caps.get("gpus") or []
        target = [g for g in gpus if not g.get("is_integrated")] or gpus
        if target:
            sms = [re.fullmatch(r"sm_(\d+)\d", str(g.get("arch") or "").strip().lower()) for g in target]
            supported_gpu = all(m is not None and int(m.group(1)) >= 8 for m in sms)
        else:
            fa_supported = ((caps.get("capabilities") or {}).get("flash_attn") or {}).get("supported")
            supported_gpu = fa_supported if isinstance(fa_supported, bool) else False
    return _build_env(
        torch_str, torch_tag, backend=backend,
        cuda=ver if backend == "cuda" else None,
        hip=ver if backend == "rocm" else None,
        backend_label=str(caps.get("backend_label") or "CPU"),
        supported_gpu=supported_gpu,
    )


def detect_environment() -> dict:
    import torch

    raw_version = str(torch.__version__)
    version = Version(raw_version)
    version_ns = getattr(torch, "version", None)
    backend, cuda_ver, hip_ver, backend_label = describe_torch_backend(
        raw_version,
        cuda_version=getattr(version_ns, "cuda", None) if version_ns is not None else None,
        hip_version=getattr(version_ns, "hip", None) if version_ns is not None else None,
    )
    supported_gpu = (
        backend == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() > 0
        and all(torch.cuda.get_device_capability(i)[0] >= 8 for i in range(torch.cuda.device_count()))
    )
    return _build_env(
        str(version), f"{version.major}.{version.minor}", backend=backend,
        cuda=cuda_ver, hip=hip_ver, backend_label=backend_label, supported_gpu=supported_gpu,
    )


def matching_wheel_name(url: str, env: dict) -> str | None:
    name = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
    try:
        distribution, version, _, tags = parse_wheel_filename(name)
    except Exception:
        return None
    abi = re.fullmatch(r"cu(\d+)torch(\d+\.\d+)", version.local or "")
    if (distribution != "flash-attn" or version.major != 2 or version.is_prerelease or not abi
            or abi[1] != str(env.get("cuda") or "").replace(".", "")
            or abi[2] != env.get("torch_tag")
            or not set(map(str, tags)).intersection(env.get("tags", []))):
        return None
    return name


def bundled_wheel(env: dict) -> dict | None:
    target_backend = env.get("backend", "cuda" if env.get("cuda") else "cpu")
    for entry in json.loads(CATALOG.read_text(encoding="utf-8")):
        if entry.get("backend", "cuda") != target_backend:
            continue
        if name := matching_wheel_name(entry["url"], env):
            return {**entry, "name": name}
    return None


def resolve_wheel(env: dict) -> dict:
    if env.get("backend") == "rocm":
        raise RuntimeError(_ROCM_SDPA_MSG)
    wheel = bundled_wheel(env)
    if not wheel:
        raise RuntimeError("No matching FA2 wheel for this Python/PyTorch/CUDA/platform / 当前 Python/PyTorch/CUDA/平台组合没有预置轮子")
    return wheel


def current_status(env: dict | None = None) -> dict:
    if env is None:
        env = detect_environment()
    version = package_version("flash-attn")
    backend = env.get("backend", "cuda" if env.get("cuda") else "cpu")
    env_summary = {k: env.get(k) for k in ("python", "torch", "cuda", "hip", "backend", "backend_label")}
    if backend == "rocm":
        return {
            "supported": False, "installed": bool(version), "version": version,
            "env": env_summary, "has_wheel": False, "can_install": False,
            "reason": "rocm_unsupported", "message": _ROCM_SDPA_MSG,
        }
    wheel = bundled_wheel(env)
    supported = bool(backend == "cuda" and env.get("cuda") and env.get("supported_gpu"))
    eligible = supported and bool(wheel)
    reason = None if eligible else ("no_gpu" if backend != "cuda" or not env.get("cuda")
                                    else "gpu_arch_unsupported" if not env.get("supported_gpu")
                                    else "no_matching_wheel")
    return {
        "supported": supported, "installed": bool(version), "version": version,
        "env": env_summary, "has_wheel": bool(wheel), "can_install": eligible, "reason": reason,
    }


def verify_installation() -> dict:
    env = {**os.environ, "ANIMA_ENABLE_FLASH_ATTN": "1", "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1"}
    command = [sys.executable, "-X", "utf8", str(ROOT / "tools/check_flash_attn.py")]
    try:
        process = subprocess.run(command, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        lines = [line for line in process.stdout.splitlines() if line.startswith("FLASH_ATTN_RESULT=")]
        result = json.loads(lines[-1].split("=", 1)[1]) if lines else {
            "ok": False, "message": (process.stderr or process.stdout or f"Process exited {process.returncode}")[-4000:]}
        if process.returncode != 0:
            result["ok"] = False
    except (subprocess.TimeoutExpired, OSError, ValueError) as exc:
        result = {"ok": False, "message": str(exc)}
    return result


def download_wheel(wheel: dict, emit) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    dest = CACHE / wheel["name"]
    dest.with_suffix(".whl.part").unlink(missing_ok=True)
    if dest.exists():
        if verified_wheel(dest, wheel):
            emit(stage="downloaded", message="Using verified cached wheel / 使用已校验的缓存轮子")
            return dest
        dest.unlink()
    return fetch_wheel(wheel, dest, emit, detailed_progress=True)


def _pip(wheel: Path, emit) -> None:
    command = [sys.executable, "-m", "pip", "install", "--no-deps", "--no-input", "--no-index",
               "--disable-pip-version-check", "--no-compile", "--force-reinstall", str(wheel)]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    if result.stdout.strip():
        emit(message=result.stdout[-4000:])
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout)[-4000:])


def install(emit, *, env: dict | None = None) -> None:
    emit(stage="resolving", message="Matching Python, PyTorch, CUDA and platform / 匹配运行环境")
    wheel = resolve_wheel(detect_environment() if env is None else env)
    emit(message=wheel["name"])
    path = download_wheel(wheel, emit)
    emit(stage="installing", message="Installing wheel / 安装轮子")
    _pip(path, emit)
    emit(stage="verifying", message="Verifying installed extension / 验证安装结果")
    result = verify_installation()
    if not result["ok"]:
        raise RuntimeError(result["message"])
    emit(stage="done", message=result["message"])
