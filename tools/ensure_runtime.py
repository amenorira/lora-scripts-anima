#!/usr/bin/env python
"""Synchronize and bootstrap project venvs with the managed PyTorch GPU baseline."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen
import zipfile

from tools.runtime_profiles import (
    CUDA130_PROFILE,
    ENV_SKIP_PREPARE_ONNXRUNTIME,
    MIN_SUPPORTED_TORCH,
    ONNX_CONFLICT_PACKAGES,
    ROCM_LINUX_ACCEPTED_ORT_PACKAGES,
    ROCM_LINUX_PROFILE,
    ROCM_WIN_PROFILE,
    RuntimeProfile,
    check_venv_hardware_mismatch,
    describe_torch_backend,
    detect_host_gpus,
    detect_installed_backend,
    is_venv_python,
    read_venv_profile_marker,
    resolve_profile_backend_packages,
    resolve_requested_backend,
    select_profile,
    torch_version_matches_profile,
    venv_root_for_python,
    write_venv_profile_marker,
)


from tools.network_mirror import ENV_PIP_KEEP_SESSION_TMP, PYPI_OFFICIAL, build_isolated_pip_env
from tools.pip_runner import (
    build_uv_pip_command,
    cleanup_install_caches,
    format_duration,
    run_pip_install,
    style_console,
    terminal_symbols,
    uv_executable,
)
from tools.startup_fastpath import invalidate_fast_env_cache


ROOT = Path(__file__).resolve().parents[1]
ROCM_WHEEL_CACHE = ROOT / "cache" / "rocm_wheels"

TORCH = CUDA130_PROFILE.torch
TORCHVISION = CUDA130_PROFILE.torchvision
PYTORCH_INDEX = CUDA130_PROFILE.pytorch_index or "https://download.pytorch.org/whl/cu130"
XFORMERS = CUDA130_PROFILE.xformers or "0.0.35"
MIN_SKIP_SYNC_TORCH = MIN_SUPPORTED_TORCH

_ROCM_LINUX_ONNX_PACKAGES = ROCM_LINUX_ACCEPTED_ORT_PACKAGES
_ONNX_PACKAGE_NAMES = frozenset(ONNX_CONFLICT_PACKAGES)
_SETUPTOOLS_SPEC = "setuptools>=68,<82"


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def package_file(name: str, relative: str) -> Path | None:
    try:
        path = Path(importlib.metadata.distribution(name).locate_file(relative))
        return path if path.exists() else None
    except importlib.metadata.PackageNotFoundError:
        return None


def _parse_version_tuple(version_str: str) -> tuple[int, ...]:
    base = version_str.split("+", 1)[0].strip()
    parts: list[int] = []
    for token in base.split("."):
        match = re.match(r"^(\d+)", token)
        if not match:
            break
        parts.append(int(match.group(1)))
    return tuple(parts)


def _version_at_least(installed: str, minimum: str) -> bool:
    try:
        from packaging.version import InvalidVersion, Version

        base = installed.split("+", 1)[0]
        return Version(base) >= Version(minimum)
    except ImportError:
        inst_t = _parse_version_tuple(installed)
        min_t = _parse_version_tuple(minimum)
        return bool(inst_t) and inst_t >= min_t
    except Exception:
        return False


def _package_satisfies(spec: str) -> bool:
    """Return True if the installed package matches a PEP 508 requirement spec."""
    try:
        from packaging.requirements import Requirement

        req = Requirement(spec)
        installed = package_version(req.name)
        if not installed:
            return False
        if not req.specifier:
            return True
        return req.specifier.contains(installed, prereleases=True)
    except ImportError:
        if "==" in spec:
            name, expected = spec.split("==", 1)
            return package_version(name.strip()) == expected.strip()
        name = re.split(r"[<>=!~\[\s;]", spec, maxsplit=1)[0].strip()
        return package_version(name) is not None
    except Exception:
        return False


def _spec_package_name(spec: str) -> str:
    return re.split(r"[<>=!~\[\s;]", spec, maxsplit=1)[0].strip().lower().replace("_", "-")


def run(
    command: list[str],
    *,
    input_text: str | None = None,
    check: bool = True,
    timeout: float | None = None,
    env: dict[str, str] | None = None,
) -> int:
    run_env = os.environ.copy() if env is None else dict(env)
    run_env["PYTHONUTF8"] = "1"
    run_env["PYTHONIOENCODING"] = "utf-8"
    try:
        result = subprocess.run(
            command,
            input=input_text,
            text=input_text is not None,
            encoding="utf-8" if input_text is not None else None,
            env=run_env,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"command timed out after {timeout}s / 命令超时: {exc}")
    if check and result.returncode != 0:
        raise RuntimeError(f"command failed with exit code {result.returncode} / 命令执行失败")
    return result.returncode


def _env_bool(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _uv_executable() -> str | None:
    return uv_executable()


def _build_uv_pip_command(
    uv_bin: str,
    arguments: tuple[str, ...],
    *,
    index_url: str | None = None,
    extra_index_url: str | None = None,
) -> list[str] | None:
    return build_uv_pip_command(
        uv_bin,
        arguments,
        python_executable=sys.executable,
        index_url=index_url,
        extra_index_url=extra_index_url,
    )


def _is_valid_archive(path: Path, *, expected_name: str | None = None) -> bool:
    """Verify a cached .whl (zip) or .tar.gz archive is structurally intact."""
    try:
        if not path.is_file() or path.stat().st_size <= 0:
            return False
        name = (expected_name or path.name).lower()
        if name.endswith(".part"):
            name = name[:-5]
        if name.endswith((".whl", ".zip")):
            with zipfile.ZipFile(path, "r") as zf:
                return zf.testzip() is None
        if name.endswith((".tar.gz", ".tgz")):
            with tarfile.open(path, "r:gz") as tf:
                tf.getmembers()
            return True
        return True
    except (OSError, zipfile.BadZipFile, tarfile.TarError, EOFError):
        return False


def _download_rocm_artifact(url: str, dest: Path, *, max_attempts: int = 3) -> Path:
    """Download a large Windows ROCm wheel/tarball to local cache with resume support."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    filename = dest.name
    # Prefer the project's multi-part resumable downloader when requests is already available.
    cleanup_temp = None
    try:
        from backend.utils.downloader import cleanup_temp, download_file

        download_file([url], dest, label=filename)
        if _is_valid_archive(dest):
            return dest
        if dest.is_file():
            dest.unlink(missing_ok=True)
    except ImportError:
        pass
    except Exception as exc:
        print(
            f"[Runtime][Notice] Resumable downloader failed for {filename} ({exc}); retrying with urllib. / "
            f"{filename} 分块下载失败，改用内置下载重试。",
            file=sys.stderr,
            flush=True,
        )
    if cleanup_temp is not None:
        try:
            cleanup_temp(dest)
        except Exception:
            pass

    part = dest.with_name(dest.name + ".part")
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            existing = part.stat().st_size if part.is_file() else 0
            headers = {"User-Agent": "lora-scripts-anima-runtime/1.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = Request(url, headers=headers)
            with urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if status == 206 and existing > 0:
                    mode = "ab"
                    downloaded = existing
                else:
                    mode = "wb"
                    downloaded = 0
                content_length = resp.headers.get("Content-Length")
                total = (downloaded + int(content_length)) if (content_length and content_length.isdigit()) else None
                last_report = time.monotonic()
                with part.open(mode) as fh:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if now - last_report >= 2.0:
                            mb = downloaded / (1024 * 1024)
                            if total:
                                total_mb = total / (1024 * 1024)
                                pct = 100.0 * downloaded / total
                                print(
                                    f"[Runtime] Downloading {filename}: {mb:.1f} / {total_mb:.1f} MiB ({pct:.1f}%)",
                                    flush=True,
                                )
                            else:
                                print(f"[Runtime] Downloading {filename}: {mb:.1f} MiB", flush=True)
                            last_report = now
            if total is not None and downloaded != total:
                if downloaded > total and part.is_file():
                    part.unlink(missing_ok=True)
                raise OSError(f"Incomplete download for {filename}: expected {total} bytes, got {downloaded}")
            if not part.is_file() or part.stat().st_size <= 0:
                raise OSError(f"Empty download for {filename}")
            if not _is_valid_archive(part, expected_name=filename):
                part.unlink(missing_ok=True)
                raise OSError(f"Corrupted archive downloaded for {filename}")
            os.replace(part, dest)
            return dest
        except (HTTPError, URLError, OSError, TimeoutError) as exc:
            last_exc = exc
            if isinstance(exc, HTTPError) and exc.code == 416 and part.is_file():
                part.unlink(missing_ok=True)
            if attempt < max_attempts:
                time.sleep(min(2 * attempt, 5))
    raise RuntimeError(f"Failed to download {url}: {last_exc}")


def _maybe_cache_wheel_url(arg: str, *, cache_dir: Path | None = None) -> str:
    """Resolve remote repo.radeon.com wheel/sdist URLs into locally cached files."""
    if not (arg.startswith("https://repo.radeon.com/") or arg.startswith("http://repo.radeon.com/")):
        return arg
    if _env_bool("ANIMA_ROCM_DIRECT_PIP_URL"):
        return arg
    filename = unquote(urlsplit(arg).path.rsplit("/", 1)[-1])
    if not filename:
        return arg
    directory = cache_dir if cache_dir is not None else ROCM_WHEEL_CACHE
    dest = directory / filename
    try:
        if dest.is_file():
            if _is_valid_archive(dest):
                print(f"[Runtime] Using cached ROCm package: {filename} / 使用已缓存的 ROCm 包：{filename}", flush=True)
                return str(dest)
            print(
                f"[Runtime][WARN] Removing corrupted cached ROCm package {filename}; re-downloading... / "
                f"检测到损坏的 ROCm 缓存包 {filename}，已删除并重新下载……",
                file=sys.stderr,
                flush=True,
            )
            dest.unlink(missing_ok=True)
        print(f"[Runtime] Downloading {filename} to local cache... / 正在下载 {filename} 到本地缓存……", flush=True)
        return str(_download_rocm_artifact(arg, dest))
    except Exception as exc:
        print(
            f"[Runtime][Notice] Local cache download failed for {filename} ({exc}); letting pip download directly. / "
            f"{filename} 本地缓存下载失败，回退为 pip 直接下载。",
            file=sys.stderr,
            flush=True,
        )
        return arg


def pip(
    *arguments: str,
    check: bool = True,
    pytorch_required: tuple[tuple[str, str], ...] = (),
    interactive: bool | None = None,
) -> int:
    is_install = bool(arguments and arguments[0] == "install")
    resolved_args = tuple(
        _maybe_cache_wheel_url(arg) if is_install else arg
        for arg in arguments
    )
    try:
        if is_install:
            effective_interactive = _env_bool("ANIMA_INTERACTIVE_INSTALL") if interactive is None else bool(interactive)
            rc = run_pip_install(
                resolved_args,
                python_executable=sys.executable,
                pytorch_required=pytorch_required,
                use_uv=True,
                interactive=effective_interactive,
            )
            if check and rc != 0:
                raise RuntimeError(f"command failed with exit code {rc} / 命令执行失败")
            return rc

        isolated_env = build_isolated_pip_env(isolate_temp=False)
        uv_bin = _uv_executable()
        if uv_bin:
            uv_cmd = _build_uv_pip_command(uv_bin, resolved_args)
            if uv_cmd is not None:
                rc = run(uv_cmd, check=False, env=isolated_env)
                if rc == 0:
                    return 0
                print(
                    "[Runtime][Notice] uv pip failed; falling back to pip. / uv pip 执行失败，已回退到 pip。",
                    file=sys.stderr,
                    flush=True,
                )
        return run([sys.executable, "-m", "pip", *resolved_args], check=check, env=isolated_env)
    finally:
        invalidate_fast_env_cache(ROOT)


def _probe_cuda_torch() -> tuple[str | None, str | None]:
    """Import torch to verify the installed CUDA build is loadable."""
    try:
        import torch
        return getattr(torch, "__version__", None), getattr(torch.version, "cuda", None)
    except Exception:
        return None, None


def _probe_hip_version() -> str | None:
    try:
        import torch
        return getattr(torch.version, "hip", None)
    except Exception:
        return None


def _probe_gpu_torch() -> tuple[str | None, str | None, str | None]:
    """Import torch and return (torch_version, backend, backend_version)."""
    torch_version, cuda_version = _probe_cuda_torch()
    if not torch_version:
        return None, None, None
    hip_version = None if cuda_version else _probe_hip_version()
    backend, cuda_ver, hip_ver, _ = describe_torch_backend(
        torch_version,
        cuda_version=cuda_version,
        hip_version=hip_version,
        default_backend="",
    )
    return torch_version, backend, (cuda_ver if backend == "cuda" else hip_ver if backend == "rocm" else None)


def has_compatible_cuda_torch(min_version: str = MIN_SKIP_SYNC_TORCH) -> tuple[bool, str | None, str | None]:
    """Return (ok, torch_version, cuda_version) when CUDA PyTorch >= min_version is working."""
    torch_version, cuda_version = _probe_cuda_torch()
    if not torch_version or not cuda_version:
        return False, torch_version, cuda_version
    if not _version_at_least(torch_version, min_version):
        return False, torch_version, cuda_version
    return True, torch_version, cuda_version


def has_compatible_gpu_torch(
    min_version: str = MIN_SKIP_SYNC_TORCH,
) -> tuple[bool, str | None, str | None, str | None]:
    """Return (ok, torch_version, backend, backend_version) when CUDA or ROCm PyTorch >= min_version works."""
    torch_version, backend, backend_version = _probe_gpu_torch()
    if not torch_version or backend not in {"cuda", "rocm"}:
        return False, torch_version, backend, backend_version
    if not _version_at_least(torch_version, min_version):
        return False, torch_version, backend, backend_version
    return True, torch_version, backend, backend_version


def xformers_cuda_build() -> int | None:
    try:
        distribution = importlib.metadata.distribution("xformers")
        path = Path(distribution.locate_file("xformers/cpp_lib.json"))
        data = json.loads(path.read_text(encoding="utf-8"))
        return int(data["version"]["cuda"])
    except (ImportError, KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return None


def install_profile_core(profile: RuntimeProfile) -> None:
    """Install PyTorch (and Windows ROCm SDK if applicable) for the target runtime profile."""
    if profile.profile_id == ROCM_WIN_PROFILE.profile_id:
        print(
            f"  {style_console(terminal_symbols()['info'], 'cyan')} "
            f"Installing {profile.display_name} SDK packages / 正在安装 {profile.display_name} SDK 组件...",
            flush=True,
        )
        pip("install", "--no-cache-dir", *profile.rocm_sdk_urls)
        print(
            f"  {style_console(terminal_symbols()['info'], 'cyan')} "
            f"Installing {profile.display_name} PyTorch wheels / 正在安装 {profile.display_name} PyTorch 轮子...",
            flush=True,
        )
        pip("install", "--no-cache-dir", *profile.torch_urls)
        if not _env_bool(ENV_PIP_KEEP_SESSION_TMP):
            cleanup_install_caches(include_rocm_wheels=True)
        return

    if profile.profile_id == ROCM_LINUX_PROFILE.profile_id:
        pip(
            "install",
            "--upgrade",
            f"torch=={profile.torch}",
            f"torchvision=={profile.torchvision}",
            "--index-url",
            profile.pytorch_index or "https://download.pytorch.org/whl/rocm7.2",
            "--extra-index-url",
            PYPI_OFFICIAL,
            pytorch_required=(("torch", profile.torch), ("torchvision", profile.torchvision)),
        )
        return

    pip(
        "install",
        "--upgrade",
        f"torch=={profile.torch}",
        f"torchvision=={profile.torchvision}",
        "--extra-index-url",
        profile.pytorch_index or PYTORCH_INDEX,
        pytorch_required=(("torch", profile.torch), ("torchvision", profile.torchvision)),
    )


def _uninstall_conflicting_onnxruntime(keep_package: str | None = None) -> None:
    for package in ONNX_CONFLICT_PACKAGES:
        if keep_package and package == keep_package:
            continue
        if package_version(package):
            pip("uninstall", "-y", package, check=False)


def _resolve_effective_profile(
    requested: str,
    installed_backend: str | None,
    host_info: dict,
) -> RuntimeProfile:
    effective_backend = (
        requested
        if requested != "auto"
        else (installed_backend if installed_backend in {"cuda", "rocm"} else "auto")
    )
    return select_profile(requested_backend=effective_backend, host_gpus=host_info)


def _is_backend_package_satisfied(profile: RuntimeProfile, spec: str) -> bool:
    pkg_name = _spec_package_name(spec)
    if pkg_name in _ONNX_PACKAGE_NAMES and profile.profile_id == ROCM_LINUX_PROFILE.profile_id and "==" not in spec:
        return any(package_version(candidate) for candidate in _ROCM_LINUX_ONNX_PACKAGES)
    return _package_satisfies(spec)


def _bitsandbytes_cuda130_missing() -> bool:
    bnb_suffix = ".dll" if sys.platform == "win32" else ".so"
    return bool(package_version("bitsandbytes")) and not package_file(
        "bitsandbytes", f"bitsandbytes/libbitsandbytes_cuda130{bnb_suffix}"
    )


def _xformers_needs_cuda130_sync(profile: RuntimeProfile, *, core_changed: bool = False) -> bool:
    xformers_ver = profile.xformers or XFORMERS
    installed = package_version("xformers")
    return bool(installed) and (
        core_changed or installed != xformers_ver or xformers_cuda_build() != 1300
    )


def is_runtime_baseline_healthy(*, host_info: dict | None = None) -> bool:
    """Return True if the active venv matches the auto-managed GPU runtime baseline (zero torch import)."""
    if _env_bool("ANIMA_USE_SYSTEM_PYTHON") or not is_venv_python():
        return False
    venv_root = venv_root_for_python(sys.executable)
    installed_torch = package_version("torch")
    installed_tv = package_version("torchvision")
    installed_backend = detect_installed_backend(
        venv_root=venv_root,
        installed_torch_version=installed_torch,
    )
    host = host_info if host_info is not None else detect_host_gpus()
    if check_venv_hardware_mismatch(
        installed_backend=installed_backend,
        host_info=host,
        requested_backend="auto",
        venv_path=venv_root,
        python_executable=sys.executable,
        platform_name=sys.platform,
    )["mismatch"]:
        return False

    profile = _resolve_effective_profile("auto", installed_backend, host)
    marker = read_venv_profile_marker(venv_root)
    if not marker or marker.get("profile_id") != profile.profile_id or marker.get("backend") != profile.backend:
        return False
    if not torch_version_matches_profile(installed_torch, installed_tv, profile):
        return False
    for spec in resolve_profile_backend_packages(profile, skip_onnxruntime=False, env_version=""):
        if not _is_backend_package_satisfied(profile, spec):
            return False
    if profile.backend == "cuda":
        if _bitsandbytes_cuda130_missing() or _xformers_needs_cuda130_sync(profile):
            return False
    return True


def sync_backend_packages(
    profile: RuntimeProfile,
    *,
    strict: bool = False,
    skip_onnxruntime: bool = False,
) -> list[str]:
    """Ensure backend-specific packages defined by the target RuntimeProfile are installed."""
    warnings: list[str] = []
    pending = [
        spec for spec in resolve_profile_backend_packages(profile, skip_onnxruntime=skip_onnxruntime)
        if not _is_backend_package_satisfied(profile, spec)
    ]
    total = len(pending)
    for idx, spec in enumerate(pending, start=1):
        pkg_name = _spec_package_name(spec)
        if pkg_name in _ONNX_PACKAGE_NAMES:
            _uninstall_conflicting_onnxruntime(keep_package=pkg_name)

        prefix = style_console(f"[{idx}/{total}]", "muted") if total > 1 else style_console(terminal_symbols()["info"], "cyan")
        print(f"  {prefix} {spec}", flush=True)
        if pkg_name in {"bitsandbytes", "nvidia-ml-py"}:
            rc = pip("install", "--no-deps", spec, check=strict)
        else:
            rc = pip("install", "--upgrade-strategy", "only-if-needed", spec, check=strict)
        if rc != 0:
            warnings.append(f"{spec} install failed / {spec} 安装失败")
    return warnings


def sync_optional_packages(
    *,
    core_changed: bool,
    profile: RuntimeProfile | None = None,
    skip_onnxruntime: bool = False,
) -> list[str]:
    active_profile = profile or CUDA130_PROFILE
    warnings = sync_backend_packages(active_profile, strict=False, skip_onnxruntime=skip_onnxruntime)
    if active_profile.backend != "cuda":
        return warnings

    bnb_spec = next(
        (spec for spec in active_profile.backend_packages if _spec_package_name(spec) == "bitsandbytes"),
        "bitsandbytes",
    )
    if _bitsandbytes_cuda130_missing():
        if pip(
            "install", "--upgrade", "--force-reinstall", "--no-deps", bnb_spec, check=False
        ) != 0:
            warnings.append("bitsandbytes CUDA 13 upgrade failed / bitsandbytes CUDA 13 升级失败")

    xformers_ver = active_profile.xformers or XFORMERS
    if _xformers_needs_cuda130_sync(active_profile, core_changed=core_changed):
        if pip(
            "install",
            "--upgrade",
            "--force-reinstall",
            "--no-deps",
            f"xformers=={xformers_ver}",
            "--index-url",
            active_profile.pytorch_index or PYTORCH_INDEX,
            check=False,
            pytorch_required=(("xformers", xformers_ver),),
        ) != 0:
            pip("uninstall", "-y", "xformers", check=False)
            warnings.append("xformers upgrade failed; removed the incompatible old wheel / xformers 升级失败，已移除不兼容的旧包")

    return warnings


def baseline_triton_spec() -> str:
    return CUDA130_PROFILE.triton_version_spec(sys.platform) or ""


def sync_triton(profile: RuntimeProfile | None = None) -> None:
    """Try to install the optional Triton baseline on CUDA environments."""
    if profile is not None and profile.backend != "cuda":
        return
    if sys.platform not in ("win32", "linux"):
        return
    expected_triton = "triton-windows" if sys.platform == "win32" else "triton"
    triton_version = package_version(expected_triton)
    triton_spec = baseline_triton_spec()
    from packaging.specifiers import SpecifierSet

    if not triton_version or triton_version not in SpecifierSet(triton_spec):
        tag = style_console("[opt]", "muted")
        print(f"  {tag} {expected_triton}{triton_spec}", flush=True)
        pip("install", "--upgrade", "--only-binary=:all:", "--no-deps", f"{expected_triton}{triton_spec}")


def _record_profile_marker(venv_root: Path | None, profile: RuntimeProfile) -> None:
    if venv_root is None:
        return
    try:
        write_venv_profile_marker(
            venv_root,
            profile,
            torch_version=package_version("torch") or profile.torch,
        )
    except OSError:
        pass


def _run_bootstrap(
    requested_backend: str,
    venv_root: Path | None,
    *,
    skip_onnxruntime: bool = False,
) -> int:
    host_info = detect_host_gpus()
    profile = select_profile(requested_backend=requested_backend, host_gpus=host_info)
    syms = terminal_symbols()

    print("", flush=True)
    print(
        f"{style_console('[2/4]', 'cyan', bold=True)} PyTorch Runtime / 安装 PyTorch 运行时  "
        f"{style_console(profile.display_name, 'dim')}",
        flush=True,
    )
    t_core = time.monotonic()
    try:
        pip("install", _SETUPTOOLS_SPEC)
        install_profile_core(profile)
    except RuntimeError as exc:
        print(f"  {style_console(syms['err'], 'red')} {exc}", file=sys.stderr, flush=True)
        return 1
    print(
        f"  {style_console(syms['ok'], 'green')} PyTorch {profile.torch} ready  "
        f"{style_console('(' + format_duration(time.monotonic() - t_core) + ')', 'dim')}",
        flush=True,
    )

    print("", flush=True)
    print(
        f"{style_console('[3/4]', 'cyan', bold=True)} Backend Acceleration / 安装后端加速组件",
        flush=True,
    )
    t_backend = time.monotonic()
    try:
        sync_backend_packages(profile, strict=True, skip_onnxruntime=skip_onnxruntime)
    except RuntimeError as exc:
        print(f"  {style_console(syms['err'], 'red')} {exc}", file=sys.stderr, flush=True)
        return 1

    if profile.backend == "cuda":
        try:
            sync_triton()
        except Exception:
            print(
                f"  {style_console(syms['warn'], 'yellow')} Triton installation failed; continuing (retry from Environment). / "
                "Triton 安装失败，已继续启动（可在环境管理页重试）。",
                file=sys.stderr,
                flush=True,
            )

    print(
        f"  {style_console(syms['ok'], 'green')} Backend components ready  "
        f"{style_console('(' + format_duration(time.monotonic() - t_backend) + ')', 'dim')}",
        flush=True,
    )
    _record_profile_marker(venv_root, profile)
    invalidate_fast_env_cache(ROOT)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synchronize PyTorch GPU runtime baseline")
    parser.add_argument(
        "--backend",
        choices=("auto", "cuda", "rocm"),
        default=None,
        help="Target GPU backend (default: auto or ANIMA_GPU_BACKEND)",
    )
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Initial venv installation mode: install setuptools, PyTorch/ROCm SDK, and backend packages",
    )
    parser.add_argument(
        "--skip-runtime-sync",
        action="store_true",
        help="Keep preinstalled working CUDA or ROCm PyTorch >= 2.9.1 instead of overwriting",
    )
    parser.add_argument(
        "--skip-prepare-onnxruntime",
        action="store_true",
        help="Skip ONNX Runtime installation/synchronization",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Prompt to re-probe mirrors and retry when package installation fails",
    )
    args, _ = parser.parse_known_args(argv)
    if args.interactive:
        os.environ["ANIMA_INTERACTIVE_INSTALL"] = "1"

    try:
        requested = resolve_requested_backend(args.backend)
    except ValueError as exc:
        print(f"[Runtime][ERROR] {exc}", file=sys.stderr)
        return 2

    skip_onnxruntime = args.skip_prepare_onnxruntime or _env_bool(ENV_SKIP_PREPARE_ONNXRUNTIME)
    use_system_python = _env_bool("ANIMA_USE_SYSTEM_PYTHON")
    in_venv = (not use_system_python) and is_venv_python()
    venv_root = venv_root_for_python(sys.executable) if in_venv else None
    if args.bootstrap:
        return _run_bootstrap(requested, venv_root, skip_onnxruntime=skip_onnxruntime)

    installed_torch = package_version("torch")
    if in_venv:
        installed_backend = detect_installed_backend(venv_root=venv_root, installed_torch_version=installed_torch)
    else:
        installed_backend = detect_installed_backend(installed_torch_version=installed_torch) if installed_torch else None
    host_info = detect_host_gpus()
    mismatch = check_venv_hardware_mismatch(
        installed_backend=installed_backend,
        host_info=host_info,
        requested_backend=requested,
        venv_path=venv_root,
        python_executable=sys.executable,
        platform_name=sys.platform,
    )
    if mismatch["mismatch"]:
        print("=" * 68, file=sys.stderr)
        print("[Runtime][ERROR] Python Environment Backend Mismatch / Python 环境后端不匹配", file=sys.stderr)
        print(mismatch["message_zh"], file=sys.stderr)
        print(mismatch["message_en"], file=sys.stderr)
        print("=" * 68, file=sys.stderr)
        return 2

    skip_sync = args.skip_runtime_sync or _env_bool("ANIMA_SKIP_RUNTIME_SYNC")
    if skip_sync:
        ok, probed_torch, gpu_backend, gpu_backend_ver = has_compatible_gpu_torch()
        if ok:
            label = "ROCm" if gpu_backend == "rocm" else "CUDA"
            ver_part = f" {gpu_backend_ver}" if gpu_backend_ver else ""
            print(
                f"[Runtime] Keeping existing {label} PyTorch {probed_torch} ({label}{ver_part}); "
                "skipping runtime sync. / "
                f"已保留现有 {label} PyTorch {probed_torch}（{label}{ver_part}），跳过运行时覆盖。",
                flush=True,
            )
            return 0

    profile = _resolve_effective_profile(requested, installed_backend, host_info)

    torch_version = package_version("torch")
    torchvision_version = package_version("torchvision")
    core_changed = not torch_version_matches_profile(torch_version, torchvision_version, profile)

    if core_changed:
        print(
            f"[Runtime] Upgrading {torch_version or 'missing'} to {profile.torch} ({profile.display_name}) / "
            f"正在升级到 PyTorch {profile.torch}（{profile.display_name}）",
            flush=True,
        )
        try:
            install_profile_core(profile)
        except RuntimeError as exc:
            print(f"[Runtime][ERROR] {exc}", file=sys.stderr)
            return 1

    if profile.backend == "cuda":
        try:
            sync_triton()
        except Exception:
            print(
                "[Runtime][WARN] Triton installation failed; startup will continue. "
                "Retry from Environment Management / Triton 安装失败，继续启动，可在环境管理页重试。",
                file=sys.stderr,
            )

    warnings = sync_optional_packages(
        core_changed=core_changed,
        profile=profile,
        skip_onnxruntime=skip_onnxruntime,
    )
    for warning in warnings:
        print(f"[Runtime][WARN] {warning}", file=sys.stderr)

    _record_profile_marker(venv_root, profile)
    if warnings:
        invalidate_fast_env_cache(ROOT)
    if core_changed:
        print(
            f"[Runtime] {profile.display_name} runtime upgrade complete. / "
            f"{profile.display_name} 运行时升级完成。"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
