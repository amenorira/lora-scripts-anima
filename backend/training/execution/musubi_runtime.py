"""Shared main-venv runtime contract for musubi-tuner Krea 2.

sd-scripts and musubi-tuner deliberately use one CUDA/PyTorch installation.
The root requirements.txt is the single authoritative pin set for both
training cores: launchers install it directly without reading vendor
requirement files and without modifying either upstream repository.
"""
from __future__ import annotations

import importlib
from pathlib import Path
import re
import sys
import warnings
from typing import Any

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from tools.ensure_runtime import package_version


# Only the probe's package selection lives here; shared version constraints come
# from requirements.txt. GPU PyTorch wheels (CUDA / ROCm) are installed separately,
# so their minimum compatibility requirements remain independent of the shared pip
# manifest. bitsandbytes is optional (e.g. unavailable on Windows ROCm) and is
# validated on demand during preflight when an 8-bit optimizer is selected.
_SHARED_RUNTIME_PACKAGES = (
    "accelerate", "av", "diffusers", "einops",
    "huggingface-hub", "opencv-python", "pillow", "prodigy-plus-schedule-free",
    "pytorch_optimizer", "safetensors", "toml", "tqdm", "transformers",
    "tokenizers", "voluptuous", "ftfy", "easydict", "sentencepiece",
)


def runtime_requirements(requirements_path: Path | None = None) -> dict[str, str]:
    """Read the selected PEP 508 constraints from the shared installation manifest."""
    path = requirements_path if requirements_path is not None else Path(__file__).resolve().parents[3] / "requirements.txt"
    selected = {canonicalize_name(name): name for name in _SHARED_RUNTIME_PACKAGES}
    requirements: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.split(" #", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        requirement = Requirement(line)
        name = selected.get(canonicalize_name(requirement.name))
        if name is None or (requirement.marker is not None and not requirement.marker.evaluate()):
            continue
        if requirement.url:
            raise ValueError(f"Runtime dependency must use a version constraint / 运行时依赖须使用版本约束: {name}")
        if name in requirements:
            raise ValueError(f"Duplicate runtime dependency / 运行时依赖重复: {name}")
        requirements[name] = str(requirement.specifier)
    missing = [name for name in _SHARED_RUNTIME_PACKAGES if name not in requirements]
    if missing:
        raise ValueError("Missing runtime dependencies in requirements.txt / 依赖清单缺少运行时依赖: " + ", ".join(missing))
    from tools.runtime_profiles import MIN_SUPPORTED_TORCH, MIN_SUPPORTED_TORCHVISION

    return {**requirements, "torch": f">={MIN_SUPPORTED_TORCH}", "torchvision": f">={MIN_SUPPORTED_TORCHVISION}"}


# Metadata alone can say that a wheel is installed even when a native module
# cannot load (for example av, OpenCV, or torchvision after a partial repair).
# Keep the probe deliberately small and aligned with the imports Krea 2 reaches
# before training; importing every optional musubi feature would make opening
# the Environment page needlessly expensive.
_CRITICAL_RUNTIME_IMPORTS: tuple[tuple[str, str], ...] = (
    ("accelerate", "accelerate"),
    ("av", "av"),
    ("opencv-python", "cv2"),
    ("diffusers", "diffusers"),
    ("einops", "einops"),
    ("ftfy", "ftfy"),
    ("safetensors", "safetensors"),
    ("sentencepiece", "sentencepiece"),
    ("toml", "toml"),
    ("voluptuous", "voluptuous"),
    ("pillow", "PIL"),
)


def installed_versions(packages: dict[str, str]) -> dict[str, str | None]:
    """Return package versions from the interpreter that runs the GUI."""
    return {package_name: package_version(package_name) for package_name in packages}


def version_error(package_name: str, expected: str | None, installed: str) -> str | None:
    """Return an actionable version mismatch message, if any."""

    if not expected:
        return None
    try:
        if Version(installed) in SpecifierSet(expected, prereleases=True):
            return None
    except InvalidVersion:
        pass
    return (
        f"{package_name} must be {expected}, found {installed} / "
        f"{package_name} 版本必须为 {expected}，当前为 {installed}"
    )


def shared_runtime_status(*, verify_imports: bool = True) -> dict[str, Any]:
    """Check the one shared Krea 2 / sd-scripts training environment.

    Verify that the shared environment has a CUDA-enabled Torch build. This
    check can also run on GUI hosts without a visible GPU or compatible driver.

    ``verify_imports=False`` reads only package metadata and the CUDA wheel tag
    for a faster GUI launch and Environment page load. A full import check runs
    after a dependency repair and before Krea 2 work (``krea2_preflight``).
    """

    try:
        packages = runtime_requirements()
    except (OSError, ValueError) as exc:
        return {
            "ok": False,
            "errors": [f"Cannot read shared runtime requirements / 无法读取共享运行时依赖约束: {exc}"],
            "versions": {}, "python": sys.executable, "torch_path": None,
            "torch_cuda": None, "torch_hip": None, "imports_verified": False,
        }
    if not verify_imports:
        from backend.utils.import_cache import invalidate_import_caches

        invalidate_import_caches()
    versions = installed_versions(packages)
    errors: list[str] = []
    for package_name, expected in packages.items():
        installed = versions[package_name]
        if installed is None:
            errors.append(f"{package_name} is not installed / 未安装 {package_name}")
            continue
        mismatch = version_error(package_name, expected, installed)
        if mismatch:
            errors.append(mismatch)

    torch_path = None
    torch_cuda = None
    torch_hip = None
    if verify_imports:
        try:
            import torch

            torch_path = str(getattr(torch, "__file__", ""))
            torch_cuda = getattr(torch.version, "cuda", None)
            torch_hip = getattr(torch.version, "hip", None)
            if not (torch_cuda or torch_hip):
                errors.append(
                    "torch must be a GPU-enabled (CUDA or ROCm) build for Krea 2, but the active interpreter loaded a CPU-only Torch / "
                    "Krea 2 需要支持 GPU（CUDA 或 ROCm）的 torch，当前解释器加载的是仅 CPU 版"
                )
        except Exception as exc:  # pragma: no cover - metadata check above normally catches this
            errors.append(f"failed to import torch / 无法导入 torch: {exc}")

        try:
            import torchvision  # noqa: F401
        except Exception as exc:  # pragma: no cover - platform wheel failure
            errors.append(f"failed to import torchvision / 无法导入 torchvision: {exc}")

        for package_name, module_name in _CRITICAL_RUNTIME_IMPORTS:
            if versions.get(package_name) is None:
                continue
            try:
                importlib.import_module(module_name)
            except Exception as exc:  # pragma: no cover - depends on local wheels
                errors.append(
                    f"failed to import {package_name} ({module_name}) / "
                    f"无法导入 {package_name} ({module_name}): {exc}"
                )

        try:
            # Qwen3-VL's import path probes CUDA availability. On a GUI-only
            # machine with an older/no driver, PyTorch emits this known warning even
            # though a CUDA-capable wheel is installed correctly. The runtime
            # contract deliberately allows that state, so hide only this probe.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r"cudaGetDeviceCount\(\) returned cudaError.*",
                    category=UserWarning,
                    module=r"torch\.cuda",
                )
                from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration  # noqa: F401
        except Exception as exc:
            errors.append(
                "transformers cannot provide Qwen3-VL required by Krea 2 / "
                f"当前 transformers 无法提供 Krea 2 所需的 Qwen3-VL: {exc}"
            )
    else:
        from tools.ensure_runtime import package_file
        from tools.runtime_profiles import parse_torch_wheel_tag

        for package_name in ("torch", "torchvision"):
            ver = versions.get(package_name)
            if not ver:
                continue
            backend, _ = parse_torch_wheel_tag(ver)
            if backend in {"cuda", "rocm"} or (package_name == "torchvision" and backend is None):
                continue
            if package_name == "torch" and backend is None:
                version_file = package_file("torch", "torch/version.py")
                try:
                    content = version_file.read_text(encoding="utf-8", errors="ignore") if version_file else ""
                except OSError:
                    content = ""
                if re.search(r"^(?:cuda|hip)\s*(?::[^=]+)?=\s*['\"][^'\"]+['\"]", content, re.M):
                    continue
            errors.append(
                f"{package_name} must be a CUDA or ROCm wheel for Krea 2, but package metadata has no GPU tag / "
                f"Krea 2 需要 CUDA 或 ROCm 版 {package_name}，但当前包元数据未包含 GPU 标记"
            )

    return {
        "ok": not errors,
        "errors": errors,
        "versions": versions,
        "python": sys.executable,
        "torch_path": torch_path,
        "torch_cuda": torch_cuda,
        "torch_hip": torch_hip,
        "imports_verified": verify_imports,
    }
