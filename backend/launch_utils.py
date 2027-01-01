"""主 venv 的环境准备与 pip 依赖管理。

约定：
- 子进程输出统一走 decode_subprocess_output（Windows 本机编码兜底）
- 依赖检测用 packaging.Requirement 解析 + importlib.metadata 查版本，
  结果缓存进 _PKG_VERSION_CACHE；任何 pip 变更后由 run_pip 失效缓存
- prepare_environment 是 gui.py 启动时唯一的编排入口
"""
from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

from backend.log import log
from tools.startup_fastpath import (
    invalidate_fast_env_cache,
    is_fast_env_eligible,
    read_cached_git_version,
    read_fast_app_version,
    read_package_version,
    reconcile_git_version,
    record_fast_env_valid,
    record_git_version_cache,
)

python_bin = sys.executable


def _existing_ancestor(path: Path) -> Path:
    current = path
    while not current.exists() and current.parent != current:
        current = current.parent
    return current


def decode_subprocess_output(output: bytes | str | None) -> str:
    """子进程输出兜底解码：先 UTF-8，失败回退本机编码（Windows 工具常输出 GBK）。"""
    if output is None:
        return ""
    if isinstance(output, str):
        return output
    try:
        return output.decode("utf-8")
    except UnicodeDecodeError:
        import locale

        get_encoding = getattr(locale, "getencoding", None)
        encoding = get_encoding() if get_encoding is not None else locale.getpreferredencoding(False)
        return output.decode(encoding, errors="replace")


def run_capture_text(command, **kwargs) -> subprocess.CompletedProcess:
    """以二进制管道跑命令，再把 stdout/stderr 兜底解码成文本返回。"""
    if any(key in kwargs for key in ("capture_output", "stdout", "stderr", "text", "encoding", "errors")):
        raise TypeError("run_capture_text manages subprocess output arguments")
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs)
    return subprocess.CompletedProcess(
        result.args,
        result.returncode,
        decode_subprocess_output(result.stdout),
        decode_subprocess_output(result.stderr),
    )


def base_dir_path() -> Path:
    return Path(__file__).parents[1].absolute()


_GIT_TAG_CACHE: dict[str, str] = {}


def git_tag(path: str) -> str:
    """返回 git 描述（tag 或短 commit），失败为 <none>；按路径缓存避免重复起 git 进程。"""
    if path in _GIT_TAG_CACHE:
        return _GIT_TAG_CACHE[path]
    try:
        tag = subprocess.check_output(
            ["git", "-C", path, "describe", "--tags"],
            stderr=subprocess.DEVNULL,
        )
        result = decode_subprocess_output(tag).strip()
    except Exception:
        try:
            commit = decode_subprocess_output(
                subprocess.check_output(["git", "-C", path, "rev-parse", "--short", "HEAD"])
            ).strip()
            result = f"commit {commit}"
        except Exception:
            result = "<none>"
    _GIT_TAG_CACHE[path] = result
    return result


def app_version(path: str | Path, *, allow_subprocess: bool = True) -> str:
    """保留 Git 构建描述（优先命中无子进程缓存）；ZIP 安装或 Git 不可用时读取发行 VERSION。"""
    root = Path(path)
    # 避免 ZIP 解压在其他 Git 仓库内时误读父仓库的版本。
    if (root / ".git").exists():
        cached = _GIT_TAG_CACHE.get(str(root))
        if cached and cached != "<none>":
            return reconcile_git_version(root, cached)
        fast_cached = read_cached_git_version(root)
        if fast_cached:
            _GIT_TAG_CACHE[str(root)] = fast_cached
            return fast_cached
        if not allow_subprocess:
            return read_fast_app_version(root)
        version = reconcile_git_version(root, git_tag(str(root)))
        if version and version != "dev":
            _GIT_TAG_CACHE[str(root)] = version
            record_git_version_cache(root, version)
            return version
    try:
        version = (root / "VERSION").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        version = ""
    return f"v{version}" if version else "dev"


def check_dirs(dirs: list) -> None:
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def _command_error(errdesc: str | None, command, returncode: int,
                   stdout: str = "", stderr: str = "") -> str:
    parts = [f"{errdesc or 'Error running command'}.",
             f"Command: {command}",
             f"Error code: {returncode}"]
    if stdout or stderr:
        parts.append(f"stdout: {stdout.strip() or '<empty>'}")
        parts.append(f"stderr: {stderr.strip() or '<empty>'}")
    return "\n".join(parts)


def run(command,
        desc: str | None = None,
        errdesc: str | None = None,
        custom_env: list | None = None,
        live: bool | None = True,
        shell: bool | None = None):
    """跑命令。live=True 直连控制台（返回 ""），否则捕获输出并返回解码后的 stdout。

    一律默认 shell=False，规避命令注入。
    """
    if shell is None:
        shell = False
    if live:
        # Native installers write directly to the terminal, outside Rich's console.
        from backend.startup_output import finish_step
        finish_step()
    if desc is not None:
        print(desc)

    env = os.environ if custom_env is None else custom_env
    if live:
        result = subprocess.run(command, shell=shell, env=env)
        if result.returncode != 0:
            raise RuntimeError(_command_error(errdesc, command, result.returncode))
        return ""

    result = run_capture_text(command, shell=shell, env=env)
    if result.returncode != 0:
        raise RuntimeError(_command_error(errdesc, command, result.returncode,
                                          result.stdout, result.stderr))
    return result.stdout


# ── 已安装包版本查询（快照缓存 + 逐包回退） ─────────────────

_PKG_VERSION_CACHE: dict[str, str] | None = None


def _snapshot_pkg_versions() -> dict[str, str]:
    """全量扫描已安装包，构建 name → version 映射（连字符/下划线双写）。

    扫描失败返回空 dict，调用方回退到逐包查询。
    """
    from importlib import metadata as importlib_metadata

    versions: dict[str, str] = {}
    try:
        for dist in importlib_metadata.distributions():
            name = (dist.metadata.get("Name") or "").strip()
            if not name:
                continue
            version = dist.metadata.get("Version") or ""
            versions[name.lower()] = version
            versions[name.lower().replace("-", "_")] = version
    except Exception:
        return {}
    return versions


def _installed_version(pkg_name: str, cache: dict[str, str]) -> str | None:
    lowered = pkg_name.lower()
    for key in (lowered, lowered.replace("_", "-"), lowered.replace("-", "_")):
        if cache.get(key):
            return cache[key]
    # 缓存未命中（快照漏报或缓存被禁用）：逐包查 metadata
    from importlib import metadata as importlib_metadata

    for candidate in (pkg_name, lowered, lowered.replace("_", "-")):
        try:
            return importlib_metadata.distribution(candidate).metadata["Version"]
        except importlib_metadata.PackageNotFoundError:
            continue
    return None


def is_installed(requirement: str, friendly: str = None) -> bool:
    """检查 requirement 字符串（如 'diffusers[torch]==0.10.2'）是否已安装且满足版本约束。

    friendly 传入时按空格拆分优先使用（兼容旧调用）。
    """
    from packaging.requirements import Requirement

    global _PKG_VERSION_CACHE
    if _PKG_VERSION_CACHE is None:
        _PKG_VERSION_CACHE = _snapshot_pkg_versions()

    if friendly:
        specs = friendly.split()
    else:
        try:
            Requirement(requirement)
            specs = [requirement]
        except Exception:
            specs = [token for token in requirement.split()
                     if not token.startswith("-") and not token.startswith("=")]
    for spec in specs:
        # 从 URL 安装的包只取最后的包名部分
        candidate = spec.rsplit("/", 1)[-1]
        try:
            req = Requirement(candidate)
        except Exception:
            # 非 PEP 508 写法（裸 URL 等）：退化为纯包名，不做版本判断
            req = Requirement(re.split(r"[<>=!~\[]", candidate)[0].strip())
        if req.marker and not req.marker.evaluate():
            continue
        version = _installed_version(req.name, _PKG_VERSION_CACHE)
        if version is None:
            log.warning(f"Package version not found: {req.name} / 未找到包版本")
            return False
        if req.specifier and not req.specifier.contains(version, prereleases=True):
            log.info(f"Package wrong version: {req.name} {version} required {req.specifier} / 包版本不符")
            return False
    return True


# ── pip 变更 ─────────────────────────────────────────────

def run_pip(command: str, desc=None, live: bool = False):
    """通过当前解释器跑 pip（隔离宿主机配置并支持自动切源重试）；结束后失效版本与启动快路径缓存。"""
    import shlex

    from tools.network_mirror import build_isolated_pip_env
    from tools.pip_runner import run_pip_install

    global _PKG_VERSION_CACHE
    tokens = shlex.split(command)
    errdesc = f"Couldn't install {desc} / 无法安装 {desc}"
    args = [python_bin, "-m", "pip"] + tokens
    try:
        if tokens and tokens[0] == "install":
            if live:
                from backend.startup_output import finish_step
                finish_step()
                if desc is not None:
                    print(f"Installing {desc} / 正在安装 {desc}")
                rc = run_pip_install(tokens, python_executable=python_bin, use_uv=True, interactive=False)
                if rc != 0:
                    raise RuntimeError(_command_error(errdesc, args, rc))
                return ""
            captured: list[str] = []
            rc = run_pip_install(
                tokens, python_executable=python_bin, use_uv=True, interactive=False, emit=captured.append
            )
            out = "\n".join(captured)
            if rc != 0:
                raise RuntimeError(_command_error(errdesc, args, rc, stdout=out))
            return out

        return run(
            args,
            desc=f"Installing {desc} / 正在安装 {desc}" if desc is not None else None,
            errdesc=errdesc,
            custom_env=build_isolated_pip_env(isolate_temp=False),
            live=live,
            shell=False,
        )
    finally:
        _PKG_VERSION_CACHE = None
        invalidate_fast_env_cache(base_dir_path())


def pip_install(package: str, version: str | None = None,
                index_url: str | None = None, live: bool = True) -> None:
    """安装一个包；version/index_url 可选。"""
    requirement = f"{package}=={version}" if version else package
    command = f"install {requirement}"
    if index_url:
        command += f" -i {index_url}"
    run_pip(command, desc=requirement, live=live)


# ── 特定依赖的装机/修复逻辑 ───────────────────────────────

def torch_accelerator_info(version: str | None = None) -> tuple[str, str | None]:
    """Read standard torch wheel tags without importing torch; probe untagged builds only.

    Returns ("cuda", "13.0"), ("rocm", "7.2.1"), or ("cpu", None).
    """
    from tools.runtime_profiles import describe_torch_backend, parse_torch_wheel_tag

    if version is None:
        version = read_package_version("torch", allow_importlib_fallback=True)
    if not version:
        return "cpu", None
    backend, backend_ver = parse_torch_wheel_tag(version)
    if backend is not None:
        return backend, backend_ver
    # Locally built / untagged wheels still need a runtime probe.
    try:
        import torch

        hip = getattr(torch.version, "hip", None)
        cuda = getattr(torch.version, "cuda", None)
        resolved, cuda_ver, hip_ver, _ = describe_torch_backend(
            version, cuda_version=cuda, hip_version=hip
        )
        return resolved or "cpu", (hip_ver if resolved == "rocm" else cuda_ver if resolved == "cuda" else None)
    except Exception:
        return "cpu", None


def setup_windows_bitsandbytes() -> None:
    """Windows CUDA 下校验 bitsandbytes 的 CUDA dll 与 torch 构建匹配，不匹配则重装。"""
    if sys.platform != "win32":
        return

    backend, cuda = torch_accelerator_info()
    if backend != "cuda":
        return

    import sysconfig

    expected_dll = f"libbitsandbytes_cuda{cuda.replace('.', '')}.dll" if cuda else None

    bnb_dir = Path(sysconfig.get_paths()["purelib"]) / "bitsandbytes"
    dlls = [p.name for p in bnb_dir.glob("libbitsandbytes_cuda*.dll")] if bnb_dir.is_dir() else []
    cuda_dll_ok = (expected_dll in dlls) if expected_dll else bool(dlls)

    if not is_installed("bitsandbytes") or not cuda_dll_ok:
        from tools.runtime_profiles import CUDA130_PROFILE

        bnb_spec = CUDA130_PROFILE.package_spec("bitsandbytes") or "bitsandbytes"
        log.error("bitsandbytes install is broken (missing or CUDA dll mismatch with torch build); reinstalling / "
                  "bitsandbytes 安装异常（未安装或 CUDA dll 与 torch 构建不匹配），正在重装")
        run_pip("uninstall bitsandbytes -y", "bitsandbytes", live=True)
        run_pip(f"install --no-deps {bnb_spec}", "bitsandbytes", live=True)


def _uninstall_conflicting_onnxruntime() -> None:
    from tools.runtime_profiles import ONNX_CONFLICT_PACKAGES

    for package in ONNX_CONFLICT_PACKAGES:
        if is_installed(package):
            run_pip(f"uninstall {package} -y", "onnxruntime", live=True)


def setup_onnxruntime(onnx_version: str | None = None,
                      index_url: str | None = None) -> None:
    """按当前 torch 后端确保匹配的 onnxruntime 就位，并避免不同 flavor 互相覆盖。"""
    from tools.runtime_profiles import (
        ROCM_LINUX_ACCEPTED_ORT_PACKAGES,
        resolve_onnxruntime_spec,
    )

    backend, backend_ver = torch_accelerator_info()
    env_version = (os.environ.get("ONNXRUNTIME_VERSION") or "").strip() or None
    package, pinned, target = resolve_onnxruntime_spec(
        backend,
        sys.platform,
        onnx_version=onnx_version,
        env_version=env_version,
        cuda_version=backend_ver if backend == "cuda" else None,
    )

    # Linux ROCm 未显式指定版本时，保留已安装的 MIGraphX / ROCm / CPU onnxruntime
    if backend == "rocm" and sys.platform != "win32" and not pinned:
        if any(is_installed(pkg) for pkg in ROCM_LINUX_ACCEPTED_ORT_PACKAGES):
            return
    elif is_installed(target):
        return

    if backend != "rocm" and not env_version and not onnx_version and pinned:
        log.info("Resolved %s from torch CUDA build", target, extra={"console": False})

    # 目标版本不在位：清掉互斥 flavors 后统一安装，避免不同 onnxruntime 包互相顶包
    _uninstall_conflicting_onnxruntime()
    log.info("installing %s / 正在安装 %s", package, package)
    pip_install(package, pinned, index_url=index_url, live=True)


# ── 启动编排 ─────────────────────────────────────────────

# 后端专属包由 tools.ensure_runtime / setup_onnxruntime / setup_windows_bitsandbytes 按当前 GPU 后端单独管理，
# 不在 check_requirements() 中按 requirements.txt 静态钉版覆盖。
_REQUIREMENTS_MANAGED_ELSEWHERE = frozenset({
    "onnxruntime-gpu",
    "onnxruntime",
    "onnxruntime-directml",
    "onnxruntime-rocm",
    "nvidia-ml-py",
    "bitsandbytes",
})


def _requirement_name(line: str) -> str:
    from packaging.requirements import Requirement

    candidate = line.rsplit("/", 1)[-1]
    try:
        name = Requirement(candidate).name
    except Exception:
        name = re.split(r"[<>=!~\[\s;]", candidate)[0].strip()
    return name.lower().replace("_", "-")


def check_requirements() -> bool:
    """对照 requirements.txt 补齐缺失依赖，全部满足或补齐成功时返回 True。"""
    import shlex

    req_file = Path(__file__).parents[1] / "requirements.txt"
    if not req_file.exists():
        return True

    log.info("Checking requirements / 检查依赖", extra={"console": False})
    missing = []
    for raw_line in req_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if _requirement_name(line) in _REQUIREMENTS_MANAGED_ELSEWHERE:
            continue
        if not is_installed(line):
            missing.append(line)

    if not missing:
        log.info("All requirements satisfied / 所有依赖已满足", extra={"console": False})
        return True

    log.info(f"Installing {len(missing)} missing packages / 安装 {len(missing)} 个缺失的包")
    all_ok = True
    for package in missing:
        try:
            run_pip(f"install {shlex.quote(package)}", desc=package, live=True)
        except Exception as e:
            all_ok = False
            log.warning(f"Failed to install {package} / 安装失败: {e}")
    return all_ok


def prepare_runtime_env() -> None:
    """设置必要的运行时环境变量并确保基础目录存在（零 pip、零 torch 导入）。"""
    backend, _ = torch_accelerator_info()
    if sys.platform == "win32" and backend == "cuda":
        # Windows CUDA 上关掉 xformers 的 triton 探测
        os.environ["XFORMERS_FORCE_DISABLE_TRITON"] = "1"
    elif sys.platform == "win32" and backend == "rocm":
        # 尊重用户显式设置的 HSA_OVERRIDE_GFX_VERSION / TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL
        os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["BITSANDBYTES_NOWELCOME"] = "1"
    # 不覆盖用户显式设置的过滤规则
    os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")
    os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"

    if not os.environ.get("PATH"):
        os.environ["PATH"] = str(Path(sys.executable).parent)

    from backend.constants import AUTOSAVE_DIR, LOGS_DIR
    check_dirs([AUTOSAVE_DIR, LOGS_DIR])


def _is_fast_env_baseline_ready() -> bool:
    """Verify Stage 1 (GPU runtime) baseline is healthy."""
    try:
        from tools.ensure_runtime import is_runtime_baseline_healthy

        return bool(is_runtime_baseline_healthy())
    except Exception:
        return False


def prepare_environment(prepare_onnxruntime: bool = True) -> None:
    prepare_runtime_env()

    all_ok = True
    try:
        if check_requirements() is False:
            all_ok = False
    except Exception as e:
        all_ok = False
        log.warning(f"Requirements check failed: {e} / 依赖检查失败")

    try:
        setup_windows_bitsandbytes()
    except Exception:
        all_ok = False
        log.warning("bitsandbytes setup skipped (GPU may be unavailable) / bitsandbytes 初始化跳过 (可能无 GPU)")

    if prepare_onnxruntime:
        try:
            setup_onnxruntime()
        except Exception:
            all_ok = False
            log.warning("onnxruntime setup skipped (GPU may be unavailable) / onnxruntime 初始化跳过 (可能无 GPU)")

    if not all_ok:
        invalidate_fast_env_cache(base_dir_path())
    elif prepare_onnxruntime and is_fast_env_eligible(for_write=True):
        if _is_fast_env_baseline_ready():
            try:
                record_fast_env_valid(base_dir_path())
            except Exception:
                pass
        else:
            invalidate_fast_env_cache(base_dir_path())


# ── 端口与磁盘 ───────────────────────────────────────────

def check_port_available(port: int) -> bool:
    """端口空闲性探测。存在 TOCTOU 竞态：检测到绑定之间端口可能被抢，调用方需兜底绑定失败。"""
    try:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False


def find_available_ports(port_init: int, port_range: int):
    """在 [port_init, port_range) 里找第一个空闲端口；找不到返回 None。"""
    for port in range(port_init, port_range):
        if check_port_available(port):
            return port
    log.error(f"error finding available ports in range: {port_init} -> {port_range} / 在该端口范围内找不到可用端口")
    return None


_ENV_CHECKED = False


def _check_mount_disk_space(label: str, path: Path, seen_devices: set[int]) -> int | None:
    """Check disk free space for a mount once per unique st_dev, logging warnings."""
    try:
        probe = _existing_ancestor(path)
        dev = os.stat(probe).st_dev
    except OSError:
        return None
    if dev in seen_devices:
        return None
    seen_devices.add(dev)
    try:
        free_gb = shutil.disk_usage(probe).free // (1024 ** 3)
    except OSError:
        return None

    scope_en = f" ({label}: {path})" if label != "workspace" else ""
    scope_zh = f"（{label}: {path}）" if label != "workspace" else ""
    if free_gb < 10:
        log.error(
            "Critically low disk space%s: %d GB free. Model downloads or checkpoints may fail; "
            "free space before training. / 磁盘空间严重不足%s：仅剩 %d GB，模型下载或 checkpoint "
            "保存可能失败，请先清理空间。",
            scope_en, free_gb, scope_zh, free_gb,
        )
    elif free_gb < 30:
        log.warning(
            "Low disk space%s: %d GB free. Large model downloads and checkpoints need more room. / "
            "磁盘空间偏低%s：仅剩 %d GB，大模型下载和 checkpoint 保存可能需要更多空间。",
            scope_en, free_gb, scope_zh, free_gb,
        )
    else:
        log.info("Disk free%s: %d GB / 磁盘剩余空间", scope_en, free_gb, extra={"console": False})
    return free_gb


def check_environment():
    """检查启动关键的磁盘余量（含独立挂载的 OUTPUT_DIR / SD_MODELS_DIR），返回可用 GiB（检查时只跑一次）。"""
    global _ENV_CHECKED
    if _ENV_CHECKED:
        return None
    _ENV_CHECKED = True

    from backend.constants import OUTPUT_DIR, SD_MODELS_DIR

    seen_devices: set[int] = set()
    base_free_gb = _check_mount_disk_space("workspace", base_dir_path(), seen_devices)
    for label, path in (("output", OUTPUT_DIR), ("models", SD_MODELS_DIR)):
        _check_mount_disk_space(label, path, seen_devices)
    return base_free_gb
