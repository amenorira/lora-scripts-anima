import sys
import threading
import warnings
from backend.log import log
from tools.runtime_profiles import (
    is_integrated_gpu_name,
    select_profile,
    torch_version_matches_profile,
)

printable_devices = []
torch_gpus: tuple[dict, ...] = ()
_device_lock = threading.Lock()


def _clean_rocm_arch(raw_arch) -> str | None:
    if not raw_arch:
        return None
    text = str(raw_arch).strip()
    if not text:
        return None
    return text.split(":", 1)[0].strip() or None


def _probe_torch_gpu(*, update_globals: bool) -> dict:
    report: dict = {
        "torch_version": None,
        "backend": "CPU",
        "backend_type": "cpu",
        "vendor": "cpu",
        "gpus": [],
    }
    try:
        import torch
        report["torch_version"] = torch.__version__
        if update_globals:
            log.info("Torch %s", torch.__version__, extra={"console": False})
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"cudaGetDeviceCount\(\) returned cudaErrorNotSupported.*",
                category=UserWarning,
            )
            cuda_available = torch.cuda.is_available()
        if not cuda_available:
            if update_globals:
                log.warning("Torch is not able to use GPU. GUI will work, training requires GPU. / Torch 无法使用 GPU，界面可正常使用，但训练需要显卡。")
                if "cpu" in torch.__version__:
                    log.warning("You are using torch CPU version. Training will not work. / 当前使用 CPU 版 PyTorch，无法训练。")
            return report

        hip_version = getattr(torch.version, "hip", None)
        cuda_version = getattr(torch.version, "cuda", None)

        if hip_version:
            report["backend"] = f"ROCm {hip_version}"
            report["backend_type"] = "rocm"
            report["vendor"] = "amd"
            if update_globals:
                log.info("Torch backend: AMD ROCm HIP %s", hip_version, extra={"console": False})
        elif cuda_version:
            report["backend"] = f"CUDA {cuda_version}"
            report["backend_type"] = "cuda"
            report["vendor"] = "nvidia"
            if update_globals:
                log.info(
                    "Torch backend: NVIDIA CUDA %s cuDNN %s",
                    cuda_version,
                    torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else "N/A",
                    extra={"console": False},
                )

        if update_globals and report["backend_type"] in {"cuda", "rocm"}:
            try:
                expected_profile = select_profile(
                    requested_backend=report["backend_type"],
                    platform_name=sys.platform,
                )
            except Exception:
                expected_profile = None
            if expected_profile and not torch_version_matches_profile(
                torch.__version__, expected_profile.torchvision, expected_profile
            ):
                log.warning(
                    "Torch %s differs from the pinned build %s; training may fail. "
                    "Re-run start.bat / start.sh to repair automatically. / "
                    "Torch %s 与项目指定版本 %s 不一致，训练可能失败：重新运行 start.bat / start.sh 可自动修复。",
                    torch.__version__, expected_profile.torch, torch.__version__, expected_profile.torch,
                )

        for pos in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(pos)
            memory_gb = round(props.total_memory / (1024**3))
            if report["backend_type"] == "rocm":
                arch = _clean_rocm_arch(getattr(props, "gcnArchName", None))
            else:
                major = getattr(props, "major", None)
                minor = getattr(props, "minor", None)
                arch = f"sm_{major}{minor}" if isinstance(major, int) and isinstance(minor, int) else None
            is_integrated = is_integrated_gpu_name(props.name, report["vendor"])
            report["gpus"].append({
                "index": pos,
                "name": props.name,
                "pci_bus_id": getattr(props, "pci_bus_id", None),
                "memory_gb": memory_gb,
                "arch": arch,
                "is_integrated": is_integrated,
            })
            if update_globals:
                log.info(
                    "Torch detected GPU %s: %s, VRAM %s MiB, arch %s.%s, cores %s",
                    pos, props.name, round(props.total_memory / 1024 / 1024),
                    props.major, props.minor, props.multi_processor_count,
                    extra={"console": False},
                )
    except Exception as e:
        if update_globals:
            log.error("Could not load torch / 无法加载 Torch: %s", e)
    # 只调整显示顺序，index 始终保留 PyTorch 的逻辑编号。
    report["gpus"].sort(key=lambda gpu: gpu["is_integrated"])
    return report


def query_torch_gpu_report() -> dict:
    """Thread-safe, side-effect-free GPU probe (does not mutate printable_devices or log banners)."""
    return _probe_torch_gpu(update_globals=False)


def check_torch_gpu():
    global torch_gpus
    report = _probe_torch_gpu(update_globals=True)
    with _device_lock:
        torch_gpus = tuple(report["gpus"])
        printable_devices[:] = [
            f"GPU {g['index']}: {g['name']} ({g['memory_gb']} GB)" for g in torch_gpus
        ]
    return report


def default_gpu_index() -> int:
    return torch_gpus[0]["index"] if torch_gpus else 0
