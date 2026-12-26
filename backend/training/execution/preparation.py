"""Own a training reservation and its generated files until launch succeeds.

The HTTP boundary supplies the task manager and launcher; this module returns
plain results and does not depend on FastAPI or route modules.
"""
from dataclasses import dataclass
from pathlib import Path

from backend import constants
from backend.async_utils import settled_to_thread as _settled_to_thread
from backend.log import log
from backend.monitor.run_registry import write_output_dir_reference
from backend.training.cache.krea2_cache import mark_cache_manifest, prepare_cache_manifest
from backend.training.config.krea2_network import KREA2_PRESET_FILENAME
from backend.training.config.optimizer_contracts import (
    AUTOMAGIC5_OPTIMIZER_TYPE,
    is_bitsandbytes_8bit_optimizer,
    parse_optimizer_args,
)
from backend.training.config.storage_paths import resolve_training_path
from backend.training.config.training_config import TRAINING_CONFIG_NAME, write_training_config
from backend.training.execution import run_files


def training_error(message: str, data: dict | None = None, *, code: str | None = None,
                   params: dict | None = None, details: str | list[str] | None = None) -> dict:
    """Keep diagnostics while giving the UI a locale-independent error contract."""
    if code is not None or params is not None or details is not None:
        data = dict(data or {})
        if code is not None:
            data["errorCode"] = code
        if params is not None:
            data["errorParams"] = params
        if details:
            data["errorDetails"] = details
    return {"status": "error", "message": message, "data": data}


def multi_gpu_capability_error(gpu_ids: object, accelerator: dict) -> dict | None:
    if (
        isinstance(gpu_ids, (list, tuple))
        and len(gpu_ids) > 1
        and accelerator.get("backend", "cpu") == "rocm"
        and not (accelerator.get("capabilities") or {}).get("multi_gpu", True)
    ):
        return training_error(
            "Multi-GPU training is not supported on Windows ROCm; please select a single GPU / "
            "当前 Windows ROCm 仅支持单卡训练，请选择单张显卡",
            code="multiGpuUnsupported",
        )
    return None


def lycoris_kernel_capability_error(config: dict, accelerator: dict) -> dict | None:
    if (
        str(config.get("network_module") or "") == "lycoris.kohya"
        and str(config.get("lycoris_kernel_backend") or "").strip().lower() == "tilelang"
        and accelerator.get("backend", "cpu") == "rocm"
    ):
        return training_error(
            "LyCORIS kernel backend 'tilelang' is not supported on AMD ROCm; "
            "please select 'auto' or 'torch' / "
            "AMD ROCm 后端不支持 LyCORIS tilelang 内核，请改用 auto 或 torch",
            code="lycorisKernelUnsupported",
        )
    return None


def convrot_int8_bwd_capability_error(*, triton_ok: bool) -> dict | None:
    if triton_ok:
        return None
    return training_error(
        "ConvRot INT8 backward requires Triton, which is unavailable in the current environment; "
        "please switch convrot_int8_bwd to 'bf16' / "
        "ConvRot INT8 反向需要 Triton，当前环境不可用，建议将 convrot_int8_bwd 改为 bf16",
        code="int8BackwardUnavailable",
    )


def optimizer_capability_error(config: dict, accelerator: dict) -> dict | None:
    backend = accelerator.get("backend", "cpu")
    name = config.get("optimizer_type")
    if backend == "cpu" or not is_bitsandbytes_8bit_optimizer(name):
        return None
    if ((accelerator.get("capabilities") or {}).get("bitsandbytes_8bit") or {}).get("available"):
        return None
    label = accelerator.get("backend_label") or backend
    return training_error(
        f"Optimizer '{name}' requires bitsandbytes 8-bit, which is unavailable on {label}; "
        f"please switch to AdamW or AdaFactor / "
        f"优化器 {name} 需要 bitsandbytes 8-bit，在当前后端（{label}）不可用，建议改用 AdamW 或 AdaFactor",
        code="optimizerUnavailable", params={"optimizer": name, "backend": backend},
    )


def triton_available(triton: dict) -> bool:
    # Package metadata can survive a backend switch. Linux ROCm bundles Triton
    # and has no standalone installer even when the runtime is usable.
    return triton.get("supported") is not False and bool(triton.get("installed"))


def automagic_triton_warning(accelerator: dict) -> str:
    """Return the fallback warning when the active backend cannot run Automagic5 Triton."""
    backend = accelerator.get("backend", "cpu")
    triton_cap = (accelerator.get("capabilities") or {}).get("triton") or {}
    if backend == "rocm":
        return (
            "Automagic5 use_triton is not supported on AMD ROCm; falling back to PyTorch / "
            "AMD ROCm 后端不支持 Automagic5 Triton 内核，已自动回退为 PyTorch"
        )
    if backend == "cpu":
        return (
            "Automagic5 use_triton requires CUDA; falling back to PyTorch / "
            "Automagic5 Triton 内核需要 CUDA 环境，已自动回退为 PyTorch"
        )
    if not triton_available(triton_cap):
        return (
            "Automagic5 use_triton requires Triton, which is not installed; falling back to PyTorch / "
            "当前环境未安装 Triton，Automagic5 已自动回退为 PyTorch"
        )
    return ""


def attention_backend_capability_error(requested: object, accelerator: dict) -> dict | None:
    """Validate flash_attn/xformers availability for the active accelerator backend."""
    req = str(requested or "").strip().lower()
    if req in ("flash", "flash_attn"):
        from backend.training.execution.supervisor import detect_attention_backend

        actual, warning = detect_attention_backend("flash")
        if actual != "flash":
            return training_error(warning, code="attentionUnavailable", params={"backend": "flash"}, details=warning)
    elif req == "xformers":
        if accelerator.get("backend", "cpu") == "rocm":
            msg = (
                "xFormers is not supported on AMD ROCm; please select 'sdpa' / "
                "AMD ROCm 后端不支持 xFormers，请改用内置 SDPA"
            )
            return training_error(msg, code="attentionUnavailable", params={"backend": "xformers"}, details=msg)
        from tools.flash_attention import package_version

        if not package_version("xformers"):
            msg = (
                "xFormers is not installed. Install it in Environment or select 'sdpa' / "
                "xFormers 未安装，请前往环境管理安装或改用内置 SDPA"
            )
            return training_error(msg, code="attentionUnavailable", params={"backend": "xformers"}, details=msg)
    return None


def resolve_automagic_triton(
    optimizer_type: object,
    optimizer_args: list[str] | None,
    accelerator: dict,
) -> tuple[list[str] | None, str]:
    """Downgrade Automagic5 use_triton=True when the active backend cannot run it."""
    if optimizer_type != AUTOMAGIC5_OPTIMIZER_TYPE or not optimizer_args:
        return optimizer_args, ""
    parsed, errors = parse_optimizer_args({"optimizer_args": optimizer_args})
    if errors or parsed.get("use_triton") is not True:
        return optimizer_args, ""
    warning = automagic_triton_warning(accelerator)
    if not warning:
        return optimizer_args, ""

    rewritten = [
        item for item in optimizer_args
        if not (isinstance(item, str) and item.split("=", 1)[0].strip() == "use_triton")
    ]
    rewritten.append("use_triton=False")
    return rewritten, warning


def compile_capability_error(config: dict, accelerator: dict) -> dict | None:
    backend = accelerator.get("backend", "cpu")
    if backend == "cpu" or not any(
        config.get(toggle) and str(config.get(key) or "inductor").strip().lower() == "inductor"
        for toggle, key in (("compile", "compile_backend"), ("torch_compile", "dynamo_backend"))
    ):
        return None
    triton = (accelerator.get("capabilities") or {}).get("triton") or {}
    if triton_available(triton):
        return None
    label = accelerator.get("backend_label") or backend
    if triton.get("supported") is not False and triton.get("can_install"):
        return training_error(
            "torch.compile (inductor) requires Triton. Install Triton in Environment or disable compile / "
            "torch.compile（inductor）需要 Triton，请前往环境管理安装或关闭编译",
            code="compileTritonNotInstalled", params={"backend": label},
        )
    if triton.get("supported") and triton.get("reason") == "bundled_with_rocm":
        return training_error(
            "Bundled Triton is missing. Repair your ROCm PyTorch installation or disable inductor / "
            "缺少 ROCm PyTorch 自带的 Triton，请修复运行环境或关闭 inductor 编译",
            code="compileTritonMissingBundled", params={"backend": label},
        )
    return training_error(
        f"torch.compile (inductor) requires Triton, which is not supported on {label} / "
        f"当前后端（{label}）不支持 Triton，请关闭编译或切换到其他编译后端",
        code="compileTritonUnsupported", params={"backend": label},
    )


@dataclass(frozen=True)
class RunPaths:
    requested: str
    internal: Path
    artifacts: Path

    async def create(self, owned: list[Path]) -> dict | None:
        try:
            await _settled_to_thread(run_files.prepare_run_directories, self.artifacts, self.internal, owned=owned)
        except OSError as exc:
            return training_error(
                f"Output directory is unavailable or not writable / 输出目录不可用或无法写入: {exc}",
                data={"outputPath": str(self.artifacts)}, code="outputDirectoryUnavailable",
                params={"path": str(self.artifacts)}, details=str(exc),
            )

    def write_configs(self, autosave: Path, toml: str, document: dict):
        autosave.write_text(toml, encoding="utf-8")
        (self.internal / "config.toml").write_text(toml, encoding="utf-8")
        write_training_config(self.internal / TRAINING_CONFIG_NAME, document)

    def write_metadata(self, config, profile_id, timestamp, is_resume):
        run_files.write_run_info(str(self.internal), config, profile_id, timestamp, is_resume)
        write_output_dir_reference(str(self.internal), str(self.artifacts))


class TrainingPreparation:
    """Owns generated files until the launcher accepts the reserved task."""

    def __init__(self, task, launcher):
        self._launcher = launcher
        self.task = task
        self.task_id = task.task_id
        self.owned_run_paths: list[Path] = []
        self.owned_autosave: Path | None = None
        self.owned_cache_manifest: dict | None = None
        self.launched = False

    async def resolve_run_paths(self, config, form, timestamp, default_name):
        """Resolve before preflight, but claim directories only after validating inputs."""
        name = run_files.safe_output_name(str(config.get("output_name", default_name)))
        folder = f"{name}_{timestamp}_{self.task_id[:12]}"
        requested = str(form.get("output_dir") or config.get("output_dir") or "./output").strip()
        try:
            base = await _settled_to_thread(resolve_training_path, requested)
        except (OSError, ValueError) as exc:
            return None, training_error(f"Invalid output path / 输出路径无效: {exc}",
                                        code="invalidOutputPath", params={"path": requested}, details=str(exc))
        return RunPaths(requested, (constants.OUTPUT_DIR / folder).resolve(), base / folder), None

    def reserve_autosave(self, timestamp, suffix="") -> Path:
        directory = constants.AUTOSAVE_DIR
        directory.mkdir(parents=True, exist_ok=True)
        run_files.cleanup_autosave(str(directory), keep=50)
        self.owned_autosave = directory / f"{timestamp}_{self.task_id[:12]}{suffix}.toml"
        return self.owned_autosave

    async def prepare_cache_manifest(self, config: dict) -> None:
        def write_manifest():
            prepare_cache_manifest(config)
            self.owned_cache_manifest = config

        await _settled_to_thread(write_manifest)

    def launch(self, *args, **kwargs):
        if self.task.stop_requested:
            return training_error("Training preparation cancelled / 训练准备已取消", code="preparationCancelled")
        result = self._launcher(*args, reserved_task=self.task, **kwargs)
        self.launched = result.get("status") == "success"
        return result


async def prepare_training(helper, *args, task_manager, launcher):
    task = task_manager.reserve_task()
    if task is None:
        return training_error(
            "Training, tagging or generation task is active / 训练、打标或正则生成任务正在运行",
            {"errorCode": "taskActive"},
        )
    preparation = TrainingPreparation(task, launcher)
    try:
        result = await helper(*args, preparation)
        if task.stop_requested and not preparation.launched:
            result = training_error("Training preparation cancelled / 训练准备已取消", code="preparationCancelled")
    except Exception as exc:
        log.exception("Failed to prepare training / 训练准备失败")
        result = training_error(f"Failed to prepare training / 训练准备失败: {exc}", code="preparationFailed", details=str(exc))
    finally:
        if not preparation.launched:
            try:
                if preparation.owned_cache_manifest is not None:
                    try:
                        await _settled_to_thread(mark_cache_manifest, preparation.owned_cache_manifest, "failed")
                    except Exception as exc:
                        log.exception("Failed to settle Krea 2 cache manifest / 无法结算 Krea 2 缓存记录")
                        result = training_error(f"Failed to settle Krea 2 cache / 无法结算 Krea 2 缓存: {exc}", code="cacheFinalizeFailed", details=str(exc))
            finally:
                discard_preparation(preparation)
                task_manager.release_reserved(task)
    return result


def discard_preparation(task) -> None:
    """Remove only files made in exclusively claimed, unlaunched run folders."""
    autosave = task.owned_autosave
    if autosave is not None and task.task_id[:12] in autosave.name:
        try:
            autosave.unlink(missing_ok=True)
        except OSError:
            log.warning("Could not remove failed autosave / 无法清理失败的自动保存: %s", autosave)
    created = list(dict.fromkeys(task.owned_run_paths))
    generated = {
        "config.toml", "training.yaml", "dataset.toml", "sample_prompts.txt",
        "prompts.txt", "prompts.json", "cache-request.json", KREA2_PRESET_FILENAME,
        "run_info.txt", "output_dir.txt", "preview_loras.json", "task_meta.json",
    }
    for directory in reversed(created):
        # A unique task suffix and an exclusive mkdir are required for ownership.
        if task.task_id[:12] not in directory.name or directory.is_symlink():
            continue
        if not directory.exists():
            continue
        try:
            for name in generated:
                (directory / name).unlink(missing_ok=True)
            directory.rmdir()
        except OSError:
            # Keep the directory and its contents if removing the empty directory fails.
            log.warning("Incomplete run preparation retained / 保留未完成的运行目录: %s", directory)
