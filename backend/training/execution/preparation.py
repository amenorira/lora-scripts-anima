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
        "run_info.txt", "output_dir.txt", "preview_loras.json",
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
