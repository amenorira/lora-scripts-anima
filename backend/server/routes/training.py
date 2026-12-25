"""
Training routes — POST /run, POST /run_script
"""
import asyncio
import importlib
import json
import os
import shutil
from pathlib import Path

from fastapi import APIRouter, Query, Request

from backend import constants as _constants
from backend.async_utils import settled_to_thread as _settled_to_thread
from backend.log import log
from backend.server.models import (
    APIResponseFail,
    APIResponseSuccess,
    TeCacheDeleteRequest,
    TrainingTomlParseRequest,
)
from backend.tasks import tm
from backend.utils.file_io import existing_ancestor

_LAZY_IMPORTS = {
    "launch": ("backend.training.execution.launch", None),
    "launch_krea2": ("backend.training.execution.launch_krea2", None),
    "preparation": ("backend.training.execution.preparation", None),
    "run_files": ("backend.training.execution.run_files", None),
    "run_train": ("backend.training", "run_train"),
    "apply_subset_repeats": ("backend.training.datasets.dataset_repeat", "apply_subset_repeats"),
    "launch_utils": ("backend.launch_utils", None),
}


def __getattr__(name: str):
    spec = _LAZY_IMPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr = spec
    mod = importlib.import_module(module_name)
    value = mod if attr is None else getattr(mod, attr)
    globals()[name] = value
    return value


def _lazy(name: str):
    g = globals()
    return g[name] if name in g else __getattr__(name)


router = APIRouter()


@router.post("/training/prompt-tags")
async def training_prompt_tags(request: Request):
    from backend.training.datasets.crop_preview import CropPreviewError
    from backend.training.datasets.krea2_dataset import Krea2ResolutionError
    from backend.training.datasets.prompt_tags import inspect_prompt_tags
    from backend.training.datasets.step_estimator import StepEstimateError

    payload, error = await _read_json_object(request, with_error_code=True)
    if error is not None:
        return error
    try:
        return APIResponseSuccess(data=await asyncio.to_thread(inspect_prompt_tags, payload))
    except (StepEstimateError, Krea2ResolutionError, CropPreviewError) as exc:
        return APIResponseFail(
            message=str(exc),
            data={"errorCode": exc.code, "errorParams": getattr(exc, "params", {})},
        )
    except Exception as exc:
        return APIResponseFail(
            message=str(exc) or type(exc).__name__,
        )


@router.post("/training/crop-preview")
async def training_crop_preview(request: Request, validate: bool = False):
    from backend.training.datasets.crop_preview import CropPreviewError, inspect_crops, validate_crops
    from backend.training.datasets.krea2_dataset import Krea2ResolutionError
    from backend.training.datasets.step_estimator import StepEstimateError

    payload, error = await _read_json_object(request, with_error_code=True)
    if error is not None:
        return error
    try:
        if validate:
            session_id = payload.get("session_id")
            if not isinstance(session_id, str):
                session_id = ""
            return APIResponseSuccess(data=await asyncio.to_thread(validate_crops, session_id))
        return APIResponseSuccess(data=await asyncio.to_thread(inspect_crops, payload))
    except (StepEstimateError, Krea2ResolutionError, CropPreviewError) as exc:
        return APIResponseFail(
            message=str(exc),
            data={"errorCode": exc.code, "errorParams": getattr(exc, "params", {})},
        )
    except Exception as exc:
        return APIResponseFail(
            message=str(exc) or type(exc).__name__,
        )


@router.post("/training/shape-preview")
async def training_shape_preview(request: Request):
    from backend.training.shape_preview import ShapePreviewError, inspect_network, preview_pool

    payload, error = await _read_json_object(request, with_error_code=True)
    if error is not None:
        return error
    try:
        result = await asyncio.get_running_loop().run_in_executor(preview_pool(), inspect_network, payload)
        return APIResponseSuccess(data=result)
    except ShapePreviewError as exc:
        return APIResponseFail(
            message=str(exc),
            data={"errorCode": exc.code, "errorParams": exc.params},
        )
    except Exception as exc:
        return APIResponseFail(
            message=str(exc) or type(exc).__name__,
        )


async def _read_json_object(
    request: Request,
    *,
    with_error_code: bool = True,
    object_message: str = "Training configuration must be an object / 训练参数必须是对象",
) -> tuple[dict | None, APIResponseFail | None]:
    """解析请求体为 JSON 对象；失败时返回与原调用方一致的错误响应。"""
    try:
        payload = await request.json()
    except (UnicodeDecodeError, json.JSONDecodeError):
        if with_error_code:
            return None, APIResponseFail(
                message="Invalid JSON request / 请求 JSON 格式无效",
                data={"errorCode": "invalidJson", "errorParams": {}},
            )
        return None, APIResponseFail(message="Invalid JSON request / 请求 JSON 格式无效")
    if not isinstance(payload, dict):
        if with_error_code:
            return None, APIResponseFail(
                message=object_message,
                data={"errorCode": "invalidConfig", "errorParams": {}},
            )
        return None, APIResponseFail(message=object_message)
    return payload, None


def _profile_error_response(exc: Exception, config: dict) -> APIResponseFail:
    profile_id = str(config.get("model_train_type") or "")
    if "Unsupported training profile" in str(exc):
        return APIResponseFail(
            message=str(exc),
            data={"errorCode": "configUnknownProfile", "errorParams": {"profile": profile_id}},
        )
    return APIResponseFail(
        message=str(exc),
        data={"errorCode": "invalidConfig", "errorParams": {}},
    )


@router.post("/training/export-config")
async def export_training_config(request: Request):
    """Serialize the current form into the application-level YAML format."""
    from backend.training.config.training_config import (
        TrainingConfigError,
        build_training_config,
        dump_training_config,
    )
    from backend.training.core_registry import TrainingProfileError, resolve_training_profile

    payload, error = await _read_json_object(
        request,
        with_error_code=True,
        object_message="Training form must be an object / 训练表单必须是对象",
    )
    if error:
        return error
    if not isinstance(payload.get("form"), dict):
        return APIResponseFail(
            message="Training form must be an object / 训练表单必须是对象",
            data={"errorCode": "invalidConfig", "errorParams": {}},
        )
    form = dict(payload["form"])
    try:
        profile = resolve_training_profile(form)
        document = build_training_config(
            form,
            profile_id=profile.id,
            document_id=payload.get("document_id"),
        )
    except TrainingProfileError as exc:
        return _profile_error_response(exc, form)
    except TrainingConfigError as exc:
        return APIResponseFail(
            message=str(exc),
            data={"errorCode": exc.code or "invalidConfig", "errorParams": exc.params},
        )
    filename = f"{_lazy('run_files').safe_output_name(str(form.get('output_name') or 'training'))}.yaml"
    return APIResponseSuccess(
        data={
            "content": dump_training_config(document),
            "filename": filename,
            "format": "yaml",
            "document_id": document["document_id"],
        }
    )


def _config_import_error(exc: ValueError) -> APIResponseFail:
    code = getattr(exc, "code", None)
    params = getattr(exc, "params", None) if code else None
    return APIResponseFail(
        message=str(exc),
        data={"errorCode": code or "invalidConfig", "errorParams": params or {}},
    )


@router.post("/training/parse-config")
async def parse_training_toml(req: TrainingTomlParseRequest):
    """Parse a YAML application config or a legacy flat TOML config."""
    import tomllib
    from backend.training.config.krea2_options import KREA2_PROFILE_ID
    from backend.training.config.network_config import extract_network_form, validate_network_preset
    from backend.training.config.training_config import (
        TrainingConfigError,
        extract_training_form,
        parse_training_config_text,
    )

    content = req.content.lstrip("\ufeff")
    try:
        parsed = tomllib.loads(content)
    except tomllib.TOMLDecodeError as toml_error:
        try:
            document = parse_training_config_text(content, allowed_kinds={"training", "preset"})
            form = extract_training_form(document)
            if form.get("model_train_type") == KREA2_PROFILE_ID:
                form = extract_network_form(form)
            validate_network_preset(form)
            return APIResponseSuccess(
                data={
                    "data": form,
                    "format": "yaml",
                    "kind": document["kind"],
                    "document_id": document.get("document_id"),
                }
            )
        except ValueError as exc:
            if not isinstance(exc, TrainingConfigError) or exc.code:
                return _config_import_error(exc)
            detail = f"TOML: {toml_error} | YAML: {exc}"
            return APIResponseFail(
                message=f"Invalid TOML / YAML 配置解析失败: {detail}",
                data={"errorCode": "configParseFailed", "errorParams": {"detail": detail}},
            )
    if not isinstance(parsed, dict):
        return APIResponseFail(
            message="Invalid training config / 训练配置结构无效",
            data={"errorCode": "invalidConfig", "errorParams": {}},
        )
    if "metadata" in parsed or "data" in parsed:
        return APIResponseFail(
            message=(
                "Structured preset files are no longer supported; import a flat training TOML instead / "
                "不再支持结构化预设文件，请导入扁平训练 TOML"
            ),
            data={"errorCode": "configStructuredPresetUnsupported", "errorParams": {}},
        )
    from backend.training.config.config_import import import_native_training_form
    try:
        parsed = import_native_training_form(parsed, profile_id=req.model_train_type or "anima-lora")
    except ValueError as exc:
        return _config_import_error(exc)
    return APIResponseSuccess(data={"data": parsed})

available_scripts = [
    "networks/extract_lora_from_models.py",
    "networks/merge_lora.py",
    "tools/merge_models.py",
]


def _nearest_existing_parent(path: Path) -> Path | None:
    candidate = existing_ancestor(path)
    return candidate if candidate.exists() else None


def _training_response(result: dict):
    if result.get("status") != "success":
        return APIResponseFail(message=result.get("message"), data=result.get("data"))
    return result


async def _prepare_training(helper, *args):
    result = await _lazy("preparation").prepare_training(
        helper, *args, task_manager=tm, launcher=_lazy("run_train")
    )
    return _training_response(result)


def _inspect_output_path(path: str, output_name: str, resume: bool) -> dict:
    """同步检查路径；由 API 放入工作线程，避免离线盘阻塞事件循环。"""
    from backend.training.config.storage_paths import resolve_training_path

    output_root = _constants.OUTPUT_DIR
    base = resolve_training_path(path or "./output")
    parent = _nearest_existing_parent(base)
    available = bool(parent and parent.is_dir())
    writable = bool(available and parent and os.access(parent, os.W_OK))
    free_bytes = None
    if available and parent:
        try:
            free_bytes = shutil.disk_usage(parent).free
        except OSError:
            pass
    run_name = f"{_lazy('run_files').safe_output_name(output_name)}_时间戳"
    artifact_preview = base / run_name
    monitor_preview = output_root.resolve() / run_name
    return {
        "base_dir": str(base),
        "preview_dir": str(artifact_preview),
        "monitor_dir": str(monitor_preview),
        "is_default": base == output_root.resolve(),
        "is_resume": resume,
        "same_location": artifact_preview == monitor_preview,
        "path_exists": base.exists(),
        "path_is_directory": base.is_dir() if base.exists() else None,
        "available": available,
        "writable": writable,
        "free_bytes": free_bytes,
    }


@router.get("/training/output-path-info")
async def output_path_info(
    path: str = Query("./output"),
    output_name: str = Query("my_lora"),
    resume: bool = Query(False),
):
    """返回输出路径预览、盘符状态和剩余空间，不创建目录。"""
    try:
        data = await asyncio.to_thread(_inspect_output_path, path, output_name, resume)
    except (OSError, ValueError) as exc:
        return APIResponseFail(
            message=f"Invalid output path / 输出路径无效: {exc}",
            data={"errorCode": "invalidOutputPath"},
        )
    return APIResponseSuccess(data=data)


@router.post("/training/estimate")
async def estimate_steps(request: Request):
    from backend.training.datasets.step_estimator import StepEstimateError, estimate_training_steps

    config, error = await _read_json_object(request, with_error_code=True)
    if error:
        return error

    try:
        estimate = await asyncio.to_thread(estimate_training_steps, config)
    except StepEstimateError as exc:
        return APIResponseFail(
            message=str(exc),
            data={"errorCode": exc.code, "errorParams": exc.params},
        )
    except Exception as exc:
        log.exception("Failed to estimate training steps / 训练步数预估失败")
        return APIResponseFail(
            message=f"Failed to estimate training steps / 训练步数预估失败: {exc}",
            data={"errorCode": "failed", "errorParams": {}},
        )
    return APIResponseSuccess(data=estimate)


@router.post("/training/dataset-repeat")
async def update_dataset_repeat(request: Request):
    """按批次改训练集子目录的数字前缀（= sd-scripts 的 repeat），磁盘目录同步改名。"""
    from backend.training.config.storage_paths import resolve_training_path
    from backend.training.datasets.dataset_repeat import DatasetRepeatError

    payload, error = await _read_json_object(request, with_error_code=True)
    if error:
        return error

    raw_dir = str(payload.get("dir") or "").strip()
    if not raw_dir:
        return APIResponseFail(
            message="Select a training dataset directory / 请选择训练数据集目录",
            data={"errorCode": "datasetMissing", "errorParams": {"path": ""}},
        )

    if not tm.begin_dataset_mutation():
        return APIResponseFail(
            message="Cannot rename dataset folders while training / 训练进行中，无法重命名数据集目录",
            data={"errorCode": "trainingActive", "errorParams": {}},
        )

    try:
        result = await _settled_to_thread(
            _lazy("apply_subset_repeats"),
            resolve_training_path(raw_dir),
            payload.get("changes"),
        )
    except DatasetRepeatError as exc:
        return APIResponseFail(
            message=str(exc),
            data={"errorCode": exc.code, "errorParams": exc.params, **exc.details},
        )
    except Exception as exc:
        log.exception("Failed to rename dataset subset / 数据集子集改名失败")
        return APIResponseFail(
            message=f"Failed to rename dataset subset / 数据集子集改名失败: {exc}",
            data={"errorCode": "failed", "errorParams": {}},
        )
    finally:
        tm.end_dataset_mutation()
    return APIResponseSuccess(data=result)


@router.get("/training/cores")
async def training_cores():
    """Expose installed runtime/profile capabilities for environment and UI pages."""
    from backend.training.core_registry import profile_payload

    # The first full runtime check imports torch, torchvision, and the Krea 2
    # dependency set. On Windows that can take several seconds, so never run it
    # on FastAPI's event-loop thread where it would stall realtime updates.
    payload = await asyncio.to_thread(profile_payload)
    return APIResponseSuccess(data=payload)


@router.post("/training/krea2/model-format")
async def krea2_model_format(request: Request):
    from backend.training.config.storage_paths import resolve_training_path
    from backend.training.execution.krea2_preflight import inspect_krea2_checkpoint_format

    payload, error = await _read_json_object(request)
    if error:
        return error
    path = payload.get("path")
    if not isinstance(path, str) or not path.strip():
        return APIResponseFail(
            message="Model path required / 请指定模型路径",
            data={"errorCode": "trainingModelPathRequired", "errorParams": {}},
        )
    result = await asyncio.to_thread(inspect_krea2_checkpoint_format, resolve_training_path(path.strip()))
    return APIResponseSuccess(data=result)


@router.post("/training/krea2/cache-status")
async def krea2_cache_status(request: Request):
    from backend.training.cache.krea2_cache import get_krea2_cache_status
    from backend.training.config.krea2_options import KREA2_PROFILE_ID
    from backend.training.core_registry import TrainingProfileError, resolve_training_profile

    config, error = await _read_json_object(request)
    if error:
        return error
    try:
        profile = resolve_training_profile(config)
    except TrainingProfileError as exc:
        return _profile_error_response(exc, config)
    if profile.id != KREA2_PROFILE_ID:
        return APIResponseFail(
            message="Krea 2 profile required / 此接口仅支持 Krea 2 配置档",
            data={"errorCode": "trainingKrea2ProfileRequired", "errorParams": {}},
        )
    return APIResponseSuccess(data=await asyncio.to_thread(get_krea2_cache_status, config))


@router.post("/training/krea2/cache")
async def create_krea2_cache(request: Request):
    """Start the required latent and Qwen3-VL cache pipeline as one task."""
    config, error = await _read_json_object(request)
    if error:
        return error
    return await _prepare_training(_lazy("launch_krea2").prepare_cache, config)


@router.post("/run")
async def create_toml_file(request: Request):
    config, error = await _read_json_object(request)
    if error:
        return error
    return await _prepare_training(_lazy("launch").prepare_run, config)


@router.post("/run_script")
async def run_vendor_script(request: Request):
    options = await request.json()
    script_name = options.pop("script_name", None)
    if script_name not in available_scripts:
        return APIResponseFail(
            message=f"Unknown script / 未登记的脚本: {script_name}",
            data={"errorCode": "invalidConfig", "errorParams": {}},
        )
    script_path = _constants.SD_SCRIPTS_DIR / script_name
    if not script_path.exists():
        return APIResponseFail(
            message=f"Script not found / 脚本不存在: {script_name}",
            data={"errorCode": "invalidConfig", "errorParams": {}},
        )
    lu = _lazy("launch_utils")
    cmd = [lu.python_bin, str(script_path)]
    for key, value in options.items():
        if value is not False:
            cmd.append(f"--{key}")
            if value is not True:
                cmd.append(str(value))

    async def run_claimed():
        try:
            await _settled_to_thread(lu.run, cmd)
        except (OSError, RuntimeError):
            log.exception("Vendor script failed / 工具脚本运行失败")
        finally:
            tm.release_external(script_name)

    if not tm.claim_external(script_name):
        return APIResponseFail(message="Another task is active / 已有任务正在运行", data={"errorCode": "taskActive"})
    asyncio.create_task(run_claimed())
    return APIResponseSuccess()


@router.post("/training/te-cache/delete")
async def delete_te_cache_files(request: TeCacheDeleteRequest):
    """删除训练/正则数据集目录树下的 TE 输出缓存（各引擎 npz 后缀）。"""
    from backend.training.cache.rebuild import delete_te_cache

    deleted, errors = await asyncio.to_thread(delete_te_cache, request.dirs)
    if errors:
        return APIResponseFail(
            message="Failed to delete some cache files / 部分缓存文件删除失败:\n" + "\n".join(errors),
            data={"deleted": deleted, "errorCode": "trainingTeCacheDeleteFailed", "errorParams": {}},
        )
    log.info(f"[TE cache] deleted {deleted} cache file(s) / 已删除 {deleted} 个缓存文件")
    return APIResponseSuccess(data={"deleted": deleted})
