"""
Anima Backend — 训练进程管理器

负责训练子进程的启动、环境隔离、端口检测。
解耦 backend 与 sd-scripts 的直接 import 依赖。
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.machinery import PathFinder
from pathlib import Path
from typing import Any, Callable, Optional

from backend.log import log
from backend.tasks import Task
from backend.constants import CACHE_DIR, REPO_ROOT
from backend.monitor.snapshot import save_config_snapshot
from backend.monitor.run_registry import read_run_config
from backend.training.core_registry import PROFILES, engine_pythonpaths, get_engine
from backend.utils.accelerator import (
    get_accelerator_capabilities,
    is_rocm_backend,
    preferred_discrete_gpu_indices,
)
from backend.utils.file_io import read_log_tail


def _available_lycoris_backends() -> tuple[str, ...]:
    """Mirror dispatch._installed for a fresh training process, without caching imports in the GUI."""
    available = [name for name in ("triton", "tilelang") if PathFinder.find_spec(name) is not None]
    if os.environ.get("TORCHDYNAMO_DISABLE", "0") in ("0", "", "false") and PathFinder.find_spec("torch"):
        available.append("compile")
    return (*available, "torch")


def _lycoris_backend_message(requested: str, available: tuple[str, ...]) -> str:
    return (
        f"LyCORIS kernel backend '{requested}' is not installed in this environment "
        f"({', '.join(available)}); falling back to auto / "
        f"LyCORIS 内核后端 {requested} 在当前环境不可用（可用: {', '.join(available)}），已回退 auto"
    )


def detect_lycoris_kernel_backend(requested: str) -> tuple[str, str]:
    """
    探测并回退 LyCORIS 融合内核后端。

    返回 (actual_backend, warning_message)。ROCm 下强制返回 torch 以绕开
    vendor/lycoris/kernels/dispatch.py 把 AMD gfx 误判为 sm_80+ 与 tilelang
    硬编码 sm_XY 的崩溃坑；CUDA 下 auto 恒可用，不做探测。
    """
    try:
        rocm = is_rocm_backend()
    except Exception:
        rocm = False
    if rocm:
        req = (requested or "auto").strip()
        if req in ("", "auto", "torch"):
            return "torch", ""
        msg = (
            f"LyCORIS kernel backend '{req}' is not supported on AMD ROCm; "
            f"falling back to 'torch' / "
            f"AMD ROCm 后端不支持 LyCORIS 内核后端 {req}，已强制回退为 torch"
        )
        log.warning(msg)
        return "torch", msg

    if not requested or requested == "auto":
        return "auto", ""
    try:
        available = _available_lycoris_backends()
    except Exception as e:
        log.warning(f"[LyCORIS kernel] backend probe failed / 内核后端探测失败: {e}")
        return requested, ""
    if requested in available:
        return requested, ""
    msg = _lycoris_backend_message(requested, available)
    log.warning(msg)
    return "auto", msg


def _build_train_env(
    artifact_dir: str,
    task_id: str,
    run_dir: str | None = None,
    engine_id: str = "sd_scripts",
    trainer_file: str = "",
    profile_id: str = "",
) -> dict:
    """构建训练子进程的环境变量"""
    env = os.environ.copy()
    engine = get_engine(engine_id)

    # 防止系统 site-packages 污染
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["ANIMA_ENABLE_FLASH_ATTN"] = "0"
    # Training output is a file, even when the launcher forces terminal colors.
    env["TTY_COMPATIBLE"] = "0"
    env["PYTHONWARNINGS"] = (
        "ignore::FutureWarning,ignore::UserWarning,"
        "ignore:invalid escape sequence:SyntaxWarning"
    )
    env["ACCELERATE_DISABLE_RICH"] = "1"

    # 训练输出目录（锁文件放在本地 CACHE_DIR/locks，避免 FUSE/网盘不支持 flock）
    locks_dir = CACHE_DIR / "locks"
    locks_dir.mkdir(parents=True, exist_ok=True)
    env["ANIMA_OUTPUT_DIR"] = artifact_dir
    env["ANIMA_RUN_DIR"] = run_dir or artifact_dir
    env["ANIMA_TRAIN_LOG_LOCK"] = str((locks_dir / f"{task_id}.lock").resolve())
    env["ANIMA_TASK_ID"] = task_id
    env["ANIMA_TRAIN_ENGINE"] = engine_id
    resolved_profile = PROFILES.get(profile_id) if profile_id else None
    env["ANIMA_TRAIN_ARCH"] = (
        resolved_profile.group
        if resolved_profile is not None
        else next((p.group for p in PROFILES.values() if Path(p.trainer_file).name == Path(trainer_file).name), "")
    )
    env["ANIMA_SAMPLE_METADATA"] = "1"
    env["ANIMA_SAMPLE_SESSION"] = str(time.time_ns())
    env["ANIMA_TENSORBOARD_DIR"] = str((Path(run_dir or artifact_dir) / "log").resolve())
    from backend.training.config.metrics_config import training_metrics_environment

    # Per-run form choices override inherited process flags. Old configs and
    # cache jobs have no switches, so all optional diagnostics start disabled.
    env.update(training_metrics_environment({}))
    repo_root = str(REPO_ROOT)
    vendor_root = str(REPO_ROOT / "vendor")
    existing_pypath = env.get("PYTHONPATH", "")
    startup_hooks = str(REPO_ROOT / "tools" / "python_startup")

    if engine.uses_sd_scripts_hooks:
        env["LORA_SCRIPTS_TRUE_LR_LOGGING"] = "1"
        # sd-scripts needs the startup hook and vendored LyCORIS package.
        new_paths = [startup_hooks, vendor_root, repo_root]
    else:
        # Built-in ameCORE uses repo_root ahead of vendor_root (which stays available for lycoris)
        # and writes TB/LR/run-control natively without sd-scripts monkey patches.
        env.pop("LORA_SCRIPTS_TRUE_LR_LOGGING", None)
        new_paths = [str(path) for path in engine_pythonpaths(engine_id)] + [startup_hooks, repo_root, vendor_root]

    if engine.uses_sd_scripts_hooks and Path(trainer_file).name == "moss_image_train_network.py":
        from tools.moss_acceleration import training_pythonpath

        if moss_site := training_pythonpath():
            new_paths.append(moss_site)

    for p in existing_pypath.split(os.pathsep):
        if not p or p == vendor_root or p in new_paths:
            continue
        new_paths.append(p)
    env["PYTHONPATH"] = os.pathsep.join(new_paths)

    # Tokenizers' thread pool is unsafe to inherit through DataLoader fork.
    # Disable its internal parallelism by default, preserving explicit overrides.
    if "TOKENIZERS_PARALLELISM" not in env:
        env["TOKENIZERS_PARALLELISM"] = "false"

    # Windows ROCm requires enabling experimental AOTriton for flash/memory-efficient SDPA.
    try:
        if sys.platform == "win32" and is_rocm_backend():
            env.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    except Exception:
        pass

    return env


def _ensure_train_hf_endpoint(env: dict[str, str]) -> dict[str, str]:
    """Resolve HF_ENDPOINT off the event loop before launching a training subprocess."""
    from tools.network_mirror import apply_hf_endpoint_env

    return apply_hf_endpoint_env(env)


def _get_trainer_script(trainer_file: str) -> Path:
    """解析训练脚本路径"""
    base = REPO_ROOT  # repo root
    script = base / trainer_file.lstrip("./")
    if not script.exists():
        raise FileNotFoundError(f"Training script not found / 训练脚本不存在: {script}")
    return script


def _resolve_gpu_selection(gpu_ids: Optional[list]) -> tuple[list[int], dict[str, str], dict | None]:
    from backend.training.execution.preparation import multi_gpu_capability_error

    try:
        accel_caps = get_accelerator_capabilities()
    except Exception:
        accel_caps = {}
    detected_gpus = accel_caps.get("gpus") or []

    validated_ids: list[int] = []
    if gpu_ids:
        try:
            if detected_gpus:
                device_count = len(detected_gpus)
            else:
                import torch
                device_count = torch.cuda.device_count()
            validated_ids = [int(g) for g in gpu_ids]
            if not all(0 <= g < device_count for g in validated_ids):
                raise ValueError(f"GPU ID out of range (available: 0-{device_count - 1})")
        except (ValueError, TypeError, ImportError) as e:
            log.error(f"Invalid GPU IDs / GPU ID 无效: {gpu_ids} — {e}")
            return [], {}, {"status": "error", "message": f"Invalid GPU IDs: {gpu_ids}"}

    is_rocm = accel_caps.get("backend") == "rocm"
    if error := multi_gpu_capability_error(validated_ids, accel_caps):
        return [], {}, {"status": "error", "message": error["message"]}

    if not validated_ids and is_rocm:
        if len(detected_gpus) > 1 and any(g.get("is_integrated") for g in detected_gpus):
            validated_ids = preferred_discrete_gpu_indices(detected_gpus)[:1]

    env_extra: dict[str, str] = {}
    if validated_ids:
        mask = (os.environ.get("HIP_VISIBLE_DEVICES") if is_rocm else None) or os.environ.get("CUDA_VISIBLE_DEVICES")
        visible = [token.strip() for token in mask.split(",")] if mask else []
        if visible and any(g >= len(visible) or not visible[g] for g in validated_ids):
            return [], {}, {"status": "error", "message": f"Invalid GPU IDs: {gpu_ids}"}
        vis = ",".join(visible[g] if visible else str(g) for g in validated_ids)
        env_extra = {"CUDA_VISIBLE_DEVICES": vis}
        if is_rocm:
            env_extra["HIP_VISIBLE_DEVICES"] = vis
        if len(validated_ids) > 1 and sys.platform == "win32":
            env_extra["USE_LIBUV"] = "0"
    return validated_ids, env_extra, None


def _build_train_command(
    engine, script, toml_path: str, validated_ids: list[int],
    *, cpu_threads: int, use_accelerate: bool, config_argument: str | None,
    extra_args: Optional[list], control_root: str | None,
) -> list[str]:
    args = [str(engine.python_executable or Path(sys.executable))]
    if use_accelerate:
        args.extend([
            "-m", "accelerate.commands.launch",
            "--num_cpu_threads_per_process", str(cpu_threads),
            "--quiet",
        ])
    if use_accelerate and len(validated_ids) > 1:
        args.extend(["--multi_gpu", "--num_processes", str(len(validated_ids))])
        if sys.platform == "win32":
            args.extend(["--rdzv_backend", "c10d"])
    if control_root and engine.uses_sd_scripts_hooks:
        args.append(str(Path(__file__).with_name("sd_scripts_entry.py")))
    args.append(str(script))
    if config_argument:
        args.extend([config_argument, toml_path])
    if extra_args:
        args.extend(extra_args)
    return args


def _settle_train_worker(
    task: Task, run_path: Path, log_file: Path, run_meta: dict,
    *, task_id: str, task_id_short: str, status: str, exit_code: int, error_msg: str,
    start_time: float, finalize_result, on_complete,
) -> None:
    validation_failed = False
    try:
        if finalize_result is not None:
            try:
                finalization_error = finalize_result(status)
            except Exception as exc:
                finalization_error = f"Task result finalization failed / 任务结果校验或结算失败: {exc}"
                log.exception("Failed to finalize task result / 无法结算任务结果")
            if finalization_error and status == "completed":
                status = "failed"
                validation_failed = True
                error_msg = finalization_error[:500]
                log.error("Task result validation failed / 任务结果校验失败 (task=%s): %s", task_id_short, error_msg)
                try:
                    with log_file.open("a", encoding="utf-8", errors="backslashreplace") as lf:
                        lf.write(f"\n{error_msg}\n")
                except OSError:
                    log.exception("Failed to append validation error / 无法追加校验错误日志")
        duration = time.time() - start_time
        try:
            _write_result_json(run_path, task_id, status, exit_code, error_msg, duration)
        except Exception:
            log.exception("Failed to record training result / 无法记录训练结果")
        if status not in ("completed", "stopped"):
            try:
                _write_error_tail(log_file, run_path, task_id_short)
            except Exception:
                log.exception("Failed to record training error tail / 无法记录训练错误日志")
        if on_complete:
            try:
                on_complete(status)
            except Exception as exc:
                log.warning("Training completion callback failed / 训练完成回调失败: %s", exc)
        _log_run_end(status, run_meta, duration, exit_code, task_id_short)
    finally:
        if task.control:
            task.control.close()
        lock_file = task.environ.get("ANIMA_TRAIN_LOG_LOCK")
        if lock_file:
            try:
                Path(lock_file).unlink(missing_ok=True)
            except OSError:
                pass
        task.complete_work(failed=validation_failed)


def run_train(
    toml_path: str,
    trainer_file: str = "./vendor/sd-scripts/sdxl_train_network.py",
    gpu_ids: Optional[list] = None,
    cpu_threads: int = 2,
    extra_args: Optional[list] = None,
    # output_dir 保留为旧调用兼容；新代码分别传 run_dir / artifact_dir。
    output_dir: str = "",
    run_dir: str = "",
    artifact_dir: str = "",
    output_base_dir: str = "",
    preview_enabled: bool | None = None,
    engine_id: str = "sd_scripts",
    config_argument: str | None = "--config_file",
    use_accelerate: bool = True,
    run_metadata: Optional[dict[str, Any]] = None,
    on_complete: Optional[Callable[[str], None]] = None,
    extra_env: Optional[dict[str, str]] = None,
    *,
    reserved_task: Task,
    finalize_result: Optional[Callable[[str], str | None]] = None,
) -> dict:
    """
    启动训练子进程。

    返回: {"status": "success", "data": {"task_id": ...}}
    finalize_result 在写入结果前结算业务产物，返回失败原因或 None；不覆盖进程失败和终止状态。
    """
    script = _get_trainer_script(trainer_file)
    engine = get_engine(engine_id)
    if engine.python_executable is not None and not engine.python_executable.is_file():
        launcher = "start.bat" if sys.platform == "win32" else "start.sh"
        return {
            "status": "error",
            "message": (
                f"Training runtime is not installed / 训练核心运行环境未安装: "
                f"{engine.python_executable}. Please run {launcher} to provision the {engine.label} core."
            ),
        }

    # 内部运行目录保存日志/配置/TB；产物目录保存模型/断点/sample。
    control_dir = run_dir or output_dir or str(Path(toml_path).parent.parent / "output")
    artifacts_dir = artifact_dir or output_dir or control_dir

    # ── 1. GPU 校验 & 构建命令 ──────────────────────────
    validated_ids, env_extra, gpu_error = _resolve_gpu_selection(gpu_ids)
    if gpu_error:
        return gpu_error
    control_root = (extra_env or {}).get("ANIMA_RUN_CONTROL_DIR")
    args = _build_train_command(
        engine, script, toml_path, validated_ids,
        cpu_threads=cpu_threads, use_accelerate=use_accelerate,
        config_argument=config_argument, extra_args=extra_args, control_root=control_root,
    )

    # The route owns the reservation until the worker is successfully scheduled.
    try:
        reserved_task.configure_reserved(args)
    except RuntimeError as exc:
        return {"status": "error", "message": str(exc)}
    task = reserved_task
    if control_root:
        from backend.monitor.run_control import TrainingControl
        task.control = TrainingControl(Path(control_root), len(validated_ids) > 1)

    task_id = task.task_id
    task_id_short = task_id[:8]

    def _cleanup_control() -> None:
        if task.control:
            task.control.close()
            task.control = None

    try:
        profile_id = str((run_metadata or {}).get("profile_id") or "")
        env = _build_train_env(
            artifact_dir=artifacts_dir,
            task_id=task_id,
            run_dir=control_dir,
            engine_id=engine_id,
            trainer_file=trainer_file,
            profile_id=profile_id,
        )
        env.update(env_extra)
        explicit_hf_endpoint = bool(extra_env and "HF_ENDPOINT" in extra_env)
        if extra_env:
            env.update(extra_env)
        task.environ = env  # 更新 task 的环境变量

        # 日志文件放在运行文件夹内
        run_path = Path(control_dir)
        run_path.mkdir(parents=True, exist_ok=True)
        log_file = run_path / f"train_{task_id_short}.log"
        run_meta = _read_run_meta(run_path, trainer_file, profile_id=profile_id)
    except Exception as exc:
        _cleanup_control()
        log.exception("Failed to prepare training launcher / 训练启动器准备失败")
        return {"status": "error", "message": f"Failed to prepare training launcher / 训练启动器准备失败: {exc}"}

    # Save task metadata into run directory (task_id ↔ run_dir mapping) after env setup succeeds.
    try:
        metadata = {
            "trainer_file": trainer_file,
            "gpu_ids": gpu_ids,
            "output_dir": artifacts_dir,
            "preview_enabled": preview_enabled,
            "log_timestep_loss": (extra_env or {}).get("ANIMA_TRAIN_METRICS_TIMESTEP_LOSS") == "1",
            "engine_id": engine_id,
        }
        if run_metadata:
            metadata.update(run_metadata)
        save_config_snapshot(
            task_id,
            toml_path,
            run_dir=control_dir,
            artifact_dir=artifacts_dir,
            output_base_dir=output_base_dir or str(Path(artifacts_dir).parent),
            extra_info=metadata,
        )
    except Exception as e:
        _cleanup_control()
        log.error(f"Failed to save task metadata / 保存任务元数据失败: {e}")
        return {
            "status": "error",
            "message": f"Failed to initialize training monitoring / 初始化训练监控失败: {e}",
        }

    def _run():
        start_time = time.time()
        exit_code = -1
        status = "error"
        error_msg = ""

        try:
            if not explicit_hf_endpoint:
                task.environ = _ensure_train_hf_endpoint(task.environ)
            if task.stop_requested:
                status = "terminated"
                error_msg = "Training terminated / 训练已终止"
            else:
                # 打开日志文件用于捕获 stdout
                with open(log_file, "w", encoding="utf-8", errors="backslashreplace", buffering=1) as lf:
                    task.execute(stdout_file=lf)
                    result = task.communicate()
                    exit_code = result.returncode
                    if task.stop_requested:
                        status = "terminated"
                        error_msg = "Training terminated / 训练已终止"
                    elif result.returncode != 0:
                        status = "failed"
                        error_msg = f"exit code {result.returncode}"
                    else:
                        status = "completed"
                        if task.control and task.control.stopped_at_exit():
                            status = "stopped"
                            task.stopped_at_step = True
        except subprocess.TimeoutExpired:
            status = "timeout"
            error_msg = "Training timed out / 训练超时"
        except Exception as e:
            if task.stop_requested:
                status = "terminated"
                error_msg = "Training terminated / 训练已终止"
            else:
                status = "error"
                error_msg = str(e)[:500]
                log.debug(
                    "Training exception / 训练异常 (task=%s): %s",
                    task_id_short, e, exc_info=True,
                )
        _settle_train_worker(
            task, run_path, log_file, run_meta,
            task_id=task_id, task_id_short=task_id_short,
            status=status, exit_code=exit_code, error_msg=error_msg,
            start_time=start_time, finalize_result=finalize_result, on_complete=on_complete,
        )

    try:
        task_handle = asyncio.get_running_loop().run_in_executor(None, _run)
    except Exception as exc:
        _cleanup_control()
        return {"status": "error", "message": f"Failed to schedule training / 无法调度训练: {exc}"}
    def _report_launcher_failure(future):
        if future.cancelled():
            return  # The worker thread may still be running and owns settlement.
        error = future.exception()
        if error is not None:
            log.error("Training background task crashed / 后台训练任务异常: %s", error)

    try:
        task_handle.add_done_callback(_report_launcher_failure)
        _log_run_start(run_meta, task_id_short, Path(artifacts_dir))
    except Exception:
        # Scheduling succeeded: the worker now owns settlement even if reporting fails.
        log.exception("Failed to report training start / 无法记录训练启动")

    return {
        "status": "success",
        "message": "Training started / 训练已启动",
        "data": {
            "task_id": task_id,
            "run_dir": str(run_path),
            "artifact_dir": str(Path(artifacts_dir)),
            "engine_id": engine_id,
        },
    }


def detect_attention_backend(requested: str) -> tuple[str, str]:
    """
    检测并自动降级 attention backend。

    返回: (actual_backend, warning_message)
    """
    if requested in ("torch", "sdpa"):
        return "torch", ""
    try:
        rocm = is_rocm_backend()
    except Exception:
        rocm = False
    if requested == "flash":
        if rocm:
            return (
                "torch",
                "FlashAttention is not supported on AMD ROCm; please use built-in SDPA / "
                "AMD ROCm 后端不支持 FlashAttention，请改用内置 SDPA",
            )
        from tools.flash_attention import package_version

        if not package_version("flash-attn"):
            return "torch", "FlashAttention is not installed. Install it in Environment first / FlashAttention 未安装，请先在环境管理中安装"
        return "flash", ""
    if requested == "xformers" and rocm:
        msg = (
            "xformers is not supported on AMD ROCm; falling back to torch SDPA / "
            "AMD ROCm 后端不支持 xformers，已自动降级为 torch SDPA"
        )
        log.warning(msg)
        return "torch", msg

    if requested == "xformers":
        # Python caches successful imports. Retry failures after an in-app install.
        try:
            import xformers  # noqa: F401
            return requested, ""
        except Exception:
            pass
        msg = "xformers not available / xformers 不可用; falling back to torch SDPA / 降级为 torch SDPA"
        log.warning(msg)
        return "torch", msg

    return requested, ""


def _write_result_json(
    run_dir: Path,
    task_id: str,
    status: str,
    exit_code: int,
    error_msg: str,
    duration_sec: float,
) -> None:
    """写入结构化训练结果文件"""
    try:
        total_seconds = max(0, int(duration_sec))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        duration_str = f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"
        result = {
            "task_id": task_id,
            "status": status,
            "exit_code": exit_code,
            "duration_sec": round(duration_sec, 1),
            "duration_str": duration_str,
            "ended_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "error": error_msg if error_msg else None,
        }
        result_path = run_dir / "result.json"
        from backend.utils.file_io import atomic_write_json
        from backend.monitor.history import invalidate_history_cache
        atomic_write_json(result_path, result)
        invalidate_history_cache()
    except OSError as e:
        log.warning(f"Failed to write result.json / 写入失败: {e}")


def _write_error_tail(log_file: Path, run_dir: Path, task_id_short: str) -> None:
    """训练失败时，从日志中提取最后 50 行写入 error.log（只读尾部 ~10KB，避免加载整个文件）"""
    try:
        if not log_file.exists():
            return
        text = read_log_tail(log_file, 10_240).decode("utf-8", errors="backslashreplace")
        error_path = run_dir / "error.log"
        error_path.write_text("\n".join(text.split("\n")[-50:]), encoding="utf-8", newline="")
        log.info(f"Error log written / 错误日志已写入: {error_path.name} (task={task_id_short})")
    except OSError as e:
        log.warning(f"Failed to write error.log / 写入失败: {e}")


# ── 控制台启动/结束简短信息辅助 ──────────────────────────────

def _read_run_meta(run_dir: Path, trainer_file: str, profile_id: str = "") -> dict:
    """从 run 目录的 config.toml 读取关键元信息（用于控制台简短日志）。

    返回 {"output_name", "model", "train_type", "epochs", "total_steps"}；
    读取失败时返回空字段，不抛异常。
    """
    meta = {"output_name": "", "model": "", "train_type": "", "epochs": "", "total_steps": ""}
    config = read_run_config(run_dir)
    # 优先按显式 profile_id 或配置中的 model_train_type / profile_id / arch 识别，
    # 缺失时再回退到 trainer_file 推断以保持向后兼容。
    train_type = (
        str(profile_id or "").strip()
        or str(config.get("model_train_type") or "").strip()
        or str(config.get("profile_id") or "").strip()
    )
    if not train_type and config.get("arch"):
        arch = str(config["arch"]).strip()
        train_type = next((p.id for p in PROFILES.values() if p.group == arch), "")
    if not train_type:
        if "moss_image" in trainer_file:
            train_type = "moss-image-lora"
        elif "anima" in trainer_file:
            train_type = "anima-lora"
        elif "sdxl" in trainer_file:
            train_type = "sdxl-lora"
        elif "krea2" in trainer_file:
            train_type = "krea2-lora"
        else:
            matches = [
                p.id for p in PROFILES.values()
                if Path(p.trainer_file).name == Path(trainer_file).name
            ]
            if len(matches) == 1:
                train_type = matches[0]
    meta["train_type"] = train_type
    model = config.get("pretrained_model_name_or_path")
    if model:
        meta["model"] = Path(str(model).replace("\\", "/")).name
    for key, field in (("output_name", "output_name"), ("max_train_epochs", "epochs"),
                       ("max_train_steps", "total_steps")):
        if key in config:
            meta[field] = str(config[key])
    return meta


def _fmt_duration(seconds: float) -> str:
    """格式化时长为紧凑形式：3m 17s / 45s / 1h 2m"""
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60}s"
    return f"{s // 3600}h {(s % 3600) // 60}m"


def _log_run_start(meta: dict, task_id_short: str, run_dir: Path) -> None:
    """训练开始：控制台输出带元信息的简短行（时间戳由 rich handler 自动附加）。"""
    parts = []
    if meta.get("output_name"):
        parts.append(meta["output_name"])
    if meta.get("train_type"):
        parts.append(f"({meta['train_type']})")
    if meta.get("model"):
        parts.append(f"model {meta['model']}")
    # 输出目录用相对项目根的形式（更简短）
    try:
        rel = str(run_dir).replace("\\", "/")
        # 取 output/ 之后的部分
        if "/output/" in rel:
            rel = "output/" + rel.split("/output/", 1)[1]
        parts.append(f"output {rel}")
    except Exception:
        pass
    parts.append(f"task={task_id_short}")
    detail = " · ".join(parts) if parts else f"task={task_id_short}"
    log.info(f"Training started / 训练已启动: {detail}")


def _log_run_end(status: str, meta: dict, duration: float, exit_code: int, task_id_short: str) -> None:
    """训练结束：控制台输出带时长/步数/退出码的简短行。"""
    dur = _fmt_duration(duration)
    name = meta.get("output_name") or f"task={task_id_short}"
    if status == "completed":
        step_info = ""
        if meta.get("total_steps"):
            step_info = f" · {meta['total_steps']}/{meta['total_steps']} steps"
        elif meta.get("epochs"):
            step_info = f" · {meta['epochs']} epochs"
        log.info(f"Training completed / 训练完成: {name} · elapsed {dur}{step_info} · exit {exit_code}")
    elif status in ("stopped", "terminated"):
        log.info(f"Training stopped / 训练已停止: {name} · {status} · elapsed {dur}")
    elif status == "timeout":
        log.error(f"Training timed out / 训练超时: {name} · elapsed {dur} · task={task_id_short}")
    else:
        # failed / error
        log.error(f"Training failed / 训练失败: {name} · elapsed {dur} · exit {exit_code} · details in error.log / 详见 error.log · task={task_id_short}")
