"""Record sample PNG parameters and sidecars without changing sampling or RNG state."""
from __future__ import annotations

from contextvars import ContextVar
import functools
import inspect
import json
import logging
import os
from pathlib import Path

from backend.monitor.sample_metadata import SCHEMA_VERSION, parse_sample_filename, sample_item_record, write_prepared_sample_batch
from tools.python_startup.import_hooks import watch_imports


logger = logging.getLogger(__name__)
_BATCH = ContextVar("anima_sample_batch", default=None)
_IMAGE = ContextVar("anima_sample_image", default=None)
_COUNTERS = {}
_FLAG = "_anima_sample_metadata_hook"


def _current_training_epoch(trainer_args, accelerator, steps, architecture):
    """Read the live trainer's shared epoch for a step trigger, or leave it unknown."""
    del accelerator, architecture
    if type(steps) is not int or steps <= 0:
        return None
    epoch = getattr(trainer_args, "_anima_preview_epoch", None)
    return epoch if type(epoch) is int and epoch > 0 else None


def record_parameters(*, verified=False, **params):
    """Called at the denoiser boundary, where effective CFG/seed are available."""
    image = _IMAGE.get()
    if image is not None:
        image["params"].update(params)
        image["verified"] |= verified


def _flush(batch):
    if batch["batch"]["expected"] is None or batch["batch"]["expected"] == 0:
        return
    try:
        write_prepared_sample_batch(batch["root"], batch["batch"], batch["items"], process_index=batch["rank"], num_processes=batch["processes"])
    except Exception:
        logger.warning("Sample metadata could not be saved / 无法保存采样参数记录", exc_info=True)


def _weight_identity(path):
    if not path:
        return None
    result = {"path": str(path)}
    try:
        stat = Path(path).stat()
        result.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    except OSError:
        pass
    return result


def _preview_settings(args, architecture, document=None):
    settings = {"architecture": architecture, "loras": [], "sampler": "euler", "scheduler": "native"}
    model = getattr(args, "pretrained_model_name_or_path", None)
    if model:
        settings["base_model"] = _weight_identity(model)
    config = os.environ.get("ANIMA_PREVIEW_LORAS_CONFIG")
    if document is not None or config:
        doc = document if document is not None else json.loads(Path(config).read_text(encoding="utf-8"))
        if doc.get("architecture") == architecture:
            settings.update(sampler=doc.get("sampler", "euler"), scheduler=doc.get("scheduler", "native"))
            settings["loras"] = [{**(_weight_identity(row.get("path")) or {}), "multiplier": row.get("multiplier", 1)} for row in doc.get("loras", []) if row.get("multiplier", 1) != 0]
    return settings


def _native_params(values, architecture):
    args = values["args"]
    prompt = values.get("prompt_dict", values.get("sample_parameter", {}))
    replacement = values.get("prompt_replacement")
    positive, negative = prompt.get("prompt", ""), prompt.get("negative_prompt", "")
    if replacement:
        positive = positive.replace(replacement[0], replacement[1])
        if negative:
            negative = negative.replace(replacement[0], replacement[1])
    params = {**_BATCH.get()["settings"], "prompt": positive, "negative_prompt": negative or "",
              "seed": prompt.get("seed"), "steps": prompt.get("sample_steps", 50 if architecture == "moss_image" else 30),
              "cfg_scale": prompt.get("scale", 3.0 if architecture == "moss_image" else 7.5),
              "flow_shift": prompt.get("flow_shift", 5.0 if architecture == "moss_image" else 3.0)}
    raw_enum = prompt.get("enum")
    is_manual = bool(prompt.get("_anima_manual"))
    preset_index = prompt.get("_anima_preset_index")
    if not (isinstance(preset_index, int) and not isinstance(preset_index, bool) and preset_index >= 0):
        preset_index = None
    record = {
        "params": params,
        "filename_index": raw_enum,
        "prompt_index": preset_index if is_manual else raw_enum,
        "prompt_label": prompt.get("name") or prompt.get("label"),
        "sample_origin": "manual" if is_manual else "scheduled",
        "verified": False,
    }
    if is_manual and preset_index is not None:
        record["source_prompt_index"] = preset_index
    return record


def _wrap_image(function, architecture):
    if getattr(function, "_anima_sample_image_metadata", False):
        return function
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        if _BATCH.get() is None:
            return function(*args, **kwargs)
        try:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            image = _native_params(bound.arguments, architecture)
        except Exception:
            logger.warning("Sample parameters could not be observed / 无法记录当前采样参数", exc_info=True)
            return function(*args, **kwargs)
        token = _IMAGE.set(image)
        try:
            return function(*args, **kwargs)
        finally:
            _IMAGE.reset(token)

    wrapped._anima_sample_image_metadata = True
    return wrapped


def _wrap_kernel(function, architecture):
    if getattr(function, "_anima_sample_kernel_metadata", False):
        return function
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        try:
            values = signature.bind(*args, **kwargs)
            values.apply_defaults()
            v = values.arguments
            scale = v.get("guidance_scale", 1)
            negative = v.get("neg_crossattn_emb") if architecture == "anima" else v.get("negative_embeds")
            cfg_enabled = negative is not None and (scale > 1 if architecture == "anima" else scale != 1)
            actual = {"width": v["width"], "height": v["height"], "steps": v["steps"], "cfg_scale": scale if cfg_enabled else 1.0}
            actual["flow_shift"] = v["flow_shift"]
            if architecture == "moss_image":
                actual["uncond_skip_layers"] = list(v["uncond_skip_layers"] or [])
            record_parameters(verified=True, **actual)
        except Exception:
            logger.warning("Effective sample parameters are unavailable / 无法记录实际采样参数", exc_info=True)
        return function(*args, **kwargs)

    wrapped._anima_sample_kernel_metadata = True
    return wrapped


def _sampling_due(args, epoch, steps, architecture="anima"):
    del architecture
    from library.sampling import should_sample_images
    return should_sample_images(args, epoch, steps)


def _wrap_batch(function, architecture):
    if getattr(function, "_anima_sample_batch_metadata", False):
        return function
    signature = inspect.signature(function)

    def prepare(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values, trainer_args = bound.arguments, bound.arguments["args"]
        if not _sampling_due(trainer_args, values["epoch"], values["steps"], architecture):
            return None
        from library import sampling
        if not sampling.has_sample_prompts(trainer_args):
            return None
        parameters = values.get("sample_parameters")
        accelerator = values["accelerator"]
        ordinal = _COUNTERS.get(architecture, 0) + 1
        _COUNTERS[architecture] = ordinal
        rank, processes = int(getattr(accelerator, "process_index", 0)), int(getattr(accelerator, "num_processes", 1))
        session = os.environ.get("ANIMA_SAMPLE_SESSION", "0")
        current_epoch = (_current_training_epoch(trainer_args, accelerator, values["steps"], architecture)
                         if values["epoch"] is None else None)
        return {"root": Path(trainer_args.output_dir).resolve(), "rank": rank, "processes": processes,
                "settings": _preview_settings(trainer_args, architecture, getattr(function, "_anima_preview_document", None)), "items": {},
                "batch": {"id": f"{os.environ.get('ANIMA_TASK_ID', 'training')}:{session}:{architecture}:{values['epoch']}:{values['steps']}:{ordinal}",
                          "order": int(session) // 1000 + ordinal, "step": values["steps"], "epoch": values["epoch"],
                          "current_epoch": current_epoch,
                          "expected": len(parameters) if parameters is not None else None, "status": "running"}}

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        if _BATCH.get() is not None:
            return function(*args, **kwargs)
        try:
            batch = prepare(*args, **kwargs)
        except Exception:
            logger.warning("Sampling batch could not be observed / 无法记录采样批次", exc_info=True)
            batch = None
        if batch is None:
            return function(*args, **kwargs)
        token = _BATCH.set(batch)
        _flush(batch)
        completed = False
        try:
            result = function(*args, **kwargs)
            completed = True
            return result
        finally:
            expected = batch["batch"]["expected"]
            local_expected = len(range(batch["rank"], expected, batch["processes"])) if expected is not None else None
            batch["batch"]["status"] = "complete" if completed and local_expected is not None and len(batch["items"]) >= local_expected else "failed"
            _flush(batch)
            _BATCH.reset(token)

    wrapped._anima_sample_batch_metadata = True
    return wrapped


def _sample_png_info(batch, item, existing=None):
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    if existing is not None:
        info.chunks.extend(existing.chunks)
    info.add_text("parameters", json.dumps(item["params"], ensure_ascii=False, allow_nan=False))
    payload = {"schema_version": SCHEMA_VERSION, **item,
               "batch": {key: batch["batch"].get(key) for key in ("id", "epoch", "current_epoch", "step")}}
    info.add_itxt("anima_sample", json.dumps(payload, ensure_ascii=False, allow_nan=False))
    return info


def _patch_save_and_loader(image_module, sampling_module=None):
    original = image_module.Image.save
    if not getattr(original, "_anima_sample_save_metadata", False):
        @functools.wraps(original)
        def save(image, fp, *args, **kwargs):
            batch, active = _BATCH.get(), _IMAGE.get()
            item = None
            options = kwargs
            if batch is not None and active is not None and isinstance(fp, (str, Path)):
                try:
                    path = Path(fp).resolve()
                    parsed = parse_sample_filename(path.name, frame_suffix=False)
                    if parsed and path.is_relative_to(batch["root"]) and parsed["prompt_index"] == active["filename_index"]:
                        params = {**active["params"], "width": image.size[0], "height": image.size[1]}
                        # A negative seed is a request for randomization, never an actual seed.
                        if parsed["seed"] is not None and parsed["seed"] >= 0:
                            params["seed"] = parsed["seed"]
                        if not isinstance(params.get("seed"), int) or params["seed"] < 0:
                            params["seed"] = None
                        item = {
                            "params": params, "prompt_index": active["prompt_index"], "prompt_label": active["prompt_label"],
                            "sample_origin": active["sample_origin"], "params_complete": active["verified"]}
                        if "source_prompt_index" in active:
                            item["source_prompt_index"] = active["source_prompt_index"]
                except Exception:
                    logger.warning("Sample save parameters are unavailable / 无法记录当前样图的保存参数", exc_info=True)
            if item is not None:
                image_format = kwargs.get("format") or (args[0] if args else None)
                is_png = str(image_format).upper() == "PNG" if image_format else path.suffix.lower() == ".png"
                if is_png:
                    try:
                        options = {**kwargs, "pnginfo": _sample_png_info(batch, item, kwargs.get("pnginfo"))}
                    except Exception:
                        # Metadata observation must not prevent the original save.
                        logger.warning("Sample PNG metadata is unavailable / 无法写入样图 PNG 参数", exc_info=True)
            result = original(image, fp, *args, **options)
            if item is not None:
                try:
                    batch["items"][path.relative_to(batch["root"]).as_posix()] = sample_item_record(path, item)
                    _flush(batch)
                except Exception:
                    logger.warning("Saved sample metadata is unavailable / 无法记录已保存样图的参数", exc_info=True)
            return result
        save._anima_sample_save_metadata = True
        image_module.Image.save = save
    if sampling_module is not None:
        loader = sampling_module.get_sample_prompts
        if not getattr(loader, "_anima_sample_loader_metadata", False):
            @functools.wraps(loader)
            def load(*args, **kwargs):
                prompts = loader(*args, **kwargs)
                batch = _BATCH.get()
                if batch is not None:
                    batch["batch"]["expected"] = len(prompts)
                    _flush(batch)
                return prompts
            load._anima_sample_loader_metadata = True
            sampling_module.get_sample_prompts = load


def install_import_hook():
    """Install only in explicitly enabled sd-scripts training child processes."""
    from backend.training.preview.compat import MODULES

    targets = {name: arch for arch, name in MODULES.items()}
    arch = os.environ.get("ANIMA_TRAIN_ARCH")
    if arch:
        targets = {name: value for name, value in targets.items() if value == arch}
    if not targets:
        return

    def patch(name, module):
        architecture = targets[name]
        # Install after preview LoRA so its wrapper still sees the vendor globals.
        if os.environ.get("ANIMA_PREVIEW_LORAS_CONFIG"):
            candidate = getattr(module, "sample_images", None)
            if callable(candidate) and not getattr(candidate, "_anima_preview_loras", False):
                return False
        # Probe all interfaces before mutation. An incompatible target is attempted once.
        try:
            kernel = "do_sample" if architecture == "anima" else "generate_latents"
            batch_wrapper = _wrap_batch(module.sample_images, architecture)
            image_wrapper = _wrap_image(module._sample_image_inference, architecture)
            kernel_wrapper = _wrap_kernel(getattr(module, kernel), architecture)
            if not callable(module.Image.Image.save) or not callable(module.sampling.get_sample_prompts):
                raise TypeError("Sample save/loader interface changed")
            module.sample_images = batch_wrapper
            module._sample_image_inference = image_wrapper
            setattr(module, kernel, kernel_wrapper)
            _patch_save_and_loader(module.Image, module.sampling)
        except Exception:
            logger.warning("Sample metadata hook is unavailable / 采样参数记录未能启用: %s", name, exc_info=True)

    watch_imports(_FLAG, targets, patch)
