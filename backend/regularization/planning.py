"""Read-only input scan and deterministic, reviewable generation plans."""
import hashlib
import json
import math
import re
import secrets
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.constants import (
    DEFAULT_ANIMA_DIT,
    DEFAULT_ANIMA_TEXT_ENCODER,
    DEFAULT_ANIMA_VAE,
    resolve_project_path,
)
from backend.training.config.anima_blocks import validate_anima_block_limits
from backend.utils.devices import default_gpu_index
from backend.utils.image_formats import BASE_IMAGE_EXTENSIONS
from . import storage


class Settings(BaseModel):
    model_config = ConfigDict(validate_default=True, extra="forbid")
    source_dir: str = "./train"
    model_type: Literal["anima", "sdxl"] = "anima"
    checkpoint: str = ""
    sdxl_vae: str = ""
    dit: str = DEFAULT_ANIMA_DIT
    text_encoder: str = DEFAULT_ANIMA_TEXT_ENCODER
    vae: str = DEFAULT_ANIMA_VAE
    ignore_first: int = Field(0, ge=0, le=10000)
    exclude_tags: str = ""
    caption_candidate: Literal["", "first_line", "original", "long", "medium", "short"] = ""
    extra_positive: str = ""
    negative: str = ""
    per_image: int = Field(1, ge=1, le=1000)
    expand_repeats: bool = False
    seed: int = Field(-1, ge=-1, le=2**63 - 1)
    sampler: Literal["euler", "euler_a", "heun", "dpmpp_2m", "dpmpp_2m_sde", "er_sde"] = "euler_a"
    scheduler: Literal["simple", "normal", "sgm_uniform", "beta", "karras", "exponential", "flux2", "linear"] = "simple"
    steps: int = Field(32, ge=1, le=1000)
    cfg: float = Field(4, ge=0, le=100)
    flow_shift: float = Field(3, ge=.01, le=100)
    size_mode: Literal["auto", "bucket", "fixed"] = "auto"
    width: int = Field(1024, ge=32, le=4096, multiple_of=32)
    height: int = Field(1024, ge=32, le=4096, multiple_of=32)
    resolution: str = "1024,1024"
    enable_bucket: bool = True
    bucket_no_upscale: bool = False
    min_bucket_reso: int = Field(256, ge=16, le=4096)
    max_bucket_reso: int = Field(2048, ge=32, le=4096)
    bucket_reso_steps: int = Field(64, ge=16, le=512, multiple_of=16)
    memory_mode: Literal["auto", "manual"] = "auto"
    precision: Literal["bf16", "fp16"] = "bf16"
    blocks_to_swap: int = Field(0, ge=0)
    text_encoder_cpu: bool = True
    gpu_index: int = Field(default_factory=default_gpu_index, ge=0, le=31)

    @model_validator(mode="after")
    def validate_sdxl(self):
        if self.model_type == "sdxl":
            if self.sampler == "er_sde" or self.scheduler not in {"normal", "karras", "exponential"}:
                raise ValueError("SDXL supports Euler/Euler ancestral/Heun/DPM++ with normal, karras or exponential schedules / SDXL 请使用兼容的采样器和调度器")
            if self.sampler == "euler_a" and self.scheduler != "normal":
                raise ValueError("SDXL Euler ancestral requires normal schedule / SDXL Euler ancestral 请使用 normal 调度器")
            if self.memory_mode == "manual" and self.blocks_to_swap:
                raise ValueError("SDXL does not use Anima block swap / SDXL 不支持 Anima 块交换，请使用自动显存管理")
        return self


def metadata():
    defaults = Settings().model_dump()
    defaults["seed"] = str(defaults["seed"])
    return {"defaults": defaults, "fields": Settings.model_json_schema()["properties"]}


def resolve_input(value):
    return resolve_project_path(value)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def tag_key(tag):
    return re.sub(r"[\s_]+", "", tag).casefold()


def clean_caption(caption, ignore_first=0, exclude_tags=""):
    tags = [tag.strip() for tag in caption.split(",") if tag.strip()]
    excluded = {tag_key(tag) for tag in exclude_tags.split(",") if tag.strip()}
    return ", ".join(tag for tag in tags[ignore_first:] if tag_key(tag) not in excluded)


def actual_prompt(caption, extra):
    return ", ".join(part.strip().strip(",").strip() for part in (extra, caption) if part.strip().strip(",").strip())


def source_stamp(path):
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


class CaptionSelectionError(ValueError):
    """A source needs a user-selected caption or has invalid candidate data."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


# The reserved default marker is recognizable even when its name is invalid.
CANDIDATE_HEADER = re.compile(r"(.+?) # (original|long|medium|short)|---===--- #(?: .*)?")


def source_caption(text: str, candidate: str) -> tuple[str, bool]:
    """Read ordinary first-line captions or an explicitly selected named candidate.

    A first line matching the writer's exact ``separator # name`` header is
    potentially ambiguous with ordinary text. Require an explicit choice,
    including a first-line option for files which only resemble this format.
    """
    lines = text.lstrip("\ufeff").splitlines()
    first = lines[0] if lines else ""
    header = CANDIDATE_HEADER.fullmatch(first.strip())
    if header and not header.group(1):
        raise CaptionSelectionError("regularization_candidate_invalid", "Invalid caption candidate format / 标注候选格式无效")
    if not header:
        return first, False
    if not candidate:
        raise CaptionSelectionError("regularization_candidate_required", "Select a caption candidate / 请选择标注候选")
    separator = header.group(1)
    marker = separator + " # "
    names = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(marker):
            name = stripped[len(marker):].strip()
            if name not in {"original", "long", "medium", "short"} or name in names:
                raise CaptionSelectionError("regularization_candidate_invalid", "Invalid caption candidate format / 标注候选格式无效")
            names.append(name)
    if candidate == "first_line":
        # A default or repeated named header is unambiguously generated data;
        # never train on that header even if this option was chosen for another
        # ambiguous ordinary caption in the same dataset.
        if separator == "---===---" or len(names) > 1:
            raise CaptionSelectionError("regularization_candidate_not_plain", "Select a named caption candidate / 此文件需要选择具名标注候选")
        return first, True
    from backend.tagger.captioning import parse_caption_text
    sections = parse_caption_text(text, separator)
    selected = sections.get(candidate, "").strip()
    if not selected:
        raise CaptionSelectionError("regularization_candidate_missing", "Selected caption candidate is missing or empty / 所选标注候选缺失或为空")
    # Join all candidate lines with spaces to produce a single training caption.
    return " ".join(line.strip() for line in selected.splitlines()), True


def scan(settings: Settings, overrides=None):
    root = resolve_input(settings.source_dir)
    output_root = storage.OUTPUT_ROOT.resolve()
    if not root.is_dir() or root == root.parent:
        raise ValueError("Select a dataset directory / 请选择训练集目录")
    if root.is_relative_to(output_root):
        raise ValueError("Generated results cannot be source datasets / 不能使用本功能输出目录作为来源")
    overrides = overrides or {}
    bucket = None
    if settings.size_mode == "bucket":
        # Use precisely the same bucket selection as training, without loading models.
        from backend.training.datasets.step_estimator import _sd_dataset_helpers, _parse_resolution, _adjust_bucket_range
        BucketManager, _, _ = _sd_dataset_helpers()
        resolution = _parse_resolution(settings.resolution)
        if any(v < 32 or v > 4096 or v % 16 for v in resolution):
            raise ValueError("Training resolution must be a multiple of 16 / Anima 训练分辨率必须为 16 的倍数")
        if settings.enable_bucket:
            low, high = _adjust_bucket_range(resolution, settings.min_bucket_reso, settings.max_bucket_reso, settings.bucket_reso_steps)
            bucket = BucketManager(settings.bucket_no_upscale, resolution, low, high, settings.bucket_reso_steps)
            if not settings.bucket_no_upscale:
                bucket.make_buckets()
        else:
            bucket = BucketManager(False, resolution, None, None, None)
            bucket.set_predefined_resos([resolution])
    sources = []
    from backend.training.datasets.sd_dataset_config import _dreambooth_subsets
    subsets = _dreambooth_subsets(str(root), is_reg=False)
    # A training root uses the trainer's subset rules. A selected flat image
    # directory is also supported, but an explicitly disabled subset is not.
    if subsets or any(p.is_dir() and re.match(r"^-?\d+_", p.name) for p in root.iterdir()):
        scan_roots = [(Path(s["image_dir"]), s["num_repeats"]) for s in subsets]
    else:
        match = re.match(r"^(-?\d+)_", root.name)
        repeats = int(match[1]) if match else 1
        scan_roots = [(root, repeats)] if repeats > 0 else []
    paths = [(path, repeats) for directory, repeats in scan_roots for path in directory.iterdir()]
    for path, repeats in sorted(paths, key=lambda pair: str(pair[0]).casefold()):
        if path.suffix.lower() not in BASE_IMAGE_EXTENSIONS:
            continue
        if path.stem.casefold().endswith(("_mask", "_alpha", "_depth")):
            continue
        relative = path.relative_to(root)
        if any(p.casefold() in {"cache", "caches", "masks", "mask", "excluded", ".cache"} or p.startswith(".") for p in relative.parts[:-1]):
            continue
        if path.is_symlink() or not path.is_file():
            continue
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            continue
        if resolved.is_relative_to(output_root):
            continue
        item = {"source": str(path), "relative": relative.as_posix(), "repeats": repeats,
                "original_caption": "", "caption": "", "prompt": "", "reason": "", "stamp": source_stamp(path)}
        caption_path = path.with_suffix(".txt")
        try:
            raw = caption_path.read_bytes()
            item["caption_sha256"] = hashlib.sha256(raw).hexdigest()
            item["original_caption"], multi_candidate = source_caption(raw.decode("utf-8-sig"), settings.caption_candidate)
            if multi_candidate:
                item["multi_candidate"] = True
            caption = clean_caption(item["original_caption"], settings.ignore_first, settings.exclude_tags)
            if relative.as_posix() in overrides:
                caption = str(overrides[relative.as_posix()]).strip()
                if "\n" in caption or "\r" in caption:
                    raise ValueError("Caption must be a single line / 标签必须为一行")
            item["caption"] = caption
            if not caption:
                raise CaptionSelectionError("regularization_empty_caption", "Empty caption after cleaning / 清理后标签为空")
            from PIL import Image

            with Image.open(path) as image:
                w, h = image.size
                # Match the displayed orientation without decoding/resizing pixels.
                if image.getexif().get(274) in (5, 6, 7, 8):
                    w, h = h, w
            if settings.size_mode == "auto":
                # Log-ratio distance treats portrait and landscape symmetrically
                # and chooses the aspect ratio requiring the least crop.
                size = min(((1024, 1024), (832, 1216), (1216, 832)),
                           key=lambda size: abs(math.log((w / h) / (size[0] / size[1]))))
            else:
                size = bucket.select_bucket(w, h)[0] if bucket else (settings.width, settings.height)
            # No-upscale bucket selection can return a non-32 size on small inputs.
            item["width"], item["height"] = [max(32, int(v) // 32 * 32) for v in size]
            item["prompt"] = actual_prompt(caption, settings.extra_positive)
            item["count"] = settings.per_image * (repeats if settings.expand_repeats else 1)
        except FileNotFoundError:
            item["reason"] = "Missing caption txt / 缺少标签 txt"
            item["reason_code"] = "regularization_missing_caption"
        except CaptionSelectionError as exc:
            item["reason"] = str(exc)
            item["reason_code"] = exc.code
            if exc.code.startswith("regularization_candidate_"):
                item["multi_candidate"] = True
        except Exception as exc:
            item["reason"] = str(exc)
        sources.append(item)
    if not sources:
        raise ValueError("No source images found / 没有找到源图片")
    if sum(s.get("count", 0) for s in sources if not s["reason"]) > 100000:
        raise ValueError("Plan exceeds 100000 images / 单次计划超过 100000 张图片")
    return root, sources


def identity_source(source):
    # Presentation-only error codes must not change fingerprints of old runs.
    return {key: value for key, value in source.items() if key != "reason_code"}


def identity(settings, root, sources):
    config = settings.model_dump()
    # A selection cannot affect a set of ordinary captions. This applies to
    # the old source subset too when checking whether an existing run can grow.
    if not config["caption_candidate"] or not any(s.get("multi_candidate") for s in sources):
        config.pop("caption_candidate")
    config["source_dir"] = str(root)
    model_keys = ("checkpoint", "sdxl_vae") if settings.model_type == "sdxl" and settings.sdxl_vae.strip() else ("checkpoint",) if settings.model_type == "sdxl" else ("dit", "text_encoder", "vae")
    # Preserve fingerprints of existing Anima jobs.
    if settings.model_type == "anima":
        for key in ("model_type", "checkpoint", "sdxl_vae"):
            config.pop(key)
    for key in model_keys:
        path = resolve_input(config[key])
        if not path.is_file():
            raise ValueError(f"Model not found / 模型不存在: {path}")
        config[key] = str(path)
    if settings.model_type == "anima" and settings.memory_mode == "manual":
        validate_anima_block_limits(config["dit"], settings.blocks_to_swap)
    models = [source_stamp(Path(config[k])) for k in model_keys]
    return config, digest({"settings": config, "sources": [identity_source(s) for s in sources], "models": models})


def choose_output(root, fingerprint, new_round=False, *, settings=None, sources=None):
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", root.name).rstrip(". ") or "dataset"
    base = "reg_" + stem
    existing = []
    number = 1
    while True:
        key = base if number == 1 else f"{base}_{number}"
        target = storage.run_path(key)
        if not target.exists():
            return key, None, existing
        try:
            manifest = storage.read_manifest(target, readonly=True)
            existing.append({"run_key": key, "completed": sum(i["status"] == "completed" for i in manifest["items"]),
                             "source_dir": manifest["settings"]["source_dir"]})
            if not new_round and manifest.get("fingerprint") == fingerprint:
                return key, manifest, existing
            if not new_round and settings is not None and sources is not None:
                previous = manifest.get("sources", [])
                current = {s["relative"]: identity_source(s) for s in sources}
                # Only extend an unchanged plan. Recompute its identity to also
                # check model file revisions, including for legacy manifests.
                if (previous and all(current.get(s["relative"]) == identity_source(s) for s in previous)
                        and identity(settings, root, previous)[1] == manifest.get("fingerprint")):
                    return key, manifest, existing
        except (OSError, ValueError, KeyError):
            existing.append({"run_key": key, "completed": 0, "unrecognized": True})
        number += 1


def numbered_filename(stem, used, counters):
    key = stem.casefold()
    number = counters.get(key, 1)
    while f"{stem}_{number:03d}.png".casefold() in used:
        number += 1
    name = f"{stem}_{number:03d}.png"
    counters[key] = number + 1
    used.add(name.casefold())
    return name


def make_items(sources, seed):
    # Addition modulo 2**63 is injective over the bounded plan and stable across machines.
    items = []
    counts = Counter()
    for source in sources:
        if not source["reason"]:
            counts[Path(source["relative"]).stem.casefold()] += source["count"]
    # Reserve natural names first: variants of cat must not take cat_001.png
    # away from a different source actually named cat_001.jpg.
    used = {stem + ".png" for stem in counts}
    counters = {}
    for source in sources:
        if source["reason"]:
            continue
        for _ in range(source["count"]):
            index = len(items) + 1
            stem = Path(source["relative"]).stem
            filename = stem + ".png" if counts[stem.casefold()] == 1 else numbered_filename(stem, used, counters)
            items.append({"index": index, "source": source["source"], "relative": source["relative"],
                          "filename": filename,
                          "caption": source["caption"], "prompt": source["prompt"], "width": source["width"],
                          "height": source["height"], "seed": (seed + index * 6364136223846793005) % (2**63),
                          "status": "pending", "error": ""})
    return items


def extend_items(manifest, sources):
    """Append new sources without renaming or reseeding any saved result."""
    import copy
    items = copy.deepcopy(manifest["items"])
    previous = {s["relative"] for s in manifest["sources"]}
    additions = make_items([s for s in sources if s["relative"] not in previous], manifest["master_seed"])
    used = {storage.item_filename(item).casefold() for item in items}
    used.update(item["filename"].casefold() for item in additions)
    occupied = {storage.item_filename(item).casefold() for item in items}
    counters = {}
    index = max((item["index"] for item in items), default=0)
    for item in additions:
        index += 1
        if item["filename"].casefold() in occupied:
            item["filename"] = numbered_filename(Path(item["relative"]).stem, used, counters)
        occupied.add(item["filename"].casefold())
        item.update(index=index, seed=(manifest["master_seed"] + index * 6364136223846793005) % (2**63))
        items.append(item)
    return items


def random_seed():
    return secrets.randbelow(2**63)
