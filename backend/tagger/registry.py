"""Local model capabilities, presets, and snapshot downloader shared by the API and workspace UI."""
from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from backend.constants import DEFAULT_TAGGER_MODEL_ID, HF_CACHE_DIR
from backend.log import log
from backend.monitor.hardware import gpu_info
from backend.tagger.interrogators.base import CAMIE_THRESHOLD_PRESETS
from backend.tagger.interrogators.pixai import FILES, REPO_ID, REVISION
from backend.utils.downloader import download_hub_file, download_progress

DEFAULT_MODEL_ID = DEFAULT_TAGGER_MODEL_ID

# Verified 2026-12-21 against HF commit 9fe10addf9326e292da8a85a98ea74cd91b41771 and ModelScope master.
_PIXAI_FILE_SHA256: dict[str, str] = {
    "config.json": "f8a19b38661c37dc5fd519f2137be70f6f897972021b4ebc17b7d35a0e27b9dd",
    "preprocessor_config.json": "20451575e627950993de7b00641d5b263eceb3e7436e4ad518fea2411b60e49d",
    "tagger_pipeline.py": "3431279fdfff234f62664999fc1fe6bb20f1e8756f7435d0e165ebd4456f7fcd",
    "model.safetensors": "f29e475205cbcbc25b52a075840c7809d6215be15f45375113ba09c49bf90292",
}
_PIXAI_FILE_SIZES: dict[str, int] = {
    "config.json": 693_918,
    "preprocessor_config.json": 600,
    "tagger_pipeline.py": 43_696,
    "model.safetensors": 1_945_425_796,
}


@dataclass(frozen=True)
class TaggerModelSpec:
    id: str
    name: str
    engine: str
    family: str
    description: str
    download_bytes: int
    min_vram_gb: int | None
    supports_confidence: bool
    supports_categories: bool
    threshold_categories: tuple[str, ...]
    supports_character_toggle: bool
    supports_model_tag: bool
    repo_id: str
    files: tuple[str, ...]
    revision: str = "main"
    threshold_presets: dict[str, dict[str, float]] = field(default_factory=dict)
    ms_repo: str | None = None
    ms_revision: str = "master"
    file_sha256: dict[str, str] = field(default_factory=dict)
    file_sizes: dict[str, int] = field(default_factory=dict)


MODEL_SPECS: tuple[TaggerModelSpec, ...] = (
    TaggerModelSpec(
        "wd-eva02-large-tagger-v3", "WD EVA02 Large v3", "onnx", "tagger",
        "WD v3 EVA02-Large tagger for general, character, and rating tags",
        904_000_000, 2, True, True, (), True, False,
        repo_id="SmilingWolf/wd-eva02-large-tagger-v3", files=("model.onnx", "selected_tags.csv"),
    ),
    TaggerModelSpec(
        "wd-vit-large-tagger-v3", "WD ViT Large v3", "onnx", "tagger",
        "WD v3 ViT-Large tagger for classic WD14 ViT workflows",
        904_000_000, 2, True, True, (), True, False,
        repo_id="SmilingWolf/wd-vit-large-tagger-v3", files=("model.onnx", "selected_tags.csv"),
    ),
    TaggerModelSpec(
        "cl_tagger_1_02", "CL Tagger v1.02", "onnx", "tagger",
        "Anime tagger with 42,163 tags including quality and model categories",
        747_000_000, 2, True, True,
        ("general", "character", "copyright", "artist", "meta", "quality", "rating"), False, True,
        repo_id="cella110n/cl_tagger", files=("cl_tagger_1_02/model.onnx", "cl_tagger_1_02/tag_mapping.json"),
        threshold_presets={
            "macro": {
                "general": 0.35, "character": 0.6, "copyright": 0.35,
                "artist": 0.35, "meta": 0.35, "quality": 0.35, "rating": 0.35,
            },
            "micro": {
                "general": 0.45, "character": 0.7, "copyright": 0.45,
                "artist": 0.45, "meta": 0.45, "quality": 0.45, "rating": 0.45,
            },
        },
    ),
    TaggerModelSpec(
        "camie-tagger-v2", "Camie Tagger v2", "onnx", "tagger",
        "Danbooru 2024 ViT tagger with about 71K tags across seven confidence categories",
        733_000_000, 2, True, True,
        ("general", "character", "copyright", "artist", "meta", "year", "rating"), False, False,
        repo_id="Camais03/camie-tagger-v2", files=("camie-tagger-v2.onnx", "camie-tagger-v2-metadata.json"),
        threshold_presets=CAMIE_THRESHOLD_PRESETS,
    ),
    TaggerModelSpec(
        "pixai-tagger-v1.0", "PixAI Tagger v1.0", "pytorch", "tagger",
        "Developed by PixAI Labs at anime AI art platform PixAI; about 31,000 tags including characters, franchises and styles",
        1_950_000_000, None, True, True,
        ("general", "character", "copyright", "style", "meta", "rating"), False, False,
        repo_id=REPO_ID, files=FILES, revision=REVISION,
        threshold_presets={
            "macro": {
                "general": 0.17, "character": 0.27, "style": 0.15,
                "copyright": 0.24, "meta": 0.17, "rating": 0.41,
            },
            "micro": {
                "general": 0.34, "character": 0.37, "style": 0.19,
                "copyright": 0.46, "meta": 0.47, "rating": 0.43,
            },
        },
        ms_repo=REPO_ID,
        ms_revision="master",
        file_sha256=_PIXAI_FILE_SHA256,
        file_sizes=_PIXAI_FILE_SIZES,
    ),
)

MODEL_SPEC_BY_ID = {spec.id: spec for spec in MODEL_SPECS}
_MODEL_SPEC_BY_REPO = {spec.repo_id: spec for spec in MODEL_SPECS}
_WEIGHT_SUFFIXES = (".onnx", ".safetensors", ".bin", ".pt", ".pth")
_install_cache: dict[str, tuple[float, bool]] = {}


def _snapshot_path(repo_id: str, filename: str, cache_dir: Optional[str],
                   repo_type: str, revision: str = "main") -> Path:
    """构造与 hf_hub_download 一致的本地 snapshots 缓存路径。"""
    from huggingface_hub import constants
    from huggingface_hub.file_download import repo_folder_name
    cache = cache_dir or constants.HF_HUB_CACHE
    folder = repo_folder_name(repo_id=repo_id, repo_type=repo_type)
    return Path(cache) / folder / "snapshots" / revision / filename


def tagger_hub_download(
    repo_id: str,
    filename: str,
    cache_dir: Optional[str] = None,
    repo_type: str = "model",
    revision: str = "main",
) -> Path:
    """下载单个 Tagger 模型文件到本地 snapshots 布局，复用通用多源下载器与进度条。"""
    dest = _snapshot_path(repo_id, filename, cache_dir, repo_type, revision)
    if dest.is_file() and dest.stat().st_size > 0:
        log.info(f"[tagger-dl] {filename} already exists, skipping / 已存在，跳过下载")
        return dest

    spec = _MODEL_SPEC_BY_REPO.get(repo_id)
    expected_size = spec.file_sizes.get(filename) if spec else None
    expected_sha256 = spec.file_sha256.get(filename) if spec else None
    probe_speed = None if expected_size is not None else filename.lower().endswith(_WEIGHT_SUFFIXES)

    log.info(f"[tagger-dl] Downloading {filename} from {repo_id} / 正在下载")
    dest.parent.mkdir(parents=True, exist_ok=True)

    shared: dict = {}
    lock = threading.Lock()
    try:
        with download_progress(shared, lock, filename) as on_progress:
            download_hub_file(
                repo_id, filename, dest, revision=revision, repo_type=repo_type,
                ms_repo=spec.ms_repo if spec else None,
                ms_revision=spec.ms_revision if spec else "master",
                expected_size=expected_size,
                expected_sha256=expected_sha256,
                probe_speed=probe_speed,
                progress=shared, lock=lock, on_progress=on_progress,
                on_log=lambda msg: log.info(f"[tagger-dl] {msg}"),
                file_index=0, file_total=1,
            )
    except Exception as exc:
        log.error(f"[tagger-dl] {filename} download failed / 下载失败: {type(exc).__name__}: {exc}")
        raise

    log.info(f"[tagger-dl] {filename} download complete / 下载完成: {dest}")
    return dest


def invalidate_install_cache(model_id: str) -> None:
    """Drop the pre-download result when the local model has loaded."""
    _install_cache.pop(model_id, None)


def _model_installed(spec: TaggerModelSpec) -> bool:
    cached = _install_cache.get(spec.id)
    if cached and time.monotonic() - cached[0] < 30:
        return cached[1]
    snapshots = HF_CACHE_DIR / ("models--" + spec.repo_id.replace("/", "--")) / "snapshots"
    candidates = snapshots.glob("*") if spec.revision == "main" else [snapshots / spec.revision]
    installed = any(
        all((folder / name).is_file() and (folder / name).stat().st_size > 0 for name in spec.files)
        for folder in candidates
    )
    _install_cache[spec.id] = (time.monotonic(), installed)
    return installed


def model_payload() -> dict:
    from backend.utils.accelerator import get_accelerator_capabilities

    hardware = gpu_info() or {}
    try:
        caps = get_accelerator_capabilities()
    except Exception:
        caps = {}
    backend = str(caps.get("backend") or ("cuda" if hardware else "cpu"))
    vendor = str(caps.get("vendor") or ("nvidia" if hardware else "cpu"))
    gpu_available = bool(hardware) or backend in {"cuda", "rocm"}
    cap_gpus = caps.get("gpus") or []
    gpu_name = hardware.get("name") or (cap_gpus[0].get("name", "") if cap_gpus else "")
    vram_total_mb = int(
        hardware.get("vram_total_mb")
        or ((cap_gpus[0].get("memory_gb") or 0) * 1024 if cap_gpus else 0)
    )
    models = []
    for spec in MODEL_SPECS:
        installed = _model_installed(spec)
        data = asdict(spec)
        for key in ("file_sha256", "file_sizes", "ms_repo", "ms_revision"):
            data.pop(key, None)
        data.update({
            "installed": installed,
            "status": "ready" if installed else "download_on_first_use",
        })
        models.append(data)
    return {
        "default_model_id": DEFAULT_MODEL_ID,
        "models": models,
        "hardware": {
            "nvidia": vendor == "nvidia",
            "gpu_available": gpu_available,
            "backend": backend,
            "gpu_name": gpu_name,
            "vram_total_mb": vram_total_mb,
        },
    }
