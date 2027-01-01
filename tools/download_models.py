#!/usr/bin/env python
"""训练模型清单、本地扫描与批量下载工具。

统一管理 Anima / Krea 2 / MOSS-Image / Train Use 训练所需模型文件，
通过 backend/utils/downloader.py 的多源流式引擎下载（支持 ModelScope /
hf-mirror / Hugging Face 自动测速选路与跨源续传）。

CLI 调试:
    python tools/download_models.py --dest ./models
    python tools/download_models.py --dest ./models --file anima-base-v1.0.safetensors
"""
from __future__ import annotations

from dataclasses import dataclass
import shutil
import sys
import threading
from pathlib import Path
from typing import Callable, Optional, Sequence

# 让 tools/ 作为脚本直接运行时也能 import 到 backend 包
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.utils.downloader import cleanup_temp, download_hub_file  # noqa: E402


ANIMA_REPO_ID = "circlestone-labs/Anima"
KREA2_REPO_ID = "Comfy-Org/Krea-2"
KREA2_TURBO_LORA_REPO_ID = "rockerBOO/krea-2-turbo-lora-r64-kohya"
KREA2_TURBO_LORA_FILENAME = "krea2_turbo_lora_rank_64_bf16_kohya.safetensors"
MOSS_REPO_ID = "Comfy-Org/MOSS-Image"
MOSS_HEAL_REPO_ID = "KBlueLeaf/MOSS-Image-heal"
TRAIN_USE_REPO_ID = "ame-la/train_use_models"

# 经过字节级核验的 ModelScope 官方/原作者同名仓（均使用 master 分支）
_MODELSCOPE_REPOS = frozenset({
    ANIMA_REPO_ID,
    KREA2_REPO_ID,
    KREA2_TURBO_LORA_REPO_ID,
    MOSS_REPO_ID,
})


# 按组件类型划分子目录（对齐 ComfyUI 的 models/ 结构）
COMPONENT_SUBDIRS: dict[str, str] = {
    "model": "diffusion_models",
    "encoder": "text_encoders",
    "vae": "vae",
    "lora": "loras",
}


@dataclass(frozen=True)
class ModelFileSpec:
    """单个可下载训练模型的元数据与来源定义。"""

    repo_id: str
    hf_path: str
    desc: str
    group: str
    component_type: str
    size_bytes: int | None = None
    desc_key: str | None = None
    local_name: str = ""
    source_page: str | None = None
    ms_repo: str | None = None
    ms_path: str | None = None
    ms_revision: str = "master"

    def __post_init__(self) -> None:
        if not self.local_name:
            object.__setattr__(self, "local_name", self.hf_path.rsplit("/", 1)[-1])
        if self.desc_key and "." not in self.desc_key:
            object.__setattr__(self, "desc_key", f"environment.animaModel.{self.desc_key}")

    @property
    def subdir(self) -> str:
        return COMPONENT_SUBDIRS.get(self.component_type, "")

    @property
    def rel_path(self) -> str:
        return f"{self.subdir}/{self.local_name}" if self.subdir else self.local_name

    def target_path(self, dest_dir: Path) -> Path:
        return dest_dir / self.subdir / self.local_name if self.subdir else dest_dir / self.local_name

    @property
    def resolved_ms_repo(self) -> str | None:
        if self.ms_repo is not None:
            return self.ms_repo or None
        return self.repo_id if self.repo_id in _MODELSCOPE_REPOS else None


# 全部可下载训练模型清单（字节数快照：Anima/Krea 2/MOSS 于 2026-10~12 核验，仅用于界面展示）
MODEL_FILES: tuple[ModelFileSpec, ...] = (
    # ── Anima ──
    ModelFileSpec(
        ANIMA_REPO_ID, "split_files/diffusion_models/anima-base-v1.0.safetensors",
        "底模 / Base diffusion model", "Anima", "model", 4_182_218_328, "animaBase",
    ),
    ModelFileSpec(
        ANIMA_REPO_ID, "split_files/text_encoders/qwen_3_06b_base.safetensors",
        "Text encoder (Qwen3-0.6B)", "Anima", "encoder", 1_192_135_096, "animaEncoder",
    ),
    ModelFileSpec(
        ANIMA_REPO_ID, "split_files/vae/qwen_image_vae.safetensors",
        "VAE", "Anima", "vae", 253_806_246, "animaVae",
    ),
    # ── Krea 2 ──
    ModelFileSpec(
        KREA2_REPO_ID, "diffusion_models/krea2_raw_bf16.safetensors",
        "Krea 2 RAW BF16 训练底模 / Training model", "Krea 2", "model", 26_283_332_608, "kreaRaw",
    ),
    ModelFileSpec(
        KREA2_REPO_ID, "diffusion_models/krea2_raw_int8_convrot.safetensors",
        "Krea 2 RAW ConvRot INT8 训练底模 / Training model", "Krea 2", "model", 13_492_686_496, "kreaRawInt8",
    ),
    ModelFileSpec(
        KREA2_REPO_ID, "text_encoders/qwen3vl_4b_bf16.safetensors",
        "文本编码器 / Text encoder (Qwen3-VL-4B BF16)", "Krea 2", "encoder", 8_875_719_384, "kreaEncoder",
    ),
    ModelFileSpec(
        KREA2_REPO_ID, "vae/qwen_image_vae.safetensors",
        "VAE（与 Anima 共用本地文件） / Shared with Anima", "Krea 2", "vae", 253_806_246, "kreaVae",
    ),
    ModelFileSpec(
        KREA2_TURBO_LORA_REPO_ID, KREA2_TURBO_LORA_FILENAME,
        "Krea 2 Turbo 预览 LoRA / Preview LoRA", "Krea 2", "lora", 469_446_706, "kreaTurboLora",
    ),
    # ── MOSS-Image ──
    ModelFileSpec(
        MOSS_REPO_ID, "diffusion_models/moss_image_base_bf16.safetensors",
        "MOSS-Image Base BF16", "MOSS-Image", "model", 10_164_655_808, "mossBaseBf16",
    ),
    ModelFileSpec(
        MOSS_REPO_ID, "diffusion_models/moss_image_base_int8_convrot.safetensors",
        "MOSS-Image Base ConvRot INT8", "MOSS-Image", "model", 5_413_698_958, "mossBaseInt8",
    ),
    ModelFileSpec(
        MOSS_REPO_ID, "diffusion_models/moss_image_sft_bf16.safetensors",
        "MOSS-Image SFT BF16", "MOSS-Image", "model", 10_164_655_808, "mossSftBf16",
    ),
    ModelFileSpec(
        MOSS_REPO_ID, "diffusion_models/moss_image_sft_int8_convrot.safetensors",
        "MOSS-Image SFT ConvRot INT8", "MOSS-Image", "model", 5_413_698_958, "mossSftInt8",
    ),
    ModelFileSpec(
        MOSS_HEAL_REPO_ID, "comfyui/moss_image_heal_bf16.safetensors",
        "MOSS-Image Base Heal BF16", "MOSS-Image", "model", 10_164_655_808, "mossHealBf16",
    ),
    ModelFileSpec(
        MOSS_HEAL_REPO_ID, "comfyui/moss_image_heal_int8_convrot.safetensors",
        "MOSS-Image Base Heal ConvRot INT8", "MOSS-Image", "model", 5_413_698_934, "mossHealInt8",
    ),
    ModelFileSpec(
        MOSS_REPO_ID, "text_encoders/qwen3.5_9b_bf16.safetensors",
        "Qwen3.5-9B BF16", "MOSS-Image", "encoder", 19_306_312_328, "mossTextBf16",
    ),
    ModelFileSpec(
        MOSS_REPO_ID, "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
        "Qwen3.5-9B ConvRot INT8", "MOSS-Image", "encoder", 9_748_121_532, "mossTextInt8",
    ),
    ModelFileSpec(
        MOSS_REPO_ID, "vae/flux2-vae.safetensors",
        "FLUX.2 VAE", "MOSS-Image", "vae", 336_211_292, "mossVae",
    ),
    ModelFileSpec(
        MOSS_REPO_ID, "vae/flux2-vae_small.safetensors",
        "FLUX.2 Small VAE", "MOSS-Image", "vae", 249_521_340, "mossVaeSmall",
    ),
    # ── Train Use（自用 HF 仓库，与 ame-la/train_use_models 保持对应；后续同步 ModelScope 后填 ms_repo 即可）──
    ModelFileSpec(
        TRAIN_USE_REPO_ID, "any-anima-for-lora-training/anyAnimaForLora_102.safetensors",
        "Any Anima (for LoRA training) v1.0.2", "Train Use", "model", 4_182_219_262,
        source_page="https://civitai.red/models/2454865/any-anima-for-lora-training?modelVersionId=3017846",
    ),
)


def select_model_files(
    *,
    group: str | None = None,
    file: str | None = None,
) -> list[ModelFileSpec]:
    """按分组或文件名筛选模型清单；未指定条件时返回全部。"""
    normalized_file = file.replace("\\", "/") if file else None
    return [
        spec
        for spec in MODEL_FILES
        if (not group or spec.group == group)
        and (not normalized_file or normalized_file in (spec.local_name, spec.rel_path, spec.hf_path))
    ]


def download_model_files(
    dest_dir: Path,
    progress: dict | None = None,
    on_log: Optional[Callable[[str], None]] = None,
    on_progress: Optional[Callable[[str], None]] = None,
    files: Sequence[ModelFileSpec] | None = None,
    progress_lock: Optional[threading.Lock] = None,
) -> list[Path]:
    """逐文件下载训练模型，把进度写入共享 progress dict。

    返回每个文件落盘的绝对路径列表；失败文件对应路径为 Path('.')。
    """
    specs = list(files) if files is not None else select_model_files(group="Anima")
    file_total = len(specs)
    lock = progress_lock if progress_lock is not None else threading.Lock()
    progress = progress if progress is not None else {}

    with lock:
        progress.update({
            "phase": "downloading",
            "file_index": 0,
            "file_total": file_total,
            "batch": [s.local_name for s in specs],
            "filename": specs[0].local_name if specs else "",
        })

    def _log(msg: str):
        if on_log:
            try:
                on_log(msg)
            except Exception:
                pass

    try:
        usage = shutil.disk_usage(dest_dir)
        if usage.free < 1024 ** 3:
            with lock:
                progress.update({
                    "phase": "error", "filename": "",
                    "file_index": 0, "file_total": file_total,
                    "error": f"Only {usage.free // (1024**3)} GB free (< 1GB) / 磁盘剩余 {usage.free // (1024**3)} GB < 1GB",
                })
            _log(f"[ERROR] Insufficient disk space / 磁盘空间不足: {usage.free // (1024**3)} GB remaining")
            return [Path(".")] * file_total
    except OSError:
        pass

    dest_dir.mkdir(parents=True, exist_ok=True)
    results: list[Path] = []
    for i, spec in enumerate(specs):
        _log(f"[{i+1}/{file_total}] Downloading / 下载 {spec.local_name} ({spec.desc}) ...")
        with lock:
            progress.update({
                "filename": spec.local_name,
                "file_index": i,
                "file_total": file_total,
                "downloaded": 0,
                "total": 0,
                "speed": 0.0,
                "source": "",
                "provider": "",
                "phase": "downloading",
            })
        dest = spec.target_path(dest_dir)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            path = download_hub_file(
                spec.repo_id,
                spec.hf_path,
                dest,
                progress=progress,
                lock=lock,
                on_log=on_log,
                on_progress=on_progress,
                file_index=i,
                file_total=file_total,
                ms_repo=spec.resolved_ms_repo,
                ms_path=spec.ms_path,
                ms_revision=spec.ms_revision,
                probe_speed=True,
            )
            results.append(path)
            _log(f"[{i+1}/{file_total}] Downloaded / 已下载: {path}")
        except Exception as e:
            with lock:
                progress.update({
                    "phase": "error",
                    "filename": spec.local_name,
                    "file_index": i,
                    "file_total": file_total,
                    "error": f"{type(e).__name__}: {e}",
                })
            _log(f"[{i+1}/{file_total}] Failed / 失败: {e}")
            results.append(Path("."))
            cleanup_temp(dest)

    all_failed = bool(results) and all(p == Path(".") for p in results)
    with lock:
        progress.update({
            "phase": "error" if all_failed else "done",
            "file_index": file_total,
            "file_total": file_total,
            "speed": 0.0,
        })
    return results


def list_local_model_files(dest_dir: Path) -> list[dict]:
    """扫描全部可下载训练模型（按组件子目录），并返回 UI 所需的仓库与用途信息。"""
    out = []
    for spec in MODEL_FILES:
        path = spec.target_path(dest_dir)
        exists = path.is_file()
        size_bytes = path.stat().st_size if exists else 0
        out.append(
            {
                "filename": spec.local_name,
                "rel_path": spec.rel_path,
                "desc": spec.desc,
                "desc_key": spec.desc_key,
                "group": spec.group,
                "component_type": spec.component_type,
                "repo_id": spec.repo_id,
                "source_url": f"https://huggingface.co/{spec.repo_id}/blob/main/{spec.hf_path}",
                "source_page": spec.source_page,
                "exists": exists,
                "size_bytes": size_bytes,
                "size_gb": round(size_bytes / (1024**3), 2),
                "download_size_bytes": spec.size_bytes,
            }
        )
    return out


def main():
    """CLI 调试入口：python tools/download_models.py [--dest PATH] [--group GROUP] [--file NAME]"""
    import argparse
    from backend.server.ui_state import sync_download_source

    parser = argparse.ArgumentParser(description="Download training models to ./models/")
    parser.add_argument("--dest", default="./models", help="目标目录（默认 ./models）")
    parser.add_argument("--group", default=None, help="模型分组（如 Anima / Krea 2 / MOSS-Image / Train Use）")
    parser.add_argument("--file", default=None, help="只下某个文件名（本地名或仓库内路径）")
    args = parser.parse_args()

    dest = Path(args.dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    specs = select_model_files(
        group=args.group or (None if args.file else "Anima"),
        file=args.file,
    )
    if not specs:
        print(f"Unknown model / 未知模型: group={args.group}, file={args.file}")
        return

    active_source = sync_download_source()
    print(f"Target dir / 目标目录: {dest}")
    print(f"Files / 文件: {[s.rel_path for s in specs]}")
    print(f"Download source / 下载源: {active_source}")

    is_tty = sys.stdout.isatty()

    def _cli_progress(line: str):
        if is_tty:
            sys.stdout.write("\r" + line)
            sys.stdout.flush()

    def _cli_log(msg: str):
        if is_tty:
            sys.stdout.write("\r" + " " * 100 + "\r")
        print(msg, flush=True)

    paths = download_model_files(
        dest_dir=dest,
        progress={},
        on_log=_cli_log,
        on_progress=_cli_progress,
        files=specs,
    )
    if is_tty:
        sys.stdout.write("\r" + " " * 100 + "\r")
        sys.stdout.flush()
    print("\nResults / 结果:")
    for spec, p in zip(specs, paths):
        print(f"  {spec.local_name:36s} -> {p if p != Path('.') else 'FAILED / 失败'}")


if __name__ == "__main__":
    main()
