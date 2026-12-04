"""训练输入校验：底模路径预检与训练数据目录检查。

底模只做路径预检（存在即可，HF 仓库名放行），能否加载由训练核心自己校验。
"""
from __future__ import annotations

import os
from itertools import islice

from backend.log import log
from backend.training.config.storage_paths import resolve_existing_dir, resolve_training_path
from backend.training.datasets.sd_dataset_config import parse_dreambooth_folder
from backend.utils.image_formats import training_image_suffixes


def validate_model(model_name: str):
    """底模路径预检：存在即可，能否加载由训练核心自己校验。
    返回 (是否可用, 提示信息)。HF 仓库名（如 org/repo）直接放行。
    """
    raw = str(model_name or "").strip()
    if not raw:
        return False, "Validation failed: base model file not found, check the path / 校验失败：找不到底模文件，请检查路径"

    resolved = str(resolve_training_path(raw))
    if os.path.isdir(resolved):
        # diffusers 目录含 model_index.json；路径里带 unet 的多半是拆好的组件目录
        if "model_index.json" not in os.listdir(resolved) and "unet" not in resolved:
            log.warning(f"model_index.json not found under {resolved}, is this a complete HF model folder? / "
                        f"目录里没看到 model_index.json，请确认这是完整的 HF 模型目录")
        return True, "ok"

    if os.path.isfile(resolved):
        return True, "ok"

    if raw.count("/") == 1 \
            and raw[0] not in (".", "/") \
            and raw.rsplit(".", 1)[-1] not in ("pt", "pth", "ckpt", "safetensors"):
        return True, "ok"

    return False, "Validation failed: base model file not found, check the path / 校验失败：找不到底模文件，请检查路径"


def training_image_count(path: str, limit: int = 201) -> int | None:
    """预检目录并为 CPU 线程建议计数。只看子集直属图片，达到阈值即停止。"""
    resolved = resolve_existing_dir(path)
    if resolved is None:
        log.error(f"Data dir {path} does not exist / 数据目录不存在：{path}")
        return None

    with os.scandir(resolved) as entries:
        subsets = [e.path for e in entries if parse_dreambooth_folder(e.name, require_name=True) and e.is_dir()]
    extensions = training_image_suffixes(builtin_avif=False)

    def images():
        for directory in subsets or [resolved]:
            with os.scandir(directory) as entries:
                yield from (e for e in entries if not e.name.startswith(".")
                            and os.path.normcase(e.name).endswith(extensions) and e.is_file())

    count = sum(1 for _ in islice(images(), limit if subsets else 101))
    if subsets:
        return count
    if count:
        repeat = suggest_num_repeat(count)
        log.error(
            f"Images present but no repeat-prefixed subdir, create '{resolved}/{repeat}_zkz' and move images into it / "
            f"数据目录 '{resolved}' 里有图片但没有 repeat 前缀子目录（如 '{repeat}_zkz'），请建立该子目录并移入图片"
        )
    else:
        log.error(f"No images found in {resolved} / 在 {resolved} 中没有找到图片")
    return None


def suggest_num_repeat(img_count: int) -> int:
    """按图片数量推荐 repeat 值：图越少重复越多。"""
    for upper_bound, repeat in ((10, 7), (50, 5), (100, 3)):
        if img_count <= upper_bound:
            return repeat
    return 1
