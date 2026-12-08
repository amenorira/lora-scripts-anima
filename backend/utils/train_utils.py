"""底模路径预检。"""
from __future__ import annotations

import os

from backend.log import log
from backend.training.config.storage_paths import resolve_training_path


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
