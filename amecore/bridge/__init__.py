"""ameCORE 外部借用桥接边界。

本目录是整个 amecore/ 中唯一允许 `import library.*`（来自 vendor/sd-scripts）的区域。
其他模块均须通过 amecore.bridge 间接使用底层复用能力，保证依赖边界清晰。
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENDOR_DIR = PROJECT_ROOT / "vendor"
SD_SCRIPTS_DIR = VENDOR_DIR / "sd-scripts"


def ensure_vendor_paths() -> tuple[Path, Path]:
    """按需将 vendor/sd-scripts 与 vendor 注入 sys.path（幂等）。"""
    for path in (SD_SCRIPTS_DIR, VENDOR_DIR):
        text = str(path)
        if path.is_dir() and text not in sys.path:
            sys.path.insert(0, text)
    return SD_SCRIPTS_DIR, VENDOR_DIR


__all__ = ["PROJECT_ROOT", "VENDOR_DIR", "SD_SCRIPTS_DIR", "ensure_vendor_paths"]
