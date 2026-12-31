"""ameCORE — ame's Composable Optimized Runtime Engine.

独立轻量入口：顶层导入不拉起 torch 或重型 GPU 依赖，保持控制面轻量。
"""
from __future__ import annotations

from pathlib import Path


def _read_version() -> str:
    try:
        return (Path(__file__).resolve().parent / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


__version__ = _read_version()
__all__ = ["__version__"]
