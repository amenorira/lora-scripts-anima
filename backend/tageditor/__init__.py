"""
Tageditor — 原生标签编辑器包

提供数据集图片标签的读取、编辑、批量操作、过滤、统计等功能。
"""
from __future__ import annotations

__all__ = ["router"]


def __getattr__(name: str):
    if name == "router":
        from backend.tageditor.routes import router

        globals()["router"] = router
        return router
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
