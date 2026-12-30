"""ameCORE 模型插件抽象与注册表。"""
from __future__ import annotations

from amecore.models.base import (
    LossOutput,
    ModelPlugin,
    ModelSpec,
    QuantScope,
    SampleContext,
    TargetSpec,
)
from amecore.models.registry import get_plugin, list_plugins, register_model, register_plugin

__all__ = [
    "LossOutput",
    "ModelPlugin",
    "ModelSpec",
    "QuantScope",
    "SampleContext",
    "TargetSpec",
    "get_plugin",
    "list_plugins",
    "register_model",
    "register_plugin",
]
