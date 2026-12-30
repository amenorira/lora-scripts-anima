"""ameCORE 模型插件注册表（支持按需懒加载内置插件）。"""
from __future__ import annotations

import importlib
from typing import Callable

from amecore.models.base import ModelPlugin

_REGISTRY: dict[str, type[ModelPlugin]] = {}

# 内置架构模块按名懒导入，避免启动或单元测试加载未使用的模型代码
_BUILTIN_PLUGINS: dict[str, str] = {
    "krea2": "amecore.models.krea2.plugin",
}


def register_plugin(arch: str, plugin_cls: type[ModelPlugin]) -> None:
    """将 ModelPlugin 子类注册到指定架构名。"""
    key = arch.strip().lower()
    if not key:
        raise ValueError("arch 不能为空")
    if not issubclass(plugin_cls, ModelPlugin):
        raise TypeError(f"plugin_cls 必须继承自 ModelPlugin，收到: {plugin_cls!r}")
    _REGISTRY[key] = plugin_cls


def register_model(arch: str) -> Callable[[type[ModelPlugin]], type[ModelPlugin]]:
    """类装饰器：@register_model('krea2')。"""

    def decorator(cls: type[ModelPlugin]) -> type[ModelPlugin]:
        register_plugin(arch, cls)
        return cls

    return decorator


def get_plugin(arch: str) -> ModelPlugin:
    """按架构名实例化对应的 ModelPlugin。"""
    key = arch.strip().lower()
    if key not in _REGISTRY and key in _BUILTIN_PLUGINS:
        importlib.import_module(_BUILTIN_PLUGINS[key])
    if key not in _REGISTRY:
        available = sorted(set(_REGISTRY.keys()) | set(_BUILTIN_PLUGINS.keys()))
        raise KeyError(f"未知模型架构 {arch!r}，可用架构: {available}")
    return _REGISTRY[key]()


def list_plugins() -> list[str]:
    """返回所有已注册与内置支持的架构名列表。"""
    return sorted(set(_REGISTRY.keys()) | set(_BUILTIN_PLUGINS.keys()))
