"""ameCORE CLI 参数解析与训练入口。

兼容 field_registry.py 生成的 TOML 配置文件，同时支持任意 `--<TrainConfig字段>` 命令行覆写。
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import logging
from pathlib import Path
import sys
from typing import Any, Optional, Sequence

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from amecore.config import TrainConfig
from amecore.models.registry import list_plugins
from amecore.observer import setup_training_logging

logger = logging.getLogger(__name__)


_LIST_CLI_KEYS = frozenset(
    {
        "network_args",
        "optimizer_args",
        "lr_scheduler_args",
        "base_weights",
        "base_weights_multiplier",
        "validation_timesteps",
    }
)


def _parse_cli_overrides(unknown: Sequence[str]) -> dict[str, Any]:
    """将 `--key value` / `--key=value` / `--flag` 形式的未知参数解析为配置覆写字典。"""
    overrides: dict[str, Any] = {}
    i = 0
    n = len(unknown)
    while i < n:
        token = unknown[i]
        if not token.startswith("--"):
            raise ValueError(f"Unexpected positional argument / 不支持的位置参数: {token!r}")
        raw = token[2:]
        if "=" in raw:
            key, val = raw.split("=", 1)
            key = key.replace("-", "_")
            overrides[key] = _accumulate(key, overrides.get(key), val)
            i += 1
            continue

        key = raw.replace("-", "_")
        # 无后续值或下一个参数也是选项 -> 布尔开关
        if i + 1 >= n or unknown[i + 1].startswith("--"):
            if key.startswith("no_") and key[3:] in TrainConfig.field_names():
                overrides[key[3:]] = False
            else:
                overrides[key] = True
            i += 1
            continue

        # 收集多值列表参数（如 --network_args a=1 b=2）
        vals: list[str] = []
        j = i + 1
        while j < n and not unknown[j].startswith("--"):
            vals.append(unknown[j])
            j += 1
        value: Any = vals if len(vals) > 1 else vals[0]
        overrides[key] = _accumulate(key, overrides.get(key), value)
        i = j
    return overrides


def _accumulate(key: str, existing: Any, incoming: Any) -> Any:
    if existing is None:
        if key in _LIST_CLI_KEYS:
            return incoming if isinstance(incoming, list) else [incoming]
        return incoming
    if key in _LIST_CLI_KEYS or isinstance(existing, list) or isinstance(incoming, list):
        left = existing if isinstance(existing, list) else [existing]
        right = incoming if isinstance(incoming, list) else [incoming]
        return left + right
    return incoming


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m amecore",
        description="ameCORE — ame's Composable Optimized Runtime Engine / 可组合高性能训练引擎",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        help=f"Model architecture plugin / 模型架构插件 (available: {', '.join(list_plugins())})",
    )
    parser.add_argument(
        "--config_file",
        type=str,
        default=None,
        help="Path to TOML training config / TOML 训练配置文件路径",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level / 日志级别",
    )
    return parser


def parse_config(argv: Optional[Sequence[str]] = None) -> tuple[TrainConfig, int]:
    """解析 CLI 参数与 TOML 配置，返回 (TrainConfig, log_level)。"""
    parser = build_arg_parser()
    known, unknown = parser.parse_known_args(argv)
    overrides = _parse_cli_overrides(unknown)
    if known.arch:
        overrides["arch"] = known.arch

    if known.config_file:
        cfg = TrainConfig.from_toml(known.config_file, overrides=overrides)
    else:
        cfg = TrainConfig.from_dict(overrides)

    log_level = getattr(logging, known.log_level.upper(), logging.INFO)
    return cfg, log_level


def main(argv: Optional[Sequence[str]] = None) -> int:
    """ameCORE 主入口：初始化观测日志、加载配置并启动训练循环。"""
    cfg, log_level = parse_config(argv)
    setup_training_logging(level=log_level)

    known_fields = {f.name for f in fields(TrainConfig) if f.name != "extra"}
    unknown_keys = sorted(k for k in cfg.extra.keys() if k not in known_fields)
    if unknown_keys:
        logger.warning(
            "[ameCORE] Unrecognized config keys ignored / 忽略未识别的配置键: %s",
            ", ".join(unknown_keys),
        )

    from amecore.loop import run_training

    run_training(cfg)
    return 0


__all__ = ["build_arg_parser", "main", "parse_config"]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
