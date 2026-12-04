"""Shared safetensors naming conventions. Each model validates its own layout."""
from collections.abc import Iterable, Iterator
from pathlib import Path


def numbered_shards(path: Path, prefix: str, count: int) -> Iterator[Path]:
    for index in range(1, count + 1):
        yield path.with_name(f"{prefix}{index:05d}-of-{count:05d}.safetensors")


def tensor_names(path: Path) -> list[str]:
    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as checkpoint:
        return checkpoint.keys()


def has_comfy_quant(names: Iterable[str]) -> bool:
    return any(name.endswith(".comfy_quant") for name in names)
