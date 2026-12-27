#!/usr/bin/env python3
"""CLI for building Tag Editor dictionary static assets offline.

Usage:
    python tools/dev/build_tag_dictionary.py
    python tools/dev/build_tag_dictionary.py --download
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.tageditor.dictionary_builder import (
    CATEGORY_FILES,
    SOURCE_URL,
    build,
    default_asset_dir,
    default_data_version,
    default_source_dir,
    reuse_legacy_sources,
)


def download_sources(input_dir: Path, source_url: str) -> None:
    input_dir.mkdir(parents=True, exist_ok=True)
    for name in CATEGORY_FILES:
        url = f"{source_url}/{name}.csv"
        target = input_dir / f"{name}.csv"
        print(f"Downloading / 下载：{url}")
        with urllib.request.urlopen(url) as response:  # noqa: S310 - 固定 HTTPS 数据源
            target.write_bytes(response.read())
        print(f"  → {target} ({target.stat().st_size} bytes / 字节)")


def main(argv: list[str] | None = None) -> int:
    default_input = default_source_dir()
    default_output = default_asset_dir()
    parser = argparse.ArgumentParser(description="构建 Tag Editor 标签词典静态资源")
    parser.add_argument("--input", type=Path, default=default_input, help="CSV 源目录")
    parser.add_argument("--output", type=Path, default=default_output, help="静态资源输出目录")
    parser.add_argument("--data-version", default="", help="写入 manifest 的数据版本，默认取源文件月份")
    parser.add_argument("--download", action="store_true", help="先下载数据源再构建")
    parser.add_argument("--source-url", default=SOURCE_URL, help="数据源 tags 目录 URL")
    args = parser.parse_args(argv)

    try:
        if args.download:
            download_sources(args.input, args.source_url)
        elif args.input == default_input:
            reuse_legacy_sources(args.input)
        data_version = args.data_version or default_data_version(args.input)
        build(args.input, args.output, data_version, args.source_url)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    return 0


if __name__ == "__main__":
    sys.exit(main())
