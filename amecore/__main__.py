"""支持 `python -m amecore --arch <arch> --config_file <toml>` 入口。"""
from __future__ import annotations

import sys

from amecore.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
