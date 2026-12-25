"""Assemble the embedded TensorBoard UI without modifying installed files."""
from contextlib import suppress
from html import escape
import hashlib
from io import BytesIO
import os
from pathlib import Path
import re
import tempfile
import zipfile

import backend.constants as _constants

from .run_order import patch_runs_time_sort
from .run_selection import patch_run_selection
from .theme import patch_theme_bridge
from .timesteps import PLUGIN_NAME
from .ui_state import patch_settings_bootstrap


FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "tensorboard"
_BACKEND_TB_DIR = Path(__file__).resolve().parent


def _assets_cache_path(prefix: str) -> Path:
    import tensorboard

    digest = hashlib.sha256(f"v1\0{getattr(tensorboard, '__version__', '')}\0{prefix}\0".encode("utf-8"))
    sources = [FRONTEND / "theme.css", FRONTEND / "theme.js", *sorted(_BACKEND_TB_DIR.glob("*.py"))]
    for path in sources:
        digest.update(f"{path.name}\0".encode("utf-8"))
        digest.update(path.read_bytes())
    return _constants.CACHE_DIR / "tensorboard" / f"assets-{digest.hexdigest()[:24]}.zip"


def _read_cached_bundle(cache_path: Path) -> bytes | None:
    try:
        data = cache_path.read_bytes()
        with zipfile.ZipFile(BytesIO(data)):
            return data
    except (OSError, zipfile.BadZipFile):
        return None


def _write_cached_bundle(cache_path: Path, bundle: bytes) -> None:
    tmp_path: Path | None = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{cache_path.stem}-", suffix=".tmp", dir=cache_path.parent)
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "wb") as handle:
            handle.write(bundle)
        os.replace(tmp_path, cache_path)
        for stale in cache_path.parent.glob("assets-*.zip"):
            if stale != cache_path:
                with suppress(OSError):
                    stale.unlink(missing_ok=True)
    except OSError:
        if tmp_path is not None:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def build_assets_provider(prefix: str):
    cache_path = _assets_cache_path(prefix)
    cached = _read_cached_bundle(cache_path)
    if cached is not None:
        return lambda: BytesIO(cached)

    from tensorboard import assets

    source = assets.get_default_assets_zip_provider()
    url = escape(prefix, quote=True)
    theme = (
        f'<link rel="stylesheet" href="{url}/anima-theme.css">'
        f'<script src="{url}/anima-theme.js"></script>'
    ).encode("utf-8")
    chart = f'<script type="module" src="{url}/data/plugin/{PLUGIN_NAME}/index.js"></script>'.encode("utf-8")
    result = BytesIO()
    with source() as handle, zipfile.ZipFile(handle) as original, zipfile.ZipFile(result, "w") as target:
        main_js = patch_run_selection(patch_theme_bridge(patch_runs_time_sort(original.read("index.js"))))
        # TensorBoard caches hashed JS for a day. The upstream hash does not
        # change when our patches change, so version the final served content.
        main_hash = hashlib.sha256(main_js).hexdigest()[:16].encode("ascii")
        for entry in original.infolist():
            content = main_js if entry.filename == "index.js" else original.read(entry.filename)
            if entry.filename == "index.html":
                content = content.replace(b"</head>", theme + b"</head>")
                content = re.sub(
                    rb'(<script\s+src=")index\.js(?:\?[^"<>]*)?(\")',
                    lambda match: match[1] + b"index.js?_file_hash=" + main_hash + match[2],
                    content, count=1,
                )
                content = patch_settings_bootstrap(content, prefix)
                content = content.replace(b"</body>", chart + b"</body>")
            target.writestr(entry, content)
        for name in ("theme.css", "theme.js"):
            target.writestr("anima-" + name, (FRONTEND / name).read_bytes())
    bundle = result.getvalue()
    _write_cached_bundle(cache_path, bundle)
    return lambda: BytesIO(bundle)
