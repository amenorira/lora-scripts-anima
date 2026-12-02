"""Assemble the embedded TensorBoard UI without modifying installed files."""
from html import escape
import hashlib
from io import BytesIO
from pathlib import Path
import re
import zipfile

from tensorboard import assets

from .run_order import patch_runs_time_sort
from .run_selection import patch_run_selection
from .theme import patch_theme_bridge
from .timesteps import PLUGIN_NAME
from .ui_state import patch_settings_bootstrap


FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "tensorboard"


def build_assets_provider(prefix: str):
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
    return lambda: BytesIO(bundle)
