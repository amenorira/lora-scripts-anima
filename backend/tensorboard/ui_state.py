"""Gate TensorBoard startup on restoring the shared UI preferences file."""
from html import escape
import logging
import re


def patch_settings_bootstrap(content: bytes, prefix: str) -> bytes:
    root = prefix.removesuffix('/tensorboard')

    def replace(match):
        main_src = escape(match.group(1).decode('utf-8'), quote=True)
        static = escape(root + '/anima-ui', quote=True)
        api = escape(root + '/api/ui-state', quote=True)
        return (
            f'<script src="{static}/tensorboard/bootstrap.js" '
            f'data-main-src="{main_src}" '
            f'data-ui-state-src="{static}/js/shared/ui-state.js" '
            f'data-api-url="{api}"></script>'
        ).encode('utf-8')

    patched, count = re.subn(
        rb'<script\s+src="(index\.js[^"<>]*)"\s*>\s*</script>',
        replace, content, count=1,
    )
    if not count:
        logging.getLogger(__name__).warning('TensorBoard settings bootstrap: index.js script not found')
    return patched
