"""Install only the requested preview wrapper after its normal module import.

No trainer entry point is replaced. Torch is imported only when the target
sampling library is ready, never during interpreter or DataLoader startup.
"""
from __future__ import annotations

import os

from tools.python_startup.import_hooks import watch_imports


def install_import_hook(config_path):
    arch = os.environ.get("ANIMA_TRAIN_ARCH")
    if arch == "krea2" or os.environ.get("ANIMA_TRAIN_ENGINE") == "amecore":
        return
    from backend.training.preview.compat import MODULES, PreviewCompatibilityError

    def patch(name, module):
        from backend.training.preview.config import read_config

        document = read_config(config_path)
        if name != MODULES[document["architecture"]]:
            return
        function = getattr(module, "sample_images", None)
        if not callable(function):
            raise PreviewCompatibilityError("sd-scripts sampling function is missing / 找不到预览采样函数")
        if not getattr(function, "_anima_preview_loras", False):
            from backend.training.preview.sampling import wrap_sampler

            module.sample_images = wrap_sampler(function, document)

    targets = (MODULES[arch],) if arch in MODULES else MODULES.values()
    # Errors must reach the trainer, never silently drop an adapter.
    watch_imports("_anima_preview_sampling_hook", targets, patch)
