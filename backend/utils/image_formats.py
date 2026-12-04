"""Image suffixes by consumer, without loading either training core."""
import os
from importlib.util import find_spec

SAMPLE_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
BASE_IMAGE_EXTENSIONS = SAMPLE_IMAGE_EXTENSIONS + (".bmp",)
EDITOR_IMAGE_EXTENSIONS = BASE_IMAGE_EXTENSIONS + (".gif",)
SOURCE_IMAGE_EXTENSIONS = EDITOR_IMAGE_EXTENSIONS + (".tif", ".tiff", ".avif")


def training_image_suffixes(*, builtin_avif: bool) -> tuple[str, ...]:
    """Match the trainers' glob patterns on filenames normalized by os.path.normcase."""
    extensions = BASE_IMAGE_EXTENSIONS
    if builtin_avif or find_spec("pillow_avif") is not None:
        extensions += (".avif",)
    if any(find_spec(name) is not None for name in ("jxlpy", "pillow_jxl")):
        extensions += (".jxl",)
    return extensions if os.name == "nt" else extensions + tuple(ext.upper() for ext in extensions)
