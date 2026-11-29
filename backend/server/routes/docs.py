"""Read-only Markdown documentation endpoints for the local trainer UI."""

from __future__ import annotations

import asyncio
import posixpath
import re
import threading
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from markdown import Markdown
from markdown.extensions import Extension
from markdown.extensions.toc import slugify_unicode
from markdown.preprocessors import Preprocessor
from markdown.treeprocessors import Treeprocessor

from backend.constants import DOCS_DIR, get_root_path, with_root_path
from backend.server.models import APIResponseSuccess


router = APIRouter()

_DEFAULT_LOCALE = "zh-CN"
_SUPPORTED_LOCALES = {"zh-CN", "en-US", "ja-JP"}
_DOC_ANCHOR_RE = re.compile(
    r"^\s*<!--\s*doc-anchor:\s*([A-Za-z0-9][A-Za-z0-9_-]*)\s*-->\s*$"
)
_NAMED_ANCHOR_RE = re.compile(r'^\s*<a name="([A-Za-z0-9][A-Za-z0-9_-]*)"></a>\s*$')
_ATX_HEADING_RE = re.compile(r"^#{1,6}[ \t]+\S")
# Document resources; localized catalog text lives in frontend/i18n/*.json.
_DOCUMENTS = {
    "optimizers": {
        "category": "optimizer",
        "order": 10,
        "files": {
            "zh-CN": "parameters/optimizers.zh-CN.md",
            "en-US": "parameters/optimizers.en-US.md",
            "ja-JP": "parameters/optimizers.ja-JP.md",
        },
    },
    "timesteps": {
        "category": "training",
        "order": 10,
        "files": {
            "zh-CN": "parameters/timesteps.zh-CN.md",
            "en-US": "parameters/timesteps.en-US.md",
            "ja-JP": "parameters/timesteps.ja-JP.md",
        },
    },
    "memory-optimization": {
        "category": "training",
        "order": 20,
        "files": {
            "zh-CN": "parameters/memory-optimization.zh-CN.md",
            "en-US": "parameters/memory-optimization.en-US.md",
            "ja-JP": "parameters/memory-optimization.ja-JP.md",
        },
    },
    "dataset-diagnostics": {
        "category": "training",
        "order": 30,
        "files": {
            "zh-CN": "parameters/dataset-diagnostics.zh-CN.md",
            "en-US": "parameters/dataset-diagnostics.en-US.md",
            "ja-JP": "parameters/dataset-diagnostics.ja-JP.md",
        },
    },
    "lora-plus": {
        "category": "network",
        "order": 10,
        "files": {
            "zh-CN": "parameters/lora-plus.zh-CN.md",
            "en-US": "parameters/lora-plus.en-US.md",
            "ja-JP": "parameters/lora-plus.ja-JP.md",
        },
    },
    "network-parameters": {
        "category": "network",
        "order": 15,
        "files": {
            "zh-CN": "parameters/network-parameters.zh-CN.md",
            "en-US": "parameters/network-parameters.en-US.md",
            "ja-JP": "parameters/network-parameters.ja-JP.md",
        },
    },
    "matrix-preview": {
        "category": "network",
        "order": 30,
        "files": {
            "zh-CN": "parameters/matrix-preview.zh-CN.md",
            "en-US": "parameters/matrix-preview.en-US.md",
            "ja-JP": "parameters/matrix-preview.ja-JP.md",
        },
    },
    "adaln": {
        "category": "network",
        "order": 20,
        "files": {
            "zh-CN": "parameters/adaln.zh-CN.md",
            "en-US": "parameters/adaln.en-US.md",
            "ja-JP": "parameters/adaln.ja-JP.md",
        },
    },
}


class _DocAnchorPreprocessor(Preprocessor):
    """Attach a preceding named anchor or legacy anchor comment to its heading."""

    def run(self, lines: list[str]) -> list[str]:
        output: list[str] = []
        for line in lines:
            if output and _ATX_HEADING_RE.match(line):
                marker = _NAMED_ANCHOR_RE.match(output[-1]) or _DOC_ANCHOR_RE.match(output[-1])
                if marker:
                    output.pop()
                    line = f"{line.rstrip()} {{#{marker.group(1)}}}"
            output.append(line)
        return output


class _DocAnchorExtension(Extension):
    def extendMarkdown(self, markdown: Markdown) -> None:
        markdown.preprocessors.register(
            _DocAnchorPreprocessor(markdown),
            "local_doc_anchors",
            35,
        )


def _normalize_locale(locale: str | None) -> str:
    return locale if locale in _SUPPORTED_LOCALES else _DEFAULT_LOCALE


def _document_path(slug: str, locale: str) -> Path:
    document = _DOCUMENTS.get(slug)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    relative_path = document["files"].get(locale) or document["files"][_DEFAULT_LOCALE]
    path = (DOCS_DIR / relative_path).resolve()
    docs_root = DOCS_DIR.resolve()
    if path != docs_root and docs_root not in path.parents:
        raise HTTPException(status_code=404, detail="Document not found")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Document file not found")
    return path


def _asset_url(url: str, document_dir: PurePosixPath) -> str:
    parts = urlsplit(url)
    if parts.scheme or parts.netloc or parts.path.startswith(("/", "#")):
        return url
    normalized = posixpath.normpath(
        posixpath.join(document_dir.as_posix(), unquote(parts.path))
    )
    encoded_path = quote(normalized, safe="/")
    return urlunsplit(("", "", with_root_path(f"/api/docs/assets/{encoded_path}"), parts.query, parts.fragment))


class _ResourceTreeprocessor(Treeprocessor):
    def __init__(self, markdown: Markdown, document_dir: PurePosixPath):
        super().__init__(markdown)
        self.document_dir = document_dir

    def run(self, root):
        for element in root.iter("img"):
            source = element.get("src")
            if source:
                element.set("src", _asset_url(source, self.document_dir))
        for element in root.iter("a"):
            target = urlsplit(element.get("href", ""))
            if target.scheme.lower() in {"http", "https"} or (not target.scheme and target.netloc):
                element.set("target", "_blank")
                element.set("rel", "noopener noreferrer")
        return root


class _ResourceExtension(Extension):
    def __init__(self, document_dir: PurePosixPath):
        super().__init__()
        self.document_dir = document_dir

    def extendMarkdown(self, markdown: Markdown) -> None:
        markdown.treeprocessors.register(
            _ResourceTreeprocessor(markdown, self.document_dir),
            "local_doc_resources",
            5,
        )


def _slugify_heading(value: str, separator: str) -> str:
    slug = slugify_unicode(value, separator)
    if not slug:
        return "section"
    if slug.isdigit():
        return f"section{separator}{slug}"
    return slug


def _render_markdown(source: str, relative_path: PurePosixPath) -> tuple[str, str]:
    renderer = Markdown(
        extensions=[
            "extra",
            "toc",
            _DocAnchorExtension(),
            _ResourceExtension(relative_path.parent),
        ],
        extension_configs={
            "toc": {
                "permalink": False,
                "toc_depth": "2-3",
                "slugify": _slugify_heading,
            },
        },
        output_format="html5",
    )
    html = renderer.convert(source)
    return html, renderer.toc


def _resolve_asset_path(asset_path: str) -> Path:
    decoded = unquote(asset_path).replace("\\", "/")
    relative = PurePosixPath(decoded)
    if relative.is_absolute() or ".." in relative.parts:
        raise HTTPException(status_code=404, detail="Asset not found")
    path = (DOCS_DIR / Path(*relative.parts)).resolve()
    docs_root = DOCS_DIR.resolve()
    if path != docs_root and docs_root not in path.parents:
        raise HTTPException(status_code=404, detail="Asset not found")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Asset not found")
    return path


def _list_documents() -> list[dict[str, str]]:
    documents = sorted(
        _DOCUMENTS.items(),
        key=lambda item: (
            str(item[1].get("category", "")),
            int(item[1].get("order", 0)),
            item[0],
        ),
    )
    return [
        {
            "slug": slug,
            "category": document["category"],
        }
        for slug, document in documents
    ]


@router.get("/docs")
async def list_docs(locale: str = Query(_DEFAULT_LOCALE)):
    selected_locale = _normalize_locale(locale)
    documents = _list_documents()
    return APIResponseSuccess(data={"documents": documents, "locale": selected_locale})


_DOC_CACHE_LOCK = threading.Lock()
_DOC_CACHE: dict[tuple[str, int, int, str], tuple[str, str]] = {}
_DOC_CACHE_MAX = 64


def _load_doc(slug: str, locale: str) -> tuple[str, str]:
    path = _document_path(slug, locale)
    st = path.stat()
    cache_key = (str(path), st.st_mtime_ns, st.st_size, get_root_path())
    with _DOC_CACHE_LOCK:
        cached = _DOC_CACHE.get(cache_key)
    if cached is not None:
        return cached
    source = path.read_text(encoding="utf-8")
    relative_path = PurePosixPath(path.relative_to(DOCS_DIR.resolve()).as_posix())
    rendered = _render_markdown(source, relative_path)
    with _DOC_CACHE_LOCK:
        if len(_DOC_CACHE) >= _DOC_CACHE_MAX:
            _DOC_CACHE.clear()
        _DOC_CACHE[cache_key] = rendered
    return rendered


@router.get("/docs/assets/{asset_path:path}", response_class=FileResponse, include_in_schema=False)
async def get_doc_asset(asset_path: str):
    return FileResponse(await asyncio.to_thread(_resolve_asset_path, asset_path))


@router.get("/docs/{slug}")
async def get_doc(slug: str, locale: str = Query(_DEFAULT_LOCALE)):
    selected_locale = _normalize_locale(locale)
    html, toc = await asyncio.to_thread(_load_doc, slug, selected_locale)
    return APIResponseSuccess(
        data={
            "slug": slug,
            "locale": selected_locale,
            "html": html,
            "toc": toc,
        }
    )
