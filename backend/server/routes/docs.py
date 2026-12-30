"""Read-only Markdown documentation endpoints for the local trainer UI."""

from __future__ import annotations

import asyncio
from html.parser import HTMLParser
import posixpath
import re
import threading
import xml.etree.ElementTree as etree
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from markdown import Markdown
from markdown.extensions import Extension
from markdown.extensions.toc import slugify_unicode
from markdown.preprocessors import Preprocessor
from markdown.treeprocessors import Treeprocessor

from backend.constants import DOCS_DIR, REPO_ROOT, get_root_path, with_root_path
from backend.server.models import APIResponseSuccess


router = APIRouter()

_DEFAULT_LOCALE = "zh-CN"
_SUPPORTED_LOCALES = {"zh-CN", "en-US", "ja-JP"}
_DOC_ANCHOR_RE = re.compile(
    r"^\s*<!--\s*doc-anchor:\s*([A-Za-z0-9][A-Za-z0-9_-]*)\s*-->\s*$"
)
_NAMED_ANCHOR_RE = re.compile(r'^\s*<a name="([A-Za-z0-9][A-Za-z0-9_-]*)"></a>\s*$')
_ATX_HEADING_RE = re.compile(r"^#{1,6}[ \t]+\S")
_CATEGORY_ORDER = {
    "training": 10,
    "network": 20,
}
# Document resources; localized catalog text lives in frontend/i18n/*.json.
_DOCUMENTS = {
    "optimizers": {
        "category": "training",
        "order": 10,
        "files": {
            "zh-CN": "parameters/optimizers.zh-CN.md",
            "en-US": "parameters/optimizers.en-US.md",
            "ja-JP": "parameters/optimizers.ja-JP.md",
        },
    },
    "timesteps": {
        "category": "training",
        "order": 20,
        "files": {
            "zh-CN": "parameters/timesteps.zh-CN.md",
            "en-US": "parameters/timesteps.en-US.md",
            "ja-JP": "parameters/timesteps.ja-JP.md",
        },
    },
    "memory-optimization": {
        "category": "training",
        "order": 30,
        "files": {
            "zh-CN": "parameters/memory-optimization.zh-CN.md",
            "en-US": "parameters/memory-optimization.en-US.md",
            "ja-JP": "parameters/memory-optimization.ja-JP.md",
        },
    },
    "dataset-diagnostics": {
        "category": "training",
        "order": 40,
        "files": {
            "zh-CN": "parameters/dataset-diagnostics.zh-CN.md",
            "en-US": "parameters/dataset-diagnostics.en-US.md",
            "ja-JP": "parameters/dataset-diagnostics.ja-JP.md",
        },
    },
    "network-parameters": {
        "category": "network",
        "order": 10,
        "files": {
            "zh-CN": "parameters/network-parameters.zh-CN.md",
            "en-US": "parameters/network-parameters.en-US.md",
            "ja-JP": "parameters/network-parameters.ja-JP.md",
        },
    },
    "lora-plus": {
        "category": "network",
        "order": 20,
        "files": {
            "zh-CN": "parameters/lora-plus.zh-CN.md",
            "en-US": "parameters/lora-plus.en-US.md",
            "ja-JP": "parameters/lora-plus.ja-JP.md",
        },
    },
    "adaln": {
        "category": "network",
        "order": 30,
        "files": {
            "zh-CN": "parameters/adaln.zh-CN.md",
            "en-US": "parameters/adaln.en-US.md",
            "ja-JP": "parameters/adaln.ja-JP.md",
        },
    },
    "matrix-preview": {
        "category": "network",
        "order": 40,
        "files": {
            "zh-CN": "parameters/matrix-preview.zh-CN.md",
            "en-US": "parameters/matrix-preview.en-US.md",
            "ja-JP": "parameters/matrix-preview.ja-JP.md",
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


def _local_image_size(url: str, document_dir: PurePosixPath) -> tuple[int, int] | None:
    parts = urlsplit(url)
    if parts.scheme or parts.netloc or parts.path.startswith(("/", "#")):
        return None
    normalized = posixpath.normpath(posixpath.join(document_dir.as_posix(), unquote(parts.path)))
    relative = PurePosixPath(normalized)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    path = (DOCS_DIR / Path(*relative.parts)).resolve()
    docs_root = DOCS_DIR.resolve()
    if (path != docs_root and docs_root not in path.parents) or not path.is_file():
        return None
    try:
        from PIL import Image

        with Image.open(path) as img:
            return img.size
    except Exception:
        return None


class _ResourceTreeprocessor(Treeprocessor):
    def __init__(self, markdown: Markdown, document_dir: PurePosixPath):
        super().__init__(markdown)
        self.document_dir = document_dir

    def run(self, root):
        for element in root.iter("img"):
            source = element.get("src")
            if source:
                if not element.get("width") and not element.get("height"):
                    size = _local_image_size(source, self.document_dir)
                    if size:
                        element.set("width", str(size[0]))
                        element.set("height", str(size[1]))
                element.set("src", _asset_url(source, self.document_dir))
            existing_cls = (element.get("class") or "").split()
            if "docs-zoomable-img" not in existing_cls:
                existing_cls.append("docs-zoomable-img")
                element.set("class", " ".join(existing_cls))
            element.attrib.setdefault("role", "button")
            element.attrib.setdefault("tabindex", "0")
        for element in root.iter("a"):
            target = urlsplit(element.get("href", ""))
            if target.scheme.lower() in {"http", "https"} or (not target.scheme and target.netloc):
                element.set("target", "_blank")
                element.set("rel", "noopener noreferrer")
        # Pre-wrap tables in horizontal scroll containers during Markdown rendering
        # so the first paint has final geometry without post-render layout shift.
        for parent in list(root.iter()):
            if parent.tag == "div" and "docs-table-wrap" in (parent.get("class") or "").split():
                continue
            for idx, child in enumerate(list(parent)):
                if child.tag != "table":
                    continue
                thead = child.find("thead")
                col_count = len(thead.findall(".//th")) if thead is not None else 0
                if col_count >= 6:
                    cls = (child.get("class") or "").split()
                    if "docs-table-sticky-first" not in cls:
                        cls.append("docs-table-sticky-first")
                        child.set("class", " ".join(cls))
                wrap = etree.Element("div", {"class": "docs-table-wrap"})
                wrap.append(child)
                parent[idx] = wrap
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


def _render_markdown(source: str, relative_path: PurePosixPath) -> str:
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
                "toc_depth": "2-4",
                "slugify": _slugify_heading,
            },
        },
        output_format="html5",
    )
    return renderer.convert(source)


_WHITESPACE_RE = re.compile(r"\s+")
_BLOCK_SEP_TAGS = frozenset({"p", "li", "tr", "td", "th", "div", "blockquote", "pre", "br", "h1", "h2", "h3", "h4"})


class _SectionIndexParser(HTMLParser):
    """Extract H1-H4 section headings, inline code tokens, and plain text from rendered HTML."""

    def __init__(self, slug: str):
        super().__init__(convert_charrefs=True)
        self.slug = slug
        self.sections: list[dict[str, object]] = []
        self._current: dict[str, object] | None = None
        self._heading_tag: str | None = None
        self._heading_buf: list[str] = []
        self._heading_id = ""
        self._in_code = False
        self._code_buf: list[str] = []

    def _finish_current(self) -> None:
        if not self._current:
            return
        text = _WHITESPACE_RE.sub(" ", "".join(self._current["_text_parts"])).strip()  # type: ignore[arg-type]
        codes = list(self._current["_codes"])  # type: ignore[arg-type]
        self.sections.append(
            {
                "slug": self.slug,
                "anchor": self._current["anchor"],
                "level": self._current["level"],
                "heading": self._current["heading"],
                "codes": codes,
                "text": text,
            }
        )
        self._current = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr_map = dict(attrs)
        if tag in {"h1", "h2", "h3", "h4"}:
            self._finish_current()
            self._heading_tag = tag
            self._heading_buf = []
            self._heading_id = (attr_map.get("id") or "").strip()
            return
        if self._heading_tag is not None:
            return
        if self._current is not None and tag in _BLOCK_SEP_TAGS:
            self._current["_text_parts"].append(" ")  # type: ignore[union-attr]
        if tag == "code":
            self._in_code = True
            self._code_buf = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._heading_tag == tag:
            heading = _WHITESPACE_RE.sub(" ", "".join(self._heading_buf)).strip()
            level = int(tag[1])
            anchor = "" if level == 1 else self._heading_id
            self._current = {
                "anchor": anchor,
                "level": level,
                "heading": heading,
                "_codes": [],
                "_seen_codes": set(),
                "_text_parts": [],
            }
            self._heading_tag = None
            self._heading_buf = []
            self._heading_id = ""
            return
        if tag == "code" and self._in_code:
            token = _WHITESPACE_RE.sub(" ", "".join(self._code_buf)).strip()
            self._in_code = False
            self._code_buf = []
            if token and self._current is not None:
                seen: set[str] = self._current["_seen_codes"]  # type: ignore[assignment]
                key = token.lower()
                if key not in seen:
                    seen.add(key)
                    self._current["_codes"].append(token)  # type: ignore[union-attr]
            return
        if self._current is not None and tag in _BLOCK_SEP_TAGS:
            self._current["_text_parts"].append(" ")  # type: ignore[union-attr]

    def handle_data(self, data: str) -> None:
        if not data:
            return
        if self._heading_tag is not None:
            self._heading_buf.append(data)
            return
        if self._in_code:
            self._code_buf.append(data)
        if self._current is not None:
            self._current["_text_parts"].append(data)  # type: ignore[union-attr]

    def close(self) -> None:
        super().close()
        self._finish_current()


def _extract_search_sections(slug: str, html: str) -> list[dict[str, object]]:
    parser = _SectionIndexParser(slug)
    parser.feed(html)
    parser.close()
    return [sec for sec in parser.sections if sec["heading"] or sec["text"]]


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
            _CATEGORY_ORDER.get(str(item[1].get("category", "")), 999),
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
_DOC_CACHE: dict[tuple[str, int, int, str], str] = {}
_DOC_CACHE_MAX = 64
_DOC_SEARCH_CACHE: dict[tuple[str, tuple[tuple[str, int, int], ...]], list[dict[str, object]]] = {}
_DOC_SEARCH_CACHE_MAX = 8


def _load_doc(slug: str, locale: str) -> str:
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


def _load_search_index(locale: str) -> list[dict[str, object]]:
    ordered = _list_documents()
    fingerprint_parts: list[tuple[str, int, int]] = []
    slug_paths: list[tuple[str, Path]] = []
    for item in ordered:
        slug = item["slug"]
        try:
            path = _document_path(slug, locale)
            st = path.stat()
        except HTTPException:
            continue
        fingerprint_parts.append((slug, st.st_mtime_ns, st.st_size))
        slug_paths.append((slug, path))
    cache_key = (locale, tuple(fingerprint_parts))
    with _DOC_CACHE_LOCK:
        cached = _DOC_SEARCH_CACHE.get(cache_key)
    if cached is not None:
        return cached

    sections: list[dict[str, object]] = []
    for slug, _ in slug_paths:
        html = _load_doc(slug, locale)
        sections.extend(_extract_search_sections(slug, html))

    with _DOC_CACHE_LOCK:
        if len(_DOC_SEARCH_CACHE) >= _DOC_SEARCH_CACHE_MAX:
            _DOC_SEARCH_CACHE.clear()
        _DOC_SEARCH_CACHE[cache_key] = sections
    return sections


@router.get("/docs/search-index")
async def get_doc_search_index(locale: str = Query(_DEFAULT_LOCALE)):
    selected_locale = _normalize_locale(locale)
    sections = await asyncio.to_thread(_load_search_index, selected_locale)
    return APIResponseSuccess(data={"locale": selected_locale, "sections": sections})


@router.get("/docs/assets/{asset_path:path}", response_class=FileResponse, include_in_schema=False)
async def get_doc_asset(asset_path: str):
    return FileResponse(await asyncio.to_thread(_resolve_asset_path, asset_path))


@router.get("/docs/{slug}")
async def get_doc(slug: str, locale: str = Query(_DEFAULT_LOCALE)):
    selected_locale = _normalize_locale(locale)
    html = await asyncio.to_thread(_load_doc, slug, selected_locale)
    return APIResponseSuccess(
        data={
            "slug": slug,
            "locale": selected_locale,
            "html": html,
        }
    )


_CHANGELOG_HEADING_RE = re.compile(r"^##[ \t]+(.+?)[ \t]*$")
_CHANGELOG_TITLE_SPLIT_RE = re.compile(r"^(.+?)\s+-\s+(\d{4}-\d{2}-\d{2})$")
_CHANGELOG_COMPARE_RE = re.compile(
    r"^\[([^\]]+)\]\((https?://[^)\s]+/compare/[^)\s]+)\)[ \t]*$"
)

_CHANGELOG_CACHE_LOCK = threading.Lock()
_CHANGELOG_CACHE: dict[tuple[str, int, int, str], dict[str, object]] = {}
_CHANGELOG_CACHE_MAX = 8
_CHANGELOG_H3_RE = re.compile(r"^###[ \t]+(.+?)[ \t]*$")
_CHANGELOG_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_CHANGELOG_BULLET_LEAD_RE = re.compile(r"^[-*+][ \t]+")
_GENERIC_CHANGELOG_SECTIONS = {
    "问题修复",
    "修复",
    "其他",
    "其他改进",
    "bug fixes",
    "fixes",
    "other",
    "other improvements",
    "修正",
    "不具合修正",
    "その他",
    "その他の改善",
}


def _changelog_locale_and_path(locale: str | None) -> tuple[str, Path]:
    selected = _normalize_locale(locale)
    if selected == "zh-CN":
        return "zh-CN", REPO_ROOT / "CHANGELOG.md"
    if selected == "ja-JP":
        ja_path = REPO_ROOT / "CHANGELOG-ja.md"
        if ja_path.is_file():
            return "ja-JP", ja_path
    return "en-US", REPO_ROOT / "CHANGELOG-en.md"


def _changelog_asset_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme or parts.netloc or parts.path.startswith(("/", "#")):
        return url
    normalized = posixpath.normpath(unquote(parts.path).replace("\\", "/"))
    if normalized.startswith("docs/"):
        rel = normalized[len("docs/"):]
        if rel and not rel.startswith(".."):
            encoded_path = quote(rel, safe="/")
            return urlunsplit(("", "", with_root_path(f"/api/docs/assets/{encoded_path}"), parts.query, parts.fragment))
    return url


class _ChangelogTreeprocessor(Treeprocessor):
    def run(self, root):
        import xml.etree.ElementTree as etree

        for element in root.iter("a"):
            target = urlsplit(element.get("href", ""))
            if target.scheme.lower() in {"http", "https"} or (not target.scheme and target.netloc):
                element.set("target", "_blank")
                element.set("rel", "noopener noreferrer")

        for element in root.iter("img"):
            source = element.get("src")
            if source:
                element.set("src", _changelog_asset_url(source))
            element.set("loading", "lazy")
            element.set("decoding", "async")

        # Promote standalone image paragraphs to semantic figures with caption.
        for parent in root.iter():
            children = list(parent)
            for idx, child in enumerate(children):
                if child.tag != "p":
                    continue
                if (child.text or "").strip():
                    continue
                imgs = list(child)
                if len(imgs) != 1 or imgs[0].tag != "img" or (imgs[0].tail or "").strip():
                    continue
                img = imgs[0]
                fig = etree.Element("figure", {"class": "home-changelog-figure"})
                img.set("class", "home-changelog-img")
                fig.append(img)
                alt = (img.get("alt") or "").strip()
                if alt:
                    cap = etree.Element("figcaption", {"class": "home-changelog-caption"})
                    cap.text = alt
                    fig.append(cap)
                parent[idx] = fig
        return root


class _ChangelogExtension(Extension):
    def extendMarkdown(self, markdown: Markdown) -> None:
        markdown.treeprocessors.register(
            _ChangelogTreeprocessor(markdown),
            "changelog_resources",
            5,
        )


def _render_changelog_body(source: str) -> str:
    if not source.strip():
        return ""
    renderer = Markdown(
        extensions=["extra", _ChangelogExtension()],
        output_format="html5",
    )
    return renderer.convert(source)


def _strip_changelog_inline_md(text: str) -> str:
    cleaned = _CHANGELOG_MD_LINK_RE.sub(r"\1", text)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.rstrip("。")


def _extract_changelog_summary(lines: list[str], locale: str = _DEFAULT_LOCALE) -> str:
    section_titles: list[str] = []
    for raw in lines:
        match = _CHANGELOG_H3_RE.match(raw)
        if match:
            title = _strip_changelog_inline_md(match.group(1))
            if title:
                section_titles.append(title)

    is_single_generic = (
        len(section_titles) == 1
        and section_titles[0].strip().lower() in _GENERIC_CHANGELOG_SECTIONS
    )
    if section_titles and not is_single_generic:
        sep = ", " if _normalize_locale(locale) == "en-US" else "、"
        return sep.join(section_titles)

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith(("###", ">", "![", "[")):
            continue
        stripped = _CHANGELOG_BULLET_LEAD_RE.sub("", stripped)
        cleaned = _strip_changelog_inline_md(stripped)
        if cleaned:
            return cleaned

    return section_titles[0] if section_titles else ""


def _parse_changelog_records(
    source: str,
    locale: str = _DEFAULT_LOCALE,
) -> list[dict[str, str]]:
    sections: list[tuple[str, list[str]]] = []
    current_heading: str | None = None
    current_lines: list[str] = []

    for line in source.splitlines():
        match = _CHANGELOG_HEADING_RE.match(line)
        if match:
            if current_heading is not None:
                sections.append((current_heading, current_lines))
            current_heading = match.group(1).strip()
            current_lines = []
        elif current_heading is not None:
            current_lines.append(line)

    if current_heading is not None:
        sections.append((current_heading, current_lines))

    records: list[dict[str, str]] = []
    for index, (heading, lines) in enumerate(sections):
        title_match = _CHANGELOG_TITLE_SPLIT_RE.match(heading)
        if title_match:
            version = title_match.group(1).strip()
            date = title_match.group(2).strip()
        else:
            version = heading
            date = ""

        # Trim trailing blank lines and extract standalone compare link if present.
        trimmed = list(lines)
        while trimmed and not trimmed[-1].strip():
            trimmed.pop()
        compare_url = ""
        compare_label = ""
        if trimmed:
            cmp_match = _CHANGELOG_COMPARE_RE.match(trimmed[-1].strip())
            if cmp_match:
                compare_label = cmp_match.group(1).strip()
                compare_url = cmp_match.group(2).strip()
                trimmed.pop()
                while trimmed and not trimmed[-1].strip():
                    trimmed.pop()

        body_md = "\n".join(trimmed).strip()
        records.append(
            {
                "id": f"rel-{index}-{_slugify_heading(version, '-')}",
                "version": version,
                "date": date,
                "summary": _extract_changelog_summary(trimmed, locale),
                "compare_url": compare_url,
                "compare_label": compare_label,
                "body_md": body_md,
            }
        )
    return records


def _serialize_changelog_record(
    record: dict[str, str],
    *,
    html: str | None = None,
) -> dict[str, str]:
    payload = {
        "id": record["id"],
        "version": record["version"],
        "date": record["date"],
        "summary": record["summary"],
        "compare_url": record["compare_url"],
        "compare_label": record["compare_label"],
    }
    if html is not None:
        payload["html"] = html
    return payload


def _parse_changelog_entries(
    source: str,
    locale: str = _DEFAULT_LOCALE,
) -> list[dict[str, str]]:
    records = _parse_changelog_records(source, locale=locale)
    return [
        _serialize_changelog_record(record, html=_render_changelog_body(record["body_md"]))
        for record in records
    ]


def _load_changelog_bundle(locale: str | None) -> tuple[str, dict[str, object]]:
    effective_locale, path = _changelog_locale_and_path(locale)
    if not path.is_file():
        return effective_locale, {"records": [], "by_id": {}, "html": {}}
    st = path.stat()
    cache_key = (str(path), st.st_mtime_ns, st.st_size, get_root_path())
    with _CHANGELOG_CACHE_LOCK:
        cached = _CHANGELOG_CACHE.get(cache_key)
    if cached is not None:
        return effective_locale, cached

    source = path.read_text(encoding="utf-8")
    records = _parse_changelog_records(source, locale=effective_locale)
    bundle: dict[str, object] = {
        "records": records,
        "by_id": {record["id"]: record for record in records},
        "html": {},
    }
    with _CHANGELOG_CACHE_LOCK:
        if len(_CHANGELOG_CACHE) >= _CHANGELOG_CACHE_MAX:
            _CHANGELOG_CACHE.clear()
        _CHANGELOG_CACHE[cache_key] = bundle
    return effective_locale, bundle


def _render_cached_changelog_html(bundle: dict[str, object], record: dict[str, str]) -> str:
    entry_id = record["id"]
    html_map: dict[str, str] = bundle["html"]  # type: ignore[assignment]
    with _CHANGELOG_CACHE_LOCK:
        cached_html = html_map.get(entry_id)
    if cached_html is not None:
        return cached_html
    rendered = _render_changelog_body(record["body_md"])
    with _CHANGELOG_CACHE_LOCK:
        html_map[entry_id] = rendered
    return rendered


def _changelog_page(locale: str | None, offset: int = 0, limit: int = 8) -> dict[str, object]:
    requested_locale = _normalize_locale(locale)
    effective_locale, bundle = _load_changelog_bundle(requested_locale)
    records: list[dict[str, str]] = bundle["records"]  # type: ignore[assignment]
    total = len(records)
    page_records = records[offset : offset + limit]
    page = [
        _serialize_changelog_record(
            record,
            html=_render_cached_changelog_html(bundle, record),
        )
        for record in page_records
    ]
    return {
        "locale": requested_locale,
        "effective_locale": effective_locale,
        "total": total,
        "offset": offset,
        "limit": limit,
        "has_more": offset + len(page) < total,
        "entries": page,
    }


def _changelog_index(
    locale: str | None,
    include_version: str | None = None,
) -> dict[str, object]:
    requested_locale = _normalize_locale(locale)
    effective_locale, bundle = _load_changelog_bundle(requested_locale)
    records: list[dict[str, str]] = bundle["records"]  # type: ignore[assignment]

    target_index = 0 if records else -1
    normalized_ver = (include_version or "").strip()
    if normalized_ver and records:
        for idx, record in enumerate(records):
            if record["version"] == normalized_ver:
                target_index = idx
                break

    entries: list[dict[str, str]] = []
    for idx, record in enumerate(records):
        html = (
            _render_cached_changelog_html(bundle, record)
            if idx == target_index
            else None
        )
        entries.append(_serialize_changelog_record(record, html=html))

    return {
        "locale": requested_locale,
        "effective_locale": effective_locale,
        "total": len(records),
        "entries": entries,
    }


def _changelog_entry(locale: str | None, entry_id: str) -> dict[str, object] | None:
    requested_locale = _normalize_locale(locale)
    effective_locale, bundle = _load_changelog_bundle(requested_locale)
    by_id: dict[str, dict[str, str]] = bundle["by_id"]  # type: ignore[assignment]
    record = by_id.get(entry_id)
    if record is None:
        return None
    html = _render_cached_changelog_html(bundle, record)
    return {
        "locale": requested_locale,
        "effective_locale": effective_locale,
        "entry": _serialize_changelog_record(record, html=html),
    }


@router.get("/changelog")
async def get_changelog(
    locale: str = Query(_DEFAULT_LOCALE),
    offset: int = Query(0, ge=0),
    limit: int = Query(8, ge=1, le=50),
):
    data = await asyncio.to_thread(_changelog_page, locale, offset, limit)
    return APIResponseSuccess(data=data)


@router.get("/changelog/index")
async def get_changelog_index(
    locale: str = Query(_DEFAULT_LOCALE),
    version: str | None = Query(None),
):
    data = await asyncio.to_thread(_changelog_index, locale, version)
    return APIResponseSuccess(data=data)


@router.get("/changelog/entry/{entry_id}")
async def get_changelog_entry(
    entry_id: str,
    locale: str = Query(_DEFAULT_LOCALE),
):
    data = await asyncio.to_thread(_changelog_entry, locale, entry_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Changelog entry not found")
    return APIResponseSuccess(data=data)
