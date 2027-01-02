"""Tests for Markdown documentation and /api/changelog endpoints."""

from __future__ import annotations

import asyncio
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from PIL import Image

from backend import constants
from backend.server.routes import docs as docs_routes


class ParameterDocsRouteTests(unittest.TestCase):
    def test_get_doc_renders_anchors_wide_tables_images_search_and_blocks_traversal(self):
        sample_md = (
            "# Guide\n\n## Overview\n\nUse `lr_scheduler`, `d_coef`, `D_COEF`.\n\n"
            "<!-- doc-anchor: custom-h4-anchor -->\n#### Deep Option\n\nUses `custom_flag`.\n\n"
            '<a name="legacy-anchor"></a>\n#### Legacy\n\n'
            "| A | B | C | D | E | F |\n| - | - | - | - | - | - |\n| 1 | 2 | 3 | 4 | 5 | 6 |\n\n"
            "![Diagram](../images/chart.png)\n\n[Ext](https://example.invalid/doc)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = Path(tmp) / "docs"
            (docs_dir / "parameters").mkdir(parents=True)
            (docs_dir / "images").mkdir(parents=True)
            (docs_dir / "parameters" / "demo.zh-CN.md").write_text(sample_md, encoding="utf-8")
            Image.new("RGB", (64, 32), (10, 20, 30)).save(docs_dir / "images" / "chart.png")
            (Path(tmp) / "secret.txt").write_text("nope", encoding="utf-8")
            fake_docs = {"demo": {"category": "training", "order": 10, "files": {"zh-CN": "parameters/demo.zh-CN.md"}}}
            with (
                patch.object(docs_routes, "DOCS_DIR", docs_dir),
                patch.object(docs_routes, "_DOCUMENTS", fake_docs),
                patch.object(docs_routes, "_DOC_CACHE", {}),
                patch.object(docs_routes, "_DOC_SEARCH_CACHE", {}),
                patch.object(constants, "get_root_path", return_value="/proxy"),
            ):
                resp = asyncio.run(docs_routes.get_doc("demo", locale="zh-CN"))
                html = resp.data["html"]
                self.assertNotIn("toc", resp.data)
                for needle in (
                    'id="custom-h4-anchor"', 'id="legacy-anchor"', '<div class="docs-table-wrap">',
                    'class="docs-table-sticky-first"', 'class="docs-zoomable-img"',
                    'src="/proxy/api/docs/assets/images/chart.png"', 'width="64"', 'height="32"',
                    'rel="noopener noreferrer"',
                ):
                    self.assertIn(needle, html)

                sections = asyncio.run(docs_routes.get_doc_search_index(locale="zh-CN")).data["sections"]
                by_anchor = {s["anchor"]: s for s in sections}
                self.assertEqual((by_anchor["custom-h4-anchor"]["level"], by_anchor["custom-h4-anchor"]["codes"]), (4, ["custom_flag"]))
                self.assertIn("legacy-anchor", by_anchor)
                self.assertEqual(next(s for s in sections if s["heading"] == "Overview")["codes"], ["lr_scheduler", "d_coef"])

                self.assertEqual(docs_routes._resolve_asset_path("images/chart.png"), (docs_dir / "images" / "chart.png").resolve())
                for bad in ("../secret.txt", "images/../../secret.txt", "/etc/passwd", "images/missing.png"):
                    with self.assertRaises(HTTPException) as ctx:
                        docs_routes._resolve_asset_path(bad)
                    self.assertEqual(ctx.exception.status_code, 404, bad)
                with self.assertRaises(HTTPException) as missing:
                    asyncio.run(docs_routes.get_doc("unknown-slug", locale="zh-CN"))
                self.assertEqual(missing.exception.status_code, 404)


class ChangelogRouteTests(unittest.TestCase):
    def test_compare_link_and_image_asset_rewriting(self):
        sample_md = (
            "# Changelog\n\n## v26.1201.00001 - 2026-12-01\n\n- Main item\n\n"
            "![监控概览](docs/images/monitor-overview.zh-CN.jpg)\n\n"
            "[完整变更](https://github.com/amenorira/lora-scripts-anima/compare/v1...v2)\n\n"
            "## v26.1130.00001 - 2026-11-30\n\n- Older item\n"
        )
        with patch.object(constants, "get_root_path", return_value="/proxy"):
            entries = docs_routes._parse_changelog_entries(sample_md)

        self.assertEqual(len(entries), 2)
        first = entries[0]
        self.assertEqual(
            (first["version"], first["date"], first["compare_label"], first["compare_url"]),
            ("v26.1201.00001", "2026-12-01", "完整变更", "https://github.com/amenorira/lora-scripts-anima/compare/v1...v2"),
        )
        for needle in (
            'src="/proxy/api/docs/assets/images/monitor-overview.zh-CN.jpg"',
            'loading="lazy"', 'decoding="async"',
            '<figure class="home-changelog-figure">', '<figcaption class="home-changelog-caption">监控概览</figcaption>',
        ):
            self.assertIn(needle, first["html"])
        self.assertNotIn("compare/v1...v2", first["html"])

    def test_changelog_locale_mapping_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("CHANGELOG.md", "CHANGELOG-en.md"):
                (root / name).write_text("# Changelog\n", encoding="utf-8")
            with patch.object(docs_routes, "REPO_ROOT", root):
                self.assertEqual(docs_routes._changelog_locale_and_path("zh-CN"), ("zh-CN", root / "CHANGELOG.md"))
                self.assertEqual(docs_routes._changelog_locale_and_path("en-US"), ("en-US", root / "CHANGELOG-en.md"))
                self.assertEqual(docs_routes._changelog_locale_and_path("ja-JP"), ("en-US", root / "CHANGELOG-en.md"))
                (root / "CHANGELOG-ja.md").write_text("# Changelog\n", encoding="utf-8")
                self.assertEqual(docs_routes._changelog_locale_and_path("ja-JP"), ("ja-JP", root / "CHANGELOG-ja.md"))

    def test_repo_changelogs_have_matching_versions_and_valid_images(self):
        img_re = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
        sources = {
            loc: (docs_routes.REPO_ROOT / fn).read_text(encoding="utf-8")
            for loc, fn in (("zh-CN", "CHANGELOG.md"), ("en-US", "CHANGELOG-en.md"), ("ja-JP", "CHANGELOG-ja.md"))
        }
        parsed = {loc: docs_routes._parse_changelog_entries(src) for loc, src in sources.items()}
        self.assertEqual(
            [(e["version"], e["date"], e["compare_url"]) for e in parsed["ja-JP"]],
            [(e["version"], e["date"], e["compare_url"]) for e in parsed["zh-CN"]],
        )
        self.assertEqual(len(parsed["ja-JP"]), len(parsed["en-US"]))
        for loc, src in sources.items():
            images = img_re.findall(src)
            self.assertGreater(len(images), 0, loc)
            for rel in images:
                self.assertIn(f".{loc}.", rel)
                self.assertTrue((docs_routes.REPO_ROOT / rel).is_file(), f"Missing image in {loc}: {rel}")

    def test_summary_extraction_and_index_with_lazy_entry(self):
        sample_md = (
            "# Changelog\n\n## v26.1229.2b052 - 2026-12-29\n\n本次更新。\n\n"
            "### 训练监控升级\n\n- **输出管理**：重构。\n\n### 侧栏与默认主题\n\n- **ComfyUI**：默认。\n\n"
            "[完整变更](https://github.com/amenorira/lora-scripts-anima/compare/v1...v2)\n\n"
            "## v26.1220.13658 - 2026-12-20\n\n更改项目许可证为 MITNC-1.0（MIT + NO CLAUDE）。\n\n"
            "## v26.1129.0fbe4 - 2026-11-29\n\n### 问题修复\n\n- 修复训练监控中 `speed` 读数异常的问题。\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "CHANGELOG.md").write_text(sample_md, encoding="utf-8")
            (root / "CHANGELOG-en.md").write_text("# Changelog\n\n## v26.1229.2b052 - 2026-12-29\n\n### Monitor\n\n### Theme\n", encoding="utf-8")
            with patch.object(docs_routes, "REPO_ROOT", root), patch.object(docs_routes, "_CHANGELOG_CACHE", {}):
                entries = docs_routes._changelog_index("zh-CN", include_version="v26.1220.13658")["entries"]
                self.assertEqual(
                    [e["summary"] for e in entries],
                    ["训练监控升级、侧栏与默认主题", "更改项目许可证为 MITNC-1.0（MIT + NO CLAUDE）", "修复训练监控中 speed 读数异常的问题"],
                )
                self.assertEqual(["html" in e for e in entries], [False, True, False])
                self.assertIn("训练监控升级", docs_routes._changelog_entry("zh-CN", entries[0]["id"])["entry"]["html"])
                self.assertIsNone(docs_routes._changelog_entry("zh-CN", "rel-missing"))
                self.assertEqual(docs_routes._changelog_index("en-US")["entries"][0]["summary"], "Monitor, Theme")


if __name__ == "__main__":
    unittest.main()
