"""Tests for the read-only /api/changelog endpoint and Markdown parser."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from backend import constants
from backend.server.routes import docs as docs_routes


class ChangelogRouteTests(unittest.TestCase):
    def test_chinese_and_english_and_japanese_fallback(self):
        zh_data = docs_routes._changelog_page("zh-CN", offset=0, limit=3)
        self.assertEqual(zh_data["locale"], "zh-CN")
        self.assertEqual(zh_data["effective_locale"], "zh-CN")
        self.assertGreater(zh_data["total"], 3)
        self.assertTrue(zh_data["has_more"])
        self.assertEqual(len(zh_data["entries"]), 3)
        self.assertTrue(zh_data["entries"][0]["version"].startswith("v"))

        # Japanese requests must fall back to the English changelog.
        ja_data = docs_routes._changelog_page("ja-JP", offset=0, limit=3)
        self.assertEqual(ja_data["locale"], "ja-JP")
        self.assertEqual(ja_data["effective_locale"], "en-US")
        en_data = docs_routes._changelog_page("en-US", offset=0, limit=3)
        self.assertEqual(ja_data["entries"], en_data["entries"])

        # Pagination via offset/limit.
        p2 = docs_routes._changelog_page("zh-CN", offset=2, limit=2)
        self.assertEqual(p2["offset"], 2)
        self.assertEqual(len(p2["entries"]), 2)
        self.assertEqual(p2["entries"][0]["version"], zh_data["entries"][2]["version"])

    def test_compare_link_and_image_asset_rewriting(self):
        sample_md = """# Changelog

## v26.1201.00001 - 2026-12-01

- Main update item

![监控概览](docs/images/monitor-overview.zh-CN.jpg)

[完整变更](https://github.com/amenorira/lora-scripts-anima/compare/v1...v2)

## v26.1130.00001 - 2026-11-30

- Older item
"""
        with patch.object(constants, "get_root_path", return_value="/proxy"):
            entries = docs_routes._parse_changelog_entries(sample_md)

        self.assertEqual(len(entries), 2)
        first = entries[0]
        self.assertEqual(first["version"], "v26.1201.00001")
        self.assertEqual(first["date"], "2026-12-01")
        self.assertEqual(first["compare_label"], "完整变更")
        self.assertEqual(
            first["compare_url"],
            "https://github.com/amenorira/lora-scripts-anima/compare/v1...v2",
        )
        self.assertIn('src="/proxy/api/docs/assets/images/monitor-overview.zh-CN.jpg"', first["html"])
        self.assertIn('loading="lazy"', first["html"])
        self.assertIn('decoding="async"', first["html"])
        self.assertIn('<figure class="home-changelog-figure">', first["html"])
        self.assertIn('<figcaption class="home-changelog-caption">监控概览</figcaption>', first["html"])
        # Standalone compare link is extracted to metadata, not duplicated in body.
        self.assertNotIn("compare/v1...v2", first["html"])


if __name__ == "__main__":
    unittest.main()
