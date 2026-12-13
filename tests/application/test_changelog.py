"""Tests for the read-only /api/changelog endpoint and Markdown parser."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from backend import constants
from backend.server.routes import docs as docs_routes


class ChangelogRouteTests(unittest.TestCase):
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
