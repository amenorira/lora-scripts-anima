"""Tests for the read-only /api/changelog endpoint and Markdown parser."""

from __future__ import annotations

from pathlib import Path
import tempfile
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

    def test_changelog_locale_mapping_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "CHANGELOG.md").write_text("# Changelog\n", encoding="utf-8")
            (root / "CHANGELOG-en.md").write_text("# Changelog\n", encoding="utf-8")

            with patch.object(docs_routes, "REPO_ROOT", root):
                self.assertEqual(
                    docs_routes._changelog_locale_and_path("zh-CN"),
                    ("zh-CN", root / "CHANGELOG.md"),
                )
                self.assertEqual(
                    docs_routes._changelog_locale_and_path("en-US"),
                    ("en-US", root / "CHANGELOG-en.md"),
                )
                # Missing CHANGELOG-ja.md falls back cleanly to CHANGELOG-en.md.
                self.assertEqual(
                    docs_routes._changelog_locale_and_path("ja-JP"),
                    ("en-US", root / "CHANGELOG-en.md"),
                )

                (root / "CHANGELOG-ja.md").write_text("# Changelog\n", encoding="utf-8")
                self.assertEqual(
                    docs_routes._changelog_locale_and_path("ja-JP"),
                    ("ja-JP", root / "CHANGELOG-ja.md"),
                )

    def test_repo_changelogs_have_matching_versions_and_valid_images(self):
        import re

        img_re = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
        sources = {
            locale: (docs_routes.REPO_ROOT / filename).read_text(encoding="utf-8")
            for locale, filename in (
                ("zh-CN", "CHANGELOG.md"),
                ("en-US", "CHANGELOG-en.md"),
                ("ja-JP", "CHANGELOG-ja.md"),
            )
        }
        parsed = {locale: docs_routes._parse_changelog_entries(src) for locale, src in sources.items()}
        self.assertEqual(
            [(e["version"], e["date"], e["compare_url"]) for e in parsed["ja-JP"]],
            [(e["version"], e["date"], e["compare_url"]) for e in parsed["zh-CN"]],
        )
        self.assertEqual(len(parsed["ja-JP"]), len(parsed["en-US"]))
        for locale, src in sources.items():
            images = img_re.findall(src)
            self.assertGreater(len(images), 0, locale)
            for rel_path in images:
                self.assertIn(f".{locale}.", rel_path)
                self.assertTrue((docs_routes.REPO_ROOT / rel_path).is_file(), f"Missing image in {locale}: {rel_path}")


if __name__ == "__main__":
    unittest.main()
