"""Tests for parameter documentation endpoints, ordering, and section search index."""

from __future__ import annotations

import asyncio
import unittest

from backend.server.routes import docs as docs_routes


class ParameterDocsRouteTests(unittest.TestCase):
    def test_list_docs_uses_explicit_two_group_order(self):
        response = asyncio.run(docs_routes.list_docs(locale="zh-CN"))
        documents = response.data["documents"]
        self.assertEqual(
            [(doc["category"], doc["slug"]) for doc in documents],
            [
                ("training", "optimizers"),
                ("training", "timesteps"),
                ("training", "memory-optimization"),
                ("training", "dataset-diagnostics"),
                ("network", "network-parameters"),
                ("network", "lora-plus"),
                ("network", "adaln"),
                ("network", "matrix-preview"),
            ],
        )

    def test_get_doc_omits_unused_toc_and_renders_h4_anchors(self):
        response = asyncio.run(docs_routes.get_doc("memory-optimization", locale="zh-CN"))
        self.assertEqual(response.data["slug"], "memory-optimization")
        self.assertNotIn("toc", response.data)
        self.assertIn('id="moss-skip-4090"', response.data["html"])
        self.assertIn('<div class="docs-table-wrap">', response.data["html"])

        ts_response = asyncio.run(docs_routes.get_doc("timesteps", locale="zh-CN"))
        self.assertIn('class="docs-table-sticky-first"', ts_response.data["html"])
        self.assertIn('class="docs-zoomable-img"', ts_response.data["html"])

    def test_search_index_extracts_sections_codes_and_h4_anchors(self):
        response = asyncio.run(docs_routes.get_doc_search_index(locale="zh-CN"))
        self.assertEqual(response.data["locale"], "zh-CN")
        sections = response.data["sections"]
        self.assertGreater(len(sections), 50)

        h4_anchors = {s["anchor"] for s in sections if s["slug"] == "memory-optimization" and s["level"] == 4}
        self.assertIn("moss-skip-4090", h4_anchors)
        self.assertIn("moss-swap-h2d", h4_anchors)

        prodigy_hits = [
            s for s in sections
            if s["slug"] == "optimizers" and "d_coef" in s["codes"]
        ]
        self.assertTrue(prodigy_hits, "expected d_coef code token in optimizers search index")


if __name__ == "__main__":
    unittest.main()
