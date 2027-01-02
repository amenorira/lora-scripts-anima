import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend.tageditor import dictionary, routes
from backend.tageditor.core import build_image_entry, caption_revision, read_caption_snapshot, restore_caption_state
from backend.tageditor.repository import save_caption_transaction, restore_timeline_event
from backend.tageditor.sessions import DatasetSessionService
from backend.tageditor.snapshots import create_snapshot, restore_snapshot
from backend.tageditor.timeline import TimelineStore


class TagEditorTransactionTests(unittest.TestCase):
    def test_raw_text_round_trip_noop_and_timeline_restore(self):
        for extension in (".txt", ".caption"):
            with self.subTest(extension=extension), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                image = root / "a.png"
                image.touch()
                caption = image.with_suffix(extension)
                original = "\ufeff  描述,  with spaces\r\n\r\n---===--- # long\n  尾段\r\n  "
                caption.write_bytes(original.encode("utf-8"))
                before_stat = caption.stat().st_mtime_ns
                text, revision, _ = read_caption_snapshot(caption)
                self.assertEqual(text, original)
                store = TimelineStore(root / "timeline.sqlite3")
                with patch("backend.tageditor.repository.timeline_store", store):
                    noop = save_caption_transaction(root, [{"path": str(image), "tags": text, "expected_revision": revision}])
                    self.assertEqual(noop["saved"], 0)
                    self.assertEqual(caption.stat().st_mtime_ns, before_stat)
                    edited = original.replace("尾段", "新尾段, with commas")
                    saved = save_caption_transaction(root, [{"path": str(image), "tags": edited, "expected_revision": revision}])
                    self.assertEqual(caption.read_bytes(), edited.encode("utf-8"))
                    changes = store.changes_for(saved["timeline_event"]["id"], root)
                    self.assertEqual(changes[0]["before_text"], original)
                    self.assertEqual(changes[0]["after_text"], edited)
                    restore_timeline_event(root, saved["timeline_event"]["id"])
                self.assertEqual(caption.read_bytes(), original.encode("utf-8"))

    def test_transaction_rolls_back_all_applied_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first = root / "a.png"
            second = root / "b.png"
            first.touch()
            second.touch()
            first.with_suffix(".txt").write_text("old", encoding="utf-8")

            def writer(path, tags):
                if path == second.with_suffix(".txt"):
                    return False
                path.write_text(tags, encoding="utf-8")
                return True

            result = save_caption_transaction(root, [
                {"path": str(first), "tags": "new-a"},
                {"path": str(second), "tags": "new-b"},
            ], writer=writer)

            self.assertTrue(result["rolled_back"])
            self.assertEqual(result["saved"], 0)
            self.assertEqual(first.with_suffix(".txt").read_text(encoding="utf-8"), "old")
            self.assertFalse(second.with_suffix(".txt").exists())

    def test_revision_conflict_aborts_without_writing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image = root / "a.png"
            caption = root / "a.txt"
            image.touch()
            caption.write_text("old", encoding="utf-8")
            stale = caption_revision(caption)
            caption.write_text("external", encoding="utf-8")

            result = save_caption_transaction(root, [{
                "path": str(image), "tags": "draft", "expected_revision": stale,
            }])

            self.assertTrue(result["aborted"])
            self.assertEqual(result["saved"], 0)
            self.assertEqual(len(result["conflicts"]), 1)
            self.assertEqual(result["conflicts"][0]["error_code"], "tageditor_external_change")
            self.assertEqual(result["conflicts"][0]["path"], str(image.resolve()))
            self.assertEqual(caption.read_text(encoding="utf-8"), "external")


    def test_shared_caption_disagreeing_aliases_abort_before_any_write(self):
        for values in (("first", "second"), ("original", "edit"), ("edit", "original")):
            with self.subTest(values=values), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                images = [root / "same.png", root / "same.jpg", root / "other.png"]
                for image in images:
                    image.touch()
                caption = root / "same.txt"
                caption.write_text("original", encoding="utf-8")
                with patch("backend.tageditor.repository.timeline_store.record") as record:
                    result = save_caption_transaction(root, [
                        {"path": str(image), "tags": text} for image, text in zip(images, (*values, "other edit"))
                    ])
                self.assertTrue(result["aborted"])
                self.assertEqual(result["saved"], 0)
                self.assertEqual({item["path"] for item in result["conflicts"]}, {str(image) for image in images[:2]})
                self.assertEqual({item["error_code"] for item in result["conflicts"]}, {"tageditor_shared_caption_conflict"})
                self.assertEqual(caption.read_text(encoding="utf-8"), "original")
                self.assertFalse((root / "other.txt").exists())
                record.assert_not_called()

    def test_tag_editor_rejects_invalid_unicode_without_replacing_original(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "sample.txt"
            original = "原文\r\n".encode("utf-8")
            output.write_bytes(original)
            with self.assertRaises(UnicodeEncodeError):
                restore_caption_state(output, True, "invalid \ud800")
            self.assertEqual(output.read_bytes(), original)
            self.assertEqual(list(output.parent.iterdir()), [output])


class TagEditorSessionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.service = DatasetSessionService()
        self.enterContext(patch.object(routes, "dataset_sessions", self.service))
        self.enterContext(patch("backend.tageditor.repository.timeline_store", TimelineStore(self.root / "timeline.sqlite3")))

    def test_initial_scan_matches_standalone_reads_and_keeps_conflicts(self):
        nested = self.root / "sub"
        nested.mkdir()
        images = [self.root / "plain.jpg", nested / "both.png", nested / "other.webp", nested / "mixed.png"]
        for image in images:
            image.touch()
        (nested / "both.txt").write_bytes(b"preferred")
        (nested / "both.caption").write_bytes(b"other")
        (nested / "other.caption").write_bytes(b"caption")
        (nested / "mixed.TXT").write_bytes(b"mixed")
        (nested / "broken.png").touch()
        (nested / "broken.txt").write_bytes(b"\xff")
        session = self.service.create(str(self.root))
        self.assertEqual(list(session.images), sorted(
            [build_image_entry(p, self.root) for p in images], key=lambda item: item["name"],
        ))
        self.assertEqual(session.unreadable_paths, (str(nested / "broken.png"),))
        self.assertEqual(len(self.service.create(str(self.root), recursive=False).images), 1)

    def test_parallel_session_read_matches_serial_order_including_unreadable(self):
        from backend.tageditor import sessions as session_mod
        from backend.tageditor.core import dataset_disk_state

        for idx in range(70):
            img = self.root / f"img_{idx:03d}.png"
            img.touch()
            if idx in (5, 33, 68):
                img.with_suffix(".txt").write_bytes(b"\xff\xfe")
            elif idx % 2 == 0:
                img.with_suffix(".txt").write_text(f"tag_{idx}, shared", encoding="utf-8")

        scan = {}
        image_paths, _ = dataset_disk_state(self.root, True, scan=scan)
        self.assertEqual(len(image_paths), 70)

        parallel_images, parallel_unreadable = session_mod._read_session_images(self.root, image_paths, scan=scan)
        with patch.object(session_mod, "_PARALLEL_READ_THRESHOLD", 10_000):
            serial_images, serial_unreadable = session_mod._read_session_images(self.root, image_paths, scan=scan)

        self.assertEqual(list(parallel_images.keys()), list(serial_images.keys()))
        self.assertEqual(parallel_images, serial_images)
        self.assertEqual(parallel_unreadable, serial_unreadable)
        self.assertEqual(len(parallel_unreadable), 3)

    def test_page_caption_overrides_cache_reuse_and_invalidation(self):
        for idx in range(70):
            img = self.root / f"img_{idx:03d}.png"
            img.touch()
            img.with_suffix(".txt").write_text(f"base_{idx}, common", encoding="utf-8")

        session = self.service.create(str(self.root))
        first_path = str(self.root / "img_000.png")
        second_path = str(self.root / "img_001.png")

        # 1. Non-tag query reuses session.queries and overlays caption_overrides only on returned page.
        with patch.object(DatasetSessionService, "_filter_images", wraps=DatasetSessionService._filter_images) as spy_filter:
            base_p1 = self.service.page(session.id, page=1, page_size=30, sort_by="name")
            ov1_p1 = self.service.page(session.id, page=1, page_size=30, sort_by="name",
                                       caption_overrides={first_path: "draft_one"})
            ov1_p2 = self.service.page(session.id, page=2, page_size=30, sort_by="name",
                                       caption_overrides={first_path: "draft_one"})
            ov2_p1 = self.service.page(session.id, page=1, page_size=30, sort_by="name",
                                       caption_overrides={first_path: "draft_two"})
            after_base = self.service.page(session.id, page=1, page_size=30, sort_by="name")

            self.assertEqual(spy_filter.call_count, 1)
            self.assertEqual(base_p1["items"][0]["tags"], "base_0, common")
            self.assertEqual(ov1_p1["items"][0]["tags"], "draft_one")
            self.assertEqual(len(ov1_p2["items"]), 30)
            self.assertEqual(ov2_p1["items"][0]["tags"], "draft_two")
            self.assertEqual(after_base["items"][0]["tags"], "base_0, common")

        # 2. Tag-dependent queries hit per-session override LRU across pages and invalidate immediately on change.
        with patch.object(DatasetSessionService, "_filter_images", wraps=DatasetSessionService._filter_images) as spy_filter:
            ov_a = {first_path: "alpha, beta, gamma, delta, epsilon"}
            p1 = self.service.page(session.id, page=1, page_size=30, sort_by="tagCount", sort_asc=False,
                                   caption_overrides=ov_a)
            p2 = self.service.page(session.id, page=2, page_size=30, sort_by="tagCount", sort_asc=False,
                                   caption_overrides=ov_a)
            self.assertEqual(spy_filter.call_count, 1)
            self.assertEqual(p1["items"][0]["path"], first_path)
            self.assertEqual(len(p2["items"]), 30)

            # Updating override invalidates the cached result immediately.
            ov_b = {second_path: "a, b, c, d, e, f"}
            p1_updated = self.service.page(session.id, page=1, page_size=30, sort_by="tagCount", sort_asc=False,
                                           caption_overrides=ov_b)
            self.assertEqual(spy_filter.call_count, 2)
            self.assertEqual(p1_updated["items"][0]["path"], second_path)

            # Secondary sort by tagCount and tag filters must also respect overrides.
            filtered = self.service.page(session.id, page=1, page_size=30, include_tags=("epsilon",),
                                         caption_overrides=ov_a)
            self.assertEqual([item["path"] for item in filtered["items"]], [first_path])
            notag = self.service.page(session.id, page=1, page_size=30, quick_filter="notag",
                                      caption_overrides={first_path: ""})
            self.assertEqual([item["path"] for item in notag["items"]], [first_path])

    async def test_save_refreshes_shared_caption_and_external_changes_without_reloading(self):
        a, b, removed = (self.root / name for name in ("same.png", "same.jpg", "gone.png"))
        for image in (a, b, removed):
            image.touch()
        caption = a.with_suffix(".txt")
        caption.write_bytes(b"old")
        original = caption.stat()
        session = self.service.create(str(self.root))
        other = self.service.create(str(self.root))
        removed.unlink()
        (self.root / "added.png").touch()

        def preserve_timestamp(path, text):
            path.write_text(text, encoding="utf-8")
            os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
            return True

        with patch.object(routes, "write_tags", preserve_timestamp):
            result = await routes.save_all_tags({
                "dir": str(self.root), "session_id": session.id, "since_generation": 1,
                "images": [{"path": str(a), "tags": "new", "expected_revision": caption_revision(caption)}],
            })
        data = result["data"]["session_update"]
        self.assertEqual((data["session_id"], data["generation"]), (session.id, 2))
        self.assertEqual(data["removed_paths"], (str(removed),))
        self.assertEqual(data["tags"], [{"tag": "new", "count": 2}])
        self.assertEqual(data["no_tag_count"], 1)
        self.assertEqual({item["name"] for item in data["changed_images"]}, {"same.png", "same.jpg", "added.png"})
        fresh = self.service.create(str(self.root))
        self.assertEqual(self.service.get(session.id).images, fresh.images)
        self.assertEqual(data["revision"], fresh.revision)
        self.assertIsNone(self.service.refresh(session.id, since_generation=2))
        with self.assertRaises(KeyError):
            self.service.get(other.id)

    async def test_expired_session_does_not_fail_a_committed_write_or_leak_another_directory(self):
        image = self.root / "a.png"
        image.touch()
        other = self.root / "other"
        other.mkdir()
        previous = self.service.create(str(self.root))
        unrelated = self.service.create(str(other))
        for sid in (unrelated.id, "expired"):
            result = await routes.save_all_tags({
                "dir": str(self.root), "session_id": sid, "since_generation": 1,
                "images": [{"path": str(image), "tags": sid}],
            })
            self.assertEqual(result["data"]["saved"], 1)
            self.assertNotIn("session_update", result["data"])
        self.assertEqual(self.service.get(unrelated.id).generation, 1)
        with self.assertRaises(KeyError):
            self.service.get(previous.id)

    async def test_save_does_not_replay_a_refresh_that_predates_the_write(self):
        image = self.root / "a.png"
        image.touch()
        session = self.service.create(str(self.root))
        (self.root / "added.png").touch()
        self.assertEqual(self.service.refresh(session.id, since_generation=1).generation, 2)
        result = await routes.save_all_tags({
            "dir": str(self.root), "session_id": session.id, "since_generation": 1,
            "images": [{"path": str(image), "tags": "saved"}],
        })
        self.assertNotIn("session_update", result["data"])
        self.assertEqual(image.with_suffix(".txt").read_bytes(), b"saved")
        with self.assertRaises(KeyError):
            self.service.get(session.id)


class TagEditorSnapshotCompatibilityTests(unittest.TestCase):
    def test_snapshot_restore_is_exact_and_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            original = root / "a.txt"
            original.write_text("old", encoding="utf-8")
            snapshot = create_snapshot(str(root))
            original.write_text("new", encoding="utf-8")
            added = root / "later.caption"
            added.write_text("later", encoding="utf-8")

            self.assertTrue(restore_snapshot(str(root), snapshot["id"]))
            self.assertEqual(original.read_text(encoding="utf-8"), "old")
            self.assertFalse(added.exists())

            malicious_id = "malicious"
            malicious_zip = root / ".snapshots" / f"{malicious_id}.zip"
            with zipfile.ZipFile(malicious_zip, "w") as archive:
                archive.writestr("../escape.txt", "bad")
            with self.assertRaisesRegex(ValueError, "越界"):
                restore_snapshot(str(root), malicious_id)
            self.assertFalse((root.parent / "escape.txt").exists())


    def test_snapshot_restore_rolls_back_exact_text_on_failure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first = root / "a.txt"
            second = root / "b.txt"
            first.write_text("  original a\n\n", encoding="utf-8")
            second.write_text("original b", encoding="utf-8")
            snapshot = create_snapshot(str(root))
            raw_before = b"\xef\xbb\xbf  changed a\r\n\r\nlast  \n"
            first.write_bytes(raw_before)
            second.write_text("changed b", encoding="utf-8")

            from backend.tageditor import snapshots as snapshot_module
            real_restore = snapshot_module.restore_caption_state
            calls = 0

            def failing_restore(path, existed, text):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("injected failure")
                return real_restore(path, existed, text)

            with patch("backend.tageditor.snapshots.restore_caption_state", side_effect=failing_restore):
                with self.assertRaisesRegex(OSError, "injected failure"):
                    restore_snapshot(str(root), snapshot["id"])

            self.assertEqual(first.read_bytes(), raw_before)
            self.assertEqual(second.read_text(encoding="utf-8"), "changed b")


class TagEditorDictionaryTests(unittest.TestCase):
    def test_remote_info_falls_back_to_mirror_endpoint(self):
        siblings = [SimpleNamespace(rfilename=p, lfs=SimpleNamespace(sha256=f"sha-{i}"), blob_id=None)
                    for i, (p, _) in enumerate(dictionary.HF_FILES)]
        info = SimpleNamespace(sha="abc123", siblings=siblings)
        def fake_hf_api(endpoint=None):
            api = MagicMock()
            if endpoint == "https://huggingface.co":
                api.dataset_info.side_effect = OSError("timeout")
            else:
                api.dataset_info.return_value = info
            return api
        with patch.object(dictionary, "resolve_hf_endpoints", return_value=["https://huggingface.co", "https://hf-mirror.com"]), \
             patch.object(dictionary, "invalidate_hf_cache") as invalidate, \
             patch.object(dictionary, "HfApi", side_effect=fake_hf_api):
            sha, hashes = dictionary._remote_info()
        self.assertEqual((sha, len(hashes)), ("abc123", len(dictionary.HF_FILES)))
        invalidate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
