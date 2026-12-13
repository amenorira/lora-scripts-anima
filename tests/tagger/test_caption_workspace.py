"""Caption output extensions must preserve existing images and sidecar records."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from backend.tagger import captioning, workspace
from backend.tagger.errors import TaggerUserError


class CaptionWorkspaceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.image = self.add_image("00.png")

    def add_image(self, name):
        path = self.root / name
        Image.new("RGB", (32, 24), (100, 80, 170)).save(path)
        return path

    def scan(self, **options):
        return workspace.scan_source(str(self.root), caption_extension=options.get("caption_extension", ".txt"), caption_options=options)

    def test_preflight_rejects_output_collisions_before_starting_local_or_api_worker(self):
        self.add_image("00.jpg")
        source = self.scan()
        for engine in ("onnx", "api"):
            with self.subTest(engine=engine), patch("threading.Thread.start") as start:
                with self.assertRaises(TaggerUserError) as error:
                    workspace.create_task({
                        "source_token": source["source_token"], "engine": engine, "model_id": "camie-tagger-v2",
                        "options": {"captioning": {"dry_run": True}},
                    })
                self.assertEqual(error.exception.code, "caption_output_conflict")
                start.assert_not_called()

    def test_preflight_checks_protected_names_and_only_writable_outputs(self):
        path = self.add_image("_knowledge.png")
        options = captioning.validate_options({})
        state = {"has_caption": False, "has_sidecar": False}
        with self.assertRaises(TaggerUserError) as error:
            captioning.validate_output_targets([path], options, [state])
        self.assertEqual(error.exception.code, "caption_output_conflict")
        captioning.validate_output_targets([path], options, [dict(state, has_caption=True, sidecar_valid=True)])

    def link_directory(self, target, outside):
        if os.name == "nt":
            # Directory junctions exercise the Windows reparse branch without symlink privileges.
            import _winapi
            _winapi.CreateJunction(str(outside), str(target))
        else:
            target.symlink_to(outside, target_is_directory=True)

    def test_new_preflight_rechecks_links_even_if_target_was_missing(self):
        target = self.image.with_suffix(".txt")
        captioning.related_file(self.image, target, resolve=captioning.batch_resolver())
        outside = self.root / "sub" / "destination"
        outside.mkdir(parents=True)
        self.link_directory(target, outside)
        with self.assertRaises(ValueError):
            captioning.related_file(self.image, target, resolve=captioning.batch_resolver())

    def test_preflight_preserves_distinct_filenames_with_the_same_unicode_lowercase(self):
        images = [self.add_image("K.jpg"), self.add_image("K.png")]
        outputs = [path.with_suffix(".txt") for path in images]
        resolve = captioning.batch_resolver()
        self.assertEqual([resolve(path).name for path in outputs], ["K.txt", "K.txt"])
        captioning.validate_write_targets(images, outputs, resolve=resolve)

    def test_moss_validates_similar_directory_names_independently(self):
        folder = self.root / "images"
        (folder / "K").mkdir(parents=True)
        outside = self.root / "other"
        outside.mkdir()
        first = self.add_image("images/K/a.jpg")
        self.add_image("other/b.jpg")
        self.link_directory(folder / "K", outside)
        token = workspace.scan_source(str(folder))["source_token"]
        # rglob follows Windows junctions but skips symlinked directories on POSIX.
        workspace._get_source(token)["paths"] = [first, folder / "K" / "b.jpg"]
        with patch("threading.Thread.start", side_effect=AssertionError("worker started")):
            with self.assertRaises(TaggerUserError) as error:
                workspace.create_task({"source_token": token, "engine": "api", "options": {"captioning": {"dry_run": True}}})
        self.assertEqual(error.exception.code, "taggerImageOutsideSource")

    def test_compound_extensions_cannot_overwrite_images_or_json(self):
        from backend.tagger.captioning import output_options

        for extension in (".custom.json", ".preview.PNG", ".custom.json.", ".json. "):
            with self.subTest(extension=extension):
                target = self.image.with_suffix(extension.rstrip(" ."))
                original = b"user file to preserve"
                target.write_bytes(original)
                with self.assertRaises(TaggerUserError):
                    self.scan(caption_extension=extension)
                self.assertEqual(target.read_bytes(), original)
        self.assertEqual(output_options(extension=".caption.txt")["caption_extension"], ".caption.txt")

    def test_source_and_task_errors_carry_stable_error_codes(self):
        from backend.tagger.errors import TaggerIndexError, TaggerNotFoundError, error_data

        with self.assertRaises(TaggerUserError) as root_ctx:
            workspace.scan_source(str(Path(self.root.anchor)))
        self.assertEqual(root_ctx.exception.code, "taggerRootNotAllowed")

        with self.assertRaises(TaggerNotFoundError) as source_ctx:
            workspace.source_items("expired-token")
        self.assertEqual(source_ctx.exception.code, "taggerSourceExpired")

        scanned = self.scan()
        with self.assertRaises(TaggerIndexError) as index_ctx:
            workspace.annotation_detail(scanned["source_token"], 99, {})
        self.assertIsInstance(index_ctx.exception, IndexError)
        self.assertEqual(index_ctx.exception.code, "taggerImageIndexOutOfRange")
        self.assertEqual(error_data(index_ctx.exception), {"errorCode": "taggerImageIndexOutOfRange", "errorParams": {}})

        with self.assertRaises(TaggerNotFoundError) as items_ctx:
            workspace.task_items("missing-task")
        self.assertEqual(items_ctx.exception.code, "taggerTaskNotFound")

        with self.assertRaises(TaggerNotFoundError) as prompt_ctx:
            workspace.task_check_prompt("missing-task")
        self.assertEqual(prompt_ctx.exception.code, "taggerTaskNotFound")
