import os
from functools import lru_cache
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backend.training.datasets import prompt_tags


class PromptTagTests(unittest.TestCase):
    def test_scan_larger_than_cache_keeps_order_and_reuses_a_bounded_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subsets = []
            for name, captions in (("1_a", ["blue, red, blue", "red"]), ("1_b", ["green, blue", "green"])):
                folder = root / name
                folder.mkdir()
                paths = []
                for index, caption in enumerate(captions):
                    image = folder / f"{index}.png"
                    paths.append(str(image))
                    image.with_suffix(".txt").write_text(caption, encoding="utf-8")
                subsets.append({"name": name, "image_paths": paths})
            small_cache = lru_cache(maxsize=2)(prompt_tags._caption_tags.__wrapped__)
            with patch("backend.training.datasets.step_estimator._registered_dataset_subsets", return_value=subsets), \
                    patch.object(prompt_tags, "_CAPTION_CACHE_SIZE", 2), \
                    patch.object(prompt_tags, "_caption_tags", small_cache):
                config = {"train_data_dir": directory}
                first = prompt_tags.inspect_prompt_tags(config)
                self.assertEqual(first["tags"], [{"tag": tag, "count": 2} for tag in ("blue", "red", "green")])
                self.assertEqual(first, prompt_tags.inspect_prompt_tags(config))
                self.assertEqual(small_cache.cache_info().hits, 2)
                (root / "1_b" / "1.txt").write_text("yellow", encoding="utf-8")
                self.assertEqual(prompt_tags.inspect_prompt_tags(config)["tags"][-1]["tag"], "yellow")

    def test_replaced_file_with_same_size_and_timestamp_is_read_again(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subset = root / "1_subject"
            subset.mkdir()
            (subset / "a.jpg").touch()
            caption = subset / "a.txt"
            caption.write_bytes(b"red")
            config = {"train_data_dir": directory, "model_train_type": "krea2-lora"}
            before = caption.stat()
            self.assertEqual(prompt_tags.inspect_prompt_tags(config)["tags"][0]["tag"], "red")
            replacement = subset / "new.txt"
            replacement.write_bytes(b"sky")
            os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
            if not before.st_ino or replacement.stat().st_ino == before.st_ino:
                self.skipTest("Filesystem does not expose distinct file IDs")
            replacement.replace(caption)
            self.assertEqual(prompt_tags.inspect_prompt_tags(config)["tags"][0]["tag"], "sky")
