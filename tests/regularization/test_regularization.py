"""Generation failures preserve already completed output pairs."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from backend import constants
from backend.regularization import planning, service, storage, worker


class FakeRunner:
    def __init__(self, settings, report, check):
        self.check = check

    def generate(self, item):
        self.check()
        return Image.new("RGB", (item["width"], item["height"]), "red")


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "chara"
        subset = self.source / "2_face"
        subset.mkdir(parents=True)
        Image.new("RGB", (64, 96), "white").save(subset / "a.png")
        self.caption_path = subset / "a.txt"
        self.caption_path.write_text("trigger, Blue_Hair, 多词 标签, masterpiece\nignored line", encoding="utf-8")
        models = {}
        for key in ("dit", "text_encoder", "vae"):
            path = self.root / f"{key}.safetensors"
            path.write_bytes(b"model")
            models[key] = str(path)
        self.settings = dict(source_dir=str(self.source), **models, size_mode="fixed", width=64, height=64)
        self.enterContext(patch.object(storage, "OUTPUT_ROOT", self.root / "output"))

    def stored_run(self):
        settings = planning.Settings(**self.settings, seed=19, per_image=3)
        source, sources = planning.scan(settings)
        config, fingerprint = planning.identity(settings, source, sources)
        root = storage.run_path("reg_chara")
        root.mkdir(parents=True)
        items = planning.make_items(sources, 19)
        for item in items:
            item["status"] = "pending"
            item.pop("filename")  # Existing manifests used sequential names.
        manifest = dict(task_id="old", run_key=root.name, fingerprint=fingerprint, settings=config, sources=sources,
                        items=items, master_seed=19, status="finished", updated_at=1)
        storage.save_manifest(root, manifest)
        return root, manifest

    def test_ordinary_failure_continues_and_oom_preserves_completed(self):
        root, manifest = self.stored_run()
        class Failing(FakeRunner):
            def generate(self, item):
                if item["index"] == 2:
                    raise RuntimeError("ordinary")
                return super().generate(item)
        worker.run(root, Failing)
        self.assertEqual([i["status"] for i in storage.read_manifest(root)["items"]], ["completed", "failed", "completed"])
        manifest["items"][0]["status"] = "completed"
        storage.save_manifest(root, manifest)
        class OOM(FakeRunner):
            def generate(self, item):
                raise torch.cuda.OutOfMemoryError("OOM")
        self.assertEqual(worker.run(root, OOM), 1)
        result = storage.read_manifest(root)
        self.assertEqual(result["status"], "failed")
        self.assertEqual([i["status"] for i in result["items"]], ["completed", "pending", "pending"])

    def test_resolve_input_maps_relative_storage_paths_to_external_data_dir(self):
        ext_data = self.root / "external_data"
        abs_model = self.root / "explicit" / "custom.safetensors"
        try:
            with patch.dict(os.environ, {"ANIMA_DATA_DIR": str(ext_data)}, clear=False):
                for key in ("ANIMA_MODELS_DIR", "ANIMA_TRAIN_DIR", "ANIMA_OUTPUT_DIR", "ANIMA_CONFIG_DIR"):
                    os.environ.pop(key, None)
                constants.refresh_storage_paths()
                self.assertEqual(
                    planning.resolve_input("./train/ds"),
                    (ext_data / "train" / "ds").resolve(),
                )
                self.assertEqual(
                    planning.resolve_input("./models/dit.safetensors"),
                    (ext_data / "models" / "dit.safetensors").resolve(),
                )
                self.assertEqual(
                    planning.resolve_input(str(abs_model)),
                    abs_model.resolve(),
                )
        finally:
            constants.refresh_storage_paths()

    def test_safe_free_vram_bytes_handles_driver_error_gracefully(self):
        with patch("torch.cuda.mem_get_info", side_effect=RuntimeError("WDDM query failed")):
            self.assertIsNone(worker.safe_free_vram_bytes(torch.device("cuda:0")))
        with patch("torch.cuda.mem_get_info", return_value=(8 * 1024**3, 24 * 1024**3)):
            self.assertEqual(worker.safe_free_vram_bytes(torch.device("cuda:0")), 8 * 1024**3)

    def test_validate_pairs_caches_unchanged_files_and_detects_external_tampering(self):
        root, _ = self.stored_run()
        worker.run(root, FakeRunner)
        service._verify_image_cached.cache_clear()
        service._read_caption_line_cached.cache_clear()

        manifest = storage.read_manifest(root)
        with patch.object(service.Image, "open", wraps=service.Image.open) as open_spy, \
                patch.object(service, "read_text", wraps=service.read_text) as read_spy:
            self.assertEqual(service._validate_pairs(root, manifest), [])
            self.assertEqual(open_spy.call_count, 3)
            self.assertEqual(read_spy.call_count, 3)

            # Second run on unchanged files must hit both LRU caches.
            self.assertEqual(service._validate_pairs(root, manifest), [])
            self.assertEqual(open_spy.call_count, 3)
            self.assertEqual(read_spy.call_count, 3)

            # External .txt edit must immediately invalidate caption cache without re-decoding PNGs.
            txt0 = storage.item_path(root, manifest["items"][0], ".txt")
            old_stat = txt0.stat()
            txt0.write_text("externally edited caption", encoding="utf-8")
            os.utime(txt0, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns + 1_000_000))
            self.assertEqual(service._validate_pairs(root, manifest), [])
            self.assertEqual(manifest["items"][0]["caption"], "externally edited caption")
            self.assertEqual(open_spy.call_count, 3)
            self.assertEqual(read_spy.call_count, 4)

            # External PNG corruption must immediately be detected.
            img1 = storage.item_path(root, manifest["items"][1])
            img1_stat = img1.stat()
            img1.write_bytes(b"corrupted-png-bytes")
            os.utime(img1, ns=(img1_stat.st_atime_ns, img1_stat.st_mtime_ns + 1_000_000))
            invalid = service._validate_pairs(root, manifest)
            self.assertEqual([item["index"] for item in invalid], [2])
            self.assertEqual(manifest["items"][1]["status"], "pending")
            self.assertEqual(open_spy.call_count, 4)

            # Deleting a .txt file must immediately mark the pair invalid.
            storage.item_path(root, manifest["items"][2], ".txt").unlink()
            invalid_after_del = service._validate_pairs(root, manifest)
            self.assertEqual([item["index"] for item in invalid_after_del], [2, 3])
            self.assertEqual(manifest["items"][2]["status"], "pending")

    def test_results_returns_image_version_for_completed_and_excluded_items(self):
        root, _ = self.stored_run()
        worker.run(root, FakeRunner)
        # Move item 2 to excluded to verify excluded path stat too.
        manifest = storage.read_manifest(root)
        item2 = manifest["items"][1]
        src_img = storage.item_path(root, item2)
        src_txt = storage.item_path(root, item2, ".txt")
        item2["status"] = "excluded"
        dst_img = storage.item_path(root, item2)
        dst_txt = storage.item_path(root, item2, ".txt")
        dst_img.parent.mkdir(exist_ok=True)
        os.replace(src_img, dst_img)
        os.replace(src_txt, dst_txt)
        # Remove item 3's image file to test missing-file fallback.
        storage.item_path(root, manifest["items"][2]).unlink()
        storage.save_manifest(root, manifest)

        res = service.results(root.name)
        by_index = {item["index"]: item for item in res["items"]}
        st1 = storage.item_path(root, manifest["items"][0]).stat()
        st2 = dst_img.stat()
        self.assertEqual(by_index[1]["image_version"], f"{st1.st_mtime_ns}-{st1.st_size}")
        self.assertEqual(by_index[2]["image_version"], f"{st2.st_mtime_ns}-{st2.st_size}")
        self.assertEqual(by_index[3]["image_version"], "")


if __name__ == "__main__":
    unittest.main()
