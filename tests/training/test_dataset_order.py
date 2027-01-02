"""Regularization discovery and real sd-scripts batches must agree across launch paths."""
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from backend.constants import SD_SCRIPTS_DIR
from backend.training.core_registry import get_profile
from backend.training.datasets.sd_dataset_config import build_sd_scripts_dataset_config
from backend.training.datasets import step_estimator
from backend.training.execution.sd_scripts_preflight import check_input_files, prepare_settings
from tests.helpers import valid_training_config


def _ensure_sd_scripts_on_path() -> None:
    sd_scripts_path = str(SD_SCRIPTS_DIR)
    if sd_scripts_path not in sys.path:
        sys.path.insert(0, sd_scripts_path)


class DreamBoothOrderTests(unittest.TestCase):
    def test_single_scan_matches_trainer_order_and_extensions(self):
        _, scan_images, _ = step_estimator._sd_dataset_helpers()
        _ensure_sd_scripts_on_path()
        from library.dataset import glob_images

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "1_[sample]"
            root.mkdir()
            for name in ("z.png", "a.JPG", "b.JpG", "c.webp", "d.avif", "e.jxl", ".hidden.png", "a.txt"):
                (root / name).touch()
            (root / "nested").mkdir()
            (root / "nested" / "image.png").touch()
            self.assertEqual(scan_images(str(root)), glob_images(str(root)))

    def test_preflight_rejects_same_stem_even_at_different_sizes_without_rescanning(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "1_subject"
            folder.mkdir()
            Image.new("RGB", (64, 64)).save(folder / "a.jpg")
            Image.new("RGB", (128, 64)).save(folder / "a.png")
            config = valid_training_config(train_data_dir=directory, cache_latents_to_disk=True)
            manager, scan, get_size = step_estimator._sd_dataset_helpers()
            counted = Mock(wraps=scan)
            with patch.object(step_estimator, "_sd_dataset_helpers", return_value=(manager, counted, get_size)):
                settings, error = asyncio.run(prepare_settings(config, [], get_profile("anima-lora")))
                self.assertIsNone(error)
                _, error = asyncio.run(check_input_files(settings.config, "anima-lora", settings.subsets))
            self.assertEqual(counted.call_count, 1)
            self.assertEqual(error["data"]["errorCode"], "imageCacheConflict")
            self.assertEqual({Path(p).name for p in error["data"]["errorParams"].values()}, {"a.jpg", "a.png"})

            config = dict(train_data_dir=directory, pretrained_model_name_or_path="org/model", cache_latents=True)
            self.assertIsNone(asyncio.run(check_input_files(config, "sdxl-lora"))[1])
            for flag in ("cache_latents_to_disk", "cache_text_encoder_outputs_to_disk"):
                _, error = asyncio.run(check_input_files({**config, flag: True}, "sdxl-lora"))
                self.assertEqual(error["data"]["errorCode"], "imageCacheConflict")

            _, krea_error = asyncio.run(check_input_files(
                dict(train_data_dir=directory, cache_latents_to_disk=True), "krea2-lora",
            ))
            self.assertEqual(krea_error["data"]["errorCode"], "imageCacheConflict")

    def test_preflight_requires_registered_regularization_images(self):
        from PIL import Image
        from backend.training import adapt_config

        with tempfile.TemporaryDirectory() as directory:
            train, reg = Path(directory) / "train", Path(directory) / "reg"
            for root in (train, reg):
                (root / "1_subject").mkdir(parents=True)
            image = Image.new("RGB", (64, 64))
            image.save(train / "1_subject" / "a.png")
            config = dict(train_data_dir=str(train), pretrained_model_name_or_path="org/model",
                          cache_latents_to_disk=True, enable_reg_data=True)

            def check():
                return asyncio.run(check_input_files(config, "sdxl-lora"))[1]

            for path in (train, reg):
                config["reg_data_dir"] = str(path)
                self.assertEqual(check()["data"]["errorCode"], "regDataDirNoImages")
            config["enable_reg_data"] = False
            self.assertIsNone(check())
            adapted, _ = adapt_config(dict(config, model_train_type="sdxl-lora"))
            self.assertNotIn("reg_data_dir", adapted)
            config["enable_reg_data"] = True
            image.save(reg / "1_subject" / "a.png")
            self.assertIsNone(check())

    def test_native_and_offset_launches_match_estimator_for_order_sensitive_regularization(self):
        _ensure_sd_scripts_on_path()
        from PIL import Image
        from library.config_util import (
            DreamBoothDatasetParams, DreamBoothSubsetParams,
            generate_dreambooth_subsets_config_by_subdirs,
        )
        from library.dreambooth_dataset import DreamBoothDataset
        from library.subset import DreamBoothSubset

        for bucketed, wide_repeats in ((True, 1), (False, 3)):
            with self.subTest(bucketed=bucketed), tempfile.TemporaryDirectory() as directory:
                train, reg = Path(directory) / 'train', Path(directory) / 'reg'
                wide_name = f'{wide_repeats}_a'
                for parent, name, size in ((train, '1_train', (128, 128)),
                                           (reg, '1_Z', (128, 128)),
                                           (reg, wide_name, (256, 64))):
                    subset = parent / name
                    subset.mkdir(parents=True)
                    Image.new('RGB', size).save(subset / 'image.png')
                    (subset / 'image.caption').write_text('test image')

                real_iterdir = Path.iterdir

                def raw_order(path):
                    return iter([reg / wide_name, reg / '1_Z']) if path == reg else real_iterdir(path)

                config = dict(model_train_type='anima-lora', train_data_dir=str(train),
                              enable_reg_data=True, reg_data_dir=str(reg), resolution='128,128',
                              enable_bucket=bucketed, bucket_reso_steps=64, min_bucket_reso=64,
                              max_bucket_reso=256, train_batch_size=2, max_train_epochs=1)
                params = asdict(DreamBoothDatasetParams(resolution=(128, 128), batch_size=2,
                                enable_bucket=bucketed, min_bucket_reso=64, max_bucket_reso=256,
                                bucket_reso_steps=64))

                def make_dataset(subset_configs):
                    subsets = [DreamBoothSubset(**asdict(DreamBoothSubsetParams(**value)))
                               for value in subset_configs]
                    dataset = DreamBoothDataset(subsets=subsets, is_training_dataset=True, **params)
                    dataset.make_buckets()
                    return dataset

                with patch.object(Path, 'iterdir', raw_order):
                    estimate = step_estimator.estimate_training_steps(config)
                    native_config = generate_dreambooth_subsets_config_by_subdirs(str(train), str(reg))
                    offset_config = build_sd_scripts_dataset_config(config, {'1_train': 0.1})
                    self.assertEqual([s['image_dir'] for s in offset_config['datasets'][0]['subsets']],
                                     [s['image_dir'] for s in native_config])
                    native = make_dataset(native_config)
                    with_offsets = make_dataset(offset_config['datasets'][0]['subsets'])

                self.assertEqual(estimate['batches_per_epoch'], 2)
                self.assertEqual(estimate['batches_per_epoch'], len(native))
                self.assertEqual(len(with_offsets), len(native))
                self.assertEqual([s['name'] for s in estimate['subsets'] if s['is_reg'] and s['image_count']],
                                 [wide_name])
                self.assertEqual(estimate['repeated_samples'], 1 + wide_repeats)

    def test_pure_python_bucket_manager_matches_vendor_exactly(self):
        _ensure_sd_scripts_on_path()
        from library.dataset import BucketManager as VendorBucketManager

        LiteBucketManager, _, _ = step_estimator._sd_dataset_helpers()
        test_sizes = [
            (256, 256), (512, 512), (768, 768), (1024, 1024), (1024, 768), (768, 1024),
            (181, 257), (381, 131), (64, 64), (128, 96), (300, 300),
            (1920, 1080), (1080, 1920), (2048, 512), (512, 2048),
            (4000, 300), (300, 4000), (3000, 2000), (2000, 3000),
            (1000, 1000), (960, 640), (640, 960), (700, 700),
        ]
        configs = [
            ((512, 512), 256, 1024, 16),
            ((512, 512), 256, 1024, 64),
            ((768, 768), 256, 1536, 32),
            ((1024, 1024), 256, 2048, 16),
            ((1024, 1024), 256, 2048, 32),
            ((1024, 1024), 256, 2048, 64),
            ((1024, 768), 256, 1536, 32),
            ((1024, 768), 256, 2048, 64),
        ]
        for max_reso, min_size, max_size, reso_steps in configs:
            for no_upscale in (False, True):
                with self.subTest(max_reso=max_reso, reso_steps=reso_steps, no_upscale=no_upscale):
                    lite = LiteBucketManager(no_upscale, max_reso, min_size, max_size, reso_steps)
                    vendor = VendorBucketManager(no_upscale, max_reso, min_size, max_size, reso_steps)
                    if not no_upscale:
                        lite.make_buckets()
                        vendor.make_buckets()
                        self.assertEqual(lite.predefined_resos, vendor.predefined_resos)
                    for idx, (w, h) in enumerate(test_sizes):
                        try:
                            vendor_out = vendor.select_bucket(w, h)
                            vendor_exc = None
                        except Exception as exc:
                            vendor_out = None
                            vendor_exc = type(exc)
                        if vendor_exc is not None:
                            with self.assertRaises(vendor_exc):
                                lite.select_bucket(w, h)
                            continue
                        lite_out = lite.select_bucket(w, h)
                        self.assertEqual(lite_out[0], vendor_out[0])
                        self.assertEqual(lite_out[1], vendor_out[1])
                        self.assertEqual(lite_out[2], vendor_out[2])
                        lite.add_image(lite_out[0], f"img_{idx}")
                        vendor.add_image(vendor_out[0], f"img_{idx}")
                        self.assertEqual(
                            LiteBucketManager.get_crop_ltrb(lite_out[0], (w, h)),
                            VendorBucketManager.get_crop_ltrb(vendor_out[0], (w, h)),
                        )
                    self.assertEqual(lite.resos, vendor.resos)
                    self.assertEqual(lite.reso_to_id, vendor.reso_to_id)
                    self.assertEqual(lite.buckets, vendor.buckets)
                    lite.sort()
                    vendor.sort()
                    self.assertEqual(lite.resos, vendor.resos)
                    self.assertEqual(lite.reso_to_id, vendor.reso_to_id)
                    self.assertEqual(lite.buckets, vendor.buckets)

        # Tie-breaking on identical aspect ratios and exact midpoints between two aspect ratios
        predefined = [(512, 512), (1024, 1024), (512, 1024), (1024, 512), (640, 960), (960, 640)]
        lite_tie = LiteBucketManager(False, (1024, 1024), 256, 1024, 64)
        vendor_tie = VendorBucketManager(False, (1024, 1024), 256, 1024, 64)
        lite_tie.set_predefined_resos(predefined)
        vendor_tie.set_predefined_resos(predefined)
        for size in ((700, 700), (512, 512), (1024, 1024), (750, 1000), (1500, 1000), (1250, 1000)):
            self.assertEqual(lite_tie.select_bucket(*size), vendor_tie.select_bucket(*size))

    def test_step_estimator_avoids_heavy_imports_in_clean_subprocess(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            subset = Path(directory) / "2_subject"
            subset.mkdir()
            Image.new("RGB", (640, 480)).save(subset / "a.png")
            Image.new("RGB", (512, 768)).save(subset / "b.jpg")
            cfg = {
                "train_data_dir": str(directory),
                "resolution": "1024,1024",
                "enable_bucket": True,
                "bucket_reso_steps": 64,
                "min_bucket_reso": 256,
                "max_bucket_reso": 2048,
                "train_batch_size": 2,
                "max_train_epochs": 1,
            }
            script = (
                "import json, sys\n"
                "from backend.training.datasets import step_estimator\n"
                f"res = step_estimator.estimate_training_steps({cfg!r})\n"
                "forbidden = ['torch', 'transformers', 'diffusers', 'cv2', 'numpy', 'library.dataset']\n"
                "loaded = [m for m in forbidden if m in sys.modules]\n"
                "print(json.dumps({'total_steps': res['total_steps'], 'loaded': loaded}))\n"
            )
            proc = subprocess.run(
                [sys.executable, "-B", "-c", script],
                capture_output=True,
                text=True,
                cwd=str(Path(__file__).resolve().parents[2]),
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(payload["loaded"], [])
            self.assertGreaterEqual(payload["total_steps"], 1)

    def test_get_image_size_signature_and_error_codes(self):
        from PIL import Image

        _, _, get_image_size = step_estimator._sd_dataset_helpers()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subset = root / "1_subject"
            subset.mkdir()
            good = subset / "good.png"
            Image.new("RGB", (128, 96)).save(good)
            self.assertEqual(get_image_size(None, str(good)), (128, 96))
            self.assertEqual(get_image_size(str(good)), (128, 96))

            broken = subset / "broken.png"
            broken.write_bytes(b"not-an-image")
            with self.assertRaises(step_estimator.StepEstimateError) as invalid_ctx:
                step_estimator._read_image_size(str(broken))
            self.assertEqual(invalid_ctx.exception.code, "invalidImageSize")

            bad_jxl = subset / "broken.jxl"
            bad_jxl.write_bytes(b"bad-jxl-header-bytes-padding")
            with self.assertRaises(step_estimator.StepEstimateError) as unreadable_ctx:
                step_estimator._read_image_size(str(bad_jxl))
            self.assertEqual(unreadable_ctx.exception.code, "imageSizeUnreadable")
