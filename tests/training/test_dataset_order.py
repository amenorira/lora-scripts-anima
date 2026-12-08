"""Regularization discovery and real sd-scripts batches must agree across launch paths."""
import asyncio
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from backend.training.core_registry import get_profile
from backend.training.datasets.sd_dataset_config import build_sd_scripts_dataset_config
from backend.training.datasets import step_estimator
from backend.training.execution.sd_scripts_preflight import check_input_files, prepare_settings
from tests.helpers import valid_training_config


class DreamBoothOrderTests(unittest.TestCase):
    def test_single_scan_matches_trainer_order_and_extensions(self):
        _, scan_images, _ = step_estimator._sd_dataset_helpers()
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
        step_estimator._sd_dataset_helpers()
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
