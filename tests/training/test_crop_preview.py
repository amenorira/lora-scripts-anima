"""Check crop overlays against actual pixel preprocessing and image capabilities."""
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from backend.training.datasets import crop_preview
from backend.training.datasets.crop_preview import inspect_crops, resolve_preview_image, validate_crops


class CropPreviewTests(unittest.TestCase):
    def test_sd_geometry_matches_real_crop_and_handles_bad_images(self):
        import sys
        from backend.constants import SD_SCRIPTS_DIR

        sd_scripts_path = str(SD_SCRIPTS_DIR)
        if sd_scripts_path not in sys.path:
            sys.path.insert(0, sd_scripts_path)
        from library.utils import load_image, trim_and_resize_if_required

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subset = root / '1_subject'
            subset.mkdir()
            Image.new('RGB', (181, 257)).save(subset / 'portrait.png')
            Image.new('RGB', (381, 131)).save(subset / 'wide.png')
            (subset / 'broken.png').write_bytes(b'not an image')
            png = (subset / 'portrait.png').read_bytes()
            truncated = subset / 'truncated.png'
            truncated.write_bytes(png[:50])
            no_pixels = subset / 'no_pixels.png'
            no_pixels.write_bytes(png[:33] + png[-12:])  # Signature and IHDR, followed by IEND.
            no_iend = subset / 'no_iend.png'
            no_iend.write_bytes(png[:-12])  # All pixels are present, and training can still decode them.
            truncated_jpeg = subset / 'truncated.jpg'
            Image.new('RGB', (181, 257)).save(truncated_jpeg)
            truncated_jpeg.write_bytes(truncated_jpeg.read_bytes()[:-3])
            for corrupt in (truncated, no_pixels, truncated_jpeg):
                with Image.open(corrupt) as image:
                    self.assertEqual(image.size, (181, 257))
                with self.assertRaises(OSError):
                    load_image(corrupt)
            self.assertEqual(load_image(no_iend).shape, (257, 181, 3))
            for no_upscale in (True, False):
                result = inspect_crops(dict(train_data_dir=str(root), resolution='256,256',
                    enable_bucket=True, bucket_no_upscale=no_upscale, bucket_reso_steps=64,
                    min_bucket_reso=64, max_bucket_reso=512))
                self.assertEqual(len(result['items']), 7)
                self.assertEqual({Path(i['name']).name for i in result['items'] if 'error' in i},
                                 {'broken.png'})
                by_id = {item['id']: item for item in result['items']}
                validation = validate_crops(result['session_id'])
                self.assertEqual(validation['session_id'], result['session_id'])
                self.assertEqual({Path(by_id[error['id']]['name']).name for error in validation['errors']},
                                 {'truncated.png', 'no_pixels.png', 'truncated.jpg'})
                for error in validation['errors']:
                    by_id[error['id']].update(error)
                for item in result['items']:
                    if 'error' in item:
                        continue
                    rw, rh = item['resized']
                    bw, bh = item['bucket']
                    x, y, w, h = item['crop']
                    pixels = np.arange(rw * rh * 3, dtype=np.uint8).reshape(rh, rw, 3)
                    actual, _, _ = trim_and_resize_if_required(False, pixels, (bw, bh), (rw, rh))
                    left, top = round(x * rw), round(y * rh)
                    np.testing.assert_array_equal(actual, pixels[top:top + round(h * rh), left:left + round(w * rw)])
                    self.assertAlmostEqual(item['crop_percent'], (1 - bw * bh / (rw * rh)) * 100)
                    source = resolve_preview_image(result['session_id'], item['id'])
                    self.assertTrue(source.is_relative_to(root))
                self.assertIsNone(resolve_preview_image(result['session_id'], '../portrait.png'))
                self.assertIsNone(resolve_preview_image('invalid', '0'))

    def test_geometry_does_not_decode_and_validation_runs_concurrently(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subset = root / '1_batch'
            subset.mkdir()
            for idx in range(4):
                Image.new('RGB', (256 + idx * 16, 256)).save(subset / f'img_{idx:02d}.png')

            barrier = threading.Barrier(2)
            active = 0
            peak = 0
            lock = threading.Lock()
            real_decode = crop_preview._decoded_image_size.__wrapped__

            def tracked_decode(source: Path, mtime_ns: int, size: int):
                nonlocal active, peak
                with lock:
                    active += 1
                    peak = max(peak, active)
                try:
                    try:
                        barrier.wait(timeout=1.5)
                    except threading.BrokenBarrierError:
                        pass
                    return real_decode(source, mtime_ns, size)
                finally:
                    with lock:
                        active -= 1

            Image.init()
            with patch.object(Image.Image, 'load', side_effect=AssertionError('Geometry decoded pixels')):
                result = inspect_crops(dict(
                    train_data_dir=str(root),
                    resolution='256,256',
                    enable_bucket=True,
                    bucket_reso_steps=64,
                    min_bucket_reso=64,
                    max_bucket_reso=512,
                ))

            self.assertTrue(all('error' not in item for item in result['items']))
            with patch.object(crop_preview, '_decoded_image_size', side_effect=tracked_decode):
                self.assertEqual(validate_crops(result['session_id'])['errors'], [])
            self.assertGreaterEqual(peak, 2)
            self.assertEqual([item['id'] for item in result['items']], ['0', '1', '2', '3'])
            self.assertEqual(
                [item['name'] for item in result['items']],
                ['1_batch/img_00.png', '1_batch/img_01.png', '1_batch/img_02.png', '1_batch/img_03.png'],
            )

    def test_validation_reuses_success_and_rechecks_modified_image(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subset = root / '1_subject'
            subset.mkdir()
            path = subset / 'image.png'
            Image.new('RGB', (256, 256)).save(path)
            result = inspect_crops(dict(train_data_dir=str(root), resolution='256,256'))
            with patch.object(crop_preview, 'open_preview_source', wraps=crop_preview.open_preview_source) as opened:
                self.assertEqual(validate_crops(result['session_id'])['errors'], [])
                self.assertEqual(validate_crops(result['session_id'])['errors'], [])
                self.assertEqual(opened.call_count, 1)
                path.write_bytes(b'not an image')
                errors = validate_crops(result['session_id'])['errors']
                self.assertEqual([error['id'] for error in errors], [result['items'][0]['id']])
                self.assertTrue(errors[0]['error'])
                self.assertEqual(opened.call_count, 2)

    def test_validation_requires_live_discovery_session(self):
        with self.assertRaisesRegex(ValueError, 'Crop preview session expired'):
            validate_crops('not-a-discovery-session')
        with patch.object(crop_preview, '_sessions', {'expired': (0, {'0': Path('unopened.png')})}), \
                patch.object(crop_preview.time, 'monotonic', return_value=86401), \
                patch.object(crop_preview, 'open_preview_source') as opened:
            with self.assertRaisesRegex(ValueError, 'Crop preview session expired'):
                validate_crops('expired')
            opened.assert_not_called()
