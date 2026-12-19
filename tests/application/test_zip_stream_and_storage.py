"""Tests for streaming ZIP/ZIP64, storage path env vars, root_path, FUSE fsync/flock, and staging."""
from __future__ import annotations

import errno
import io
import os
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import constants
from backend.utils import file_io, hf_download, zip_stream


class StreamingZipTests(unittest.TestCase):
    def test_iter_zip_chunks_valid_archive_compression_and_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "sample" / "图1.png"
            img.parent.mkdir(parents=True)
            img_bytes = b"\x89PNG\r\n\x1a\n" + os.urandom(4096)
            img.write_bytes(img_bytes)

            txt = root / "sample" / "图1.txt"
            txt_bytes = ("masterpiece, anime girl, detailed background, " * 80).encode("utf-8")
            txt.write_bytes(txt_bytes)

            empty = root / "empty.log"
            empty.write_bytes(b"")

            missing = root / "vanished.txt"

            entries = [
                (img, "sample/图1.png"),
                (txt, "sample/图1.txt"),
                (empty, "empty.log"),
                (missing, "vanished.txt"),
            ]
            archive_bytes = b"".join(zip_stream.iter_zip_chunks(entries, compress_text=True, chunk_size=512))

            with zipfile.ZipFile(io.BytesIO(archive_bytes), "r") as zf:
                self.assertIsNone(zf.testzip())
                self.assertEqual(zf.namelist(), ["sample/图1.png", "sample/图1.txt", "empty.log"])
                self.assertEqual(zf.read("sample/图1.png"), img_bytes)
                self.assertEqual(zf.read("sample/图1.txt"), txt_bytes)
                self.assertEqual(zf.read("empty.log"), b"")

                img_info = zf.getinfo("sample/图1.png")
                txt_info = zf.getinfo("sample/图1.txt")
                self.assertEqual(img_info.compress_type, zipfile.ZIP_STORED)
                self.assertEqual(txt_info.compress_type, zipfile.ZIP_DEFLATED)
                self.assertLess(txt_info.compress_size, txt_info.file_size)

    def test_iter_zip_chunks_zip64_format_passes_zipfile_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "model.safetensors"
            payload = b"SAFETENSORS_DATA_" * 1000
            weights.write_bytes(payload)

            archive_bytes = b"".join(
                zip_stream.iter_zip_chunks([(weights, "model.safetensors")], compress_text=False, force_zip64=True)
            )
            self.assertIn(b"PK\x06\x06", archive_bytes)
            self.assertIn(b"PK\x06\x07", archive_bytes)
            with zipfile.ZipFile(io.BytesIO(archive_bytes), "r") as zf:
                self.assertIsNone(zf.testzip())
                self.assertEqual(zf.read("model.safetensors"), payload)

    def test_iter_zip_chunks_propagates_permission_and_io_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "model.safetensors"
            target.write_bytes(b"weights")

            with patch.object(zip_stream, "open_read", side_effect=PermissionError(errno.EACCES, "denied")):
                with self.assertRaises(PermissionError):
                    b"".join(zip_stream.iter_zip_chunks([(target, "model.safetensors")]))

            with patch.object(zip_stream, "open_read", side_effect=OSError(errno.EIO, "disk read error")):
                with self.assertRaises(OSError) as raised:
                    b"".join(zip_stream.iter_zip_chunks([(target, "model.safetensors")]))
                self.assertEqual(raised.exception.errno, errno.EIO)

            # Vanished files (FileNotFoundError) are still skipped cleanly
            missing = root / "missing.safetensors"
            archive = b"".join(zip_stream.iter_zip_chunks([(missing, "missing.safetensors")]))
            with zipfile.ZipFile(io.BytesIO(archive), "r") as zf:
                self.assertIsNone(zf.testzip())
                self.assertEqual(zf.namelist(), [])

    def test_tageditor_download_zip_streams_images_and_captions(self):
        from backend.tageditor.routes import router as tageditor_router

        with tempfile.TemporaryDirectory() as tmp:
            ds = Path(tmp) / "数据集"
            ds.mkdir()
            (ds / "01.png").write_bytes(b"\x89PNGfake")
            (ds / "01.txt").write_text("1girl, solo", encoding="utf-8")
            (ds / "phone.JPG").write_bytes(b"photo")
            (ds / "phone.txt").write_text("portrait", encoding="utf-8")
            (ds / ".hidden.png").write_bytes(b"secret")

            app = FastAPI()
            app.include_router(tageditor_router, prefix="/api")
            with TestClient(app) as client:
                resp = client.get("/api/tageditor/download-zip", params={"dir": str(ds)})
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.headers.get("content-type"), "application/zip")
                self.assertEqual(resp.headers.get("x-accel-buffering"), "no")
                self.assertIn("UTF-8''", resp.headers.get("content-disposition", ""))
                with zipfile.ZipFile(io.BytesIO(resp.content), "r") as zf:
                    self.assertIsNone(zf.testzip())
                    self.assertEqual(set(zf.namelist()), {"01.png", "01.txt", "phone.JPG", "phone.txt"})
                    self.assertEqual(zf.read("01.txt"), b"1girl, solo")


class StorageConstantsAndRootPathTests(unittest.TestCase):
    _STORAGE_ENV_KEYS = (
        "ANIMA_DATA_DIR", "ANIMA_MODELS_DIR", "ANIMA_TRAIN_DIR", "ANIMA_OUTPUT_DIR",
        "ANIMA_CONFIG_DIR", "ANIMA_LOGS_DIR", "ANIMA_CACHE_DIR", "ANIMA_HF_CACHE_DIR",
        "HF_HOME", "ANIMA_ROOT_PATH",
    )

    def setUp(self):
        self._saved_env = {k: os.environ.get(k) for k in self._STORAGE_ENV_KEYS}

    def tearDown(self):
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        constants.refresh_storage_paths()

    def test_anima_data_dir_moves_persistent_dirs_while_cache_stays_local(self):
        for k in self._STORAGE_ENV_KEYS:
            os.environ.pop(k, None)
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "drive_data"
            os.environ["ANIMA_DATA_DIR"] = str(data_dir)
            roots = constants.refresh_storage_paths()

            self.assertEqual(roots["data_dir"], data_dir)
            self.assertEqual(roots["models_dir"], data_dir / "models")
            self.assertEqual(roots["train_dir"], data_dir / "train")
            self.assertEqual(roots["output_dir"], data_dir / "output")
            self.assertEqual(roots["config_dir"], data_dir / "config")
            self.assertEqual(roots["logs_dir"], data_dir / "logs")
            self.assertEqual(roots["autosave_dir"], data_dir / "config" / "autosave")
            # Cache dirs MUST remain local under REPO_ROOT!
            self.assertEqual(roots["cache_dir"], constants.REPO_ROOT / "cache")
            self.assertEqual(roots["hf_cache_dir"], constants.REPO_ROOT / "huggingface")

            # Logical project path resolution
            self.assertEqual(constants.resolve_project_path("output/run1"), (data_dir / "output" / "run1").resolve())
            self.assertEqual(constants.resolve_project_path("./models/a.safetensors"), (data_dir / "models" / "a.safetensors").resolve())

            # Per-directory overrides win over ANIMA_DATA_DIR
            custom_out = Path(tmp) / "fast_out"
            custom_cache = Path(tmp) / "local_ssd_cache"
            os.environ["ANIMA_OUTPUT_DIR"] = str(custom_out)
            os.environ["ANIMA_CACHE_DIR"] = str(custom_cache)
            roots2 = constants.refresh_storage_paths()
            self.assertEqual(roots2["output_dir"], custom_out)
            self.assertEqual(roots2["cache_dir"], custom_cache)
            self.assertEqual(roots2["models_dir"], data_dir / "models")


class FuseSafetyAndOptimizationTests(unittest.TestCase):
    def tearDown(self):
        file_io.clear_fs_cache()
        os.environ.pop("ANIMA_NO_FSYNC", None)
        os.environ.pop("ANIMA_MONITOR_INTERVAL", None)

    def test_proc_mounts_fuse_detection_and_fsync_skip(self):
        sample_mounts = (
            "/dev/sda1 / ext4 rw,relatime 0 0\n"
            "drive /content/drive fuse.drive rw,nosuid,nodev 0 0\n"
            "nfs_srv:/export /mnt/My\\040Share nfs4 rw,relatime 0 0\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            mounts_file = Path(tmp) / "mounts"
            mounts_file.write_text(sample_mounts, encoding="utf-8")
            with patch.object(file_io, "_PROC_MOUNTS_PATH", mounts_file):
                file_io.clear_fs_cache()
                with patch.object(file_io, "_resolve_existing_ancestor", side_effect=lambda p: str(p).replace("\\", "/")):
                    self.assertFalse(file_io.is_fuse_or_network_fs("/content/lora-scripts-anima/cache/x.tmp"))
                    self.assertTrue(file_io.should_fsync("/content/lora-scripts-anima/cache/x.tmp"))

                    self.assertTrue(file_io.is_fuse_or_network_fs("/content/drive/MyDrive/Anima_LoRA/output/run/meta.json"))
                    self.assertFalse(file_io.should_fsync("/content/drive/MyDrive/Anima_LoRA/output/run/meta.json"))

                    self.assertTrue(file_io.is_fuse_or_network_fs("/mnt/My Share/output/run/meta.json"))

                # Explicit ANIMA_NO_FSYNC=1 override skips fsync even on local disk
                os.environ["ANIMA_NO_FSYNC"] = "1"
                self.assertFalse(file_io.should_fsync("/content/lora-scripts-anima/cache/x.tmp"))

                # Verify atomic_write_text skips os.fsync when ANIMA_NO_FSYNC=1
                target = Path(tmp) / "written.txt"
                with patch.object(file_io.os, "fsync") as mock_fsync:
                    file_io.atomic_write_text(target, "hello")
                    mock_fsync.assert_not_called()
                self.assertEqual(target.read_text(encoding="utf-8"), "hello")

    def test_is_fuse_or_network_fs_dir_cache_hit_skips_is_dir_and_preserves_mountpoint_semantics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            mnt = root / "mnt"
            fuse_dir = mnt / "fuse_drive"
            fuse_dir.mkdir(parents=True)
            fuse_file = fuse_dir / "meta.json"
            fuse_file.write_text("{}", encoding="utf-8")
            local_file = mnt / "local.txt"
            local_file.write_text("ok", encoding="utf-8")

            fuse_mount = str(fuse_dir).replace("\\", "/")
            mounts_file = root / "mounts"
            mounts_file.write_text(
                f"/dev/sda1 / ext4 rw,relatime 0 0\n"
                f"drive {fuse_mount} fuse.drive rw,nosuid,nodev 0 0\n",
                encoding="utf-8",
            )
            with patch.object(file_io, "_PROC_MOUNTS_PATH", mounts_file):
                file_io.clear_fs_cache()
                # Warm parent directory cache first (ext4 -> False).
                self.assertFalse(file_io.is_fuse_or_network_fs(mnt))
                # Mountpoint subdirectory MUST still detect FUSE (never inherit parent's False).
                self.assertTrue(file_io.is_fuse_or_network_fs(fuse_dir))

                # Second lookup on cached directory path must hit cache with 0 is_dir() calls.
                orig_is_dir = Path.is_dir
                is_dir_calls = 0

                def counting_is_dir(path_self):
                    nonlocal is_dir_calls
                    is_dir_calls += 1
                    return orig_is_dir(path_self)

                with patch.object(Path, "is_dir", counting_is_dir):
                    self.assertTrue(file_io.is_fuse_or_network_fs(fuse_dir))
                    self.assertFalse(file_io.is_fuse_or_network_fs(mnt))
                    self.assertEqual(is_dir_calls, 0)

                    # File paths still classify via their parent directory.
                    self.assertTrue(file_io.is_fuse_or_network_fs(fuse_file))
                    self.assertFalse(file_io.is_fuse_or_network_fs(local_file))
                    self.assertEqual(is_dir_calls, 2)

    def test_training_logging_flock_fallback_on_unsupported_fs(self):
        from tools.python_startup.training_logging import _OutputLock

        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "test.lock"
            lock = _OutputLock(str(lock_path))

            fake_fcntl = types.SimpleNamespace(
                LOCK_EX=2,
                LOCK_UN=8,
                flock=lambda fd, op: (_ for _ in ()).throw(OSError(errno.ENOLCK, "No locks available")),
            )
            with (
                patch.dict(sys.modules, {"fcntl": fake_fcntl}),
                patch("tools.python_startup.training_logging.os.name", "posix"),
            ):
                entered = []
                with lock.hold():
                    entered.append(1)
                # Second entry uses in-process fallback cleanly without raising
                with lock.hold():
                    entered.append(2)
                self.assertEqual(entered, [1, 2])
                self.assertTrue(lock._flock_disabled)
                self.assertIsNone(lock.fd)

    def test_hf_download_stages_in_local_cache_and_handles_exdev_promote(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_cache = root / "local_cache"
            dest = root / "remote_models" / "anima.safetensors"
            with patch.object(constants, "CACHE_DIR", fake_cache):
                prefix = hf_download._staging_prefix(dest)
                self.assertEqual(prefix.parent, fake_cache / "downloads")
                partial = Path(f"{prefix}.partial")
                partial.write_bytes(b"MODEL_BYTES_12345")

                real_replace = os.replace
                calls = {"n": 0}

                def exdev_first(src, dst):
                    calls["n"] += 1
                    if calls["n"] == 1:
                        raise OSError(errno.EXDEV, "Invalid cross-device link")
                    return real_replace(src, dst)

                with patch.object(hf_download.os, "replace", side_effect=exdev_first):
                    hf_download._promote_file(partial, dest)

                self.assertEqual(dest.read_bytes(), b"MODEL_BYTES_12345")
                self.assertFalse(partial.exists())


if __name__ == "__main__":
    unittest.main()
