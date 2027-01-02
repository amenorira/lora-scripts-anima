"""Windows replacement contention must be bounded and preserve existing data."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import call, patch

from backend.utils import file_io


def windows_busy(code=5):
    error = PermissionError("file is busy")
    error.winerror = code
    return error


class LogTailTests(unittest.TestCase):
    def test_cutoff_keeps_complete_lines_and_a_single_oversized_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.log"
            tail = "完整\r\nlast\n".encode()
            path.write_bytes(b"previous\r\n" + tail)
            self.assertEqual(file_io.read_log_tail(path, len(tail)), tail)
            self.assertEqual(file_io.read_log_tail(path, len(tail) - 1), b"last\n")
            for ending in (b"", b"\n"):
                path.write_bytes(b"x" * 100_000 + ending)
                self.assertEqual(file_io.read_log_tail(path, 12), (b"x" * 12 + ending)[-12:])


class AtomicReplacementTests(unittest.TestCase):
    def setUp(self):
        # The compatibility path remains necessary on unsupported filesystems.
        legacy = patch.object(file_io, "_windows", None)
        legacy.start()
        self.addCleanup(legacy.stop)

    def test_text_creates_parents_only_after_cancellation_check(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "new" / "nested" / "caption.txt"
            cancel = threading.Event()
            cancel.set()
            with self.assertRaises(InterruptedError):
                file_io.atomic_write_text(target, "cancelled", cancel_event=cancel)
            self.assertFalse(target.parent.exists())
            file_io.atomic_write_text(target, "标签")
            self.assertEqual(target.read_text(encoding="utf-8"), "标签")

    def test_persistent_contention_stops_and_preserves_the_original(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "caption.txt"
            target.write_text("original", encoding="utf-8")
            with patch.object(file_io.os, "replace", side_effect=windows_busy()) as replace, \
                    patch.object(file_io.time, "sleep") as sleep:
                with self.assertRaises(PermissionError):
                    file_io.atomic_write_text(target, "replacement")
            self.assertEqual(replace.call_count, 5)
            self.assertEqual(sleep.call_args_list, [call(.02), call(.04), call(.08), call(.16)])
            self.assertEqual(target.read_text(encoding="utf-8"), "original")
            self.assertEqual(list(target.parent.iterdir()), [target])

    def test_windows_fallback_to_os_replace_retries_winerror_5_while_native_does_not(self):
        class _FallbackWindows:
            @staticmethod
            def try_atomic_replace(_src, _dst):
                return False

        class _NativeDeniedWindows:
            @staticmethod
            def try_atomic_replace(_src, _dst):
                raise windows_busy(5)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / "tmp.bin"
            dst = root / "out.bin"
            src.write_bytes(b"new-bytes")
            dst.write_bytes(b"old-bytes")

            real_replace = file_io.os.replace
            calls = {"n": 0}

            def _flaky_replace(s, d):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise windows_busy(5)
                return real_replace(s, d)

            with patch.object(file_io, "_windows", _FallbackWindows()), \
                    patch.object(file_io.os, "replace", side_effect=_flaky_replace), \
                    patch.object(file_io.time, "sleep") as sleep:
                file_io.atomic_replace(src, dst)
            self.assertEqual(calls["n"], 2)
            self.assertEqual(sleep.call_args_list, [call(0.02)])
            self.assertEqual(dst.read_bytes(), b"new-bytes")

            src2 = root / "tmp2.bin"
            src2.write_bytes(b"denied")
            with patch.object(file_io, "_windows", _NativeDeniedWindows()), \
                    patch.object(file_io.time, "sleep") as sleep:
                with self.assertRaises(PermissionError):
                    file_io.atomic_replace(src2, dst)
            sleep.assert_not_called()

    def test_posix_no_overwrite_fallback_guards_missing_source_cancel_and_existing_target(self):
        import errno

        def _no_hardlink(_src, _dst):
            raise OSError(errno.EOPNOTSUPP, "hardlink unsupported")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(file_io.os, "name", "posix"), \
                    patch.object(file_io.os, "link", side_effect=_no_hardlink), \
                    patch.object(file_io, "_try_linux_rename_noreplace", return_value=False):
                # 1. Missing source must not create an empty target file
                missing_src = root / "missing.tmp"
                target1 = root / "target1.bin"
                with self.assertRaises(FileNotFoundError):
                    file_io.atomic_publish_file(missing_src, target1, overwrite=False)
                self.assertFalse(target1.exists())

                # 2. Existing target must raise FileExistsError and remain intact
                src2 = root / "src2.tmp"
                src2.write_bytes(b"new")
                target2 = root / "target2.bin"
                target2.write_bytes(b"existing")
                with self.assertRaises(FileExistsError):
                    file_io.atomic_publish_file(src2, target2, overwrite=False)
                self.assertEqual(target2.read_bytes(), b"existing")

                # 3. Mid-copy cancellation cleans up partial target
                src3 = root / "src3.tmp"
                src3.write_bytes(b"x" * (2 * 1024 * 1024))
                target3 = root / "target3.bin"
                cancel_event = threading.Event()
                real_open = Path.open

                class _CancellingReader:
                    def __init__(self, fh):
                        self._fh = fh
                        self._reads = 0

                    def __enter__(self):
                        self._fh.__enter__()
                        return self

                    def __exit__(self, *args):
                        return self._fh.__exit__(*args)

                    def read(self, n=-1):
                        self._reads += 1
                        if self._reads == 2:
                            cancel_event.set()
                        return self._fh.read(n)

                def _open_wrap(self_path, mode="r", *args, **kwargs):
                    fh = real_open(self_path, mode, *args, **kwargs)
                    if self_path == src3 and mode == "rb":
                        return _CancellingReader(fh)
                    return fh

                with patch.object(Path, "open", _open_wrap):
                    with self.assertRaises(InterruptedError):
                        file_io.atomic_publish_file(src3, target3, overwrite=False, cancel_event=cancel_event)
                self.assertFalse(target3.exists())

                # 4. Normal fallback copies complete bytes and removes source
                src4 = root / "src4.tmp"
                src4.write_bytes(b"complete-payload")
                target4 = root / "target4.bin"
                file_io.atomic_publish_file(src4, target4, overwrite=False)
                self.assertEqual(target4.read_bytes(), b"complete-payload")
                self.assertFalse(src4.exists())


class SharedReaderTests(unittest.TestCase):
    def test_concurrent_cache_writers_own_different_complete_temporary_files(self):
        def write_manifest(path: Path, payload: dict) -> None:
            file_io.atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "manifest.json"
            barrier = threading.Barrier(2)
            sources = []
            replace = file_io.atomic_replace

            def publish_together(source, destination, **options):
                sources.append(source)
                barrier.wait(timeout=10)
                replace(source, destination, **options)

            payloads = [{"writer": index, "content": str(index) * 1000} for index in (1, 2)]
            with patch.object(file_io, "atomic_replace", side_effect=publish_together):
                with ThreadPoolExecutor(max_workers=2) as executor:
                    futures = [executor.submit(write_manifest, target, payload) for payload in payloads]
                    for future in futures:
                        future.result(timeout=15)
            self.assertEqual(len(set(sources)), 2)
            self.assertIn(json.loads(file_io.read_text(target)), payloads)
            self.assertEqual(list(target.parent.iterdir()), [target])


@unittest.skipUnless(os.name == "nt", "Windows handle semantics")
class WindowsAtomicIOTests(unittest.TestCase):
    """Real Windows handle tests: readers retain old bytes while writers publish new ones."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        source, target = self.root / "probe.tmp", self.root / "probe.txt"
        source.write_bytes(b"probe")
        if not file_io._windows.try_atomic_replace(source, target):
            self.skipTest("Filesystem does not support FileRenameInfoEx")

    def test_open_reader_keeps_old_bytes_and_new_readers_see_replacement_without_retry(self):
        target = self.root / ("a" * 210 + "标签😀.txt")
        target.write_bytes(b"old version")
        with file_io.open_read(target) as reader:
            with patch.object(file_io.time, "sleep") as sleep:
                file_io.atomic_write_text(target, "new version")
            sleep.assert_not_called()
            self.assertEqual(reader.read(), b"old version")
            self.assertEqual(file_io.read_text(target), "new version")
