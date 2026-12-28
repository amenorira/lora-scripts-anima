"""Tests for thread-safe, batch-coalesced import cache invalidation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib
from importlib.machinery import PathFinder
import importlib.metadata
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from backend.utils import accelerator, import_cache


class ImportCacheTests(unittest.TestCase):
    def test_concurrent_calls_are_serialized_and_batched(self):
        first_started = threading.Event()
        release_first = threading.Event()
        all_waiting = threading.Event()
        active = 0
        max_active = 0
        calls = 0
        waiting = 0
        state_lock = threading.Lock()
        real_wait = import_cache._cond.wait

        def fake_invalidate():
            nonlocal active, max_active, calls
            with state_lock:
                calls += 1
                call_idx = calls
                active += 1
                max_active = max(max_active, active)
            try:
                if call_idx == 1:
                    first_started.set()
                    self.assertTrue(release_first.wait(timeout=3.0))
            finally:
                with state_lock:
                    active -= 1

        def tracked_wait(*args, **kwargs):
            nonlocal waiting
            waiting += 1
            if waiting == 11:
                all_waiting.set()
            return real_wait(*args, **kwargs)

        with patch.object(import_cache.importlib, "invalidate_caches", side_effect=fake_invalidate), \
             patch.object(import_cache._cond, "wait", side_effect=tracked_wait):
            with ThreadPoolExecutor(max_workers=12) as pool:
                first_future = pool.submit(import_cache.invalidate_import_caches)
                self.assertTrue(first_started.wait(timeout=2.0))

                waiters = [pool.submit(import_cache.invalidate_import_caches) for _ in range(11)]
                self.assertTrue(all_waiting.wait(timeout=3.0))
                release_first.set()

                first_future.result(timeout=5.0)
                for future in waiters:
                    future.result(timeout=5.0)

        self.assertEqual(max_active, 1, "importlib.invalidate_caches must never overlap across threads")
        self.assertEqual(calls, 2, f"expected 11 queued waiters to batch into 1 follow-up pass, got {calls} calls")

    def test_concurrent_linearizable_discovery_without_time_window_staleness(self):
        first_started = threading.Event()
        release_first = threading.Event()
        waiter_queued = threading.Event()
        real_invalidate = importlib.invalidate_caches
        real_wait = import_cache._cond.wait
        calls = 0

        def hooked_invalidate():
            nonlocal calls
            calls += 1
            if calls == 1:
                first_started.set()
                self.assertTrue(release_first.wait(timeout=3.0))
            return real_invalidate()

        def tracked_wait(*args, **kwargs):
            waiter_queued.set()
            return real_wait(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # 1. Sequential calls back-to-back with unchanged mtime must each discover new modules.
            for name in ("mod_alpha", "mod_beta"):
                self.assertIsNone(PathFinder.find_spec(name, [directory]))
                before = root.stat()
                (root / f"{name}.py").touch()
                os.utime(root, ns=(before.st_atime_ns, before.st_mtime_ns))
                import_cache.invalidate_import_caches()
                self.assertIsNotNone(PathFinder.find_spec(name, [directory]))

            # 2. Concurrent linearizability: file written after thread A started invalidating
            #    must still be visible to thread B when thread B's call returns.
            self.assertIsNone(PathFinder.find_spec("mod_gamma", [directory]))
            with patch.object(import_cache.importlib, "invalidate_caches", side_effect=hooked_invalidate), \
                 patch.object(import_cache._cond, "wait", side_effect=tracked_wait):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fa = pool.submit(import_cache.invalidate_import_caches)
                    self.assertTrue(first_started.wait(timeout=2.0))

                    before = root.stat()
                    (root / "mod_gamma.py").touch()
                    os.utime(root, ns=(before.st_atime_ns, before.st_mtime_ns))

                    fb = pool.submit(import_cache.invalidate_import_caches)
                    self.assertTrue(waiter_queued.wait(timeout=2.0))
                    release_first.set()

                    fa.result(timeout=5.0)
                    fb.result(timeout=5.0)

            self.assertEqual(calls, 2)
            self.assertIsNotNone(PathFinder.find_spec("mod_gamma", [directory]))

    def test_retries_transient_race_and_succeeds_without_fallback(self):
        attempts = 0
        real_invalidate = importlib.invalidate_caches

        def flaky_invalidate():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise KeyError("transient.zip")
            if attempts == 2:
                raise RuntimeError("dictionary changed size during iteration")
            return real_invalidate()

        with patch.object(import_cache.importlib, "invalidate_caches", side_effect=flaky_invalidate), \
             patch.object(import_cache, "_fallback_invalidate_caches", side_effect=AssertionError("should not fallback")):
            import_cache.invalidate_import_caches()

        self.assertEqual(attempts, 3)

    def test_fallback_invalidates_metadata_namespace_epoch_and_non_abs_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pkg_name = "anima_fallback_meta_test_pkg"
            sys.path.insert(0, directory)
            special_keys = [
                os.path.abspath("nonexistent_python312_race_sentinel.zip"),
                "",
                None,
                "relative_dir",
            ]
            if os.name == "nt":
                special_keys.extend([r"\root_relative_win", "/root_relative_posix", "C:drive_relative_win"])

            class DummyEntryFinder:
                def __init__(self):
                    self.called = False

                def invalidate_caches(self):
                    self.called = True

            class DummyMetaFinder:
                def __init__(self):
                    self.called = False

                def invalidate_caches(self):
                    self.called = True

            dummy_meta = DummyMetaFinder()
            dummy_entries = {}
            namespace_path = getattr(getattr(importlib, "_bootstrap_external", None), "_NamespacePath", None)
            epoch_before = getattr(namespace_path, "_epoch", None)

            try:
                # Warm importlib.metadata negative cache before creating .dist-info with unchanged mtime.
                with self.assertRaises(importlib.metadata.PackageNotFoundError):
                    importlib.metadata.version(pkg_name)

                before = root.stat()
                dist_info = root / f"{pkg_name}-1.2.3.dist-info"
                dist_info.mkdir()
                (dist_info / "METADATA").write_text(
                    f"Metadata-Version: 2.1\nName: {pkg_name}\nVersion: 1.2.3\n",
                    encoding="utf-8",
                )
                os.utime(root, ns=(before.st_atime_ns, before.st_mtime_ns))

                for key in special_keys:
                    if key == special_keys[0]:
                        sys.path_importer_cache[key] = None
                    else:
                        finder = DummyEntryFinder()
                        dummy_entries[key] = finder
                        sys.path_importer_cache[key] = finder
                sys.meta_path.append(dummy_meta)

                with patch.object(
                    import_cache.importlib,
                    "invalidate_caches",
                    side_effect=KeyError(special_keys[0]),
                ) as mocked:
                    import_cache.invalidate_import_caches()

                self.assertEqual(mocked.call_count, 4)
                for key in special_keys:
                    self.assertNotIn(key, sys.path_importer_cache, f"key {key!r} should have been evicted")
                self.assertTrue(dummy_meta.called)
                if epoch_before is not None:
                    self.assertGreater(namespace_path._epoch, epoch_before)
                self.assertEqual(importlib.metadata.version(pkg_name), "1.2.3")
            finally:
                if directory in sys.path:
                    sys.path.remove(directory)
                if dummy_meta in sys.meta_path:
                    sys.meta_path.remove(dummy_meta)
                for key in special_keys:
                    sys.path_importer_cache.pop(key, None)
                sys.path_importer_cache.pop(directory, None)
                import_cache.invalidate_import_caches()

    def test_unexpected_error_does_not_mark_generation_completed_or_deadlock(self):
        first_started = threading.Event()
        release_first = threading.Event()
        waiter_queued = threading.Event()
        real_wait = import_cache._cond.wait
        calls = 0

        def flaky_invalidate():
            nonlocal calls
            calls += 1
            if calls == 1:
                first_started.set()
                self.assertTrue(release_first.wait(timeout=3.0))
                raise OSError("transient disk error")

        def tracked_wait(*args, **kwargs):
            waiter_queued.set()
            return real_wait(*args, **kwargs)

        with patch.object(import_cache.importlib, "invalidate_caches", side_effect=flaky_invalidate), \
             patch.object(import_cache._cond, "wait", side_effect=tracked_wait):
            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(import_cache.invalidate_import_caches)
                self.assertTrue(first_started.wait(timeout=2.0))
                f2 = pool.submit(import_cache.invalidate_import_caches)
                self.assertTrue(waiter_queued.wait(timeout=2.0))
                release_first.set()

                with self.assertRaises(OSError):
                    f1.result(timeout=5.0)
                f2.result(timeout=5.0)

        self.assertEqual(calls, 2)

    def test_reentrant_call_on_same_thread_does_not_deadlock(self):
        reentered = threading.Event()

        def reentrant_invalidate():
            import_cache.invalidate_import_caches()
            reentered.set()

        with patch.object(import_cache.importlib, "invalidate_caches", side_effect=reentrant_invalidate):
            import_cache.invalidate_import_caches()

        self.assertTrue(reentered.is_set())

    def test_clear_accelerator_cache_still_invalidates_snapshot_when_import_cache_fails(self):
        snap = {"backend": "cuda", "gpus": [], "capabilities": {}}
        accelerator.apply_capabilities_snapshot(snap, hw_fp=("2.12.1+cu130", None, True))
        gen_before = accelerator._cache_generation

        with patch.object(accelerator, "invalidate_import_caches", side_effect=OSError("boom")):
            with self.assertRaises(OSError):
                accelerator.clear_accelerator_cache(packages_only=True)

        self.assertGreater(accelerator._cache_generation, gen_before)
        self.assertIsNotNone(accelerator._cache_meta)
        self.assertFalse(accelerator._cache_meta[1])

        with patch.object(accelerator, "invalidate_import_caches", side_effect=OSError("boom")):
            with self.assertRaises(OSError):
                accelerator.clear_accelerator_cache(packages_only=False)

        self.assertIsNone(accelerator._cached_capabilities)
        self.assertIsNone(accelerator._cache_meta)

    def test_concurrent_race_against_external_none_mutations_never_raises(self):
        stop = threading.Event()
        sentinel_keys = [os.path.abspath(f"__anima_race_zip_{i}.zip") for i in range(8)]
        errors: list[BaseException] = []

        def mutator():
            while not stop.is_set():
                for key in sentinel_keys:
                    sys.path_importer_cache[key] = None
                for key in sentinel_keys:
                    sys.path_importer_cache.pop(key, None)
                time.sleep(0)

        def worker():
            try:
                for _ in range(20):
                    import_cache.invalidate_import_caches()
            except BaseException as exc:  # pragma: no cover - test assertion captures failures
                errors.append(exc)

        mutator_thread = threading.Thread(target=mutator, daemon=True)
        mutator_thread.start()
        try:
            threads = [threading.Thread(target=worker) for _ in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15.0)
                self.assertFalse(t.is_alive())
        finally:
            stop.set()
            mutator_thread.join(timeout=5.0)
            for key in sentinel_keys:
                sys.path_importer_cache.pop(key, None)

        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
