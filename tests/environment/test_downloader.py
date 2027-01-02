"""Multi-source downloader tests: resume, Range size fallback, token isolation, 429, stall, SHA-256."""
import errno
import hashlib
import io
import os
import tempfile
import threading
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import MagicMock, patch

from backend.utils import downloader as dl
from tools.network_mirror import DownloadSource


def reply(data=b"abcdef", status=200, headers=None):
    response = MagicMock()
    response.status_code = status
    response.headers = {"content-length": str(len(data))} if headers is None else headers
    response.iter_content.return_value = [data] if isinstance(data, bytes) else list(data)
    response.__enter__.return_value = response
    return response


class DownloaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dest = Path(self.temp.name) / "model.bin"
        cache = patch("backend.constants.CACHE_DIR", Path(self.temp.name) / "cache")
        cache.start()
        self.addCleanup(cache.stop)
        self.partial = Path(f"{dl._staging_prefix(self.dest)}.partial")
        self.meta = Path(f"{dl._staging_prefix(self.dest)}.meta")

    def test_next_file_resets_rich_total_and_completion(self):
        from rich.console import Console
        console = Console(file=io.StringIO(), force_terminal=True)
        bar = dl.make_progress_bar(console=console)
        progress = dict(filename="a", total=100, downloaded=50)
        with (patch("backend.log.console", console), patch.object(dl, "make_progress_bar", return_value=bar),
              dl.download_progress(progress, threading.Lock()) as update):
            update("")
            progress.update(downloaded=100)
            update("")
            self.assertTrue(bar.tasks[0].finished)
            progress.update(filename="b", total=0, downloaded=2)
            update("")
            task, = bar.tasks
            self.assertEqual((task.description, task.total, task.completed, task.finished), ("b", None, 2, False))

    def test_wrong_resume_offset_never_replaces_destination(self):
        self.dest.write_bytes(b"original")
        self.partial.write_bytes(b"abc")
        self.meta.write_text("single:6", encoding="ascii")
        response = reply(b"xyz", 206, {"content-range": "bytes 0-2/6"})
        with patch.object(dl, "_head_total", return_value=(6, None)), patch("requests.get", return_value=response) as get:
            with self.assertRaises(dl.IntegrityError):
                dl.download_file(["https://example.invalid/file"], self.dest)
        self.assertEqual(get.call_args.kwargs["headers"].get("Range"), "bytes=3-")
        self.assertEqual(self.dest.read_bytes(), b"original")
        self.assertFalse(self.partial.exists())
        self.assertFalse(self.meta.exists())

    def test_stall_preserves_partial_and_resumes_from_next_source(self):
        slow_resp = reply([b"abc", b"d"], 200, {"content-length": "6"})
        fast_resp = reply(b"ef", 206, {"content-range": "bytes 4-5/6"})

        clock = iter([0.0, 0.5, 11.0, 11.1, 11.2, 11.3])

        def fake_get(url, **kwargs):
            if "slow.invalid" in url:
                return slow_resp
            self.assertEqual(kwargs["headers"].get("Range"), "bytes=4-")
            return fast_resp

        with patch.object(dl, "_head_total", return_value=(6, None)), \
             patch.object(dl, "_REPORT_INTERVAL", 0.0), \
             patch.object(dl, "_LOW_SPEED_WINDOW", 5.0), \
             patch.object(dl, "_MIN_SPEED_BYTES", 1024 * 1024), \
             patch.object(dl.time, "monotonic", side_effect=lambda: next(clock, 12.0)), \
             patch("requests.get", side_effect=fake_get):
            out = dl.download_file(
                ["https://slow.invalid/file.bin", "https://fast.invalid/file.bin"],
                self.dest,
                expected_size=6,
            )

        self.assertEqual(out.read_bytes(), b"abcdef")

    def test_sha256_mismatch_clears_temp_and_falls_back_to_valid_source(self):
        self.dest.write_bytes(b"existing")
        bad_payload = b"corrupted"
        good_payload = b"validdata"
        good_sha = hashlib.sha256(good_payload).hexdigest()

        bad_resp = reply(bad_payload, 200, {"content-length": str(len(bad_payload))})
        good_resp = reply(good_payload, 200, {"content-length": str(len(good_payload))})

        with patch.object(dl, "_head_total", return_value=(len(good_payload), None)), \
             patch("requests.get", side_effect=[bad_resp, good_resp]):
            out = dl.download_file(
                ["https://bad.invalid/file", "https://good.invalid/file"],
                self.dest,
                expected_size=len(good_payload),
                expected_sha256=good_sha,
            )

        self.assertEqual(out.read_bytes(), good_payload)
        self.assertFalse(self.partial.exists())

    def test_public_wheel_fallback_keeps_head_range_and_full_get_anonymous(self):
        urls = ["https://huggingface.co/wheel", "https://github.com/wheel"]
        # Upstream ignores Range, so the downloader also exercises its full GET.
        with patch.object(dl, "_hf_token") as auth, \
             patch.object(dl, "_PART_MIN", 6), \
             patch("requests.head", side_effect=[OSError("offline"), reply()]) as head, \
             patch("requests.get", side_effect=[reply(), reply()]) as get:
            dl.download_file(urls, self.dest)

        auth.assert_not_called()
        self.assertEqual([call.args[0] for call in head.call_args_list], urls)
        self.assertEqual([call.args[0] for call in get.call_args_list], [urls[1]] * 2)
        for call in head.call_args_list + get.call_args_list:
            self.assertNotIn("Authorization", call.kwargs["headers"])
            self.assertEqual(call.kwargs["headers"]["Accept-Encoding"], "identity")
        self.assertEqual(get.call_args_list[0].kwargs["headers"]["Range"], "bytes=0-5")
        self.assertNotIn("Range", get.call_args_list[1].kwargs["headers"])

    def test_token_isolation_between_modelscope_and_hf(self):
        self.assertEqual(dl._HF_PROVIDERS, frozenset({"huggingface", "hf-mirror"}))
        self.assertEqual(dl._MIRROR_PROVIDERS, frozenset({"modelscope", "huggingface", "hf-mirror"}))
        ms_src = DownloadSource("https://modelscope.cn/models/org/repo/resolve/master/file", "modelscope")
        hf_src = DownloadSource("https://huggingface.co/org/repo/resolve/main/file", "huggingface")

        for ms_key, expected_ms_auth in (("", None), ("ms-secret", "Bearer ms-secret")):
            with self.subTest(ms_key=bool(ms_key)):
                seen_headers: dict[str, dict[str, str]] = {}

                def fake_head(url, *, headers, **kwargs):
                    seen_headers[url] = dict(headers)
                    if "modelscope.cn" in url:
                        raise OSError("ms down")
                    return reply()

                with patch.dict(os.environ, {"MODELSCOPE_API_KEY": ms_key}, clear=False), \
                     patch.object(dl, "resolve_download_sources", return_value=[ms_src, hf_src]), \
                     patch("huggingface_hub.get_token", return_value="hf-secret"), \
                     patch("requests.head", side_effect=fake_head), \
                     patch("requests.get", return_value=reply()) as get:
                    dl.download_hub_file("org/repo", "file", self.dest, ms_repo="org/repo")

                self.assertEqual(seen_headers[ms_src.url].get("Authorization"), expected_ms_auth)
                self.assertEqual(seen_headers[hf_src.url].get("Authorization"), "Bearer hf-secret")
                self.assertEqual(get.call_args.kwargs["headers"].get("Authorization"), "Bearer hf-secret")

    def test_head_without_content_length_falls_back_to_range_probe(self):
        # ModelScope returns HTTP 200 on HEAD without Content-Length; GET Range: 0-0 resolves exact size.
        head_no_len = reply(b"", 200, {"content-type": "application/octet-stream"})
        range_probe = reply(b"a", 206, {"content-range": "bytes 0-0/12", "content-length": "1"})
        part0 = reply(b"abcdef", 206, {"content-range": "bytes 0-5/12"})
        part1 = reply(b"ghijkl", 206, {"content-range": "bytes 6-11/12"})

        def fake_get(url, *, headers, **kwargs):
            rng = headers.get("Range")
            if rng == "bytes=0-0":
                return range_probe
            if rng == "bytes=0-5":
                return part0
            if rng == "bytes=6-11":
                return part1
            raise AssertionError(f"Unexpected range: {rng}")

        with patch.object(dl, "_PART_MIN", 6), \
             patch("requests.head", return_value=head_no_len), \
             patch("requests.get", side_effect=fake_get):
            out = dl.download_file(
                [DownloadSource("https://modelscope.cn/models/org/repo/resolve/master/f.bin", "modelscope")],
                self.dest,
                expected_size=12,
            )

        self.assertEqual(out.read_bytes(), b"abcdefghijkl")

    def test_probed_total_skips_redundant_head_request(self):
        src = DownloadSource("https://modelscope.cn/models/org/repo/resolve/master/f.bin", "modelscope", probed_total=6)
        with patch("requests.head") as head, patch("requests.get", return_value=reply(b"abcdef")):
            out = dl.download_file([src], self.dest, expected_size=6)
        head.assert_not_called()
        self.assertEqual(out.read_bytes(), b"abcdef")

    def test_rate_limit_429_preserves_progress_and_switches_source(self):
        ms_src = DownloadSource("https://modelscope.cn/models/org/repo/resolve/master/f.bin", "modelscope")
        hf_src = DownloadSource("https://hf-mirror.com/org/repo/resolve/main/f.bin", "hf-mirror")
        resp_429 = reply(b"", 429, {})
        resp_ok = reply(b"abcdef", 200, {"content-length": "6"})

        with patch.object(dl, "invalidate_hf_cache") as invalidate, \
             patch("requests.head", side_effect=[resp_429, reply(b"abcdef")]), \
             patch("requests.get", return_value=resp_ok):
            progress: dict = {}
            phases: list[str] = []
            out = dl.download_file(
                [ms_src, hf_src], self.dest, progress=progress,
                on_log=lambda _m: phases.append(progress.get("phase", "")),
            )

        self.assertEqual(out.read_bytes(), b"abcdef")
        self.assertEqual(progress["source"], "hf-mirror.com")
        self.assertEqual(progress["provider"], "hf-mirror")
        self.assertIn("retrying", phases)
        invalidate.assert_called_once()

    def test_slow_final_chunk_promotes_verified_file_without_switching_source(self):
        response = reply([b"abc", b"def"], headers={"content-length": "6"})
        with patch.object(dl, "_head_total", return_value=(6, None)), \
             patch.object(dl.time, "monotonic", side_effect=[0, 6, 12]), \
             patch("requests.get", return_value=response) as get:
            dl.download_file(
                ["https://slow.invalid/file", "https://backup.invalid/file"], self.dest,
                expected_sha256=hashlib.sha256(b"abcdef").hexdigest(),
            )
        self.assertEqual(self.dest.read_bytes(), b"abcdef")
        get.assert_called_once()

    def test_speed_window_measures_bursts_across_report_ticks(self):
        # The reporter sees one 256 KiB chunk every eight seconds (32 KiB/s).
        with patch.object(dl, "_LOW_SPEED_WINDOW", 10), patch.object(dl, "_MIN_SPEED_BYTES", 50 * 1024):
            for chunk_size, should_switch in ((256 * 1024, True), (512 * 1024, False)):
                with self.subTest(chunk_size=chunk_size):
                    samples = deque([(0.0, 0)])
                    for tick in range(1, 35):
                        now = tick * 0.3
                        switch = dl._below_speed_window(samples, now, int(now // 8) * chunk_size)
                        self.assertEqual(switch, now >= 10 and should_switch)

    def test_html_200_error_page_rejected_and_falls_back(self):
        html_resp = reply(
            b"<html><body>Maintenance</body></html>",
            200,
            {"content-length": "37", "content-type": "text/html; charset=utf-8"},
        )
        good_resp = reply(
            b"valid-model",
            200,
            {"content-length": "11", "content-type": "application/octet-stream"},
        )
        with patch.object(dl, "_head_total", return_value=(0, None)), \
             patch("requests.get", side_effect=[html_resp, good_resp]):
            out = dl.download_file(
                ["https://hijack.invalid/model.bin", "https://good.invalid/model.bin"],
                self.dest,
            )

        self.assertEqual(out.read_bytes(), b"valid-model")

    def test_multipart_meta_mismatch_clears_stale_parts_on_cross_source_size_change(self):
        prefix = dl._staging_prefix(self.dest)
        part0 = Path(f"{prefix}.part0")
        meta = Path(f"{prefix}.meta")
        seen_ranges: list[tuple[str, str]] = []

        def fake_head(url, **kwargs):
            size = 12 if "src1.invalid" in url else 14
            return reply(b"", 200, {"content-length": str(size), "accept-ranges": "bytes"})

        def fake_get(url, *, headers, **kwargs):
            rng = headers.get("Range", "")
            seen_ranges.append((url, rng))
            if "src1.invalid" in url:
                if rng == "bytes=0-5":
                    return reply(b"OLD000", 206, {"content-range": "bytes 0-5/12"})
                raise OSError("src1 dropped")
            if rng == "bytes=0-6":
                return reply(b"NEW_P0_", 206, {"content-range": "bytes 0-6/14"})
            if rng == "bytes=7-13":
                return reply(b"NEW_P1_", 206, {"content-range": "bytes 7-13/14"})
            raise AssertionError(f"Unexpected range {rng} for {url}")

        with patch.object(dl, "_PART_MIN", 6), \
             patch("requests.head", side_effect=fake_head), \
             patch("requests.get", side_effect=fake_get):
            out = dl.download_file(["https://src1.invalid/f.bin", "https://src2.invalid/f.bin"], self.dest)

        self.assertEqual(out.read_bytes(), b"NEW_P0_NEW_P1_")
        self.assertIn(("https://src2.invalid/f.bin", "bytes=0-6"), seen_ranges)
        self.assertFalse(part0.exists())
        self.assertFalse(meta.exists())

        # Stale .part0 without a .meta file must also be discarded rather than spliced.
        part0.write_bytes(b"STALE!")
        with patch.object(dl, "_PART_MIN", 6), \
             patch("requests.head", side_effect=fake_head), \
             patch("requests.get", side_effect=fake_get):
            out = dl.download_file(["https://src2.invalid/f.bin"], self.dest)
        self.assertEqual(out.read_bytes(), b"NEW_P0_NEW_P1_")

    def test_last_source_429_retries_with_concurrency_1_preserving_parts_and_skipping_head(self):
        part1_attempts = 0
        seen_ranges: list[str] = []
        progress: dict = {}
        phases: list[str] = []
        part0_done = threading.Event()

        part0_resp = reply(b"abcdef", 206, {"content-range": "bytes 0-5/12"})
        part0_resp.__exit__.side_effect = lambda *a: part0_done.set()

        def fake_get(url, *, headers, **kwargs):
            nonlocal part1_attempts
            rng = headers.get("Range", "")
            seen_ranges.append(rng)
            if rng == "bytes=0-5":
                return part0_resp
            if rng == "bytes=6-11":
                part1_attempts += 1
                if part1_attempts == 1:
                    part0_done.wait(timeout=2.0)
                    return reply(b"", 429, {})
                return reply(b"ghijkl", 206, {"content-range": "bytes 6-11/12"})
            raise AssertionError(f"Unexpected range: {rng}")

        with patch.object(dl, "_PART_MIN", 6), \
             patch.object(dl.time, "sleep") as sleep_mock, \
             patch("requests.head", return_value=reply(b"", 200, {"content-length": "12", "accept-ranges": "bytes"})) as head, \
             patch("requests.get", side_effect=fake_get):
            out = dl.download_file(
                [DownloadSource("https://only.invalid/f.bin", "modelscope")],
                self.dest,
                progress=progress,
                on_log=lambda _m: phases.append(progress.get("phase", "")),
            )

        self.assertEqual(out.read_bytes(), b"abcdefghijkl")
        head.assert_called_once()
        sleep_mock.assert_called_once_with(dl._RATE_LIMIT_BACKOFF_S)
        self.assertEqual(seen_ranges.count("bytes=0-5"), 1)
        self.assertEqual(seen_ranges.count("bytes=6-11"), 2)
        self.assertIn("retrying", phases)

    def test_multipart_error_priority_prefers_integrity_and_rate_limit_over_connection_error(self):
        # Both parts are in-flight; Part 0 fails first with ConnectionError, triggering stop.set(),
        # while Part 1 finishes afterward with a higher-priority error.
        def _make_race(on_part1, *, retry_ok=False):
            barrier = threading.Barrier(2, timeout=2.0)
            calls = {"n": 0}
            lock = threading.Lock()

            def _part(_url, part_file, _rs, _re, idx, _part_size, part_bytes, stop, _total, _headers, **_kw):
                with lock:
                    calls["n"] += 1
                    first_pass = calls["n"] <= 2
                if first_pass:
                    barrier.wait()
                    if idx == 0:
                        raise ConnectionError("part 0 reset")
                    stop.wait(timeout=2.0)
                    on_part1(part_file)
                assert retry_ok
                data = b"abcdef" if idx == 0 else b"ghijkl"
                part_file.write_bytes(data)
                part_bytes[idx] = len(data)

            return _part

        def _corrupt_part1(part_file):
            part_file.write_bytes(b"bad")
            raise dl.IntegrityError("part 1 corrupt")

        with patch.object(dl, "_PART_MIN", 6), \
             patch.object(dl, "_head_total", return_value=(12, True)), \
             patch.object(dl, "_download_part", side_effect=_make_race(_corrupt_part1)):
            with self.assertRaises(dl.IntegrityError):
                dl.download_file(["https://only.invalid/f.bin"], self.dest)
        self.assertFalse(Path(f"{dl._staging_prefix(self.dest)}.part1").exists())

        def _rate_limit_part1(_part_file):
            raise dl._RateLimitError("part 1 429")

        with patch.object(dl, "_PART_MIN", 6), \
             patch.object(dl.time, "sleep") as sleep_mock, \
             patch.object(dl, "_head_total", return_value=(12, True)), \
             patch.object(dl, "_download_part", side_effect=_make_race(_rate_limit_part1, retry_ok=True)):
            out = dl.download_file(["https://only.invalid/f.bin"], self.dest)

        self.assertEqual(out.read_bytes(), b"abcdefghijkl")
        sleep_mock.assert_called_once_with(dl._RATE_LIMIT_BACKOFF_S)

    def test_range_unsupported_skips_concurrent_range_gets(self):
        # 1) Pre-probed DownloadSource.range_supported=False goes straight to single-stream GET.
        src = DownloadSource("https://norng.invalid/f.bin", "direct", probed_total=12, range_supported=False)
        with patch.object(dl, "_PART_MIN", 6), \
             patch("requests.head") as head, \
             patch("requests.get", return_value=reply(b"abcdefghijkl")) as get:
            out = dl.download_file([src], self.dest)
        self.assertEqual(out.read_bytes(), b"abcdefghijkl")
        head.assert_not_called()
        get.assert_called_once()
        self.assertNotIn("Range", get.call_args.kwargs["headers"])

        # 2) _head_total Range: 0-0 probe receiving HTTP 200 marks range_supported=False and skips multi-part GETs.
        dest2 = Path(self.temp.name) / "model2.bin"
        head_no_len = reply(b"", 200, {"content-type": "application/octet-stream"})
        probe_200 = reply(b"abcdefghijkl", 200, {"content-length": "12"})
        full_200 = reply(b"abcdefghijkl", 200, {"content-length": "12"})
        with patch.object(dl, "_PART_MIN", 6), \
             patch("requests.head", return_value=head_no_len), \
             patch("requests.get", side_effect=[probe_200, full_200]) as get2:
            out2 = dl.download_file(["https://norng2.invalid/f.bin"], dest2)
        self.assertEqual(out2.read_bytes(), b"abcdefghijkl")
        self.assertEqual(get2.call_count, 2)
        self.assertEqual(get2.call_args_list[0].kwargs["headers"].get("Range"), "bytes=0-0")
        self.assertNotIn("Range", get2.call_args_list[1].kwargs["headers"])

    def test_header_normalization_for_encoding_range_and_authorization(self):
        hf_src = DownloadSource("https://huggingface.co/org/repo/resolve/main/f", "huggingface")
        with patch("huggingface_hub.get_token", return_value="hf-secret"):
            hdrs = dl._headers_for_source(hf_src, {"authorization": "Bearer custom"}, authenticate=True)
        self.assertEqual(hdrs["authorization"], "Bearer custom")
        self.assertNotIn("Authorization", hdrs)

        cases = [
            (200, {"content-length": "6", "content-encoding": ""}, 6),
            (200, {"content-length": "6", "content-encoding": "IDENTITY"}, 6),
            (200, {"content-length": "6", "content-encoding": "gzip"}, 0),
            (206, {"content-range": "items 0-0/12"}, 0),
            (206, {"content-range": "bytes 0-0/12", "content-encoding": ""}, 12),
        ]
        for status, headers, expected in cases:
            with self.subTest(status=status, headers=headers):
                self.assertEqual(dl._extract_response_total(reply(b"abcdef", status, headers)), expected)
        self.assertEqual(dl._range_response(reply(b"abc", 206, {"content-range": "bytes 0-2/6", "content-encoding": ""}), 0, 2), 6)

    def test_last_source_429_retry_integrity_error_cleans_staging(self):
        bad_resp = reply(b"BADDAT", 200, {"content-length": "6"})
        good_sha = hashlib.sha256(b"abcdef").hexdigest()

        with patch.object(dl.time, "sleep") as sleep_mock, \
             patch("requests.head", return_value=reply(b"", 429, {})), \
             patch("requests.get", return_value=bad_resp):
            with self.assertRaises(dl.IntegrityError):
                dl.download_file(
                    ["https://only.invalid/f.bin"], self.dest,
                    expected_size=6, expected_sha256=good_sha,
                )

        sleep_mock.assert_called_once_with(dl._RATE_LIMIT_BACKOFF_S)
        self.assertFalse(self.partial.exists())
        self.assertFalse(self.meta.exists())

    def test_multipart_completed_parts_not_aborted_by_late_reporter_stall(self):
        # Part 1 waits until reporter triggers stall (stop.set()), then completes cleanly anyway.
        def _part(_url, part_file, _rs, _re, idx, _part_size, part_bytes, stop, _total, _headers, **_kw):
            data = b"abcdef" if idx == 0 else b"ghijkl"
            if idx == 1:
                self.assertTrue(stop.wait(timeout=2.0))
            part_file.write_bytes(data)
            part_bytes[idx] = len(data)

        with patch.object(dl, "_PART_MIN", 6), \
             patch.object(dl, "_REPORT_INTERVAL", 0.001), \
             patch.object(dl, "_below_speed_window", return_value=True), \
             patch.object(dl, "_head_total", return_value=(12, True)) as head, \
             patch.object(dl, "_download_part", side_effect=_part):
            out = dl.download_file(
                ["https://slow-finish.invalid/f.bin", "https://backup.invalid/f.bin"],
                self.dest,
            )

        self.assertEqual(out.read_bytes(), b"abcdefghijkl")
        head.assert_called_once()

    def test_single_stream_meta_guard_clears_mismatch_and_rejects_conflicting_206(self):
        # 1) Source 1 writes 3 bytes of a 6-byte file and drops; Source 2 serves an 8-byte file ->
        #    mismatched .meta forces cleanup and fresh GET without Range.
        seen_ranges: list[tuple[str, str | None]] = []

        def fake_head(url, **kwargs):
            size = 6 if "src1.invalid" in url else 8
            return reply(b"", 200, {"content-length": str(size)})

        def fake_get(url, *, headers, **kwargs):
            seen_ranges.append((url, headers.get("Range")))
            if "src1.invalid" in url:
                def _drop():
                    yield b"OLD"
                    raise ConnectionError("src1 dropped")
                return reply(_drop(), 200, {"content-length": "6"})
            return reply(b"NEW_FILE", 200, {"content-length": "8"})

        with patch("requests.head", side_effect=fake_head), patch("requests.get", side_effect=fake_get):
            out = dl.download_file(["https://src1.invalid/f.bin", "https://src2.invalid/f.bin"], self.dest)

        self.assertEqual(out.read_bytes(), b"NEW_FILE")
        self.assertEqual(seen_ranges, [("https://src1.invalid/f.bin", None), ("https://src2.invalid/f.bin", None)])

        # 2) Stale .partial with multipart .meta layout is cleared before GET.
        self.partial.write_bytes(b"OLD")
        self.meta.write_text("12:2", encoding="ascii")
        with patch.object(dl, "_head_total", return_value=(8, None)), \
             patch("requests.get", return_value=reply(b"CLEAN_8B", 200, {"content-length": "8"})) as get:
            out = dl.download_file(["https://clean.invalid/f.bin"], self.dest)
        self.assertEqual(out.read_bytes(), b"CLEAN_8B")
        self.assertNotIn("Range", get.call_args.kwargs["headers"])

        # 3) total == 0 beforehand, existing single:6 .meta, 206 returns stream_total=8 -> IntegrityError.
        self.dest.write_bytes(b"original")
        self.partial.write_bytes(b"OLD")
        self.meta.write_text("single:6", encoding="ascii")
        conflict_206 = reply(b"_FILE", 206, {"content-range": "bytes 3-7/8"})
        with patch.object(dl, "_head_total", return_value=(0, None)), \
             patch("requests.get", return_value=conflict_206):
            with self.assertRaises(dl.IntegrityError):
                dl.download_file(["https://conflict.invalid/f.bin"], self.dest)
        self.assertEqual(self.dest.read_bytes(), b"original")
        self.assertFalse(self.partial.exists())
        self.assertFalse(self.meta.exists())

    def test_range_unsupported_persists_across_last_source_429_retry(self):
        seen_ranges: list[str | None] = []
        single_calls = 0

        def fake_get(url, *, headers, **kwargs):
            nonlocal single_calls
            rng = headers.get("Range")
            seen_ranges.append(rng)
            if rng is not None:
                # Server ignores Range and replies 200 -> triggers _RangeUnsupported.
                return reply(b"abcdefghijkl", 200, {"content-length": "12"})
            single_calls += 1
            if single_calls == 1:
                return reply(b"", 429, {})
            return reply(b"abcdefghijkl", 200, {"content-length": "12"})

        with patch.object(dl, "_PART_MIN", 6), \
             patch.object(dl.time, "sleep") as sleep_mock, \
             patch("requests.head", return_value=reply(b"", 200, {"content-length": "12"})) as head, \
             patch("requests.get", side_effect=fake_get):
            out = dl.download_file(["https://only.invalid/f.bin"], self.dest)

        self.assertEqual(out.read_bytes(), b"abcdefghijkl")
        head.assert_called_once()
        sleep_mock.assert_called_once_with(dl._RATE_LIMIT_BACKOFF_S)
        # After the first single-stream 429, the retry must go straight to single-stream (no more Range GETs).
        first_none = seen_ranges.index(None)
        self.assertEqual(seen_ranges[first_none:], [None, None])

    def test_model_catalog_and_tagger_registry_modelscope_mapping(self):
        from backend.tagger import registry
        from tools import download_models

        ms_enabled = [spec for spec in download_models.MODEL_FILES if spec.resolved_ms_repo]
        self.assertGreater(len(ms_enabled), 0)
        self.assertEqual(
            len({(spec.group, spec.local_name) for spec in download_models.MODEL_FILES}),
            len(download_models.MODEL_FILES),
        )
        self.assertTrue(all(spec.local_name for spec in download_models.MODEL_FILES))
        self.assertTrue(all(spec.ms_revision == "master" for spec in ms_enabled))
        self.assertTrue(all(spec.size_bytes and spec.size_bytes > 0 for spec in download_models.MODEL_FILES))

        items = download_models.list_local_model_files(Path(self.temp.name))
        self.assertEqual(len(items), len(download_models.MODEL_FILES))
        self.assertTrue(all("filename" in item and "download_size_bytes" in item for item in items))

        specs = list(registry.MODEL_SPEC_BY_ID.values())
        self.assertTrue(any(spec.ms_repo for spec in specs))
        for spec in specs:
            self.assertTrue(spec.files)
            for mapping in (spec.file_sha256, spec.file_sizes):
                if mapping or spec.ms_repo:
                    self.assertEqual(set(mapping.keys()), set(spec.files))
            if spec.ms_repo:
                self.assertIn("/", spec.ms_repo)

    def test_multipart_direct_assembly_reports_progress_verifies_sha_and_cleans_up(self):
        payload = b"abcdefghijkl"
        good_sha = hashlib.sha256(payload).hexdigest()
        snapshots: list[dict] = []
        logs: list[str] = []

        class _Tracked(dict):
            def update(self, *a, **kw):
                super().update(*a, **kw)
                snapshots.append(dict(self))

        def fake_get(_url, *, headers, **_kw):
            rng = headers.get("Range")
            if rng == "bytes=0-5":
                return reply(b"abcdef", 206, {"content-range": "bytes 0-5/12"})
            return reply(b"ghijkl", 206, {"content-range": "bytes 6-11/12"})

        progress = _Tracked()
        with patch.object(dl, "_PART_MIN", 6), patch.object(dl, "_COPY_BUF", 4), \
             patch.object(dl, "_REPORT_INTERVAL", 0.0), patch.object(dl, "_head_total", return_value=(12, True)), \
             patch("requests.get", side_effect=fake_get):
            out = dl.download_file(
                ["https://direct.invalid/f.bin"], self.dest, progress=progress,
                on_log=logs.append, expected_size=12, expected_sha256=good_sha,
            )

        self.assertEqual(out.read_bytes(), payload)
        self.assertFalse(self.partial.exists())
        self.assertEqual(list(self.dest.parent.glob(".*.tmp")), [])
        assembling = [s for s in snapshots if s.get("phase") == "assembling"]
        self.assertTrue(assembling and all(s["downloaded"] == 12 and s["total"] == 12 for s in assembling))
        self.assertIn(12, [s["assembled"] for s in assembling])
        self.assertTrue(any("assembling" in line for line in logs))
        self.assertEqual(progress["phase"], "file_done")

        # SHA-256 mismatch cleans up target .tmp and staging parts without replacing dest.
        with patch.object(dl, "_PART_MIN", 6), patch.object(dl, "_head_total", return_value=(12, True)), \
             patch("requests.get", side_effect=fake_get):
            with self.assertRaises(dl.IntegrityError):
                dl.download_file(["https://direct.invalid/f.bin"], self.dest, expected_size=12, expected_sha256="0" * 64)
        self.assertEqual(self.dest.read_bytes(), payload)
        self.assertEqual(list(self.dest.parent.glob(".*.tmp")), [])
        self.assertFalse(Path(f"{dl._staging_prefix(self.dest)}.part0").exists())

    def test_single_stream_exdev_promotion_reports_assembling_progress(self):
        snapshots: list[dict] = []
        logs: list[str] = []

        class _Tracked(dict):
            def update(self, *a, **kw):
                super().update(*a, **kw)
                snapshots.append(dict(self))

        real_replace = os.replace
        calls = {"n": 0}

        def fake_replace(src, dst):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError(errno.EXDEV, "Cross-device link")
            return real_replace(src, dst)

        self.assertEqual(dl._staging_prefix(self.dest).parent, Path(self.temp.name) / "cache" / "downloads")
        progress = _Tracked()
        with patch.object(dl, "_COPY_BUF", 3), patch.object(dl, "_REPORT_INTERVAL", 0.0), \
             patch.object(dl, "_head_total", return_value=(6, None)), \
             patch.object(dl.os, "replace", side_effect=fake_replace), \
             patch("requests.get", return_value=reply(b"abcdef")):
            out = dl.download_file(["https://xdev.invalid/f.bin"], self.dest, progress=progress, on_log=logs.append)

        self.assertEqual(out.read_bytes(), b"abcdef")
        assembling = [s for s in snapshots if s.get("phase") == "assembling"]
        self.assertEqual([s.get("assembled") for s in assembling], [0, 3, 6])
        self.assertTrue(any("assembling" in line for line in logs))
        self.assertEqual(progress["phase"], "file_done")

    def test_iter_chunks_read1_stops_promptly_on_stall_and_preserves_parts_for_resume(self):
        import http.client
        from urllib3.response import HTTPResponse

        # 1) _iter_chunks yields small packets immediately via urllib3 read1() without waiting to fill _CHUNK.
        class _PacketSock:
            def __init__(self, frames):
                self._frames = iter(frames)

            def makefile(self, _mode):
                frames = self._frames

                class _Raw(io.RawIOBase):
                    def readable(self):
                        return True

                    def readinto(self, buf):
                        data = next(frames, b"")
                        buf[: len(data)] = data
                        return len(data)

                return io.BufferedReader(_Raw(), buffer_size=64)

        for hdr, body, expected in (
            (b"Content-Length: 6\r\n", [b"ab", b"cd", b"ef"], [b"ab", b"cd", b"ef"]),
            (b"Transfer-Encoding: chunked\r\n", [b"2\r\nab\r\n", b"4\r\ncdef\r\n0\r\n\r\n"], [b"ab", b"cdef"]),
        ):
            with self.subTest(chunked=b"chunked" in hdr):
                hc = http.client.HTTPResponse(_PacketSock([b"HTTP/1.1 200 OK\r\n" + hdr + b"\r\n", *body]))
                hc.begin()
                ur = HTTPResponse(body=hc, headers=list(hc.headers.items()), status=200, preload_content=False, original_response=hc)
                self.assertEqual(list(dl._iter_chunks(MagicMock(raw=ur))), expected)

        # 2) Multipart stall sets phase="retrying", aborts trickling part without IntegrityError, and resumes on next source.
        part0_done = threading.Event()
        stall_ready = threading.Event()
        seen_ranges: list[tuple[str, str]] = []
        phases: list[str] = []

        class _Tracked(dict):
            def update(self, *a, **kw):
                super().update(*a, **kw)
                if "phase" in self:
                    phases.append(self["phase"])

            def __setitem__(self, k, v):
                super().__setitem__(k, v)
                if k == "phase":
                    phases.append(v)

        def fake_get(url, *, headers, **_kw):
            rng = headers.get("Range", "")
            seen_ranges.append((url, rng))
            if "trickle.invalid" in url:
                if rng == "bytes=0-5":
                    resp = reply(b"abcdef", 206, {"content-range": "bytes 0-5/12"})
                    resp.__exit__.side_effect = lambda *a: part0_done.set()
                    return resp

                def _trickle(**_kw):
                    part0_done.wait(timeout=2.0)
                    yield b"g"
                    stall_ready.set()
                    for b in (b"h", b"i", b"j", b"k", b"l"):
                        dl.time.sleep(0.02)
                        yield b

                resp = reply(b"", 206, {"content-range": "bytes 6-11/12"})
                resp.iter_content.side_effect = _trickle
                return resp
            start = int(rng.removeprefix("bytes=").split("-")[0])
            return reply(b"abcdefghijkl"[start:12], 206, {"content-range": f"bytes {start}-11/12"})

        with patch.object(dl, "_PART_MIN", 6), patch.object(dl, "_REPORT_INTERVAL", 0.005), \
             patch.object(dl, "_below_speed_window", side_effect=lambda *a: stall_ready.is_set()), \
             patch.object(dl, "_head_total", return_value=(12, True)), \
             patch("requests.get", side_effect=fake_get):
            out = dl.download_file(
                ["https://trickle.invalid/f.bin", "https://fast.invalid/f.bin"],
                self.dest, progress=_Tracked(),
            )

        self.assertEqual(out.read_bytes(), b"abcdefghijkl")
        self.assertIn("retrying", phases)
        fast_ranges = [rng for u, rng in seen_ranges if "fast.invalid" in u]
        self.assertEqual(len(fast_ranges), 1)
        self.assertGreaterEqual(int(fast_ranges[0][6:].split("-")[0]), 7)

    def test_download_model_files_preserves_error_phase_when_all_fail(self):
        from tools import download_models

        progress: dict = {}
        with patch.object(download_models, "download_hub_file", side_effect=OSError("network down")):
            paths = download_models.download_model_files(Path(self.temp.name), progress=progress, files=[download_models.MODEL_FILES[0]])
        self.assertEqual(paths, [Path(".")])
        self.assertEqual(progress["phase"], "error")

    def test_model_catalog_uses_component_subfolders(self):
        import asyncio
        from backend.server.routes import environment as env_routes
        from tools import download_models

        expected_subdirs = {
            "model": "diffusion_models",
            "encoder": "text_encoders",
            "vae": "vae",
            "lora": "loras",
        }
        for spec in download_models.MODEL_FILES:
            self.assertEqual(spec.subdir, expected_subdirs[spec.component_type])
            self.assertEqual(spec.rel_path, f"{expected_subdirs[spec.component_type]}/{spec.local_name}")

        models_dir = Path(self.temp.name) / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        anima_dit = download_models.select_model_files(group="Anima", file=r"diffusion_models\anima-base-v1.0.safetensors")[0]
        krea_lora = download_models.select_model_files(group="Krea 2", file=download_models.KREA2_TURBO_LORA_FILENAME)[0]

        # Download writes into component subfolders under dest_dir.
        recorded_dests: list[Path] = []

        def fake_hub(_repo_id, _hf_path, dest: Path, **_kw):
            recorded_dests.append(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"ok")
            return dest

        with patch.object(download_models, "download_hub_file", side_effect=fake_hub):
            paths = download_models.download_model_files(models_dir, progress={}, files=[anima_dit, krea_lora])
        self.assertEqual(
            recorded_dests,
            [
                models_dir / "diffusion_models" / anima_dit.local_name,
                models_dir / "loras" / krea_lora.local_name,
            ],
        )
        self.assertEqual(paths, recorded_dests)

        # Subfolder creation OSError is captured as a file error instead of raising out.
        blocked_dir = Path(self.temp.name) / "blocked_models"
        blocked_dir.mkdir(parents=True, exist_ok=True)
        (blocked_dir / "diffusion_models").write_bytes(b"not-a-dir")
        mkdir_err_progress: dict = {}
        err_paths = download_models.download_model_files(blocked_dir, progress=mkdir_err_progress, files=[anima_dit])
        self.assertEqual(err_paths, [Path(".")])
        self.assertEqual(mkdir_err_progress["phase"], "error")

        # Only files under the component subfolder are marked downloaded.
        vae_spec = download_models.select_model_files(group="Anima", file="qwen_image_vae.safetensors")[0]
        (models_dir / vae_spec.local_name).write_bytes(b"flat-ignored")

        items = {(item["group"], item["filename"]): item for item in download_models.list_local_model_files(models_dir)}
        self.assertTrue(items[("Anima", anima_dit.local_name)]["exists"])
        self.assertEqual(items[("Anima", anima_dit.local_name)]["rel_path"], "diffusion_models/anima-base-v1.0.safetensors")
        self.assertFalse(items[("Anima", vae_spec.local_name)]["exists"])
        self.assertEqual(items[("Anima", vae_spec.local_name)]["rel_path"], "vae/qwen_image_vae.safetensors")

        te_spec = download_models.select_model_files(group="Anima", file="qwen_3_06b_base.safetensors")[0]
        self.assertFalse(items[("Anima", te_spec.local_name)]["exists"])
        self.assertEqual(items[("Anima", te_spec.local_name)]["rel_path"], "text_encoders/qwen_3_06b_base.safetensors")

        with patch.object(env_routes, "SD_MODELS_DIR", models_dir), patch.object(env_routes, "REPO_ROOT", models_dir.parent):
            payload = asyncio.run(env_routes.anima_model_status())
        by_key = {(item["group"], item["filename"]): item for item in payload["files"]}
        self.assertEqual(by_key[("Anima", anima_dit.local_name)]["dest_path"], "models/diffusion_models/anima-base-v1.0.safetensors")
        self.assertEqual(by_key[("Anima", vae_spec.local_name)]["dest_path"], "models/vae/qwen_image_vae.safetensors")
        self.assertEqual(by_key[("Anima", te_spec.local_name)]["dest_path"], "models/text_encoders/qwen_3_06b_base.safetensors")

    def test_local_storage_error_aborts_without_cross_source_retry_or_cache_invalidation(self):
        # 1) Multipart assembly ENOSPC fails immediately on source 1: no re-copy, no source 2, no cache invalidation.
        sources = [
            DownloadSource("https://modelscope.cn/models/o/r/resolve/master/f.bin", "modelscope"),
            DownloadSource("https://hf-mirror.com/o/r/resolve/main/f.bin", "hf-mirror"),
        ]
        copy_calls = 0

        def fake_get(_url, *, headers, **_kw):
            rng = headers.get("Range")
            if rng == "bytes=0-5":
                return reply(b"abcdef", 206, {"content-range": "bytes 0-5/12"})
            return reply(b"ghijkl", 206, {"content-range": "bytes 6-11/12"})

        def full_disk_replace(_src, _dst):
            nonlocal copy_calls
            copy_calls += 1
            raise OSError(errno.ENOSPC, "No space left on device")

        with patch.object(dl, "_PART_MIN", 6), \
             patch.object(dl, "_head_total", return_value=(12, True)) as head, \
             patch.object(dl, "invalidate_hf_cache") as invalidate, \
             patch.object(dl.os, "replace", side_effect=full_disk_replace), \
             patch("requests.get", side_effect=fake_get) as get:
            with self.assertRaises(dl.LocalStorageError) as ctx:
                dl.download_file(sources, self.dest)
        self.assertEqual(ctx.exception.errno, errno.ENOSPC)
        self.assertEqual(copy_calls, 1)
        head.assert_called_once()
        self.assertEqual(get.call_count, 2)
        invalidate.assert_not_called()

        # 2) Single-stream non-EXDEV replace failure aborts immediately without wiping .partial or re-downloading.
        dest2 = Path(self.temp.name) / "single.bin"
        partial2 = Path(f"{dl._staging_prefix(dest2)}.partial")
        with patch.object(dl, "_head_total", return_value=(6, None)) as head2, \
             patch.object(dl, "invalidate_hf_cache") as invalidate2, \
             patch.object(dl.os, "replace", side_effect=PermissionError(errno.EACCES, "File locked")), \
             patch("requests.get", return_value=reply(b"abcdef")) as get2:
            with self.assertRaises(dl.LocalStorageError) as ctx2:
                dl.download_file(sources, dest2)
        self.assertEqual(ctx2.exception.errno, errno.EACCES)
        head2.assert_called_once()
        get2.assert_called_once()
        invalidate2.assert_not_called()
        self.assertTrue(partial2.exists())

    def test_copy_to_staged_unlink_failure_never_masks_root_error_and_post_commit_unlink_is_safe(self):
        part = Path(self.temp.name) / "src.part0"
        part.write_bytes(b"abcdef")
        real_unlink = Path.unlink

        def fail_tmp_unlink(path_self, *args, **kwargs):
            if path_self.suffix == ".tmp":
                raise PermissionError(errno.EACCES, "locked tmp")
            return real_unlink(path_self, *args, **kwargs)

        # Unlink failure must not mask ENOSPC (LocalStorageError) or IntegrityError.
        with patch.object(dl.os, "replace", side_effect=OSError(errno.ENOSPC, "No space left")), \
             patch.object(Path, "unlink", autospec=True, side_effect=fail_tmp_unlink):
            with self.assertRaises(dl.LocalStorageError) as ctx:
                dl._copy_to_staged([part], self.dest, total=6)
        self.assertEqual(ctx.exception.errno, errno.ENOSPC)

        with patch.object(Path, "unlink", autospec=True, side_effect=fail_tmp_unlink):
            with self.assertRaises(dl.IntegrityError):
                dl._copy_to_staged([part], self.dest, total=6, expected_sha256="0" * 64)

        # Post-commit staging part unlink failure must not fail an already-committed download.
        dest_ok = Path(self.temp.name) / "committed.bin"

        def fail_part_unlink(path_self, *args, **kwargs):
            if ".part" in path_self.name or path_self.suffix == ".meta":
                raise PermissionError(errno.EACCES, "antivirus lock")
            return real_unlink(path_self, *args, **kwargs)

        def fake_get(_url, *, headers, **_kw):
            rng = headers.get("Range")
            if rng == "bytes=0-5":
                return reply(b"abcdef", 206, {"content-range": "bytes 0-5/12"})
            return reply(b"ghijkl", 206, {"content-range": "bytes 6-11/12"})

        with patch.object(dl, "_PART_MIN", 6), \
             patch.object(dl, "_head_total", return_value=(12, True)), \
             patch.object(Path, "unlink", autospec=True, side_effect=fail_part_unlink), \
             patch("requests.get", side_effect=fake_get):
            out = dl.download_file(["https://s1.invalid/f.bin", "https://s2.invalid/f.bin"], dest_ok)
        self.assertEqual(out.read_bytes(), b"abcdefghijkl")

    def test_buffered_close_enospc_and_multipart_local_error_priority(self):
        # 1) BufferedWriter flush/close ENOSPC is caught as LocalStorageError without switching sources.
        class _FailOnCloseFile:
            def __init__(self):
                self.buf = bytearray()

            def write(self, data):
                self.buf.extend(data)
                return len(data)

            def close(self):
                raise OSError(errno.ENOSPC, "No space left on close")

        real_open = open

        def open_fail_close(path, mode="r", *args, **kwargs):
            if str(path).endswith(".partial") and ("w" in mode or "a" in mode):
                return _FailOnCloseFile()
            return real_open(path, mode, *args, **kwargs)

        with patch.object(dl, "_head_total", return_value=(6, None)), \
             patch.object(dl, "invalidate_hf_cache") as invalidate, \
             patch("builtins.open", side_effect=open_fail_close), \
             patch("requests.get", return_value=reply(b"abcdef")) as get:
            with self.assertRaises(dl.LocalStorageError) as ctx:
                dl.download_file(["https://s1.invalid/f.bin", "https://s2.invalid/f.bin"], self.dest)
        self.assertEqual(ctx.exception.errno, errno.ENOSPC)
        get.assert_called_once()
        invalidate.assert_not_called()

        # 2) In multipart race, LocalStorageError beats ConnectionError and skips fallback sources.
        barrier = threading.Barrier(2, timeout=2.0)

        def _race_part(_url, _pf, _rs, _re, idx, _ps, _pb, stop, _tot, _hdrs):
            barrier.wait()
            if idx == 0:
                raise ConnectionError("part 0 dropped")
            stop.wait(timeout=2.0)
            raise dl.LocalStorageError(errno.ENOSPC, "disk full")

        with patch.object(dl, "_PART_MIN", 6), \
             patch.object(dl, "_head_total", return_value=(12, True)) as head, \
             patch.object(dl, "invalidate_hf_cache") as invalidate2, \
             patch.object(dl, "_download_part", side_effect=_race_part):
            with self.assertRaises(dl.LocalStorageError) as ctx2:
                dl.download_file(["https://s1.invalid/f.bin", "https://s2.invalid/f.bin"], self.dest)
        self.assertEqual(ctx2.exception.errno, errno.ENOSPC)
        head.assert_called_once()
        invalidate2.assert_not_called()

    def test_invalid_multipart_download_does_not_replace_existing_file(self):
        self.dest.write_bytes(b"previous valid data")
        def part(_u, path, _s, _e, idx, size, progress, *_rest):
            path.write_bytes(b"too long")
            progress[idx] = size
        with patch.object(dl, "_PART_MIN", 1), patch.object(dl, "_head_total", return_value=(2, None)), \
             patch.object(dl, "_download_part", side_effect=part):
            with self.assertRaises(dl.IntegrityError):
                dl.download_file(["https://example.invalid/meta.csv"], self.dest)
        self.assertEqual(self.dest.read_bytes(), b"previous valid data")


if __name__ == "__main__":
    unittest.main()
