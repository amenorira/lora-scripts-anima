import io
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

import backend.monitor.log_index as log_index_mod
from backend.monitor.log_files import find_train_log_path, read_log_slice
from backend.monitor.log_index import LogIndex, indexed_slice
from backend.monitor.log_parser import clean_bytes, record_frames


_TRICKY_LINES = [
    b"",
    b"\n",
    b"\r\n",
    b"\r",
    b"\r\r",
    b"\r\r\n",
    b"plain line\n",
    b"crlf line\r\n",
    b"no trailing newline",
    b"overwrite1\roverwrite2\n",
    b"a\rb\rc\r\n",
    b"steps: 10%|###| 1/10 [00:01<00:09]\n",
    b"steps: 10%|###| 1/10 [00:01<00:09]\rsteps: 20%|###| 2/10 [00:02<00:08]\n",
    b"prefix\rsteps: 10%|###| 1/10 [00:01<00:09]\rnoise\rsteps: 20%|###| 2/10 [00:02<00:08]\rtail\r\n",
    b"steps: 10%|###| 1/10 [00:01<00:09]\r\r\n",
    b"steps: 10%|###| 1/10 [00:01<00:09]\r",
    b"\x1b[32msteps: 10%|###| 1/10 [00:01<00:09]\x1b[0m\r\x1b[31mdone\x1b[0m\n",
    b"ste\x1b[0mps: 10%|###| 1/10 [00:01<00:09]\rnext\n",
    b"steps: 10%|\xff\xfe| 1/10 [00:01<00:09]\r\x80\x81bad\n",
    b"steps: 10%|\xe2\x96\x88\xe2\x96\x88| 1/10 [00:01<00:09]\r\xe4\xb8\xad\xe6\x96\x87\n",
    b"   STEPS:   100%|####| 10/10 [00:10<00:00]\rfoo\r\n",
]


def _reference_index(payload: bytes) -> tuple[list[int], list[str]]:
    offsets: list[int] = []
    stream = io.BytesIO(payload)
    while True:
        pos = stream.tell()
        raw = stream.readline()
        if not raw:
            break
        for rel, _ in record_frames(raw):
            offsets.append(pos + rel)
    size = len(payload)
    lines = [
        clean_bytes(payload[offsets[i] : (offsets[i + 1] if i + 1 < len(offsets) else size)].rstrip(b"\r\n"))
        for i in range(len(offsets))
    ]
    return offsets, lines


class LogIndexFastPathTests(unittest.TestCase):
    def test_indexed_slice_matches_record_frames_across_initial_append_and_truncate(self):
        initial = b"".join(line if line.endswith(b"\n") else line + b"\n" for line in _TRICKY_LINES if line)
        initial += b"steps: 10%|#| 1/10 [00:01<00:09]\ropen"
        appended = b" frame\rsteps: 20%|##| 2/10 [00:02<00:08]\rfinal\r\nplain\n"
        truncated = b"fresh\r\nsteps: 50%|#####| 5/10 [00:05<00:05]\rdone\n"

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.log"
            index = LogIndex()

            path.write_bytes(initial)
            ref_offsets, ref_lines = _reference_index(initial)
            result = indexed_slice(path, 0, len(ref_lines) + 10, "", False, index=index)
            self.assertEqual(list(index.offsets), ref_offsets)
            self.assertEqual(result["lines"], ref_lines)
            first_gen = result["generation"]

            with path.open("ab") as handle:
                handle.write(appended)
            full_payload = initial + appended
            ref_offsets, ref_lines = _reference_index(full_payload)
            result = indexed_slice(path, 0, len(ref_lines) + 10, "", False, index=index)
            self.assertEqual(list(index.offsets), ref_offsets)
            self.assertEqual(result["lines"], ref_lines)
            self.assertEqual(result["generation"], first_gen)

            path.write_bytes(truncated)
            ref_offsets, ref_lines = _reference_index(truncated)
            result = indexed_slice(path, 0, len(ref_lines) + 10, "", False, index=index)
            self.assertEqual(list(index.offsets), ref_offsets)
            self.assertEqual(result["lines"], ref_lines)
            self.assertGreater(result["generation"], first_gen)

    def test_severity_index_tracks_warnings_errors_and_incremental_traceback_append(self):
        part1 = (
            "2026-12-12 10:00:00 INFO     starting training train.py:10\n"
            "2026-12-12 10:00:01 WARNING  low cache hit dataset.py:42\n"
            "2026-12-12 10:00:02 WARNING  low cache hit dataset.py:42\n"
            "2026-12-12 10:00:03 WARNING  grad norm clipped optim.py:88\n"
            "Traceback (most recent call last):\n"
            "  File \"train.py\", line 100, in main\n"
            "    loss.backward()\n"
        ).encode("utf-8")
        part2 = (
            "  File \"torch.py\", line 200, in backward\n"
            "    _engine_run()\n"
            "RuntimeError: CUDA out of memory\n"
            "2026-12-12 10:00:05 INFO     cleanup done train.py:120\n"
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train_tb.log"
            index = LogIndex()

            path.write_bytes(part1)
            res1 = indexed_slice(path, 0, 50, "", False, index=index)
            self.assertEqual(res1["warn_count"], 2)
            self.assertEqual(res1["warn_lines"], 3)
            self.assertEqual(res1["error_count"], 1)
            self.assertEqual(res1["error_lines"], 3)
            self.assertEqual(res1["error_line"], 5)
            self.assertIn("Traceback", res1["error_headline"])

            with path.open("ab") as handle:
                handle.write(part2)
            res2 = indexed_slice(path, 0, 50, "", False, index=index)
            self.assertEqual(res2["warn_count"], 2)
            self.assertEqual(res2["warn_lines"], 3)
            self.assertEqual(res2["error_count"], 1)
            self.assertEqual(res2["error_lines"], 6)
            self.assertEqual(res2["error_line"], 5)
            self.assertEqual(res2["error_headline"], "RuntimeError: CUDA out of memory")

            warn_slice = indexed_slice(path, 0, 50, "", False, index=index, level="warn")
            self.assertEqual(warn_slice["line_numbers"], [2, 3, 4])
            self.assertEqual(warn_slice["filtered_total"], 3)

            err_slice = indexed_slice(path, 0, 50, "", False, index=index, level="error")
            self.assertEqual(err_slice["line_numbers"], [5, 6, 7, 8, 9, 10])
            self.assertEqual(err_slice["filtered_total"], 6)

            # Truncation resets severity counts and error metadata cleanly.
            path.write_bytes(b"2026-12-12 10:01:00 INFO     fresh run train.py:1\n")
            res3 = indexed_slice(path, 0, 50, "", False, index=index)
            self.assertEqual(res3["warn_count"], 0)
            self.assertEqual(res3["error_count"], 0)
            self.assertIsNone(res3["error_line"])
            self.assertEqual(res3["error_headline"], "")

    def test_only_matches_and_single_request_match_idx_navigation(self):
        rows = []
        for i in range(60):
            if i in (5, 25, 50):
                rows.append(f"2026-12-12 10:00:{i:02d} WARNING  needle_hit_{i} mod.py:{i}\n")
            elif i == 30:
                rows.append(f"2026-12-12 10:00:{i:02d} INFO     needle_hit_{i} mod.py:{i}\n")
            else:
                rows.append(f"2026-12-12 10:00:{i:02d} INFO     step {i} ok mod.py:{i}\n")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train_search.log"
            path.write_text("".join(rows), encoding="utf-8")
            index = LogIndex()

            # Single-request match_idx centers around the 4th match (row 50).
            jump = indexed_slice(path, 0, 10, "needle_hit", False, index=index, match_idx=3)
            self.assertEqual(jump["match_indices"], [5, 25, 30, 50])
            self.assertLessEqual(jump["offset"], 50)
            self.assertGreater(jump["offset"] + len(jump["lines"]), 50)

            # only_matches returns compact sparse matching lines with 1-based line_numbers.
            only = indexed_slice(path, 0, 10, "needle_hit", False, index=index, only_matches=True)
            self.assertEqual(only["filtered_total"], 4)
            self.assertEqual(only["line_numbers"], [6, 26, 31, 51])

            # Sparse level="warn" + match_idx resolves pool position accurately.
            warn_jump = indexed_slice(
                path, 0, 2, "needle_hit", False, index=index, level="warn", match_idx=2
            )
            self.assertEqual(warn_jump["match_indices"], [5, 25, 50])
            self.assertIn(51, warn_jump["line_numbers"])

    def test_empty_log_file_is_found_with_allow_empty_and_returns_empty_slice(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            log_path = run_dir / "train_abc12345.log"
            log_path.write_bytes(b"")

            self.assertIsNone(find_train_log_path("abc12345", run_dir, allow_empty=False))
            self.assertEqual(find_train_log_path("abc12345", run_dir, allow_empty=True), log_path)

            res = read_log_slice(log_path, offset=0, limit=100, query="", tail=True)
            self.assertEqual(res["total"], 0)
            self.assertEqual(res["lines"], [])
            self.assertEqual(res["file_name"], "train_abc12345.log")
            self.assertEqual(res["file_size"], 0)

    def test_search_runs_outside_index_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train_lock.log"
            path.write_text("alpha\nbeta needle\ngamma\n", encoding="utf-8")
            index = LogIndex()

            entered_scan = threading.Event()
            release_scan = threading.Event()
            real_scan = log_index_mod._scan_search_all

            def slow_scan(*args, **kwargs):
                entered_scan.set()
                release_scan.wait(timeout=5)
                return real_scan(*args, **kwargs)

            result_holder = {}

            def run_search():
                result_holder["res"] = indexed_slice(path, 0, 10, "needle", False, index=index)

            with mock.patch.object(log_index_mod, "_scan_search_all", side_effect=slow_scan):
                worker = threading.Thread(target=run_search)
                worker.start()
                self.assertTrue(entered_scan.wait(timeout=5))
                # Another thread must be able to acquire index.lock immediately without blocking.
                acquired = index.lock.acquire(blocking=False)
                if acquired:
                    index.lock.release()
                release_scan.set()
                worker.join(timeout=5)

            self.assertTrue(acquired, "Full-file search must not hold index.lock during disk scan")
            self.assertEqual(result_holder["res"]["match_indices"], [1])

    def test_incremental_warning_dedup_across_repeated_aab_and_lycoris_lines(self):
        cases = (
            (
                "identical_then_repeat_after_info",
                (
                    b"2026-12-12 10:00:01 WARNING  same warning dataset.py:42\n"
                    b"2026-12-12 10:00:02 WARNING  same warning dataset.py:42\n"
                    b"2026-12-12 10:00:03 WARNING  same warning dataset.py:42\n"
                ),
                (1, 3),
                b"2026-12-12 10:00:05 WARNING  same warning dataset.py:42\n",
                (2, 4),
            ),
            (
                "aab_followed_by_info",
                (
                    b"2026-12-12 10:00:01 WARNING  warn alpha dataset.py:1\n"
                    b"2026-12-12 10:00:02 WARNING  warn alpha dataset.py:1\n"
                    b"2026-12-12 10:00:03 WARNING  warn beta dataset.py:2\n"
                ),
                (2, 3),
                None,
                None,
            ),
            (
                "lycoris_warning_dedup",
                (
                    b"2026-11-01 21:38:15|[LyCORIS]-WARNING: Text Encoder: No modules matched\n"
                    b"2026-11-01 21:38:16|[LyCORIS]-WARNING: Text Encoder: No modules matched\n"
                    b"2026-11-01 21:38:17|[LyCORIS]-WARNING: UNet: No modules matched\n"
                ),
                (2, 3),
                None,
                None,
            ),
        )
        for name, initial, expected_count_lines, trailing_warn, expected_after_repeat in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / f"train_{name}.log"
                index = LogIndex()
                path.write_bytes(initial)
                res1 = indexed_slice(path, 0, 20, "", False, index=index)
                self.assertEqual((res1["warn_count"], res1["warn_lines"], res1["error_count"]), (*expected_count_lines, 0))

                # Appending INFO forces incremental rescan of trailing rows and must preserve dedup counts.
                with path.open("ab") as handle:
                    handle.write(b"2026-12-12 10:00:04 INFO     step ok train.py:10\n")
                res2 = indexed_slice(path, 0, 20, "", False, index=index)
                self.assertEqual((res2["warn_count"], res2["warn_lines"], res2["error_count"]), (*expected_count_lines, 0))

                if trailing_warn is not None:
                    with path.open("ab") as handle:
                        handle.write(trailing_warn)
                    res3 = indexed_slice(path, 0, 20, "", False, index=index)
                    self.assertEqual((res3["warn_count"], res3["warn_lines"]), expected_after_repeat)

    def test_lockfree_search_does_not_poison_cache_when_trailing_line_is_continued(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train_partial_search.log"
            index = LogIndex()
            path.write_bytes(b"2026-12-12 10:00:00 INFO     init\n2026-12-12 10:00:01 INFO     hello")

            entered = threading.Event()
            release = threading.Event()
            real_scan = log_index_mod._scan_search_all

            def slow_scan(*args, **kwargs):
                entered.set()
                release.wait(timeout=5)
                return real_scan(*args, **kwargs)

            holder: dict = {}

            def run_search():
                holder["res"] = indexed_slice(path, 0, 20, "world", False, index=index)

            with mock.patch.object(log_index_mod, "_scan_search_all", side_effect=slow_scan):
                worker = threading.Thread(target=run_search)
                worker.start()
                self.assertTrue(entered.wait(timeout=5))

                # Continue the trailing partial line without adding a new line count, then sync index.
                with path.open("ab") as handle:
                    handle.write(b" world\n")
                indexed_slice(path, 0, 20, "", False, index=index)

                release.set()
                worker.join(timeout=5)

            self.assertEqual(holder["res"]["match_indices"], [])
            # Subsequent search must NOT hit stale cached [] from the pre-continuation snapshot.
            fresh = indexed_slice(path, 0, 20, "world", False, index=index)
            self.assertEqual(fresh["match_indices"], [1])

    def test_sparse_level_search_stops_decoding_after_match_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train_many_warns.log"
            index = LogIndex()
            total_warns = log_index_mod.MAX_SEARCH_MATCHES + 2500
            lines = [f"2026-12-12 10:00:00 WARNING  needle item {i} ds.py:1\n".encode() for i in range(total_warns)]
            path.write_bytes(b"".join(lines))

            decoded_rows = 0
            real_read = log_index_mod._read_sparse_rows

            def counting_read(handle, offsets, file_size, row_indices):
                nonlocal decoded_rows
                decoded_rows += len(row_indices)
                return real_read(handle, offsets, file_size, row_indices)

            with mock.patch.object(log_index_mod, "_read_sparse_rows", side_effect=counting_read):
                res = indexed_slice(path, 0, 20, "needle", False, index=index, level="warn")

            self.assertTrue(res["matches_truncated"])
            self.assertEqual(len(res["match_indices"]), log_index_mod.MAX_SEARCH_MATCHES)
            # Only the batched prefix up to MAX_SEARCH_MATCHES plus the 20-line page slice should be decoded.
            self.assertLess(decoded_rows, log_index_mod.MAX_SEARCH_MATCHES + log_index_mod._SPARSE_SEARCH_BATCH + 100)

    def test_python_glog_and_lycoris_warnings_are_classified_without_false_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train_misc_warns.log"
            index = LogIndex()
            path.write_bytes(
                b"/root/lib/lpw_stable_diffusion.py:64: SyntaxWarning: invalid escape sequence '\\('\n"
                b"    pattern = r'\\('\n"
                b"/root/lib/custom.py:10: UserWarning: deprecated flag\n"
                b"UserWarning:\n"
                b"  W1212 13:20:30.835000 30414 venv/lib/python3.12/site-packages/torch/_inductor/utils.py:1717] [0/0] Not enough SMs\n"
                b"See W1212 13:20:30.835000 in prose should not match\n"
                b"2026-11-01 21:38:15|[LyCORIS]-WARNING: Text Encoder: No modules matched\n"
                b"2026-12-12 10:00:00 INFO     mean ar error: 0.012 train.py:5\n"
            )
            res = indexed_slice(path, 0, 20, "", False, index=index)
            self.assertEqual(res["warn_count"], 5)
            self.assertEqual(res["warn_lines"], 5)
            self.assertEqual(res["error_count"], 0)
            warn_slice = indexed_slice(path, 0, 20, "", False, index=index, level="warn")
            self.assertEqual(warn_slice["line_numbers"], [1, 3, 4, 5, 7])

    def test_standalone_error_variants_and_info_lines_stay_clean(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train_standalone_err.log"
            index = LogIndex()
            path.write_bytes(
                b"2026-12-12 10:00:00 INFO     mean ar error: 0.02 train.py:1\n"
                b"2026-12-12 10:00:01 INFO     RuntimeError: example in info log train.py:2\n"
                b"error: lowercase prose should not match\n"
                b"cuda out of memory\n"
                b"RuntimeError: device-side assert triggered\n"
                b"  KeyError: 'missing'\n"
                b"TypeError: bad operand\n"
                b"AttributeError: 'NoneType' object has no attribute 'x'\n"
                b"process exited with code 1\n"
            )
            res = indexed_slice(path, 0, 20, "", False, index=index)
            self.assertEqual(res["error_count"], 6)
            self.assertEqual(res["error_lines"], 6)
            err_slice = indexed_slice(path, 0, 20, "", False, index=index, level="error")
            self.assertEqual(err_slice["line_numbers"], [4, 5, 6, 7, 8, 9])

    def test_consecutive_distinct_errors_count_separately_and_identical_dedup_across_append(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train_err_dedup.log"
            index = LogIndex()
            path.write_bytes(
                b"2026-12-12 10:00:01 ERROR    first failure mod.py:10\n"
                b"2026-12-12 10:00:02 ERROR    first failure mod.py:10\n"
                b"2026-12-12 10:00:03 ERROR    second failure mod.py:20\n"
            )
            res1 = indexed_slice(path, 0, 20, "", False, index=index)
            self.assertEqual(res1["error_count"], 2)
            self.assertEqual(res1["error_lines"], 3)
            self.assertEqual(res1["error_line"], 3)
            self.assertEqual(res1["error_headline"], "second failure")

            # Appending INFO forces rescan from row 1 (second identical first failure).
            with path.open("ab") as handle:
                handle.write(b"2026-12-12 10:00:04 INFO     recovery attempted mod.py:30\n")
            res2 = indexed_slice(path, 0, 20, "", False, index=index)
            self.assertEqual(res2["error_count"], 2)
            self.assertEqual(res2["error_lines"], 3)
            self.assertEqual(res2["error_line"], 3)
            self.assertEqual(res2["error_headline"], "second failure")

            # Repeating the same error after an INFO line creates a new event.
            with path.open("ab") as handle:
                handle.write(b"2026-12-12 10:00:05 ERROR    second failure mod.py:20\n")
            res3 = indexed_slice(path, 0, 20, "", False, index=index)
            self.assertEqual(res3["error_count"], 3)
            self.assertEqual(res3["error_lines"], 4)

    def test_deep_and_merged_tracebacks_keep_single_event_and_upgrade_anchor_headline(self):
        deep_lines = [
            "2026-12-12 10:00:00 INFO     starting train.py:1\n",
            "Traceback (most recent call last):\n",
            *[f'  File "mod_{i}.py", line {i + 1}, in fn_{i}\n' for i in range(48)],
            "ValueError: deep stack failure\n",
            "2026-12-12 10:00:05 INFO     done train.py:99\n",
        ]
        merged_lines = [
            "2026-12-12 10:00:00 ERROR    Training crashed train.py:10\n",
            "Traceback (most recent call last):\n",
            '  File "train.py", line 12, in run\n',
            "    backward()\n",
            "RuntimeError: CUDA out of memory\n",
            "2026-12-12 10:00:05 INFO     cleanup train.py:20\n",
        ]
        cases = (
            ("deep_traceback", deep_lines, 50, 2, "ValueError: deep stack failure"),
            ("error_followed_by_traceback", merged_lines, 5, 1, "RuntimeError: CUDA out of memory"),
        )
        for name, lines, expected_error_lines, expected_anchor_line, expected_headline in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / f"train_{name}.log"
                index = LogIndex()
                path.write_text("".join(lines), encoding="utf-8")
                res = indexed_slice(path, 0, 100, "", False, index=index)
                self.assertEqual(res["error_count"], 1)
                self.assertEqual(res["error_lines"], expected_error_lines)
                self.assertEqual(res["error_line"], expected_anchor_line)
                self.assertEqual(res["error_headline"], expected_headline)

    def test_anchor_line_positions_across_dense_sparse_out_of_range_and_empty_pools(self):
        warn_lines = {5, 25, 50, 75, 95}
        rows = [
            f"2026-12-12 10:00:00 WARNING  warn line {n} ds.py:{n}\n"
            if n in warn_lines
            else f"2026-12-12 10:00:00 INFO     info line {n} ds.py:{n}\n"
            for n in range(1, 101)
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train_anchor.log"
            path.write_text("".join(rows), encoding="utf-8")
            index = LogIndex()

            # Dense pool: positions window around 1-based anchor_line 80.
            dense = indexed_slice(path, 0, 10, "", False, index=index, anchor_line=80)
            self.assertEqual(dense["offset"], 76)
            self.assertEqual(len(dense["lines"]), 10)
            self.assertIn("info line 80", dense["lines"][3])

            # Small sparse warn pool (5 warnings < limit=10): anchor_line 95 stays non-empty at offset=0.
            warn_small = read_log_slice(path, offset=90, limit=10, query="", level="warn", anchor_line=95)
            self.assertEqual(warn_small["offset"], 0)
            self.assertEqual(warn_small["filtered_total"], 5)
            self.assertEqual(warn_small["line_numbers"], [5, 25, 50, 75, 95])

            # Multi-page sparse warn pool (limit=2): anchor_line 95 lands on the tail slice containing 95.
            warn_paged = indexed_slice(path, 0, 2, "", False, index=index, level="warn", anchor_line=95)
            self.assertEqual(warn_paged["offset"], 3)
            self.assertEqual(warn_paged["line_numbers"], [75, 95])

            # Out-of-range anchor_line beyond last warning clamps to the final sparse window instead of empty.
            warn_beyond = indexed_slice(path, 0, 2, "", False, index=index, level="warn", anchor_line=99999)
            self.assertEqual(warn_beyond["offset"], 3)
            self.assertEqual(warn_beyond["line_numbers"], [75, 95])

            # Empty filtered pool returns empty cleanly.
            err_empty = indexed_slice(path, 0, 10, "", False, index=index, level="error", anchor_line=50)
            self.assertEqual(err_empty["offset"], 0)
            self.assertEqual(err_empty["filtered_total"], 0)
            self.assertEqual(err_empty["lines"], [])

            # match_idx keeps precedence over anchor_line when both are passed.
            match_wins = indexed_slice(
                path, 0, 2, "warn line", False, index=index, level="warn", match_idx=0, anchor_line=95
            )
            self.assertEqual(match_wins["offset"], 0)
            self.assertEqual(match_wins["line_numbers"], [5, 25])

            # Sequential pagination without anchor_line keeps EOF empty-slice semantics.
            eof = indexed_slice(path, 5, 10, "", False, index=index, level="warn")
            self.assertEqual(eof["offset"], 5)
            self.assertEqual(eof["lines"], [])

    def test_live_log_cursor_keeps_overwrites_and_resets(self):
        from backend.monitor.monitor import TaskMonitor

        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "train_tail.log"
            log.write_bytes(b"log\n" * 1100 + b"open frame")
            monitor = TaskMonitor()
            with mock.patch("backend.monitor.monitor.find_train_log_path", return_value=log):
                initial = monitor._read_log_delta("tail")
                self.assertEqual((initial["total"], len(initial["lines"])), (1101, 1000))
                self.assertTrue(initial["truncated"])
                with log.open("ab") as stream:
                    stream.write(b" completed\nnext\n")
                delta = monitor._read_log_delta("tail")
                self.assertEqual((delta["offset"], delta["lines"]), (1100, ["open frame completed", "next"]))
                log.write_bytes(b"replacement\n")
                reset = monitor._read_log_delta("tail")
                self.assertTrue(reset["reset"])
                self.assertEqual((reset["offset"], reset["lines"]), (0, ["replacement"]))

    def test_truncated_log_resets_stream_after_path_cache_expires(self):
        from backend.monitor import log_files
        from backend.monitor.monitor import TaskMonitor

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            task_id = "11223344-abcd"
            log = output / "train_11223344.log"
            log.write_text("training\n", encoding="utf-8")
            monitor = TaskMonitor()
            with (mock.patch.object(log_files, "OUTPUT_DIR", output),
                  mock.patch.object(log_files, "_log_file_cache", {}),
                  mock.patch.object(log_files.time, "time", return_value=100) as clock):
                monitor._read_log_delta(task_id, output)
                generation = log_files.read_log_slice(log)["generation"]
                clock.return_value += log_files._LOG_FILE_CACHE_TTL + 1
                log.write_bytes(b"")
                delta = monitor._read_log_delta(task_id, output)
                self.assertIsNotNone(delta)
                self.assertEqual((delta["reset"], delta["total"], delta["lines"]), (True, 0, []))
                self.assertGreater(log_files.read_log_slice(log)["generation"], generation)
                self.assertIsNone(monitor._read_log_delta(task_id, output))


if __name__ == "__main__":
    unittest.main()
