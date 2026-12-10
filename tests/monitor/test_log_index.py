import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from backend.monitor import log_parser
from backend.monitor.log_index import LogIndex, indexed_slice
from backend.monitor.log_parser import clean_bytes, record_frame_offsets, record_frames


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
    def test_record_frame_offsets_matches_record_frames_on_edge_cases(self):
        for raw in _TRICKY_LINES:
            with self.subTest(raw=raw):
                expected = [offset for offset, _ in record_frames(raw)]
                actual = list(record_frame_offsets(raw))
                self.assertEqual(actual, expected)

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

    def test_indexed_slice_skips_text_formatting_when_indexing_plain_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plain.log"
            path.write_bytes(b"".join(f"line {i}\r\n".encode() for i in range(50)))
            index = LogIndex()
            with patch.object(log_parser, "compact_bar", wraps=log_parser.compact_bar) as compact:
                result = indexed_slice(path, 0, 2, "", True, index=index)
            self.assertEqual(result["total"], 50)
            self.assertEqual(result["lines"], ["line 48", "line 49"])
            self.assertEqual(compact.call_count, 2)


if __name__ == "__main__":
    unittest.main()
