"""Run the standalone JavaScript suite through the unified unittest entrypoint."""
import json
import os
import shutil
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_javascript_tests(scripts, *, timeout=120):
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Install Node.js to run frontend tests; see tests/README.md")
    from backend.training.fields.field_registry import get_fields_json
    cache_dir = ROOT / "cache" / "tests"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", prefix="field-sections-", suffix=".json", dir=cache_dir, delete=False) as f:
        json.dump(get_fields_json()["sections"], f, ensure_ascii=False)
        sections_cache = Path(f.name)
    env = {**os.environ, "ANIMA_TEST_FIELD_SECTIONS_PATH": str(sections_cache)}
    # Stream progress; a captured pipe makes a slow/hung file invisible to agents.
    command = [node, "--test", "--test-concurrency=4", "--test-timeout=60000",
               "--test-reporter=spec", *map(str, scripts)]
    try:
        with subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=os.name != "nt") as process:
            try:
                return process.wait(timeout=timeout)
            finally:
                if process.poll() is None:
                    # Timeout and Ctrl+C must also stop Node workers and their Python children.
                    try:
                        if os.name == "nt":
                            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                           timeout=10, check=True)
                        else:
                            os.killpg(process.pid, signal.SIGKILL)
                    finally:
                        process.kill()
                        process.wait(timeout=5)
    finally:
        sections_cache.unlink(missing_ok=True)


class FrontendTests(unittest.TestCase):
    def test_javascript_suite(self):
        scripts = sorted((ROOT / "tests" / "frontend").glob("*.test.cjs"))
        self.assertTrue(scripts, "No frontend tests found")
        self.assertEqual(run_javascript_tests(scripts), 0, "Frontend failures are listed above")
