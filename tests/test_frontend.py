"""Run the standalone JavaScript suite through the unified unittest entrypoint."""
import os
import shutil
import signal
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_javascript_tests(scripts, *, timeout=120):
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Install Node.js to run frontend tests; see tests/README.md")
    # Stream progress; a captured pipe makes a slow/hung file invisible to agents.
    command = [node, "--test", "--test-concurrency=4", "--test-timeout=60000",
               "--test-reporter=spec", *map(str, scripts)]
    with subprocess.Popen(command, cwd=ROOT, start_new_session=os.name != "nt") as process:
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


class FrontendTests(unittest.TestCase):
    def test_javascript_suite(self):
        scripts = sorted((ROOT / "tests" / "frontend").glob("*.test.cjs"))
        self.assertTrue(scripts, "No frontend tests found")
        self.assertEqual(run_javascript_tests(scripts), 0, "Frontend failures are listed above")
