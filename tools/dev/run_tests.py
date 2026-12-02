"""Run focused regressions, isolating caches before importing project modules."""
import faulthandler
import os
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]


class DiagnosticResult(unittest.TextTestResult):
    def startTest(self, test):
        super().startTest(test)
        # Use the real stream even when unittest -b replaces sys.stderr.
        # Keep the timer active between tests to cover class/module fixtures.
        faulthandler.dump_traceback_later(60, repeat=True, file=sys.__stderr__)


class DiagnosticRunner(unittest.TextTestRunner):
    resultclass = DiagnosticResult


def main() -> None:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    from tools.runtime_paths import configure_test_paths

    configure_test_paths()
    os.chdir(ROOT)
    arguments = sys.argv[1:] or ["discover", "-s", "tests", "-t", "."]
    if all(name.endswith(".test.cjs") for name in arguments):
        from tests.test_frontend import run_javascript_tests

        scripts = [(ROOT / name).resolve() for name in arguments]
        directory = ROOT / "tests" / "frontend"
        if not all(script.parent == directory and script.is_file() for script in scripts):
            raise SystemExit("Frontend test paths must name existing tests/frontend/*.test.cjs files")
        raise SystemExit(run_javascript_tests(scripts))
    # Cover slow discovery/imports as well as individual tests.
    faulthandler.dump_traceback_later(60, repeat=True, file=sys.__stderr__)
    try:
        unittest.main(module=None, argv=[sys.argv[0], *arguments],
                      testRunner=DiagnosticRunner, verbosity=2)
    finally:
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
