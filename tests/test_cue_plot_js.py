"""Runs the JS unit tests for the interactive page (cue_plot.test.js) with Node's
built-in test runner. Skipped where Node is not installed: Node is only needed to
test the page, never to build or view it.

Run from the repository root:
    uv run --with numpy --with scipy python -m unittest discover -s scripts/cue-trial/tests -v
"""
import os
import shutil
import subprocess
import unittest

JS_TESTS = os.path.join(os.path.dirname(__file__), "cue_plot.test.js")


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class CuePlotJsTest(unittest.TestCase):
    def test_js_unit_tests_pass(self):
        p = subprocess.run(["node", "--test", JS_TESTS], capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)


if __name__ == "__main__":
    unittest.main()
