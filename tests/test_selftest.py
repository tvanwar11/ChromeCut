"""Runs the legacy in-module assertion suite under pytest.

`cell_annotator._selftest()` predates this test directory and holds roughly 570
lines of assertions over the measurement core. Rather than retype them into
pytest idiom, and risk changing what they check, it is run here as one test so
continuous integration covers every assertion that already exists. The named,
granular tests live in `test_core.py` and `test_invariants.py`.

It is marked `slow` because it fits a background surface over a 2048 x 2448
synthetic frame. Skip it with `pytest -m "not slow"`.
"""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.slow
def test_legacy_selftest_passes(ca):
    """Called in-process so a failed assertion reports its own line."""
    ca._selftest()


@pytest.mark.slow
def test_selftest_cli_entry_point_exits_zero():
    """The documented headless entry point, run the way the README says to run
    it, so a reviewer following the README gets the same result CI does."""
    result = subprocess.run(
        [sys.executable, "cell_annotator.py", "--selftest"],
        cwd=ROOT, capture_output=True, text=True, timeout=1800,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert result.returncode == 0, result.stderr[-4000:]
    assert "selftest OK" in result.stdout
