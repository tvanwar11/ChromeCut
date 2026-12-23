"""Offscreen smoke test of the GUI scoring path.

`_scoretest.py` reaches the main window by running `_run_gui` with the Qt event
loop stubbed out, because the window class is defined inside that function. It
also replaces `sys.exit`, so it is run in a subprocess here rather than in
process: a stubbed `sys.exit` inside the pytest process would swallow a later
failure.

Skipped when PyQt5 is unavailable, so headless environments without Qt still
report a green suite rather than an error.
"""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

pytest.importorskip("PyQt5", reason="PyQt5 is not installed; the GUI is optional here")


@pytest.mark.gui
def test_offscreen_scoring_smoke_test_passes():
    env = {**os.environ,
           "QT_QPA_PLATFORM": "offscreen",
           "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run(
        [sys.executable, "_scoretest.py"],
        cwd=ROOT, capture_output=True, text=True, timeout=600, env=env)
    assert result.returncode == 0, (
        f"stdout:\n{result.stdout[-4000:]}\n\nstderr:\n{result.stderr[-4000:]}")


@pytest.mark.gui
def test_gui_module_imports_without_a_display():
    """The measurement core carries no Qt dependency, so importing the module
    must not need a display even though the file also contains the GUI."""
    result = subprocess.run(
        [sys.executable, "-c",
         "import cell_annotator as ca; print(ca.SCHEMA_VERSION)"],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
        env={k: v for k, v in os.environ.items() if k != "DISPLAY"})
    assert result.returncode == 0, result.stderr[-4000:]
    assert "chromecut-percell-5" in result.stdout
