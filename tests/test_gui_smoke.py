"""Offscreen smoke test of the GUI scoring path.

`_scoretest.py` reaches the main window by running `_run_gui` with the Qt event
loop stubbed out, because the window class is defined inside that function. It
also replaces `sys.exit`, so it is run in a subprocess here rather than in
process: a stubbed `sys.exit` inside the pytest process would swallow a later
failure.

Running it in a subprocess has a second consequence that matters more. Some
PyQt5 wheels abort the process outright when the `offscreen` platform plugin
loads, before any Python code runs. That is a property of the Qt build, not of
ChromeCut: a fourteen-line PyQt5 program crashes the same way. Observed with
PyQt5 5.15.12 / Qt 5.15.2 from PyPI on Windows, where a bare
`QApplication([])` exits with 0xC0000005, while PyQt5 5.15.11 from conda-forge
on the same machine runs it fine.

So before asserting anything about ChromeCut, these tests probe whether Qt can
start at all, with a program that touches none of ChromeCut's code. If the probe
crashes, the environment cannot host the test and it is skipped with that said
out loud. If the probe succeeds, a failure afterwards is ChromeCut's, and is
reported as one. The alternative — treating every nonzero exit as a ChromeCut
bug — turns a red suite into noise that gets ignored, which is how a real GUI
regression would slip through.
"""
import os
import subprocess
import sys
import textwrap

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

pytest.importorskip("PyQt5", reason="PyQt5 is not installed; the GUI is optional here")

_PROBE = textwrap.dedent("""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5 import QtWidgets
    app = QtWidgets.QApplication([])
    w = QtWidgets.QMainWindow()
    w.setWindowTitle("probe")
    w.show()
    print("qt-offscreen-ok")
""")


def _env():
    return {**os.environ,
            "QT_QPA_PLATFORM": "offscreen",
            "PYTHONIOENCODING": "utf-8"}


@pytest.fixture(scope="module")
def qt_offscreen():
    """Skip the module unless a minimal Qt program survives offscreen startup.

    Returns the probe's own version banner so a skip message can name the build
    that could not start.
    """
    try:
        version = subprocess.run(
            [sys.executable, "-c",
             "from PyQt5 import QtCore;"
             " print(QtCore.PYQT_VERSION_STR, QtCore.QT_VERSION_STR)"],
            capture_output=True, text=True, timeout=300).stdout.strip()
    except Exception:            # pragma: no cover - diagnostic path only
        version = "unknown"

    probe = subprocess.run([sys.executable, "-c", _PROBE],
                           cwd=ROOT, capture_output=True, text=True,
                           timeout=300, env=_env())
    if probe.returncode != 0 or "qt-offscreen-ok" not in probe.stdout:
        pytest.skip(
            "Qt cannot start under the offscreen platform in this environment, "
            f"so the GUI path is untestable here. PyQt5/Qt {version} exited "
            f"{probe.returncode} on a minimal QApplication that touches no "
            "ChromeCut code. This is a Qt build problem, not a ChromeCut one; "
            "the measurement core is covered by the other test modules. "
            f"probe stderr: {probe.stderr[-500:]!r}")
    return version


@pytest.mark.gui
def test_offscreen_scoring_smoke_test_passes(qt_offscreen):
    """Qt started in the probe, so a Python-level failure here is ChromeCut's.

    The probe is necessary but not sufficient: the Qt abort described in the
    module docstring has also been seen *after* a successful probe, on one
    runner out of eight in the same CI matrix. So the outcome is classified
    rather than reduced to `returncode == 0`.

    `_scoretest.py` reports every one of its own failures through `assert`,
    which always writes a traceback to stderr. A process that dies having
    written nothing at all to either stream therefore cannot be one of its
    assertions failing; it is the interpreter being killed under it. That case
    is skipped and named. Every other nonzero exit fails.
    """
    result = subprocess.run(
        [sys.executable, "_scoretest.py"],
        cwd=ROOT, capture_output=True, text=True, timeout=600, env=_env())

    if result.returncode == 0:
        return

    said_nothing = not result.stdout.strip() and not result.stderr.strip()
    if said_nothing:
        pytest.skip(
            "Qt aborted the process without reaching any ChromeCut assertion: "
            f"exit {result.returncode} (0x{result.returncode & 0xFFFFFFFF:08X}) "
            "with nothing written to stdout or stderr. _scoretest.py reports "
            "its own failures through assert, which would have produced a "
            "traceback, so this is the Qt build dying rather than a ChromeCut "
            f"regression. PyQt5/Qt {qt_offscreen}.")

    pytest.fail(
        f"PyQt5/Qt {qt_offscreen} started offscreen and _scoretest.py produced "
        f"output, so this is a ChromeCut failure. Exit {result.returncode}."
        f"\n\nstdout:\n{result.stdout[-4000:]}"
        f"\n\nstderr:\n{result.stderr[-4000:]}")


@pytest.mark.gui
def test_gui_module_imports_without_a_display():
    """The measurement core carries no Qt dependency, so importing the module
    must not need a display even though the file also contains the GUI.

    No Qt probe here on purpose: this asserts that nothing Qt-related runs at
    import time, so it must hold even where Qt cannot start.
    """
    result = subprocess.run(
        [sys.executable, "-c",
         "import cell_annotator as ca; print(ca.SCHEMA_VERSION)"],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
        env={k: v for k, v in os.environ.items()
             if k not in ("DISPLAY", "QT_QPA_PLATFORM")})
    assert result.returncode == 0, result.stderr[-4000:]
    assert "chromecut-percell-5" in result.stdout
