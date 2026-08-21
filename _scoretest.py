"""Headless smoke test for the manual fluorescence-scoring step.

`Main` is defined inside `_run_gui`, so the only way to get an instance without
a display is to run `_run_gui` with the event loop stubbed out and pull the
window back off the QApplication.
"""
import os, sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import cell_annotator as ca
from PyQt5 import QtWidgets

QtWidgets.QApplication.exec_ = lambda self: 0
sys.exit = lambda *a: None

ca._run_gui(None)
app = QtWidgets.QApplication.instance()
win = next(w for w in app.topLevelWidgets() if w.windowTitle().startswith("ChromeCut"))

# --- widgets exist and are gated shut before anything is loaded ---
assert hasattr(win, "b_score") and hasattr(win, "b_score_clear")
assert win.lbl_score.text() == "positive: 0 / 0  (0%)", win.lbl_score.text()
assert not win.b_score.isEnabled() and not win.b_score_clear.isEnabled()

# --- scoring without a delineation must refuse, not crash or half-enter ---
assert win._delin_labels is None
win.start_scoring()
assert "Delineate cells first" in win.statusBar().currentMessage()
assert win._delin_scored is False
assert win.canvas._mode != "score"

# --- synthetic delineation: two 20x20 cells in a 100x100 crop at (30, 40) ---
lab = np.zeros((100, 100), np.int32)
lab[10:30, 10:30] = 1
lab[60:80, 60:80] = 2
win._delin_labels = lab
win._delin_bbox = (30, 40, 100, 100)
win._delin_ncells = 2
win._delin_manual = [False, True]
win._delin_positive = set()
win._score_shift = (0, 0)
win._redraw_delineation()
win._update_score_label()
assert win.lbl_score.text() == "positive: 0 / 2  (0%)", win.lbl_score.text()

# left-click inside cell 1 -> positive; the click is in FULL-IMAGE coords
win._score_at(30 + 20, 40 + 20, True)
assert win._delin_positive == {1}, win._delin_positive
assert win.lbl_score.text() == "positive: 1 / 2  (50%)", win.lbl_score.text()

# right-click the same cell -> back to negative
win._score_at(30 + 20, 40 + 20, False)
assert win._delin_positive == set()

# a click in background inside the bbox must not flip a neighbouring cell
win._score_at(30 + 50, 40 + 50, True)
assert win._delin_positive == set()
assert "Click inside a cell" in win.statusBar().currentMessage()

# a click outside the bbox is ignored outright
win._score_at(5, 5, True)
assert win._delin_positive == set()

# --- the registration offset shifts where a click lands ---
win._score_shift = (12, 2)
win._score_at(30 + 20 + 12, 40 + 20 + 2, True)   # same cell, shifted display
assert win._delin_positive == {1}, win._delin_positive
win._score_shift = (0, 0)

win._score_at(30 + 70, 40 + 70, True)
assert win._delin_positive == {1, 2}
assert win.lbl_score.text() == "positive: 2 / 2  (100%)"

win.clear_scores()
assert win._delin_positive == set()
assert win.lbl_score.text() == "positive: 0 / 2  (0%)"

# --- rebuilding the delineation must drop calls keyed to the old ids ---
win._delin_positive = {1, 2}
win._delin_scored = True
win._invalidate_delineation()
assert win._delin_positive == set() and win._delin_scored is False
assert win._score_shift == (0, 0)

# --- background-region polygon tool ---
assert hasattr(win, "b_bg") and hasattr(win, "b_bg_clear")
assert win.lbl_bg.text() == "background regions: 0 / 3", win.lbl_bg.text()

win.raw = np.full((200, 200), 200, np.uint16)
win.raw[20:40, 20:40] = 900          # a "cell" we must NOT include

# click out a square in a cell-free area; SNAP = close-on-first-vertex radius
SNAP = 6.0
for vx, vy in [(100, 100), (140, 100), (140, 140), (100, 140)]:
    win._bg_poly_click(vx, vy, SNAP)
assert len(win._bg_cur) == 4 and not win._bg_polys

# a click far from the first vertex must NOT close the polygon
win._bg_poly_click(100, 160, SNAP)
assert len(win._bg_cur) == 5 and not win._bg_polys
win._bg_poly_undo()                  # right-click takes that vertex back
assert len(win._bg_cur) == 4

# clicking back ON the first dot closes it
win._bg_poly_click(101, 101, SNAP)
assert len(win._bg_polys) == 1 and win._bg_cur == []
assert "1 / 3" in win.lbl_bg.text(), win.lbl_bg.text()

st = win._bg_manual_stats()
assert st is not None and abs(st["bg_manual"] - 200.0) < 1e-6, st

# fewer than 3 vertices can never close, so a stray double-click cannot make a
# degenerate region
win._bg_poly_click(10, 180, SNAP)
win._bg_poly_click(10, 180, SNAP)
assert len(win._bg_polys) == 1, "2-vertex region must not close"
win._bg_poly_undo(); win._bg_poly_undo()
assert win._bg_cur == []

# undo with nothing in progress reopens the last completed region
win._bg_poly_undo()
assert len(win._bg_polys) == 0 and len(win._bg_cur) == 3

win.clear_bg_regions()
assert win._bg_polys == [] and win._bg_cur == []
assert win._bg_manual_stats() is None
assert win.lbl_bg.text() == "background regions: 0 / 3"

print("scoretest OK - widgets, gating, click scoring, offset, clear, invalidate; "
      "bg polygon add/close/undo/clear + manual background value")
