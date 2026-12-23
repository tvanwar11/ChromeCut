"""Shared fixtures.

`cell_annotator` and `chromecut_counter` are flat modules at the repository
root, so an editable or installed copy imports them directly. When the tests are
run from a clone without installing, the root has to go on `sys.path` first.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


@pytest.fixture(scope="session")
def ca():
    """The measurement core. Imports without Qt; see the module docstring."""
    import cell_annotator
    return cell_annotator


@pytest.fixture(scope="session")
def counter():
    import chromecut_counter
    return chromecut_counter


@pytest.fixture
def disc_field():
    """A 240x240 uint16 frame: one bright disc of radius 35 at (120, 120) on a
    flat floor of 800 DN. Returns (field, cx, cy, radius)."""
    field = np.full((240, 240), 800, np.uint16)
    ry, rx = np.ogrid[:240, :240]
    field[(ry - 120) ** 2 + (rx - 120) ** 2 <= 35 ** 2] = 3000
    return field, 120, 120, 35


@pytest.fixture
def gradient_field():
    """A 256x256 float frame carrying an exactly known order-2 illumination
    surface, with no cells on it. Returns (frame, coeffs) where coeffs is in
    `eval_poly2` order [1, x, y, x^2, xy, y^2]."""
    coeffs = np.array([500.0, 0.10, -0.05, 1e-4, 2e-5, 3e-5])
    ys, xs = np.mgrid[:256, :256]
    frame = (coeffs[0] + coeffs[1] * xs + coeffs[2] * ys
             + coeffs[3] * xs ** 2 + coeffs[4] * xs * ys + coeffs[5] * ys ** 2)
    return frame.astype(np.float64), coeffs


@pytest.fixture
def two_cell_label_map():
    """A 100x100 label map holding two 20x20 square territories, ids 1 and 2."""
    lab = np.zeros((100, 100), np.int32)
    lab[10:30, 10:30] = 1
    lab[60:80, 60:80] = 2
    return lab
