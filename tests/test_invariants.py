"""The four design invariants the README calls load-bearing.

Each test here defends one of them by name. They are kept apart from the general
unit tests in `test_core.py` because a failure in this file means a reported
number has changed meaning, not that a helper has a bug.
"""
import numpy as np
import pytest


def _disc_label_map(shape, cx, cy, r):
    lab = np.zeros(shape, np.int32)
    ry, rx = np.ogrid[:shape[0], :shape[1]]
    lab[(ry - cy) ** 2 + (rx - cx) ** 2 <= r ** 2] = 1
    return lab


# --------------------------------------------------------------------------- #
# Invariant 1: the display firewall.
# Every measurement reads the raw 16-bit frame. Window, level, gamma and
# colormap cannot move a result.
# --------------------------------------------------------------------------- #

def test_display_is_eight_bit_and_never_the_raw_data(ca, disc_field):
    raw, _, _, _ = disc_field
    black, white = ca.auto_levels(raw)
    disp = ca.compute_display(raw, black, white, 0.7)
    assert disp.dtype == np.uint8
    assert disp.shape == raw.shape
    assert not np.array_equal(disp.astype(np.uint16), raw)


@pytest.mark.parametrize("black,white,gamma", [
    (0, 4095, 1.0),
    (700, 3100, 0.7),
    (2000, 2001, 2.2),
    (0, 1, 0.3),
])
def test_measurement_is_identical_under_any_display_setting(
        ca, disc_field, black, white, gamma):
    """The firewall as a reviewer would want it stated: move the sliders
    anywhere and the per-cell numbers do not move.

    `black` is still passed into `integrate_cells` because it feeds `n_sig_px`,
    a deliberately display-dependent diagnostic. Every measured column must be
    unaffected by it; `n_sig_px` is the one that may legitimately change.
    """
    raw, cx, cy, r = disc_field
    label_map = _disc_label_map(raw.shape, cx, cy, r)

    # Computed only to show it is inert. It is never handed to the measurement.
    ca.compute_display(raw, black, white, gamma)

    measured = ca.integrate_cells(raw, label_map, 1, black, exposure_ms=100.0)[0][0]
    reference = ca.integrate_cells(raw, label_map, 1, 0, exposure_ms=100.0)[0][0]

    columns = ca.METRIC_COLUMNS + [
        "area", "mean", "cell_median", "cell_max", "net_mean", "net_sum",
        "integrated_raw", "bg_value_used", "frac_saturated",
    ]
    for column in columns:
        a, b = measured[column], reference[column]
        if isinstance(a, float) and not np.isfinite(a):
            assert not np.isfinite(b), column
        else:
            assert a == pytest.approx(b, rel=1e-12), column


def test_gamma_cannot_reorder_two_cells(ca):
    """A monotone display transform must not change which cell measures
    brighter, because the comparison is made on raw pixels."""
    raw = np.full((120, 120), 800, np.uint16)
    raw[10:30, 10:30] = 1500
    raw[60:80, 60:80] = 2500
    lab = np.zeros((120, 120), np.int32)
    lab[10:30, 10:30] = 1
    lab[60:80, 60:80] = 2
    for gamma in (0.3, 1.0, 3.0):
        ca.compute_display(raw, 0, 4095, gamma)
        rows = ca.integrate_cells(raw, lab, 2, 0, exposure_ms=10.0)[0]
        assert rows[1]["mean"] > rows[0]["mean"]


# --------------------------------------------------------------------------- #
# Invariant 2: two backgrounds, never silently swapped.
# The operator's hand-drawn background is recorded as a third column alongside
# the automatic surface. It does not overwrite it.
# --------------------------------------------------------------------------- #

def test_manual_background_does_not_displace_the_automatic_one(ca, disc_field):
    raw, cx, cy, r = disc_field
    label_map = _disc_label_map(raw.shape, cx, cy, r)

    without = ca.integrate_cells(
        raw, label_map, 1, 0, exposure_ms=100.0, manual_bg=None)[0][0]
    # A deliberately wrong operator background, far from the true floor of 800.
    with_manual = ca.integrate_cells(
        raw, label_map, 1, 0, exposure_ms=100.0, manual_bg=5.0)[0][0]

    # net_local is still the surface-subtracted number, bit for bit.
    assert with_manual["net_local"] == pytest.approx(without["net_local"])
    assert with_manual["bg_surface_value"] == pytest.approx(
        without["bg_surface_value"])
    assert with_manual["net_mean"] == pytest.approx(without["net_mean"])
    # The manual read is present as its own column, and differs.
    assert with_manual["bg_manual"] == pytest.approx(5.0)
    assert with_manual["net_local_manual"] != pytest.approx(
        with_manual["net_local"])
    # With no manual background drawn, the twin columns are blank, not zero.
    assert not np.isfinite(without["bg_manual"])
    assert not np.isfinite(without["net_local_manual"])


def test_annulus_cross_check_is_reported_and_never_subtracted(ca, disc_field):
    """The local annulus median is a cross-check. It must appear in the row and
    must not enter `net_local`."""
    raw, cx, cy, r = disc_field
    label_map = _disc_label_map(raw.shape, cx, cy, r)
    row = ca.integrate_cells(raw, label_map, 1, 0, exposure_ms=100.0)[0][0]
    assert row["bg_method"] == "poly2_surface"
    assert row["bg_annulus_area_px"] > 0
    assert np.isfinite(row["bg_annulus_median"])
    assert row["net_local"] == pytest.approx(row["mean"] - row["bg_value_used"])
    assert row["bg_value_used"] == pytest.approx(row["bg_surface_value"])


def test_manual_background_reports_spread_rather_than_smoothing_it(ca):
    """Three regions cannot constrain six coefficients, so the manual read is a
    constant and the between-region spread is reported, not averaged away."""
    frame = np.zeros((100, 100), np.float64)
    frame[0:10, 0:10] = 100.0
    frame[0:10, 50:60] = 300.0
    polygons = [
        [(0, 0), (9, 0), (9, 9), (0, 9)],
        [(50, 0), (59, 0), (59, 9), (50, 9)],
    ]
    stats = ca.manual_background_stats(frame, polygons)
    assert stats["n_regions"] == 2
    assert sorted(stats["per_region_median"]) == [100.0, 300.0]
    assert stats["region_spread"] == pytest.approx(200.0)
    assert stats["n_px"] == 200


def test_undrawn_background_is_none_not_zero(ca):
    """An undrawn field stays distinguishable from one whose background
    genuinely measured zero."""
    frame = np.zeros((50, 50), np.float64)
    assert ca.manual_background_stats(frame, []) is None
    # Fewer than three vertices rasterizes to nothing.
    assert ca.manual_background_stats(frame, [[(1, 1), (2, 2)]]) is None
    # A real region over genuinely zero pixels is NOT None.
    drawn = ca.manual_background_stats(frame, [[(0, 0), (9, 0), (9, 9), (0, 9)]])
    assert drawn is not None
    assert drawn["bg_manual"] == 0.0


# --------------------------------------------------------------------------- #
# Invariant 3: positivity is the operator's call.
# An unscored cell is recorded as unscored, never as negative, so an unscored
# field cannot masquerade as an all-negative one.
# --------------------------------------------------------------------------- #

def test_unscored_field_is_not_an_all_negative_field(ca, disc_field):
    raw, cx, cy, r = disc_field
    label_map = _disc_label_map(raw.shape, cx, cy, r)

    rows, _, _, _, n_det, _ = ca.integrate_cells(
        raw, label_map, 1, 0, exposure_ms=100.0, positive_ids=None)
    assert rows[0]["positive_call"] == "unscored"
    assert rows[0]["detectable"] is False
    assert n_det == 0

    rows_neg, _, _, _, n_det_neg, _ = ca.integrate_cells(
        raw, label_map, 1, 0, exposure_ms=100.0, positive_ids=set())
    assert rows_neg[0]["positive_call"] == "manual"
    assert rows_neg[0]["detectable"] is False
    assert n_det_neg == 0

    # The counts agree; only `positive_call` separates "nobody looked" from
    # "somebody looked and said no". That column is therefore load-bearing.
    assert rows[0]["positive_call"] != rows_neg[0]["positive_call"]


def test_positive_call_follows_the_operator_not_the_intensity(ca):
    """The dim cell called positive and the bright cell called negative must
    both be recorded as the operator said, not as the pixels suggest."""
    raw = np.full((120, 120), 800, np.uint16)
    raw[10:30, 10:30] = 900      # dim
    raw[60:80, 60:80] = 3500     # bright
    lab = np.zeros((120, 120), np.int32)
    lab[10:30, 10:30] = 1
    lab[60:80, 60:80] = 2
    rows, _, _, _, n_det, _ = ca.integrate_cells(
        raw, lab, 2, 0, exposure_ms=10.0, positive_ids={1})
    assert rows[0]["detectable"] is True, "dim cell the operator scored positive"
    assert rows[1]["detectable"] is False, "bright cell the operator scored negative"
    assert n_det == 1


def test_blank_metrics_serialise_blank_not_zero(ca):
    """`metric_cells` writes an empty CSV cell for a non-finite value. A zero
    there would read downstream as a measurement of zero."""
    row = {k: float("nan") for k in ca.METRIC_COLUMNS}
    assert ca.metric_cells(row) == [""] * len(ca.METRIC_COLUMNS)
    row["net_local"] = 12.3456789
    row["net_local_rate"] = 0.1234567
    out = ca.metric_cells(row)
    assert out[ca.METRIC_COLUMNS.index("net_local")] == "12.346"
    assert out[ca.METRIC_COLUMNS.index("net_local_rate")] == "0.123457"
    assert out[ca.METRIC_COLUMNS.index("net_absolute")] == ""


def test_zero_area_cell_measures_blank_not_zero(ca):
    """First-claim-wins can leave an ROI with no territory. Such a cell must
    report NaN, not 0, or it poisons any pooled mean it reaches."""
    raw = np.full((60, 60), 800, np.uint16)
    lab = np.zeros((60, 60), np.int32)
    lab[20:40, 20:40] = 1
    rows = ca.integrate_cells(raw, lab, 2, 0, exposure_ms=10.0)[0]
    assert rows[1]["area"] == 0
    assert not np.isfinite(rows[1]["mean"])
    assert not np.isfinite(rows[1]["net_mean"])
    assert not np.isfinite(rows[1]["net_local"])
    assert ca.empty_label_ids(lab, 2) == [2]


# --------------------------------------------------------------------------- #
# Invariant 4: QC gates are flags, not deletions.
# --------------------------------------------------------------------------- #

def test_saturated_and_clipped_cells_are_flagged_and_kept(ca):
    raw = np.full((120, 120), 800, np.uint16)
    lab = np.zeros((120, 120), np.int32)
    # Cell 1: interior, saturated.
    lab[50:70, 50:70] = 1
    raw[55:60, 55:60] = ca.SAT_LEVEL
    # Cell 2: touching the left border of the analysis window.
    lab[20:40, 0:15] = 2
    raw[20:40, 0:15] = 2200

    rows = ca.integrate_cells(raw, lab, 2, 0, exposure_ms=50.0)[0]

    assert len(rows) == 2, "a flagged cell must stay in the file"
    sat, clipped = rows[0], rows[1]

    assert sat["n_sat_px"] == 25
    assert sat["frac_saturated"] == pytest.approx(25 / 400)
    assert sat["cell_max"] == float(ca.SAT_LEVEL)
    assert sat["touches_border"] is False
    assert sat["qc_pass_intensity"] is False
    # Saturation alone does not fail the proportion gate: a saturated cell is
    # still unambiguously positive.
    assert sat["qc_pass_proportion"] is True

    assert clipped["touches_border"] is True
    assert clipped["qc_pass_intensity"] is False
    assert clipped["qc_pass_proportion"] is False


def test_a_clean_interior_cell_passes_both_gates(ca, disc_field):
    raw, cx, cy, r = disc_field
    label_map = _disc_label_map(raw.shape, cx, cy, r)
    row = ca.integrate_cells(raw, label_map, 1, 0, exposure_ms=100.0)[0][0]
    assert row["n_sat_px"] == 0
    assert row["touches_border"] is False
    assert row["qc_pass_intensity"] is True
    assert row["qc_pass_proportion"] is True
