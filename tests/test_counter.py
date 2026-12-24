"""Unit tests for `chromecut_counter`, the standalone object counter.

The headline number is `n_resolved_components`, the connected components of a
closed and filled foreground footprint. It is explicitly NOT `n_cells`: in a
crowded field it under-counts abutting cells, and the deficit is quantified by
the diagnostic split pass rather than hidden. These tests hold that distinction
in place.
"""
import numpy as np
import pytest


def _two_discs(shape=(200, 200), centres=((60, 60), (140, 140)), r=20,
               bg=300, fg=3000):
    img = np.full(shape, bg, np.uint16)
    ry, rx = np.ogrid[:shape[0], :shape[1]]
    for (cy, cx) in centres:
        img[(ry - cy) ** 2 + (rx - cx) ** 2 <= r ** 2] = fg
    return img


def test_load_returns_uint16(counter, tmp_path):
    import tifffile
    path = tmp_path / "field_fitc.tiff"
    tifffile.imwrite(str(path), np.zeros((16, 16), np.uint8))
    assert counter.load(str(path)).dtype == np.uint16


def test_stretch_is_display_only_and_bounded(counter):
    img = np.array([[0, 500, 1000]], np.uint16)
    out = counter.stretch(img, 0, 1000)
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert out[0, 1] == pytest.approx(0.5)
    # A degenerate window must not divide by zero.
    assert np.all(np.isfinite(counter.stretch(img, 500, 500)))


def test_background_subtract_flattens_a_gradient(counter):
    """The top-hat structuring element is larger than any legitimate clump, so a
    smooth illumination ramp is removed while an object survives."""
    ys, xs = np.mgrid[:256, :256]
    ramp = (200 + 2.0 * xs).astype(np.uint16)
    img = ramp.copy()
    img[120:140, 120:140] = 4000
    out = counter.background_subtract(img, radius=90, ds=4)
    ramp_spread = abs(float(ramp[10, 240]) - float(ramp[10, 10]))
    left_spread = abs(float(out[10, 240]) - float(out[10, 10]))
    assert left_spread < 0.4 * ramp_spread, "most of the ramp should be removed"
    assert out[130, 130] > 1000, "the object should survive"
    assert out.min() >= 0.0, "the top-hat is clipped at zero"


def test_threshold_mask_handles_an_empty_foreground(counter):
    empty = np.zeros((32, 32), np.float32)
    mask, t = counter.threshold_mask(empty, "li")
    assert mask.sum() == 0
    assert t == 0.0


@pytest.mark.parametrize("method", ["li", "otsu"])
def test_both_thresholds_are_reported(counter, method):
    """Thresholding is named in the module docstring as the largest count lever,
    which is why both are computed rather than one chosen silently."""
    # A graded field: a dim halo around two bright objects, so a threshold has
    # somewhere meaningful to sit.
    bgsub = np.zeros((128, 128), np.float32)
    bgsub[10:70, 10:70] = 120.0
    bgsub[70:120, 70:120] = 120.0
    bgsub[20:60, 20:60] = 2000.0
    bgsub[80:110, 80:110] = 2500.0
    mask, t = counter.threshold_mask(bgsub, method)
    assert 120.0 < t < 2000.0, "the threshold separates halo from object"
    assert mask[30, 30] and mask[90, 90]
    assert not mask[15, 15], "the halo stays out"
    assert not mask[5, 5], "true background stays out"


def test_min_area_is_a_frozen_floor_that_removes_debris(counter):
    mask = np.zeros((128, 128), bool)
    mask[20:40, 20:40] = True        # 400 px, a real object
    mask[100:103, 100:103] = True    # 9 px, debris
    kept = counter.footprint_from_mask(mask, close_rad=0, min_area=150)
    assert kept[30, 30]
    assert not kept[101, 101]


def test_closing_bridges_a_rim_gap(counter):
    """CLOSE_RAD is at rim-gap scale, not object scale. A one-pixel split in a
    ring should close; two separate objects should not merge."""
    ring = np.zeros((128, 128), bool)
    ry, rx = np.ogrid[:128, :128]
    d = (ry - 64) ** 2 + (rx - 64) ** 2
    ring[(d <= 30 ** 2) & (d >= 26 ** 2)] = True
    narrow = ring.copy()
    narrow[62:67, 91:94] = False   # a 3 px rim gap, at rim-gap scale
    wide = ring.copy()
    wide[56:73, 88:97] = False     # a 9 px gap, at object scale

    closed = counter.footprint_from_mask(narrow, close_rad=2, min_area=150)
    unclosed = counter.footprint_from_mask(narrow, close_rad=0, min_area=150)
    # Closing the rim, then filling, turns the ring into a solid disc.
    assert closed[64, 64], "a bridged rim fills to a solid object"
    assert int(closed.sum()) >= int(unclosed.sum())

    # The point of a small CLOSE_RAD: a gap at object scale is NOT bridged, so
    # closing cannot invent an object the pixels do not support. The ring stays
    # a broken arc and never fills to a disc.
    wide_closed = counter.footprint_from_mask(wide, close_rad=2, min_area=150)
    assert not wide_closed[64, 64]


def test_estimate_radius_ignores_edge_truncated_objects(counter):
    """An object clipped by the frame has truncated geometry, so it must not
    enter the radius estimate."""
    mask = np.zeros((200, 200), bool)
    ry, rx = np.ogrid[:200, :200]
    mask[(ry - 100) ** 2 + (rx - 100) ** 2 <= 20 ** 2] = True   # interior, r=20
    mask[0:25, 0:25] = True                                      # corner, clipped
    r = counter.estimate_radius(mask, min_area=150, shape=(200, 200))
    assert 17 < r < 23


def test_estimate_radius_falls_back_when_nothing_qualifies(counter):
    empty = np.zeros((64, 64), bool)
    assert counter.estimate_radius(empty, min_area=150, shape=(64, 64)) == 10.0


def test_edge_flags_mark_but_do_not_drop(counter):
    """`clear_border` is deliberately not used: edge objects are kept and
    flagged, exactly like the per-cell QC gates in the annotator."""
    from skimage import measure
    mask = np.zeros((100, 100), bool)
    mask[40:60, 40:60] = True   # interior
    mask[0:20, 0:20] = True     # touches two edges
    lbl = measure.label(mask)
    flags = counter.edge_flags(lbl, (100, 100))
    assert len(flags) == 2, "both objects are still present"
    assert sorted(flags.values()) == [0, 1]


def test_diagnostic_split_separates_two_fused_discs(counter):
    """The split pass is diagnostic only. Here it should find two sub-regions in
    one fused footprint and score the cut between them as a valley, since the
    raw intensity dips at the join."""
    # The discs do not touch: 60 px apart with radius 25.
    img = _two_discs(shape=(160, 160), centres=((80, 50), (80, 110)), r=25,
                     bg=300, fg=3000)
    footprint = img > 1000
    # A narrow bridge fuses them in the MASK while raw intensity still dips
    # across the join, which is what makes the cut a valley rather than a ridge.
    footprint[78:82, 70:92] = True

    split, n_split, valley, ridge, cuts = counter.diagnostic_split(
        footprint, img, obj_radius=25.0, h_min=None, valley_factor=0.90)
    assert n_split >= 2
    assert valley + ridge == len(cuts)
    assert valley >= 1, "the dim join should score as a valley, i.e. a real fusion"


def test_diagnostic_split_leaves_a_single_object_alone(counter):
    img = _two_discs(shape=(120, 120), centres=((60, 60),), r=25)
    footprint = img > 1000
    split, n_split, valley, ridge, cuts = counter.diagnostic_split(
        footprint, img, obj_radius=25.0, h_min=None, valley_factor=0.90)
    assert n_split == 1
    assert cuts == []
    assert valley == 0 and ridge == 0


def test_headline_count_undercounts_abutting_cells_as_documented(counter):
    """The behaviour the module docstring warns about, pinned so that it cannot
    change silently into a different number under the same column name."""
    from skimage import measure
    img = _two_discs(shape=(160, 160), centres=((80, 62), (80, 98)), r=25)
    footprint = counter.footprint_from_mask(img > 1000, close_rad=2, min_area=150)
    n_resolved = int(measure.label(footprint).max())
    assert n_resolved == 1, "two touching cells resolve as one component"
    split = counter.diagnostic_split(footprint, img, 25.0, None, 0.90)
    assert split[1] >= 2, "the diagnostic pass is what reveals the deficit"


def test_default_parameters_match_the_documented_design(counter):
    p = counter.PARAMS
    assert p["sat_level"] == 4095
    assert p["near_sat"] == 4090
    assert p["min_area"] == 150
    assert p["close_rad"] == 2
    assert p["threshold"] == "li"
    assert p["tophat_radius"] > p["close_rad"] * 10, \
        "the top-hat element must exceed object scale, the closing must not"


# --------------------------------------------------------------------------
# Performance of the diagnostic split pass.
#
# The pass used to compare every PAIR of watershed sub-labels inside a connected
# component, dilating over the component's whole bounding box each time. On a
# confluent field one component covered 4.96 million pixels and held 141
# sub-labels, which is 9,870 pairs and roughly 49 billion pixel operations for a
# single 2448x2448 frame: it did not finish. Non-adjacent pairs were always
# discarded afterwards by the `cut.sum() < 3` test, so that work could never
# have changed a result. The pass now enumerates touching pairs first.
# --------------------------------------------------------------------------

def test_touching_pairs_matches_the_dilation_criterion(counter):
    """`_touching_pairs` must find exactly the pairs a disk(1) dilation would.

    This is the equivalence the optimization rests on. If disk(1) ever stops
    being the 4-connected cross, this test fails rather than the counts
    silently changing.
    """
    np = pytest.importorskip("numpy")
    ndi = pytest.importorskip("scipy.ndimage")
    from skimage import morphology

    sub = np.zeros((40, 40), int)
    sub[5:15, 5:15] = 1        # touches 2 on its right edge
    sub[5:15, 15:25] = 2
    sub[20:30, 5:15] = 3       # touches nothing (gap of 5 px)
    sub[5:15, 30:38] = 4       # touches nothing

    found = set(counter._touching_pairs(sub))

    brute = set()
    labels = [v for v in np.unique(sub) if v]
    for i, la in enumerate(labels):
        for lb in labels[i + 1:]:
            ra, rb = sub == la, sub == lb
            if (ra & ndi.binary_dilation(rb, morphology.disk(1))).any():
                brute.add((la, lb))

    assert found == brute, f"touching pairs {found} != dilation-adjacent {brute}"
    assert found == {(1, 2)}


def test_split_pass_evaluates_only_touching_pairs(counter):
    """Pair count must grow linearly in sub-labels, not quadratically.

    The partition is built directly rather than through the pipeline, because
    the quantity under test is how many pairs the pass evaluates for a given
    partition, and that should not depend on a thresholding accident. A 12 x 12
    grid of tiles inside one connected component is exactly the pathological
    shape: 144 sub-labels, 10,296 pairs if every pair is compared, but only the
    264 that share an edge actually touch.
    """
    np = pytest.importorskip("numpy")
    ndi = pytest.importorskip("scipy.ndimage")
    from skimage import morphology

    n, tile = 12, 10
    sub = np.zeros((n * tile, n * tile), int)
    for r in range(n):
        for c in range(n):
            sub[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = r * n + c + 1

    k = int(sub.max())
    pairs = counter._touching_pairs(sub)
    all_pairs = k * (k - 1) // 2

    assert k == 144
    # A grid graph has 2*n*(n-1) edges.
    assert len(pairs) == 2 * n * (n - 1) == 264
    assert len(pairs) < all_pairs / 30, (
        f"{len(pairs)} pairs vs {all_pairs} for all-pairs: the adjacency "
        f"shortcut is not in effect")

    # And it is exactly what the dilation criterion would have selected.
    brute = set()
    for a in range(1, k + 1):
        for b in range(a + 1, k + 1):
            ra, rb = sub == a, sub == b
            if (ra & ndi.binary_dilation(rb, morphology.disk(1))).any():
                brute.add((a, b))
    assert set(pairs) == brute
