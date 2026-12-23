"""Unit tests for the measurement core of `cell_annotator`.

Scope: the pure functions above the GUI, which carry no Qt dependency. The four
load-bearing design invariants have their own file, `test_invariants.py`.
"""
import os

import numpy as np
import pytest


# ------------------------------- geometry ---------------------------------- #

def test_polygon_area_of_a_diamond(ca):
    verts = [[100, 60], [140, 100], [100, 140], [60, 100]]
    assert ca.polygon_area(verts) == pytest.approx(3200.0)  # 2 * 40 * 40


def test_polygon_area_is_orientation_independent(ca):
    square = [[0, 0], [10, 0], [10, 10], [0, 10]]
    assert ca.polygon_area(square) == pytest.approx(100.0)
    assert ca.polygon_area(list(reversed(square))) == pytest.approx(100.0)


def test_polygon_area_of_a_degenerate_outline_is_zero(ca):
    assert ca.polygon_area([[0, 0], [1, 1]]) == 0.0


def test_polygon_centroid_of_a_symmetric_shape(ca):
    verts = [[100, 60], [140, 100], [100, 140], [60, 100]]
    cx, cy = ca.polygon_centroid(verts)
    assert cx == pytest.approx(100.0)
    assert cy == pytest.approx(100.0)


def test_polygon_centroid_falls_back_to_the_vertex_mean(ca):
    """A zero-area outline has no area-weighted centroid; the mean is the
    documented fallback rather than a division by zero."""
    collinear = [[0, 0], [5, 0], [10, 0]]
    cx, cy = ca.polygon_centroid(collinear)
    assert cx == pytest.approx(5.0)
    assert cy == pytest.approx(0.0)


def test_rasterized_area_tracks_the_shoelace_area(ca):
    verts = [[100, 60], [140, 100], [100, 140], [60, 100]]
    mask = ca.rasterize_polygon(verts, (200, 200))
    assert abs(mask.sum() - ca.polygon_area(verts)) / ca.polygon_area(verts) < 0.05


def test_rasterize_polygon_rejects_fewer_than_three_vertices(ca):
    assert ca.rasterize_polygon([[1, 1], [2, 2]], (10, 10)).sum() == 0


def test_rasterize_labels_lets_later_ids_win_on_overlap(ca):
    """Documented behaviour, and the reason `empty_label_ids` exists."""
    rois = [
        {"id": 1, "vertices": [[0, 0], [10, 0], [10, 10], [0, 10]]},
        {"id": 2, "vertices": [[5, 5], [15, 5], [15, 15], [5, 15]]},
    ]
    lab = ca.rasterize_labels(rois, (20, 20))
    assert lab[7, 7] == 2
    assert lab[2, 2] == 1
    assert lab.dtype == np.uint16


def test_tile_of_centroid_names_the_containing_box_else_free(ca):
    boxes = [(0, 0, 10, 10), (50, 50, 10, 10)]
    assert ca.tile_of_centroid((5, 5), boxes) == "tile_0"
    assert ca.tile_of_centroid((55, 55), boxes) == "tile_1"
    assert ca.tile_of_centroid((30, 30), boxes) == "free"
    # Half-open on the far edge.
    assert ca.tile_of_centroid((10, 5), boxes) == "free"


# ------------------------------ image loading ------------------------------ #

def test_load_raw_round_trips_a_uint16_frame(ca, tmp_path):
    import tifffile
    arr = (np.arange(64 * 64, dtype=np.uint16).reshape(64, 64) % 4096)
    path = tmp_path / "field_fitc.tiff"
    tifffile.imwrite(str(path), arr)
    loaded = ca.load_raw(str(path))
    assert loaded.dtype == np.uint16
    assert np.array_equal(loaded, arr)


def test_load_raw_refuses_a_multichannel_frame(ca, tmp_path):
    import tifffile
    path = tmp_path / "rgb.tiff"
    tifffile.imwrite(str(path), np.zeros((16, 16, 3), np.uint16))
    with pytest.raises(ValueError, match="single-channel"):
        ca.load_raw(str(path))


def test_load_image_any_keeps_colour_for_display(ca, tmp_path):
    import tifffile
    rgb = tmp_path / "bf_trans.tiff"
    tifffile.imwrite(str(rgb), np.zeros((16, 16, 3), np.uint8))
    arr, is_rgb = ca.load_image_any(str(rgb))
    assert is_rgb is True
    assert arr.shape == (16, 16, 3)

    gray = tmp_path / "gray_trans.tiff"
    tifffile.imwrite(str(gray), np.zeros((16, 16), np.uint16))
    arr, is_rgb = ca.load_image_any(str(gray))
    assert is_rgb is False
    assert arr.ndim == 2


def test_bf_to_gray_uses_rec601_luma(ca):
    px = np.zeros((1, 1, 3), np.uint8)
    px[0, 0] = (255, 0, 0)
    assert ca.bf_to_gray(px)[0, 0] == pytest.approx(0.299 * 255, rel=1e-5)
    px[0, 0] = (0, 255, 0)
    assert ca.bf_to_gray(px)[0, 0] == pytest.approx(0.587 * 255, rel=1e-5)
    # Grayscale passes through untouched.
    g = np.array([[7]], np.uint16)
    assert ca.bf_to_gray(g)[0, 0] == pytest.approx(7.0)


def test_composite_overlay_is_eight_bit_and_clipped(ca):
    bf8 = np.full((8, 8), 200, np.uint8)
    fl8 = np.full((8, 8), 255, np.uint8)
    out = ca.composite_overlay(bf8, fl8, alpha=1.0, tint=(80, 255, 90))
    assert out.dtype == np.uint8
    assert out.shape == (8, 8, 3)
    assert out.max() <= 255


# --------------------------- channel pairing ------------------------------- #

@pytest.mark.parametrize("name,expected", [
    ("T=30min,s1b-eGFP_0016_fitc.tiff", "T=30min,s1b-eGFP_0016_trans.tiff"),
    ("T=30min,s1b-eGFP_0016_trans.tiff", "T=30min,s1b-eGFP_0016_fitc.tiff"),
    ("field_0001.tiff", None),
    ("no_extension_fitc", "no_extension_trans"),
])
def test_bf_partner_name_swaps_the_channel_token(ca, name, expected):
    assert ca.bf_partner_name(name) == expected


def test_bf_partner_path_checks_existence_through_the_injected_hook(ca):
    """`exists` is a parameter precisely so this is testable without a disk."""
    p = os.path.join("some", "dir", "f_fitc.tiff")
    assert ca.bf_partner_path(p, exists=lambda _: True) == os.path.join(
        "some", "dir", "f_trans.tiff")
    assert ca.bf_partner_path(p, exists=lambda _: False) is None
    assert ca.bf_partner_path("no_token.tiff", exists=lambda _: True) is None


def test_estimate_channel_shift_recovers_a_known_offset(ca):
    rng = np.random.default_rng(3)
    base = rng.integers(500, 3000, (256, 256)).astype(np.uint16)
    base = ca.ndi.gaussian_filter(base.astype(np.float32), 3).astype(np.uint16)
    dy, dx = 7, -5
    shifted = np.roll(np.roll(base, dy, axis=0), dx, axis=1)
    out = ca.estimate_channel_shift(base, shifted, max_shift=40, upsample=8)
    got_dy, got_dx = out[0], out[1]
    assert abs(abs(got_dy) - abs(dy)) <= 1
    assert abs(abs(got_dx) - abs(dx)) <= 1


# ---------------------- background surface fitting ------------------------- #

def test_poly2_design_has_the_documented_column_order(ca):
    A = ca.poly2_design([2.0], [3.0])
    assert A.shape == (1, 6)
    assert list(A[0]) == [1.0, 2.0, 3.0, 4.0, 6.0, 9.0]


def test_eval_poly2_reproduces_the_surface_it_was_fitted_to(ca, gradient_field):
    frame, coeffs = gradient_field
    ys, xs = np.mgrid[:256:16, :256:16]
    got = ca.eval_poly2(coeffs, xs.ravel(), ys.ravel())
    assert np.allclose(got, frame[ys.ravel(), xs.ravel()])


def test_poly2_background_recovers_a_clean_illumination_surface(ca, gradient_field):
    frame, coeffs = gradient_field
    no_cells = np.zeros(frame.shape, bool)
    fitted, rmse, n_fit = ca.poly2_background(frame, no_cells, dilate_px=1)
    assert n_fit > 1000
    assert rmse < 1e-6
    centre = ca.eval_poly2(fitted, [128.0], [128.0])[0]
    assert centre == pytest.approx(frame[128, 128], rel=1e-6)


def test_poly2_background_excludes_cells_and_their_halos(ca, gradient_field):
    """A bright cell inside the frame must not lift the fitted background."""
    frame, _ = gradient_field
    cells = np.zeros(frame.shape, bool)
    cells[100:150, 100:150] = True
    contaminated = frame.copy()
    contaminated[100:150, 100:150] += 5000.0

    clean = ca.poly2_background(frame, cells, dilate_px=18)[0]
    masked = ca.poly2_background(contaminated, cells, dilate_px=18)[0]
    at_centre_clean = ca.eval_poly2(clean, [125.0], [125.0])[0]
    at_centre_masked = ca.eval_poly2(masked, [125.0], [125.0])[0]
    assert at_centre_masked == pytest.approx(at_centre_clean, rel=1e-6)


def test_poly2_background_degrades_to_a_flat_median_when_starved(ca):
    """A confluent field leaves too few cell-free pixels to constrain six
    coefficients. The documented guard is a flat plane, not a wild fit."""
    frame = np.full((64, 64), 900.0)
    all_cells = np.ones(frame.shape, bool)
    coeffs, rmse, n_fit = ca.poly2_background(frame, all_cells, dilate_px=1)
    assert n_fit == 0
    assert rmse == 0.0
    assert list(coeffs[1:]) == [0.0] * 5
    assert coeffs[0] == pytest.approx(900.0)


def test_block_percentile_anchors_drops_confluent_tiles(ca):
    """Tiles whose cell-free fraction falls below `min_frac` contribute no
    anchor, because the few surviving pixels sit in cell shadows."""
    frame = np.full((256, 256), 1000.0)
    cellfree = np.ones((256, 256), bool)
    # Make the top-left 128x128 tile 95% covered by cells.
    cellfree[0:128, 0:122] = False
    xs, ys, zs, n_px, n_blocks = ca.block_percentile_anchors(
        frame, cellfree, block=128, pct=10, min_frac=0.25)
    assert n_blocks == 3, "the starved tile is dropped, the other three are kept"
    assert len(xs) == len(ys) == len(zs) == 3
    assert np.allclose(zs, 1000.0)


def test_block_percentile_anchors_tracks_the_floor_not_the_mean(ca):
    """A low percentile is used so that residual diffuse fluorophore and bright
    debris, which only ever push pixels up, cannot drag the surface with them."""
    frame = np.full((128, 128), 1000.0)
    frame[0:32, 0:128] = 9000.0  # unmasked bright debris over a quarter of the tile
    cellfree = np.ones((128, 128), bool)
    _, _, zs, _, _ = ca.block_percentile_anchors(
        frame, cellfree, block=128, pct=10, min_frac=0.25)
    assert zs[0] == pytest.approx(1000.0)
    assert zs[0] < frame.mean()


# --------------------------- per-cell metrics ------------------------------ #

def test_cell_metric_set_subtracts_the_pedestal_before_dividing(ca):
    """Dividing first would leave a spurious pedestal/exposure term in the
    rate, which is the whole reason the order is fixed."""
    m = ca.cell_metric_set(raw_mean=1200.0, bg_surface=1000.0,
                           exposure_ms=100.0, pedestal_dn=50.0)
    assert m["net_local"] == pytest.approx(200.0)
    assert m["net_absolute"] == pytest.approx(1150.0)
    assert m["medium_absolute"] == pytest.approx(950.0)
    assert m["net_absolute_rate"] == pytest.approx(11.5)
    assert m["medium_rate"] == pytest.approx(9.5)
    assert m["pedestal_dn"] == pytest.approx(50.0)


def test_cell_metric_set_rates_are_blank_without_an_exposure(ca):
    for exposure in (0.0, None):
        m = ca.cell_metric_set(1200.0, 1000.0, exposure, pedestal_dn=0.0)
        assert m["net_local"] == pytest.approx(200.0)
        assert not np.isfinite(m["net_local_rate"])
        assert not np.isfinite(m["net_absolute_rate"])


def test_net_local_is_dose_invariant_and_net_absolute_is_not(ca):
    """The documented reason both metrics exist: raising the fluorophore
    concentration lifts cell and medium together, so the local difference
    cancels the dose while the absolute one keeps it."""
    low = ca.cell_metric_set(1200.0, 1000.0, 100.0, pedestal_dn=0.0)
    high = ca.cell_metric_set(2200.0, 2000.0, 100.0, pedestal_dn=0.0)
    assert high["net_local"] == pytest.approx(low["net_local"])
    assert high["net_absolute"] > low["net_absolute"]
    assert high["medium_absolute"] > low["medium_absolute"]


# ------------------------- sub-field sampling ------------------------------ #

def test_usable_region_trims_the_border_off_the_shorter_axis(ca):
    x0, y0, x1, y1 = ca.usable_region((1000, 2000), border_frac=0.12)
    assert (x0, y0) == (120, 120)
    assert (x1, y1) == (2000 - 120, 1000 - 120)


def test_usable_region_never_returns_an_empty_box(ca):
    x0, y0, x1, y1 = ca.usable_region((10, 10), border_frac=0.9)
    assert x1 > x0 and y1 > y0


def test_grid_cells_partitions_the_region_without_gaps(ca):
    region = (0, 0, 300, 300)
    cells = ca.grid_cells(region, 3, 3)
    assert len(cells) == 9
    assert sum((c[2] - c[0]) * (c[3] - c[1]) for c in cells) == 300 * 300


def test_place_origins_are_dispersed_and_non_overlapping(ca):
    rng = np.random.default_rng(0)
    placed = ca.place_origins((2048, 2448), size=256, n_sub=5, rng=rng)
    assert 1 <= len(placed) <= 5
    for i in range(len(placed)):
        for j in range(i + 1, len(placed)):
            (ax, ay, a), (bx, by, b) = placed[i], placed[j]
            separated = (ax + a <= bx or bx + b <= ax
                         or ay + a <= by or by + b <= ay)
            assert separated, "sub-fields must not overlap"


def test_subfield_capacity_reports_the_guaranteed_count_not_a_lucky_one(ca):
    """The draw is stochastic, so the capacity is the minimum over many seeds.
    It can therefore never exceed what a single draw achieves."""
    shape = (2048, 2448)
    cap = ca.subfield_capacity(shape, size=256, n_sub=3, trials=8)
    assert 0 <= cap <= 3
    one_draw = len(ca.place_origins(shape, 256, 3, np.random.default_rng([0, 0])))
    assert cap <= one_draw


def test_crop_field_returns_the_requested_square(ca):
    arr = np.arange(100 * 100, dtype=np.uint16).reshape(100, 100)
    crop = ca.crop_field(arr, 10, 20, 32)
    assert crop.shape == (32, 32)
    assert crop[0, 0] == arr[20, 10]


def test_variance_ratio_needs_two_groups(ca):
    one = [{"subfield_id": "a", "net_mean": 1.0},
           {"subfield_id": "a", "net_mean": 2.0}]
    assert np.isnan(ca._variance_ratio_between_within(one))


def test_variance_ratio_is_infinite_without_within_group_scatter(ca):
    rows = [{"subfield_id": "a", "net_mean": 1.0},
            {"subfield_id": "a", "net_mean": 1.0},
            {"subfield_id": "b", "net_mean": 5.0},
            {"subfield_id": "b", "net_mean": 5.0}]
    assert np.isinf(ca._variance_ratio_between_within(rows))


def test_variance_ratio_is_near_one_when_subfields_agree(ca):
    rng = np.random.default_rng(1)
    rows = [{"subfield_id": f"s{i}", "net_mean": float(v)}
            for i in range(6) for v in rng.normal(100, 10, 40)]
    assert 0.2 < ca._variance_ratio_between_within(rows) < 4.0


# --------------------------- filename metadata ----------------------------- #

def test_parse_field_metadata_on_the_documented_example(ca):
    got = ca.parse_field_metadata("T=30min,S1b-eGFP-500nM-1_0002_fitc")
    assert got["condition"] == "T=30min,S1b-eGFP-500nM-1"
    assert got["concentration_nM"] == 500
    assert got["replicate_id"] == 1
    assert got["timepoint"] == "30min"
    assert got["field_index"] == 2
    assert got["channel"] == "fitc"


@pytest.mark.parametrize("stem,expected_nM", [
    ("ligand-500nM-1_0001_fitc", 500),
    ("ligand-50 nM-1_0001_fitc", 50),
    ("ligand-1uM-1_0001_fitc", 1000),
    ("ligand-1µM-1_0001_fitc", 1000),
    ("ligand-2mM-1_0001_fitc", 2000000),
    ("ligand-noconc-1_0001_fitc", None),
])
def test_concentration_is_normalized_to_nanomolar(ca, stem, expected_nM):
    assert ca.parse_field_metadata(stem)["concentration_nM"] == expected_nM


def test_well_id_is_read_only_from_a_plate_style_token(ca):
    assert ca.parse_field_metadata("plate,A01,ligand_0001_fitc")["well_id"] == "A01"
    assert ca.parse_field_metadata("plate,H12,ligand_0001_fitc")["well_id"] == "H12"
    # Out of range on both axes, so not a well.
    assert ca.parse_field_metadata("plate,J01,ligand_0001_fitc")["well_id"] is None
    assert ca.parse_field_metadata("plate,A13,ligand_0001_fitc")["well_id"] is None


def test_metadata_parse_degrades_instead_of_raising(ca):
    """Documented as a convenience layer, not a schema contract: a miss must
    never raise, because a filename is operator-typed free text."""
    for stem in ("", "nothing-parseable-here", "___", "T=,_"):
        got = ca.parse_field_metadata(stem)
        assert set(got) == {"condition", "concentration_nM", "replicate_id",
                            "well_id", "timepoint", "field_index", "channel"}


def test_condition_strips_only_the_trailing_field_index(ca):
    assert ca.condition_of_field("S1b-eGFP-500nM-1_0003") == "S1b-eGFP-500nM-1"
    assert ca.condition_of_field("S1b-eGFP-500nM-1") == "S1b-eGFP-500nM-1"


def test_discover_conditions_groups_fields_in_capture_order(ca):
    listing = ["cond-a_2", "cond-a_10", "cond-a_1", "cond-b_1", "notafield"]
    got = ca.discover_conditions(
        "exp", exists=lambda _: True, lister=lambda _: listing)
    assert got["cond-a"] == ["cond-a_1", "cond-a_2", "cond-a_10"], \
        "sorted numerically, not lexically"
    assert got["cond-b"] == ["cond-b_1"]
    assert "notafield" not in got


# ------------------------- canvas interaction math ------------------------- #

def test_zoom_is_multiplicative_and_clamped(ca):
    up, _ = ca.zoom_target(2.0, notch_up=True, min_scale=0.1, max_scale=8.0)
    assert up == pytest.approx(2.3)
    down, _ = ca.zoom_target(2.0, notch_up=False, min_scale=0.1, max_scale=8.0)
    assert down == pytest.approx(2.0 / 1.15)
    assert ca.zoom_target(8.0, True, 0.1, 8.0)[0] == pytest.approx(8.0)
    assert ca.zoom_target(0.1, False, 0.1, 8.0)[0] == pytest.approx(0.1)


def test_zoom_snaps_to_one_to_one(ca):
    """1:1 is where the operator judges a true cell edge, so it has to be easy
    to land on."""
    target, snapped = ca.zoom_target(0.95, True, 0.1, 8.0)
    assert snapped is True
    assert target == pytest.approx(1.0)
    # An exact 1.0 view still zooms away freely.
    target, snapped = ca.zoom_target(1.0, True, 0.1, 8.0)
    assert target == pytest.approx(1.15)
    assert snapped is False


def test_roi_cycle_wraps_and_handles_a_missing_current(ca):
    ids = [1, 2, 3]
    assert ca.roi_cycle(ids, 1) == 2
    assert ca.roi_cycle(ids, 3) == 1
    assert ca.roi_cycle(ids, 1, forward=False) == 3
    assert ca.roi_cycle(ids, None) == 1
    assert ca.roi_cycle(ids, None, forward=False) == 3
    assert ca.roi_cycle(ids, 99) == 1
    assert ca.roi_cycle([], 1) is None


def test_label_at_or_near_finds_the_cell_a_near_miss_click_meant(ca,
                                                                 two_cell_label_map):
    lab = two_cell_label_map
    assert ca.label_at_or_near(lab, 20, 20, 5) == 1
    assert ca.label_at_or_near(lab, 70, 70, 5) == 2
    # Just outside cell 1's border, within the search radius.
    assert ca.label_at_or_near(lab, 32, 20, 6) == 1
    # Far from anything.
    assert ca.label_at_or_near(lab, 50, 50, 3) == 0


def test_empty_label_ids_finds_rois_with_no_territory(ca, two_cell_label_map):
    assert ca.empty_label_ids(two_cell_label_map, 2) == []
    assert ca.empty_label_ids(two_cell_label_map, 4) == [3, 4]
    assert ca.empty_label_ids(two_cell_label_map, 0) == []


def test_paint_expand_claims_background_but_never_a_neighbour(ca,
                                                              two_cell_label_map):
    lab = two_cell_label_map.copy()
    before_two = int((lab == 2).sum())
    ca.paint_expand(lab, 1, 55, 55, 30)
    assert int((lab == 2).sum()) == before_two, "cell 2 must keep every pixel"
    assert int((lab == 1).sum()) > int((two_cell_label_map == 1).sum())


# ------------------------------ persistence -------------------------------- #

def test_annotations_round_trip_vertices_exactly(ca, tmp_path):
    verts = [[100.5, 60.25], [140.0, 100.0], [100.0, 140.0], [60.0, 100.0]]
    roi = {"id": 1, "vertices": verts, "centroid": ca.polygon_centroid(verts),
           "area_px": ca.polygon_area(verts), "flag": None, "notes": "",
           "mode": "free", "timestamp": "2026-12-23T00:00:00"}
    sidecar = ca.build_sidecar(
        {"path": "<synthetic>", "filename": "<synthetic>", "filesize": 0,
         "sha1": "", "shape": [200, 200], "dtype": "uint16"},
        {"black": 0, "white": 4095, "gamma": 1.0, "auto_init": [0, 4095]},
        {"seed": 0, "K": 4, "box_side": 32, "boxes": []},
        [roi])
    json_path, label_path = ca.save_annotations(
        str(tmp_path), "roundtrip", sidecar, (200, 200))
    reloaded = ca.load_annotations(json_path)
    assert reloaded["rois"][0]["vertices"] == verts
    assert reloaded["source"]["shape"] == [200, 200]
    assert os.path.exists(label_path)


def test_file_hashes_identify_the_exact_measured_file(ca, tmp_path):
    p = tmp_path / "frame.bin"
    p.write_bytes(b"chromecut")
    first = ca.file_sha256(str(p))
    assert first is not None and len(first) == 64
    assert ca.sha1_of_file(str(p)) is not None
    p.write_bytes(b"chromecut ")
    assert ca.file_sha256(str(p)) != first
    assert ca.file_sha256(str(tmp_path / "absent.bin")) is None


def test_tool_sha_pins_the_source_that_wrote_a_row(ca):
    sha = ca.tool_git_sha()
    assert sha.startswith("src:")
    assert len(sha) == len("src:") + 12
    assert sha == ca.tool_git_sha(), "must be stable within a run"


def test_schema_version_is_declared(ca):
    assert ca.SCHEMA_VERSION == "chromecut-percell-5"
    assert ca.SUBFIELD_SCHEMA_VERSION == "chromecut-subfield-2"


# --------------------------- installed-copy paths -------------------------- #

def test_output_root_follows_the_chromecut_home_override(ca, tmp_path, monkeypatch):
    """Installed into site-packages, SCRIPT_DIR is the wrong place to write a
    results tree and is often read-only."""
    monkeypatch.setenv("CHROMECUT_HOME", str(tmp_path))
    assert ca._resolve_base_dir() == os.path.abspath(str(tmp_path))
    monkeypatch.delenv("CHROMECUT_HOME")
    assert ca._resolve_base_dir() == ca.SCRIPT_DIR


# ------------------------- detection and outlining ------------------------- #

def test_auto_outline_hugs_a_synthetic_disc(ca, disc_field):
    field, cx, cy, r = disc_field
    outline = ca.auto_outline(field, cx, cy, max_radius=60, sensitivity=0.5,
                              close_px=3)
    assert outline is not None and len(outline) >= 8
    verts = np.asarray(outline)
    assert abs(verts[:, 0].mean() - cx) < 3
    assert abs(verts[:, 1].mean() - cy) < 3
    assert 0.85 < ca.polygon_area(outline) / (np.pi * r * r) < 1.15


def test_auto_outline_finds_nothing_on_dark_background(ca, disc_field):
    field, _, _, _ = disc_field
    assert ca.auto_outline(field, 5, 5, max_radius=40) is None


def test_lowering_the_seed_floor_admits_more_puncta(ca, disc_field):
    field, cx, cy, _ = disc_field
    box = [[cx - 60, cy - 60], [cx + 60, cy - 60],
           [cx + 60, cy + 60], [cx - 60, cy + 60]]
    med = float(np.median(field[cy - 60:cy + 60, cx - 60:cx + 60]))
    high = ca.detect_puncta(field, box, field.shape, seed_intensity=med * 3.0,
                            grow_frac=0.5, min_area=2)
    low = ca.detect_puncta(field, box, field.shape, seed_intensity=med * 1.1,
                           grow_frac=0.5, min_area=2)
    assert low["n_seeds"] >= high["n_seeds"]
    assert 0.0 <= low["patch_area_frac"] <= 1.0


def test_eroding_the_border_shrinks_the_usable_cell_area(ca, disc_field):
    field, cx, cy, _ = disc_field
    box = [[cx - 60, cy - 60], [cx + 60, cy - 60],
           [cx + 60, cy + 60], [cx - 60, cy + 60]]
    med = float(np.median(field[cy - 60:cy + 60, cx - 60:cx + 60]))
    plain = ca.detect_puncta(field, box, field.shape, seed_intensity=med * 1.1,
                             grow_frac=0.5, min_area=2)
    eroded = ca.detect_puncta(field, box, field.shape, seed_intensity=med * 1.1,
                              grow_frac=0.5, min_area=2, erode_px=5)
    assert eroded["cell_area"] < plain["cell_area"]


def test_detect_cells_bf_finds_seeded_blobs(ca):
    bf = np.full((300, 300), 220, np.float32)
    for (y, x) in [(80, 80), (80, 200), (200, 80), (200, 200)]:
        ry, rx = np.ogrid[:300, :300]
        bf[(ry - y) ** 2 + (rx - x) ** 2 <= 20 ** 2] = 60
    points = ca.detect_cells_bf(bf, min_distance=18, sensitivity=0.5)
    assert len(points) >= 3
