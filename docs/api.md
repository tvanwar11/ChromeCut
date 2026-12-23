# ChromeCut API reference

The measurement core of `cell_annotator`: the functions above `_run_gui` that
carry no Qt dependency and can be called from a script or a notebook without a
display. The GUI below that line is an application, not an API, and is not
documented here.

Every output shown below was produced by running the call as written, against
the synthetic frame defined in [Example frame](#example-frame), on Python 3.10,
NumPy 2.0.2, scikit-image 0.25.2, tifffile 2025.5.10. They are transcripts, not
illustrations. Reproduce them with:

```
python -m pytest tests/ -q        # the same contracts, as assertions
```

- [Example frame](#example-frame)
- [Loading and display](#loading-and-display)
- [Geometry](#geometry)
- [Channel pairing](#channel-pairing)
- [Background estimation](#background-estimation)
- [Per-cell measurement](#per-cell-measurement)
- [Sub-field sampling](#sub-field-sampling)
- [Filename metadata](#filename-metadata)
- [Label-map editing](#label-map-editing)
- [Canvas interaction math](#canvas-interaction-math)
- [Persistence and provenance](#persistence-and-provenance)
- [Where ChromeCut writes](#where-chromecut-writes)

---

## Example frame

```python
import numpy as np
import cell_annotator as ca

raw = np.full((240, 240), 800, np.uint16)
ry, rx = np.ogrid[:240, :240]
raw[(ry - 120) ** 2 + (rx - 120) ** 2 <= 35 ** 2] = 3000   # one disc, r = 35

label_map = np.zeros(raw.shape, np.int32)
label_map[(ry - 120) ** 2 + (rx - 120) ** 2 <= 35 ** 2] = 1
```

A flat floor at 800 DN with one bright disc at 3000 DN. Floor and signal are
known exactly, so every number below can be checked by hand.

---

## Loading and display

### `load_raw(path) -> ndarray[uint16]`

Loads a single-page TIFF as a 2-D `uint16` array. Squeezes a singleton axis;
raises `ValueError` on anything that is still not 2-D after squeezing, because a
multichannel frame has no single intensity to measure.

```python
>>> ca.load_raw("field_fitc.tiff").dtype
dtype('uint16')
>>> ca.load_raw("rgb.tiff")
ValueError: expected 2-D single-channel image, got shape (16, 16, 3)
```

### `load_image_any(path) -> (ndarray, bool)`

Loads a TIFF **for display or counting** and keeps color, because a
transmitted-light capture may be full color. Returns `(array, is_rgb)`. RGBA is
reduced to RGB. Never used for fluorescence measurement.

### `bf_to_gray(arr) -> ndarray[float32]`

Collapses a brightfield array to 2-D intensity. RGB becomes Rec. 601 luma;
grayscale passes through.

```python
>>> ca.bf_to_gray(np.array([[[255, 0, 0]]], np.uint8))[0, 0]
76.245        # 0.299 * 255
```

### `auto_levels(raw, plow=1.0, phigh=99.5) -> (int, int)`

Percentile display window. The high value is forced at least one above the low
so a flat frame cannot produce a zero-width window.

```python
>>> ca.auto_levels(raw)
(800, 3000)
```

### `compute_display(raw, black, white, gamma) -> ndarray[uint8]`

**Display only. Never saved, never measured on.**

```
disp = clip((raw - black) / (white - black), 0, 1) ** gamma  ->  uint8
```

```python
>>> d = ca.compute_display(raw, 800, 3000, 0.7)
>>> d.dtype, d.shape, int(d.min()), int(d.max())
(dtype('uint8'), (240, 240), 0, 255)
```

This is the display firewall. The accepted levels are stored in the sidecar as
an audit record of what was on screen while tracing, and nothing else reads
them. See `tests/test_invariants.py::test_measurement_is_identical_under_any_display_setting`.

### `composite_overlay(bf8, fl8, alpha=0.6, tint=(80, 255, 90)) -> ndarray[uint8]`

RGB8 composite of a grayscale brightfield base with additive tinted
fluorescence, clipped to 255. Display only.

---

## Geometry

### `polygon_area(vertices) -> float`

Shoelace area in px² for `[[x, y], ...]`. Orientation-independent. Returns `0.0`
for fewer than three vertices.

```python
>>> ca.polygon_area([[100, 60], [140, 100], [100, 140], [60, 100]])
3200.0        # a diamond: 2 * 40 * 40
```

### `polygon_centroid(vertices) -> [float, float]`

Area-weighted centroid `[cx, cy]`. Falls back to the vertex mean when the
outline is degenerate, rather than dividing by a zero area.

```python
>>> ca.polygon_centroid([[100, 60], [140, 100], [100, 140], [60, 100]])
[100.0, 100.0]
>>> ca.polygon_centroid([[0, 0], [5, 0], [10, 0]])     # collinear
[5.0, 0.0]
```

### `rasterize_polygon(vertices, shape) -> ndarray[bool]`

Boolean mask of one closed polygon. Fewer than three vertices gives an all-false
mask.

### `rasterize_labels(rois, shape) -> ndarray[uint16]`

Label image, 0 for background and the ROI `id` per pixel. **Later ids win on
overlap.** That is why `empty_label_ids` exists: a marker dropped on an
already-claimed cell can end with no territory at all.

### `tile_of_centroid(centroid, boxes) -> str`

`"tile_<i>"` if the centroid falls inside box `i`, else `"free"`. Boxes are
half-open on the far edge.

### `generate_tiles(shape, k, seed, area_frac=1/50) -> (boxes, side)`

`k` randomly placed square sampling tiles and their side length.

---

## Channel pairing

A `_fitc` capture and its `_trans` partner are the same field on the same
camera, so they are already pixel-registered. The overlay is a visual match
check, not a registration problem; `estimate_channel_shift` exists for the
residual.

### `bf_partner_name(name) -> str | None`

Pure string logic: swaps `_fitc` and `_trans`. Existence is the caller's problem.

```python
>>> ca.bf_partner_name("T=30min,s1b-eGFP_0016_fitc.tiff")
'T=30min,s1b-eGFP_0016_trans.tiff'
>>> ca.bf_partner_name("field_0001.tiff") is None
True
```

### `bf_partner_path(path, exists=os.path.exists) -> str | None`

The partner's absolute path, or `None` when the filename has no channel token or
the file is absent. `exists` is injectable so the logic is testable without a
disk.

### `estimate_channel_shift(fitc, trans, max_shift=40, upsample=8)`

Phase cross-correlation between the two channels. A shift beyond `max_shift` is
rejected as a registration failure and treated as zero; the applied shift and
the correlation response are recorded per cell.

### `detect_cells_bf(bf, min_distance=18, sensitivity=0.5, smooth=2.0, bg_sigma=25.0)`

Cell centroids from the transmitted-light channel without Cellpose.

### `cellpose_available() -> bool`, `cellpose_version() -> str`

Whether the optional dependency is importable, and which version. The version is
recorded with every segmentation so a run is reproducible against the exact
model code.

```python
>>> ca.cellpose_available()
True
>>> ca.cellpose_version()
'3.1.1.2'
```

### `detect_cells_cellpose_labeled(bf, diameter=0.0, ...)`

Cellpose masks plus the label image. Requires the `segmentation` extra.

### `masks_to_centroids(masks)`

Pure: label image to centroid list. No model needed, so it is testable without
Cellpose installed.

---

## Background estimation

Background is modeled as an illumination **surface**, not a scalar, because
diffuse fluorophore in the medium varies smoothly across the frame and is not
cellular uptake.

### `poly2_design(xs, ys) -> ndarray`

Design matrix columns `[1, x, y, x², xy, y²]`, which is the coefficient order
every other function here uses.

```python
>>> list(ca.poly2_design([2.0], [3.0])[0])
[1.0, 2.0, 3.0, 4.0, 6.0, 9.0]
```

### `eval_poly2(coeffs, xs, ys) -> ndarray`

Evaluates the fitted surface at coordinate arrays.

### `poly2_background(fl_raw, cells_mask, dilate_px=18, max_fit_px=40000, seed=0)`

Returns `(coeffs, rmse, n_fit_px)`. Background is every pixel **not** within
`dilate_px` of a detected cell, so cell halos never enter the fit.

Documented guard: with fewer than six surviving pixels the fit degrades to a
flat plane at the background median rather than producing an unconstrained
surface.

```python
>>> coeffs, rmse, n_fit = ca.poly2_background(
...     np.full((64, 64), 900.0), np.ones((64, 64), bool), dilate_px=1)
>>> n_fit, rmse, list(coeffs)
(0, 0.0, [900.0, 0.0, 0.0, 0.0, 0.0, 0.0])
```

### `block_percentile_anchors(fl_raw, cellfree, block=128, pct=10, min_frac=0.25, min_px=8)`

Returns `(xs, ys, zs, n_px_used, n_blocks)`. One anchor per `block`-px tile, at
the tile center, carrying the `pct`-th percentile of that tile's cell-free
pixels.

A low percentile rather than a mean, because residual diffuse fluorophore and
unmasked debris only ever push pixels **up**: least squares over every cell-free
pixel is dragged upward by exactly the signal being measured. Tiles whose
cell-free fraction falls below `min_frac` are dropped, since the few survivors
in a confluent tile sit in cell shadows.

### `poly2_background_full_frame(fl_raw, cells_mask, dilate_px=18, block=128, ...)`

The primary estimator. Fits on the **whole frame**, in normalized coordinates,
with a guarded fit that demotes to first or zeroth order if the quadratic
overshoots the anchor span, then level-corrects the constant term using trimmed
residuals. Returns `(coeffs, meta)`, where `meta` records what was actually
done:

```python
{'bg_fit_scope': 'full_frame_flat_fallback', 'n_cellfree_px_used': 49535,
 'n_blocks_used': 4, 'bg_block_px': 128, 'bg_percentile': 10.0,
 'bg_dilate_px': 18, 'bg_order': 0, 'bg_residual_rms': 0.0}
```

On the 240 × 240 example frame only four blocks survive, so the order drops to
0 and the scope is reported as `full_frame_flat_fallback`. **That is the point:
the demotion is in the record, not hidden.** On a real 2048 × 2448 field the
scope reads `full_frame` with `bg_order: 2`.

### `manual_background_stats(fl_raw, polygons) -> dict | None`

Background from operator-drawn cell-free regions, read on raw pixels.
Deliberately a **constant**: three regions cannot constrain six coefficients.
The between-region spread is reported rather than smoothed away, because a large
spread is exactly the evidence that the field has structure a constant cannot
carry.

Returns `None` when no region has any pixels, so an undrawn field stays
distinguishable from one whose background genuinely measured zero.

```python
>>> f = np.zeros((100, 100)); f[0:10, 0:10] = 100.; f[0:10, 50:60] = 300.
>>> ca.manual_background_stats(f, [[(0,0),(9,0),(9,9),(0,9)],
...                                [(50,0),(59,0),(59,9),(50,9)]])
{'bg_manual': 200.0, 'per_region_median': [100.0, 300.0], 'region_spread': 200.0,
 'region_area_px': [100, 100], 'n_regions': 2, 'n_px': 200}
```

---

## Per-cell measurement

### `cell_metric_set(raw_mean, bg_surface, exposure_ms, pedestal_dn=PEDESTAL_DN) -> dict`

Both intensity bases for one cell, plus exposure-independent rates.

| Key | Meaning |
|---|---|
| `net_local` | cell − background surface at the centroid. Keeps spatial specificity, but is dose-invariant by construction. |
| `net_absolute` | cell − camera pedestal. Referenced to a fixed floor, so it retains the dose signal. The titration axis. |
| `medium_absolute` | the background surface itself, minus pedestal, so the medium's own dose response is on the record. |
| `*_rate` | the above divided by exposure, in DN ms⁻¹. |

The pedestal is exposure-independent, so it is subtracted **before** dividing;
dividing first would leave a spurious P/exposure term in the rate.

```python
>>> ca.cell_metric_set(raw_mean=1200.0, bg_surface=1000.0,
...                    exposure_ms=100.0, pedestal_dn=50.0)
{'net_local': 200.0, 'net_absolute': 1150.0, 'bg_surface_value': 1000.0,
 'medium_absolute': 950.0, 'pedestal_dn': 50.0,
 'net_local_rate': 2.0, 'net_absolute_rate': 11.5, 'medium_rate': 9.5}
```

With `exposure_ms` of `0` or `None` every `*_rate` is `nan`, never `0`.

### `integrate_cells(fl_raw, label_map, n_cells, black, exposure_ms, ...) -> tuple`

The main measurement. Returns
`(per_cell, field_bg_median, field_total_net, field_total_net_per_ms, n_detectable, bg_meta)`.

Pixel membership comes from the display-independent label map; every intensity
is summed on the raw 16-bit data.

```python
>>> rows, field_bg, total, total_ms, n_det, meta = ca.integrate_cells(
...     raw, label_map, 1, black=800, exposure_ms=100.0, positive_ids={1})
>>> rows[0]
{'area': 3853, 'mean': 3000.0, 'cell_median': 3000.0, 'cell_max': 3000.0,
 'n_sat_px': 0, 'frac_saturated': 0.0,
 'bg_value_used': 800.0, 'bg_method': 'poly2_surface',
 'bg_annulus_median': 800.0, 'annulus_disagreement': False,
 'integrated_raw': 11559000.0, 'net_sum': 8476600.0, 'net_mean': 2200.0,
 'net_mean_per_ms_provisional': 22.0, 'n_sig_px': 3853,
 'detectable': True, 'positive_call': 'manual', 'touches_border': False,
 'qc_pass_intensity': True, 'qc_pass_proportion': True,
 'net_local': 2200.0, 'net_absolute': 3000.0, 'bg_surface_value': 800.0,
 'medium_absolute': 800.0, 'net_local_rate': 22.0, ...}
>>> field_bg, n_det
(800.0, 1)
```

Checks by hand: 3000 − 800 = 2200 DN net; 2200 / 100 ms = 22 DN ms⁻¹.

Key arguments:

- **`bg_surface` and `crop_origin`** — pass coefficients fitted on the *whole*
  field plus the crop's origin. A surface fitted inside a small window has too
  few cell-free pixels to constrain six coefficients and diverges badly on
  confluent fields.
- **`positive_ids`** — the set of label ids the **operator** scored positive.
  Positivity is never inferred from intensity. `None` leaves every cell
  unscored, and `positive_call` reads `"unscored"` rather than reporting zero
  positives.
- **`manual_bg`** — a float, the operator's own background constant. Recorded
  alongside the automatic surface as `bg_manual`, `net_local_manual`,
  `net_local_manual_rate`. **It never replaces `net_local`.** With no manual
  background the twin columns are `nan`, not `0`.
- **`black`** — retained only for `n_sig_px`, a deliberately display-dependent
  diagnostic. It touches no measured column.

QC columns, which flag rather than delete:

| Column | Fails on |
|---|---|
| `touches_border` | the cell is clipped by the analysis window, so its area is unreliable |
| `frac_saturated`, `cell_max` | pixels at `SAT_LEVEL` (4095 DN) |
| `qc_pass_intensity` | either of the above |
| `qc_pass_proportion` | clipping only; a saturated cell is still unambiguously positive |
| `annulus_disagreement` | the surface and the local annulus median differ by more than twice the annulus MAD |

A cell with zero area (first-claim-wins left it no territory) reports `nan`, not
`0`, in every intensity column.

### `metric_cells(row) -> list[str]`

The `METRIC_COLUMNS` values of one row, CSV-formatted in header order: three
decimals for a value, six for a rate, and **an empty string for anything
non-finite**. A zero there would read downstream as a measurement of zero.

```python
>>> ca.metric_cells({k: float("nan") for k in ca.METRIC_COLUMNS})
['', '', '', '', '', '', '', '']
```

### `empty_label_ids(label_map, n_cells) -> list[int]`

Ids in `1..n_cells` owning zero pixels. Reject these before measuring, not
downstream, because they measure as area 0 / mean `nan` and poison any pooled
mean they reach.

### `measure_subfield(fl_crop, label_map, n_cells, x0, y0, exposure_ms, ...)`

The sub-field path, using the same primary background estimator as
`integrate_cells` so the two paths produce comparable numbers from identical
pixels.

### `sample_replicate(fitc_path, trans_path=None, out_dir=None, n_subfields=5, min_cells=10, size=512, ...)`

The headless stratified-sampling pipeline behind `--sample-replicate`. Segments,
places sub-fields, measures, and writes the full output set described in the
README.

---

## Sub-field sampling

Cells are not measured over the whole frame, to avoid biased selection of bright
regions.

### `usable_region(shape, border_frac=0.12) -> (x0, y0, x1, y1)`

The frame with a border of `border_frac` × the **shorter** dimension removed on
every side, dropping the meniscus-curved rim where density and focus are
unreliable. Never returns an empty box.

```python
>>> ca.usable_region((2048, 2448))
(246, 246, 2202, 1802)
```

### `grid_cells(region, nx=3, ny=3) -> list[tuple]`

Row-major partition into strata for dispersed sampling.

```python
>>> ca.grid_cells(ca.usable_region((2048, 2448)))[0]
(246, 246, 898, 765)
```

### `place_origins(shape, size, n_sub, rng, border_frac=0.12) -> list[(x0, y0, side)]`

Up to `n_sub` dispersed, non-overlapping origins, one per stratum, in random
stratum order. **May return fewer than `n_sub`** when the squares cannot be
packed.

```python
>>> ca.place_origins((2048, 2448), 512, 5, np.random.default_rng(0))
[(969, 769, 512), (1686, 770, 512), (1639, 250, 512), (324, 1290, 512), (285, 770, 512)]
```

### `subfield_capacity(shape, size, n_sub=3, border_frac=0.12, trials=64) -> int`

The **minimum** over many seeds, which is the count actually guaranteed rather
than a lucky best case.

```python
>>> ca.subfield_capacity((2048, 2448), 512, 3, trials=16)
3
```

### `max_subfield_size(shape, n_sub=3, border_frac=0.12, trials=64, step=32) -> int`

Largest side length that still seats `n_sub` sub-fields.

### `crop_field(arr, x0, y0, side) -> ndarray`

Full-resolution square crop. No resampling.

### `_variance_ratio_between_within(rows) -> float`

One-way ANOVA F ratio of per-cell `net_mean` across sub-fields, as a
sampling-adequacy diagnostic. High means the sub-fields disagree relative to
cell-to-cell scatter, so more sub-fields would help; about 1 means the chosen
count already captures the spread. `nan` with fewer than two groups, `inf` with
no within-group scatter.

---

## Filename metadata

### `parse_field_metadata(stem) -> dict`

Best-effort parse of acquisition-time factors out of a filename stem. **A
convenience layer, not a schema contract:** every field degrades to `None` or
`''` when the pattern is absent, and a miss never raises, because the filename
is operator-typed free text.

```python
>>> ca.parse_field_metadata("T=30min,S1b-eGFP-500nM-1_0002_fitc")
{'condition': 'T=30min,S1b-eGFP-500nM-1', 'concentration_nM': 500,
 'replicate_id': 1, 'well_id': None, 'timepoint': '30min',
 'field_index': 2, 'channel': 'fitc'}
```

Concentration is normalized to nM: `1uM` and `1µM` both give `1000`, `2mM`
gives `2000000`. `well_id` is read only from a plate-style token in A01–H12.

### `condition_of_field(field_name) -> str`

Strips the trailing field index only.

```python
>>> ca.condition_of_field("S1b-eGFP-500nM-1_0003")
'S1b-eGFP-500nM-1'
```

### `discover_conditions(exp_dir, exists=os.path.isdir, lister=os.listdir) -> dict`

Maps condition to its ordered field folders, sorted by **numeric** index so the
series runs in capture order. Both filesystem calls are injectable.

### `extract_acquisition_metadata(path) -> dict`

Exposure, gain and pixel size from the vendor metadata in the TIFF
`UserComment` EXIF tag, so no acquisition parameter is entered by hand. Without
it, intensities are reported in raw DN rather than DN ms⁻¹.

### `flat_series_members(image_path, lister=os.listdir)`, `next_series_member(members, current_path)`

Ordered traversal of a flat folder of fields.

---

## Label-map editing

### `build_cell_label_map(shape, masks_label, points, is_manual, synth_radius, ...)`

Builds the per-cell territory map from Cellpose masks plus manually placed
markers. **First claim wins**, which is what can leave an id with no territory;
see `empty_label_ids`.

### `label_at_or_near(label_map, cx, cy, search_r) -> int`

The cell id under a point, or the nearest non-background id within `search_r`,
else `0`. This is how a click just outside a border still edits the cell the
operator meant.

### `paint_expand(label_map, cid, cx, cy, brush_r)`

Grows cell `cid` into **background pixels only**. Never steals from a neighbor,
so overlaps stay where the two borders already met. Edits in place and returns
the map.

### `paint_remove(label_map, cid, cx, cy, brush_r)`

The inverse.

### `label_map_to_polygons(label_map, n_cells, x0=0, y0=0)`

Contours for display or export, offset into frame coordinates.

### `shift_label_map(label_map, dy, dx)`

Applies the channel registration shift to the label map.

---

## Canvas interaction math

Pure, GUI-free, and therefore testable.

### `zoom_target(cur_scale, notch_up, min_scale, max_scale, factor=1.15, snap_ratio=0.08) -> (float, bool)`

Multiplicative zoom clamped to the range, snapping exactly to 1.0 when a step
crosses it or lands within `snap_ratio`. 1:1 is where the operator judges a true
cell edge, so it has to be easy to hit; an exact 1.0 view still zooms away
freely.

```python
>>> ca.zoom_target(0.95, True, 0.1, 8.0)
(1.0, True)
>>> ca.zoom_target(2.0, True, 0.1, 8.0)
(2.3, False)
```

### `roi_cycle(ids, current_id, forward=True) -> int | None`

Next id when Tab-cycling. Wraps; starts at the first or last when `current_id`
is absent or `None`; returns `None` only for an empty list.

```python
>>> ca.roi_cycle([1, 2, 3], 3)
1
>>> ca.roi_cycle([1, 2, 3], None, forward=False)
3
```

### `edge_pan_delta(cx, cy, w, h, margin=40, max_speed=28)`

Auto-pan vector when the cursor nears a viewport edge during a drag.

---

## Persistence and provenance

### `build_sidecar(source, levels, tiles, rois) -> dict`

Assembles the annotation sidecar: source identity and hash, the accepted display
levels as an audit record, the sampling tiles, and the ROIs.

### `save_annotations(out_dir, stem, sidecar, shape) -> (json_path, label_path)`

Writes the sidecar JSON and a `uint16` label TIFF. Vertices round-trip exactly,
including sub-pixel coordinates.

### `load_annotations(json_path) -> dict`

Reads a sidecar back so a field can be reopened and re-scored.

### `file_sha256(path) -> str | None`

Content hash of a raw image, so a persisted ROI bundle can prove which exact
acquisition file it was measured from even after files move or are renamed.
Returns `None` rather than raising when the file is unreadable.

### `sha1_of_file(path, chunk=1048576) -> str`

The sidecar's `source.sha1`.

### `tool_git_sha() -> str`

Short identity of the acquisition code, as `src:` plus 12 hex characters of a
SHA-1 over this source file. A content hash rather than the git commit, so a row
stays traceable to the exact source that wrote it even when the measurement was
made from a working tree with uncommitted edits.

### Schema constants

```python
>>> ca.SCHEMA_VERSION, ca.SUBFIELD_SCHEMA_VERSION
('chromecut-percell-5', 'chromecut-subfield-2')
>>> ca.SAT_LEVEL, ca.PEDESTAL_DN
(4095, 0.0)
```

`PEDESTAL_DN` is **not yet measured**: no dark frame exists for the instrument
these datasets came from. The source header records the bound that was
established instead (0 ≤ P < 482 DN, with 0 the best point estimate available)
and every row carries the value used, so the data can be re-derived once a dark
frame is shot. Bump `SCHEMA_VERSION` whenever a column set or a column's meaning
changes; see [CHANGELOG.md](../CHANGELOG.md) for the two earlier breaks.

---

## Where ChromeCut writes

`BASE_DIR` is the root for results and for experiment-folder discovery,
resolved once at import by `_resolve_base_dir()`:

1. `$CHROMECUT_HOME`, if set.
2. The source folder, if writable — the run-from-a-clone case, unchanged from
   version 1.0.0.
3. The current working directory.

Step 3 matters once ChromeCut is installed: the source folder is then inside
`site-packages`, which is the wrong place for a results tree and is often
read-only.

```
export CHROMECUT_HOME=/data/imaging/chromecut      # Linux, macOS
setx CHROMECUT_HOME "D:\imaging\chromecut"         # Windows
```
