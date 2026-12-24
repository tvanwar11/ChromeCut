# Changelog

Notable changes to ChromeCut. Versions follow [semantic versioning](https://semver.org/),
with one project-specific rule: **a change to the meaning of a per-cell CSV
column is a breaking change**, whatever else it touches, and it bumps
`SCHEMA_VERSION` as well. Rows written under different schema versions must not
be pooled on a changed column.

## [Unreleased]

### Added

- `pyproject.toml`. ChromeCut is now `pip install`able, with console scripts
  `chromecut` (the annotator GUI) and `chromecut-count` (the object counter).
  Optional extras: `segmentation` for cellpose and torch, `dev` for pytest.
- `tests/`, a pytest suite of 103 tests. `test_invariants.py` defends the four
  design invariants in the README by name; `test_core.py` covers the measurement
  core function by function; `test_counter.py` covers the object counter;
  `test_selftest.py` runs the pre-existing `--selftest` assertions under pytest
  so continuous integration covers them; `test_gui_smoke.py` runs the offscreen
  GUI scoring check.
- Continuous integration (`.github/workflows/tests.yml`): Linux and Windows,
  Python 3.9 to 3.12, plus a job that installs *without* cellpose and torch so
  the README's promise that ChromeCut runs without them stays true.
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md` and this changelog.
- Jason L. Rasgon added as second author in `CITATION.cff` and the software paper.
- `docs/api.md`, documenting the measurement core with worked inputs and outputs.
- `CHROMECUT_HOME` environment variable, which sets where ChromeCut writes
  results and looks for experiment folders.
- `examples/`, one real field pair (Vero cells, S1B-eGFP at 500 nM, 10x, 425 ms)
  with a README whose acquisition table was read back out of the TIFF metadata.
  Full frames rather than crops, because the background surface is fitted to the
  whole frame by design.

### Fixed

- **`chromecut_counter` did not finish on a confluent field.** The diagnostic
  split pass compared every *pair* of watershed sub-labels inside a connected
  component, dilating over that component's whole bounding box each time. On a
  2448 x 2048 field at 57% foreground, one component covered 4.96 million pixels
  and held 141 sub-labels: 9,870 pairs and roughly 49 billion pixel operations
  for a single frame, which did not complete in 30 minutes. Non-adjacent pairs
  were always discarded afterwards by the `cut.sum() < 3` test, so none of that
  work could change a result. The pass now enumerates touching pairs first and
  works inside each pair's own bounding box. The same field completes in 27.5 s.
  **No reported number changes**: old and new agree exactly on the split label
  image, the counts, the valley and ridge tallies and every per-cut record,
  verified on synthetic fixtures and on real crops up to 800 x 800, where the
  old path was already 6x slower.
- `requirements.txt` did not list `pandas`, which `chromecut_counter.py` imports.
  Anyone who installed by following the README could not run the counter.
- An installed copy wrote its results tree next to the installed module, inside
  `site-packages`, because the output root was derived from the source file's
  location. The root now resolves to `$CHROMECUT_HOME`, else the source folder
  when it is writable (unchanged for a run from a clone), else the current
  working directory.
- Two hard-coded input paths still named the old image folder
  `July21-2026-colorful_patterns` rather than `2026-07-21_uptake-timecourse`.
- A stale comment in the schema block stated the project was not under version
  control.

### Known risks in newer dependencies

- **scikit-image 0.26.0 deprecates `remove_small_objects(min_size=...)` in favor
  of `max_size`, and the new threshold removes objects smaller than *or equal
  to* its value.** `chromecut_counter` passes `min_area` positionally, so it
  still runs, but on the day that deprecation becomes a removal the counter
  changes behavior at exactly the boundary: an object of area 150 px is kept
  today and would be dropped under the new semantics. Anything at the frozen
  150 px debris floor is therefore version-sensitive. Pin scikit-image or
  migrate deliberately; do not let this change arrive by itself in a
  dependency bump, because it moves a reported count.
- scikit-image 0.26.0 also drops Python 3.10, and 0.25.0 dropped 3.9. The
  declared floor of 3.9 therefore means older scikit-image on those
  interpreters.
- The GUI smoke test now probes whether Qt can start under the `offscreen`
  platform before asserting anything, and skips with a reason if it cannot.
  PyQt5 5.15.12 from PyPI aborts a bare `QApplication([])` with 0xC0000005 on
  Windows, where 5.15.11 from conda-forge does not. That is a Qt build problem
  rather than a ChromeCut one, and conflating the two would have made the test
  suite report a crash ChromeCut cannot cause.

### Unchanged on purpose

- No measurement changed. Every number ChromeCut reports for a given image and
  delineation is bit-for-bit what version 1.0.0 reported, which is why
  `SCHEMA_VERSION` stays at `chromecut-percell-5`.

## [1.0.0] — 2026-09-05

First public release. Archived at <https://doi.org/10.5281/zenodo.22348597>
(version) under concept DOI <https://doi.org/10.5281/zenodo.22348596>.

- Interactive per-cell fluorescence quantification for paired widefield
  fluorescence and transmitted-light frames.
- Display firewall: every measurement reads the raw 16-bit frame; the
  display-scaled 8-bit image is never measured.
- Background as a second-order illumination surface fitted to block-percentile
  anchors in a cell-free mask, with a local annulus median kept as an
  independent cross-check and an operator-drawn constant recorded as a third
  column rather than a substitute.
- Operator-scored positivity, with unscored cells serialized blank rather than
  as negative.
- QC flags for border contact and saturation, which mark cells rather than
  remove them.
- Replication kept distinct at cell, sub-field and image level.
- `chromecut_counter.py`, a standalone object counter whose headline number is
  resolved connected components, with a diagnostic watershed pass that estimates
  the fusion rate instead of silently splitting.
- Per-cell schema `chromecut-percell-5`; sub-field schema `chromecut-subfield-2`.

### Earlier schema history, recorded in the source header

- `chromecut-percell-4` redefined `detectable` as the operator's call rather
  than `median(cell) > display_black`. Version 3 and earlier rows must not be
  pooled with version 4 rows on that column.
- `chromecut-percell-5` added the operator-drawn background twin (`bg_manual`,
  `net_local_manual`, `net_local_manual_rate`). The automatic surface still
  drives `net_local`, so versions 4 and 5 remain poolable on every pre-existing
  column.

[Unreleased]: https://github.com/tvanwar11/ChromeCut/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/tvanwar11/ChromeCut/releases/tag/v1.0.0
