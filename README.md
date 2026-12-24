# ChromeCut

[![tests](https://github.com/tvanwar11/ChromeCut/actions/workflows/tests.yml/badge.svg)](https://github.com/tvanwar11/ChromeCut/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22348596.svg)](https://doi.org/10.5281/zenodo.22348596)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Interactive per-cell fluorescence quantification for paired widefield images.

ChromeCut is a desktop tool for measuring how much fluorophore individual cells
have taken up. You give it a fluorescence frame and its matching transmitted
light frame; it proposes cell outlines, lets you correct them by hand, and
writes a per-cell table of background-subtracted, exposure-normalized intensity
together with the QC figures needed to check that the numbers are real.

It was written for a receptor-mediated uptake assay (eGFP-tagged ligand, dose
escalation across wells) but nothing in the measurement path is specific to that
experiment.

## Why it exists

Automatic cell-uptake pipelines tend to fail in the same two places: they
segment confluent fields badly, and they estimate background from whatever the
segmentation missed. Both failures scale with cell density, so the brightest,
most confluent wells — the ones carrying the signal — are penalized hardest.
ChromeCut's answer is to keep a human in the loop for the two judgments that
are actually judgments (where the cell is, and whether it is positive), and to
make every automatic step inspectable next to the raw pixels it came from.

## Design invariants

These are load-bearing. Changing them changes what the numbers mean.

**Display firewall.** Every measurement reads the raw 16-bit frame. The
display-scaled 8-bit image exists only to be looked at and is never measured.
Window/level, gamma and colormap therefore cannot move a result.

**Two backgrounds, never silently swapped.** The subtracted background is a
second-order illumination surface fitted to block-percentile anchors taken
inside a cell-free mask. A local annulus median around each cell is computed
independently as a cross-check. If you draw cell-free regions by hand, that
constant is recorded as a *third* column alongside the automatic value — it does
not overwrite it. QC panels and CSVs show both so a divergence is visible rather
than absorbed.

**Positivity is the operator's call.** There is no automatic intensity
threshold for "positive". A cell you have not scored serializes as blank, never
as `0`, so unscored fields cannot masquerade as all-negative ones.

**QC gates are flags, not deletions.** Cells touching the crop border or
containing saturated pixels are marked (`qc_pass_intensity`) and left in the
file for you to filter.

**Replication has three levels** — cell, sub-field, image — and they are kept
distinct in the output so that pooling decisions stay with the analyst.

## Install

Requires Python 3.9+ and a desktop session (the GUI is PyQt5).

```
git clone https://github.com/tvanwar11/ChromeCut.git
cd ChromeCut
pip install .
```

That installs the dependencies and puts two commands on the path: `chromecut`
(the annotator) and `chromecut-count` (the object counter). For a development
copy, `pip install -e ".[dev]"` adds pytest. `pip install -r requirements.txt`
still works if you would rather run the scripts in place.

`cellpose` and `torch` are optional, and `pip install ".[segmentation]"` adds
them. Installed, they provide the automatic cell proposals and the background
exclusion mask; without them the tool still runs and every cell is delineated by
hand. A continuous-integration job installs *without* them on every push, so
that path stays working rather than merely claimed.

### Where results are written

By default, next to the source folder when you run from a clone, which is what
stored analysis paths assume. Installed as a package, that folder is inside
`site-packages`, so set `CHROMECUT_HOME` to choose the root for results and for
experiment-folder discovery:

```
export CHROMECUT_HOME=/data/imaging/chromecut      # Linux, macOS
setx CHROMECUT_HOME "D:\imaging\chromecut"         # Windows
```

## Run

```
chromecut path/to/field_fitc.tiff
```

or, from a clone without installing, `python cell_annotator.py path/to/field_fitc.tiff`.

ChromeCut looks for a sibling `..._trans.tiff` (transmitted light) next to the
fluorescence frame and uses it for segmentation and for the overlay. Exposure
time and gain are read from the TIFF metadata when present; without them,
intensities are reported in raw DN rather than DN·ms⁻¹.

On Windows, `run_chromecut.bat` is a convenience launcher. It uses the
interpreter in the `CHROMECUT_PY` environment variable if set, otherwise
whatever `python` resolves to.

Headless entry points:

```
python cell_annotator.py --selftest            # pure-logic regression tests
python cell_annotator.py --sample-replicate …  # stratified sub-field sampling
python _scoretest.py                           # offscreen GUI smoke test
```

## What it writes

Per scored sub-field, next to the image in `ChromeCut_analysis/<image>/`:

| file | contents |
|---|---|
| `…_fluor.csv` | one row per cell: raw and net integrated intensity, both backgrounds, per-ms rates, QC flags, operator call |
| `…_roi.json` / `…_roi.npz` | the delineation, so a field can be reopened and re-scored |
| `…_fluor_delineation.png` | fluorescence overlay with per-cell values and the background actually used |
| `…_bf_delineation.png` | the same outlines on transmitted light |
| `subfields_<image>.csv` | one row per sub-field |
| `summary_<image>.json` | image-level rollup, with per-sub-field lists kept unaveraged |

## Files

| file | role |
|---|---|
| `cell_annotator.py` | the application: measurement core, GUI, CLI, selftests |
| `chromecut_counter.py` | standalone object counter (connected components with a diagnostic split pass) |
| `_scoretest.py` | offscreen smoke test of the manual scoring path |
| `run_chromecut.bat` | Windows launcher |
| `tests/` | the pytest suite |
| `docs/api.md` | API reference for the measurement core, with worked inputs and outputs |
| `paper/` | the software paper and its bibliography |
| `examples/` | one real field pair, with every acquisition value read back out of the files |

`cell_annotator.py` is deliberately one file: the measurement core is pure
functions at the top with no Qt import, the GUI is built inside `_run_gui`
below it, and the selftests exercise the core without a display.

## Try it on the example

The repository carries one real field pair, a FITC frame and its transmitted-light
partner, so you can run a measurement before pointing the tool at your own data.
Counting needs no display and no Cellpose:

```bash
chromecut-count --single examples/S1b-eGFP-500nM-1_03_fitc.tiff --out example_out
```

`examples/README.md` lists the camera, objective, exposure and gain for that field,
every value read back out of the TIFF rather than copied from a notebook, and gives
the one-line command that reproduces the table.

## Tests

```
pip install -e ".[dev]"
python -m pytest
```

103 tests, under a minute. The suite is organized around what a failure would
mean:

| file | what a failure there means |
|---|---|
| `tests/test_invariants.py` | a reported number has changed meaning. One test per design invariant above, named after it |
| `tests/test_core.py` | a measurement-core function has a bug |
| `tests/test_counter.py` | the object counter has a bug |
| `tests/test_selftest.py` | the pre-existing `--selftest` assertions, run under pytest so CI covers them |
| `tests/test_gui_smoke.py` | the offscreen GUI scoring path is broken. Skipped without PyQt5 |

`pytest -m "not slow"` skips the large synthetic frames. Continuous integration
runs the whole suite on Linux and Windows across Python 3.9 to 3.12, plus one
job without cellpose and torch.

## Documentation

- [`docs/api.md`](docs/api.md) — the measurement core, function by function,
  with example inputs and outputs that were produced by running the calls.
- [`CHANGELOG.md`](CHANGELOG.md) — releases and schema history.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — development setup, what a pull request
  needs, scope, and what support to expect.
- [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) for
what one needs. In short: run `python -m pytest` and `python cell_annotator.py
--selftest` first, add an assertion for anything that touches the measurement
path, bump `SCHEMA_VERSION` when a column's meaning changes, and say explicitly
in the pull-request description if a change would break one of the design
invariants above.

Report problems at
[github.com/tvanwar11/ChromeCut/issues](https://github.com/tvanwar11/ChromeCut/issues).
A measurement that looks wrong is a more useful report than a crash.

## Citation

Cite the software through its Zenodo concept DOI, which always resolves to the
current release:

> van Warmerdam, T. C. ChromeCut. <https://doi.org/10.5281/zenodo.22348596>

Machine-readable metadata is in [`CITATION.cff`](CITATION.cff).

## License

MIT — see [`LICENSE`](LICENSE).
