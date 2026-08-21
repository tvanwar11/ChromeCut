# ChromeCut

Interactive per-cell fluorescence quantification for paired widefield images.

ChromeCut is a desktop tool for measuring how much fluorophore individual cells
have taken up. You give it a fluorescence frame and its matching transmitted
light frame; it proposes cell outlines, lets you correct them by hand, and
writes a per-cell table of background-subtracted, exposure-normalised intensity
together with the QC figures needed to check that the numbers are real.

It was written for a receptor-mediated uptake assay (eGFP-tagged ligand, dose
escalation across wells) but nothing in the measurement path is specific to that
experiment.

## Why it exists

Automatic cell-uptake pipelines tend to fail in the same two places: they
segment confluent fields badly, and they estimate background from whatever the
segmentation missed. Both failures scale with cell density, so the brightest,
most confluent wells — the ones carrying the signal — are penalised hardest.
ChromeCut's answer is to keep a human in the loop for the two judgements that
are actually judgements (where the cell is, and whether it is positive), and to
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
threshold for "positive". A cell you have not scored serialises as blank, never
as `0`, so unscored fields cannot masquerade as all-negative ones.

**QC gates are flags, not deletions.** Cells touching the crop border or
containing saturated pixels are marked (`qc_pass_intensity`) and left in the
file for you to filter.

**Replication has three levels** — cell, sub-field, image — and they are kept
distinct in the output so that pooling decisions stay with the analyst.

## Install

Requires Python 3.9+ and a desktop session (the GUI is PyQt5).

```
pip install -r requirements.txt
```

`cellpose` and `torch` are optional. Installed, they provide the automatic cell
proposals and the background exclusion mask; without them the tool still runs
and every cell is delineated by hand.

## Run

```
python cell_annotator.py path/to/field_fitc.tiff
```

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

`cell_annotator.py` is deliberately one file: the measurement core is pure
functions at the top with no Qt import, the GUI is built inside `_run_gui`
below it, and the selftests exercise the core without a display.

## Contributing

Issues and pull requests are welcome. Please run `python
cell_annotator.py --selftest` before opening a PR, and add an assertion for
anything that touches the measurement path. Changes that would break a design
invariant above should say so explicitly in the PR description.

## Citation

See `CITATION.cff`.

## License

MIT — see `LICENSE`.
