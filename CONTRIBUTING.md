# Contributing to ChromeCut

Issues and pull requests are welcome. This file says what the project expects,
what it will and will not accept, and what support you can count on.

## Getting a development copy running

```
git clone https://github.com/tvanwar11/ChromeCut.git
cd ChromeCut
python -m pip install -e ".[dev]"
python -m pytest
```

The suite takes well under a minute. `cellpose` and `torch` are optional and
are deliberately not installed by the line above; ChromeCut has to stay usable
and testable without them, and a continuous-integration job exists purely to
keep that true.

On Linux, PyQt5 needs system graphics libraries that a minimal container does
not carry. The `tests` workflow in `.github/workflows/` lists exactly which
packages, and is the reference if an import of `PyQt5` fails for you.

Run the GUI against one field:

```
chromecut path/to/field_fitc.tiff
```

or, from a clone without installing, `python cell_annotator.py path/to/field_fitc.tiff`.

## Reporting a problem

Open an issue at <https://github.com/tvanwar11/ChromeCut/issues>. A report that
can be acted on contains:

- the command you ran and the full traceback, or `results/chromecut_crash.log`
  if the window closed without one;
- the output of `python -c "import numpy, scipy, skimage, tifffile; print(numpy.__version__, scipy.__version__, skimage.__version__, tifffile.__version__)"`,
  your operating system, and whether `cellpose` is installed;
- for a measurement that looks wrong, the per-cell CSV row and the QC panel for
  that field. Every row carries the schema version, the tool source hash and the
  SHA-256 of the image it was measured from, which is usually enough to
  reproduce the number without the image itself.

A measurement that looks wrong is a more useful report than a crash, and it is
the kind this project most wants to receive.

## What a pull request needs

1. **Run the suite first.** `python -m pytest` must pass, and so must
   `python cell_annotator.py --selftest`, which CI runs as well.
2. **Add an assertion for anything that touches the measurement path.** A change
   to how a number is produced, without a test that pins the new number, will be
   asked for one before anything else.
3. **Say which design invariant you touched, if any.** The four invariants in
   the README are load-bearing: changing one changes what the published numbers
   mean. `tests/test_invariants.py` defends them by name. A pull request that
   alters one is not refused on that ground, but it must say so in its
   description and explain what the numbers mean afterward.
4. **Bump `SCHEMA_VERSION` when a column changes.** The per-cell CSV schema is
   versioned precisely so that rows written under different meanings cannot be
   pooled by accident. Adding a column that leaves existing columns untouched is
   a minor bump with a note in the header comment; changing what an existing
   column means is a major one. The header of `cell_annotator.py` records the
   history, including the two earlier breaks, and new entries go there.
5. **Keep the measurement core free of Qt.** Everything above `_run_gui` imports
   no Qt, which is what lets the core be tested without a display. A new pure
   function belongs above that line; anything that needs a widget belongs below.
6. **Match the surrounding style.** No formatter is enforced. The code is
   ordinary PEP 8 with a comment above anything non-obvious explaining *why*,
   not what. That convention is worth more here than any linter.

## Scope

In scope: the measurement path, the QC output, segmentation and delineation,
file and metadata handling, documentation, tests, packaging.

Out of scope, and better served elsewhere: a general-purpose segmentation model
(use Cellpose directly), batch plate analysis (ChromeCut writes CSVs for exactly
that purpose and leaves the analysis to you), and anything that would make a
measurement depend on a display setting.

## Support and governance

ChromeCut is maintained by one person alongside research work, so response times
are days to weeks rather than hours. There is no service-level commitment.

- Issues are triaged when they arrive; a reproducible measurement error is
  treated as the highest priority.
- The maintainer has the final say on what merges, and will say why when
  declining something.
- If the project becomes unmaintained, the Zenodo archive
  (<https://doi.org/10.5281/zenodo.22348596>) remains citable and the MIT license
  permits anyone to fork and continue it.

## Code of conduct

Participation is covered by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## License

Contributions are accepted under the MIT license that covers the project. By
opening a pull request you agree your contribution may be distributed under it.
