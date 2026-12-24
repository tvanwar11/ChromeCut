# An example field pair

One real field, so that a reviewer can run a measurement instead of reading
about one.

| File | Channel | Role |
|---|---|---|
| `S1b-eGFP-500nM-1_03_fitc.tiff` | FITC | measured |
| `S1b-eGFP-500nM-1_03_trans.tiff` | transmitted light | segmented, never measured |

The two frames are the same field on the same camera and are therefore already
pixel-registered. ChromeCut pairs them by swapping the `_fitc` / `_trans` token
in the filename, which is the only convention it requires of your data.

## What this field is

Vero cells incubated with S1B-eGFP at 500 nM for 1 h, washed three times in PBS
and imaged live. It is field 03 of well `S1b-eGFP-500nM-1` from the
concentration series, one of the two datasets described in the methods document
that accompanies this repository. It was chosen from the 56 complete pairs in
that series for being in good focus and almost free of saturation, not for being
the brightest.

## Properties, read from the files

Both frames are 2448 x 2048 single-page 16-bit TIFFs, 10 MB each.

| Property | Value | Source |
|---|---|---|
| Camera | Point Grey CM3-U3-50S5M+RVL_FL_1.0 | TIFF `Make` / `Model` |
| Acquisition software | ECHO v7.1.0 (build 2274514.309765123) | TIFF `Software` |
| Objective magnification | 10x | `UserComment`, `objectiveMag` |
| Effective pixel size | 3.55 um | `UserComment`, `effectivePixelSize` |
| Channel | FITC | `UserComment`, `physicalChannelName` |
| Exposure | 425 ms | `UserComment`, `exposure` |
| Gain / LED intensity | 8 / 100 | `UserComment` |
| Effective bit depth | 12-bit, saturation 4,095 DN | EXIF `CompressedBitsPerPixel` |

The FITC frame has a median of 2,224 DN and 0.010% of pixels at the 4,095 DN
saturation ceiling. That median is the point of the whole design: most of it is
diffuse fluorophore in the medium rather than anything a cell took up, which is
why the background is fitted as a surface and why the absolute metric is not
used for intensity analysis.

Every value in the table above was read back out of these two files, not copied
from an acquisition notebook. Reproduce the whole table with:

```bash
python -c "
import tifffile, json
with tifffile.TiffFile('examples/S1b-eGFP-500nM-1_03_fitc.tiff') as t:
    p = t.pages[0]
    print(p.tags['Make'].value, p.tags['Model'].value, '|', p.tags['Software'].value)
    print(json.dumps(json.loads(p.tags[34665].value['UserComment']), indent=2))
"
```

## Running it

Count objects, which needs no interface and no Cellpose. `--out` is a
*directory*: `counts.csv` is written inside it, next to `qc/` and `objects/`.

```bash
chromecut-count --single examples/S1b-eGFP-500nM-1_03_fitc.tiff --out example_out
```

That takes about 28 s on this field (measured, one core, December 2026) and
reports:

| Field | Value |
|---|---|
| `n_resolved_components` | 217 |
| `n_li_close` / `n_li_noclose` | 217 / 641 |
| `n_otsu_close` / `n_otsu_noclose` | 655 / 629 |
| `thr_li` / `thr_otsu` | 160.6 / 232.8 |
| `n_edge` | 52 |
| `est_object_radius` | 11.5 px |
| `count_split_diag` | 530 |
| `valley_cuts` / `ridge_cuts` | 0 / 253 |
| `est_fusion_rate` | 0.0 |

Two things in that table are the point of the module rather than incidental.

**217 is not a cell count, and the tool says so.** The watershed pass would
split those 217 components into 530, but all 253 of its cuts score as *ridges*
on raw intensity and none as valleys, meaning each proposed cut runs through
bright interior rather than through a dim boundary. `est_fusion_rate` is
therefore 0.0: on this field the diagnostic is evidence *against* splitting, and
the headline count stays at 217. A tool that split silently would have reported
530 plausible cells.

**The threshold choice moves the answer by a factor of three.** Li gives 217
components after closing and 641 without it; Otsu gives 655. On a field that is
57% foreground, closing merges aggressively. Both thresholds are reported in
every row for exactly this reason, and neither is presented as the truth.

Open it for per-cell measurement, which needs a display:

```bash
chromecut
```

Then choose this folder as the experiment folder and pick the field. With
Cellpose installed the outlines are proposed automatically; without it, draw
them. Either way the measurement runs on the raw 16-bit array, so nothing you do
to brightness or contrast can change a reported number. That is the one claim in
this repository worth testing first, and
`tests/test_invariants.py::test_measurement_is_identical_under_any_display_setting`
is where it is asserted.

## What this pair cannot show you

It is one field from one well. The methods document is explicit that condition
is perfectly confounded with well in these datasets, so this file supports a
demonstration of the measurement and nothing about the biology. For that, see
the manuscript cited in the paper's research impact statement.
