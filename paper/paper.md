---
title: 'ChromeCut: auditable per-cell fluorescence quantification with the operator kept in the loop'
tags:
  - Python
  - microscopy
  - fluorescence
  - image analysis
  - cell segmentation
  - quantification
authors:
  - name: Travis C. van Warmerdam
    orcid: 0000-0000-0000-0000
    corresponding: true
    affiliation: 1
  - name: Jason L. Rasgon
    orcid: 0000-0000-0000-0000
    affiliation: 1
affiliations:
  - index: 1
    name: Department of Entomology, The Pennsylvania State University, University Park, Pennsylvania, United States of America
date: 5 March 2027
bibliography: paper.bib
---

<!--
Settled 24 December 2026: the author list is Travis C. van Warmerdam (first,
corresponding) and Jason L. Rasgon (second), on the author's instruction. The AI
usage disclosure and the research impact statement are written from the author's
own account plus what is sourced on disk.

STILL OPEN, two items, both mechanical:

  1. Both ORCIDs are placeholders. Replace them or delete the lines. JOSS
     accepts a paper without ORCIDs but asks for them.
  2. The RAIN award number in the Acknowledgements.

Co-author courtesy, not a JOSS requirement: J. Rasgon has not seen this draft.
Send it before submitting.

The `date` is set to the earliest permitted submission date, 5 March 2027, which
is when the repository's public history passes six months. Update it on the day.
-->

# Summary

ChromeCut measures how much fluorophore individual cells have taken up. It is
given a fluorescence frame and the matching transmitted-light frame of the same
field, proposes cell outlines, lets an operator correct them, and writes a
per-cell table of background-subtracted, exposure-normalized intensity together
with the quality-control figures needed to check that the numbers are real.

What distinguishes it from a conventional pipeline is not an algorithm but a
set of refusals. Measurement reads only the raw 16-bit data, so nothing an
operator does to brightness or contrast can move a result. Two background
estimates are carried side by side and never substituted for one another, so a
disagreement between them appears in the output instead of being absorbed. No
automatic intensity threshold assigns a cell as fluorescence-positive; that call
belongs to a person, and a cell nobody examined is recorded as unexamined rather
than as negative. Quality-control gates mark cells and leave them in the file
for the analyst to filter. Replication is kept distinct at the cell, sub-field
and image level so that pooling decisions stay with the analyst rather than
being made silently upstream.

ChromeCut was written for a receptor-mediated uptake assay in which a
fluorescently tagged ligand is titrated across wells, but nothing in the
measurement path is specific to that experiment: any paired fluorescence and
transmitted-light widefield acquisition will do.

# Statement of need

Automatic cell-uptake pipelines tend to fail in the same two places. They
segment confluent fields badly, and they estimate background from whatever the
segmentation missed. Both failures scale with cell density, so the brightest,
most confluent wells, the ones carrying the signal, are penalized hardest. The
result is a dose–response curve whose shape is partly an artifact of how the
segmenter behaved at each concentration.

The second problem is that the chain from pixels to a published number usually
has no audit trail. A reviewer cannot tell whether a reported intensity was
measured on raw data or on a contrast-stretched copy, whether the subtracted
background came from a fit or from a scalar, what fraction of outlines a human
corrected, or whether cells scored as negative were examined at all. Each of
those is a defensible choice; none of them is usually recorded.

ChromeCut's answer is to keep a human in the loop for the two judgments that are
genuinely judgments (where the cell is, and whether it is positive) and to
make every automatic step inspectable next to the raw pixels it came from. Its
intended users are cell and molecular biologists running uptake, delivery or
transfection assays who need per-cell numbers they can defend in review, on
field counts in the hundreds to low thousands rather than at screening scale.

# State of the field

General-purpose platforms cover most of this ground. CellProfiler
[@carpenter2006cellprofiler; @stirling2021cellprofiler4] builds batch pipelines
from modular measurement steps; Fiji and ImageJ [@schindelin2012fiji;
@schneider2012nihimage] remain the default interactive environment; QuPath
[@bankhead2017qupath] targets whole-slide pathology; ilastik [@berg2019ilastik]
brings interactive machine learning to pixel classification. Cellpose
[@stringer2021cellpose; @pachitariu2022cellpose2] proposes cell outlines better
than anything ChromeCut could contain, which is why ChromeCut calls it rather
than reimplementing it.

What none of them enforces is the combination above as an invariant of the
*tool* rather than of the user's discipline. In CellProfiler the background module is a
choice among several, and nothing stops a pipeline from substituting one
estimator for another between runs, or reporting a scalar where a surface was
needed. In Fiji, measuring a region on a contrast-adjusted image is
a plausible accident. In every one of them, a cell that was never looked at and
a cell examined and judged negative are both, by default, a zero.

That is the gap ChromeCut fills, and the argument for a separate tool rather
than a contribution upstream. The refusals could not be added as a module: they
are properties of the whole measurement path, and a platform whose business is
configurability cannot make them unconfigurable without ceasing to be that
platform. ChromeCut therefore sits downstream of Cellpose and alongside, not in
place of, CellProfiler. Where the general platforms are the right answer, they
remain so, and ChromeCut's CSV output is written to be read by them.

# Software design

ChromeCut is a single Python module with a PyQt5 interface, built on NumPy
[@harris2020numpy], SciPy [@virtanen2020scipy], scikit-image
[@vanderwalt2014scikitimage] and Matplotlib [@hunter2007matplotlib], with
Cellpose [@stringer2021cellpose] as an optional dependency for automatic
proposals.

Three design decisions are load-bearing and each has a cost.

**The measurement core is pure and Qt-free.** Every function from loading
through integration sits above the interface code and imports no Qt, so the
entire measurement path is exercised by an assertion suite with no display. The
cost is a 7,700-line file; the benefit is that the firewall between display and
measurement is structural rather than a convention, and that a reviewer can test
the science without a window system.

**Background is a surface, fitted robustly, with a competitor kept alongside.**
Diffuse fluorophore in the medium varies smoothly across a frame and is not
cellular uptake, so a scalar background is wrong in a way that scales with the
illumination gradient. The primary estimator fits a second-order polynomial to
block-wise low percentiles of cell-free pixels on the whole frame rather than
inside a crop, because a confluent crop leaves too few cell-free pixels to
constrain six coefficients. A low percentile rather than a mean is used because
residual unmasked signal only ever pushes pixels up. The fit is guarded: too few
anchors demotes it to a flat plane and an overshooting quadratic to lower order,
with the order used recorded per cell. A local annulus
median is computed independently for every cell and never subtracted; when it
disagrees with the surface by more than twice its own median absolute deviation,
the cell is flagged. The cost is that two background numbers must be explained
in any methods section. That is the intended cost.

**Sampling is stratified, and its adequacy is reported.** Cells are measured in
square sub-fields drawn at most one per stratum of a grid over the frame
interior, with the random seed and every accepted and rejected placement logged,
so bright regions cannot be selected for. A one-way variance ratio across
sub-fields is emitted as a sampling-adequacy diagnostic.

Provenance is part of the measurement. Every per-cell row carries the schema
version, a content hash of the source that wrote it, the SHA-256 of the image
measured, the segmentation model and thresholds, the crop origin and size, the
exposure, the background method and fit scope, and the camera pedestal. The
schema version is bumped whenever a column's meaning changes, so rows written
under different meanings cannot be pooled by accident. Positivity
proportions are reported over *scored* cells with Wilson score intervals
[@wilson1927interval], which are well behaved near 0 and 1.

A companion module, `chromecut_counter`, counts objects independently. Its
headline number is resolved connected components, explicitly not a cell count,
and a diagnostic watershed pass estimates the fusion rate by scoring each
candidate cut as a valley or a ridge on raw intensity rather than silently
splitting clumps.

# Research impact statement

ChromeCut is the measurement instrument for an ongoing research program on
receptor-mediated cargo delivery, which descends from targeted ribonucleoprotein
delivery to arthropod ovaries [@chaverrarodriguez2018remot]. All per-cell
fluorescence data in that program has been produced by it.

ChromeCut produced the per-cell fluorescence quantification in a manuscript on
receptor-targeted protein delivery to vertebrate oocytes and embryos, in
preparation for submission. Comparing fluorescence intensity between treatment
arms is the tool's purpose, and at this stage of development it is its only one.

Five dated experiments have been measured with it: a ligand uptake time course,
a concentration series analyzed both by field and by well, a competitive
receptor-block arm, a lysosomotropic-agent arm, and a second endosomal-escape
set. The two datasets carried into the manuscript comprise 5,241 and 1,717
delineated cells, of which 23.4% and 56.0% were manually added or corrected and
82.9% and 62.6% passed intensity quality control. A publication-ready methods
section accompanies the repository and reports those quantities per dataset;
each was re-derived from the archived per-cell CSVs rather than transcribed.

Two findings came from the tool's own diagnostics rather than from the biology,
and both changed how the program analyzes its data. First, the absolute metric
was found to be 96–99% medium signal in every well of these datasets, which is
why the local metric is used exclusively for intensity analysis and why
cell-to-medium ratios were abandoned as a response variable. Second, carrying
the two background estimates side by side surfaced fields where they disagree,
which a single-estimator pipeline would have reported as clean numbers. Neither
observation would have been available from a tool that made either choice
silently.

ChromeCut is archived on Zenodo with a concept DOI that resolves to the current
release, and is citable independently of this paper.

# AI usage disclosure

**Tools and models.** ChromeCut was designed by T.C.v.W. and built iteratively
with Anthropic's Claude, used through the Claude Code command-line interface,
over the course of development from 2026 onward. Claude Opus 5 is the model in
current use; earlier work used earlier Claude models, and a session transcript
retained in the project folder records Claude Opus 4 at high reasoning effort
with Claude Code version 2.1.114. The same assistance was used in preparing the
test suite, the packaging metadata, the API documentation and this manuscript.

**Nature and scope.** Assistance covered code generation, refactoring, test
scaffolding, documentation drafting and copy-editing across the codebase. It did
not extend to the design. The decisions described under *Software design* (the
display firewall, the two-background policy, operator-assigned positivity,
flagging rather than deleting, and the stratified sampling scheme) are research
requirements that were specified by the author before implementation, and each
was then tested against real data and tuned until it behaved as specified.

**Confirmation of review.** The author reviewed, edited and validated all
AI-assisted output, made every core design decision, and takes responsibility
for the accuracy and originality of the software and of this paper. The
measurement path is covered by an assertion suite the author specified, and every
number in the accompanying methods section was re-derived from archived data.

# Acknowledgements

This work was supported by the Penn State Research Application and Innovation
Network [placeholder: award number]. The sponsor had no role in the design of
the software, in the analysis or interpretation of data produced with it, or in
the decision to publish.

# References
