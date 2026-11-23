# Ural blocking top-five feature summary figures design

## Goal

Extend `evaluation.sae.feature_modification_blocking` with a plotting-only
summary mode that compares the five ranked SAE features for one Ural blocking
event in two publication-ready 2-by-3 figures. The mode must reuse the existing
per-feature CSV outputs and must not reopen forecast stores or recompute BINX.

The fixed rank order for this experiment is:

```text
7652, 3270, 3495, 6242, 4208
```

## Command-line interface

Add these arguments to the existing module:

```text
--summary-only
--summary-features 7652 3270 3495 6242 4208
```

`--summary-only` changes the execution path before gamma validation, reference
comparison, forecast opening, BINX computation, or Z500 plotting. It reads the
five existing directories under `--output-dir` and generates only the two
summary figures. `--summary-features` is ordered: its order determines the
panel order and therefore preserves feature rank.

Normal single-feature execution remains unchanged. Summary mode requires
exactly five distinct non-negative feature IDs.

For event 1, the output directory is:

```text
<output-dir>/event_01_top5_features/
```

and contains only:

```text
binx_timeseries_top5.png
binx_response_top5.png
```

Both files are saved at 300 dpi. No PDF or SVG is produced.

## Source data and validation

For each ordered feature `f`, summary mode reads:

```text
<output-dir>/event_<id>_feature_<f>/binx.csv
<output-dir>/event_<id>_feature_<f>/binx_response.csv
```

Before plotting, validate that:

1. all ten CSV files exist;
2. each CSV has the required columns;
3. the five `binx.csv` files have identical dates, sources, and lead-day rows;
4. the five response files have identical gamma values and response columns;
5. feature IDs are distinct and exactly five are supplied.

Missing or inconsistent inputs raise an explicit error naming the offending
feature or file. Validation prevents a visually aligned figure from implying
comparability when its underlying samples differ.

The event initialization time is derived from the common time-series data and
checked across all five features. No event catalogue or forecast store is
needed in summary mode.

## Figure contract

Core conclusion: the same gamma intervention can produce feature-dependent
changes in Ural-blocking BINX trajectories and lead-specific BINX responses.

Figure archetype: quantitative small-multiple grid.

Backend: Python with matplotlib only.

Target output: a double-column-width manuscript figure, approximately 183 mm
wide, exported as a 300 dpi PNG.

Panel map for both figures:

```text
(a) Feature #7652    (b) Feature #3270    (c) Feature #3495
(d) Feature #6242    (e) Feature #4208    shared legend only
```

The sixth axes is turned off and used only to position the shared legend. It
contains no data. All five data panels use shared x and y limits so visual
differences between features are quantitative rather than scale artefacts.

## BINX time-series summary

Each of the first five panels reproduces the existing time-series semantics:

- one line per gamma using the established blue-grey-red gamma mapping;
- ERA5 as a black dashed line;
- the BINX blocking threshold and zero reference lines;
- date on x and BINX on y.

The panels share the complete event date range and a global y range computed
from all five features. The shared legend in the sixth cell contains each
gamma once plus ERA5. Repeated in-panel legends are removed.

## BINX response summary

Each data panel plots `delta BINX` relative to gamma zero against gamma for the
same selected lead-day columns used by the existing response plot. The gamma
axis remains symmetric-logarithmic with the common sampled gamma ticks, and
zero reference lines remain visible.

All panels share the gamma axis and a global delta-BINX range. Lead-day curves
use the same greys in every panel. The sixth cell contains one shared lead-day
legend. `window_mean` remains a CSV-only diagnostic and is not added to the
figure.

## Typography and spacing

Use a compact white-background manuscript layout with sans-serif fonts,
frameless legends, and no top or right spines. At final size:

- figure title: about 10 pt;
- panel titles: about 9 pt;
- axis labels: 8--9 pt;
- tick labels and shared legends: 7--8 pt.

The event description and initialization time appear once in a figure-level
title. Panel titles contain only the lowercase panel label and feature ID.
Explicit subplot spacing and top margin keep the title close to the first row
without overlap or excessive blank space. Date and gamma tick labels are
thinned or rotated only as needed for legibility at final size.

## Implementation structure

Refactor the visual primitives only as far as needed to keep single-feature
and summary figures semantically consistent. Use small helpers for:

1. locating and loading ordered feature CSVs;
2. validating cross-feature comparability;
3. drawing one time-series panel on a supplied axes;
4. drawing one response panel on a supplied axes;
5. assembling each 2-by-3 figure and its legend-only axes.

The existing single-feature output filenames and behaviour stay unchanged.
The summary path does not call the gamma-zero check, open Zarr datasets,
compute BINX, or draw Z500 maps.

## Tests

Add focused tests before implementation for:

1. CLI parsing and validation of exactly five distinct ordered features;
2. preservation of the requested feature order in panel titles;
3. loading synthetic per-feature `binx.csv` and `binx_response.csv` inputs;
4. clear failures for missing files and mismatched dates, sources, gammas, or
   response columns;
5. generation of exactly the two expected PNG files at 300 dpi;
6. a 2-by-3 layout with five data panels and one legend-only panel;
7. one shared legend per figure and shared axis limits across data panels;
8. summary-only execution that never calls forecast-store or BINX-computation
   paths;
9. unchanged normal single-feature behaviour.
