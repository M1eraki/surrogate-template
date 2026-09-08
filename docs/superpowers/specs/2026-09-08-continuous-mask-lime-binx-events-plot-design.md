# Continuous-Mask LIME BINX Events Plot Design

## Objective

Create a new plotting script for the outputs of
`evaluation/lime/run_continuous_mask_lime_binx_single_member.py` without
changing the existing binary grouped-LIME plotting scripts.

The new script will be:

`evaluation/lime/plot_continuous_mask_lime_binx_events_summary.py`

It will provide the same plotting modes as
`plot_lime_official_binx_events_summary.py`, adapted to the continuous-mask
output schema and fixed 10-variable grouping.

## Input Contract

The default input directory is:

`evaluation/lime/continuous_mask_lime_binx_single_member/`

For each event and member seed, the loader searches for:

`continuous_mask_lime_binx_single_member_event{event_id:02d}_lead*d_seed{member_seed}_summary.json`

Each summary must have:

- `explanation_type` equal to
  `continuous_group_mask_lime_single_member_binx`
- `event_id`
- `start_date`
- `lead_day`
- `weighted_r2`
- `weighted_rmse`
- `original_black_box_binx`
- `surrogate_binx_at_q0`
- `original_local_error`

The preferred weights reference is `output_paths.weights_csv`, but this field
is optional so older or manually moved result bundles remain loadable.

The weights CSV must contain:

- `feature_index`
- `feature_name`
- `weight`
- `abs_weight`
- `normalized_importance`
- `rank`

If `output_paths.weights_csv` is absent or does not resolve to an existing
file, the loader falls back to the `_weights.csv` file beside the summary.
Relative paths in JSON are resolved relative to the summary file directory.

The loader rejects duplicate event/lead summaries, incorrect explanation
types, missing required fields, and missing weights files. Results are sorted
by event, lead day, and absolute coefficient magnitude.

## Variable And Weight Semantics

The feature order is fixed to:

`Z, U, V, T, Q, W, U10m, V10m, T2m, MSLP`

Heatmaps and bars display the signed Ridge coefficient `beta` from the
continuous regression on `q`. Positive and negative values use a symmetric
diverging color scale. `normalized_importance` remains available in source
tables but is not substituted for `beta` in the plots.

The default `top_n` and `bar_top_n` values are both 10. Values greater than 10
are harmless and resolve to all available groups.

## Plot Modes

### Default Summary

The default mode creates a 2-by-4 heatmap layout for events 1 through 7 plus
an event-mean panel. Rows represent lead days, columns represent physical
variable groups, and colors represent signed continuous-mask Ridge
coefficients.

Unless `--no-bar-plots` is supplied, it also creates one horizontal bar chart
per event and one chart for the event mean. Each chart contains one panel per
lead day.

### Combined Summary

`--combined` creates the same layout style as the existing official LIME
summary:

- weighted R2 by lead day and event in the upper-left panel
- weighted RMSE by lead day and event in the lower-left panel
- event and event-mean coefficient heatmaps in the remaining cells

### R2-Only

`--r2-only` creates only the weighted R2 line plot for all requested events.

`--combined` and `--r2-only` are mutually exclusive.

## Command-Line Interface

The script supports:

- `--input-dir`
- `--event-ids`, default `1,2,3,4,5,6,7`
- `--member-seed`, default `1001`
- `--top-n`, default `10`
- `--bar-top-n`, default `10`
- `--dpi`, default `220`
- `--output-path`
- `--bar-output-dir`
- `--combined`
- `--r2-only`
- `--no-bar-plots`
- `--shared-colorbar`

There is no `feature_mode` option because the continuous experiment is fixed
to the 10 grouped physical variables.

Default output names begin with
`continuous_mask_lime_binx_single_member_events_seed{member_seed}` and are
written below the input directory.

## Reuse Boundaries

The new script owns the continuous-output loader, naming rules, CLI, and
continuous diagnostic field mapping. It reuses stable plotting components
from `plot_lime_official_binx_events_summary.py`, including event panel data
classes, matrix construction, heatmap drawing, metric-line drawing, bar-panel
drawing, and figure saving.

The original binary grouped-LIME plotting scripts remain unchanged.

## Error Handling

The script fails with actionable errors when:

- no summary matches an event and member seed
- a summary belongs to another explanation type
- required summary or weight columns are absent
- a referenced and fallback weights CSV are both absent
- no rows remain after event filtering
- more than seven events are requested for the fixed 2-by-4 summary layout
- invalid or mutually exclusive CLI options are supplied

## Testing And Verification

Helper-level tests will use temporary JSON and CSV files and will not require
the forecast model. They will verify:

- continuous filename matching and nested output-path loading
- fallback weights path behavior
- explanation-type and required-field validation
- event/lead sorting and 10-group matrix construction
- default CLI values and output naming
- smoke rendering for default, combined, R2-only, and bar figures

Verification will run the new tests, relevant existing plotting tests, and
`py_compile`. If real continuous forecast outputs are available at test time,
the final script will also be run once against them; otherwise this remains a
documented integration gap.
