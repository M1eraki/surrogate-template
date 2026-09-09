# LIME BINX Ensemble-Uncertainty Design

## Goal

Add a new single-event LIME entry point that explains the ensemble spread of
forecast BINX. The existing single-member BINX LIME script remains unchanged.

The new script is:

```text
evaluation/lime/run_lime_official_binx_ensemble_uncertainty_single_event.py
```

## Explanation Target

For every LIME perturbation mask, run the same ordered ensemble-seed list and
calculate BINX independently for every member. The scalar response fitted by
LIME is either:

```text
std:      sample standard deviation of member BINX, ddof=1
variance: sample variance of member BINX, ddof=1
```

The default metric is `std`. The calculation reuses
`compute_binx_uncertainty_target()` from
`postprocess_group_shap_flow_ensemble_binx_uncertainty.py`, ensuring that LIME
and uncertainty SHAP use the same metric definition.

Every perturbation mask uses exactly the same ensemble seeds. This common
random-number policy prevents changes in stochastic members from being
mistaken for input-variable effects. At least two seeds are required, and the
declared ensemble size must equal the number of parsed seeds.

## Features and Perturbations

The new runner preserves both feature modes from the existing single-member
runner:

- `grouped`: ten physical variable groups (`Z`, `U`, `V`, `T`, `Q`, `W`,
  `U10m`, `V10m`, `T2m`, and `MSLP`);
- `channel`: all 82 model input channels as separate LIME features.

A binary value of one selects the real initial-state channels, and zero
selects the day-of-year/hour climatological background channels. Missing
groups are replaced only in the initial condition; the forecast then evolves
all variables normally.

Both the standard LIME sampling path and `--unique-samples` path remain
available. The local surrogate remains Ridge regression with the existing
kernel and mask-distance definitions.

## Command-Line Interface

The new script preserves the existing event, lead, model, data, feature,
sampling, LIME, and regional arguments. It makes the ensemble arguments
functional:

```text
--ensemble-size 10
--ensemble-seeds <comma-separated integer seeds>
--metric std|variance
```

The default seed list matches `DEFAULT_ENSEMBLE_SEEDS` from
`run_group_shap_flow_ensemble_binx.py`.

## Data Flow

For each LIME mask:

1. Construct the masked initial condition from real and background channels.
2. Convert channel-first input back to the model truth layout.
3. Run `_run_ensemble_z500()` once with the complete fixed seed list.
4. Extract the requested lead from every member.
5. Calculate scalar BINX independently for each member.
6. Reduce the member values to sample standard deviation or sample variance.
7. Return that uncertainty scalar to LIME and retain the member BINX values in
   an audit trace.

The resulting LIME coefficient is a local contribution to BINX ensemble
standard deviation or variance. It is not a contribution to mean BINX and not
an average of independently fitted member-level LIME coefficients.

## Code Organization

Implement the new script as a thin derivative rather than copying the full
single-member implementation or refactoring the established runner. Import
and reuse its mask construction, channel conversion, explainer, fit-table,
model-loading, and BINX helpers. Define only the ensemble-specific parser,
prediction function, trace-table augmentation, output naming, and orchestration
in the new file.

No changes are required in `run_lime_official_binx_batch_tmux.sh`. The new
entry point can be selected through its existing `LIME_SCRIPT` environment
variable, with ensemble and metric options passed as extra arguments.

## Outputs

Write the same three artifact types as the existing runner, using stems such
as:

```text
grouped_lime_binx_ensemble_std_event01_lead3d_n10_weights.csv
grouped_lime_binx_ensemble_std_event01_lead3d_n10_fit_samples.csv
grouped_lime_binx_ensemble_std_event01_lead3d_n10_summary.json
```

The weights table retains `feature_index`, `feature_name`, `weight`, and
`abs_weight`. The fit-samples table contains:

- each binary feature mask;
- every member BINX in `binx_seed_<seed>` columns;
- `f_binx_uncertainty` and `g_binx_uncertainty`;
- residual, distance, and LIME kernel weight.

The JSON summary records the metric, `ddof=1`, ensemble size, ordered seeds,
feature mode, event and lead metadata, LIME R-squared, weighted fit RMSE,
intercept, local prediction, output paths, and explanation type.

## Validation and Errors

Raise clear errors when:

- fewer than two seeds are supplied;
- `--ensemble-size` differs from the number of seeds;
- the ensemble forecast shape differs from
  `(member, lead, latitude, longitude)`;
- member BINX or the uncertainty target contains non-finite values;
- trace rows, uncertainty targets, and member values have inconsistent sample
  counts.

Preserve the existing validation for 82-channel inputs, group coverage,
feature count, binary masks, background reconstruction, and positive kernel
width.

## Testing

Add focused tests for:

- parsing and validating the default and custom seed lists;
- standard deviation and variance targets with `ddof=1`;
- reuse of identical ensemble seeds for every perturbation mask;
- preservation of every member BINX value in the trace;
- output stems for grouped/channel and std/variance modes;
- fit-sample column names and numerical values;
- an orchestration test with forecast/model operations replaced by small
  deterministic fakes.

Existing single-member LIME and uncertainty SHAP tests must remain unchanged
and pass alongside the new tests.
