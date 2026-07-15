# Deterministic CRPS Forecast Evaluation Design

## Goal

Integrate the completed 10-member forecast at
`data/forecasts/det_crps_forecast_10ens/forecast.zarr` into the existing
deterministic preprocessing, ACC/RMSE evaluation, and multi-source plotting
workflow.

Both deterministic variants must be evaluated and plotted:

- `det_crps_forecast_10ens_mean`
- `det_crps_forecast_10ens_member0`

## Scope

The change is limited to the following scripts and focused regression tests:

- `evaluation/prepare_flow_forecast_003_deterministic_variants.py`
- `evaluation/rmse_test_style.py`
- `evaluation/plot_rmse_test_style_multi_source.py`
- evaluation-focused tests under `tests/`

Training, forecasting, metric definitions, existing forecast sources, and
existing output file formats remain unchanged.

## Data Flow

1. The preprocessing script reads
   `data/forecasts/det_crps_forecast_10ens/forecast.zarr`.
2. It computes the mean over the `ensemble` dimension and writes
   `data/forecasts/det_crps_forecast_10ens_mean/forecast.zarr`.
3. It extracts ensemble member index 0 and writes
   `data/forecasts/det_crps_forecast_10ens_member0/forecast.zarr`.
4. `rmse_test_style.py` registers both deterministic Zarr stores as forecast
   sources and computes their ACC and RMSE using the existing metric path.
5. Results are appended to the existing multi-source metrics Zarr and summary
   CSV using the existing incremental-evaluation behavior.
6. `plot_rmse_test_style_multi_source.py` includes both sources in the target,
   common-average, and baseline-difference figures.

## Script Changes

### Deterministic preprocessing

Change the preprocessing defaults to the new CRPS forecast while retaining
the existing command-line overrides and automatic output-path derivation. The
script continues to support other ensemble forecasts through `--source`.

### ACC/RMSE evaluation

Add two entries to `FORECAST_SOURCES`:

- `det_crps_forecast_10ens_mean`
- `det_crps_forecast_10ens_member0`

Each entry points to its corresponding preprocessed `forecast.zarr`. Because
the stores no longer contain an ensemble dimension, the existing deterministic
evaluation path is used without changing the ACC or RMSE definitions.

### Multi-source plotting

Add both sources to the explicit plotting order and style mapping. Ensure they
are not excluded. Use related colors and distinct line styles so the ensemble
mean and member 0 are visually paired but distinguishable. The legend labels
are:

- `XuanJi-DetCRPS-EnsMean`
- `XuanJi-DetCRPS-Member0`

## Error Handling

The existing safeguards remain authoritative:

- preprocessing fails when the source is missing or has no supported ensemble
  dimension;
- preprocessing refuses to replace existing outputs unless `--overwrite` is
  provided;
- evaluation fails when a configured preprocessed source is missing;
- plotting ignores sources not present in the summary CSV and fails if no
  configured source remains.

## Verification

Focused tests will verify:

- default preprocessing paths target the new forecast and derive the expected
  mean/member0 outputs;
- the evaluation source mapping contains both new deterministic stores;
- plotting order retains both new sources when present in a summary;
- both plotting styles and labels are defined.

After the focused tests pass, run Python compilation checks for all three
modified scripts. Full metric computation and plotting are data-intensive and
will be provided as explicit run commands rather than executed as part of the
unit test suite.
