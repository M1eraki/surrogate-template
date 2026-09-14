# Deterministic Factorised-RoPE Evaluation Design

## Goal

Include the completed deterministic Factorised-RoPE forecast in the existing
test-style ACC/RMSE calculation and multi-source comparison figures without
changing metric definitions or the forecast data.

## Metrics integration

Register the source name `det_factorised_rope_forecast_001_fp32` in
`evaluation/rmse_test_style.py` with this forecast store:

`data/forecasts/det_factorised_rope_forecast_001_fp32/forecast.zarr`

The source uses the existing deterministic evaluation path, including the
current valid-time alignment, latitude weighting, target discovery, ACC
definition, and RMSE definition. It does not receive an ensemble override or
initialization-hour filter. Because the metrics script already reuses sources
present in its output and computes missing sources, registering the new name
causes only this missing forecast to be calculated on the next run.

## Plot integration

Add the source to the beginning of the default `MODEL_ORDER` in
`evaluation/plot_rmse_test_style_multi_source.py`. The resulting comparison
order is:

1. `det_factorised_rope_forecast_001_fp32`
2. `det_forecast_lonrope_fp32`
3. `det_forecast_lon_circular_001_fp32`
4. `det_forecast_001`

Use the display label `XuanJi-Det-FactorisedRoPE`, color `#CC79A7`, solid line,
circle markers, and the script's existing shared line-width and marker-size
constants. The source participates in all existing target, ACC, RMSE,
common-average, and delta plots through the shared model order.

## Error handling and compatibility

No new calculation path is introduced. Existing file-existence validation
will report a missing forecast store. Existing metrics for other sources remain
reusable, and the consolidated metrics output continues to use the same paths
and schema.

## Verification

Extend the evaluation configuration tests to assert:

- the new source resolves to the expected forecast store;
- source ordering places Factorised RoPE first;
- its label and color match the approved design.

Run the focused tests with coverage disabled, compile both evaluation scripts
with bytecode output redirected to a writable temporary directory, and inspect
the final changes. Full metric computation is intentionally not part of the
unit verification because it is a separate long-running evaluation job.
