# Deterministic Longitude-Circular Evaluation Design

## Goal

Include `det_forecast_lon_circular_001_fp32` in the existing multi-source ACC
and RMSE evaluation and comparison plots.

## Design

Register the forecast Zarr in `rmse_test_style.py`. The existing metric engine
will treat it as a deterministic source, reuse cached metrics for other models,
and calculate the new source after the forecast is complete.

Add the source to the curated plot order between LonRoPE and the original
deterministic model. Use the label `XuanJi-Det-LonCircular`, color `#0072B2`,
and the existing solid-line deterministic style.

## Validation

Extend the evaluation configuration test to cover the path, plot ordering, and
style. Do not run metric calculation while the forecast is still being written.
