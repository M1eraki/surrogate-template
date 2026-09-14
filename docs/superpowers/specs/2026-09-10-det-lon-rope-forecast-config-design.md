# Deterministic LonRoPE Forecast Configuration Design

## Goal

Add a dedicated forecast experiment for the deterministic longitude-RoPE,
latitude-learned-PE model so forecast commands do not misleadingly select the
baseline deterministic experiment.

## Design

Create `same_arch_det_lon_rope_lat_pe_forecast.yaml` as a thin forecast
experiment. It selects `same_arch_det` as the forecast wrapper and points
`training_run_dir` at `data/models/det_lonrope`. The existing
`resolve_forecast_config` function remains the single source of truth for the
data, pipelines, network architecture, and checkpoint recovered from the
training run.

The experiment defaults to one GPU, true FP32 inference, one ensemble member,
EMA weights, and the existing ten-day, six-hour forecast schedule. Runtime
date ranges and output recreation remain CLI arguments.

## Validation

A Hydra composition test will verify the dedicated experiment's defaults. A
resolution check against the completed training run will verify that the final
network target is `SameArchLonRopeLatPETransformer` and the checkpoint is
`data/models/det_lonrope/best.ckpt`.
