# Deterministic Longitude-Circular Forecast Configuration Design

## Goal

Add a dedicated forecast experiment for the completed deterministic
longitude-circular model so users do not need to select the baseline
deterministic forecast experiment.

## Design

Create `same_arch_det_lon_circular_forecast.yaml` as a thin experiment. It
selects the deterministic forecast wrapper and points `training_run_dir` to
`data/models/det_lon_circular_001`. The existing training-config resolver will
restore the data, pipelines, circular network, and checkpoint from that run.

The defaults use EMA weights, one ensemble member, one GPU, true FP32, and the
existing ten-day forecast schedule. Initialization dates remain required CLI
arguments.

## Validation

A Hydra composition test will verify the dedicated defaults. A real resolution
check against the completed training run will confirm the circular network and
checkpoint are selected.
