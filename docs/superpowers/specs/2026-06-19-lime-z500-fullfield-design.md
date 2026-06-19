# LIME Z500 Full-Field Design

## Goal

Build a new full-field Z500 LIME analysis chain for the same-arch flow model without changing the existing BINX LIME scripts.

The new chain explains how perturbed initial conditions map to perturbed ensemble-mean Z500 forecasts at lead 1, 3, 5, and 7 days. It uses the full global Z500 field as the fitting target, works in nondimensional space, shares one coefficient across all levels and grid points of each physical input variable, and saves a spatial intercept field.

## New Scripts

Create three new scripts:

- `evaluation/lime/run_lime_z500_fullfield_forecasts.py`
- `evaluation/lime/run_lime_z500_fullfield_fit.py`
- `evaluation/lime/run_lime_z500_fullfield_viz.py`

Keep these existing scripts unchanged:

- `evaluation/lime/run_lime_forecasts.py`
- `evaluation/lime/run_lime_fit.py`
- `evaluation/lime/run_lime_viz.py`

The new forecast script must be runnable through the existing tmux wrapper by setting:

```bash
LIME_SCRIPT=evaluation/lime/run_lime_z500_fullfield_forecasts.py \
bash evaluation/lime/run_lime_forecasts_tmux.sh --overwrite
```

## Forecast Script Design

`run_lime_z500_fullfield_forecasts.py` loads the trained flow model using the same pattern as `evaluation/lime/run_lime_forecasts.py`:

- Build a minimal OmegaConf forecast config.
- Set `training_run_dir`.
- Call `resolve_forecast_config`.
- Create `lightning.fabric.Fabric`.
- Call `load_forecast_model`.

Default model-loading options:

```text
training_run_dir = data/models/flow_train_003
ckpt_path         = data/models/flow_train_003/best.ckpt
load_ema          = true
precision         = 32-true
```

The CLI should allow overriding these defaults, but the default run should load `data/models/flow_train_003/best.ckpt` with EMA weights and 32-bit precision.

The flow model predicts residuals internally, but `ForecastModel.advance(n=1)` returns `result["truth"]`, which is the complete next state. The script must extract Z500 from `result["truth"]`, not from a raw residual.

For each blocking event:

1. Load the event start date and corresponding analysis initial condition `x0`.
2. Run the baseline forecast from `x0`.
3. Load 40 LAF-LIME perturbations from `constrained_laf_perturbation`.
4. For every perturbation lag, run both signs:
   - `x_i = x0 + delta_i`
   - `x_i = x0 - delta_i`
5. Each signed perturbation is treated as an independent ensemble forecast system.
6. Baseline and every perturbation use the same ordered 10 member seeds.
7. Forecast horizon is 7 days.
8. Save only lead day 1, 3, 5, and 7, corresponding to 6-hour steps 4, 12, 20, and 28.

The default member seeds should be explicit and reproducible:

```text
1001,1002,1003,1004,1005,1006,1007,1008,1009,1010
```

The same seed at the same member index must be used for:

- baseline member `m`;
- every perturbed system member `m`.

This avoids mixing stochastic ODE noise into perturbation differences.

### Multi-GPU Acceleration

The forecast jobs are independent across events, baseline systems, perturbation samples, and members. When multiple GPUs are requested, the script should use task-level parallelism instead of DDP over one forecast:

- parse `--devices` as either an integer count or comma-separated GPU IDs;
- launch one worker process per GPU;
- each worker loads the same model checkpoint on its assigned GPU;
- split independent forecast tasks across workers;
- preserve the same ordered member seed policy for every baseline and perturbed system;
- write results without races by either returning arrays to the parent process for assembly or writing per-worker temporary outputs that the parent merges.

The single-GPU path remains the default and must produce the same zarr schema as the multi-GPU path. Multi-GPU parallelism is an acceleration option only; it must not change numerical meaning, sample ordering, seed ordering, or output dimensions.

## Forecast Output

Default output:

```text
data/lime_analysis/lime_z500_fullfield_forecasts.zarr
```

Coordinates:

```text
event
sample
member
lead_day
longitude
latitude
```

The `sample` axis has length `2 * n_lags`, with `n_lags=40` by default. It encodes the signed perturbation systems:

```text
sample_lag(event, sample)
sample_sign(event, sample)   # +1 or -1
```

Required data variables:

```text
z500_baseline_member(event, member, lead_day, longitude, latitude)
z500_baseline_mean(event, lead_day, longitude, latitude)

z500_pert_member(event, sample, member, lead_day, longitude, latitude)
z500_pert_mean(event, sample, lead_day, longitude, latitude)

sample_lag(event, sample)
sample_sign(event, sample)
ensemble_seed(member)
```

Z500 is saved as the complete physical forecast field. If the model output stores geopotential, the saved values can remain in the model's native Z500 units, but the zarr attributes must record whether division by `9.80665` is needed for geopotential height interpretation. The fitting script handles nondimensionalization with training statistics, not by climatological anomaly subtraction.

## Fitting Script Design

`run_lime_z500_fullfield_fit.py` reads:

- `data/lime_analysis/lime_z500_fullfield_forecasts.zarr`
- LAF-LIME perturbations zarr, for reconstructing the perturbed initial conditions and distances
- model stats file, for input and Z500 nondimensionalization

The fitting target is not baseline Z500. The fit uses only the 80 perturbed systems as LIME samples:

```text
Y_i(lon, lat) = standardized z500_pert_mean_i(lon, lat)
```

Baseline is used only to:

- define the original input `x0`;
- reconstruct `x_i = x0 +/- delta_i`;
- compute the LIME distance `distance_i = ||x_i - x0|| = ||delta_i||`;
- provide a reference forecast saved for downstream diagnostics.

For the input side:

```text
X_i = standardized(x_i) = (x_i - in_mean) / in_std
```

For the output side:

```text
Y_i = standardized(Z500_pert_mean_i)
```

Use the Z500 channel's training statistics from the stats file. If channel-level spatial statistics are one-dimensional, broadcast them over longitude and latitude. If spatial statistics are present, preserve their spatial layout.

## Linear Model

For each event and lead day, fit:

```text
Z500_hat_i(lon, lat)
= beta0(lon, lat)
+ beta_Z    * sum_level X_i,Z(level, lon, lat)
+ beta_U    * sum_level X_i,U(level, lon, lat)
+ beta_V    * sum_level X_i,V(level, lon, lat)
+ beta_T    * sum_level X_i,T(level, lon, lat)
+ beta_Q    * sum_level X_i,Q(level, lon, lat)
+ beta_W    * sum_level X_i,W(level, lon, lat)
+ beta_U10m * X_i,U10m(lon, lat)
+ beta_V10m * X_i,V10m(lon, lat)
+ beta_T2m  * X_i,T2m(lon, lat)
+ beta_MSLP * X_i,MSLP(lon, lat)
```

Important constraints:

- `beta(event, lead_day, variable)` has 10 scalar coefficients.
- For a multi-level variable, all pressure levels share the same scalar coefficient.
- For every variable, all grid points share the same scalar coefficient.
- The intercept is a spatial field:

```text
intercept(event, lead_day, longitude, latitude)
```

The `sum_level` terms are not a preprocessing compression step. They are the algebraic consequence of sharing one coefficient across all levels of the same variable.

## Objective Function

Fit a weighted Ridge model:

```text
min_beta sum_i w_i * mean_lonlat[
    (Y_i(lon, lat) - Z500_hat_i(lon, lat))^2
] + lambda * ||beta||_2^2
```

where:

```text
distance_i = ||delta_i||
w_i = exp(-distance_i^2 / kernel_width^2)
```

The default `kernel_width` is the median of the 80 distances for the current event. A CLI option should allow overriding the kernel width.

The distance is computed from the perturbation itself, not from the perturbed full initial condition:

```text
distance_i = ||x_i - x0|| = ||delta_i||
```

The features in the linear predictor come from the perturbed full initial condition:

```text
X_i = standardized(x0 +/- delta_i)
```

## Fit Output

Default output:

```text
data/lime_analysis/lime_z500_fullfield_beta.zarr
```

Required data variables:

```text
beta(event, lead_day, variable)
intercept(event, lead_day, longitude, latitude)

ridge_lambda(event, lead_day)
weighted_mse(event, lead_day)
r2(event, lead_day)

lime_distance(event, sample)
lime_weight(event, sample)
sample_lag(event, sample)
sample_sign(event, sample)
```

Coordinates:

```text
variable_name(variable) = Z, U, V, T, Q, W, U10m, V10m, T2m, MSLP
lead_day(lead_day) = 1, 3, 5, 7
```

## Visualization Script Design

`run_lime_z500_fullfield_viz.py` reads:

- `data/lime_analysis/lime_z500_fullfield_beta.zarr`
- optionally `data/lime_analysis/lime_z500_fullfield_forecasts.zarr`

Default output directory:

```text
evaluation/lime/figures_z500_fullfield_lime/
```

Required figures:

1. Variable beta bar charts:

```text
z500_fullfield_beta_bar_eventXX_leadYYd.png
```

Each figure shows the 10 variable coefficients for one event and one lead day, sorted by absolute coefficient magnitude.

2. Variable beta heatmaps:

```text
z500_fullfield_beta_heatmap_eventXX.png
z500_fullfield_beta_heatmap_mean.png
```

Rows are variables, columns are lead days, color is beta.

3. Fit quality:

```text
z500_fullfield_fit_quality.png
```

Shows `weighted_mse` and `r2` by event and lead day.

4. Spatial intercept:

```text
z500_fullfield_intercept_eventXX_leadYYd.png
```

Shows the spatial intercept field for a selected event and lead.

5. Optional forecast spread diagnostics, when forecast zarr is supplied:

```text
z500_fullfield_forecast_spread_eventXX_leadYYd.png
```

This compares baseline ensemble mean with the spatial standard deviation or RMS of the 80 perturbation ensemble means.

## Testing Requirements

Add unit tests that do not require loading the real model:

1. Forecast output assembly:
   - verifies expected dimensions for baseline and perturbed Z500 variables;
   - verifies `sample_lag`, `sample_sign`, and `ensemble_seed` coordinates.

2. Seed policy:
   - uses a dummy stochastic model to verify baseline and perturbed forecasts reuse the same ordered member seeds.

3. Task partitioning:
   - verifies a multi-device task partition preserves sample ordering and covers every baseline and perturbed forecast task exactly once.

4. Feature construction:
   - verifies standardized perturbed initial states are used for model features;
   - verifies multi-level variables are represented by level sums in the linear predictor;
   - verifies beta remains one scalar per variable.

5. Distance and weights:
   - verifies `distance_i = ||delta_i||`;
   - verifies `+delta` and `-delta` have the same distance and same weight.

6. Ridge fitting:
   - synthetic data with known coefficients recovers `beta(event, lead_day, variable)`;
   - verifies intercept is a spatial field.

7. Visualization:
   - builds a tiny synthetic beta zarr and verifies the expected PNG files are written.

## Operational Notes

The forecast zarr can be large because it stores:

```text
events * 80 samples * 10 members * 4 lead days * 64 * 32
```

for perturbed forecasts, plus baseline members and ensemble means. This is intentionally much smaller than saving all variables and levels, because only Z500 is needed for fitting.

The existing BINX LIME scripts remain available for the previous scalar BINX workflow.
