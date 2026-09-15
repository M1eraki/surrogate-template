# All-2020 BINX SHAP Beeswarm Design

## Goal

Explain how ten physical initial-condition variable groups affect
ensemble-mean Ural-blocking BINX forecasts for every six-hour initialization
in 2020, and visualize the resulting distribution with SHAP beeswarm plots.

The implementation adds two scripts without changing the existing
single-initialization SHAP runner:

```text
evaluation/lime/run_group_shap_flow_ensemble_binx_all_2020.py
evaluation/lime/plot_group_shap_flow_ensemble_binx_all_2020.py
```

## Analysis Population

Read the analysis Zarr time coordinate and select all initialization times in
the half-open interval `[2020-01-01 00:00, 2021-01-01 00:00)`. The expected
six-hourly leap-year population is 1,464 initializations. Year-end
initializations remain eligible even though their forecast valid dates extend
into 2021.

The runner accepts `--year`, defaulting to 2020, while retaining the defined
six-hour cadence and validating missing, duplicate, or irregular timestamps.

## SHAP Forecast Target

The players are the same ten groups used by
`run_group_shap_flow_ensemble_binx.py`:

```text
Z, U, V, T, Q, W, U10m, V10m, T2m, MSLP
```

For each initialization and coalition, groups with value zero are replaced in
the initial condition by climatology matched on 366-day day-of-year and UTC
hour. The autoregressive forecast then evolves all variables normally.

The default forecast leads are 1, 3, 5, and 7 days. For initialization `t`,
coalition `S`, and lead `l`, the explained response is ensemble-mean BINX:

```text
f(t, S, l) = mean_member(BINX(t, S, member, l))
```

Use the ten ordered ensemble seeds 1001 through 1010 for every coalition and
every initialization. Reusing seeds is required common-random-number control;
changes in stochastic members must not be attributed to input groups.

The default estimator is permutation grouped SHAP with 50 sampled group
orderings and random seed 0. Generate the permutations and unique prefix
coalitions once per process and reuse them for all initializations. Retain an
exact mode for small validation subsets. With ten groups, 50 permutations
produce at most 452 unique coalitions.

## Feature Value

Each beeswarm point needs a scalar feature value for its initialization and
group. Load `in_std`, `lat_weights`, and channel metadata from the same model
training statistics file used by the forecast. Do not estimate scales from
the 2020 evaluation population and do not use `res_std`.

For channel `c`, define the standardized real-minus-climatology anomaly:

```text
a_c(t, lon, lat) =
    (x_c(t, lon, lat) - x_clim_c(t, lon, lat)) /
    (in_std_c + 1e-8)
```

`in_mean` cancels from the difference. For group `g`, calculate the global,
latitude-area-weighted RMS:

```text
feature_value(t, g) = sqrt(
    mean_channel_in_group(
        weighted_mean_lon_lat(a_c(t, lon, lat)^2, lat_weights)
    )
)
```

Normalize latitude weights by their actual sum in the calculation, even when
the stored weights already have mean one. Give every channel equal weight;
therefore a thirteen-level upper-air variable is not larger merely because it
has more channels. Reject zero/non-finite channel scales and non-finite input
or result values.

The saved feature value is the raw non-negative dimensionless RMS. Any color
normalization belongs only to plotting.

## Compute Runner

Load the model, statistics, analysis data, climatology, blocking mode, BINX
cache, coalitions, and seed list once per worker process. Iterate selected
initializations and reuse those objects.

For each initialization:

1. Select the real 82-channel initial state and full truth template.
2. Select matching day-of-year/hour climatology as the background.
3. Compute all ten feature values.
4. Build every selected coalition initial condition.
5. Run the ten-member forecast through the maximum requested lead.
6. Calculate per-member BINX at every requested lead.
7. Average BINX over members and calculate grouped SHAP values.
8. Validate SHAP additivity and all required finite values.
9. Atomically save one NetCDF shard through a temporary sibling file.

Each shard stores at least:

```text
coalition_mask(coalition, group)
binx_member(coalition, member, lead)
binx_mean(coalition, lead)
binx_std(coalition, lead)
shap_value(lead, group)
abs_shap_value(lead, group)
feature_value(group)
binx_background(lead)
binx_original(lead)
additivity_error(lead)
```

Coordinates and metadata include initialization time, valid times, lead days
and steps, group names, ensemble seeds, SHAP method, permutation count and
seed, checkpoint/config paths, analysis/climatology/statistics paths,
background definition, feature-value formula, and latitude weighting.

Output names are timestamp based:

```text
<output-dir>/<year>/shap_YYYYMMDDTHHMM.nc
```

## Sharding, Resume, and Safety

Support these controls:

```text
--year 2020
--start-index 0
--end-index 1464
--stride 1
--device cuda:0
--resume
--overwrite
```

Indices refer to the sorted in-year initialization list, and the end index is
exclusive. When omitted, the end defaults to the number of selected times.
Interleaved workers can use starts `0..N-1` with stride `N`.

With `--resume`, validate an existing shard before skipping it. Validation
checks timestamp, required variables and dimensions, group order, lead days,
ensemble seeds, SHAP estimator configuration, feature-value definition, and
finite outputs. A corrupt or configuration-incompatible shard raises an error
rather than being silently skipped. `--overwrite` explicitly replaces an
existing shard. Temporary files never count as completed shards.

## Plot and Summary Runner

The plotting script globs the per-initialization NetCDF shards, validates
their shared configuration, rejects duplicate initialization times, and sorts
them chronologically. By default it requires the complete expected six-hourly
year; `--allow-incomplete` permits pilot and partial-run plots.

It does not write a merged annual NetCDF. It writes a compact long-form CSV:

```text
init_time, lead_day, group, shap_value, abs_shap_value, feature_value
```

The main figure is a 2-by-2 beeswarm for leads 1, 3, 5, and 7 days:

- horizontal position: signed SHAP contribution to ensemble-mean BINX;
- one point: one six-hour initialization;
- row: physical variable group;
- vertical displacement: density-aware beeswarm jitter;
- color: the corresponding group's feature value;
- blue: relatively low feature value; red: relatively high feature value;
- group order: descending mean absolute SHAP within each lead panel;
- x limits: one symmetric range shared by all four panels;
- a vertical reference line marks zero.

For color only, scale feature values separately within each group using robust
quantile bounds and clip outliers. This prevents physical groups with larger
raw RMS ranges from monopolizing the color scale. Preserve unscaled feature
values in every shard and in the CSV.

Save both publication PNG and vector PDF outputs. Plotting is independent of
the forecast model and can be repeated without rerunning SHAP.

## Validation and Testing

Focused tests cover:

- complete 2020 six-hour time selection and irregular-time rejection;
- CLI index slicing and stride behavior;
- channel-aligned standardized anomalies;
- global latitude-weighted group RMS, including equal channel weighting;
- common ensemble seeds and reused coalitions across initializations;
- per-initialization output schema and atomic filename behavior;
- resume validation for complete, corrupt, and incompatible shards;
- long-table assembly, chronological sorting, duplicate detection, and
  incomplete-year handling;
- robust per-group feature-color scaling;
- deterministic beeswarm placement and PNG/PDF smoke output using synthetic
  shards;
- a small orchestration test with model forecasts replaced by deterministic
  fakes.

Existing grouped-SHAP tests remain unchanged and must pass with the new test
suite.

## Operational Scale

The default configuration represents up to roughly 6.6 million member-level
seven-day forecast trajectories. Before the full run, execute a one-time and
small multi-time pilot, verify additivity, output validation, runtime, and
storage, then distribute disjoint index strides across GPUs.
