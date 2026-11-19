# Winter blocking LWA flux capacity (training period) design

## Objective

Plot, for the winter (DJF) European blocking days of the training period
1979-2018, the zonal LWA flux ⟨F_λ⟩ against the column LWA ⟨A⟩cosφ in the
blocking box, with the fitted flux-capacity parabola F = C·A − α·A², as in
Fig. 4 of Nakamura and Huang (2018, Science, "Atmospheric blocking as a
traffic jam in the jet stream"). The figure shows where observed winter
blocking days sit relative to the capacity A_c = C / (2α).

## Script

- New module `evaluation/sae/wave_flow/train_blocking_flux_capacity.py`,
  run as `python -m evaluation.sae.wave_flow.train_blocking_flux_capacity`.
- No model is run; only ERA5 of the training store is read.

## Days

- Events: `event_catalog.csv` of `--catalog-dir` (default
  `evaluation/european_blocking_lifecycle/train_19790101_20181231_event5d`,
  written by `build_blocking_lifecycle_dataset`): 341 TM European blocking
  events of at least 5 days.
- Blocking days: every day from `start_date` to `end_date` of every event.
- Winter: a day is kept when its own month is December, January or
  February (`WINTER_MONTHS`). An event crossing into March or out of
  November keeps only its winter days. With the default catalog this gives
  809 days.
- Every day carries its `event_id`.
- No control days and no other season.

## Data

- Store: `--store`, default `TRAIN_PATH` of
  `build_blocking_lifecycle_dataset` (the training zarr of
  `configs/data/same_arch_det.yaml`, 1979-01-01 to 2018-12-31 18 UTC,
  every 6 h, 13 levels, packed `truth`).
- States: 00, 06, 12 and 18 UTC of every kept day.
- Reading: the kept days are grouped into runs of consecutive days. Each
  run is read in one slice of the store, holding only the temperature, U
  and V channels (`export_multilevel.variable_names("temperature")`), and
  loaded into memory. That subset then goes through
  `era5_lwa_hovmoller.read_window`, which builds the
  `(time, pressure, latitude, longitude)` fields. One slice per run avoids
  reading all ten channels of a 100-step chunk for every state.
- A time absent from the store raises `ValueError` (from `read_window`).

## Computation

- Every state goes through `era5_lwa_hovmoller.event_fields`, which calls
  `compute_lwa.falwa_terms` (falwa 2.3.2, `QGFieldNH18`) with `--kmax`
  (default 21) and `--dz` (default 1000 m).
- Daily mean: the finite states of a day are averaged
  (`era5_lwa_hovmoller.daily_means`). A day with no finite state is NaN.
- falwa's own output: `era5_lwa_hovmoller.falwa_weighted` multiplies the
  fields back by cos(latitude), giving
  - `lwa` = ⟨A⟩cosφ (falwa `lwa_baro`, m s-1);
  - `zonal_flux` = ⟨F_λ⟩ = F1 + F2 + F3 (m2 s-2), the axes of NH18.
- Box mean: `common.box_mean` over `--box` (default 0-60 E, 50-75 N,
  `common.ANALYSIS_BOX`), cos(latitude) weighted. One point (A, F) per day.

## Fit

- `analyze_flux_capacity.fit_capacity` on all finite winter blocking days:
  least squares of F = C·A − α·A² through the origin. It returns C (m s-1),
  α (dimensionless), F_max = C² / (4α), A_c = C / (2α), R² and n. F_max and
  A_c are NaN unless C > 0 and α > 0.
- Binned means: `--n-bins` (default 12) equal-width bins of A between its
  1st and 99th percentiles. For each bin with at least `MIN_BIN_DAYS` (10)
  days: mean F and its 95 % interval (1.96 standard errors).
- `frac_above_A_c`: share of the winter blocking days with A > A_c.
- Caveat, stated in the module docstring: only blocking states are sampled,
  so most points lie at large A. The left branch of the parabola is
  constrained mainly by the fit passing through the origin.

## Figure

- `lwa_flux_scatter.png`, one panel.
- Points: one per winter blocking day, red, semi-transparent.
- Fitted parabola in black from A = 0 to the largest A.
- Binned means as black squares with 95 % error bars.
- A_c as a dashed vertical line, F_max as a dashed horizontal line.
- Text box: C, α, F_max, A_c, R², number of days and events,
  `frac_above_A_c`.
- Axes: x "⟨A⟩cosφ (m s⁻¹)", y "⟨F_λ⟩ (10² m² s⁻²)". F is fitted in
  m2 s-2 and only drawn divided by 100, as in `analyze_lwa_budget`.
- Bold title: "DJF European blocking days, 1979-2018", with the box below
  in a smaller line.

## Outputs

In `--output-dir` (default `evaluation/sae_wave_flow/train_flux_capacity`):

- `daily_fields.nc`: cache of the daily gridded `lwa` and `zonal_flux`
  (falwa weighted), dims `(date, latitude, longitude)`, with `event_id` and
  the number of finite states on `date`. Attributes record the store,
  `kmax` and `dz`.
  - Days already in the cache are not recomputed. New days are computed and
    added.
  - `--overwrite` recomputes every day.
  - A cache recorded with another store, `kmax` or `dz` raises
    `ValueError` asking for `--overwrite`.
- `daily_box_means.csv`: `date`, `event_id`, `lwa`, `zonal_flux`.
- `fit_parameters.csv`: one row with C, alpha, F_max, A_c, r2, n_days,
  n_events, frac_above_A_c and the box.
- `lwa_flux_scatter.png`.
- `run_parameters.json`: arguments, catalog, store, box, day and event
  counts, failed states.

## Command line

`--catalog-dir`, `--store`, `--box WEST EAST SOUTH NORTH`, `--kmax`, `--dz`,
`--n-bins`, `--skip-failed`, `--overwrite`, `--output-dir`, `--dpi`.

## Errors

- Missing `event_catalog.csv`: `FileNotFoundError` naming
  `build_blocking_lifecycle_dataset`.
- No winter day in the catalog: `ValueError`.
- A falwa failure raises `RuntimeError` (from `event_fields`). With
  `--skip-failed` the state is NaN and listed in `run_parameters.json`; a
  day left without finite states is left out of the fit and the figure.
- Fewer than three finite days: the fit is NaN (`fit_capacity`) and the
  figure is drawn without the parabola, A_c or F_max.

## Tests

New file `tests/test_sae_wave_flow_train_flux_capacity.py`, on a synthetic
catalog, a small synthetic store in the training layout and a stand-in for
`compute_lwa.falwa_terms` (as in `test_sae_wave_flow_era5_lwa_hovmoller.py`):

- winter day selection: months, an event crossing February into March, and
  the `event_id` of each day;
- grouping of days into runs of consecutive days;
- daily box means equal the stand-in fields times cos(latitude), averaged
  over the box;
- the fit recovers a known parabola, and `frac_above_A_c` and the binned
  means are correct;
- the cache: a second run computes nothing new, `--overwrite` recomputes, a
  mismatched `kmax` raises;
- `main` writes every output;
- errors: missing catalog, no winter day, failed state with and without
  `--skip-failed`.

## Out of scope

- Control (non-blocking) days, other seasons, other boxes in one run.
- Forecasts and the swap runs.
