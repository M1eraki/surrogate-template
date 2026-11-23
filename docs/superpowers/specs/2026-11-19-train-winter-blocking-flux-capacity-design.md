# Winter blocking LWA flux capacity (training period) design

## Objective

Plot, for the winter (DJF) European blocking days of the training period
1979-2018, the zonal LWA flux ⟨F_λ⟩ against the column LWA ⟨A⟩cosφ at a
fixed point (default 30 E, 45 N), with the fitted flux-capacity parabola F = C·A − α·A², as in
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
- Point value: the fields at `--point` (default 30 E, 45 N), linear in
  latitude and longitude between the four grid points around it
  (`point_values`; periodic in longitude on a global grid). One point
  (A, F) per day. (Revised 2026-11-20: the first version took the
  cos(latitude)-weighted mean over the box 0-60 E, 50-75 N; its fit had
  α < 0.)

## Fit

- `fit_parabola` on all finite winter blocking days: least squares of
  F = F₀ + C·A − α·A² with a free intercept F₀ (revised 2026-11-20; the
  first version used `analyze_flux_capacity.fit_capacity`, through the
  origin). It returns F₀ (m2 s-2), C (m s-1), α (dimensionless), the vertex
  A_c = C / (2α), F_max = F₀ + C² / (4α), R² and n. F_max and A_c are NaN
  unless C > 0 and α > 0; everything but n is NaN with fewer than three
  distinct values of A.
- Binned means: `--n-bins` (default 12) equal-width bins of A between its
  1st and 99th percentiles. For each bin with at least `MIN_BIN_DAYS` (10)
  days: mean F and its 95 % interval (1.96 standard errors).
- `frac_above_A_c`: share of the winter blocking days with A > A_c.
- Caveat, stated in the module docstring: only blocking states are sampled,
  so the parabola rests on their range of A; an A_c beyond it is an
  extrapolation.

## Figure

- `lwa_flux_scatter.png`, one panel.
- Points: one per winter blocking day, red, semi-transparent.
- Fitted parabola in black over the days' range of A (2 % margin).
- Binned means as black squares with 95 % error bars.
- A_c as a dashed vertical line, F_max as a dashed horizontal line.
- Text box: C, α, F_max, A_c, R², number of days and events,
  `frac_above_A_c`. Without a maximum (α ≤ 0 or C ≤ 0) F_max, A_c and the
  share are replaced by "No flux maximum (α ≤ 0)" (or "(C ≤ 0)").
- Axes: x "⟨A⟩cosφ (m s⁻¹)", y "⟨F_λ⟩ (10² m² s⁻²)". F is fitted in
  m2 s-2 and only drawn divided by 100, as in `analyze_lwa_budget`.
- Bold title: "DJF European blocking days, 1979-2018", with the point
  below in a smaller line ("Daily values at 30°E, 45°N").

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
- `daily_point_values.csv`: `date`, `event_id`, `n_states`, `lwa`,
  `zonal_flux`.
- `fit_parameters.csv`: one row with intercept, C, alpha, F_max, A_c, r2,
  n_days,
  n_events, frac_above_A_c and the point (`lon`, `lat`).
- `lwa_flux_scatter.png`.
- `run_parameters.json`: arguments, catalog, store, point, day and event
  counts, failed states.

## Command line

`--catalog-dir`, `--store`, `--point LON LAT`, `--kmax`, `--dz`, `--n-bins`,
`--skip-failed`, `--overwrite`, `--output-dir`, `--dpi`.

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
- point values are linear between the grid points, wrap across 0 E and
  refuse a latitude off the grid;
- the fit recovers a known parabola, and `frac_above_A_c` and the binned
  means are correct;
- the cache: a second run computes nothing new, `--overwrite` recomputes, a
  mismatched `kmax` raises;
- `main` writes every output;
- errors: missing catalog, no winter day, failed state with and without
  `--skip-failed`.

## Revision 2026-11-20: two fluxes

- The cache also keeps F1, F2 and F3 (`zonal_flux_f1` ... `_f3`, falwa
  weighted), through a new `names` argument of
  `era5_lwa_hovmoller.event_fields` (default unchanged). A cache without
  them raises `ValueError` asking for `--overwrite`.
- Two fluxes are drawn against A and fitted separately: F1 + F3 (yellow
  days and parabola) and F1 + F2 + F3 (blue). Their binned means, A_c and
  F_max lines and fit text use a darker shade of the same colour; the fit
  text of both stands in one framed box right of the panel.
- `fit_parameters.csv` holds one row per flux (`flux` = `F1+F3` or
  `F1+F2+F3`); `daily_point_values.csv` adds the three parts and
  `zonal_flux_f13`.

## Revision 2026-11-20: four locations, no fit text

- `--longitudes` (default 15 30 45 60) on `--latitude` (default 45)
  replace `--point`; one panel per location, two columns (2 x 2 by
  default), titled "15°E, 45°N" ..., each with its own axes, one legend
  below the panels; the sample in the title.
- The fit text box is gone: the parameters are in `fit_parameters.csv`
  (one row per location and flux, with `lon`, `lat` and
  `A_c_within_days`) and printed.
- A_c and F_max lines are drawn only when A_c lies within the days' range
  of A, so a far extrapolated vertex does not stretch the axes.
- `daily_point_values.csv` holds one row per day and location.

## Revision 2026-11-20: 4-day means

- Every point drawn and fitted is a mean over `--average-days` (default 4)
  days (`block_means`): the days of every event are cut into runs of
  consecutive days and every run into non-overlapping blocks of that many
  days from its first day; a shorter tail is left out; a block with a NaN
  day is NaN. Blocks never span two events. `--average-days 1` gives daily
  points.
- New output `block_means.csv` (the points); `fit_parameters.csv` gains
  `average_days`, and `n_days`, `A_c_within_days` become `n_points`,
  `A_c_within_range`.
- `--n-bins` defaults to 8 (about a quarter of the points of daily
  values); `MIN_BIN_DAYS` becomes `MIN_BIN_POINTS`.
- The title says "4-day means" and gives the number of means, days and
  events on a second line.

## Revision 2026-11-20: box panel

- A last panel shows the cos(latitude) weighted mean over `--box`
  (default 0-60 E, 50-75 N; `box_values`, `common.box_mean`), titled
  "0–60°E, 50–75°N mean". With the four points this makes five panels in
  3 x 2; the legend fills the free sixth panel (below the panels only when
  no panel is free).
- Tables gain `location` (the panel title); `lon` and `lat` are NaN for
  the box. `run_parameters.json` records `box`.

## Revision 2026-11-20: nearest grid point

- A point takes the values of its nearest grid point as they are, not
  interpolated (`nearest_grid_point`, `point_values`). Distances are taken
  in latitude and, periodically, in longitude; a point midway between two
  rows takes the northern one, midway between two columns the eastern one.
  On the 5.625° grid 15, 30, 45 and 60°E on 45°N take 16.875, 28.125, 45
  and 61.875°E on 47.8125°N (45°N lies midway between 42.1875 and
  47.8125°N).
- Tables gain `grid_lon` and `grid_lat`, the grid point used. A point taken
  at another grid point is titled by it, "nearest to" the point asked for
  on a second line.

## Out of scope

- Control (non-blocking) days, other seasons, other boxes in one run.
- Forecasts and the swap runs.
