# ERA5 LWA Hovmoller of blocking and non-blocking events design

## Objective

Show how column-averaged local wave activity, its zonal flux and the
convergence of that flux evolve in ERA5 around the European blocking events
and the matched non-blocking days of the onset feature swap runs. The figure
gives the observed background of the steered-minus-original budgets of
`analyze_lwa_budget`.

## Script

- New module `evaluation/sae/wave_flow/era5_lwa_hovmoller.py`, run as
  `python -m evaluation.sae.wave_flow.era5_lwa_hovmoller`.
- No model is run; only ERA5 is read.

## Events and Day 0

- The two onset swap runs are found with
  `analyze_blocking_meridional_gradient.run_directory`. Each run is looked up
  once with `init_group` `blocking` and once with `non_blocking`. Both lookups
  share `--swap-dir`, `--n-top` (default 10), `--lead` (default 1),
  `--scope` (default `region`), `--split-analysis` (default off) and
  `--lifecycle` (default on). `blocking_inits` is `pre-onset`.
- `--blocking-run-dir` and `--non-blocking-run-dir` name a run directly and
  replace the lookup for that group.
- The events of a group are the `inits` of its `run_parameters.json`. With the
  defaults there are 8 blocking events and 5 non-blocking controls.
- In both groups, Day 0 = init + `lead` days, where `lead` is the run's
  recorded `arguments.lead`.
- Checks:
  - Blocking group: every Day 0 equals the `event_start` of the kept row of
    `onset_inits.csv` whose `init_date` is that init.
  - Non-blocking group: every init equals the `control_date` of a row of
    `control_inits.csv`.
  - A missing file, a missing row or a mismatch raises `ValueError`, naming
    the event.
- Both runs must record the same ERA5 store (`arguments.input`); otherwise
  `ValueError`.
- `--store` overrides the recorded store.

## Data window

- The window of each event runs from Day -7 00 UTC to Day +7 18 UTC, every
  6 h, giving 60 states. The half-width is `--half-window-days` (default 7).
- T, U and V are read on every pressure level of the store with the reader
  of `export_multilevel`:
  - `plot_sae_single_feature._open_analysis` to open the store;
  - `variable_names("temperature")` for the channel names;
  - `multilevel_fields` to build the fields.
- Every window time must be in the store. Otherwise `ValueError` lists the
  missing times.

## Computation

- Every state goes through `compute_lwa.falwa_terms`, with `--kmax` (default
  21) and `--dz` (default 1000 m). From its output the script keeps:
  - `lwa`, which is ⟨A⟩ in m s-1;
  - `zonal_flux`, which is ⟨F_λ⟩ in m2 s-2;
  - `zonal_flux_convergence`, which is term I in m s-1 day-1.
  
  The definitions and units are exactly those of `compute_lwa`.
- A state where falwa fails raises `RuntimeError`, naming the event and the
  time. With `--skip-failed` the state is stored as NaN and listed in
  `run_parameters.json`. A missing falwa installation raises `ImportError` in
  both cases.
- Each event is cached in its group's output folder as
  `lwa/<group>_<Day0 YYYY-MM-DD>.nc`. The cache holds the three fields with
  dims `(time, latitude, longitude)`, plus `valid_time` and `relative_hours`.
  A cached event is reused unless `--overwrite` is given.
- Weighting: by default, the daily fields are multiplied back by
  cos(latitude), so the figures show falwa's own output:
  - ⟨A⟩cosφ (`lwa_baro`);
  - ⟨F_λ⟩cosφ = F1 + F2 + F3;
  - term I as the tendency of ⟨A⟩cosφ, still per day.
  
  `--divide-cos` keeps the `compute_lwa` fields instead. The cache always
  holds the `compute_lwa` fields, so switching between the two needs no
  recomputation.
- Daily means: the four states of each relative day d (−7 … +7) are averaged.
  This gives 15 rows that match the daily TM classification. A day with a
  NaN state averages its finite states.

## Composite

- Latitude: the fields at the single latitude `--latitude` (default
  60 N), with no band mean. A latitude between two grid rows is
  interpolated linearly in latitude between them; a latitude on a grid
  row takes that row. A latitude outside the grid raises `ValueError`.
- Longitudes: `--longitudes WEST EAST` (default -90 120), drawn in
  [-180, 180) and ordered west to east.
- Event mean: each event has equal weight; NaN is ignored. The number of
  finite events per day and longitude is stored.

## Figure

- File: `era5_lwa_hovmoller.png`, 2 rows x 3 columns.
- Rows:
  - row 1: blocking (n = 8);
  - row 2: non-blocking (n = 5).
  
  The count n is printed in each row label.
- Columns:
  - column 1: `LWA <A> (wave activity)`, in m/s;
  - column 2: `Zonal LWA flux <F_lambda> (zonal transport)`, in m2/s2;
  - column 3: `Zonal LWA flux convergence (accumulation)`, in m/s/day.
- Axes:
  - x is longitude (E);
  - y is the relative day, −7 … +7, increasing upward as in the Hovmoller of
    `analyze_lwa_budget`.
- Colour scales:
  - Each column has one colour scale and one colourbar, shared by both rows.
  - ⟨A⟩ uses a sequential map from 0 to the 98th percentile.
  - ⟨F_λ⟩ and the convergence use `RdBu_r`, symmetric about 0, with the
    limit at the 98th percentile of |value|.
- Marks:
  - a horizontal line at Day 0;
  - dotted vertical lines at the box longitudes 0 and 60 E.
- All figure text is in English. `--dpi` defaults to `common.DEFAULT_DPI`.

## Outputs

All outputs go to `--output-dir` (default `evaluation/sae_wave_flow/era5_events`):

- `era5_lwa_hovmoller.png`.
- `events/<group>_<Day0 YYYY-MM-DD>.png`: one 1 x 3 figure per event, with
  the same columns, marks and axes as the composite. Each column has one
  colour scale, shared by all events of both groups, so the events can be
  compared directly.
- `era5_lwa_hovmoller.nc`, with variables:
  - daily fields at the latitude per event, dims
    `(group, event, day, longitude)`;
  - their composite, dims `(group, day, longitude)`;
  - the finite-event counts;
  - coordinates for the Day 0 date and the init of each event.
- `lwa/<group>_<YYYY-MM-DD>.nc`, the per-event caches.
- `run_parameters.json`, recording:
  - the arguments;
  - both run directories;
  - the store;
  - the events with their init and Day 0;
  - kmax and dz;
  - failed states.

## Testing

`tests/test_sae_wave_flow_era5_lwa_hovmoller.py` covers the following. It
uses a stand-in for `falwa_terms` and synthetic runs and stores, so no real
falwa is run.

- Event resolution:
  - Day 0 = init + lead for both groups;
  - the `onset_inits.csv` and `control_inits.csv` checks and their errors;
  - the error when the two runs record different stores.
- The window: 60 times, the error for times missing from the store, and the
  daily means.
- Failure handling: the error by default, NaN with `--skip-failed`, and
  `ImportError` passing through.
- Caching: reuse, and recomputation with `--overwrite`.
- The latitude line (a grid row, linear between rows, the error outside
  the grid), the longitude window and the composite, including NaN
  events.
- The figure is written with a 2 x 3 layout, and `main` runs end to end on the
  synthetic data.
