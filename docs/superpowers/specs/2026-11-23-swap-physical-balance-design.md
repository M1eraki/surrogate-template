# Hydrostatic and geostrophic balance of the swap forecasts design

## Objective

For every case of an onset feature swap run
(`feature_swap_onset_european_blocking`), measure the hydrostatic and
geostrophic balance along the forecast of:

- ERA5 at the valid times;
- the original forecast;
- every steered forecast (gamma).

The ERA5 reference of `evaluation/physical_balance/era5_reference`
(2020-2021, same grid, same formulas) gives the natural range.

The analysis answers two questions:

1. Does the forecast model drift away from balance with lead time
   (original - ERA5)?
2. Does the SAE intervention itself break the balance
   (steered - original), and by how much compared with the model's own
   drift?

No pass threshold is set.

## Scope

In scope:

- Both onset swap runs: `--init-group blocking` (suppression) and
  `non_blocking` (induction).
- Any other run named by `--run-dir`, including the `weaken` runs.
- Every case and every gamma of the chosen run.

Out of scope:

- New model runs beyond the one re-export of part 1.
- Thermal wind, PV and wave activity.
- Other grids than 5.625 deg.

## Part 1: extend `wave_flow.export_multilevel`

### Fields

The export keeps `temperature`, `u` and `v` and adds two fields on every
pressure level:

| Field | Content | Units |
|---|---|---|
| `z` | geopotential height | m |
| `q` | specific humidity | kg kg-1 |

- `z` is read from the packed `geopotential` channel by name and level.
  It is converted to height with the units resolved as
  `export_sae_dynamics_6hourly` resolves them, so `z300` and `z500`
  equal those of `dynamics_6hourly.nc`.
- `q` is read from `specific_humidity` and kept as stored.

Dims stay `(init, source, time, pressure, latitude, longitude)`.

### Checks

Nothing is written on any failure.

- `z` and `q` are finite.
- `z` increases upward: it strictly decreases along increasing pressure
  at every cell, state and source.
- `z500` lies within 4000-6500 m.
- `q` lies within -0.001 to 0.04 kg kg-1. A maximum above 1 is refused
  as g kg-1.
- Step 0 is identical in every source for all five fields (the existing
  day-0 check, now over the new fields too).
- The comparison with `dynamics_6hourly.nc` gains `z300` and `z500`
  next to U and V at 300 and 500 hPa.
  - Heights get their own tolerance, `--height-tolerance`, default
    0.5 m.
  - The comparison confirms the same rollout.

### File and compatibility

- The file name stays `pv_multilevel_6hourly.nc`.
- An existing export is replaced with `--overwrite`. The rollouts are
  deterministic, so T, U and V are unchanged and `compute_lwa` and the
  other readers are unaffected.
- The file grows to about 5/3 of its size, about 80 MB per case of five
  sources.
- The title attribute names T, U, V, Z and q.
- The module docstring is corrected: the export keeps
  `exporter.N_EXPORT_STATES` = 32 states (Day 0 to Day +7 18 UTC every
  6 h), not 29.

### Tests

Extend the existing `export_multilevel` tests:

- the synthetic store gets geopotential and specific-humidity channels;
- the new fields are written;
- each new check refuses a bad input: non-monotonic `z`, `q` in g/kg,
  and a `z500` that differs from `dynamics_6hourly.nc`.

## Part 2: computation (`physical_balance/analyze_swap_balance.py`)

### Inputs

- **Run.** Chosen by `gradient.add_run_arguments`: `--init-group`,
  `--n-top` (default 10), `--lead`, `--scope`, `--split-analysis`,
  `--lifecycle`, `--run-dir`, `--inits`, `--gammas` and `--variant`.
  Every case and gamma of the run by default.
- **Fields.** `<run>/sae_dynamics/pv_multilevel_6hourly.nc`
  (`wave_flow.common.multilevel_path`), sources ERA5 (`analysis`),
  `original` and the steered ones.
- **Surface pressure.** `--surface-pressure`, required: the 5.625 deg
  ERA5 `surface_pressure` file.
- **Reference.** `--reference-dir`, default
  `evaluation/physical_balance/era5_reference`. It holds the ERA5
  metric CSVs and their `run_parameters` (region).

### Per case and source

1. **Times.** The states of the export, valid times
   `valid_time(init, time)`, lead 0-186 h every 6 h.
2. **Fields.** `z` becomes `geopotential` (units `gpm`), `q` becomes
   `specific_humidity`; `pressure` is renamed `level` and `time` set to
   the valid times.
3. **Mask.** The surface pressure is ERA5's at the same valid times for
   every source (`common.load_surface_pressure`), so all sources mask
   the same cells. The forecast model predicts no surface pressure.
4. **Hydrostatic balance.** `compute_hydrostatic` of
   `analyze_era5_hydrostatic_balance`, `virtual` only, on 850-500 and
   700-300 hPa.
5. **Geostrophic balance.** `compute_geostrophic` of
   `analyze_era5_geostrophic_balance` on 500, 300 and 850 hPa. Both
   calls are unchanged, so every definition is the reference's.
6. **Regions.**
   - The statistics use `--region`, default 0-60 E, 35-85 N. This is
     also the token region of the intervention.
   - The maps use `--map-region`, default 80 W-80 E, 20-85 N (the swap
     map region, `plot_swap_z500_maps.REGION`), on which the fields are
     computed a second time.
7. **Metrics** per case, source and lead, with the reference's own
   functions:
   - `error_statistics` per layer: bias, RMSE, MAE, quantiles of
     |E_H| and the rest;
   - `balance_statistics` per level: correlations, RMSE_G, R_G, the
     quantiles of |V_a|, the force residual and the rest.
8. **Lead-0 check.** All sources start from the ERA5 analysis, so their
   lead-0 metrics must be equal. A difference beyond 1e-6 relative
   raises `ValueError`.

### Comparisons

- original - ERA5, per case and lead: the model's drift from balance.
- steered - original, per case, gamma and lead: the effect of the
  intervention.

### ERA5 background band

- For each case, take the 6-hourly reference metrics (virtual mode,
  same layer or level) of the season of its initial time: DJF, MAM,
  JJA or SON by month.
- Report their P5, P50 and P95.
- The event mean pools the seasons of its cases.
- If the reference region differs from `--region`, or the reference is
  missing, a warning is printed and no band is drawn.

### Event mean

The metrics and differences are averaged over the cases per source and
lead.

### Errors

| Condition | Raised |
|---|---|
| The export is missing | `FileNotFoundError` naming `wave_flow.export_multilevel` |
| The export lacks `z` or `q` | `ValueError` asking for `export_multilevel --overwrite` |
| A valid time is missing from the surface pressure | `ValueError` (never interpolated) |
| Lead-0 metrics differ between sources | `ValueError` |
| A requested case or gamma is absent | As `gradient.select_inits` and `select_sources` |

## Part 3: outputs and figures

### Outputs

These go in `--output-dir/<run>/`, default
`evaluation/physical_balance/swap/<run>/`:

- **`swap_hydrostatic_metrics.csv`:** one row per case, source, gamma,
  lead and layer.
- **`swap_geostrophic_metrics.csv`:** one row per case, source, gamma,
  lead and level.
- **`swap_balance_lead_summary.csv`:**
  - per source and lead, the mean over the cases of every metric;
  - the mean original - ERA5 and steered - original.
- **`era5_background.csv`:** per season, check (layer or level) and
  metric, the reference P5, P50 and P95.
- **`swap_balance_maps.nc`:**
  - variables: the daily means (the states of the day, as the run's
    daily-mean sampling) of the 850-500 hPa E_H, the 500 hPa |V_a| and
    Z500 on the map region;
  - dims `(init, source, lead_day, latitude, longitude)`;
  - lead days `--map-days`, default 1, 3, 5 and 7;
  - NaN where invalid.
- **`run_parameters.json`.**

### Figures

- **Format.** PNG at `--dpi` (300), no grid lines, longitude and
  latitude labels on the map axes, the style of `plot_era5_balance`.
- **Location.** `plot_swap_balance.py` draws them from the outputs; it
  can be run alone. Per case in `<YYYY-MM-DD>/`, and in `event_mean/`
  for the mean over the cases.

The figures:

1. **`balance_series.png`:** 3 rows by 3 columns, against lead (0-186
   h, labelled per day).
   - Row 1, hydrostatic: E_H RMSE at 850-500 and at 700-300 hPa, and
     the 850-500 hPa bias.
   - Row 2, 500 hPa: RMSE_G, R_G and the correlations (U solid, V
     dashed).
   - Row 3: the same at 300 hPa.
   - Lines: ERA5 black, original blue, the gammas in the Okabe-Ito
     orange, vermillion and reddish purple of the jet-response figures.
   - The ERA5 band (P5-P95) is grey, its median a dashed grey line.
   - 850 hPa is in the CSVs only.
2. **`hydrostatic_maps.png`:** E_H of 850-500 hPa.
   - Rows: ERA5, original, steered (the largest gamma, or `--gamma`)
     and steered - original.
   - Columns: the lead days.
   - One scale symmetric about zero for the first three rows, one for
     the difference.
   - The statistics region is outlined and invalid cells are grey.
3. **`geostrophic_maps.png`:** |V_a| at 500 hPa, laid out as figure 2,
   with Z500 contours on the first three rows.

## Command line

- **Run:** `--init-group`, `--n-top`, `--lead`, `--scope`,
  `--split-analysis`, `--lifecycle`, `--run-dir`, `--inits`,
  `--gammas`, `--variant`.
- **Data and output:** `--surface-pressure` (required),
  `--reference-dir`, `--output-dir`.
- **Regions and maps:** `--region`, `--map-region`, `--map-days`,
  `--gamma`, `--dpi`.

```bash
python -m evaluation.sae.wave_flow.export_multilevel --init-group blocking --overwrite
python -m evaluation.physical_balance.analyze_swap_balance --init-group blocking \
    --surface-pressure /net/libre/camelot/chaopeng.ji/data/more_level_val_data/era5_surface_pressure_5p625.nc
```

The same two commands are repeated with `--init-group non_blocking`. A
`weaken` run takes `--run-dir`.

## Tests

`tests/test_physical_balance_swap.py` uses a synthetic multilevel
export.

**Construction**

- ERA5 and the original forecast are isothermal (T = 250 K, q = 0)
  with a geostrophic wind.
- The steered forecast adds a temperature anomaly dT to every level
  from lead 6 h on, Z unchanged.
- One region cell has a surface pressure of 840 hPa.

**Checks**

- The ERA5 and original residuals vanish.
- The steered E_H equals -(R_d / g0) dT ln(850 / 500).
- The lead-0 metrics are equal; an altered lead-0 state raises.
- The 850 hPa cells are masked by the ERA5 surface pressure.
- The band takes the reference rows of the season of the initial time.
- A missing `z` or `q` raises.
- Every output and figure is written.

## Repository notes

`evaluation/` is a symlink outside the repository, so only the tests and
this document are committable.
