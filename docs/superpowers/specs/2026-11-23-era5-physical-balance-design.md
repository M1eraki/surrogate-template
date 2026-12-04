# ERA5 hydrostatic and geostrophic balance reference design

## Objective

Measure how closely ERA5 satisfies hydrostatic balance (layer thickness
against the temperature integral) and geostrophic balance (wind against the
geostrophic wind) over 0-60 E, 35-85 N.  The ERA5 numbers become the
reference for later balance diagnostics of the Original and Steered
forecasts, on the same 5.625 deg grid.

No pass threshold is set.  Every number is reported as it is.  A non-zero
ageostrophic wind or force residual is not evidence that ERA5 breaks
physics.

## Scope

In scope:

- ERA5 only, 6-hourly, from the packed WeatherBench2 store.
- Hydrostatic balance:
  - 850-500 hPa (primary);
  - 700-300 hPa (supplement).
- Geostrophic balance:
  - 500 hPa (primary);
  - 300 hPa (supplement);
  - 850 hPa, masked below ground.
- Metrics, figures, a validation report and unit tests.

Out of scope:

- Thermal-wind balance and the 850-500 hPa shear.
- Original, Steered, SAE interventions and their differences.
- PV, Rossby wave breaking and wave-activity fluxes.
- Any other grid than 5.625 deg.  No data are downloaded and no model is
  run.

## Data

- **Pressure levels.** `--input`, a packed store of `truth (time,
  var_name, level, longitude, latitude)`.
  - Default run: `wb2_test_same_arch_64_32.zarr`, 2020-01-01 00 UTC to
    2021-12-31 18 UTC, 2924 times every 6 h.
  - The training store (1979-2018) runs with the same code.
  - `var_name`: geopotential, temperature, specific_humidity,
    u_component_of_wind, v_component_of_wind, vertical_velocity, the
    10 m winds, mean_sea_level_pressure and 2m_temperature.
  - Levels: 50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925
    and 1000 hPa.
  - Grid: 64 x 32 cells.  Latitude -87.1875 ... 87.1875 (south to north),
    longitude 0 ... 354.375 E.
  - Channels are read by `var_name` and `level`, never by position.
- **Surface pressure.** `--surface-pressure`, a NetCDF file holding
  `surface_pressure` in Pa.
  - Default run: `era5_surface_pressure_5p625.nc`, written by
    `evaluation/sae/download_wb2_sp.py` from the same WB2 64 x 32
    conservative ERA5 store.
  - Its axes are normalised as the store's (latitude south to north,
    longitude 0 ... 360 E).
  - Every analysis time must have one exact match in it.  A missing or
    repeated time raises `ValueError` naming the first one.
  - Nothing is interpolated in time.
- **Units.** The packed array carries one `units` attribute,
  `m**2 s**-2`, which belongs to geopotential.  The other channels carry
  none, so their units are checked by magnitude, as
  `export_sae_dynamics_6hourly` does.  The basis of every unit is written
  to the outputs.  The checks are:

  | Variable | Check |
  |---|---|
  | geopotential | the attribute, plus Phi500 / g0 within 4000-6500 m |
  | temperature | 150-350 K |
  | specific humidity | 0-0.04 kg/kg; a maximum above 1 means g/kg and raises |
  | winds | \|value\| <= 150 m s-1 |
  | surface pressure | the `Pa` attribute, plus 30000-110000 Pa |

- **Time axis.** Strictly increasing and 6-hourly within the period.  Gaps
  are listed in the validation report.  Duplicated times raise an error.

## Region and grid

- `--region WEST EAST SOUTH NORTH`, default `0 60 35 85`.
- A cell belongs to the region when its centre lies inside the region,
  edges included (`wave_flow.common.box_mask`).  On the 5.625 deg grid
  this gives 11 longitudes (0 ... 56.25 E) times 9 latitudes
  (36.5625 ... 81.5625 N).
- Spatial derivatives are taken on the whole 64 x 32 grid; the region is
  cut afterwards.  No field is interpolated in space.
- Area weights are cos(latitude).

## Package

The package lives in `evaluation/physical_balance/` (`__init__.py`).

- `common.py` (data, units, region, statistics):
  - `load_pressure_fields`
  - `load_surface_pressure`
  - `check_units`
  - `region_mask`
  - `area_weights`
  - `weighted_mean`, `weighted_rmse`, `weighted_corr`,
    `weighted_quantiles`
  - `pooled_statistics`
  - `write_netcdf`, `write_json`
- `physics.py` (pure formulas on numpy or xarray arrays):
  - `virtual_temperature`
  - `thickness_from_geopotential`
  - `thickness_from_temperature`
  - `level_valid`
  - `stencil_valid`
  - `coriolis`
  - `spherical_gradients`
  - `geostrophic_wind`
  - `force_residual`
  - `wind_angle`
- Four command-line scripts:
  - `analyze_era5_hydrostatic_balance.py`
  - `analyze_era5_geostrophic_balance.py`
  - `plot_era5_balance.py`
  - `validate_era5_balance.py`

Constants: R_d = 287.05 J kg-1 K-1, g0 = 9.80665 m s-2,
Omega = 7.292115e-5 s-1, a = 6371000 m.

Existing helpers reused:

- `plot_european_blocking_heatwave_forecast_leads.normalize_coordinates`
- `plot_sae_heatwave_forecast_lead_features.packed_field`
- `wave_flow.common.box_mask`

The code style is that of the repository (`.claude/rules`).

## Hydrostatic balance

- **Layers.** `--layers`, default `850-500 700-300`.
  - A boundary absent from the levels is interpolated linearly in ln p
    between its two neighbouring levels.
  - A boundary outside the levels raises an error; nothing is
    extrapolated.
  - The two default layers need no interpolation.
- **Actual thickness.** H_Z = (Phi_top - Phi_bottom) / g0, in m.
  - `thickness_from_geopotential` takes `units` (`geopotential` or
    `gpm`), so height is never divided by g0 twice.
- **Virtual temperature.** T_v = T (1 + 0.61 q) with q in kg/kg.  The dry
  air approximation is T_v = T.
  - `--tv-mode virtual` is the default (revised 2026-11-23: the dry
    results are not wanted).  `both` adds the dry-air approximation
    along the coordinate `tv_mode = virtual, dry`, for comparison only;
    `dry` computes it alone.  Figure 4 draws the virtual series only.
  - Without specific humidity, `both` falls back to `dry` with a warning.
    The `dry_air_approximation` attribute is then true, and `virtual`
    raises.
- **Temperature thickness.** The levels inside the layer are sorted by
  increasing pressure and integrated in ln p with the trapezoid rule:

      H_T = (R_d / g0) * sum_k 0.5 (T_v,k + T_v,k+1) ln(p_k+1 / p_k)

  so H_T > 0 for any level order.  850-500 uses 850, 700, 600 and
  500 hPa; 700-300 uses 700, 600, 500, 400 and 300 hPa.
- **Residual.** E_H = H_Z - H_T, also kept as |E_H|.
- **Validity.** A cell is valid at a time when the layer's bottom pressure
  is below its surface pressure, p_bottom < sp(t).  Otherwise every field
  of the cell is NaN at that time.

## Geostrophic balance

- **Levels.** `--levels`, default `500 300 850`.
- **Derivatives** (`spherical_gradients`), on the global grid, with
  latitude phi and longitude lambda in radians:
  - longitude: periodic centred differences, (Phi_i+1 - Phi_i-1) /
    (2 dlambda), wrapping across 0 E.  This needs an evenly spaced full
    circle, which is checked.
  - latitude: centred differences, (Phi_j+1 - Phi_j-1) /
    (phi_j+1 - phi_j-1).  The first and last rows are NaN.  The region's
    northern row (81.5625 N) has both neighbours.
- **Geostrophic wind.** With f = 2 Omega sin(phi), NaN within 10 deg of
  the equator:

      U_g = -(1 / (f a)) dPhi/dphi
      V_g =  (1 / (f a cos(phi))) dPhi/dlambda

- **Ageostrophic wind.** U_a = U - U_g and V_a = V - V_g.
- **Speeds.** |V_a|, |V| and |V_g|.
- **Angle** between the actual and the geostrophic wind:

      alpha = arccos(clip((U U_g + V V_g) / (|V| |V_g|), -1, 1))

  in degrees.  It is NaN where |V| or |V_g| is below `--min-speed`
  (default 5 m s-1).
- **Force residual,** in m s-2:

      R_x = -(1 / (a cos(phi))) dPhi/dlambda + f V
      R_y = -(1 / a) dPhi/dphi - f U
      |R_force| = sqrt(R_x^2 + R_y^2)

  - Algebraically R_x = f V_a and R_y = -f U_a, so |R_force| = |f| |V_a|.
    It is the ageostrophic wind in force units, not an independent test.
  - |PGF| = sqrt(((1 / (a cos(phi))) dPhi/dlambda)^2 + ((1 / a)
    dPhi/dphi)^2) = |f| |V_g| is kept, so the relative residual
    <|R_force|> / <|PGF|> can be formed.
  - A non-zero residual also holds inertial, curvature and frictional
    terms; it is not a failure of the equations.
- **Validity.** A cell is valid at level p and time t when p < sp(t) at
  the cell and at the four neighbours its centred differences use
  (`stencil_valid`).

## Metrics and aggregation

`<>` is the cos(latitude)-weighted mean over the valid cells of the
region.

Weighted quantiles sort the values and interpolate linearly in the
cumulative weight at the cell midpoints, p_i = (C_i - w_i / 2) / W.
With equal weights this is the Hazen rule.

**Hydrostatic metrics,** per time, layer and `tv_mode`:

| Column | Definition |
|---|---|
| `bias` | <E_H> |
| `rmse` | sqrt(<E_H^2>) |
| `mae` | <\|E_H\|> |
| `p50`, `p90`, `p95`, `p99` | weighted quantiles of \|E_H\| |
| `relative_rmse_pct` | 100 rmse / sqrt(<H_Z^2>) |
| `rmse_over_std_hz` | rmse / spatial weighted std of H_Z |
| `mean_hz`, `mean_ht` | <H_Z> and <H_T> |
| `n_valid` | number of valid cells |
| `valid_area_fraction` | valid weight over the region's weight |

**Geostrophic metrics,** per time and level:

| Column | Definition |
|---|---|
| `corr_u`, `corr_v` | weighted Pearson correlation of U with U_g and of V with V_g |
| `bias_u`, `bias_v` | <U - U_g>, <V - V_g> |
| `rmse_u`, `rmse_v` | sqrt(<U_a^2>), sqrt(<V_a^2>) |
| `rmse_g` | sqrt(<U_a^2 + V_a^2>) |
| `relative_g` | rmse_g / sqrt(<U^2 + V^2>) |
| `alpha_mean`, `alpha_median` | weighted, over the cells with an angle |
| `ageo_p50` ... `ageo_p99` | weighted quantiles of \|V_a\| |
| `force_mean` | <\|R_force\|> |
| `force_relative` | <\|R_force\|> / <\|PGF\|> |
| `n_valid`, `valid_area_fraction` | as for the hydrostatic metrics |

**Aggregation.**

- Residuals and their statistics are always formed at each 6-hourly time
  first.  Signed residuals are never averaged before they are squared or
  made absolute.
- `_daily.csv` (per calendar day), and `_summary.csv` (the whole period
  and DJF, MAM, JJA and SON, by month):
  - bias, RMSE, MAE, quantiles and the force residual are pooled over
    every valid cell and 6-hourly time of the group, with the area
    weights;
  - correlations, `relative_*` and the angle are reported as the mean,
    P5 and P95 of their 6-hourly values;
  - the summary also gives the mean, P5 and P95 of the 6-hourly RMSE.

## Figures (`plot_era5_balance.py`)

- Read only from the NetCDF and CSV outputs; nothing is recomputed.
- Cartopy PlateCarree maps of the region, drawn with `pcolormesh` on the
  raw 5.625 deg cells.  There is no display interpolation.
- Invalid cells are grey.  Coastlines are drawn.  The axes carry
  longitude and latitude labels; no grid lines are drawn (revised
  2026-11-23).
- Each figure is saved as PNG at `--dpi` (300) only, no PDF (revised
  2026-11-23), in `<output-dir>/figures/`.
- Style:
  - RdBu_r for signed fields and sequential maps for magnitudes;
  - Okabe-Ito colours for lines;
  - one sans-serif font, sized for print.
- Columns are chosen as follows (revised 2026-11-23):
  - by default there is one column, the period mean;
  - `--times` adds 6-hourly times before it;
  - `--day DATE` adds the daily mean of one day.

The figures:

1. **`fig1_hydrostatic_<layer>`**, one per layer.
   - Rows: H_Z, H_T and E_H.
   - H_Z and H_T share one scale.  E_H has a symmetric scale about zero.
   - Virtual temperature is drawn by default; `--dry` draws the dry-air
     results instead.
2. **`fig2_geostrophic_wind_500`.**
   - Columns: the actual wind (U, V), the geostrophic wind (U_g, V_g) and
     the ageostrophic wind (U_a, V_a) as arrows, then |V_a| shaded.
   - Z500 contours are drawn on every panel.
   - The actual and geostrophic arrows share one scale.  The
     ageostrophic arrows have their own, with a key.
   - Rows: the chosen times.
3. **`fig3_geostrophic_residuals`.**
   - Columns: U_a, V_a, |V_a| and |R_force|.
   - Rows: 500 and 300 hPa, plus 850 hPa with `--with-850`, for each
     chosen time.
4. **`fig4_balance_metrics`,** against time.  The panels are:
   - hydrostatic RMSE and bias, both layers (virtual solid, dry dashed);
   - rmse_g of each level;
   - relative_g;
   - corr_u and corr_v;
   - ageo_p95.

   Daily values are lines; 6-hourly values are faint dots.

Each analysis script takes `--plot` to draw its own figures after it has
run.  Figure 4 is drawn once both metric files exist.

## Validation on the data (`validate_era5_balance.py`)

The script reads the input data and the outputs of the two analyses, so
it runs after them; a missing output raises `FileNotFoundError` naming the
script to run.  It writes `era5_balance_validation.md`.  It sets no
thresholds and lists only numbers:

1. The units found for every variable and their basis (attribute or
   magnitude).
2. The time axis: period, count, gaps and duplicates, and the match with
   the surface pressure.
3. The levels used by every layer and level.
4. Valid area fraction per layer and level: mean, minimum, and the cells
   that are ever invalid.
5. Plausibility: the ranges of H_Z per layer (850-500 hPa about
   3.5-4.2 km), Phi500 / g0, T, q and the winds.
6. The force identity: max |R_x - f V_a| and max |R_y + f U_a|.
7. Horizontal grid sensitivity on the data:
   - U_g and V_g from centred differences over 2 dx (native) and 4 dx
     (every other point) at the same cells;
   - their RMS difference;
   - the Richardson estimate |D_h - D_2h| / 3 of the native truncation
     error.
8. Vertical sensitivity: H_T of 850-500 hPa with and without the 600 hPa
   level, as RMS and maximum difference.
9. Dry against virtual temperature: the RMS and mean of H_T(virtual) -
   H_T(dry) per layer.
10. The ten largest |E_H| and |V_a| with time, cell and the inputs there,
    as the starting point for checking coordinates, units, derivatives,
    levels and interpolation before any physical reading.
11. The outcome of the synthetic checks of `physics.py`.  The same cases
    as the unit tests run here on the real grid, so the report shows the
    code is correct in place.

The English summary of the six scientific questions is written after the
real run, from these numbers, into the same report.  Question 5 (Europe
against the North Atlantic) is not asked: the region is 0-60 E only.

## Unit tests

The tests use synthetic fields only, in
`tests/test_physical_balance_physics.py`,
`tests/test_physical_balance_common.py` and
`tests/test_physical_balance_scripts.py`.

| # | Check | Construction |
|---|---|---|
| 1 | Hypsometric equation | Isothermal Phi = -R_d T0 ln(p / p0): H_T = H_Z = (R_d T0 / g0) ln(850 / 500), about 3883 m at T0 = 250 K.  T linear in ln p: the trapezoid is exact. |
| 2 | ln p direction and units | Reversed level order gives the same positive H_T, in m. |
| 3 | Phi and Z | Phi and Phi / g0 with their units give one H_Z.  A wrong unit is refused by magnitude. |
| 4 | Geostrophic sign and accuracy | Phi = 2 Omega a U0 cos(phi) gives U_g = U0 (westerly positive).  Phi = A sin(lambda) gives the analytic V_g.  The relative error at 5.625 deg is about h^2 / 6, about 0.16 %. |
| 5 | Ageostrophic wind and force residual | U = U_g + 1 gives U_a = 1.  R_x = f V_a and R_y = -f U_a hold.  A geostrophic wind gives R = 0. |
| 6 | Spherical derivative and f | f(45 N) = 1.0313e-4 s-1.  Derivatives of known functions. |
| 7 | Edges and periodic longitude | The 0 E column uses 354.375 E.  Descending latitude input gives the same result after normalisation.  The polar rows are NaN. |
| 8 | High terrain | sp = 840 hPa: 850-500 is invalid, 700-300 valid, and the 850 hPa geostrophic wind of the neighbours is invalid. |
| 9 | Alignment | A missing or repeated time of sp, a missing level or variable, and a non-6-hourly step are refused. |
| 10 | Grid sensitivity | One analytic wave differentiated at 5.625 and 1.40625 deg: the error ratio is about 16 (second order). |
| 11 | No specific humidity | `both` falls back to dry with `dry_air_approximation`; `virtual` raises. |
| 12 | Area weights | Weighted mean, RMSE, correlation and quantiles against hand computation.  A constant field is invariant. |

End-to-end tests run every script on a small synthetic packed store and
surface pressure file, covering the outputs, the CLI and the error paths.

## Outputs

These go in `--output-dir`, default
`evaluation/physical_balance/era5_reference/`:

- **`era5_hydrostatic_balance.nc`:**
  - variables: `H_Z (time, layer, latitude, longitude)`, `H_T`, `E_H`
    and `abs_E_H (time, layer, tv_mode, latitude, longitude)`, and
    `valid (time, layer, latitude, longitude)`;
  - coordinates: `layer` (`850-500`, ...) and `tv_mode`, as fixed-width
    strings;
  - attributes: units, R_d, g0, the levels of every layer, the unit
    basis, `dry_air_approximation`, the input paths and the region.
- **`era5_geostrophic_balance.nc`:**
  - dims `(time, level, latitude, longitude)`;
  - variables `Z`, `U`, `V`, `U_g`, `V_g`, `U_a`, `V_a`, `speed`,
    `speed_g`, `speed_a`, `alpha`, `R_x`, `R_y`, `R_force`, `PGF` and
    `valid`.
- **`era5_hydrostatic_metrics.csv`** and
  **`era5_geostrophic_metrics.csv`:** one row per 6-hourly time.
  - The `_daily.csv` and `_summary.csv` companions hold the aggregations.
- **`era5_balance_validation.md`.**
- **`figures/`:** PNG.
- **`era5_hydrostatic_run_parameters.json`** and
  **`era5_geostrophic_run_parameters.json`.**

Only the region is stored: 99 cells, a few tens of MB for 2020-2021.

## Command line

- Shared by the two analyses and the validation script:
  - `--input` and `--surface-pressure` (required, no default path);
  - `--start`, `--end`;
  - `--region`;
  - `--output-dir`.
- Hydrostatic analysis: `--layers`, `--tv-mode`, `--plot`.
- Geostrophic analysis: `--levels`, `--min-speed`, `--plot`.
- Figures: `--output-dir`, `--times`, `--day`, `--dry`, `--with-850` and
  `--dpi`.

```bash
D=/net/libre/camelot/chaopeng.ji/data/more_level_val_data
ARGS="--input $D/wb2_test_same_arch_64_32.zarr \
      --surface-pressure $D/era5_surface_pressure_5p625.nc \
      --start 2020-01-01 --end 2021-12-31"
python -m evaluation.physical_balance.analyze_era5_hydrostatic_balance $ARGS
python -m evaluation.physical_balance.analyze_era5_geostrophic_balance $ARGS
python -m evaluation.physical_balance.validate_era5_balance $ARGS
python -m evaluation.physical_balance.plot_era5_balance
```

## Errors

| Condition | Raised |
|---|---|
| Variable or level missing | `KeyError` naming what is there |
| Surface pressure missing an analysis time, or a time repeated | `ValueError` naming the first one |
| A unit failing its check | `ValueError` with the median found and the expected range |
| A layer boundary outside the levels | `ValueError` |
| `--tv-mode virtual` without specific humidity | `ValueError` |
| An empty region or period | `ValueError` |
| A grid that is not an evenly spaced full circle in longitude | `ValueError` |

## Expected grid effects (stated in the report)

- **Regridding.** WB2 regrids Phi, T and q conservatively and separately.
  The regridding is linear, so H_Z of the regridded Phi equals the
  regridded H_Z.  T_v contains the product T q, so the virtual-temperature
  thickness carries a small regridding inconsistency.
- **Vertical resolution.** Four or five levels per layer.  The trapezoid
  in ln p misses the curvature of the temperature profile, for example at
  inversions, by a few metres.  This is quantified by check 8.
- **Horizontal resolution.** Centred differences span 11.25 deg.  The
  geostrophic wind is smoothed and underestimated near jet cores and
  troughs.  This is quantified by check 7.  These effects belong to the
  grid, not to ERA5.

## Repository notes

`evaluation/` is a symlink outside the repository, so only the tests and
this document are committable.
