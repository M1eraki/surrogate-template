# SAE Absolute 250 hPa T–N Wave-Activity Flux Design

## Objective

Add an isolated calculation and plotting workflow that diagnoses whether the
blocking and non-blocking SAE intervention forecasts follow a physically
consistent upper-tropospheric wave-activity evolution.  The workflow compares
ERA5, the original forecast, and the strongest-gamma steered forecast using an
identical ERA5 climatological background.

The calculation is the absolute 250 hPa Takaya–Nakamura (T–N) horizontal
wave-activity flux relative to a common climatology:

\[
\psi' = \psi_{\rm source} - \overline{\psi}_{\rm clim},
\qquad
\mathbf U = \overline{\mathbf U}_{\rm clim}.
\]

Here, `source` is ERA5, Original, or any steered gamma.  The climatological
streamfunction and wind are derived from ERA5 multi-year fields for the same
calendar day and UTC hour, followed by a circular 31-day mean (the target day
and the 15 calendar days on either side).

## Scope

The change consists of three parts:

1. Extend `evaluation/sae/export_sae_dynamics_6hourly.py` to add `u250` and
   `v250` to the existing `dynamics_6hourly.nc` output and retain all 32
   rollout states from lead hour 0 through 186.  The present 29-state export
   stops at 168 h and cannot provide four samples for Day +7.
2. Add a calculation-only script for the absolute 250 hPa T–N flux and its
   horizontal divergence.
3. Add a plotting-only script for per-event and event-mean 3 x 7 figures.

The existing `evaluation/sae/analyze_sae_tn_waf.py`, its formulas, and its
artifacts remain unchanged.  The new workflow defaults to `--n-top 10` and
supports both `--init-group blocking` and `--init-group non_blocking` through
the same run-resolution conventions as the current SAE analyses.

## Inputs and dependency

### Forecast and analysis fields

The calculation reads `u250` and `v250` from:

```text
<run>/sae_dynamics/dynamics_6hourly.nc
```

It requires the following sources:

- `analysis` (ERA5),
- `original`, and
- every selected `swap,gamma=<value>` source.

All gamma sources are calculated and saved.  Selection of the numerically
largest gamma happens only in the plotting script.

### Climatology

The climatology path defaults to `climatology_input` in the run's
`run_parameters.json`, with an explicit command-line override.  The store must
contain 250 hPa zonal and meridional wind on the same global grid.

For every forecast valid time, the calculation retains the valid UTC hour and
uses a circular calendar-day window of offsets `-15, ..., 0, ..., +15`.  Year
boundaries wrap rather than shorten the window.  The resulting 31 fields are
averaged separately for the zonal and meridional climatological wind.

### Streamfunction dependency

The implementation uses `windspharm.standard.VectorWind.streamfunction()`, as
in `evaluation/sae/TN_flux.py`.  It does not silently fall back to a different
streamfunction inversion.  A missing or unusable `windspharm` installation
must produce an actionable error before calculation begins.

## Data preparation

The calculation standardizes the global grid before calling `windspharm`:

- longitude is monotonically increasing on `[-180, 180)`,
- latitude is ordered north to south, and
- source and climatology grids are verified to be identical.

The script validates the presence, units, coordinates, initialization dates,
sources, and valid times before performing expensive calculations.  Wind units
must resolve to `m s-1`.  Longitude must be uniformly spaced and global so
that the periodic centered difference is valid.

For every initialization and valid time, streamfunction is inverted separately
for each source and for the common climatological wind.  The perturbation
streamfunction is then

\[
\psi'_{s} = \psi_s - \psi_{\rm clim}.
\]

The common basic wind is used for every source, so ERA5, Original, and all
steered forecasts differ only through their perturbation streamfunction.

## T–N flux and divergence

The horizontal 250 hPa flux follows the spherical-coordinate calculation in
`TN_flux.py`, with Earth radius `a = 6.371e6 m` and normalized pressure

\[
P = 250/1000 = 0.25.
\]

Longitude derivatives use periodic centered differences.  Latitude
derivatives use the actual latitude coordinates in radians and support the
north-to-south ordering required by `windspharm`.

The order of operations is mandatory:

1. Compute the global raw flux using
   `np.maximum(mag_U, 1e-6)` in the denominator.  Do not introduce physical
   mask `NaN` values into raw `W_x` or `W_y`.
2. Compute the horizontal divergence from the complete raw flux fields:

   \[
   \nabla_h\cdot\mathbf W
   =
   \frac{1}{a\cos\phi}
   \left[
   \frac{\partial W_x}{\partial\lambda}
   +
   \frac{\partial(W_y\cos\phi)}{\partial\phi}
   \right].
   \]

3. Apply one final, common physical mask to `W_x`, `W_y`, and divergence:

   \[
   |\mathbf U_{\rm clim}| \ge 5\ \mathrm{m\,s^{-1}},
   \qquad
   \phi \ge 15^\circ\mathrm N.
   \]

There is no 82 degree north upper-latitude mask.  The model grid excludes the
true pole, and numerical denominator safeguards remain in place.

The saved physical units are:

- streamfunction: `m2 s-1`,
- `W_x`, `W_y`: `m2 s-2`, and
- horizontal divergence: `m s-2`.

## Temporal aggregation

T–N flux and divergence are calculated at every 6-hourly valid time before
temporal averaging.  The workflow never averages wind or streamfunction first
and then evaluates the nonlinear flux.

Lead days 1 through 7 are calendar-day means.  With a 00 UTC initialization:

- Day +1 uses lead hours 24, 30, 36, and 42;
- subsequent days use their corresponding four UTC samples; and
- Day +7 uses lead hours 168, 174, 180, and 186.

The underlying daily-mean rollout already executes 31 forward calls and holds
these 32 states.  The exporter must stop truncating that rollout at 29 states.
All existing exported levels receive the same extended time coordinate, while
their variable definitions and reader interfaces remain unchanged.

Missing expected times are an error.  At each grid cell, daily means use the
available values after the common physical mask and save
`valid_sample_count` in the range 0 to 4.  Because the mask depends only on the
common climatology, all sources have identical temporal validity at a grid
cell.

## Outputs

The calculation writes under a dedicated directory in the selected run:

```text
<run>/sae_dynamics/tn_waf_250hpa_absolute/
```

It produces:

1. `tn_waf_250hpa_absolute_6hourly.nc`, containing the source
   streamfunction, climatological streamfunction, perturbation
   streamfunction, climatological wind, background speed, final validity mask,
   `W_x`, `W_y`, and horizontal divergence.
2. `tn_waf_250hpa_absolute_daily.nc`, containing the Day +1 through Day +7
   daily `W_x`, `W_y`, divergence, and valid-sample counts.

The NetCDF metadata records the run, inputs, climatology, calendar window,
pressure, formulas, derivative conventions, masks, source/gamma selection,
units, and provenance needed to reproduce the result.

## Figure contract

### Scientific conclusion

The figure must reveal whether ERA5, the original forecast, and the strongest
SAE intervention forecast exhibit comparable 250 hPa wave-activity propagation
and divergence/convergence evolution under the same climatological basic flow.

### Evidence map

The plot is a quantitative 3 x 7 map grid:

- row 1: ERA5,
- row 2: Original,
- row 3: Steered at the numerically largest gamma,
- columns: Day +1 through Day +7.

Filled colors show `div(W)`.  Sparse arrows show `(W_x, W_y)`.  The plotter
reads the calculation output only and performs no physical recalculation.

### Map design

The plotting conventions follow `evaluation/sae/plot_sae_response_overview.py`:

- map extent: 80 W to 80 E and 20 N to 85 N,
- Plate Carree projection,
- black dashed blocking box: 0 to 60 E and 35 to 85 N,
- coastlines and external coordinate labels,
- latitude labels only in the first column, and
- longitude labels only in the final row.

Each figure uses one zero-centered symmetric divergence scale for all 21
panels.  Its bound is the 99th percentile of absolute divergence within the
displayed region, rounded upward to a readable value.  A discrete `RdBu_r`
scale is used.  Colorbar ticks lie exactly on color-bin boundaries.  One
vertical colorbar sits at the right and aligns with the full map-grid height;
its title is close to the bar.

All 21 panels also share one arrow scale.  A robust percentile of flux
magnitude over the displayed region determines a readable
`1/2/5 x 10^n` quiver-key value.  Arrows use a fixed spatial stride, and only
one common quiver key is drawn.

The main title is left aligned.  Column titles are `Day +1` through `Day +7`.
Row labels are `ERA5`, `Original`, and `Steered (gamma = ...)`.  There is no
descriptive footer.  Typography and line weights are chosen for legibility
after manuscript-scale reduction.

The Python/matplotlib backend is exclusive for drawing and visual QA.  The
default export is a 300 dpi PNG, with a command-line DPI override.

## Per-event and event-mean figures

The plotting script writes one figure for every initialization and one event
mean:

```text
<run>/sae_dynamics/tn_waf_250hpa_absolute/figures/
├── YYYY-MM-DD/tn_waf_250hpa_absolute.png
└── event_mean/tn_waf_250hpa_absolute.png
```

The event mean is calculated from the per-event daily fields with missing
values excluded.  Mean arrows are drawn from the separately averaged `W_x`
and `W_y`; flux magnitudes are not averaged and converted back into vectors.
Each per-event figure and the event-mean figure determines its own common
21-panel color and arrow scales.

## Error handling

The calculation exits before writing partial products when any required input
field, level, case, source, valid time, coordinate, or unit is missing or
incompatible.  A `dynamics_6hourly.nc` without `u250/v250` reports the exact
export command that must be rerun.  Existing outputs are not overwritten
unless an explicit overwrite flag is supplied.

The plotter reports missing daily products, days, sources, or gamma metadata
before creating a figure.  It verifies that the plotted maximum gamma exists
for every case and day.

## Verification

Focused tests cover:

1. circular 31-day climatology windows at both ends of the calendar;
2. global raw flux and divergence before the final mask;
3. final wind-speed and 15 N masks;
4. periodic longitude and descending-latitude derivatives;
5. exact four-sample membership for Day +1 through Day +7;
6. exporter field compatibility after adding `u250/v250` and extending the
   common time axis from 29 to 32 states;
7. preservation of every gamma in calculation products and maximum-gamma
   selection by the plotter;
8. 3 x 7 panel layout, shared scales, blocking box, per-event output, and
   event-mean output; and
9. dependency error behavior plus a real `windspharm` import and
   streamfunction integration check in the configured environment.

The implementation will run focused unit and smoke tests without executing a
full forecast rollout.  Complete blocking and non-blocking export, calculation,
and plotting commands will be provided for production execution.
