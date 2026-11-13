# Temperature and zonal-wind response vertical sections

## Objective

Show how the largest-gamma SAE intervention changes the atmospheric vertical
structure from the equator to the North Pole. The new figure complements,
rather than replaces, the existing layer-mean temperature maps.

## Scientific fields

For every pressure level, lead day, latitude and longitude, calculate

`delta_T = T(steered at maximum gamma) - T(original)`

and

`delta_U = U(steered at maximum gamma) - U(original)`.

The maximum gamma is the numerically largest gamma selected for the run. The
zonal wind is read from the packed variable `u_component_of_wind`; temperature
continues to use `temperature`. Preserve every model pressure level and the
existing daily lead sampling.

Average each difference equally over longitude cell centres from 60 W through
120 E, including both edges, then retain latitudes from 0 through 90 N. The
temperature-contour diagnostic is

`d(delta_T) / d(latitude)` in K per degree latitude,

calculated from the longitude-mean temperature response on the actual latitude
coordinate. Thus the contour is the difference of the steered and original
meridional temperature gradients, equivalently the meridional derivative of
their difference.

## Data contract

Extend `temperature_fields.nc` without removing its existing variables. Add
daily full-pressure-level temperature and zonal wind for analysis, original,
and all selected steered sources with dimensions

`(init, source, lead, level, latitude, longitude)`.

Retain the existing Z500 and layer-mean temperature variables and their
figures. Validate finite temperature in the existing plausible range and
finite zonal wind. Store variable names and units in field attributes.

An old `temperature_fields.nc` lacks the new full-level variables. `--replot`
must report that incompatibility and instruct the user to rerun without
`--replot`; it must not silently reconstruct or substitute a partial profile.
Running without `--replot` performs the forecast rollout, while later replot
runs reuse the saved fields without inference.

## Figure contract

Write `temperature_u_vertical_sections.png` beside the existing per-case
`temperature_difference_maps.png`. Use a quantitative 2 x 4 grid:

- columns: lead days +1, +3, +5 and +7;
- first row: filled `delta_T`, with black contours of
  `d(delta_T) / d(latitude)`;
- second row: filled `delta_U`.

The horizontal coordinate is latitude from 0 to 90 N. The vertical coordinate
is pressure on a logarithmic axis, with high pressure at the bottom and low
pressure at the top. Use standard labelled pressure ticks drawn from the
available model range.

Temperature panels share one zero-symmetric scale within a case; zonal-wind
panels share a separate zero-symmetric scale. Each limit lies just beyond the
99th percentile of the associated absolute response over all four panels;
values outside use extended colour-bar ends. Each row has one colour bar with
round boundary-aligned labels. Gradient contours use symmetric robust levels,
omit zero, use solid positive and dashed negative lines, and carry inline
labels in K per degree latitude.

Use large publication typography, a white background, a restrained diverging
palette, a left-aligned title containing the initial time and maximum gamma,
and PNG-only output at the requested DPI.

## Existing behaviour

Keep `temperature_difference_maps.png`, both layer definitions, existing CLI
options, reproduction checks, source selection, and saved layer-mean fields.
The new profile plot always uses only the maximum selected gamma even when the
existing map continues to show every selected gamma.

## Verification

- Unit-test full-level extraction, daily dimensions, longitude selection across
  the dateline convention, maximum-gamma selection, K-per-degree gradients,
  old-file rejection, pressure orientation and shared row scales.
- Verify existing layer-weight and layer-map tests remain unchanged.
- Generate one real case, inspect the PNG visually, then run `--replot` and
  confirm it reuses the saved profiles without forecast inference.
- Confirm the output is PNG only and no unrelated working-tree changes are
  modified.
