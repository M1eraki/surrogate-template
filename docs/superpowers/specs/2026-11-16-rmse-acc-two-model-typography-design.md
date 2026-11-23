# Two-model ACC/RMSE target-figure typography design

## Objective

Make the 2 x 4 target figures publication-readable, especially
`acc_test_style_multi_source_targets_lat_mse_simple.png`, while allowing a
single command to plot only XuanJi-Det and ArchWeather-Det.

## Scope

- Increase target-grid tick, axis-label, panel-title, and legend fonts
  substantially.
- Show the metric y-axis title only on the first column of each row.
- Preserve the bold, left-aligned Science panel labels `(A)` through `(H)`.
- Add an optional comma-separated `FORECAST_NAMES` environment variable.
- Preserve the current all-model behaviour when `FORECAST_NAMES` is unset.
- Apply the shared target-grid typography to both ACC and RMSE target figures;
  leave the two summary figures unchanged.

## Selected design

Use target-grid sizes of 38 pt for tick labels, 42 pt for axis labels and panel
titles, and 34 pt for the legend. The existing figure size, model colours,
line styles, data processing, output filenames, and summary-figure typography
remain unchanged.

When `FORECAST_NAMES` is set, parse it as a comma-separated ordered list of
internal forecast names and retain only names present in the input summary.
Explicit selection overrides the default exclusion list so that ArchWeather
can be requested without changing the default all-model plot. Raise a clear
error if a requested name is absent. The intended two-model selection is:

```text
det_forecast_001,geoarches_det_001_forecast
```

## Verification

- Unit-test default source selection and ordered environment filtering.
- Unit-test that only first-column target axes carry the y-axis title.
- Render the real two-model ACC figure and inspect title, tick, legend, and
  y-axis-label readability and overlap.
- Run Python syntax checks and focused plotting tests.
