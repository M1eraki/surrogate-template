# Ural blocking daily Z500 anomaly design

## Goal

Change `evaluation/sae/plot_sae_ural_blocking_daily_max_feature.py` so the physical-variable row shows truth 500 hPa geopotential-height anomalies instead of absolute geopotential height.

## Data sources

Truth continues to come from the configured analysis dataset and its packed `truth` variable.

Climatology defaults to:

```text
/net/libre/camelot/chaopeng.ji/data/more_level_val_data/clim_data_same_arch.zarr
```

The environment variable `CLIM_DATA_PATH` can override this path.

The climatology dataset must contain packed variable `climatology` with `var_name`, `hour`, `dayofyear`, `level`, `longitude`, and `latitude` coordinates. The script selects `var_name="geopotential"` and `level=500`.

## Anomaly definition

For each event timestamp `t`, select the climatology field using its exact UTC hour and one-based day of year, matching `evaluation/rmse_test_style.py`:

```text
climatology[hour(t), dayofyear(t), level=500]
```

Compute geopotential-height anomaly in metres as:

```text
z500_anomaly = (truth_geopotential - climatology_geopotential) / 9.80665
```

Truth and climatology must both be arranged as `(time, longitude, latitude)` and have identical longitude/latitude coordinates before subtraction. Missing hours, missing day-of-year entries, coordinate disagreement, or non-finite data raise clear errors.

## Plot behavior

The first row remains the selected SAE activation field. The second row becomes Z500 anomaly.

- Row label: `Z500 anomaly`
- Colorbar label: `Z500 anomaly (m)`
- Colormap: existing configurable `RdBu_r` default
- Normalization: shared across all event days, zero-centered, with symmetric limits based on the largest absolute regional anomaly
- Display interpolation: existing two-times interpolation and 24-level `contourf`
- Feature selection: existing `--feature-selection-scope {global,region}` remains unchanged

## Output naming

Each event figure uses:

```text
event_<id>_<start>_<end>_daily_max_feature_z500_anomaly.png
```

This avoids overwriting prior absolute-Z500 figures. The combined CSV keeps its current name and points each row to the new anomaly image.

## Resource handling

Open the climatology dataset once in `main()`, pass it to event processing, and close it in the same `finally` block as the truth analysis dataset. Only selected Z500 fields for event timestamps are loaded.

## Testing

Tests cover:

1. Exact `hour` and `dayofyear` climatology selection.
2. Conversion from geopotential difference to metres.
3. Leap-day/day 366 indexing through coordinate selection rather than positional assumptions.
4. Rejection of missing hour and mismatched spatial coordinates.
5. Symmetric, zero-centered anomaly normalization.
6. New output filename suffix and labels.
7. Existing feature-selection scopes and display settings continue to pass.
