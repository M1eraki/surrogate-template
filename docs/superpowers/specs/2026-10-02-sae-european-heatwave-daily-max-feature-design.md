# Daily Maximum SAE Features for 2020 European Heatwaves

## Goal

Add a standalone analysis script that pairs the strongest daily SAE feature
with the corresponding truth 2 m temperature during every event in
`evaluation/lime/major_european_heatwave_events_2020.csv`.

## Inputs and defaults

- Event table: `evaluation/lime/major_european_heatwave_events_2020.csv`.
- Analysis data: the existing 2020 test analysis Zarr used by the Ural
  blocking script.
- Forecast model: `data/models/det_train_001/best.ckpt`, with EMA weights by
  default.
- SAE: `data/sae/layer7_graphcast_strict/dict_m4096_k64/sae_best.pt`.
- Activation normalization: the strict GraphCast normalization recorded in
  `data/sae/layer7_graphcast_strict/train_meta.npz`.
- Map extent: longitude `[-10, 60]` and latitude `[30, 70]` by default.
- T2m colormap: `Spectral_r`.

## Daily selection and fields

For each event, the script builds the inclusive sequence from `start_date` to
`end_date` at 00 UTC. Each daily truth state is passed through the forecast
model, and the first-forward layer-7 residual activation is encoded by the
SAE. The winning feature is selected independently each day from the global
maximum over all 512 spatial tokens and all dictionary features. The complete
512-token activation map of that feature is reshaped to `(32, 16)` and
bilinearly restored to the `(64, 32)` longitude-latitude grid.

Truth `2m_temperature` is read at the same daily timestamps and converted from
kelvin to degrees Celsius before plotting.

## Figure and outputs

Create one two-row figure per heatwave event:

1. The upper row shows the independently selected daily maximum SAE feature.
2. The lower row shows truth T2m in degrees Celsius.

Each column represents one date. Individual panel titles contain only the date
in `YYYY-MM-DD` form. Both rows use `Spectral_r`, with one event-wide color
scale and one colorbar per row. Maps show longitude and latitude labels without
grid lines and use the requested European extent.

The standalone module is
`evaluation.sae.plot_sae_european_heatwave_daily_max_feature`. It writes one
PNG per selected event and one combined CSV containing event ID, date, selected
feature, maximum activation, peak token, peak longitude, peak latitude, and
output path. `EVENT_IDS` can restrict processing to selected event IDs.

The command-line interface exposes `--lon-min`, `--lon-max`, `--lat-min`,
`--lat-max`, and `--t2m-cmap`; their defaults are the values above. Environment
variables continue to control model, SAE, data, event, output, device, and
precision paths consistently with the blocking analysis.

## Validation and errors

The script validates event dates, requested event IDs, regional bounds,
colormap names, checkpoint and metadata paths, strict normalization provenance,
token coordinate shapes, daily activation shapes, and restored field shapes.
Tests cover the pure date, selection, conversion, extent, output-name, and
plot-shape behavior. A focused command-line smoke test processes one heatwave
event and confirms that its PNG and CSV are created.

