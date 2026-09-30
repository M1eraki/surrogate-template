# SAE feature-map bilinear upsampling design

## Goal

Add an optional display mode to
`evaluation.sae.plot_sae_feature_maps` that interpolates each SAE feature map
from the `(32, 16)` token grid to the model's `(64, 32)` longitude-latitude
grid with bilinear interpolation. Existing commands and output remain
unchanged unless the new mode is selected.

## Interface

The script keeps the existing `UPSAMPLE` switch and adds
`UPSAMPLE_METHOD`:

- `UPSAMPLE=0`: draw the `(32, 16)` token grid directly. The method setting is
  ignored.
- `UPSAMPLE=1 UPSAMPLE_METHOD=nearest`: use the existing `2 x 2` replication.
  This remains the default.
- `UPSAMPLE=1 UPSAMPLE_METHOD=bilinear`: interpolate to `(64, 32)`.

Any other `UPSAMPLE_METHOD` value raises a clear `ValueError`.

## Interpolation behavior

Interpolation operates on maps stored as `(feature, longitude, latitude)`.
The destination coordinates are the centres obtained by splitting every
token-grid cell into two model-grid cells.

Longitude is periodic. Interpolation across the `0/360` seam uses the last
and first longitude token as neighbours. Latitude is not periodic; destination
centres outside the range of token centres use the nearest boundary value.
This prevents artificial extrapolation at the poles and keeps nonnegative SAE
activation fields nonnegative.

The existing `_to_model_grid(maps)` call remains valid and retains nearest
replication. A method argument selects bilinear interpolation without breaking
other analysis scripts that import this helper.

## Ranking, plotting, and output

Feature ranking and area-weighted scores continue to use the original atlas
arrays on the `(32, 16)` token grid. Upsampling is a display operation only.
Panel colour limits, title peaks, and CSV peak coordinates use the displayed
grid, matching current behavior after nearest upsampling.

The module documentation and examples will describe the new environment
variable and include a bilinear command example.

## Verification

Focused tests will establish that:

1. nearest mode remains identical to `2 x 2` replication;
2. bilinear mode returns `(n_features, 64, 32)`;
3. bilinear interpolation preserves a constant field;
4. longitude interpolation is continuous across the periodic seam;
5. invalid methods raise a clear error.

The focused feature-map test file and Python compilation check will be run
after implementation.
