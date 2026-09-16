# SAE Top-20 Spatial Activation Maps Design

## Goal and scientific scope

Identify the 20 features with the largest total summed activation in the
trained layer-7 sparse autoencoder, then show where each selected feature is
active on average. The figure is a discovery-oriented quantitative grid: it
supports the claim that the most active SAE features have distinguishable
long-term mean geographic structures.

The workflow is restricted to the main `n_dict=4096`, `k=32` dictionary under
`data/sae/layer7/dict_m4096_k32`. It does not include the C1 random-model
control or the C2 frozen-dictionary control.

## Feature-ranking definition

Let `z[t, p, j]` be the non-negative SAE activation at time index `t`, spatial
token `p`, and feature `j`. Define total summed activation as

```text
S[j] = sum_t sum_p z[t, p, j].
```

Rank features in descending order of `S[j]` and select

```text
top20 = argsort(S)[-20:][::-1].
```

This is an unweighted sum over spatial tokens. It is not a physical
area-weighted global integral: high- and low-latitude tokens receive equal
weight. Because every feature is evaluated over the same number of times and
tokens, the ranking is also identical to ranking by unweighted spatiotemporal
mean activation.

The atlas already stores the time-mean activation map `geo_mean`, so the score
can be computed without re-encoding the activation cache:

```text
S[j] = n_snapshots * sum_p geo_mean[j, p].
```

This formula has been cross-checked against the existing unweighted atlas time
series. The two float32 reduction paths return the same top-20 ordering; small
score differences are limited to accumulation round-off.

Ties must be deterministic. Preserve the requested NumPy `argsort` selection
semantics for ordinary inputs. Tests will also require repeated calls on the
same input to return the same order.

For the current atlas, the selected feature IDs in rank order are:

```text
22, 1300, 2083, 1260, 1591,
350, 3139, 2534, 1891, 1642,
3664, 1967, 505, 2891, 2992,
1788, 1865, 2120, 1288, 3342
```

## Spatial-map definition

For every selected feature, calculate the time-mean activation at each token:

```text
M[j, p] = (1 / n_snapshots) * sum_t z[t, p, j].
```

Use the existing `geo_mean` field as `M`. Restore token values to geographic
locations with the stored `token_lon` and `token_lat` arrays and the model's
actual longitude-major, latitude-fastest token ordering. The stored atlas map
has shape `(feature, 32, 16)`; transpose the final two axes for plotting as
`(latitude, longitude)`.

Do not apply cosine-latitude weights to map values. Do not interpolate,
smooth, or otherwise imply resolution finer than the model's 32 by 16 token
grid. Add one cyclic longitude column solely to close the 0/360-degree seam.

## Figure contract

The figure uses a 4-column by 5-row panel layout ordered from rank 1 at the
upper left to rank 20 at the lower right.

- Draw every panel with Python, matplotlib, and Cartopy using a Plate Carree
  projection centered at 180 degrees.
- Overlay coastlines and restrained geographic reference lines on the native
  token cells.
- Use the same sequential colormap for all panels.
- Give every feature an independent linear normalization from zero to that
  feature's actual map maximum.
- Render exact zero activations as white to make spatial sparsity visible.
- Do not draw shared or per-panel colorbars.
- Label each panel with rank, feature ID, and total summed activation `S[j]`
  in scientific notation.

Independent panel ranges make within-feature geography readable but prevent
color-based amplitude comparisons between features. The printed `S[j]` value
is the only cross-panel indication of total activation magnitude.

Export one raster figure only:

```text
data/sae/layer7/dict_m4096_k32/atlas/
    figure_top20_mean_activation_maps.png
```

Use a white background, approximately 183 mm by 230 mm canvas, and 600 dpi.
Do not produce SVG, PDF, or TIFF variants.

## Components and configuration

Add the following files:

```text
configs/sae_spatial_maps.yaml
scripts/plot_sae_spatial_maps.py
tests/test_sae_spatial_maps.py
```

The Hydra configuration defines the atlas input, output directory and PNG
name, `top_n=20`, panel rows and columns, colormap, central longitude, figure
dimensions, resolution, and overwrite behavior. Defaults target only the main
layer-7 SAE.

The plotting script is divided into independently testable helpers for input
validation, score calculation and ranking, token-coordinate reconstruction,
per-panel normalization, and final rendering. It reads only the atlas; it does
not load the forecast model, trained SAE checkpoint, or activation cache.

## Validation and failure behavior

Fail with a clear error before creating the output when:

- the atlas file or a required key is missing;
- `geo_mean`, `token_lon`, `token_lat`, or `n_snapshots` has an incompatible
  shape or value;
- activations or coordinates are non-finite;
- any activation is negative;
- token coordinates do not match longitude-major, latitude-fastest ordering;
- unique longitude and latitude counts do not match the atlas grid axes;
- fewer than `top_n` features are available;
- a selected map has a non-positive maximum;
- rows multiplied by columns does not equal `top_n`;
- the requested output does not end in `.png`; or
- the output already exists and `overwrite` is false.

Create the output directory only after inputs and configuration pass
validation. Save the finished figure directly as the sole result of this
workflow and close it after export.

## Verification

Focused tests will cover:

- Hydra defaults select the main layer-7 atlas, `top_n=20`, a 4 by 5 layout,
  and one PNG output;
- a synthetic case in which total-summed and cosine-area-weighted rankings
  differ selects the total-summed result;
- the score equals the explicit sum over synthetic time and token axes;
- the requested descending `argsort` selection is reproduced;
- longitude-major, latitude-fastest token values are transposed correctly for
  plotting;
- each panel uses an independent linear `[0, max]` range;
- exact zeros are assigned the configured white color;
- the rendered figure has 20 map axes and no colorbar axes;
- invalid shapes, coordinates, values, layout, extension, and overwrite
  attempts fail explicitly; and
- one PNG is produced with the configured dimensions and resolution.

After focused tests pass, run the existing SAE-related tests to check that the
new plotting workflow does not change atlas construction or temporal-spectrum
behavior.
