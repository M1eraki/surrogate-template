# SAE feature-map colormap design

## Goal

Make `evaluation/sae_feature_maps_k64_test2020.png` use the yellow-green-blue
fill shown in the supplied reference image.

## Change

In `evaluation/sae/plot_sae_feature_maps.py`, use Matplotlib's `YlGnBu`
colormap for both map-rendering branches. Keep the existing per-panel
normalization (`vmin=0` and each feature's own `vmax`), independent colorbars,
feature selection, statistics, titles, coastlines, and layout unchanged.

## Verification

Compile the script, verify both `pcolormesh` calls use the same colormap, and
regenerate the test-2020 figure with the existing experiment settings.
