# SAE daily-event feature selection scope

## Goal

Add the same explicit feature-selection switch to:

- `evaluation/sae/plot_sae_ural_blocking_daily_max_feature.py`
- `evaluation/sae/plot_sae_european_heatwave_daily_max_feature.py`

The switch determines whether each daily winning SAE feature is selected over all spatial tokens or only over tokens inside the physical-variable plotting domain.

## Command-line interface

Both scripts expose:

```text
--feature-selection-scope {global,region}
```

The default is `global`, preserving existing commands and current behavior.

Examples:

```bash
python -m evaluation.sae.plot_sae_ural_blocking_daily_max_feature \
  --feature-selection-scope global
```

```bash
python -m evaluation.sae.plot_sae_european_heatwave_daily_max_feature \
  --feature-selection-scope region
```

## Selection behavior

For activations `A` shaped `(512, n_dict)`:

- `global` selects `argmax(A)` over every token-feature pair.
- `region` normalizes token longitudes to `[-180, 180)` and creates an inclusive mask from the active map extent. It then selects the maximum over all masked tokens and all features.

The selected feature's complete 512-token activation vector is retained, reshaped to `(32, 16)`, restored to the `(64, 32)` model grid, and cropped only during plotting. Thus the switch changes feature selection, not map reconstruction.

If no token lies inside the requested extent, the script raises a clear `ValueError`.

## Output provenance

Each row in `daily_max_features.csv` includes:

```text
selection_scope
```

Its value is `global` or `region`. Existing feature, token, peak value, location, and output-file columns remain unchanged.

## Implementation structure

The blocking script owns the shared selection helpers because the heatwave script already imports common daily-event utilities from it:

- Keep `select_daily_winner(activations)` unchanged for compatibility.
- Add `select_regional_daily_winner(activations, token_lon, token_lat, map_extent)`.
- Add a small dispatcher that validates the scope and calls the appropriate helper.
- Thread `feature_selection_scope` from each parser through `main()` and `_process_event()`.

## Testing

Focused tests cover:

1. Both parsers default to `global` and accept `region`.
2. Global selection can choose a stronger token outside the plotting region.
3. Regional selection ignores that outside token and returns the strongest in-region token.
4. Regional selection correctly handles longitudes stored in `[0, 360)` for a domain such as `[-10, 60]`.
5. Regional selection raises when the extent contains no tokens.
6. CSV records receive the selected scope.
7. Existing interpolation, colorbar, map-layout, and global-selection tests continue to pass.
