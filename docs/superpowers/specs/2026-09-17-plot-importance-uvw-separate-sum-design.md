# UVW Separate-Permutation Sum Column Design

## Goal

Extend both heatmaps produced by
`evaluation/plot_importance_flow003.py` with a derived column that sums the
results from permuting U, V, and W separately. Keep the existing joint UVW
permutation column so the two quantities can be compared directly.

## Data source and mapping

The existing NPZ file already contains individual pressure-level variable
results under `rel_level_var_i` and `agg_level_var_i`. No forecast or
importance recomputation is required.

Derive the U, V, and W group keys from `var_names` and `level_var_indices`,
using the exact names:

- `u_component_of_wind`
- `v_component_of_wind`
- `vertical_velocity`

Each name must occur exactly once among the selected level variables. Missing
or duplicate matches raise `ValueError` instead of silently selecting the
wrong columns.

## Derived values

Add an in-memory group named `level_vars_uvw_sum`.

For the normalized-importance heatmap:

```text
rel_UVW_sum = rel_U + rel_V + rel_W
```

For the relative-RMSE-increase heatmap:

```text
relative_UVW_sum = relative_U + relative_V + relative_W
```

The second expression is equivalent to summing the three independent RMSE
increments and dividing by the common baseline. It is intentionally not the
same as jointly permuting U, V, and W, because their interaction and retained
cross-variable structure may differ.

## Layout and colour scales

Insert `level_vars_uvw_sum` immediately after the existing
`level_vars_uvw` column. Label the new column `U + V + W\n(separate)` and keep
the existing joint column labeled `UVW`.

The normalized sum may exceed one. Preserve its actual value and use a shared
colour limit of the maximum of one and all plotted finite normalized values.
Do not clip the derived data or renormalize the original columns.

The relative-RMSE figure retains its symmetric blue-white-red scale centred
at zero. Its shared limit includes the new sum column.

## Validation and tests

Add focused tests that verify:

- U, V, and W keys are located by variable name rather than assumed position;
- missing or duplicate U/V/W variables raise an explicit error;
- normalized and relative-RMSE arrays are summed elementwise;
- the new group appears directly after the joint UVW group;
- both plotting calls receive the derived column;
- normalized plotting accepts values greater than one without clipping them
  to the old fixed range.

The change is confined to the plotting script and its tests. Existing NPZ
files remain compatible and do not need regeneration.
