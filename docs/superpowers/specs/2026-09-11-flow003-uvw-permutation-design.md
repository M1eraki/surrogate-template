# Flow003 UVW Joint Permutation Design

## Goal

Add one permutation-importance case that measures the joint contribution of
the three pressure-level wind variables U, V, and W, and expose it as one
`UVW` column in the existing importance plots.

## Semantics

The new group is named `level_vars_uvw`. U, V, and W are identified from the
selected pressure-level variable names rather than assumed to occupy fixed
absolute variable positions. Their complete level-channel blocks are moved
together by the same one-sample roll along the batch dimension. All other
conditioning channels remain unchanged.

This preserves the U/V/W relationship within the donor sample while breaking
the joint wind field's association with the receiving sample, its other state
variables, and its prediction target. It therefore estimates grouped UVW
importance without introducing independently mismatched wind components.

## Integration

`estimate_importance_flow003.py` receives the selected level-variable names,
resolves the three required blocks, adds `level_vars_uvw` after
`all_conditioning`, and stores its raw, aggregated, and normalized scores via
the existing generic save path. It raises a clear error if any required wind
variable is absent or duplicated.

`plot_importance_flow003.py` inserts `level_vars_uvw` in the reconstructed
group order and labels it `UVW`, so both existing plot products include the
new column.

## Verification

Unit tests verify that U/V/W are rolled jointly across samples, unrelated
channels are untouched, the plot order contains the group, and its display
label is `UVW`.
