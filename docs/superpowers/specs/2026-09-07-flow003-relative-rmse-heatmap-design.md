# Flow003 Relative RMSE Increase Heatmap Design

## Goal

Extend `evaluation/plot_importance_flow003.py` with a second heatmap that
shows how permutation-induced relative RMSE changes vary over pseudo-time.
The existing normalised-importance figure remains unchanged.

## Metric

For each permutation group, pseudo-time, and output variable, compute:

```text
relative_rmse_increase_percent =
    100 * (group_rmse - baseline_rmse) / baseline_rmse
```

The calculation uses the stored variable-level arrays `agg_baseline` and
`agg_<group>` from `estimate_importance_flow003_scores.npz`. Negative values
are retained and mean that permutation reduced RMSE.

If any baseline RMSE value is zero, the calculation raises a clear
`ValueError` instead of producing NaN or infinity.

## Figure

The new figure follows the existing heatmap layout:

- columns: permutation groups;
- rows: predicted variables;
- horizontal direction: pseudo-time;
- colour: relative RMSE increase in percent.

All panels share one blue-white-red diverging colour scale centred at zero.
The lower and upper limits are symmetric and equal to the largest absolute
relative RMSE change across every plotted group, variable, and pseudo-time.
This shared scale preserves comparisons across pseudo-time and panels.

The figure is saved alongside the existing output as:

```text
estimate_importance_flow003_relative_rmse_increase.png
```

When `--out-name` is customised, the new name is derived from its stem by
appending `_relative_rmse_increase` while preserving its extension.

## Code Structure

Add a small pure calculation helper for relative RMSE increases and a
separate plotting function for the new heatmap. Reuse the existing labels,
group ordering, pseudo-time ticks, publication styling, and output directory.
The main function validates that all required `agg_*` arrays are present,
creates the original plot, and then creates the new plot.

## Verification

Unit tests cover:

- the percentage formula;
- preservation of negative changes;
- rejection of zero baseline values;
- deterministic derivation of the second output filename.

Run the focused tests, a Python syntax check, and the plotting script against
an available score file if one exists in the workspace.
