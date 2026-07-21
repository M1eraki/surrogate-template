# Exclude nemb512 from Ensemble Metrics Plot Design

## Goal

Stop plotting the cached source `flow_forecast_nemb512_ens10_seed1` in
`evaluation/plot_flow_forecast_003_ens10_ensemble_metrics.py` while retaining
all other cached forecast sources.

## Scope

Only the plotting script and a focused regression test are changed. The
ensemble-metric calculation script and its cache format remain unchanged.

## Design

Define an explicit set of source keys excluded from plotting:

```python
EXCLUDED_SOURCE_KEYS = {"flow_forecast_nemb512_ens10_seed1"}
```

After `_metric_values_by_source()` reads the metric array, source keys, and
source labels from a multi-source cache, it builds the indices whose keys are
not excluded. It applies the same indices to the source axis of the metric
array and to both metadata lists before returning them. This keeps values,
keys, and labels aligned and ensures every downstream plotting loop sees only
eligible sources.

The legacy two-dimensional cache path remains unchanged because it represents
only `flow_forecast_003_ens10` and cannot contain the excluded source.

## Error Handling

Existing validation for unsupported metric-array dimensions remains in place.
If every source in a multi-source cache is excluded, the function raises a
clear `ValueError` instead of producing empty figures.

## Verification

A focused test constructs a three-source cache containing:

- `flow_forecast_003_ens10`
- `flow_forecast_nemb512_ens10_seed1`
- `det_crps_forecast_10ens`

The test verifies that the returned source keys and labels omit only nemb512
and that the returned metric values still correspond to the two retained
sources in their original order. A source compilation check verifies syntax.
