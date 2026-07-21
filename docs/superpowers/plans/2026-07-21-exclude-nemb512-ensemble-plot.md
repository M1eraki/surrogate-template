# Exclude nemb512 from Ensemble Metrics Plot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Filter `flow_forecast_nemb512_ens10_seed1` out of the ensemble-metrics plotting data without changing metric caches or other sources.

**Architecture:** Add one explicit exclusion set to the plotting module and apply a shared retained-source index to metric values, source keys, and source labels inside `_metric_values_by_source()`. A focused unit test verifies that only nemb512 is removed and that values remain aligned with their metadata.

**Tech Stack:** Python 3, NumPy, pytest, matplotlib

---

### Task 1: Filter excluded cached sources before plotting

**Files:**
- Create: `tests/test_plot_flow_forecast_003_ens10_ensemble_metrics.py`
- Modify: `evaluation/plot_flow_forecast_003_ens10_ensemble_metrics.py:60-165`

- [ ] **Step 1: Write the failing test**

```python
import numpy as np

from evaluation.plot_flow_forecast_003_ens10_ensemble_metrics import (
    _metric_values_by_source,
)


def test_metric_values_excludes_nemb512_and_preserves_source_alignment() -> None:
    values = np.arange(3 * 2 * 2, dtype=np.float64).reshape(3, 2, 2)
    cache = {
        "ensemble_mean_rmse": values,
        "source_keys": np.asarray(
            [
                "flow_forecast_003_ens10",
                "flow_forecast_nemb512_ens10_seed1",
                "det_crps_forecast_10ens",
            ]
        ),
        "source_labels": np.asarray(["Flow", "nemb512", "DetCRPS"]),
    }

    filtered, source_keys, source_labels = _metric_values_by_source(
        cache,
        "ensemble_mean_rmse",
        np.asarray([1], dtype=np.int64),
    )

    assert source_keys == ["flow_forecast_003_ens10", "det_crps_forecast_10ens"]
    assert source_labels == ["Flow", "DetCRPS"]
    np.testing.assert_array_equal(filtered, values[[0, 2]][:, [1], :])
```

- [ ] **Step 2: Run the test and verify RED**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_plot_flow_forecast_003_ens10_ensemble_metrics.py -q --no-cov
```

Expected: FAIL because the current function returns all three sources.

- [ ] **Step 3: Add the exclusion set**

Place after `SOURCE_STYLES`:

```python
EXCLUDED_SOURCE_KEYS = {"flow_forecast_nemb512_ens10_seed1"}
```

- [ ] **Step 4: Apply one retained-source index to values and metadata**

Replace the multi-source return at the end of `_metric_values_by_source()` with:

```python
    retained_indices = [
        index
        for index, source_key in enumerate(source_keys)
        if source_key not in EXCLUDED_SOURCE_KEYS
    ]
    if not retained_indices:
        raise ValueError("No forecast sources remain after applying plot exclusions.")

    return (
        values[retained_indices][:, selected_indices, :],
        [source_keys[index] for index in retained_indices],
        [source_labels[index] for index in retained_indices],
    )
```

- [ ] **Step 5: Run the focused test and verify GREEN**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_plot_flow_forecast_003_ens10_ensemble_metrics.py -q --no-cov
```

Expected: `1 passed`.

- [ ] **Step 6: Verify syntax and source references**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -c \
  "from pathlib import Path; p=Path('evaluation/plot_flow_forecast_003_ens10_ensemble_metrics.py'); compile(p.read_text(), str(p), 'exec'); print('syntax_compile=ok')"
rg -n "EXCLUDED_SOURCE_KEYS|flow_forecast_nemb512_ens10_seed1|retained_indices" \
  evaluation/plot_flow_forecast_003_ens10_ensemble_metrics.py \
  tests/test_plot_flow_forecast_003_ens10_ensemble_metrics.py
```

Expected: compilation succeeds and nemb512 appears only in the exclusion declaration, the existing commented style block, and the focused test fixture.
