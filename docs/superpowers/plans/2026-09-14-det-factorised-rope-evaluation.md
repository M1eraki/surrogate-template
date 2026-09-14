# Deterministic Factorised-RoPE Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Register the completed deterministic Factorised-RoPE forecast for existing ACC/RMSE computation and include it in every default multi-source comparison plot.

**Architecture:** Extend the existing declarative forecast-source mapping and plotting order/style mapping. Reuse all current metric and plotting functions unchanged so the new model is evaluated identically to the three existing deterministic models.

**Tech Stack:** Python, pathlib, pandas, xarray, Matplotlib, pytest

---

### Task 1: Define the expected evaluation registration

**Files:**
- Modify: `tests/test_lon_rope_forecast_evaluation_config.py`
- Modify: `evaluation/rmse_test_style.py:23-57`

- [ ] **Step 1: Add a failing source-registration test**

Add the constant and test:

```python
FACTORISED_ROPE_FORECAST_NAME = "det_factorised_rope_forecast_001_fp32"


def test_metrics_registers_factorised_rope_forecast() -> None:
    assert metrics_mod.FORECAST_SOURCES[FACTORISED_ROPE_FORECAST_NAME] == (
        metrics_mod.FORECAST_ROOT
        / FACTORISED_ROPE_FORECAST_NAME
        / "forecast.zarr"
    )
```

- [ ] **Step 2: Verify the new test fails for the missing key**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  --no-cov -q \
  tests/test_lon_rope_forecast_evaluation_config.py::test_metrics_registers_factorised_rope_forecast
```

Expected: `KeyError: 'det_factorised_rope_forecast_001_fp32'`.

- [ ] **Step 3: Register the forecast source**

Add this entry to `FORECAST_SOURCES` alongside the other deterministic
variants:

```python
"det_factorised_rope_forecast_001_fp32": (
    FORECAST_ROOT
    / "det_factorised_rope_forecast_001_fp32"
    / "forecast.zarr"
),
```

- [ ] **Step 4: Verify the registration test passes**

Run the command from Step 2. Expected: `1 passed`.

### Task 2: Define and implement plotting order and style

**Files:**
- Modify: `tests/test_lon_rope_forecast_evaluation_config.py`
- Modify: `evaluation/plot_rmse_test_style_multi_source.py:80-136`

- [ ] **Step 1: Add a failing plotting test**

Create a summary frame containing all four deterministic forecast names and
assert this source order:

```python
[
    FACTORISED_ROPE_FORECAST_NAME,
    FORECAST_NAME,
    CIRCULAR_FORECAST_NAME,
    "det_forecast_001",
]
```

Also assert:

```python
style["label"] == "XuanJi-Det-FactorisedRoPE"
style["color"] == "#CC79A7"
```

- [ ] **Step 2: Verify the plot test fails**

Run the new test with `pytest --no-cov -q`. Expected: the new source is absent
from the returned order or style mapping.

- [ ] **Step 3: Add order and style declarations**

Prepend `det_factorised_rope_forecast_001_fp32` to `MODEL_ORDER` and add:

```python
"det_factorised_rope_forecast_001_fp32": {
    "color": "#CC79A7",
    "label": "XuanJi-Det-FactorisedRoPE",
    "linestyle": "-",
    "marker": "o",
    "linewidth": LINE_WIDTH,
    "markersize": MARKER_SIZE,
},
```

- [ ] **Step 4: Verify the plot test passes**

Run the new plot test with `pytest --no-cov -q`. Expected: `1 passed`.

### Task 3: Verify the integrated scripts

**Files:**
- Verify: `evaluation/rmse_test_style.py`
- Verify: `evaluation/plot_rmse_test_style_multi_source.py`
- Verify: `tests/test_lon_rope_forecast_evaluation_config.py`

- [ ] **Step 1: Run the focused evaluation configuration tests**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  --no-cov -q tests/test_lon_rope_forecast_evaluation_config.py
```

Expected: all tests pass.

- [ ] **Step 2: Compile both evaluation scripts using a writable cache**

```bash
PYTHONPYCACHEPREFIX=/tmp/codex_factorised_eval_pycache \
  /cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m py_compile \
  evaluation/rmse_test_style.py \
  evaluation/plot_rmse_test_style_multi_source.py
```

Expected: exit code 0 with no output.

- [ ] **Step 3: Review source declarations and working-tree status**

Use `rg` to confirm the name occurs in both scripts and inspect the relevant
line ranges. Preserve all unrelated user files and do not run the long metric
calculation or plotting job during unit verification.
