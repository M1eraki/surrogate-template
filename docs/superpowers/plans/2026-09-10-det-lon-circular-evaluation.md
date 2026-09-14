# Deterministic Longitude-Circular Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Register and plot deterministic longitude-circular ACC/RMSE metrics.

**Architecture:** Reuse the existing multi-source evaluation cache and plotting
pipeline. Add only a forecast-source entry and curated plot metadata.

**Tech Stack:** Python, xarray, pandas, matplotlib, pytest

---

### Task 1: Register and plot the circular forecast

**Files:**
- Modify: `evaluation/rmse_test_style.py`
- Modify: `evaluation/plot_rmse_test_style_multi_source.py`
- Modify: `tests/test_lon_rope_forecast_evaluation_config.py`

- [x] **Step 1: Write failing configuration tests**

Assert that `det_forecast_lon_circular_001_fp32` maps to its forecast Zarr,
appears between LonRoPE and the original deterministic model, and has the
approved label and color.

- [x] **Step 2: Run the focused tests and verify failure**

Run:

```bash
python -m pytest --no-cov -q \
  tests/test_lon_rope_forecast_evaluation_config.py
```

Expected: failures for the absent source and plot metadata.

- [x] **Step 3: Add the source and plot metadata**

Register the forecast path, insert it in `MODEL_ORDER`, and add its blue solid
line style with label `XuanJi-Det-LonCircular`.

- [x] **Step 4: Run focused and related tests**

Run:

```bash
python -m pytest --no-cov -q \
  tests/test_lon_rope_forecast_evaluation_config.py \
  tests/test_det_crps_forecast_evaluation_config.py
```

Observed: the four circular/LonRoPE tests pass. One pre-existing DetCRPS
ordering assertion fails because the current curated plot intentionally
excludes those CRPS sources.

- [x] **Step 5: Verify syntax and patch formatting**

Compile the two evaluation scripts and the test with bytecode directed to
`/tmp`, then run `git diff --check`.
