# Deterministic CRPS Forecast Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Preprocess, evaluate, and plot the ensemble mean and member 0 from `det_crps_forecast_10ens` in the existing deterministic ACC/RMSE workflow.

**Architecture:** Keep the existing three-stage pipeline intact: the preprocessing script materializes two deterministic Zarr stores, the evaluation script registers those stores in its static source mapping, and the plotting script opts both metric sources into its ordered style registry. Focused configuration tests protect the paths, source names, ordering, and labels without running the data-intensive evaluation.

**Tech Stack:** Python 3, pathlib, xarray, pandas, matplotlib, pytest

---

### Task 1: Add failing integration-configuration tests

**Files:**
- Create: `tests/test_det_crps_forecast_evaluation_config.py`
- Inspect: `evaluation/prepare_flow_forecast_003_deterministic_variants.py`
- Inspect: `evaluation/rmse_test_style.py`
- Inspect: `evaluation/plot_rmse_test_style_multi_source.py`

- [ ] **Step 1: Write the failing tests**

```python
from pathlib import Path

import pandas as pd

import evaluation.plot_rmse_test_style_multi_source as plot_mod
import evaluation.prepare_flow_forecast_003_deterministic_variants as prepare_mod
import evaluation.rmse_test_style as metrics_mod


MEAN_NAME = "det_crps_forecast_10ens_mean"
MEMBER0_NAME = "det_crps_forecast_10ens_member0"


def test_preprocessing_defaults_target_det_crps_forecast_10ens() -> None:
    assert prepare_mod.DEFAULT_SOURCE_PATH == (
        prepare_mod.FORECAST_ROOT / "det_crps_forecast_10ens" / "forecast.zarr"
    )
    assert prepare_mod.DEFAULT_MEAN_OUTPUT_PATH == (
        prepare_mod.FORECAST_ROOT / MEAN_NAME / "forecast.zarr"
    )
    assert prepare_mod.DEFAULT_MEMBER0_OUTPUT_PATH == (
        prepare_mod.FORECAST_ROOT / MEMBER0_NAME / "forecast.zarr"
    )


def test_derived_paths_match_det_crps_mean_and_member0(tmp_path: Path) -> None:
    source = tmp_path / "det_crps_forecast_10ens" / "forecast.zarr"

    mean_path, member_path = prepare_mod.derive_output_paths(source, member_index=0)

    assert mean_path == tmp_path / MEAN_NAME / "forecast.zarr"
    assert member_path == tmp_path / MEMBER0_NAME / "forecast.zarr"


def test_metrics_registers_both_det_crps_deterministic_variants() -> None:
    expected = {
        MEAN_NAME: metrics_mod.FORECAST_ROOT / MEAN_NAME / "forecast.zarr",
        MEMBER0_NAME: metrics_mod.FORECAST_ROOT / MEMBER0_NAME / "forecast.zarr",
    }
    assert {
        name: metrics_mod.FORECAST_SOURCES[name]
        for name in expected
    } == expected


def test_plotting_orders_and_styles_both_det_crps_variants() -> None:
    frame = pd.DataFrame(
        {
            "forecast_name": [MEMBER0_NAME, MEAN_NAME],
            "var_level": ["geopotential@500"] * 2,
            "lead_time_hours": [24.0] * 2,
            "acc": [0.8, 0.9],
            "rmse": [1.2, 1.0],
        }
    )

    assert plot_mod._ordered_sources_from_summary(frame) == [MEAN_NAME, MEMBER0_NAME]
    assert plot_mod.MODEL_STYLES[MEAN_NAME]["label"] == "XuanJi-DetCRPS-EnsMean"
    assert plot_mod.MODEL_STYLES[MEMBER0_NAME]["label"] == "XuanJi-DetCRPS-Member0"
    assert plot_mod.MODEL_STYLES[MEAN_NAME]["linestyle"] != (
        plot_mod.MODEL_STYLES[MEMBER0_NAME]["linestyle"]
    )
```

- [ ] **Step 2: Run the focused test and verify RED**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest tests/test_det_crps_forecast_evaluation_config.py -q
```

Expected: failures show the old preprocessing default and missing source/style entries.

- [ ] **Step 3: Commit the failing tests**

```bash
git add tests/test_det_crps_forecast_evaluation_config.py
git commit -m "test: cover det crps evaluation integration"
```

### Task 2: Point deterministic preprocessing defaults at the new forecast

**Files:**
- Modify: `evaluation/prepare_flow_forecast_003_deterministic_variants.py:11-15`
- Test: `tests/test_det_crps_forecast_evaluation_config.py`

- [ ] **Step 1: Replace the three default paths**

```python
DEFAULT_SOURCE_PATH = FORECAST_ROOT / "det_crps_forecast_10ens" / "forecast.zarr"
DEFAULT_MEAN_OUTPUT_PATH = FORECAST_ROOT / "det_crps_forecast_10ens_mean" / "forecast.zarr"
DEFAULT_MEMBER0_OUTPUT_PATH = FORECAST_ROOT / "det_crps_forecast_10ens_member0" / "forecast.zarr"
```

- [ ] **Step 2: Run the preprocessing-path tests**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest tests/test_det_crps_forecast_evaluation_config.py -q
```

Expected: preprocessing assertions pass; evaluation and plotting assertions still fail.

- [ ] **Step 3: Commit the preprocessing change**

```bash
git add evaluation/prepare_flow_forecast_003_deterministic_variants.py
git commit -m "feat: default preprocessing to det crps ensemble"
```

### Task 3: Register both preprocessed variants for ACC/RMSE

**Files:**
- Modify: `evaluation/rmse_test_style.py:21-44`
- Test: `tests/test_det_crps_forecast_evaluation_config.py`

- [ ] **Step 1: Add the deterministic source entries**

Add these entries to `FORECAST_SOURCES`:

```python
    "det_crps_forecast_10ens_mean": (
        FORECAST_ROOT / "det_crps_forecast_10ens_mean" / "forecast.zarr"
    ),
    "det_crps_forecast_10ens_member0": (
        FORECAST_ROOT / "det_crps_forecast_10ens_member0" / "forecast.zarr"
    ),
```

- [ ] **Step 2: Run the focused tests**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest tests/test_det_crps_forecast_evaluation_config.py -q
```

Expected: preprocessing and metric-source assertions pass; plotting assertions still fail.

- [ ] **Step 3: Commit the metric-source change**

```bash
git add evaluation/rmse_test_style.py
git commit -m "feat: evaluate det crps mean and member0"
```

### Task 4: Add both sources to multi-source plots

**Files:**
- Modify: `evaluation/plot_rmse_test_style_multi_source.py:79-250`
- Test: `tests/test_det_crps_forecast_evaluation_config.py`

- [ ] **Step 1: Insert the sources in plotting order**

Append the new paired entries after the existing flow mean/member pair:

```python
    "det_crps_forecast_10ens_mean",
    "det_crps_forecast_10ens_member0",
```

Do not add either name to `EXCLUDED_MODELS`.

- [ ] **Step 2: Define distinct paired styles**

Add to `MODEL_STYLES`:

```python
    "det_crps_forecast_10ens_mean": {
        "color": "#D95F02",
        "label": "XuanJi-DetCRPS-EnsMean",
        "linestyle": "-",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
    "det_crps_forecast_10ens_member0": {
        "color": "#D95F02",
        "label": "XuanJi-DetCRPS-Member0",
        "linestyle": ":",
        "marker": "o",
        "linewidth": LINE_WIDTH,
        "markersize": MARKER_SIZE,
    },
```

- [ ] **Step 3: Run the focused tests and verify GREEN**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest tests/test_det_crps_forecast_evaluation_config.py -q
```

Expected: `4 passed`.

- [ ] **Step 4: Commit the plotting change**

```bash
git add evaluation/plot_rmse_test_style_multi_source.py
git commit -m "feat: plot det crps mean and member0"
```

### Task 5: Verify scripts and provide execution commands

**Files:**
- Verify: `evaluation/prepare_flow_forecast_003_deterministic_variants.py`
- Verify: `evaluation/rmse_test_style.py`
- Verify: `evaluation/plot_rmse_test_style_multi_source.py`
- Verify: `tests/test_det_crps_forecast_evaluation_config.py`

- [ ] **Step 1: Run focused tests freshly**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest tests/test_det_crps_forecast_evaluation_config.py -q
```

Expected: `4 passed`.

- [ ] **Step 2: Compile all changed Python files**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m py_compile \
  evaluation/prepare_flow_forecast_003_deterministic_variants.py \
  evaluation/rmse_test_style.py \
  evaluation/plot_rmse_test_style_multi_source.py \
  tests/test_det_crps_forecast_evaluation_config.py
```

Expected: exit code 0 with no output.

- [ ] **Step 3: Review the scoped diff**

```bash
git diff --check
git diff -- evaluation/prepare_flow_forecast_003_deterministic_variants.py evaluation/rmse_test_style.py evaluation/plot_rmse_test_style_multi_source.py tests/test_det_crps_forecast_evaluation_config.py
```

Expected: no whitespace errors and only the approved path/source/style changes.

- [ ] **Step 4: Hand off the data-intensive run sequence**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python evaluation/prepare_flow_forecast_003_deterministic_variants.py
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python evaluation/rmse_test_style.py
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python evaluation/plot_rmse_test_style_multi_source.py
```

The first command may use `--overwrite` only when replacing previously generated
mean/member0 stores is explicitly desired.
