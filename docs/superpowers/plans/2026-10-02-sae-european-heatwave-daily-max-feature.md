# European Heatwave Daily Maximum SAE Feature Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate one two-row daily evolution figure per 2020 European heatwave, independently selecting the globally strongest strict-SAE feature at every 00 UTC state and pairing it with truth T2m.

**Architecture:** Add a standalone heatwave module while reusing the validated pure date, event-filter, winner-selection, bilinear-restoration, model-loading, and activation-capture helpers from the Ural blocking analysis. Keep heatwave-specific field conversion, filenames, figure labels, European bounds, and orchestration in the new module. Load the model and SAE once, process daily states sequentially, and write one PNG per event plus one combined feature-selection CSV.

**Tech Stack:** Python, NumPy, pandas, xarray, PyTorch, Matplotlib, Cartopy, pytest

---

## File structure

- Create `evaluation/sae/plot_sae_european_heatwave_daily_max_feature.py` for heatwave configuration, truth T2m extraction, plotting, and orchestration.
- Create `tests/test_sae_european_heatwave_daily_max_feature.py` for heatwave-specific defaults, conversion, validation, output naming, and plot-shape behavior.
- Reuse `evaluation/sae/plot_sae_ural_blocking_daily_max_feature.py` for `daily_times`, `filter_events`, `select_daily_winner`, `restore_feature_map`, `panel_title`, and map-extent validation.
- Reuse `evaluation/sae/plot_sae_single_feature.py` for model loading, exact analysis-state selection, analysis opening, and first-forward activation capture.
- Reuse `evaluation/sae/plot_sae_peak_feature_weather.py` for packed-field reading and map drawing.

### Task 1: Specify heatwave-specific behavior

**Files:**
- Create: `tests/test_sae_european_heatwave_daily_max_feature.py`
- Create later: `evaluation/sae/plot_sae_european_heatwave_daily_max_feature.py`

- [ ] **Step 1: Write the failing tests**

Add tests covering the requested defaults and heatwave-only behavior:

```python
import numpy as np
import pandas as pd
import pytest

from evaluation.sae.plot_sae_european_heatwave_daily_max_feature import (
    _event_output_path,
    build_parser,
    kelvin_to_celsius,
    validate_t2m_fields,
)


def test_map_and_colormap_defaults_match_requested_europe_domain():
    args = build_parser().parse_args([])
    assert args.lon_min == -10.0
    assert args.lon_max == 60.0
    assert args.lat_min == 30.0
    assert args.lat_max == 70.0
    assert args.t2m_cmap == "Spectral_r"


def test_kelvin_to_celsius():
    values = np.asarray([273.15, 303.15])
    np.testing.assert_allclose(kelvin_to_celsius(values), [0.0, 30.0])


def test_validate_t2m_fields_requires_daily_model_grid():
    validate_t2m_fields(np.zeros((3, 64, 32)), n_days=3)
    with pytest.raises(ValueError, match=r"\(3, 64, 32\)"):
        validate_t2m_fields(np.zeros((3, 32, 64)), n_days=3)


def test_event_output_path_identifies_heatwave_and_dates(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "evaluation.sae.plot_sae_european_heatwave_daily_max_feature.OUTPUT_DIR",
        tmp_path,
    )
    event = pd.Series({
        "event_id": 2,
        "start_date": pd.Timestamp("2020-07-27"),
        "end_date": pd.Timestamp("2020-07-31"),
    })
    assert _event_output_path(event).name == (
        "event_02_20200727_20200731_daily_max_feature_t2m.png"
    )
```

- [ ] **Step 2: Run the test to verify RED**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest --no-cov -q \
  tests/test_sae_european_heatwave_daily_max_feature.py
```

Expected: test collection fails because the new module does not exist.

- [ ] **Step 3: Commit the failing specification**

```bash
git add tests/test_sae_european_heatwave_daily_max_feature.py
git commit -m "test: specify daily heatwave SAE feature plots"
```

### Task 2: Implement heatwave data selection and plotting

**Files:**
- Create: `evaluation/sae/plot_sae_european_heatwave_daily_max_feature.py`
- Test: `tests/test_sae_european_heatwave_daily_max_feature.py`

- [ ] **Step 1: Add independent configuration and CLI defaults**

Define defaults for the heatwave CSV, 2020 analysis Zarr, trained forecast,
strict layer-7 activation metadata, `dict_m4096_k64/sae_best.pt`, a dedicated
`evaluation/sae_european_heatwave_daily_max_feature_graphcast_strict` output
directory, and the requested map options:

```python
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot daily maximum strict-SAE features and truth T2m for "
            "European heatwave events."
        )
    )
    parser.add_argument("--lon-min", type=float, default=-10.0)
    parser.add_argument("--lon-max", type=float, default=60.0)
    parser.add_argument("--lat-min", type=float, default=30.0)
    parser.add_argument("--lat-max", type=float, default=70.0)
    parser.add_argument("--t2m-cmap", default="Spectral_r")
    return parser
```

- [ ] **Step 2: Implement T2m conversion and validation**

```python
def kelvin_to_celsius(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64) - 273.15


def validate_t2m_fields(values: np.ndarray, n_days: int) -> None:
    expected = (int(n_days), 64, 32)
    if np.asarray(values).shape != expected:
        raise ValueError(
            f"T2m maps have shape {np.asarray(values).shape}; "
            f"expected {expected}."
        )
```

Load exact daily `2m_temperature` values with `_read_field(dataset,
analysis_indices, "2m_temperature", None)`, validate `(n_days, 64, 32)`, and
convert to degrees Celsius.

- [ ] **Step 3: Implement independent daily feature selection**

For each inclusive date, select the exact 00 UTC truth state, call
`_capture_event_activations`, select the global winner across the returned
`(512, n_dict)` matrix, and restore the winner's full 512-token map:

```python
feature, token, peak, token_map = select_daily_winner(activations)
feature_map = restore_feature_map(token_map)
```

Record event ID, date, selected feature, maximum activation, peak token,
token longitude and latitude, and output path.

- [ ] **Step 4: Implement the two-row event figure**

Create `2 × n_days` projected axes. Use `Spectral_r` for both the activation
and T2m rows, one event-wide normalization and one colorbar per row. Draw the
requested `[-10, 60] × [30, 70]` domain, show longitude labels only on the
bottom row and latitude labels only in the first column, and do not draw grid
lines. Set every panel title with `panel_title(timestamp)` so it contains only
`YYYY-MM-DD`.

Use the deterministic filename:

```python
def _event_output_path(event: pd.Series) -> Path:
    event_id = int(event["event_id"])
    start = pd.Timestamp(event["start_date"]).strftime("%Y%m%d")
    end = pd.Timestamp(event["end_date"]).strftime("%Y%m%d")
    return OUTPUT_DIR / (
        f"event_{event_id:02d}_{start}_{end}_daily_max_feature_t2m.png"
    )
```

- [ ] **Step 5: Implement validation and main orchestration**

Validate required CSV columns, event dates, event IDs, bounds, colormap,
checkpoints, strict normalization metadata, and `(512,)` token coordinate
arrays. Load the forecast and SAE once, process selected events, close the
analysis dataset in a `finally` block, and write
`OUTPUT_DIR/daily_max_features.csv`.

- [ ] **Step 6: Run the focused test to verify GREEN**

Run the Task 1 test command. Expected: all tests pass.

### Task 3: Verify integration without changing existing analyses

**Files:**
- Create: `evaluation/sae/plot_sae_european_heatwave_daily_max_feature.py`
- Create: `tests/test_sae_european_heatwave_daily_max_feature.py`

- [ ] **Step 1: Run focused and related regression tests**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest --no-cov -q \
  tests/test_sae_european_heatwave_daily_max_feature.py \
  tests/test_sae_ural_blocking_daily_max_feature.py \
  tests/test_sae_feature_map_axes.py
```

Expected: all tests pass.

- [ ] **Step 2: Compile both new files**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m py_compile \
  evaluation/sae/plot_sae_european_heatwave_daily_max_feature.py \
  tests/test_sae_european_heatwave_daily_max_feature.py
```

Expected: exit code zero with no output.

- [ ] **Step 3: Run one-event smoke validation**

```bash
EVENT_IDS=2 \
OUTPUT_DIR=/tmp/sae_european_heatwave_daily_max_feature_smoke \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m evaluation.sae.plot_sae_european_heatwave_daily_max_feature
```

Expected: event 2 processes five daily 00 UTC states and writes one PNG plus
`daily_max_features.csv` with five rows. The log identifies a newly selected
global maximum feature for each day.

- [ ] **Step 4: Commit only the new tracked test**

The `evaluation` directory is an external symbolic-link target and is not
tracked by this repository. Leave all unrelated working-tree changes intact
and commit only the new tracked test:

```bash
git add tests/test_sae_european_heatwave_daily_max_feature.py
git commit -m "feat: add daily heatwave SAE feature plots"
```

