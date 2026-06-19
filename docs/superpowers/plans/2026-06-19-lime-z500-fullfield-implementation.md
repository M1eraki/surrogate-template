# LIME Z500 Full-Field Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a new full-field Z500 LIME forecast, fit, and visualization chain without changing the existing BINX LIME scripts.

**Architecture:** Add three new user-facing scripts plus one small shared module. The forecast script saves baseline and 80 signed-perturbation Z500 ensemble forecasts; the fit script solves weighted Ridge LIME with one scalar beta per variable and a spatial intercept; the viz script renders beta, fit quality, intercept, and optional forecast spread diagnostics.

**Tech Stack:** Python, NumPy, xarray/zarr, PyTorch/Lightning Fabric, Hydra/OmegaConf, scikit-learn-free closed-form Ridge via NumPy, matplotlib, pytest.

---

## File Structure

- Create: `evaluation/lime/lime_z500_fullfield_common.py`
  - Shared constants, seed parsing, variable grouping, sample metadata, task partitioning, Z500 standardization, output dataset builders.
- Create: `evaluation/lime/run_lime_z500_fullfield_forecasts.py`
  - Loads flow model with default `data/models/flow_train_003/best.ckpt`, `load_ema=True`, `precision=32-true`; runs baseline and perturbation Z500 forecasts; supports single-GPU and task-parallel multi-GPU execution.
- Create: `evaluation/lime/run_lime_z500_fullfield_fit.py`
  - Reads forecast zarr and perturbations, reconstructs standardized perturbed initial conditions, computes distances/weights, solves weighted Ridge, saves beta/intercept/metrics.
- Create: `evaluation/lime/run_lime_z500_fullfield_viz.py`
  - Reads beta and optional forecast zarr, writes PNG diagnostics.
- Create: `tests/test_lime_z500_fullfield_common.py`
- Create: `tests/test_lime_z500_fullfield_forecasts.py`
- Create: `tests/test_lime_z500_fullfield_fit.py`
- Create: `tests/test_lime_z500_fullfield_viz.py`

## Task 1: Shared Constants, Sample Metadata, And Task Partitioning

**Files:**
- Create: `evaluation/lime/lime_z500_fullfield_common.py`
- Test: `tests/test_lime_z500_fullfield_common.py`

- [ ] **Step 1: Write failing tests for sample metadata and device partitioning**

```python
import numpy as np

from evaluation.lime.lime_z500_fullfield_common import (
    DEFAULT_ENSEMBLE_SEEDS,
    VARIABLE_NAMES,
    build_sample_metadata,
    parse_devices,
    partition_indices,
    parse_int_list,
)


def test_build_sample_metadata_uses_lag_major_positive_negative_order():
    lag, sign = build_sample_metadata(n_lags=3, n_events=2)

    assert lag.shape == (2, 6)
    assert sign.shape == (2, 6)
    np.testing.assert_array_equal(lag[0], [1, 1, 2, 2, 3, 3])
    np.testing.assert_array_equal(sign[0], [1, -1, 1, -1, 1, -1])
    np.testing.assert_array_equal(lag[1], lag[0])
    np.testing.assert_array_equal(sign[1], sign[0])


def test_parse_devices_accepts_count_and_explicit_ids():
    assert parse_devices("1") == [0]
    assert parse_devices("3") == [0, 1, 2]
    assert parse_devices("0,2") == [0, 2]
    assert parse_devices([1, 3]) == [1, 3]


def test_partition_indices_covers_every_index_once_in_order():
    partitions = partition_indices(10, n_parts=3)
    assert partitions == [[0, 3, 6, 9], [1, 4, 7], [2, 5, 8]]
    flattened = sorted(i for part in partitions for i in part)
    assert flattened == list(range(10))


def test_defaults_are_explicit():
    assert DEFAULT_ENSEMBLE_SEEDS == tuple(range(1001, 1011))
    assert VARIABLE_NAMES == ("Z", "U", "V", "T", "Q", "W", "U10m", "V10m", "T2m", "MSLP")
    assert parse_int_list("1001,1002") == [1001, 1002]
```

- [ ] **Step 2: Run the tests and verify they fail**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_common.py -q --no-cov
```

Expected: import failure because `lime_z500_fullfield_common.py` does not exist.

- [ ] **Step 3: Implement shared constants and helpers**

Add `evaluation/lime/lime_z500_fullfield_common.py`:

```python
#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).absolute().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DATA_ROOT = Path("/net/libre/camelot/chaopeng.ji/data/more_level_val_data")

DEFAULT_TRAINING_RUN_DIR = REPO_ROOT / "data/models/flow_train_003"
DEFAULT_CKPT_PATH = DEFAULT_TRAINING_RUN_DIR / "best.ckpt"
DEFAULT_ANALYSIS_PATH = DATA_ROOT / "wb2_test_same_arch_64_32.zarr"
DEFAULT_CLIM_PATH = DATA_ROOT / "clim_data_same_arch.zarr"
DEFAULT_STATS_PATH = DATA_ROOT / "mean_std_all_timefirst_spatial_avg.pt"
DEFAULT_PERTURBATIONS_PATH = (
    REPO_ROOT
    / "data/laf_perturbations/ural_blocking_events_2020_det_forecast_001_laf_lime.zarr"
)
DEFAULT_EVENTS_CSV = SCRIPT_DIR / "ural_blocking_events_2020.csv"
DEFAULT_FORECAST_OUTPUT = REPO_ROOT / "data/lime_analysis/lime_z500_fullfield_forecasts.zarr"
DEFAULT_BETA_OUTPUT = REPO_ROOT / "data/lime_analysis/lime_z500_fullfield_beta.zarr"
DEFAULT_FIGURE_DIR = SCRIPT_DIR / "figures_z500_fullfield_lime"

VARIABLE_NAMES = ("Z", "U", "V", "T", "Q", "W", "U10m", "V10m", "T2m", "MSLP")
DEFAULT_ENSEMBLE_SEEDS = tuple(range(1001, 1011))
LEAD_DAYS = (1, 3, 5, 7)
MODEL_STEP_HOURS = 6
LEAD_STEPS_1BASED = tuple(day * 24 // MODEL_STEP_HOURS for day in LEAD_DAYS)


def parse_int_list(text: str | Sequence[int]) -> list[int]:
    if isinstance(text, str):
        values = [part.strip() for part in text.split(",")]
        out = [int(part) for part in values if part]
    else:
        out = [int(value) for value in text]
    if not out:
        raise ValueError("integer list must not be empty")
    return out


def parse_devices(value: str | int | Sequence[int]) -> list[int]:
    if isinstance(value, int):
        if value <= 0:
            raise ValueError("device count must be positive")
        return list(range(value))
    if isinstance(value, str):
        value = value.strip()
        if "," in value:
            devices = [int(part.strip()) for part in value.split(",") if part.strip()]
            if not devices:
                raise ValueError("device list must not be empty")
            return devices
        count = int(value)
        if count <= 0:
            raise ValueError("device count must be positive")
        return list(range(count))
    devices = [int(item) for item in value]
    if not devices:
        raise ValueError("device list must not be empty")
    return devices


def build_sample_metadata(n_lags: int, n_events: int) -> tuple[np.ndarray, np.ndarray]:
    if n_lags <= 0 or n_events <= 0:
        raise ValueError("n_lags and n_events must be positive")
    lag_one = np.repeat(np.arange(1, n_lags + 1, dtype=np.int32), 2)
    sign_one = np.tile(np.asarray([1, -1], dtype=np.int8), n_lags)
    lag = np.repeat(lag_one[np.newaxis, :], n_events, axis=0)
    sign = np.repeat(sign_one[np.newaxis, :], n_events, axis=0)
    return lag, sign


def partition_indices(n_items: int, n_parts: int) -> list[list[int]]:
    if n_items < 0:
        raise ValueError("n_items must be non-negative")
    if n_parts <= 0:
        raise ValueError("n_parts must be positive")
    return [list(range(part, n_items, n_parts)) for part in range(n_parts)]
```

- [ ] **Step 4: Run tests**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_common.py -q --no-cov
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add evaluation/lime/lime_z500_fullfield_common.py tests/test_lime_z500_fullfield_common.py
git commit -m "test: add Z500 full-field LIME common helpers"
```

## Task 2: Forecast Output Dataset Assembly And Seed Policy

**Files:**
- Modify: `evaluation/lime/lime_z500_fullfield_common.py`
- Create: `evaluation/lime/run_lime_z500_fullfield_forecasts.py`
- Test: `tests/test_lime_z500_fullfield_forecasts.py`

- [ ] **Step 1: Write failing tests for forecast dataset shape and fixed seeds**

```python
import argparse
import numpy as np

from evaluation.lime.run_lime_z500_fullfield_forecasts import (
    build_forecast_output_dataset,
    run_seeded_dummy_ensemble,
)


def test_build_forecast_output_dataset_has_required_dimensions():
    baseline_member = np.zeros((2, 3, 4, 5, 6), dtype=np.float32)
    baseline_mean = baseline_member.mean(axis=1)
    pert_member = np.zeros((2, 4, 3, 4, 5, 6), dtype=np.float32)
    pert_mean = pert_member.mean(axis=2)
    sample_lag = np.array([[1, 1, 2, 2], [1, 1, 2, 2]], dtype=np.int32)
    sample_sign = np.array([[1, -1, 1, -1], [1, -1, 1, -1]], dtype=np.int8)

    ds = build_forecast_output_dataset(
        z500_baseline_member=baseline_member,
        z500_baseline_mean=baseline_mean,
        z500_pert_member=pert_member,
        z500_pert_mean=pert_mean,
        event_ids=np.array([11, 12], dtype=np.int32),
        start_dates=["2020-01-01", "2020-02-01"],
        lead_days=[1, 3, 5, 7],
        lon=np.arange(5),
        lat=np.arange(6),
        sample_lag=sample_lag,
        sample_sign=sample_sign,
        ensemble_seeds=[1001, 1002, 1003],
    )

    assert ds["z500_baseline_member"].dims == ("event", "member", "lead_day", "longitude", "latitude")
    assert ds["z500_pert_member"].dims == ("event", "sample", "member", "lead_day", "longitude", "latitude")
    assert ds["z500_pert_mean"].shape == (2, 4, 4, 5, 6)
    np.testing.assert_array_equal(ds["ensemble_seed"].values, [1001, 1002, 1003])
    np.testing.assert_array_equal(ds["sample_sign"].values[0], [1, -1, 1, -1])


def test_same_member_seeds_reproduce_baseline_and_perturbed_noise():
    args = argparse.Namespace()
    x0 = np.zeros((2, 2), dtype=np.float32)
    delta = np.ones((2, 2), dtype=np.float32)
    seeds = [1001, 1002]

    baseline = run_seeded_dummy_ensemble(x0, seeds, args)
    perturbed = run_seeded_dummy_ensemble(x0 + delta, seeds, args)
    repeated = run_seeded_dummy_ensemble(x0, seeds, args)

    np.testing.assert_allclose(baseline, repeated)
    np.testing.assert_allclose(perturbed - baseline, delta[np.newaxis])
```

- [ ] **Step 2: Run tests and verify they fail**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_forecasts.py -q --no-cov
```

Expected: import failure because the forecast script does not exist.

- [ ] **Step 3: Implement minimal output dataset and dummy seed helper**

Add to `evaluation/lime/run_lime_z500_fullfield_forecasts.py`:

```python
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import numpy as np
import torch
import xarray as xr


def build_forecast_output_dataset(
    *,
    z500_baseline_member: np.ndarray,
    z500_baseline_mean: np.ndarray,
    z500_pert_member: np.ndarray,
    z500_pert_mean: np.ndarray,
    event_ids: np.ndarray,
    start_dates: list[str],
    lead_days: list[int],
    lon: np.ndarray,
    lat: np.ndarray,
    sample_lag: np.ndarray,
    sample_sign: np.ndarray,
    ensemble_seeds: list[int],
) -> xr.Dataset:
    return xr.Dataset(
        data_vars={
            "z500_baseline_member": (
                ("event", "member", "lead_day", "longitude", "latitude"),
                z500_baseline_member.astype(np.float32),
            ),
            "z500_baseline_mean": (
                ("event", "lead_day", "longitude", "latitude"),
                z500_baseline_mean.astype(np.float32),
            ),
            "z500_pert_member": (
                ("event", "sample", "member", "lead_day", "longitude", "latitude"),
                z500_pert_member.astype(np.float32),
            ),
            "z500_pert_mean": (
                ("event", "sample", "lead_day", "longitude", "latitude"),
                z500_pert_mean.astype(np.float32),
            ),
            "sample_lag": (("event", "sample"), sample_lag.astype(np.int32)),
            "sample_sign": (("event", "sample"), sample_sign.astype(np.int8)),
        },
        coords={
            "event": np.arange(len(event_ids), dtype=np.int32),
            "event_id": ("event", event_ids.astype(np.int32)),
            "start_date": ("event", [str(value) for value in start_dates]),
            "sample": np.arange(z500_pert_member.shape[1], dtype=np.int32),
            "member": np.arange(len(ensemble_seeds), dtype=np.int32),
            "ensemble_seed": ("member", np.asarray(ensemble_seeds, dtype=np.int32)),
            "lead_day": np.asarray(lead_days, dtype=np.int32),
            "longitude": np.asarray(lon),
            "latitude": np.asarray(lat),
        },
        attrs={
            "description": "Full-field Z500 LIME forecasts for baseline and signed LAF perturbations.",
            "seed_policy": "baseline and every perturbed sample use the same ordered ensemble_seed list",
        },
    )


def run_seeded_dummy_ensemble(x_init: np.ndarray, ensemble_seeds: list[int], args: argparse.Namespace) -> np.ndarray:
    del args
    out = []
    for seed in ensemble_seeds:
        torch.manual_seed(int(seed))
        noise = torch.randn_like(torch.as_tensor(x_init, dtype=torch.float32)).numpy()
        out.append(x_init + noise)
    return np.asarray(out, dtype=np.float32)
```

- [ ] **Step 4: Run tests**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_forecasts.py -q --no-cov
```

Expected: tests pass.

- [ ] **Step 5: Commit**

```bash
git add evaluation/lime/run_lime_z500_fullfield_forecasts.py tests/test_lime_z500_fullfield_forecasts.py
git commit -m "test: add Z500 full-field forecast dataset contract"
```

## Task 3: Real Forecast Runner With Model Loading And Single-GPU Execution

**Files:**
- Modify: `evaluation/lime/run_lime_z500_fullfield_forecasts.py`
- Test: `tests/test_lime_z500_fullfield_forecasts.py`

- [ ] **Step 1: Add failing tests for default CLI and model config**

Append:

```python
from pathlib import Path

from evaluation.lime.run_lime_z500_fullfield_forecasts import parse_args


def test_forecast_cli_defaults_match_requested_model_settings():
    args = parse_args([])
    assert args.training_run_dir == Path("data/models/flow_train_003")
    assert args.ckpt_path == Path("data/models/flow_train_003/best.ckpt")
    assert args.load_ema is True
    assert args.precision == "32-true"
    assert args.devices == "1"
```

- [ ] **Step 2: Run test and verify failure**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_forecasts.py::test_forecast_cli_defaults_match_requested_model_settings -q --no-cov
```

Expected: failure because `parse_args` is missing.

- [ ] **Step 3: Implement CLI defaults, model loading, and single-GPU forecast helpers**

Add the following functions to the forecast script:

```python
from pathlib import Path
from typing import Sequence

import lightning.fabric
import pandas as pd
from omegaconf import OmegaConf

from MyModel.forecast.checkpoint import load_forecast_model
from MyModel.forecast.training_config import resolve_forecast_config
from evaluation.lime.lime_z500_fullfield_common import (
    DEFAULT_ANALYSIS_PATH,
    DEFAULT_CKPT_PATH,
    DEFAULT_ENSEMBLE_SEEDS,
    DEFAULT_EVENTS_CSV,
    DEFAULT_FORECAST_OUTPUT,
    DEFAULT_PERTURBATIONS_PATH,
    DEFAULT_STATS_PATH,
    DEFAULT_TRAINING_RUN_DIR,
    LEAD_DAYS,
    parse_int_list,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Z500 full-field LIME forecasts.")
    p.add_argument("--training-run-dir", type=Path, default=Path("data/models/flow_train_003"))
    p.add_argument("--ckpt-path", type=Path, default=Path("data/models/flow_train_003/best.ckpt"))
    p.add_argument("--analysis-path", type=Path, default=DEFAULT_ANALYSIS_PATH)
    p.add_argument("--perturbations-path", type=Path, default=DEFAULT_PERTURBATIONS_PATH)
    p.add_argument("--events-csv", type=Path, default=DEFAULT_EVENTS_CSV)
    p.add_argument("--stats-path", type=Path, default=DEFAULT_STATS_PATH)
    p.add_argument("--output-path", type=Path, default=DEFAULT_FORECAST_OUTPUT)
    p.add_argument("--ensemble-seeds", default=",".join(str(v) for v in DEFAULT_ENSEMBLE_SEEDS))
    p.add_argument("--lead-days", default=",".join(str(v) for v in LEAD_DAYS))
    p.add_argument("--load-ema", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--accelerator", default="gpu")
    p.add_argument("--devices", default="1")
    p.add_argument("--precision", default="32-true")
    p.add_argument("--strategy", default="auto")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--event-ids", nargs="+", type=int, default=None)
    return p.parse_args(argv)


def load_flow_forecast_model(args: argparse.Namespace, device_id: int | None = None):
    cfg = OmegaConf.create({
        "training_run_dir": str(args.training_run_dir),
        "ckpt_path": str(args.ckpt_path),
        "load_ema": bool(args.load_ema),
        "compile": False,
        "n_in_steps": 1,
        "n_out_steps": 1,
    })
    cfg = resolve_forecast_config(cfg)
    devices = [int(device_id)] if device_id is not None and args.accelerator == "gpu" else 1
    fabric = lightning.fabric.Fabric(
        accelerator=args.accelerator,
        devices=devices,
        precision=args.precision,
        strategy=args.strategy,
    )
    return load_forecast_model(cfg, fabric)
```

Then port these helpers from the existing forecast script, renaming only when needed:

- `_load_events`
- `_open_analysis`
- `_extract_spatial_coords`
- `_find_z500_var_level`
- `_detect_needs_divide_g`
- `_load_analysis_ic`
- `_get_channel_params`
- `_apply_perturbation`

Implement `run_ensemble_z500` with one member at a time so each member seed is explicit:

```python
def run_ensemble_z500(model, ic, ensemble_seeds, lead_steps_1based, z500_var_idx, z500_level_idx):
    out = np.empty((len(ensemble_seeds), len(lead_steps_1based), ic.shape[-2], ic.shape[-1]), dtype=np.float32)
    max_step = max(lead_steps_1based)
    step_to_i = {int(step): i for i, step in enumerate(lead_steps_1based)}
    for member_i, seed in enumerate(ensemble_seeds):
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        model.set_state({"truth": ic[np.newaxis, np.newaxis].astype(np.float32)})
        for step in range(1, max_step + 1):
            result = model.advance(n=1)
            if step in step_to_i:
                lead_i = step_to_i[step]
                out[member_i, lead_i] = result["truth"][0, 0, z500_var_idx, z500_level_idx]
    return out
```

- [ ] **Step 4: Run unit tests**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_forecasts.py -q --no-cov
```

Expected: tests pass.

- [ ] **Step 5: Commit**

```bash
git add evaluation/lime/run_lime_z500_fullfield_forecasts.py tests/test_lime_z500_fullfield_forecasts.py
git commit -m "feat: add single-GPU Z500 full-field forecast runner"
```

## Task 4: Multi-GPU Forecast Task Partitioning

**Files:**
- Modify: `evaluation/lime/run_lime_z500_fullfield_forecasts.py`
- Test: `tests/test_lime_z500_fullfield_forecasts.py`

- [ ] **Step 1: Write failing task partition test**

Append:

```python
from evaluation.lime.run_lime_z500_fullfield_forecasts import build_forecast_task_table


def test_build_forecast_task_table_contains_baseline_and_signed_samples():
    tasks = build_forecast_task_table(event_indices=[0, 1], n_samples=4)
    assert tasks[0] == {"event_index": 0, "sample_index": -1}
    assert tasks[1] == {"event_index": 0, "sample_index": 0}
    assert tasks[4] == {"event_index": 0, "sample_index": 3}
    assert tasks[5] == {"event_index": 1, "sample_index": -1}
    assert len(tasks) == 10
```

- [ ] **Step 2: Run test and verify failure**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_forecasts.py::test_build_forecast_task_table_contains_baseline_and_signed_samples -q --no-cov
```

Expected: function missing.

- [ ] **Step 3: Implement task table and process dispatch**

Add:

```python
def build_forecast_task_table(event_indices: list[int], n_samples: int) -> list[dict[str, int]]:
    tasks = []
    for event_index in event_indices:
        tasks.append({"event_index": int(event_index), "sample_index": -1})
        for sample_index in range(n_samples):
            tasks.append({"event_index": int(event_index), "sample_index": int(sample_index)})
    return tasks
```

Implement `run_multi_gpu_forecasts(args)` using `multiprocessing.get_context("spawn")`. Each worker:

- receives a device ID and task list;
- loads model using `load_flow_forecast_model(args, device_id=device_id)`;
- computes assigned baseline and perturbed Z500 member arrays;
- returns `(event_index, sample_index, array)` to parent.

The parent assembles arrays into the same zarr variables as the single-GPU path. Do not let workers write the same zarr path concurrently.

- [ ] **Step 4: Run tests**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_forecasts.py -q --no-cov
```

Expected: tests pass.

- [ ] **Step 5: Commit**

```bash
git add evaluation/lime/run_lime_z500_fullfield_forecasts.py tests/test_lime_z500_fullfield_forecasts.py
git commit -m "feat: add task-parallel Z500 LIME forecasts"
```

## Task 5: Fit Feature Construction, Distances, And Weights

**Files:**
- Create: `evaluation/lime/run_lime_z500_fullfield_fit.py`
- Test: `tests/test_lime_z500_fullfield_fit.py`

- [ ] **Step 1: Write failing tests for predictor fields and weights**

```python
import numpy as np

from evaluation.lime.run_lime_z500_fullfield_fit import (
    compute_lime_weights,
    compute_perturbation_distance,
    group_standardized_initial_state,
)


def test_group_standardized_initial_state_sums_levels_for_level_variables():
    x = np.zeros((10, 3, 2, 2), dtype=np.float64)
    x[0] = 1.0
    x[1] = 2.0
    x[6, 0] = 5.0
    grouped = group_standardized_initial_state(
        x,
        level_var_indices=(0, 1),
        surface_var_indices=(6,),
        variable_names=("Z", "U", "U10m"),
    )

    assert grouped.shape == (3, 2, 2)
    np.testing.assert_allclose(grouped[0], 3.0)
    np.testing.assert_allclose(grouped[1], 6.0)
    np.testing.assert_allclose(grouped[2], 5.0)


def test_distance_uses_delta_norm_and_signs_have_same_weight():
    delta = np.ones((2, 3, 2, 2), dtype=np.float64)
    d_pos = compute_perturbation_distance(delta)
    d_neg = compute_perturbation_distance(-delta)
    assert d_pos == d_neg

    weights = compute_lime_weights(np.asarray([d_pos, d_neg]), kernel_width=None)
    np.testing.assert_allclose(weights, [0.5, 0.5])
```

- [ ] **Step 2: Run tests and verify failure**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_fit.py -q --no-cov
```

Expected: import failure because fit script does not exist.

- [ ] **Step 3: Implement feature and weight helpers**

Add `evaluation/lime/run_lime_z500_fullfield_fit.py`:

```python
#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np


def compute_perturbation_distance(delta_norm: np.ndarray) -> float:
    arr = np.asarray(delta_norm, dtype=np.float64)
    return float(np.sqrt(np.mean(arr * arr)))


def compute_lime_weights(distances: np.ndarray, kernel_width: float | None = None) -> np.ndarray:
    d = np.asarray(distances, dtype=np.float64)
    if kernel_width is None:
        positive = d[d > 0.0]
        kernel_width = float(np.median(positive)) if positive.size else 1.0
    if kernel_width <= 0.0:
        raise ValueError("kernel_width must be positive")
    log_w = -(d * d) / (kernel_width * kernel_width)
    log_w -= np.nanmax(log_w)
    w = np.exp(log_w)
    return w / np.sum(w)


def group_standardized_initial_state(
    x_std: np.ndarray,
    level_var_indices: Sequence[int],
    surface_var_indices: Sequence[int],
    variable_names: Sequence[str],
) -> np.ndarray:
    del variable_names
    x = np.asarray(x_std, dtype=np.float64)
    pieces = []
    for var_idx in level_var_indices:
        pieces.append(x[int(var_idx)].sum(axis=0))
    for var_idx in surface_var_indices:
        pieces.append(x[int(var_idx), 0])
    return np.asarray(pieces, dtype=np.float64)
```

- [ ] **Step 4: Run tests**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_fit.py -q --no-cov
```

Expected: tests pass.

- [ ] **Step 5: Commit**

```bash
git add evaluation/lime/run_lime_z500_fullfield_fit.py tests/test_lime_z500_fullfield_fit.py
git commit -m "test: add Z500 full-field LIME fit features"
```

## Task 6: Weighted Ridge Solver With Spatial Intercept

**Files:**
- Modify: `evaluation/lime/run_lime_z500_fullfield_fit.py`
- Test: `tests/test_lime_z500_fullfield_fit.py`

- [ ] **Step 1: Write failing synthetic Ridge test**

Append:

```python
from evaluation.lime.run_lime_z500_fullfield_fit import fit_weighted_ridge_fullfield


def test_fit_weighted_ridge_fullfield_recovers_scalar_beta_and_spatial_intercept():
    rng = np.random.default_rng(123)
    n_samples, n_var, n_lon, n_lat = 20, 3, 4, 5
    x_group = rng.normal(size=(n_samples, n_var, n_lon, n_lat))
    beta_true = np.array([0.5, -1.25, 2.0])
    intercept_true = rng.normal(size=(n_lon, n_lat))
    y = intercept_true[None] + np.einsum("svxy,v->sxy", x_group, beta_true)
    weights = np.ones(n_samples) / n_samples

    beta, intercept, metrics = fit_weighted_ridge_fullfield(
        x_group=x_group,
        y_field=y,
        weights=weights,
        ridge_lambda=1e-8,
    )

    np.testing.assert_allclose(beta, beta_true, atol=1e-5)
    np.testing.assert_allclose(intercept, intercept_true, atol=1e-5)
    assert metrics["r2"] > 0.999999
    assert metrics["weighted_mse"] < 1e-10
```

- [ ] **Step 2: Run test and verify failure**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_fit.py::test_fit_weighted_ridge_fullfield_recovers_scalar_beta_and_spatial_intercept -q --no-cov
```

Expected: function missing.

- [ ] **Step 3: Implement closed-form weighted Ridge**

Add:

```python
def fit_weighted_ridge_fullfield(
    x_group: np.ndarray,
    y_field: np.ndarray,
    weights: np.ndarray,
    ridge_lambda: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    x = np.asarray(x_group, dtype=np.float64)
    y = np.asarray(y_field, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if x.ndim != 4 or y.ndim != 3:
        raise ValueError("x_group must be (sample, variable, lon, lat); y_field must be (sample, lon, lat)")
    if x.shape[0] != y.shape[0] or x.shape[-2:] != y.shape[-2:]:
        raise ValueError("x_group and y_field dimensions are incompatible")
    w = w / np.sum(w)

    x_mean = np.sum(x * w[:, None, None, None], axis=0)
    y_mean = np.sum(y * w[:, None, None], axis=0)
    xc = x - x_mean[None]
    yc = y - y_mean[None]

    n_var = x.shape[1]
    gram = np.zeros((n_var, n_var), dtype=np.float64)
    rhs = np.zeros(n_var, dtype=np.float64)
    for sample_i in range(x.shape[0]):
        xs = xc[sample_i].reshape(n_var, -1)
        ys = yc[sample_i].reshape(-1)
        gram += w[sample_i] * (xs @ xs.T) / ys.size
        rhs += w[sample_i] * (xs @ ys) / ys.size
    beta = np.linalg.solve(gram + ridge_lambda * np.eye(n_var), rhs)
    intercept = y_mean - np.einsum("vxy,v->xy", x_mean, beta)
    pred = intercept[None] + np.einsum("svxy,v->sxy", x, beta)
    err = y - pred
    weighted_mse = float(np.sum(w[:, None, None] * err * err) / np.prod(y.shape[-2:]))
    y_center = y - np.sum(y * w[:, None, None], axis=0, keepdims=True)
    denom = float(np.sum(w[:, None, None] * y_center * y_center) / np.prod(y.shape[-2:]))
    r2 = 1.0 - weighted_mse / denom if denom > 0.0 else np.nan
    return beta.astype(np.float64), intercept.astype(np.float64), {
        "weighted_mse": weighted_mse,
        "r2": float(r2),
    }
```

- [ ] **Step 4: Run tests**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_fit.py -q --no-cov
```

Expected: tests pass.

- [ ] **Step 5: Commit**

```bash
git add evaluation/lime/run_lime_z500_fullfield_fit.py tests/test_lime_z500_fullfield_fit.py
git commit -m "feat: add weighted Ridge full-field LIME solver"
```

## Task 7: Fit Script IO And Output Dataset

**Files:**
- Modify: `evaluation/lime/run_lime_z500_fullfield_fit.py`
- Test: `tests/test_lime_z500_fullfield_fit.py`

- [ ] **Step 1: Write failing output dataset test**

Append:

```python
from evaluation.lime.run_lime_z500_fullfield_fit import build_fit_output_dataset


def test_build_fit_output_dataset_contract():
    beta = np.zeros((2, 4, 10), dtype=np.float32)
    intercept = np.zeros((2, 4, 5, 6), dtype=np.float32)
    metric = np.ones((2, 4), dtype=np.float32)
    distance = np.ones((2, 80), dtype=np.float32)
    weight = np.ones((2, 80), dtype=np.float32) / 80.0
    sample_lag = np.ones((2, 80), dtype=np.int32)
    sample_sign = np.ones((2, 80), dtype=np.int8)

    ds = build_fit_output_dataset(
        beta=beta,
        intercept=intercept,
        ridge_lambda=metric,
        weighted_mse=metric,
        r2=metric,
        lime_distance=distance,
        lime_weight=weight,
        sample_lag=sample_lag,
        sample_sign=sample_sign,
        event_ids=np.array([1, 2], dtype=np.int32),
        start_dates=["2020-01-01", "2020-02-01"],
        lead_days=[1, 3, 5, 7],
        variable_names=["Z", "U", "V", "T", "Q", "W", "U10m", "V10m", "T2m", "MSLP"],
        lon=np.arange(5),
        lat=np.arange(6),
    )

    assert ds["beta"].dims == ("event", "lead_day", "variable")
    assert ds["intercept"].dims == ("event", "lead_day", "longitude", "latitude")
    assert ds["lime_weight"].dims == ("event", "sample")
```

- [ ] **Step 2: Run test and verify failure**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_fit.py::test_build_fit_output_dataset_contract -q --no-cov
```

Expected: function missing.

- [ ] **Step 3: Implement output dataset and main fit flow**

Add `build_fit_output_dataset` with exactly the dimensions in the test. Then implement `parse_args` and `main`:

- defaults:
  - `--forecast-path data/lime_analysis/lime_z500_fullfield_forecasts.zarr`
  - `--perturbations-path data/laf_perturbations/ural_blocking_events_2020_det_forecast_001_laf_lime.zarr`
  - `--analysis-path /net/libre/camelot/chaopeng.ji/data/more_level_val_data/wb2_test_same_arch_64_32.zarr`
  - `--stats-path /net/libre/camelot/chaopeng.ji/data/more_level_val_data/mean_std_all_timefirst_spatial_avg.pt`
  - `--output-path data/lime_analysis/lime_z500_fullfield_beta.zarr`
  - `--ridge-lambda 1.0e-4`
- read forecast zarr;
- read analysis `x0` for each event;
- read perturbations;
- reconstruct `x_i = x0 +/- delta_i` in physical space;
- standardize `x_i` by `in_mean/in_std`;
- build grouped predictors by level sums;
- standardize `z500_pert_mean` by Z500 channel stats;
- call `fit_weighted_ridge_fullfield`;
- save zarr with overwrite handling.

- [ ] **Step 4: Run fit tests**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_fit.py -q --no-cov
```

Expected: tests pass.

- [ ] **Step 5: Commit**

```bash
git add evaluation/lime/run_lime_z500_fullfield_fit.py tests/test_lime_z500_fullfield_fit.py
git commit -m "feat: add Z500 full-field LIME fit output"
```

## Task 8: Visualization Script

**Files:**
- Create: `evaluation/lime/run_lime_z500_fullfield_viz.py`
- Test: `tests/test_lime_z500_fullfield_viz.py`

- [ ] **Step 1: Write failing visualization smoke test**

```python
from pathlib import Path

import numpy as np
import xarray as xr

from evaluation.lime.run_lime_z500_fullfield_viz import main


def test_viz_writes_required_pngs(tmp_path):
    beta_path = tmp_path / "beta.zarr"
    fig_dir = tmp_path / "figs"
    ds = xr.Dataset(
        {
            "beta": (("event", "lead_day", "variable"), np.random.randn(1, 2, 3).astype("float32")),
            "intercept": (("event", "lead_day", "longitude", "latitude"), np.random.randn(1, 2, 4, 5).astype("float32")),
            "weighted_mse": (("event", "lead_day"), np.ones((1, 2), dtype="float32")),
            "r2": (("event", "lead_day"), np.ones((1, 2), dtype="float32")),
        },
        coords={
            "event": [0],
            "event_id": ("event", [7]),
            "lead_day": [1, 3],
            "variable": [0, 1, 2],
            "variable_name": ("variable", ["Z", "U", "V"]),
            "longitude": np.arange(4),
            "latitude": np.arange(5),
        },
    )
    ds.to_zarr(beta_path, mode="w", consolidated=True)

    rc = main(["--beta-path", str(beta_path), "--output-dir", str(fig_dir), "--event-ids", "7"])

    assert rc == 0
    assert any(path.name.startswith("z500_fullfield_beta_bar_event07") for path in fig_dir.glob("*.png"))
    assert (fig_dir / "z500_fullfield_fit_quality.png").exists()
```

- [ ] **Step 2: Run test and verify failure**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_viz.py -q --no-cov
```

Expected: import failure because viz script does not exist.

- [ ] **Step 3: Implement visualization script**

Implement:

- `parse_args`
- `_decode_strings`
- `_plot_beta_bar`
- `_plot_beta_heatmap`
- `_plot_fit_quality`
- `_plot_intercept`
- optional `_plot_forecast_spread`
- `main`

Use `matplotlib.use("Agg")` before importing `pyplot`. Use xarray `open_zarr(...).load()` and close datasets after plotting.

- [ ] **Step 4: Run viz test**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_viz.py -q --no-cov
```

Expected: tests pass.

- [ ] **Step 5: Commit**

```bash
git add evaluation/lime/run_lime_z500_fullfield_viz.py tests/test_lime_z500_fullfield_viz.py
git commit -m "feat: add Z500 full-field LIME visualization"
```

## Task 9: Integration Verification And User Commands

**Files:**
- Modify only if tests expose issues.

- [ ] **Step 1: Run targeted tests**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_lime_z500_fullfield_common.py \
  tests/test_lime_z500_fullfield_forecasts.py \
  tests/test_lime_z500_fullfield_fit.py \
  tests/test_lime_z500_fullfield_viz.py \
  -q --no-cov
```

Expected: all tests pass.

- [ ] **Step 2: Compile new scripts without writing `__pycache__` into read-only directories**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python - <<'PY'
import py_compile
files = [
    "evaluation/lime/lime_z500_fullfield_common.py",
    "evaluation/lime/run_lime_z500_fullfield_forecasts.py",
    "evaluation/lime/run_lime_z500_fullfield_fit.py",
    "evaluation/lime/run_lime_z500_fullfield_viz.py",
]
for i, path in enumerate(files):
    py_compile.compile(path, cfile=f"/tmp/lime_z500_fullfield_{i}.pyc", doraise=True)
print("compiled", len(files), "files")
PY
```

Expected: `compiled 4 files`.

- [ ] **Step 3: Run CLI help smoke tests**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python evaluation/lime/run_lime_z500_fullfield_forecasts.py --help
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python evaluation/lime/run_lime_z500_fullfield_fit.py --help
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python evaluation/lime/run_lime_z500_fullfield_viz.py --help
```

Expected: each prints usage and exits 0.

- [ ] **Step 4: Provide final run commands**

Forecast:

```bash
SESSION_NAME=lime_z500_fullfield_forecasts \
LIME_SCRIPT=evaluation/lime/run_lime_z500_fullfield_forecasts.py \
bash evaluation/lime/run_lime_forecasts_tmux.sh \
  --training-run-dir data/models/flow_train_003 \
  --ckpt-path data/models/flow_train_003/best.ckpt \
  --load-ema \
  --precision 32-true \
  --devices 1 \
  --overwrite
```

Multi-GPU forecast:

```bash
SESSION_NAME=lime_z500_fullfield_forecasts_4gpu \
LIME_SCRIPT=evaluation/lime/run_lime_z500_fullfield_forecasts.py \
bash evaluation/lime/run_lime_forecasts_tmux.sh \
  --devices 0,1,2,3 \
  --overwrite
```

Fit:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  evaluation/lime/run_lime_z500_fullfield_fit.py \
  --forecast-path data/lime_analysis/lime_z500_fullfield_forecasts.zarr \
  --output-path data/lime_analysis/lime_z500_fullfield_beta.zarr \
  --overwrite
```

Visualization:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  evaluation/lime/run_lime_z500_fullfield_viz.py \
  --beta-path data/lime_analysis/lime_z500_fullfield_beta.zarr \
  --forecast-path data/lime_analysis/lime_z500_fullfield_forecasts.zarr \
  --output-dir evaluation/lime/figures_z500_fullfield_lime
```

- [ ] **Step 5: Commit final fixes if any**

If integration reveals changes:

```bash
git add evaluation/lime tests
git commit -m "fix: finalize Z500 full-field LIME workflow"
```
