# All-2020 BINX SHAP Compute Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a restartable, multi-GPU-shardable runner that computes grouped SHAP values for ensemble-mean BINX at every six-hour initialization in 2020 and saves one validated NetCDF per initialization.

**Architecture:** Reuse model forecast, coalition, climatology, BINX, and Shapley helpers from `run_group_shap_flow_ensemble_binx.py`. Keep year selection, feature-value calculation, shard schema/validation, and multi-time orchestration in a new runner. Load expensive resources once per process and atomically persist each completed initialization.

**Tech Stack:** Python, NumPy, pandas, xarray, PyTorch/Hydra forecast stack, pytest

---

## File Structure

- Create `evaluation/lime/run_group_shap_flow_ensemble_binx_all_2020.py`: pure time/feature/shard helpers and the all-year forecast CLI.
- Create `tests/test_run_group_shap_flow_ensemble_binx_all_2020.py`: focused unit and fake-forecast orchestration tests.
- Reuse `evaluation/lime/run_group_shap_flow_ensemble_binx.py` unchanged.

### Task 1: Year selection and worker index partitioning

**Files:**
- Create: `evaluation/lime/run_group_shap_flow_ensemble_binx_all_2020.py`
- Create: `tests/test_run_group_shap_flow_ensemble_binx_all_2020.py`

- [ ] **Step 1: Write failing tests for six-hour year selection**

```python
import numpy as np
import pandas as pd
import pytest

from evaluation.lime.run_group_shap_flow_ensemble_binx_all_2020 import (
    select_worker_initial_times,
    select_year_initial_times,
)


def test_select_year_initial_times_returns_all_leap_year_six_hour_times():
    source = pd.date_range(
        "2019-12-31T18:00:00",
        "2021-01-01T00:00:00",
        freq="6h",
    )

    selected = select_year_initial_times(source, year=2020)

    assert len(selected) == 1464
    assert selected[0] == pd.Timestamp("2020-01-01T00:00:00")
    assert selected[-1] == pd.Timestamp("2020-12-31T18:00:00")


def test_select_year_initial_times_rejects_missing_six_hour_time():
    source = pd.date_range("2020-01-01", periods=8, freq="6h").delete(3)

    with pytest.raises(ValueError, match="regular 6-hour cadence"):
        select_year_initial_times(source, year=2020, require_complete=False)


def test_select_worker_initial_times_applies_exclusive_end_and_stride():
    times = pd.date_range("2020-01-01", periods=10, freq="6h")

    selected = select_worker_initial_times(
        times,
        start_index=1,
        end_index=9,
        stride=3,
    )

    assert selected.equals(times[[1, 4, 7]])
```

- [ ] **Step 2: Run the focused tests and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' \
  tests/test_run_group_shap_flow_ensemble_binx_all_2020.py \
  -k 'select_year or select_worker' -v
```

Expected: collection fails because the new module does not exist.

- [ ] **Step 3: Implement the time-selection helpers**

```python
def select_year_initial_times(
        values,
        *,
        year: int,
        require_complete: bool = True,
) -> pd.DatetimeIndex:
    times = pd.DatetimeIndex(values)
    if times.has_duplicates:
        raise ValueError("Analysis time coordinate contains duplicates.")
    times = times.sort_values()
    start = pd.Timestamp(year=int(year), month=1, day=1)
    end = pd.Timestamp(year=int(year) + 1, month=1, day=1)
    selected = times[(times >= start) & (times < end)]
    if selected.empty:
        raise ValueError(f"No initialization times found for year={year}.")
    expected = pd.date_range(start, end, freq="6h", inclusive="left")
    if len(selected) > 1 and not np.all(np.diff(selected.asi8) == pd.Timedelta(hours=6).value):
        raise ValueError("Selected times do not have a regular 6-hour cadence.")
    if require_complete and not selected.equals(expected):
        missing = expected.difference(selected)
        raise ValueError(
            f"year={year} is incomplete: expected {len(expected)} times, "
            f"got {len(selected)}; missing {len(missing)}."
        )
    return selected


def select_worker_initial_times(
        times: pd.DatetimeIndex,
        *,
        start_index: int,
        end_index: int | None,
        stride: int,
) -> pd.DatetimeIndex:
    if start_index < 0:
        raise ValueError("start_index must be nonnegative.")
    if stride <= 0:
        raise ValueError("stride must be positive.")
    stop = len(times) if end_index is None else int(end_index)
    if stop < start_index or stop > len(times):
        raise ValueError("end_index is outside the selected year.")
    return times[np.arange(start_index, stop, stride, dtype=np.int64)]
```

- [ ] **Step 4: Run the focused tests and verify GREEN**

Run the Step 2 command. Expected: 3 passed.

- [ ] **Step 5: Commit the time-selection unit**

```bash
git add evaluation/lime/run_group_shap_flow_ensemble_binx_all_2020.py \
  tests/test_run_group_shap_flow_ensemble_binx_all_2020.py
git commit -m "feat: select all-year SHAP initializations"
```

### Task 2: Dimensionless latitude-weighted feature values

**Files:**
- Modify: `evaluation/lime/run_group_shap_flow_ensemble_binx_all_2020.py`
- Modify: `tests/test_run_group_shap_flow_ensemble_binx_all_2020.py`

- [ ] **Step 1: Write failing numerical tests**

```python
from evaluation.lime.run_group_shap_flow_ensemble_binx_all_2020 import (
    compute_group_feature_values,
)


def test_compute_group_feature_values_uses_channel_scale_latitude_weights():
    x_bg = np.zeros((3, 2, 2), dtype=np.float64)
    x0 = np.array(
        [
            [[2.0, 4.0], [2.0, 4.0]],
            [[6.0, 12.0], [6.0, 12.0]],
            [[5.0, 5.0], [5.0, 5.0]],
        ]
    )
    result = compute_group_feature_values(
        x0,
        x_bg,
        in_std=np.array([2.0, 3.0, 5.0]),
        lat_weights=np.array([1.0, 3.0]),
        group_indices={"upper": np.array([0, 1]), "surface": np.array([2])},
        epsilon=0.0,
    )

    # Standardized upper channels are [1, 2] and [2, 4] by latitude.
    expected_upper = np.sqrt(((1.0 + 3.0 * 4.0) / 4.0 + (4.0 + 3.0 * 16.0) / 4.0) / 2.0)
    np.testing.assert_allclose(result, [expected_upper, 1.0])


def test_compute_group_feature_values_rejects_zero_channel_scale():
    with pytest.raises(ValueError, match="positive finite"):
        compute_group_feature_values(
            np.ones((1, 1, 1)),
            np.zeros((1, 1, 1)),
            in_std=np.array([0.0]),
            lat_weights=np.array([1.0]),
            group_indices={"Z": np.array([0])},
        )
```

- [ ] **Step 2: Run the two tests and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' \
  tests/test_run_group_shap_flow_ensemble_binx_all_2020.py \
  -k 'feature_values' -v
```

Expected: import fails because `compute_group_feature_values` is missing.

- [ ] **Step 3: Implement the feature-value function**

```python
def compute_group_feature_values(
        x0: np.ndarray,
        x_bg: np.ndarray,
        *,
        in_std: np.ndarray,
        lat_weights: np.ndarray,
        group_indices: Mapping[str, np.ndarray],
        epsilon: float = 1.0e-8,
) -> np.ndarray:
    real = np.asarray(x0, dtype=np.float64)
    background = np.asarray(x_bg, dtype=np.float64)
    scale = np.asarray(in_std, dtype=np.float64).reshape(-1)
    weights = np.asarray(lat_weights, dtype=np.float64).reshape(-1)
    if real.shape != background.shape or real.ndim != 3:
        raise ValueError("x0 and x_bg must share shape (channel, longitude, latitude).")
    if scale.shape != (real.shape[0],):
        raise ValueError("in_std must contain one value per channel.")
    if weights.shape != (real.shape[2],):
        raise ValueError("lat_weights must match the latitude axis.")
    if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("in_std values must be positive finite values.")
    if np.any(~np.isfinite(weights)) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("lat_weights must be nonnegative finite values with positive sum.")
    anomaly = (real - background) / (scale[:, None, None] + float(epsilon))
    if not np.all(np.isfinite(anomaly)):
        raise ValueError("Standardized initial-minus-climatology anomaly is non-finite.")
    spatial_mse = np.sum(anomaly**2 * weights[None, None, :], axis=(1, 2))
    spatial_mse /= real.shape[1] * weights.sum()
    result = np.asarray(
        [np.sqrt(spatial_mse[np.asarray(indices, dtype=np.int64)].mean())
         for indices in group_indices.values()],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(result)):
        raise ValueError("Feature values are non-finite.")
    return result
```

- [ ] **Step 4: Run the focused tests and verify GREEN**

Run the Step 2 command. Expected: 2 passed.

- [ ] **Step 5: Commit feature-value calculation**

```bash
git add evaluation/lime/run_group_shap_flow_ensemble_binx_all_2020.py \
  tests/test_run_group_shap_flow_ensemble_binx_all_2020.py
git commit -m "feat: compute dimensionless SHAP feature values"
```

### Task 3: Per-initialization dataset and resumable atomic shards

**Files:**
- Modify: `evaluation/lime/run_group_shap_flow_ensemble_binx_all_2020.py`
- Modify: `tests/test_run_group_shap_flow_ensemble_binx_all_2020.py`

- [ ] **Step 1: Write failing schema, path, and resume tests**

Create synthetic two-group/two-lead arrays and assert:

```python
from evaluation.lime.run_group_shap_flow_ensemble_binx_all_2020 import (
    build_time_shard_dataset,
    shard_path,
    validate_time_shard,
    write_time_shard_atomic,
)


def test_shard_path_encodes_initialization_timestamp(tmp_path):
    assert shard_path(tmp_path, 2020, pd.Timestamp("2020-02-03T06:00")) == (
        tmp_path / "2020" / "shap_20200203T0600.nc"
    )


def test_time_shard_round_trip_is_resume_valid(tmp_path, synthetic_shard_dataset):
    path = tmp_path / "2020" / "shap_20200101T0000.nc"
    write_time_shard_atomic(synthetic_shard_dataset, path, overwrite=False)
    validate_time_shard(
        path,
        init_time=pd.Timestamp("2020-01-01"),
        group_names=["Z", "T"],
        lead_days=[1, 3],
        ensemble_seeds=[1001, 1002],
        shap_method="permutation_grouped_shapley",
        shap_permutations=2,
        shap_random_seed=0,
    )
    assert path.is_file()
    assert not path.with_suffix(".nc.tmp").exists()
```

Also mutate one expected seed and remove `feature_value` in separate tests;
both must raise `ValueError`/`KeyError` rather than return resume-valid.

- [ ] **Step 2: Run shard tests and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' \
  tests/test_run_group_shap_flow_ensemble_binx_all_2020.py \
  -k 'shard' -v
```

Expected: imports fail because the shard helpers are missing.

- [ ] **Step 3: Implement the shard schema**

Build on the existing `build_output_dataset()` result, then add:

```python
def build_time_shard_dataset(
        *,
        init_time: pd.Timestamp,
        coalition_mask: np.ndarray,
        binx_member: np.ndarray,
        binx_mean: np.ndarray,
        binx_std: np.ndarray,
        shap_value: np.ndarray,
        binx_background: np.ndarray,
        binx_original: np.ndarray,
        additivity_error: np.ndarray,
        feature_value: np.ndarray,
        group_names: list[str],
        lead_days: list[int],
        lead_steps: list[int],
        ensemble_seeds: list[int],
        shap_method: str,
        shap_permutations: int | None,
        shap_random_seed: int | None,
) -> xr.Dataset:
    ds = build_output_dataset(
        coalition_mask=coalition_mask,
        binx_member=binx_member,
        binx_mean=binx_mean,
        binx_std=binx_std,
        shap_value=shap_value,
        binx_background=binx_background,
        binx_original=binx_original,
        additivity_error=additivity_error,
        group_names=group_names,
        lead_days=lead_days,
        ensemble_seeds=ensemble_seeds,
        init_time=pd.Timestamp(init_time).isoformat(),
        lead_steps=lead_steps,
        shap_method=shap_method,
        shap_permutations=shap_permutations,
        shap_random_seed=shap_random_seed,
    )
    ds["feature_value"] = (
        ("group",),
        np.asarray(feature_value, dtype=np.float32),
        {
            "long_name": "Global latitude-weighted RMS standardized initial-climatology distance",
            "normalization": "(x0-x_climatology)/(in_std+1e-8)",
        },
    )
    ds = ds.assign_coords(init_time=np.datetime64(pd.Timestamp(init_time)))
    return ds
```

Implement `shard_path()` with `strftime('%Y%m%dT%H%M')`. Implement
`validate_time_shard()` by opening with `xr.open_dataset`, checking required
variables, exact group/lead/seed coordinates and SHAP attrs, then loading and
checking finiteness of `shap_value`, `feature_value`, `binx_member`, and
`additivity_error`. Implement atomic writing as:

```python
def write_time_shard_atomic(ds: xr.Dataset, path: Path, *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    if tmp_path.exists():
        tmp_path.unlink()
    try:
        _dataset_with_netcdf_safe_attrs(ds).to_netcdf(tmp_path)
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
```

- [ ] **Step 4: Run shard tests and verify GREEN**

Run the Step 2 command. Expected: shard tests pass.

- [ ] **Step 5: Commit the shard contract**

```bash
git add evaluation/lime/run_group_shap_flow_ensemble_binx_all_2020.py \
  tests/test_run_group_shap_flow_ensemble_binx_all_2020.py
git commit -m "feat: add resumable BINX SHAP shards"
```

### Task 4: One-initialization forecast and SHAP computation

**Files:**
- Modify: `evaluation/lime/run_group_shap_flow_ensemble_binx_all_2020.py`
- Modify: `tests/test_run_group_shap_flow_ensemble_binx_all_2020.py`

- [ ] **Step 1: Write a failing deterministic orchestration test**

Test `compute_one_initialization(...)` with two groups, two seeds, two leads,
and injected functions. The fake forecast returns a shape
`(member, lead, channel, longitude, latitude)` array whose Z500 is an additive
function of the coalition. The fake BINX function returns those known member
values. Assert exact feature values, `binx_member`, ensemble means, recovered
SHAP coefficients, and zero additivity error.

```python
result = compute_one_initialization(
    init_time=pd.Timestamp("2020-01-01"),
    x0=x0,
    x_bg=x_bg,
    template_truth=template,
    group_indices=groups,
    in_std=np.ones(2),
    lat_weights=np.ones(2),
    model=object(),
    coalitions=coalitions,
    permutations=permutations,
    lead_days=[1, 3],
    lead_steps=[4, 12],
    ensemble_seeds=[1001, 1002],
    zr_per_lead=[np.zeros((2, 2)), np.zeros((2, 2))],
    binx_cache={},
    args=args,
    forecast_fn=fake_forecast,
    member_binx_fn=fake_member_binx,
)
np.testing.assert_allclose(result["additivity_error"], 0.0)
```

- [ ] **Step 2: Run the orchestration test and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' \
  tests/test_run_group_shap_flow_ensemble_binx_all_2020.py \
  -k 'compute_one_initialization' -v
```

Expected: import fails because `compute_one_initialization` is missing.

- [ ] **Step 3: Implement `compute_one_initialization`**

The function must:

```python
feature_value = compute_group_feature_values(
    x0,
    x_bg,
    in_std=in_std,
    lat_weights=lat_weights,
    group_indices=group_indices,
)
binx_member = np.full(
    (len(coalitions), len(ensemble_seeds), len(lead_days)),
    np.nan,
    dtype=np.float64,
)
for coalition_i, coalition in enumerate(coalitions):
    x_s = construct_coalition_input(x0, x_bg, coalition, group_indices)
    forecast_states = forecast_fn(
        model, x_s, lead_steps, ensemble_seeds, args
    )
    forecast_states = _validate_forecast_states(
        forecast_states,
        ensemble_size=len(ensemble_seeds),
        n_leads=len(lead_days),
        n_channels=x0.shape[0],
    )
    z500 = forecast_states[:, :, int(args.z500_channel_index)]
    for lead_i in range(len(lead_days)):
        binx_member[coalition_i, :, lead_i] = member_binx_fn(
            z500_raw=z500[:, lead_i],
            zr_step=zr_per_lead[lead_i],
            cache=binx_cache,
            divide_g=not bool(args.z500_already_gpm),
            lon_before_lat=bool(args.forecast_lon_before_lat),
        )
binx_mean = np.mean(binx_member, axis=1)
binx_std = np.std(binx_member, axis=1)
if permutations is None:
    shap_value, background, original, add_err = exact_group_shapley(
        coalitions, binx_mean
    )
else:
    shap_value, background, original, add_err = permutation_group_shapley(
        coalitions, binx_mean, permutations
    )
```

Return a dictionary containing every array needed by
`build_time_shard_dataset`. Reject non-finite member BINX and SHAP outputs.

- [ ] **Step 4: Run the orchestration test and verify GREEN**

Run the Step 2 command. Expected: test passes.

- [ ] **Step 5: Commit the per-time computation**

```bash
git add evaluation/lime/run_group_shap_flow_ensemble_binx_all_2020.py \
  tests/test_run_group_shap_flow_ensemble_binx_all_2020.py
git commit -m "feat: compute one-time ensemble BINX SHAP"
```

### Task 5: All-year CLI, shared-resource loading, and resume loop

**Files:**
- Modify: `evaluation/lime/run_group_shap_flow_ensemble_binx_all_2020.py`
- Modify: `tests/test_run_group_shap_flow_ensemble_binx_all_2020.py`

- [ ] **Step 1: Write failing CLI-default and resume-loop tests**

Assert parser defaults:

```python
args = _parse_args([])
assert args.year == 2020
assert args.lead_days == "1,3,5,7"
assert args.ensemble_size == 10
assert args.ensemble_seeds == "1001,1002,1003,1004,1005,1006,1007,1008,1009,1010"
assert args.shap_method == "permutation"
assert args.shap_permutations == 50
assert args.shap_random_seed == 0
assert args.start_index == 0
assert args.end_index is None
assert args.stride == 1
```

Test a factored `should_skip_shard(...)`: a valid existing file with `resume`
returns true, missing file returns false, existing file without resume or
overwrite raises `FileExistsError`, and incompatible existing file propagates
the validation error.

- [ ] **Step 2: Run CLI/resume tests and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' \
  tests/test_run_group_shap_flow_ensemble_binx_all_2020.py \
  -k 'parse_args or should_skip' -v
```

Expected: failures because the CLI and resume dispatcher are incomplete.

- [ ] **Step 3: Implement CLI and main loop**

Copy the forecast/Hydra options from the reference parser and add the approved
year/sharding/output options. In `main()`:

```python
lead_days = parse_int_list(args.lead_days)
ensemble_seeds = parse_int_list(args.ensemble_seeds)
if len(ensemble_seeds) != args.ensemble_size:
    raise ValueError("--ensemble-size does not match --ensemble-seeds.")

analysis_ds = open_zarr(args.analysis_path)
clim_ds = open_zarr(args.clim_path)
try:
    analysis_da = _standardize_lon_lat(analysis_ds[args.state_var])
    clim_da = _standardize_lon_lat(clim_ds[args.clim_key])
    stats, channel_config = _load_stats_and_config(args)
    channel_index = build_channel_index(analysis_da, stats, channel_config)
    group_indices = build_group_indices_from_channel_names(channel_index.names)
    all_times = select_year_initial_times(analysis_da.time.values, year=args.year)
    worker_times = select_worker_initial_times(
        all_times,
        start_index=args.start_index,
        end_index=args.end_index,
        stride=args.stride,
    )
    if args.shap_method == "exact":
        coalitions = enumerate_coalitions(len(group_indices))
        permutations = None
        shap_method = "exact_grouped_shapley"
    else:
        coalitions, permutations = sample_permutation_coalitions(
            n_groups=len(group_indices),
            n_permutations=args.shap_permutations,
            seed=args.shap_random_seed,
        )
        shap_method = "permutation_grouped_shapley"
    model = load_model(args.checkpoint_path, args.device, args=args)
    zh, lat_values, lon_values = load_blocking_mode(args.blocking_mode_path)
    binx_cache = build_binx_cache(
        zh, lat_values, lon_values,
        lon_min=args.lon_min, lon_max=args.lon_max,
        lat_min=args.lat_min, lat_max=args.lat_max,
    )
    zr_clim = load_zr_climatology(args.clim_path, args.blocking_mode_path)
    for init_time in worker_times:
        output_path = shard_path(args.output_dir, args.year, init_time)
        if should_skip_shard(
            output_path,
            resume=args.resume,
            overwrite=args.overwrite,
            init_time=init_time,
            group_names=list(group_indices),
            lead_days=lead_days,
            ensemble_seeds=ensemble_seeds,
            shap_method=shap_method,
            shap_permutations=(args.shap_permutations if permutations is not None else None),
            shap_random_seed=(args.shap_random_seed if permutations is not None else None),
        ):
            continue
        x0, template_truth = _select_analysis_initial_condition(
            analysis_da, channel_index, init_time
        )
        x_bg = select_dayhour_climatology_background(
            clim_da, channel_index, init_time
        )
        zr_per_lead = [
            zr_for_valid_time(zr_clim, init_time + pd.Timedelta(days=day))
            for day in lead_days
        ]
        result = compute_one_initialization(
            init_time=init_time,
            x0=x0,
            x_bg=x_bg,
            template_truth=template_truth,
            group_indices=group_indices,
            in_std=np.asarray(stats["in_std"]),
            lat_weights=np.asarray(stats["lat_weights"]),
            model=model,
            coalitions=coalitions,
            permutations=permutations,
            lead_days=lead_days,
            lead_steps=lead_steps,
            ensemble_seeds=ensemble_seeds,
            zr_per_lead=zr_per_lead,
            binx_cache=binx_cache,
            args=args,
        )
        shard = build_time_shard_dataset(
            init_time=init_time,
            coalition_mask=coalitions,
            group_names=list(group_indices),
            lead_days=lead_days,
            lead_steps=lead_steps,
            ensemble_seeds=ensemble_seeds,
            shap_method=shap_method,
            shap_permutations=(args.shap_permutations if permutations is not None else None),
            shap_random_seed=(args.shap_random_seed if permutations is not None else None),
            **result,
        )
        shard.attrs.update({
            "year": int(args.year),
            "analysis_path": str(args.analysis_path),
            "clim_path": str(args.clim_path),
            "stats_path": str(args.stats_path),
            "blocking_mode_path": str(args.blocking_mode_path),
            "background_source": "dayofyear_hour_climatology",
            "feature_value_formula": "global_latitude_weighted_rms((x0-x_climatology)/(in_std+1e-8))",
            "feature_value_latitude_weighted": 1,
        })
        write_time_shard_atomic(shard, output_path, overwrite=args.overwrite)
finally:
    analysis_ds.close()
    clim_ds.close()
```

Use the existing `_select_analysis_initial_condition()` and
`select_dayhour_climatology_background()` against already-open arrays. Load
`in_std` and `lat_weights` from `stats`, and verify their shapes. Update the
progress description after every completed or resumed initialization.

- [ ] **Step 4: Run all new compute tests**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' tests/test_run_group_shap_flow_ensemble_binx_all_2020.py -v
```

Expected: all new compute tests pass.

- [ ] **Step 5: Run reference grouped-SHAP regression tests**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' \
  tests/test_group_shap_flow_ensemble_binx.py \
  tests/test_run_group_shap_flow_ensemble_binx_uncertainty.py \
  tests/test_run_group_shap_flow_ensemble_binx_all_2020.py -v
```

Expected: all selected tests pass.

- [ ] **Step 6: Compile and inspect CLI help**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m py_compile \
  evaluation/lime/run_group_shap_flow_ensemble_binx_all_2020.py
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  evaluation/lime/run_group_shap_flow_ensemble_binx_all_2020.py --help
```

Expected: zero exit status and documented year/shard/resume options.

- [ ] **Step 7: Commit the compute runner**

```bash
git add evaluation/lime/run_group_shap_flow_ensemble_binx_all_2020.py \
  tests/test_run_group_shap_flow_ensemble_binx_all_2020.py
git commit -m "feat: run resumable all-2020 BINX SHAP"
```

### Task 6: One-time and multi-time pilot verification

**Files:**
- No code changes expected.

- [ ] **Step 1: Run a one-time, two-member, two-permutation pilot**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  evaluation/lime/run_group_shap_flow_ensemble_binx_all_2020.py \
  --start-index 0 --end-index 1 \
  --ensemble-size 2 --ensemble-seeds 1001,1002 \
  --shap-permutations 2 \
  --output-dir /tmp/binx_shap_2020_pilot \
  --device cuda:0
```

Expected: one non-empty `2020/shap_20200101T0000.nc` with finite SHAP,
feature-value, BINX, and additivity arrays.

- [ ] **Step 2: Verify resume skips the completed shard**

Repeat Step 1 with `--resume`. Expected: the shard is validated and skipped,
with no forecast execution.

- [ ] **Step 3: Run a two-time interleaved pilot**

Run workers with `--start-index 0 --end-index 4 --stride 2` and
`--start-index 1 --end-index 4 --stride 2` into the same output directory on
two devices. Expected: four unique, valid timestamp files and no temporary
files.

- [ ] **Step 4: Record pilot runtime and storage before the full year**

Use the four completed shards to estimate per-initialization GPU time and
disk usage. Do not start the 1,464-time production run until the estimate and
additivity checks are acceptable.
