# All-2020 BINX SHAP Beeswarm Plot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Read validated per-initialization BINX SHAP shards directly, write a compact annual long-form CSV, and produce publication PNG/PDF beeswarm figures for 1-, 3-, 5-, and 7-day leads without creating a merged NetCDF.

**Architecture:** Keep shard loading and validation separate from dataframe construction and rendering. Build deterministic density-aware offsets with NumPy/Matplotlib so plotting does not depend on a particular `shap` package version. Normalize feature values only for color and preserve raw dimensionless values in the CSV.

**Tech Stack:** Python, NumPy, pandas, xarray, Matplotlib, pytest

---

## File Structure

- Create `evaluation/lime/plot_group_shap_flow_ensemble_binx_all_2020.py`: shard discovery/validation, long-table creation, color scaling, beeswarm layout, and CLI.
- Create `tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py`: synthetic-shard and plot smoke tests.
- Reuse `validate_time_shard()` from `run_group_shap_flow_ensemble_binx_all_2020.py`.

### Task 1: Shard discovery, annual completeness, and long-form table

**Files:**
- Create: `evaluation/lime/plot_group_shap_flow_ensemble_binx_all_2020.py`
- Create: `tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py`

- [ ] **Step 1: Write failing synthetic-shard table tests**

```python
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from evaluation.lime.plot_group_shap_flow_ensemble_binx_all_2020 import (
    build_long_table,
    discover_shards,
    load_shap_shards,
)


def test_discover_shards_sorts_timestamps(tmp_path, write_synthetic_shard):
    late = write_synthetic_shard(tmp_path / "shap_20200101T0600.nc", "2020-01-01T06:00")
    early = write_synthetic_shard(tmp_path / "shap_20200101T0000.nc", "2020-01-01T00:00")

    assert discover_shards(tmp_path) == [early, late]


def test_build_long_table_preserves_raw_feature_values(synthetic_loaded_shards):
    table = build_long_table(synthetic_loaded_shards)

    assert list(table.columns) == [
        "init_time", "lead_day", "group", "shap_value",
        "abs_shap_value", "feature_value",
    ]
    assert len(table) == 2 * 2 * 2
    assert table["init_time"].is_monotonic_increasing
    np.testing.assert_allclose(
        table.query("group == 'Z'")["feature_value"].unique(),
        [0.5, 1.5],
    )
```

Add tests proving duplicate `init_time` values raise, mismatched group/lead
coordinates raise, and a partial set raises unless `allow_incomplete=True`.

- [ ] **Step 2: Run the loader tests and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' \
  tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py \
  -k 'discover or load_shap or long_table' -v
```

Expected: collection fails because the plotting module does not exist.

- [ ] **Step 3: Implement discovery and loading**

```python
def discover_shards(input_dir: Path) -> list[Path]:
    paths = sorted(input_dir.glob("shap_????????T????.nc"))
    if not paths:
        raise FileNotFoundError(f"No SHAP shards found in {input_dir}.")
    return paths


@dataclass(frozen=True)
class LoadedShards:
    init_times: pd.DatetimeIndex
    lead_days: np.ndarray
    group_names: list[str]
    shap_value: np.ndarray       # (time, lead, group)
    feature_value: np.ndarray    # (time, group)


def load_shap_shards(
        paths: Sequence[Path],
        *,
        year: int,
        allow_incomplete: bool,
) -> LoadedShards:
    if not paths:
        raise ValueError("At least one SHAP shard is required.")
    records = []
    expected_config = None
    for path in paths:
        with xr.open_dataset(path) as ds:
            required = {"shap_value", "feature_value", "group_name", "lead_days", "ensemble_seed"}
            missing = sorted(required.difference(ds.variables))
            if missing:
                raise KeyError(f"{path} is missing variables: {missing}")
            groups = [
                value.decode("utf-8") if isinstance(value, bytes) else str(value)
                for value in ds["group_name"].values
            ]
            leads = np.asarray(ds["lead_days"].values, dtype=np.int64)
            seeds = np.asarray(ds["ensemble_seed"].values, dtype=np.int64)
            config = (
                tuple(groups), tuple(leads.tolist()), tuple(seeds.tolist()),
                str(ds.attrs.get("shap_method", "")),
                int(ds.attrs.get("shap_permutations", -1)),
                int(ds.attrs.get("shap_random_seed", -1)),
                str(ds.attrs.get("feature_value_formula", "")),
            )
            if expected_config is None:
                expected_config = config
            elif config != expected_config:
                raise ValueError(f"Shard configuration mismatch: {path}")
            init_time = pd.Timestamp(ds["init_time"].values)
            shap = np.asarray(ds["shap_value"].load().values, dtype=np.float64)
            feature = np.asarray(ds["feature_value"].load().values, dtype=np.float64)
            if shap.shape != (len(leads), len(groups)):
                raise ValueError(f"Unexpected shap_value shape in {path}: {shap.shape}")
            if feature.shape != (len(groups),):
                raise ValueError(f"Unexpected feature_value shape in {path}: {feature.shape}")
            if not np.all(np.isfinite(shap)) or not np.all(np.isfinite(feature)):
                raise ValueError(f"Non-finite summary values in {path}")
            records.append((init_time, shap, feature))
    records.sort(key=lambda item: item[0])
    init_times = pd.DatetimeIndex([item[0] for item in records])
    if init_times.has_duplicates:
        raise ValueError("Duplicate initialization times were found.")
    expected_times = pd.date_range(
        f"{year}-01-01", f"{year + 1}-01-01", freq="6h", inclusive="left"
    )
    if not init_times.isin(expected_times).all():
        raise ValueError(f"One or more shards are outside year={year} or off the 6-hour grid.")
    if not allow_incomplete and not init_times.equals(expected_times):
        raise ValueError(
            f"Incomplete year={year}: expected {len(expected_times)} shards, got {len(init_times)}."
        )
    assert expected_config is not None
    return LoadedShards(
        init_times=init_times,
        lead_days=np.asarray(expected_config[1], dtype=np.int64),
        group_names=list(expected_config[0]),
        shap_value=np.stack([item[1] for item in records]),
        feature_value=np.stack([item[2] for item in records]),
    )
```

Build the long table without merged xarray output:

```python
def build_long_table(data: LoadedShards) -> pd.DataFrame:
    rows = []
    for time_i, init_time in enumerate(data.init_times):
        for lead_i, lead_day in enumerate(data.lead_days):
            for group_i, group in enumerate(data.group_names):
                value = float(data.shap_value[time_i, lead_i, group_i])
                rows.append({
                    "init_time": init_time,
                    "lead_day": int(lead_day),
                    "group": group,
                    "shap_value": value,
                    "abs_shap_value": abs(value),
                    "feature_value": float(data.feature_value[time_i, group_i]),
                })
    return pd.DataFrame.from_records(rows)
```

- [ ] **Step 4: Run loader/table tests and verify GREEN**

Run the Step 2 command. Expected: loader and table tests pass.

- [ ] **Step 5: Commit shard aggregation**

```bash
git add evaluation/lime/plot_group_shap_flow_ensemble_binx_all_2020.py \
  tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py
git commit -m "feat: aggregate BINX SHAP shards to CSV rows"
```

### Task 2: Robust per-group color values and deterministic beeswarm offsets

**Files:**
- Modify: `evaluation/lime/plot_group_shap_flow_ensemble_binx_all_2020.py`
- Modify: `tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py`

- [ ] **Step 1: Write failing color and offset tests**

```python
from evaluation.lime.plot_group_shap_flow_ensemble_binx_all_2020 import (
    beeswarm_offsets,
    robust_feature_colors,
)


def test_robust_feature_colors_scale_each_group_independently():
    table = pd.DataFrame({
        "group": ["Z"] * 5 + ["T"] * 5,
        "feature_value": [0, 1, 2, 3, 100, 100, 200, 300, 400, 10000],
    })
    colors = robust_feature_colors(table, lower_quantile=0.05, upper_quantile=0.95)
    assert colors.shape == (10,)
    assert np.all((colors >= 0) & (colors <= 1))
    assert colors[0] == 0.0
    assert colors[4] == 1.0
    assert colors[5] == 0.0
    assert colors[9] == 1.0


def test_beeswarm_offsets_are_deterministic_and_bounded():
    values = np.array([-1.0, -1.0, -0.5, 0.0, 0.0, 0.0, 1.0])
    first = beeswarm_offsets(values, max_offset=0.34, n_bins=20)
    second = beeswarm_offsets(values, max_offset=0.34, n_bins=20)
    np.testing.assert_array_equal(first, second)
    assert np.max(np.abs(first)) <= 0.34
    assert len(np.unique(first[values == 0.0])) == 3
```

- [ ] **Step 2: Run these tests and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' \
  tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py \
  -k 'feature_colors or beeswarm_offsets' -v
```

Expected: imports fail because both helpers are missing.

- [ ] **Step 3: Implement robust colors and beeswarm bin stacking**

```python
def robust_feature_colors(
        table: pd.DataFrame,
        *,
        lower_quantile: float = 0.05,
        upper_quantile: float = 0.95,
) -> np.ndarray:
    result = np.empty(len(table), dtype=np.float64)
    for _group, indices in table.groupby("group", sort=False).groups.items():
        pos = table.index.get_indexer(indices)
        values = table.loc[indices, "feature_value"].to_numpy(dtype=np.float64)
        low, high = np.quantile(values, [lower_quantile, upper_quantile])
        if high <= low:
            result[pos] = 0.5
        else:
            result[pos] = np.clip((values - low) / (high - low), 0.0, 1.0)
    return result


def beeswarm_offsets(
        values: np.ndarray,
        *,
        max_offset: float = 0.34,
        n_bins: int = 80,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("values must be a finite one-dimensional array.")
    if values.size == 0:
        return np.empty(0, dtype=np.float64)
    lo, hi = float(values.min()), float(values.max())
    if hi == lo:
        bins = np.zeros(values.size, dtype=np.int64)
    else:
        bins = np.minimum(
            ((values - lo) / (hi - lo) * n_bins).astype(np.int64),
            n_bins - 1,
        )
    offsets = np.zeros(values.size, dtype=np.float64)
    max_count = max(int(np.sum(bins == bin_id)) for bin_id in np.unique(bins))
    step = max_offset / max(1, max_count // 2)
    for bin_id in np.unique(bins):
        positions = np.flatnonzero(bins == bin_id)
        order = positions[np.argsort(values[positions], kind="stable")]
        rank = np.arange(len(order), dtype=np.int64)
        magnitude = (rank + 1) // 2
        sign = np.where(rank % 2 == 1, 1, -1)
        pattern = (magnitude * sign).astype(np.float64)
        pattern[0] = 0.0
        offsets[order] = step * pattern
    return offsets
```

- [ ] **Step 4: Run helper tests and verify GREEN**

Run the Step 2 command. Expected: both tests pass.

- [ ] **Step 5: Commit plot-data transformations**

```bash
git add evaluation/lime/plot_group_shap_flow_ensemble_binx_all_2020.py \
  tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py
git commit -m "feat: prepare BINX SHAP beeswarm coordinates"
```

### Task 3: Four-panel beeswarm rendering

**Files:**
- Modify: `evaluation/lime/plot_group_shap_flow_ensemble_binx_all_2020.py`
- Modify: `tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py`

- [ ] **Step 1: Write a failing PNG/PDF smoke test**

```python
from evaluation.lime.plot_group_shap_flow_ensemble_binx_all_2020 import (
    plot_binx_shap_beeswarm,
)


def test_plot_binx_shap_beeswarm_writes_png_and_pdf(tmp_path):
    rng = np.random.default_rng(4)
    rows = []
    for init_i in range(24):
        for lead in (1, 3, 5, 7):
            for group_i, group in enumerate(("Z", "T", "MSLP")):
                value = float(rng.normal(loc=0.1 * group_i, scale=0.2))
                rows.append({
                    "init_time": pd.Timestamp("2020-01-01") + pd.Timedelta(hours=6 * init_i),
                    "lead_day": lead,
                    "group": group,
                    "shap_value": value,
                    "abs_shap_value": abs(value),
                    "feature_value": float(init_i + group_i),
                })
    table = pd.DataFrame(rows)
    png = tmp_path / "beeswarm.png"
    pdf = tmp_path / "beeswarm.pdf"

    plot_binx_shap_beeswarm(table, png_path=png, pdf_path=pdf)

    assert png.stat().st_size > 0
    assert pdf.stat().st_size > 0
```

- [ ] **Step 2: Run the smoke test and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' \
  tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py \
  -k 'writes_png_and_pdf' -v
```

Expected: import fails because the plotter is missing.

- [ ] **Step 3: Implement the publication plot**

Implement `plot_binx_shap_beeswarm()` with the signature:

```python
def plot_binx_shap_beeswarm(
        table: pd.DataFrame,
        *,
        png_path: Path,
        pdf_path: Path,
        color_lower_quantile: float = 0.05,
        color_upper_quantile: float = 0.95,
) -> None:
```

Use the following core layout:

```python
lead_days = [1, 3, 5, 7]
x_abs_max = float(np.max(np.abs(table["shap_value"])))
x_limit = 1.05 * x_abs_max if x_abs_max > 0 else 1.0e-6
fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.8), sharex=True)
cmap = plt.get_cmap("coolwarm")
for panel_i, (ax, lead_day) in enumerate(zip(axes.flat, lead_days)):
    panel = table.loc[table["lead_day"] == lead_day].copy()
    order = (
        panel.groupby("group")["abs_shap_value"]
        .mean().sort_values(ascending=False).index.tolist()
    )
    panel["feature_color"] = robust_feature_colors(panel)
    for row_i, group in enumerate(order):
        group_rows = panel.loc[panel["group"] == group]
        y = row_i + beeswarm_offsets(group_rows["shap_value"].to_numpy())
        ax.scatter(
            group_rows["shap_value"], y,
            c=group_rows["feature_color"], cmap=cmap,
            vmin=0.0, vmax=1.0, s=8, alpha=0.75, linewidths=0,
        )
    ax.axvline(0.0, color="#777777", linewidth=0.8)
    ax.set_xlim(-x_limit, x_limit)
    ax.set_yticks(np.arange(len(order)), labels=order)
    ax.invert_yaxis()
    ax.set_title(f"Lead {lead_day} day" if lead_day == 1 else f"Lead {lead_day} days")
```

Add dotted horizontal guides, panel letters, shared x/y labels, and one
blue-to-red colorbar labeled `Feature value` with `Low`/`High` endpoints.
Create parent directories, save at 500 dpi to PNG and as vector PDF, and close
the figure.

- [ ] **Step 4: Run the plot test and verify GREEN**

Run the Step 2 command. Expected: plot smoke test passes.

- [ ] **Step 5: Commit rendering**

```bash
git add evaluation/lime/plot_group_shap_flow_ensemble_binx_all_2020.py \
  tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py
git commit -m "feat: plot all-2020 BINX SHAP beeswarm"
```

### Task 4: Plot CLI and final verification

**Files:**
- Modify: `evaluation/lime/plot_group_shap_flow_ensemble_binx_all_2020.py`
- Modify: `tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py`

- [ ] **Step 1: Write a failing CLI integration test**

Create two synthetic shards, monkeypatch `_parse_args()` to select
`allow_incomplete=True`, call `main()`, and assert these three outputs exist:

```text
group_shap_binx_2020_long.csv
group_shap_binx_2020_beeswarm.png
group_shap_binx_2020_beeswarm.pdf
```

Assert no `.nc` file is created in the plotting output directory.

- [ ] **Step 2: Run the CLI integration test and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' \
  tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py \
  -k 'main_writes_csv_and_figures' -v
```

Expected: failure because CLI orchestration is missing.

- [ ] **Step 3: Implement parser and `main()`**

Support:

```text
--input-dir data/shap_analysis/all_2020/2020
--year 2020
--output-dir evaluation/lime/figures
--allow-incomplete
--color-lower-quantile 0.05
--color-upper-quantile 0.95
```

In `main()`:

```python
paths = discover_shards(args.input_dir)
loaded = load_shap_shards(
    paths,
    year=args.year,
    allow_incomplete=args.allow_incomplete,
)
table = build_long_table(loaded)
args.output_dir.mkdir(parents=True, exist_ok=True)
csv_path = args.output_dir / f"group_shap_binx_{args.year}_long.csv"
png_path = args.output_dir / f"group_shap_binx_{args.year}_beeswarm.png"
pdf_path = args.output_dir / f"group_shap_binx_{args.year}_beeswarm.pdf"
table.to_csv(csv_path, index=False)
plot_binx_shap_beeswarm(
    table,
    png_path=png_path,
    pdf_path=pdf_path,
    color_lower_quantile=args.color_lower_quantile,
    color_upper_quantile=args.color_upper_quantile,
)
```

- [ ] **Step 4: Run all plot tests**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py -v
```

Expected: all new plotting tests pass.

- [ ] **Step 5: Run all related compute and plotting tests**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' \
  tests/test_group_shap_flow_ensemble_binx.py \
  tests/test_run_group_shap_flow_ensemble_binx_all_2020.py \
  tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py -v
```

Expected: all selected tests pass.

- [ ] **Step 6: Compile and inspect help**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m py_compile \
  evaluation/lime/plot_group_shap_flow_ensemble_binx_all_2020.py
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  evaluation/lime/plot_group_shap_flow_ensemble_binx_all_2020.py --help
```

Expected: zero exit status and no merged-NetCDF option.

- [ ] **Step 7: Plot the pilot shards**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  evaluation/lime/plot_group_shap_flow_ensemble_binx_all_2020.py \
  --input-dir /tmp/binx_shap_2020_pilot/2020 \
  --output-dir /tmp/binx_shap_2020_pilot/figures \
  --allow-incomplete
```

Expected: non-empty CSV, PNG, and PDF; no annual NetCDF.

- [ ] **Step 8: Commit the plot CLI**

```bash
git add evaluation/lime/plot_group_shap_flow_ensemble_binx_all_2020.py \
  tests/test_plot_group_shap_flow_ensemble_binx_all_2020.py
git commit -m "feat: summarize all-2020 BINX SHAP shards"
```
