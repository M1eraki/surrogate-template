# UVW Separate-Permutation Sum Column Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a derived `U + V + W (separate)` column to both importance heatmaps while retaining the existing joint-UVW column for direct comparison.

**Architecture:** Derive the three individual group keys from variable names when loading the existing NPZ, then add their elementwise sum to the normalized and relative-RMSE dictionaries in memory. Keep source-group loading separate from plot-group ordering, and expand the normalized colour limit when the derived sum exceeds one.

**Tech Stack:** Python, NumPy, Matplotlib, pytest

---

## File Structure

- Modify `evaluation/plot_importance_flow003.py`: locate U/V/W group keys, construct the derived arrays and plot column, and calculate a safe shared normalized colour limit.
- Modify `tests/test_plot_importance_flow003.py`: verify name-based mapping, summation, validation, ordering, dynamic colour limits, and main-workflow integration.
- Reuse existing `estimate_importance_flow003_scores.npz` files unchanged.

### Task 1: Locate and sum the individual U/V/W groups

**Files:**
- Modify: `evaluation/plot_importance_flow003.py`
- Modify: `tests/test_plot_importance_flow003.py`

- [ ] **Step 1: Write failing tests for name-based mapping and summation**

Add imports for the new helpers and these tests:

```python
from evaluation.plot_importance_flow003 import (
    UVW_SEPARATE_SUM_GROUP,
    add_uvw_separate_sum,
    find_individual_uvw_group_keys,
)


def test_find_individual_uvw_group_keys_uses_selected_variable_names():
    var_names = [
        "temperature",
        "vertical_velocity",
        "specific_humidity",
        "u_component_of_wind",
        "v_component_of_wind",
    ]
    keys = find_individual_uvw_group_keys(
        var_names=var_names,
        level_var_indices=(0, 3, 1, 4),
    )
    assert keys == ("level_var_1", "level_var_3", "level_var_2")


def test_find_individual_uvw_group_keys_rejects_missing_variable():
    with pytest.raises(ValueError, match="vertical_velocity"):
        find_individual_uvw_group_keys(
            var_names=[
                "u_component_of_wind",
                "v_component_of_wind",
            ],
            level_var_indices=(0, 1),
        )


def test_add_uvw_separate_sum_is_elementwise_and_non_mutating():
    values = {
        "level_var_0": np.array([[1.0, 2.0]]),
        "level_var_1": np.array([[3.0, 4.0]]),
        "level_var_2": np.array([[5.0, 6.0]]),
    }
    result = add_uvw_separate_sum(
        values,
        uvw_group_keys=("level_var_0", "level_var_1", "level_var_2"),
    )
    np.testing.assert_allclose(
        result[UVW_SEPARATE_SUM_GROUP],
        np.array([[9.0, 12.0]]),
    )
    assert UVW_SEPARATE_SUM_GROUP not in values
```

- [ ] **Step 2: Run the focused tests and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' tests/test_plot_importance_flow003.py \
  -k 'find_individual_uvw or add_uvw_separate_sum' -v
```

Expected: collection fails because the helper names do not exist.

- [ ] **Step 3: Implement constants and pure helpers**

Add near the label helpers:

```python
UVW_VARIABLE_NAMES = (
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
)
UVW_SEPARATE_SUM_GROUP = "level_vars_uvw_sum"


def find_individual_uvw_group_keys(
        var_names: list[str],
        level_var_indices: tuple[int, ...],
) -> tuple[str, str, str]:
    selected_names = [var_names[index] for index in level_var_indices]
    keys = []
    for target_name in UVW_VARIABLE_NAMES:
        matches = [
            position
            for position, selected_name in enumerate(selected_names)
            if selected_name == target_name
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one selected level variable named "
                f"{target_name!r}; found {len(matches)} in {selected_names}."
            )
        keys.append(f"level_var_{matches[0]}")
    return tuple(keys)


def add_uvw_separate_sum(
        values: dict[str, np.ndarray],
        uvw_group_keys: tuple[str, str, str],
) -> dict[str, np.ndarray]:
    missing = [key for key in uvw_group_keys if key not in values]
    if missing:
        raise KeyError("Missing individual UVW group(s): " + ", ".join(missing))
    arrays = [np.asarray(values[key]) for key in uvw_group_keys]
    if len({array.shape for array in arrays}) != 1:
        raise ValueError("Individual U/V/W arrays must have identical shapes.")
    result = dict(values)
    result[UVW_SEPARATE_SUM_GROUP] = np.sum(np.stack(arrays), axis=0)
    return result
```

- [ ] **Step 4: Run the focused tests and verify GREEN**

Run the Step 2 command. Expected: all selected tests pass.

- [ ] **Step 5: Commit the data transformation**

```bash
git add -f evaluation/plot_importance_flow003.py \
  tests/test_plot_importance_flow003.py
git commit -m "feat: derive separate UVW importance sum"
```

### Task 2: Insert the derived plot column and preserve values above one

**Files:**
- Modify: `evaluation/plot_importance_flow003.py`
- Modify: `tests/test_plot_importance_flow003.py`

- [ ] **Step 1: Write failing ordering and colour-limit tests**

```python
from evaluation.plot_importance_flow003 import (
    build_plot_group_order,
    normalized_colour_limit,
)


def test_build_plot_group_order_places_sum_after_joint_uvw():
    source = [
        "flow_latent", "all_conditioning", "level_vars_uvw",
        "level_var_0", "level_var_1",
    ]
    assert build_plot_group_order(source) == [
        "flow_latent", "all_conditioning", "level_vars_uvw",
        UVW_SEPARATE_SUM_GROUP, "level_var_0", "level_var_1",
    ]


def test_normalized_colour_limit_expands_for_unclipped_sum():
    rel = {
        "level_vars_uvw": np.array([[0.8]]),
        UVW_SEPARATE_SUM_GROUP: np.array([[2.25]]),
    }
    assert normalized_colour_limit(
        rel, ["level_vars_uvw", UVW_SEPARATE_SUM_GROUP]
    ) == pytest.approx(2.25)
```

- [ ] **Step 2: Run these tests and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' tests/test_plot_importance_flow003.py \
  -k 'plot_group_order or normalized_colour_limit' -v
```

Expected: imports fail because both helpers are missing.

- [ ] **Step 3: Implement ordering and colour-limit helpers**

```python
def build_plot_group_order(source_group_order: list[str]) -> list[str]:
    if "level_vars_uvw" not in source_group_order:
        raise ValueError("Source group order does not contain level_vars_uvw.")
    result = list(source_group_order)
    insert_at = result.index("level_vars_uvw") + 1
    result.insert(insert_at, UVW_SEPARATE_SUM_GROUP)
    return result


def normalized_colour_limit(
        rel: dict[str, np.ndarray],
        group_order: list[str],
) -> float:
    maxima = []
    for group in group_order:
        values = np.asarray(rel[group], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite normalized importance in {group}.")
        maxima.append(float(values.max()))
    return max(1.0, max(maxima))
```

Update `_build_plot_labels()`:

```python
group_labels[UVW_SEPARATE_SUM_GROUP] = "U + V + W\n(separate)"
```

In `plot_importance()`, replace the fixed normalization with:

```python
colour_limit = normalized_colour_limit(rel, group_order)
norm = plt.Normalize(0, colour_limit)
```

Use colourbar ticks `[0, colour_limit / 2, colour_limit]` so values above one
remain visible rather than being clipped.

- [ ] **Step 4: Run the focused tests and verify GREEN**

Run the Step 2 command. Expected: all selected tests pass.

- [ ] **Step 5: Commit the plot layout and scale**

```bash
git add -f evaluation/plot_importance_flow003.py \
  tests/test_plot_importance_flow003.py
git commit -m "feat: plot separate UVW sum beside joint result"
```

### Task 3: Integrate both derived heatmap columns in `main()`

**Files:**
- Modify: `evaluation/plot_importance_flow003.py`
- Modify: `tests/test_plot_importance_flow003.py`

- [ ] **Step 1: Extend the main-workflow test and verify RED**

Use level variables containing U, V, and W in a nontrivial order:

```python
level_names = [
    "temperature",
    "vertical_velocity",
    "u_component_of_wind",
    "v_component_of_wind",
]
surface_names = ["2m_temperature"]
level_var_indices = np.array([0, 2, 1, 3])
```

Populate all corresponding `rel_level_var_i` and `agg_level_var_i` arrays.
After `main()`, assert:

```python
expected_order = [
    "flow_latent", "all_conditioning", "level_vars_uvw",
    UVW_SEPARATE_SUM_GROUP,
    "level_var_0", "level_var_1", "level_var_2", "level_var_3",
    "surface_var_0",
]
assert calls["normalised"]["group_order"] == expected_order
assert calls["relative"]["group_order"] == expected_order
np.testing.assert_allclose(
    calls["normalised"]["rel"][UVW_SEPARATE_SUM_GROUP],
    calls["normalised"]["rel"]["level_var_1"]
    + calls["normalised"]["rel"]["level_var_3"]
    + calls["normalised"]["rel"]["level_var_2"],
)
np.testing.assert_allclose(
    calls["relative"]["relative_increase"][UVW_SEPARATE_SUM_GROUP],
    calls["relative"]["relative_increase"]["level_var_1"]
    + calls["relative"]["relative_increase"]["level_var_3"]
    + calls["relative"]["relative_increase"]["level_var_2"],
)
assert calls["normalised"]["group_labels"][UVW_SEPARATE_SUM_GROUP] == (
    "U + V + W\n(separate)"
)
```

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' \
  tests/test_plot_importance_flow003.py::test_main_produces_normalised_and_relative_figures \
  -v
```

Expected: FAIL because `main()` still sends only source groups to plotting.

- [ ] **Step 2: Separate source order from plot order in `main()`**

Replace the current group-order construction with:

```python
source_group_order = (
    ["flow_latent", "all_conditioning", "level_vars_uvw"]
    + [f"level_var_{i}" for i in range(n_level)]
    + [f"surface_var_{j}" for j in range(n_surface)]
)
group_order = build_plot_group_order(source_group_order)
uvw_group_keys = find_individual_uvw_group_keys(
    var_names=var_names,
    level_var_indices=level_var_indices,
)
```

Load only source arrays, then add the normalized sum:

```python
missing = [g for g in source_group_order if f"rel_{g}" not in npz]
if missing:
    raise KeyError(
        f"Keys missing from {args.npz}: "
        + ", ".join(f"rel_{g}" for g in missing)
    )
rel = add_uvw_separate_sum(
    {g: npz[f"rel_{g}"] for g in source_group_order},
    uvw_group_keys=uvw_group_keys,
)
```

Load raw RMSE arrays and derive the relative sum after computing individual
relative increases:

```python
agg_keys = ["baseline"] + source_group_order
agg = {group: npz[f"agg_{group}"] for group in agg_keys}
relative_increase = compute_relative_rmse_increase(
    agg=agg,
    group_order=source_group_order,
)
relative_increase = add_uvw_separate_sum(
    relative_increase,
    uvw_group_keys=uvw_group_keys,
)
```

- [ ] **Step 3: Run the workflow test and verify GREEN**

Run the Step 1 command. Expected: PASS.

- [ ] **Step 4: Run all focused tests and compile the script**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  -o addopts='' tests/test_plot_importance_flow003.py -v
env PYTHONPYCACHEPREFIX=/tmp/plot_importance_pycache \
  /cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m py_compile evaluation/plot_importance_flow003.py
```

Expected: all focused tests pass and compilation exits with status zero.

- [ ] **Step 5: Inspect CLI help without generating figures**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  evaluation/plot_importance_flow003.py --help
```

Expected: zero exit status. No scoring or plotting is performed.

- [ ] **Step 6: Commit the integration**

```bash
git add -f evaluation/plot_importance_flow003.py \
  tests/test_plot_importance_flow003.py
git commit -m "feat: compare joint and summed UVW permutation importance"
```
