# Flow003 Relative RMSE Increase Heatmap Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a second heatmap to `plot_importance_flow003.py` that displays permutation-induced relative RMSE increases across pseudo-time on one shared diverging percentage scale.

**Architecture:** Keep the existing normalised-importance plot unchanged. Add pure helpers for the percentage calculation and derived filename, then add a dedicated plotting function that consumes stored `agg_*` arrays. The entry point loads both `rel_*` and `agg_*` data and writes both figures in one invocation.

**Tech Stack:** Python, NumPy, Matplotlib, pytest

---

## File Structure

- Modify `evaluation/plot_importance_flow003.py`: calculate relative RMSE increases, render the second heatmap, and invoke it from `main()`.
- Create `tests/test_plot_importance_flow003.py`: unit tests for the metric, negative values, zero-baseline validation, filename derivation, and a plotting smoke test.

### Task 1: Relative RMSE calculation and output naming

**Files:**
- Modify: `evaluation/plot_importance_flow003.py`
- Create: `tests/test_plot_importance_flow003.py`

- [ ] **Step 1: Write failing calculation and filename tests**

```python
from pathlib import Path

import numpy as np
import pytest

from evaluation.plot_importance_flow003 import (
    _relative_rmse_output_path,
    compute_relative_rmse_increase,
)


def test_compute_relative_rmse_increase_returns_percent_changes():
    agg = {
        "baseline": np.array([[2.0, 4.0], [5.0, 10.0]]),
        "group_a": np.array([[3.0, 2.0], [5.5, 12.0]]),
    }

    result = compute_relative_rmse_increase(agg, ["group_a"])

    np.testing.assert_allclose(
        result["group_a"],
        np.array([[50.0, -50.0], [10.0, 20.0]]),
    )


def test_compute_relative_rmse_increase_rejects_zero_baseline():
    agg = {
        "baseline": np.array([[1.0, 0.0]]),
        "group_a": np.array([[2.0, 1.0]]),
    }

    with pytest.raises(ValueError, match="baseline RMSE contains zero"):
        compute_relative_rmse_increase(agg, ["group_a"])


def test_relative_rmse_output_path_preserves_directory_and_suffix():
    source = Path("figures/custom.png")

    assert _relative_rmse_output_path(source) == Path(
        "figures/custom_relative_rmse_increase.png"
    )
```

- [ ] **Step 2: Run the tests and verify the missing helpers fail collection**

Run:

```bash
pytest -o addopts='' tests/test_plot_importance_flow003.py -v
```

Expected: FAIL during collection because the two helpers do not exist.

- [ ] **Step 3: Implement the pure helpers**

Add before the plotting section in `evaluation/plot_importance_flow003.py`:

```python
def compute_relative_rmse_increase(
        agg: dict[str, np.ndarray],
        group_order: list[str],
) -> dict[str, np.ndarray]:
    r'''Return percentage RMSE changes relative to the baseline.'''
    baseline = np.asarray(agg["baseline"])
    if np.any(baseline == 0):
        raise ValueError(
            "Cannot compute relative RMSE increase: "
            "baseline RMSE contains zero values."
        )
    return {
        group: 100.0 * (np.asarray(agg[group]) - baseline) / baseline
        for group in group_order
    }


def _relative_rmse_output_path(out_path: Path) -> Path:
    r'''Derive the second figure path from the primary output path.'''
    return out_path.with_name(
        f"{out_path.stem}_relative_rmse_increase{out_path.suffix}"
    )
```

- [ ] **Step 4: Run the focused tests and verify they pass**

Run:

```bash
pytest -o addopts='' tests/test_plot_importance_flow003.py -v
```

Expected: 3 passed.

- [ ] **Step 5: Commit the calculation helpers and tests**

```bash
git add evaluation/plot_importance_flow003.py tests/test_plot_importance_flow003.py
git commit -m "feat: compute flow003 relative RMSE increases"
```

### Task 2: Relative RMSE heatmap

**Files:**
- Modify: `evaluation/plot_importance_flow003.py`
- Modify: `tests/test_plot_importance_flow003.py`

- [ ] **Step 1: Write a failing heatmap smoke test**

Append:

```python
from evaluation.plot_importance_flow003 import plot_relative_rmse_increase


def test_plot_relative_rmse_increase_writes_png(tmp_path):
    out_path = tmp_path / "relative.png"
    changes = {
        "group_a": np.array([[10.0, -5.0], [20.0, 0.0]]),
        "group_b": np.array([[-2.0, 4.0], [8.0, 12.0]]),
    }

    plot_relative_rmse_increase(
        relative_increase=changes,
        group_order=["group_a", "group_b"],
        var_labels=["A", "B"],
        group_labels={"group_a": "Group A", "group_b": "Group B"},
        time_list=np.array([0.0, 0.5]),
        out_path=out_path,
    )

    assert out_path.is_file()
    assert out_path.stat().st_size > 0
```

- [ ] **Step 2: Run the smoke test and verify it fails because the plotter is missing**

Run:

```bash
pytest -o addopts='' tests/test_plot_importance_flow003.py::test_plot_relative_rmse_increase_writes_png -v
```

Expected: FAIL during collection because `plot_relative_rmse_increase` does not exist.

- [ ] **Step 3: Implement the second heatmap**

Import `TwoSlopeNorm` from `matplotlib.colors`. Add a `plot_relative_rmse_increase(...)` function alongside `plot_importance(...)` with the same panel sizing, labels, separators, pseudo-time ticks, style context, save settings, and cleanup. Compute one shared symmetric limit with:

```python
max_abs = max(
    float(np.max(np.abs(relative_increase[group])))
    for group in group_order
)
colour_limit = max_abs if max_abs > 0 else 1.0
norm = TwoSlopeNorm(
    vmin=-colour_limit,
    vcenter=0.0,
    vmax=colour_limit,
)
cmap = plt.get_cmap("RdBu_r")
```

Use `relative_increase[group].T` as each panel's image. Label the shared colourbar `Relative RMSE\nincrease (%)` and give it ticks at `-colour_limit`, `0`, and `colour_limit`.

- [ ] **Step 4: Run the focused test file and verify all four tests pass**

Run:

```bash
pytest -o addopts='' tests/test_plot_importance_flow003.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Commit the heatmap implementation**

```bash
git add evaluation/plot_importance_flow003.py tests/test_plot_importance_flow003.py
git commit -m "feat: plot flow003 relative RMSE heatmap"
```

### Task 3: Load aggregated scores and produce both figures

**Files:**
- Modify: `evaluation/plot_importance_flow003.py`
- Modify: `tests/test_plot_importance_flow003.py`

- [ ] **Step 1: Write a failing main-flow integration test**

Use `monkeypatch` to replace `_parse_args`, `plot_importance`, and
`plot_relative_rmse_increase`. Write a small `.npz` containing all metadata,
`rel_*`, `agg_baseline`, and `agg_*` keys for one level group and one surface
group. Assert that both plotters are called once, the second receives the
expected percentage values, and its output path ends in
`_relative_rmse_increase.png`.

```python
def test_main_produces_normalised_and_relative_figures(
        tmp_path, monkeypatch,
):
    import argparse
    import evaluation.plot_importance_flow003 as module

    npz_path = tmp_path / "scores.npz"
    groups = [
        "flow_latent",
        "all_conditioning",
        "level_var_0",
        "surface_var_0",
    ]
    payload = {
        "time_list": np.array([0.0, 0.5]),
        "level_var_indices": np.array([0]),
        "surface_var_indices": np.array([1]),
        "level_count": np.array(1),
        "var_names": np.array(["temperature", "2m_temperature"]),
        "agg_baseline": np.full((2, 2), 2.0),
    }
    for index, group in enumerate(groups, start=1):
        payload[f"rel_{group}"] = np.full((2, 2), index / 4)
        payload[f"agg_{group}"] = np.full((2, 2), 2.0 + index)
    np.savez(npz_path, **payload)

    monkeypatch.setattr(
        module,
        "_parse_args",
        lambda: argparse.Namespace(
            npz=npz_path,
            out_dir=tmp_path,
            out_name="primary.png",
        ),
    )
    calls = {}
    monkeypatch.setattr(
        module,
        "plot_importance",
        lambda **kwargs: calls.setdefault("normalised", kwargs),
    )
    monkeypatch.setattr(
        module,
        "plot_relative_rmse_increase",
        lambda **kwargs: calls.setdefault("relative", kwargs),
    )

    module.main()

    assert set(calls) == {"normalised", "relative"}
    assert calls["normalised"]["out_path"] == tmp_path / "primary.png"
    assert calls["relative"]["out_path"] == (
        tmp_path / "primary_relative_rmse_increase.png"
    )
    np.testing.assert_allclose(
        calls["relative"]["relative_increase"]["flow_latent"],
        np.full((2, 2), 50.0),
    )
```

- [ ] **Step 2: Run the integration test and verify the second plot is not called**

Run:

```bash
pytest -o addopts='' tests/test_plot_importance_flow003.py::test_main_produces_normalised_and_relative_figures -v
```

Expected: FAIL because `main()` currently loads only `rel_*` and calls only the original plotter.

- [ ] **Step 3: Connect aggregated scores and the second plot in `main()`**

After validating `rel_*`, validate `agg_baseline` and all `agg_<group>` keys, load them into an `agg` dictionary, call `compute_relative_rmse_increase(agg, group_order)`, derive the second output path from the primary path, and call `plot_relative_rmse_increase(...)` with the existing labels and pseudo-time values. Update the module docstring's output section to list both PNG files.

- [ ] **Step 4: Run focused tests and syntax verification**

Run:

```bash
pytest -o addopts='' tests/test_plot_importance_flow003.py -v
python -m py_compile evaluation/plot_importance_flow003.py tests/test_plot_importance_flow003.py
```

Expected: 5 passed, followed by a zero exit status from `py_compile`.

- [ ] **Step 5: Run the relevant existing importance tests**

Run:

```bash
pytest -o addopts='' tests/test_estimate_importance_flow003.py tests/test_plot_importance_flow003.py -v
```

Expected: 6 passed.

- [ ] **Step 6: Exercise the script with an available score file**

Locate a score file with:

```bash
find evaluation -maxdepth 2 -name 'estimate_importance_flow003_scores.npz' -print
```

If found, run:

```bash
python evaluation/plot_importance_flow003.py \
  --npz evaluation/estimate_importance_flow003_scores.npz \
  --out-dir /tmp/flow003-relative-rmse-smoke
```

Expected: both PNG paths are reported and both files are non-empty. If no score file exists, record that the data-backed smoke test was unavailable and rely on the synthetic integration and plotting tests.

- [ ] **Step 7: Commit the main-flow integration**

```bash
git add evaluation/plot_importance_flow003.py tests/test_plot_importance_flow003.py
git commit -m "feat: generate flow003 RMSE comparison figure"
```
