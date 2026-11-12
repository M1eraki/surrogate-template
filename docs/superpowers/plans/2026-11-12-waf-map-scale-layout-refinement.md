# WAF Map Scale and Colour-Bar Refinement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give every WAF event an unclipped event-local divergence scale, longer event-local arrows, and compact reference-style colour bars.

**Architecture:** Keep the calculated 500 hPa TN-WAF dataset unchanged. Add one pure helper in the plotting module that derives the four WAF-map limits from the current event, selected gamma, displayed days, and map region while respecting explicit CLI overrides; keep all other figures on their existing shared limits. Make the upper colour bar own the units label and give the one-row response bar only three labelled boundaries plus a compact delta marker.

**Tech Stack:** Python 3.12, xarray, NumPy, matplotlib, pytest, Pillow for Python-only preview resizing.

---

### Task 1: Event-local divergence and vector scales

**Files:**
- Modify: `evaluation/sae/plot_sae_dynamics.py:152-174, 450-535, 1260-1310, 1410-1450`
- Modify: `tests/test_sae_plot_sae_dynamics.py`

- [ ] **Step 1: Write failing tests for event-local WAF limits and the 95th-percentile vector reference**

Add `argparse` and `xarray` imports, then add these tests:

```python
import argparse
import xarray as xr


def _small_waf_case() -> xr.Dataset:
    sources = [dynamics.ANALYSIS, dynamics.ORIGINAL, "swap,gamma=0.05"]
    shape = (3, 4, 2, 2)
    divergence = np.linspace(-6.0, 6.0, np.prod(shape)).reshape(shape) / 1e5
    response = np.zeros(shape)
    response[2] = np.linspace(-2.0, 2.0, 16).reshape(4, 2, 2) / 1e5
    waf_x = np.full(shape, 20.0)
    waf_x[2, -1, -1, -1] = 100.0
    delta_x = np.zeros(shape)
    delta_x[2] = 20.0
    return xr.Dataset(
        {
            "waf_divergence": (("source", "time", "latitude", "longitude"), divergence),
            "delta_waf_divergence": (("source", "time", "latitude", "longitude"), response),
            "waf_x": (("source", "time", "latitude", "longitude"), waf_x),
            "waf_y": (("source", "time", "latitude", "longitude"), np.zeros(shape)),
            "delta_waf_x": (("source", "time", "latitude", "longitude"), delta_x),
            "delta_waf_y": (("source", "time", "latitude", "longitude"), np.zeros(shape)),
        },
        coords={
            "source": sources,
            "time": np.arange(4),
            "lead_hours": ("time", [24, 72, 120, 168]),
            "latitude": [80.0, 20.0],
            "longitude": [0.0, 120.0],
        },
    )


def test_waf_case_limits_are_local_and_respect_overrides() -> None:
    case = _small_waf_case()
    args = argparse.Namespace(
        waf_days=[1, 3, 5, 7], map_region=[-80.0, 120.0, 20.0, 80.0],
        limit=[],
    )
    shared = {"waf_divergence": 70.0, "delta_waf_divergence": 70.0,
              "waf_key": 100.0, "delta_waf_key": 50.0}

    local = dynamics._waf_case_limits(
        case, "swap,gamma=0.05", args, shared,
    )

    assert local["waf_divergence"] == pytest.approx(6.0)
    assert local["delta_waf_divergence"] == pytest.approx(2.0)
    assert local["waf_key"] < shared["waf_key"]
    args.limit = [("waf_divergence", 9.0), ("waf_key", 7.0)]
    overridden = dynamics._waf_case_limits(
        case, "swap,gamma=0.05", args, shared,
    )
    assert overridden["waf_divergence"] == 9.0
    assert overridden["waf_key"] == 7.0


def test_arrow_key_uses_the_95th_percentile() -> None:
    values = np.r_[np.full(95, 20.0), np.full(5, 100.0)]
    assert dynamics.VECTOR_PERCENTILE == 95.0
    assert dynamics._key_speed(values) == 20.0
```

- [ ] **Step 2: Run the new tests and confirm the intended red state**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov \
  tests/test_sae_plot_sae_dynamics.py::test_waf_case_limits_are_local_and_respect_overrides \
  tests/test_sae_plot_sae_dynamics.py::test_arrow_key_uses_the_95th_percentile
```

Expected: FAIL because `_waf_case_limits` does not exist and `VECTOR_PERCENTILE` is still 98.

- [ ] **Step 3: Implement event-local limit selection**

Set `VECTOR_PERCENTILE = 95.0`. Add this helper after `compute_limits`:

```python
def _waf_case_limits(
        case: xr.Dataset,
        source: str,
        args: argparse.Namespace,
        shared: dict[str, float],
) -> dict[str, float]:
    r'''WAF-map scales from one displayed event, preserving CLI overrides.'''
    indices = _time_indices(
        np.asarray(case["lead_hours"].values), args.waf_days,
    )
    region = tuple(args.map_region)
    absolute = case.sel(
        source=[ANALYSIS, ORIGINAL, source],
    ).isel(time=indices)
    response = case.sel(source=source).isel(time=indices)

    def magnitude(field: xr.DataArray, scale: float = 1.0) -> float:
        return _abs_limit(waf._region(field, region).values * scale)

    local = dict(shared)
    values = {
        "waf_divergence": magnitude(
            absolute["waf_divergence"], WAF_DIVERGENCE_SCALE,
        ),
        "delta_waf_divergence": magnitude(
            response["delta_waf_divergence"], WAF_DIVERGENCE_SCALE,
        ),
        "waf_key": _key_speed(waf._region(
            np.hypot(absolute["waf_x"], absolute["waf_y"]), region,
        ).values),
        "delta_waf_key": _key_speed(waf._region(
            np.hypot(response["delta_waf_x"], response["delta_waf_y"]),
            region,
        ).values),
    }
    overrides = {name: float(value) for name, value in args.limit}
    for name, value in values.items():
        if name not in overrides:
            local[name] = value
    return local
```

In `_draw_case`, derive `map_limits` inside the `for name, gamma` loop and pass it only to `plot_waf_maps`:

```python
map_limits = _waf_case_limits(case, name, args, limits)
notes.append(
    f"WAF map gamma={gamma:g}: "
    + ", ".join(
        f"{key} {map_limits[key]:.4g}"
        for key in ("waf_divergence", "delta_waf_divergence",
                    "waf_key", "delta_waf_key")
    )
)
plot_waf_maps(case, name, gamma, map_limits, args, init,
              folder / FIGURE_NAMES["waf_maps"], notes)
```

Keep `limits` for the vorticity and decomposition figures.

- [ ] **Step 4: Run the focused tests**

Run the two-test command from Step 2.

Expected: `2 passed`.

- [ ] **Step 5: Commit the event-local scale tests**

The production plotting file resolves outside this repository's Git index, so commit only the tracked regression test:

```bash
git add tests/test_sae_plot_sae_dynamics.py
git commit -m "test: cover event-local WAF map scales"
```

### Task 2: Sparse response ticks and attached colour-bar title

**Files:**
- Modify: `evaluation/sae/plot_sae_dynamics.py:620-640, 1510-1580, 1610-1665`
- Modify: `tests/test_sae_plot_sae_dynamics.py`

- [ ] **Step 1: Replace the shared-label test with colour-bar attachment tests**

Add or replace tests with:

```python
def test_response_colorbar_has_only_endpoint_and_zero_labels() -> None:
    levels = dynamics._levels(23.32)
    np.testing.assert_allclose(
        dynamics._colorbar_ticks(levels, count=3),
        [levels[0], 0.0, levels[-1]],
    )


def test_waf_colorbar_title_is_attached_with_small_padding() -> None:
    levels = dynamics._levels(50.81)
    figure, axes, bars = dynamics._waf_map_figure(
        4, 4, dynamics.DEFAULT_MAP_REGION,
    )
    mesh = axes[0, 0].contourf([[0.0, 1.0], [1.0, 0.0]], levels=levels)
    try:
        bar = dynamics._colorbar(
            figure, mesh, axes[:3],
            f"TN-flux divergence ({dynamics.WAF_DIVERGENCE_UNITS})",
            levels, bars["absolute"], tick_count=5, labelpad=4.0,
        )
        assert "TN-flux divergence" in bar.ax.get_ylabel()
        assert bar.ax.yaxis.labelpad == pytest.approx(4.0)
        assert len(bar.get_ticks()) <= 5
    finally:
        plt.close(figure)
```

Update the response-marker test so `_mark_response_colorbar(bars)` returns one text object whose text is `"Δ"`.

- [ ] **Step 2: Run the layout tests and confirm failure**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov tests/test_sae_plot_sae_dynamics.py \
  -k 'response_colorbar or colorbar_title or colorbars_match'
```

Expected: FAIL because `_colorbar` has no `tick_count` or `labelpad`, returns `None`, and the old shared-label helper remains.

- [ ] **Step 3: Implement the reference-style colour bars**

Make `_colorbar` return the matplotlib colour bar and accept the two layout controls:

```python
def _colorbar(
        figure: plt.Figure,
        mesh: object,
        axes: np.ndarray,
        label: str,
        levels: np.ndarray,
        cax: plt.Axes | None = None,
        tick_count: int = 5,
        labelpad: float = 4.0,
) -> object:
    kwargs = ({"cax": cax} if cax is not None else {
        "ax": np.asarray(axes).ravel().tolist(), "location": "right",
        "shrink": 0.92, "pad": 0.01,
    })
    bar = figure.colorbar(
        mesh, boundaries=levels,
        ticks=_colorbar_ticks(levels, count=tick_count),
        spacing="uniform", drawedges=True, **kwargs,
    )
    bar.set_label(
        label, fontsize=MAP_STYLE["axes.labelsize"], labelpad=labelpad,
    )
    bar.ax.tick_params(labelsize=MAP_STYLE["xtick.labelsize"])
    if bar.dividers is not None:
        bar.dividers.set_linewidth(0.6)
    return bar
```

Replace `_label_waf_colorbars` with:

```python
def _mark_response_colorbar(
        color_axes: dict[str, plt.Axes],
) -> plt.Text:
    r'''Compact delta marker immediately above the response colour bar.'''
    return color_axes["response"].text(
        0.5, 1.02, "Δ", transform=color_axes["response"].transAxes,
        ha="center", va="bottom", fontsize=MAP_STYLE["axes.labelsize"],
        fontweight="bold",
    )
```

In `plot_waf_maps`, attach the title to the upper bar and sparsify the lower bar:

```python
_colorbar(
    figure, meshes["absolute"], axes[:3],
    f"TN-flux divergence ({WAF_DIVERGENCE_UNITS})",
    levels["absolute"], color_axes["absolute"],
    tick_count=5, labelpad=4.0,
)
_colorbar(
    figure, meshes["response"], axes[3:], "",
    levels["response"], color_axes["response"],
    tick_count=3,
)
_mark_response_colorbar(color_axes)
```

Set the grid's right edge to `0.92` in `_waf_map_figure`; the attached title uses the recovered margin and remains inside the canvas.

- [ ] **Step 4: Run all WAF plotting tests**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov tests/test_sae_plot_sae_dynamics.py
```

Expected: all tests pass.

- [ ] **Step 5: Commit the layout regression tests**

```bash
git add tests/test_sae_plot_sae_dynamics.py
git commit -m "test: cover compact WAF colorbars"
```

### Task 3: Regenerate and visually verify the figures

**Files:**
- Verify: `evaluation/sae/plot_sae_dynamics.py`
- Output: `evaluation/sae_onset_feature_swap/lead1_from-non-blocking_amplify-red10_zero-blue10_region_nosplit_lifecycle/sae_dynamics/figures/*/waf_maps.png`

- [ ] **Step 1: Run syntax and regression verification**

```bash
PYTHONPYCACHEPREFIX=/tmp/tn_waf_scale_pycache \
  /cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m py_compile evaluation/sae/plot_sae_dynamics.py \
  tests/test_sae_plot_sae_dynamics.py
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov \
  tests/test_sae_analyze_sae_tn_waf.py \
  tests/test_sae_plot_sae_dynamics.py
```

Expected: both commands exit 0.

- [ ] **Step 2: Replot from existing diagnostics**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m evaluation.sae.plot_sae_dynamics --init-group non_blocking
```

Expected: exit 0 and five updated `waf_maps.png` files.  This reads existing diagnostics and does not run forecasts or SAE inference.

- [ ] **Step 3: Create a Python-only preview and inspect 2020-08-18**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -c \
  "from PIL import Image; p='evaluation/sae_onset_feature_swap/lead1_from-non-blocking_amplify-red10_zero-blue10_region_nosplit_lifecycle/sae_dynamics/figures/2020-08-18/waf_maps.png'; im=Image.open(p); im.resize((1800, round(im.height*1800/im.width))).save('/tmp/waf_2020-08-18_refined.png')"
```

Inspect `/tmp/waf_2020-08-18_refined.png` and verify: absolute range near +/-56, response range near +/-24, three response labels, longer arrows, title close to the upper bar, no clipping, and no bottom annotation.

- [ ] **Step 4: Verify output dimensions and format**

Use Python/Pillow to print all five image sizes and use `find` to check that no `waf_maps.svg` exists.  Expected: five PNG files at `5820 x 2082` and no SVG path.

- [ ] **Step 5: Preserve the branch and unrelated work**

Run `git status --short`; report existing unrelated changes separately.  Do not merge, push, clean, or alter them.
