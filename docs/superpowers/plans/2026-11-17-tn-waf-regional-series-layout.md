# T-N WAF Regional-Series Figure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the absolute T-N WAF figure with a two-row-high, six-column regional-divergence time series and a seventh-column legend, while matching rectangular map frame and box widths in the response-overview figure.

**Architecture:** Derive one cosine-latitude-weighted box mean directly from the already selected daily WAF dataset, then add a dedicated line axis and legend-only axis beneath the unchanged 3 x 7 map grid. Extend the shared rectangular-map decorator with optional explicit widths so both plotting scripts use identical frame and dashed-box styling without changing other callers.

**Tech Stack:** Python 3.12, NumPy, xarray, matplotlib, cartopy, pytest.

---

## File map

- Modify `evaluation/sae/plot_sae_absolute_tn_waf.py`: regional mean, 6+1 series layout, source styling, gamma-only row label, and rendering.
- Modify `evaluation/sae/plot_european_blocking_z500_composites.py`: optional explicit rectangular frame and box widths.
- Modify `evaluation/sae/plot_sae_response_overview.py`: pass the same explicit rectangular map widths as the WAF plotter.
- Modify `tests/test_sae_plot_sae_absolute_tn_waf.py`: numerical mean, layout, source style, labels, shared-width, and render tests.
- Verify `tests/test_sae_analyze_sae_absolute_tn_waf.py`, `tests/test_sae_plot_sae_dynamics.py`, and relevant plotting regressions.

The logical `evaluation` path is a symlink to
`/net/libre/camelot/chaopeng.ji/MyModel/evaluation`. Use the resolved target
paths with `apply_patch`; do not replace the symlink.

### Task 1: Add the box-mean divergence contract

**Files:**
- Modify: `tests/test_sae_plot_sae_absolute_tn_waf.py`
- Modify: resolved `evaluation/sae/plot_sae_absolute_tn_waf.py:90-132`

- [ ] **Step 1: Write failing weighted-mean tests**

Add:

```python
def test_box_mean_divergence_is_cosine_weighted_and_skips_nan() -> None:
    rows, _ = plot_waf.select_rows(_daily().isel(init=0))
    field = rows["waf_divergence"].copy(data=np.full(
        rows["waf_divergence"].shape, np.nan
    ))
    field.loc[{"latitude": 45.0,
               "longitude": [0.0, 20.0, 40.0, 60.0]}] = 1.0e-5
    field.loc[{"latitude": 65.0,
               "longitude": [0.0, 20.0, 40.0, 60.0]}] = 3.0e-5
    field.loc[{"source": "analysis", "lead_day": 1,
               "latitude": 65.0, "longitude": 60.0}] = np.nan
    rows["waf_divergence"] = field

    result = plot_waf.box_mean_divergence(rows)

    subset = field.sel(longitude=[0.0, 20.0, 40.0, 60.0],
                       latitude=[45.0, 65.0])
    weights = np.cos(np.deg2rad(subset["latitude"]))
    expected = subset.weighted(weights).mean(
        ("latitude", "longitude"), skipna=True
    )
    xr.testing.assert_allclose(result, expected)


def test_box_mean_divergence_rejects_an_all_nan_series() -> None:
    rows, _ = plot_waf.select_rows(_daily().isel(init=0))
    rows["waf_divergence"].loc[{"source": "analysis"}] = np.nan

    with pytest.raises(ValueError, match="no finite box mean"):
        plot_waf.box_mean_divergence(rows)
```

- [ ] **Step 2: Run the tests and verify RED**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_plot_sae_absolute_tn_waf.py \
  -k 'box_mean_divergence' -q --no-cov
```

Expected: both tests fail because `box_mean_divergence` does not exist.

- [ ] **Step 3: Implement the weighted mean**

Add:

```python
def box_mean_divergence(
        data: xr.Dataset,
        box: tuple[float, float, float, float] = BLOCKING_BOX,
) -> xr.DataArray:
    """Cosine-latitude-weighted divergence mean inside the map box."""
    field = data["waf_divergence"]
    west, east, south, north = map(float, box)
    lon = np.asarray(field["longitude"], dtype=float)
    lat = np.asarray(field["latitude"], dtype=float)
    lon_index = np.flatnonzero((lon >= west) & (lon <= east))
    lat_index = np.flatnonzero((lat >= south) & (lat <= north))
    if not lon_index.size or not lat_index.size:
        raise ValueError(f"The divergence grid does not cover box {box}.")
    subset = field.isel(longitude=lon_index, latitude=lat_index)
    weights = xr.DataArray(
        np.cos(np.deg2rad(subset["latitude"])),
        dims="latitude", coords={"latitude": subset["latitude"]},
    )
    result = subset.weighted(weights).mean(
        ("latitude", "longitude"), skipna=True
    )
    if not bool(np.isfinite(result).all()):
        raise ValueError("At least one source/lead has no finite box mean.")
    result.name = "box_mean_waf_divergence"
    result.attrs = {
        "units": "m s-2",
        "box": "0-60 E, 35-85 N",
        "weighting": "cosine latitude over finite cells",
    }
    return result
```

- [ ] **Step 4: Run the weighted-mean tests and verify GREEN**

Run the Step 2 command. Expected: two tests pass.

### Task 2: Define the 6+1 regional-series layout and source style

**Files:**
- Modify: `tests/test_sae_plot_sae_absolute_tn_waf.py`
- Modify: resolved `evaluation/sae/plot_sae_absolute_tn_waf.py:34-195`

- [ ] **Step 1: Write a failing layout test**

Replace the current layout test with assertions that retain the map/colorbar
contract and add the series/legend contract:

```python
def test_layout_has_maps_six_column_series_and_column7_legend() -> None:
    layout = plot_waf.figure_layout()

    assert len(layout["panels"]) == 3
    assert all(len(row) == 7 for row in layout["panels"])
    columns = layout["panels"][2]
    series = layout["series"]
    legend = layout["legend"]
    assert series[0] == pytest.approx(columns[0][0])
    assert series[0] + series[2] == pytest.approx(
        columns[5][0] + columns[5][2]
    )
    assert legend[0] == pytest.approx(columns[6][0])
    assert legend[2] == pytest.approx(columns[6][2])
    assert legend[1:] == pytest.approx(
        (series[1], columns[6][2], series[3])
    )
    assert series[3] == pytest.approx(
        2.0 * layout["panel_height"] + plot_waf.ROW_GAP_IN
    )
    map_bottom = columns[0][1]
    assert map_bottom > series[1] + series[3]
    bar = layout["colorbar"]
    assert bar[1] == pytest.approx(map_bottom)
```

- [ ] **Step 2: Write failing source-style and label tests**

Add:

```python
def test_series_styles_match_response_overview_palette() -> None:
    rows, gamma = plot_waf.select_rows(_daily().isel(init=0))
    styles = plot_waf.series_styles(rows, gamma)

    assert styles["analysis"] == {
        "label": "ERA5", "color": "#000000", "linestyle": "--"
    }
    assert styles["original"] == {
        "label": "Original", "color": "#0072B2", "linestyle": "-"
    }
    assert styles["swap,gamma=0.1"] == {
        "label": r"$\gamma$ = 0.1", "color": "#E69F00",
        "linestyle": "-",
    }
```

- [ ] **Step 3: Run the layout/style tests and verify RED**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_plot_sae_absolute_tn_waf.py \
  -k 'layout_has or series_styles' -q --no-cov
```

Expected: missing `series`, `legend`, and `series_styles` failures.

- [ ] **Step 4: Add layout and series constants**

Add:

```python
MAP_TO_SERIES_GAP_IN = 1.15
SERIES_BOTTOM_IN = 1.45
SERIES_LINE_WIDTH = 3.5
SERIES_MARKER_SIZE = 10.0
SERIES_MARKER_EDGE = 1.8
SERIES_AXIS_WIDTH = 1.5
SERIES_SCALE = 1.0e5
MAP_FRAME_WIDTH = 1.5
MAP_BOX_WIDTH = 2.0
```

Extend `FONTS` with `series=23.0`, `series_label=23.0`, and `legend=22.0`.

- [ ] **Step 5: Refactor `figure_layout`**

Set:

```python
series_height = 2.0 * panel_height + ROW_GAP_IN
series = (
    columns[0], SERIES_BOTTOM_IN,
    columns[5] + PANEL_WIDTH_IN - columns[0], series_height,
)
legend = (columns[6], SERIES_BOTTOM_IN, PANEL_WIDTH_IN, series_height)
map_bottom = SERIES_BOTTOM_IN + series_height + MAP_TO_SERIES_GAP_IN
lows = [map_bottom + (2 - row) * (panel_height + ROW_GAP_IN)
        for row in range(3)]
```

Return `series` and `legend` in the layout. Keep the colorbar from the bottom
of map row 3 to the top of map row 1.

- [ ] **Step 6: Add `series_styles`**

```python
def series_styles(data: xr.Dataset, gamma: float) -> dict[str, dict[str, str]]:
    sources = [str(value) for value in data["source"].values]
    colors = jet._source_colors(sources)
    labels = {
        calculator.ANALYSIS: "ERA5",
        calculator.ORIGINAL: "Original",
        sources[2]: rf"$\gamma$ = {gamma:g}",
    }
    return {
        source: {
            "label": labels[source],
            "color": colors[source],
            "linestyle": "--" if source == calculator.ANALYSIS else "-",
        }
        for source in sources
    }
```

- [ ] **Step 7: Run the Step 3 command and verify GREEN**

Expected: layout and style tests pass.

### Task 3: Draw the regional series and gamma-only row label

**Files:**
- Modify: `tests/test_sae_plot_sae_absolute_tn_waf.py`
- Modify: resolved `evaluation/sae/plot_sae_absolute_tn_waf.py:15-305`

- [ ] **Step 1: Extend the render test before implementation**

Update the existing render test to assert:

```python
maps = [axis for axis in figure.axes if getattr(axis, "_waf_map", False)]
series = [axis for axis in figure.axes if getattr(axis, "_waf_series", False)]
legends = [axis for axis in figure.axes if getattr(axis, "_waf_legend", False)]
assert len(maps) == 21
assert len(series) == 1
assert len(legends) == 1
assert len(figure.axes) == 24
assert [text.get_text() for text in figure.texts].count("Steered") == 0
assert any(r"$\gamma$ = 0.1" == text.get_text()
           for text in figure.texts)
assert [line.get_color() for line in series[0].lines if line.get_marker() == "o"] == [
    "#000000", "#0072B2", "#E69F00"
]
```

- [ ] **Step 2: Run the render test and verify RED**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_plot_sae_absolute_tn_waf.py::test_draw_figure_has_21_maps_and_one_colorbar \
  -q --no-cov
```

Expected: no series/legend axes and 22 rather than 24 axes.

- [ ] **Step 3: Add imports and `_draw_regional_series`**

Import `Line2D` and `MaxNLocator`. Add:

```python
def _draw_regional_series(
        figure: plt.Figure,
        layout: dict,
        data: xr.Dataset,
        gamma: float,
) -> tuple[plt.Axes, plt.Axes]:
    size = layout["size"]
    axis = figure.add_axes(_inch_rect(layout["series"], size))
    legend_axis = figure.add_axes(_inch_rect(layout["legend"], size))
    means = box_mean_divergence(data) * SERIES_SCALE
    styles = series_styles(data, gamma)
    leads = np.asarray(means["lead_day"], dtype=float)
    handles = []
    for source, style in styles.items():
        axis.plot(
            leads, np.asarray(means.sel(source=source)),
            color=style["color"], linestyle=style["linestyle"],
            linewidth=SERIES_LINE_WIDTH, marker="o",
            markersize=SERIES_MARKER_SIZE,
            markeredgewidth=SERIES_MARKER_EDGE,
            markerfacecolor=style["color"], zorder=3,
        )
        handles.append(Line2D(
            [], [], color=style["color"], linestyle=style["linestyle"],
            linewidth=SERIES_LINE_WIDTH, marker="o",
            markersize=SERIES_MARKER_SIZE, label=style["label"],
        ))
    axis.axhline(0.0, color="#777777", linewidth=1.4, zorder=1)
    axis.grid(color="#e4e3df", linewidth=1.0, zorder=0)
    axis.set_xticks(LEAD_DAYS)
    axis.set_xlim(0.7, 7.3)
    axis.set_xlabel("Lead day", fontsize=FONTS["series_label"])
    axis.set_ylabel(
        r"Box-mean $\nabla_h\!\cdot\mathbf{W}$ "
        r"($10^{-5}$ m s$^{-2}$)",
        fontsize=FONTS["series_label"],
    )
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.tick_params(labelsize=FONTS["series"], width=SERIES_AXIS_WIDTH)
    for spine in axis.spines.values():
        spine.set_linewidth(SERIES_AXIS_WIDTH)
    legend_axis.axis("off")
    legend_axis.legend(
        handles=handles, loc="center left", frameon=False,
        fontsize=FONTS["legend"], handlelength=2.4,
    )
    axis._waf_series = True
    legend_axis._waf_legend = True
    return axis, legend_axis
```

- [ ] **Step 4: Integrate the series and change the row label**

In `draw_figure`, call `_draw_regional_series` after the map colorbar. Replace
the row-label tuple with:

```python
("ERA5", "Original", rf"$\gamma$ = {gamma:g}")
```

Keep the quiver key in the reserved map-to-series gap.

- [ ] **Step 5: Run the render test and full WAF plot tests**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_plot_sae_absolute_tn_waf.py -q --no-cov
```

Expected: all WAF plot tests pass.

### Task 4: Make rectangular map outlines explicitly identical

**Files:**
- Modify: `tests/test_sae_plot_sae_absolute_tn_waf.py`
- Modify: resolved `evaluation/sae/plot_european_blocking_z500_composites.py:1929-1965`
- Modify: resolved `evaluation/sae/plot_sae_absolute_tn_waf.py:245-252`
- Modify: resolved `evaluation/sae/plot_sae_response_overview.py:190-220,755-765`

- [ ] **Step 1: Write a failing shared-decorator width test**

Add:

```python
def test_rectangular_map_decorator_accepts_explicit_common_widths(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(plot_waf.composites.blocking, "HAS_CARTOPY", False)
    figure, axis = plt.subplots()
    plot_waf.composites._decorate_panel(
        axis, (-80.0, 80.0, 20.0, 85.0), plot_waf.BLOCKING_BOX,
        ([-40.0, 0.0, 40.0], [40.0, 60.0, 80.0]), True, True,
        frame_width=1.5, box_width=2.0,
    )

    assert all(spine.get_linewidth() == pytest.approx(1.5)
               for spine in axis.spines.values())
    assert axis.patches[-1].get_linewidth() == pytest.approx(2.0)
    plt.close(figure)
```

Also assert:

```python
assert plot_waf.MAP_FRAME_WIDTH == plot_waf.overview.MAP_FRAME_WIDTH == 1.5
assert plot_waf.MAP_BOX_WIDTH == plot_waf.overview.MAP_BOX_WIDTH == 2.0
```

- [ ] **Step 2: Run the width test and verify RED**

Expected: `_decorate_panel` rejects the new keyword arguments and overview
does not expose the constants.

- [ ] **Step 3: Extend the shared decorator**

Add optional parameters after `font_size`:

```python
frame_width: float | None = None,
box_width: float = 2.0,
```

Use `box_width` for the rectangle. If `frame_width is not None`, set every
axis spine to that width after decorating the panel. Existing callers retain
their current defaults.

- [ ] **Step 4: Pass identical widths from both scripts**

Define `MAP_FRAME_WIDTH = 1.5` and `MAP_BOX_WIDTH = 2.0` in both plotters. Pass
them as keyword arguments in the WAF map loop and the rectangular `_map_row`
path of `plot_sae_response_overview`. Do not change `_polar_decorate`.

- [ ] **Step 5: Run the focused width and plot tests**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_plot_sae_absolute_tn_waf.py \
  tests/test_sae_plot_sae_dynamics.py \
  -q --no-cov
```

Expected: zero failures.

### Task 5: Production-data preview and final regression

**Files:**
- Verify all files in the file map.

- [ ] **Step 1: Compile the changed Python files**

```bash
PYTHONPYCACHEPREFIX=/tmp/mymodel-pycache \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m py_compile \
  /net/libre/camelot/chaopeng.ji/MyModel/evaluation/sae/plot_sae_absolute_tn_waf.py \
  /net/libre/camelot/chaopeng.ji/MyModel/evaluation/sae/plot_sae_response_overview.py \
  /net/libre/camelot/chaopeng.ji/MyModel/evaluation/sae/plot_european_blocking_z500_composites.py \
  tests/test_sae_plot_sae_absolute_tn_waf.py
```

Expected: exit code 0.

- [ ] **Step 2: Render one real spectral-WAF preview in `/tmp`**

Use the already generated one-event spectral daily file:

```bash
MPLCONFIGDIR=/tmp/mymodel-mplconfig OMP_NUM_THREADS=1 \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m \
  evaluation.sae.plot_sae_absolute_tn_waf \
  --init-group blocking --n-top 10 --inits 2021-05-29 \
  --input-dir /tmp/tn-waf-spectral-smoke-20261117 \
  --output-dir /tmp/tn-waf-regional-series-preview \
  --overwrite
```

Inspect the PNG for: no overlap, gamma-only third row, six-column line plot,
seventh-column legend, aligned map colorbar, readable series labels, and a
quiver key that stays outside both data areas.

- [ ] **Step 3: Run the full related regression suite**

```bash
OMP_NUM_THREADS=1 \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_export_sae_dynamics_6hourly.py \
  tests/test_sae_analyze_sae_absolute_tn_waf.py \
  tests/test_sae_plot_sae_absolute_tn_waf.py \
  tests/test_sae_analyze_sae_tn_waf.py \
  tests/test_sae_plot_sae_dynamics.py \
  -q --no-cov
```

Expected: zero failures. Report existing xarray/netCDF warnings separately.

- [ ] **Step 4: Run formatting and workspace checks**

```bash
rg -n "[[:blank:]]+$" \
  /net/libre/camelot/chaopeng.ji/MyModel/evaluation/sae/plot_sae_absolute_tn_waf.py \
  /net/libre/camelot/chaopeng.ji/MyModel/evaluation/sae/plot_sae_response_overview.py \
  /net/libre/camelot/chaopeng.ji/MyModel/evaluation/sae/plot_european_blocking_z500_composites.py \
  tests/test_sae_plot_sae_absolute_tn_waf.py

git status --short
```

Expected: no trailing whitespace. Preserve all unrelated user changes; do not
stage, restore, delete, or overwrite them.
