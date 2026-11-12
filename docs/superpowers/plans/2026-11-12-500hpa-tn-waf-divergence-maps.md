# 500 hPa TN-WAF Divergence Maps Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the 300 hPa TN-WAF analysis with a scientifically consistent 500 hPa-only pipeline and generate publication-readable `waf_maps.png` figures with flux arrows and divergence shading.

**Architecture:** The analysis module owns pressure-level semantics, NetCDF/CSV schema, and pointwise response fields. The independent validation module mirrors the 500 hPa calculation without importing stored answers. The plotting module consumes the new schema, computes run-wide symmetric divergence scales, and uses a dedicated GridSpec colour-bar column for exact alignment.

**Tech Stack:** Python 3.12, NumPy, xarray, pandas, matplotlib, pytest; existing spherical finite-difference and map helpers.

---

## File map

- Modify `evaluation/sae/analyze_sae_tn_waf.py`: 500 hPa calculation, names,
  metadata, regional table, and response divergence.
- Modify `evaluation/sae/validate_sae_dynamics.py`: independent 500 hPa WAF
  reconstruction and schema validation.
- Modify `evaluation/sae/plot_sae_dynamics.py`: 500 hPa inputs, divergence
  scales, publication typography, GridSpec layout, and colour bars.
- Create `tests/test_sae_analyze_sae_tn_waf.py`: analysis-level regression tests.
- Modify `tests/test_sae_plot_sae_dynamics.py`: plot contract and layout tests.
- Preserve `evaluation/sae/export_sae_dynamics_6hourly.py`: it already exports
  `z500`, `u500`, and `v500`.

`evaluation` is a symbolic link to an external analysis tree, so production
edits are not tracked by the workspace Git index. Tests and documentation are
tracked in the workspace; production edits must be verified directly and
reported explicitly.

### Task 1: Lock the analysis to the 500 hPa schema

**Files:**
- Create: `tests/test_sae_analyze_sae_tn_waf.py`
- Modify: `evaluation/sae/analyze_sae_tn_waf.py:8-215`
- Modify: `evaluation/sae/analyze_sae_tn_waf.py:645-807`

- [ ] **Step 1: Write the failing pressure/schema test**

```python
from evaluation.sae import analyze_sae_tn_waf as waf


def test_analysis_contract_is_500hpa_only() -> None:
    assert waf.LEVEL_HPA == 500.0
    assert waf.INPUT_FIELDS == {"z500": "z", "u500": "u", "v500": "v"}
    assert waf.OUTPUT_FILE == "tn_waf_500hpa.nc"
    assert waf.SMOOTH_FILE == "tn_waf_500hpa_smooth24h.nc"
    assert waf.REGIONAL_FILE == "tn_waf_500hpa_regional.csv"
    assert waf.CHECK_FILE == "tn_waf_500hpa_checks.json"
```

- [ ] **Step 2: Run the test and verify RED**

Run:

```bash
MPLCONFIGDIR=/tmp/codex-mplconfig \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov \
  tests/test_sae_analyze_sae_tn_waf.py::test_analysis_contract_is_500hpa_only
```

Expected: FAIL because the current constants still name 300 hPa.

- [ ] **Step 3: Change the level, inputs, and output names**

Use these exact constants:

```python
LEVEL_HPA = 500.0
INPUT_FIELDS = {"z500": "z", "u500": "u", "v500": "v"}
OUTPUT_FILE = "tn_waf_500hpa.nc"
SMOOTH_FILE = "tn_waf_500hpa_smooth24h.nc"
REGIONAL_FILE = "tn_waf_500hpa_regional.csv"
CHECK_FILE = "tn_waf_500hpa_checks.json"
```

Mechanically and semantically replace `z300/u300/v300` with
`z500/u500/v500` throughout docstrings, field attributes, load/background
logic, input checks, and global metadata. Keep `pressure_hpa / 1000` in
`tn_waf`; do not hard-code 0.5 inside the formula.

- [ ] **Step 4: Run the focused contract test and syntax check**

Run the Step 2 pytest command again, then:

```bash
PYTHONPYCACHEPREFIX=/tmp/codex-pycache \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m py_compile evaluation/sae/analyze_sae_tn_waf.py
```

Expected: PASS and exit code 0.

- [ ] **Step 5: Commit the tracked regression test**

```bash
git add tests/test_sae_analyze_sae_tn_waf.py
git commit -m "test: lock TN-WAF analysis to 500 hPa"
```

### Task 2: Add pointwise WAF-divergence response and 500 hPa fields

**Files:**
- Modify: `tests/test_sae_analyze_sae_tn_waf.py`
- Modify: `evaluation/sae/analyze_sae_tn_waf.py:838-999`
- Modify: `evaluation/sae/analyze_sae_tn_waf.py:1183-1426`

- [ ] **Step 1: Add a synthetic field helper and failing response test**

```python
import argparse
import numpy as np
import pandas as pd
import xarray as xr


def _synthetic_fields():
    lat = np.array([20.0, 30.0, 40.0, 50.0, 60.0])
    lon = np.array([0.0, 90.0, 180.0, 270.0])
    init = pd.DatetimeIndex(["2020-01-01"])
    coords = {"init": init, "source": ["analysis", "original",
              "swap,gamma=0.1"], "time": [0], "latitude": lat,
              "longitude": lon}
    phi, lam = np.meshgrid(np.radians(lat), np.radians(lon), indexing="ij")
    wave = 80.0 * np.cos(2.0 * lam + phi)
    values = np.stack([wave, wave + 5.0, 1.2 * wave + 8.0])[None, :, None]
    z500 = xr.DataArray(values, dims=("init", "source", "time",
                            "latitude", "longitude"), coords=coords)
    background = xr.Dataset({
        "z500_clim": xr.full_like(z500.isel(source=0, drop=True), 5600.0),
        "u500_clim": xr.full_like(z500.isel(source=0, drop=True), 15.0),
        "v500_clim": xr.full_like(z500.isel(source=0, drop=True), 5.0),
    })
    args = argparse.Namespace(min_wind=5.0, band_lats=[20.0, 80.0],
                              boundary="nan")
    return z500, background, args


def test_compute_fields_stores_pointwise_divergence_response() -> None:
    z500, background, args = _synthetic_fields()
    fields = waf.compute_waf_fields(z500, background, args)
    assert "z500_prime" in fields
    assert "delta_z500" in fields
    assert "delta_waf_divergence" in fields
    expected = (fields["waf_divergence"].sel(source="swap,gamma=0.1")
                - fields["waf_divergence"].sel(source="original"))
    xr.testing.assert_allclose(
        fields["delta_waf_divergence"].sel(source="swap,gamma=0.1"),
        expected,
    )
```

- [ ] **Step 2: Run the response test and verify RED**

Expected: FAIL because the current dataset has no
`delta_waf_divergence` and still exposes Z300 names.

- [ ] **Step 3: Implement the response field and semantic renames**

In `FIELD_ATTRS`, use:

```python
"z500_prime": ("m", "500 hPa geopotential height anomaly from the common ERA5 climatology"),
"delta_waf_divergence": ("m s-2", "waf_divergence(steered) - waf_divergence(original)"),
"delta_z500": ("m", "z500(steered) - z500(original)"),
```

Build all four responses in one loop:

```python
for name, base in (
    ("delta_waf_x", "waf_x"),
    ("delta_waf_y", "waf_y"),
    ("delta_waf_divergence", "waf_divergence"),
    ("delta_waf_convergence", "waf_convergence"),
):
    fields[name] = _response(fields[base])
fields["delta_z500"] = _response(z500)
```

Update `_check_fields` to require the new response identity. Update regional
columns to `mean_z500_prime`, `mean_delta_z500`, and add
`delta_mean_waf_divergence`. Update all report keys and metadata from Z300 to
Z500.

- [ ] **Step 4: Run all analysis tests**

```bash
MPLCONFIGDIR=/tmp/codex-mplconfig \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov tests/test_sae_analyze_sae_tn_waf.py
```

Expected: all tests PASS.

- [ ] **Step 5: Commit the tracked response tests**

```bash
git add tests/test_sae_analyze_sae_tn_waf.py
git commit -m "test: cover 500 hPa WAF divergence response"
```

### Task 3: Update the independent validator to 500 hPa

**Files:**
- Modify: `tests/test_sae_analyze_sae_tn_waf.py`
- Modify: `evaluation/sae/validate_sae_dynamics.py:752-816`
- Modify: `evaluation/sae/validate_sae_dynamics.py:1192-1220`
- Modify: `evaluation/sae/validate_sae_dynamics.py:1521-1541`

- [ ] **Step 1: Add a failing independent plane-wave check**

```python
from evaluation.sae import validate_sae_dynamics as validation


def test_validator_plane_wave_matches_500hpa_analysis() -> None:
    lat, lon = validation._regular_grid(5.0)
    assert validation._plane_wave_error((lat, lon), 3, 2) < 0.01
```

Run it after Task 1. Expected: FAIL because the validator's analytic
coefficient remains 0.3 while `waf.tn_waf` now defaults to 500 hPa.

- [ ] **Step 2: Replace validator fields and coefficient**

In `_waf_checks`, validate:

```python
pressure = float(attrs.get("pressure_normalised_p", 0.5))
...
("delta_waf_divergence", "waf_divergence"),
("delta_z500", None)), dyn["z500"])
z_prime = data["z500_prime"].values
recovered = dyn["z500"].values - z_prime
clim = data["z500_clim"].values[None]
```

In the resolution comparison, use Z500 consistently for fine and coarse TN
flux. In `_plane_wave_error`, replace the literal `0.3` with
`waf.LEVEL_HPA / waf.REFERENCE_PRESSURE_HPA`.

- [ ] **Step 3: Run the validator test and analysis tests**

Expected: all PASS.

- [ ] **Step 4: Commit the tracked validator regression test**

```bash
git add tests/test_sae_analyze_sae_tn_waf.py
git commit -m "test: validate independent 500 hPa TN flux"
```

### Task 4: Switch plotting inputs and scales to divergence

**Files:**
- Modify: `tests/test_sae_plot_sae_dynamics.py`
- Modify: `evaluation/sae/plot_sae_dynamics.py:8-180`
- Modify: `evaluation/sae/plot_sae_dynamics.py:381-529`
- Modify: `evaluation/sae/plot_sae_dynamics.py:532-632`

- [ ] **Step 1: Add failing plot-contract tests**

```python
def test_waf_map_contract_uses_500hpa_divergence() -> None:
    assert "waf_divergence" in dynamics.WAF_MAP_FIELDS
    assert "delta_waf_divergence" in dynamics.WAF_MAP_FIELDS
    assert "z300_prime" not in dynamics.LIMIT_NAMES
    assert "waf_divergence" in dynamics.LIMIT_NAMES
    assert "delta_waf_divergence" in dynamics.LIMIT_NAMES


def test_map_typography_is_publication_scale() -> None:
    assert dynamics.MAP_STYLE["font.size"] >= 18.0
    assert dynamics.MAP_STYLE["axes.titlesize"] >= 20.0
    assert dynamics.MAP_STYLE["figure.titlesize"] >= 22.0
    assert dynamics.MAP_TICK_SIZE >= 16.0
```

Expected: FAIL because the current plot contract uses Z300 shading and
11-14 pt master typography.

- [ ] **Step 2: Add explicit scale constants and required fields**

```python
WAF_DIVERGENCE_SCALE = 1.0e5
WAF_DIVERGENCE_UNITS = r"$10^{-5}$ m s$^{-2}$"
WAF_MAP_FIELDS = (
    "waf_x", "waf_y", "delta_waf_x", "delta_waf_y",
    "waf_divergence", "delta_waf_divergence", "weak_background_wind",
)
LIMIT_NAMES = (
    "waf_divergence", "delta_waf_divergence", "delta_z500",
    "delta_zeta", "delta_t_zeta", "delta_adv_zeta", "delta_str_zeta",
    "adv_parts", "hovmoller", "waf_key", "delta_waf_key",
)
```

Update `case_fields` to require the 500 hPa WAF schema. In `compute_limits`,
compute the two WAF divergence limits after multiplying by
`WAF_DIVERGENCE_SCALE`.

- [ ] **Step 3: Change WAF map shading**

Use:

```python
shade_name = ("delta_waf_divergence" if key == RESPONSE
              else "waf_divergence")
shade = one[shade_name] * WAF_DIVERGENCE_SCALE
```

Keep the vector selection by the same `prefix` logic. Change titles, colour-bar
labels, and notes from Z300 anomaly to 500 hPa TN-flux divergence.

- [ ] **Step 4: Run plot-contract tests**

Expected: PASS.

- [ ] **Step 5: Commit tracked plotting-contract tests**

```bash
git add tests/test_sae_plot_sae_dynamics.py
git commit -m "test: require divergence-shaded WAF maps"
```

### Task 5: Implement exact colour-bar alignment and publication layout

**Files:**
- Modify: `tests/test_sae_plot_sae_dynamics.py`
- Modify: `evaluation/sae/plot_sae_dynamics.py:532-632`
- Modify: `evaluation/sae/plot_sae_dynamics.py:1493-1576`

- [ ] **Step 1: Add failing boundary-tick and layout tests**

```python
def test_colorbar_ticks_are_contour_boundaries() -> None:
    levels = dynamics._levels(7.3)
    ticks = dynamics._colorbar_ticks(levels)
    assert ticks[0] == levels[0]
    assert ticks[-1] == levels[-1]
    assert 0.0 in ticks
    assert set(ticks) <= set(levels)


def test_waf_colorbars_match_their_row_blocks() -> None:
    figure, axes, bars = dynamics._waf_map_figure(
        4, 4, dynamics.DEFAULT_MAP_REGION,
    )
    try:
        figure.canvas.draw()
        absolute = bars["absolute"].get_position()
        response = bars["response"].get_position()
        assert absolute.y1 == pytest.approx(axes[0, 0].get_position().y1)
        assert absolute.y0 == pytest.approx(axes[2, 0].get_position().y0)
        assert response.y1 == pytest.approx(axes[3, 0].get_position().y1)
        assert response.y0 == pytest.approx(axes[3, 0].get_position().y0)
    finally:
        plt.close(figure)
```

Expected: FAIL because these helpers do not yet exist.

- [ ] **Step 2: Implement exact boundary ticks**

```python
def _colorbar_ticks(levels: np.ndarray, count: int = 5) -> np.ndarray:
    values = np.asarray(levels, dtype=float)
    indices = np.unique(np.rint(np.linspace(0, len(values) - 1, count)).astype(int))
    zero = np.flatnonzero(np.isclose(values, 0.0))
    if zero.size:
        indices = np.unique(np.append(indices, zero[0]))
    return values[indices]
```

- [ ] **Step 3: Implement the dedicated WAF GridSpec**

Create `_waf_map_figure` with a four-column map grid plus one colour-bar
column. Use `gs[:3, -1]` for the absolute colour bar and `gs[3, -1]` for the
response colour bar. Return the two caxes in a dictionary. Do not pass `shrink`
or `pad` when a `cax` is supplied.

Use a master width near 19 inches, a height derived from the geographic aspect
near 7 inches, and large master typography:

```python
MAP_PANEL_WIDTH_IN = 4.2
MAP_TICK_SIZE = 18.0
MAP_STYLE = {
    **figures.COMPARISON_STYLE,
    "font.size": 20.0,
    "axes.titlesize": 22.0,
    "axes.labelsize": 20.0,
    "xtick.labelsize": 18.0,
    "ytick.labelsize": 18.0,
    "legend.fontsize": 18.0,
    "figure.titlesize": 24.0,
    "hatch.color": "#7d7c78",
    "hatch.linewidth": 0.8,
}
```

- [ ] **Step 4: Draw colour bars on exact axes**

Call:

```python
bar = figure.colorbar(
    mesh, cax=cax, boundaries=levels, ticks=_colorbar_ticks(levels),
    spacing="uniform", drawedges=True,
)
```

Use `bar.ax.tick_params(labelsize=...)` and a label size consistent with the
master typography. Keep the divider lines thin enough not to dominate.

- [ ] **Step 5: Left-align the title and remove the bottom line**

Use `figure.suptitle(title, x=figure.subplotpars.left, ha="left")`. Delete the
`figure.supxlabel(...)` call from `plot_waf_maps`; do not replace it with
another bottom annotation. Keep concise arrow keys only.

- [ ] **Step 6: Run focused layout tests**

```bash
MPLCONFIGDIR=/tmp/codex-mplconfig \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov tests/test_sae_plot_sae_dynamics.py
```

Expected: all PASS.

- [ ] **Step 7: Commit the tracked layout tests**

```bash
git add tests/test_sae_plot_sae_dynamics.py
git commit -m "test: cover publication WAF map layout"
```

### Task 6: Verify, recompute, regenerate, and visually audit

**Files:**
- Read/write generated files under the selected run's `sae_dynamics/`
- Verify: all three modified production modules and both focused test files

- [ ] **Step 1: Run focused tests and compile checks**

```bash
MPLCONFIGDIR=/tmp/codex-mplconfig \
PYTHONPYCACHEPREFIX=/tmp/codex-pycache \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov \
  tests/test_sae_analyze_sae_tn_waf.py \
  tests/test_sae_plot_sae_dynamics.py
```

Then compile the three modified production modules with
`PYTHONPYCACHEPREFIX=/tmp/codex-pycache`. Expected: all focused tests PASS and
all compile commands exit 0.

- [ ] **Step 2: Run the 500 hPa analysis on the non-blocking run**

```bash
MPLCONFIGDIR=/tmp/codex-mplconfig \
PYTHONPYCACHEPREFIX=/tmp/codex-pycache \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m evaluation.sae.analyze_sae_tn_waf \
  --init-group non_blocking --overwrite
```

Expected: synthetic and data checks pass; the script writes
`tn_waf_500hpa.nc`, `tn_waf_500hpa_regional.csv`, and
`tn_waf_500hpa_checks.json`. It must not modify `tn_waf_300hpa.nc`.

- [ ] **Step 3: Run the independent validator**

```bash
MPLCONFIGDIR=/tmp/codex-mplconfig \
PYTHONPYCACHEPREFIX=/tmp/codex-pycache \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m evaluation.sae.validate_sae_dynamics \
  --init-group non_blocking
```

Expected: no strict WAF validation failures. Report unrelated baseline warnings
or failures separately.

- [ ] **Step 4: Regenerate the figures**

```bash
MPLCONFIGDIR=/tmp/codex-mplconfig \
PYTHONPYCACHEPREFIX=/tmp/codex-pycache \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m evaluation.sae.plot_sae_dynamics \
  --init-group non_blocking
```

Expected: exit 0 and one nonempty `waf_maps.png` per selected initial date.

- [ ] **Step 5: Programmatic figure QA**

Check PNG dimensions and nonzero sizes. Confirm exactly two colour bars, no
`supxlabel`, a left-aligned title, colour-bar boundary ticks, and no SVG sibling.
Compare all selected cases for a consistent canvas size.

- [ ] **Step 6: Visual QA in Python-rendered output**

Open at least one generated PNG and inspect:

- title begins at the left map edge;
- row and lead labels remain readable at manuscript downscale;
- no text or arrow-key collision;
- absolute colour bar spans exactly the first three rows;
- response colour bar spans exactly the fourth row;
- tick labels meet divider lines;
- divergence fill and arrows remain distinguishable;
- no bottom explanatory sentence is present.

If visual QA reveals a layout defect, add a failing layout test before changing
production code, rerun the focused tests, regenerate, and inspect again.

- [ ] **Step 7: Final change-scope audit**

Run `git status --short`, `git diff --check`, and direct diffs for the external
`evaluation` files. Confirm unrelated user edits are untouched. Report the
tracked test commits, external production files changed, focused test results,
independent validation result, generated output paths, and any pre-existing
failure separately.
