# SAE Absolute 250 hPa T–N WAF Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Export complete 250 hPa SAE wind forecasts, calculate absolute Takaya–Nakamura wave-activity flux relative to a common 31-day-smoothed ERA5 climatology, and draw per-event plus event-mean 3 x 7 publication figures.

**Architecture:** Extend the existing 6-hourly exporter without changing existing field meanings, then add one calculation-only module and one plotting-only module. The calculator owns climatology smoothing, `windspharm` inversion, raw flux/divergence, final masking, exact daily aggregation, and NetCDF provenance; the plotter reads only the daily product.

**Tech Stack:** Python 3.12, NumPy, pandas, xarray, windspharm/pyspharm, matplotlib, cartopy, pytest.

---

## File map

- Modify `evaluation/sae/export_sae_dynamics_6hourly.py`: add `u250/v250` and retain all 32 states from 0 through 186 h.
- Modify `tests/test_sae_export_sae_dynamics_6hourly.py`: lock the new fields/time coverage and protect old fields.
- Create `evaluation/sae/analyze_sae_absolute_tn_waf.py`: calculation, validation, aggregation, provenance, and NetCDF output.
- Create `tests/test_sae_analyze_sae_absolute_tn_waf.py`: numerical and CLI tests.
- Create `evaluation/sae/plot_sae_absolute_tn_waf.py`: max-gamma selection, event mean, 3 x 7 rendering, PNG output.
- Create `tests/test_sae_plot_sae_absolute_tn_waf.py`: selection, scales, layout, and output smoke tests.

### Task 1: Export 250 hPa winds and complete Day +7 coverage

**Files:**
- Modify: `evaluation/sae/export_sae_dynamics_6hourly.py:170-195`
- Modify: `evaluation/sae/export_sae_dynamics_6hourly.py:750-810`
- Modify: `evaluation/sae/export_sae_dynamics_6hourly.py:1215-1250`
- Modify: `evaluation/sae/export_sae_dynamics_6hourly.py:1545-1590`
- Test: `tests/test_sae_export_sae_dynamics_6hourly.py`

- [ ] **Step 1: Write failing exporter contract tests**

Add:

~~~python
def test_export_contract_includes_250_hpa_and_complete_day7():
    assert export.N_EXPORT_STATES == 32
    assert export.covered_lead_days(32, 6, "daily-mean") == 7
    assert export.FIELDS["u250"] == ("u", 250.0)
    assert export.FIELDS["v250"] == ("v", 250.0)
    old = {"z300", "u300", "v300", "z500", "u500", "v500",
           "z600", "u600", "v600", "z700", "u700", "v700"}
    assert old <= set(export.FIELDS)
    times = export.export_times(INIT, export.N_EXPORT_STATES)
    assert times[-1] == INIT + pd.Timedelta(hours=186)
~~~

In the synthetic end-to-end export test add:

~~~python
assert data.sizes["time"] == 32
np.testing.assert_array_equal(data["lead_hours"], np.arange(32) * 6)
assert int(data["lead_hours"].isel(time=-1)) == 186
for name in ("u250", "v250"):
    assert data[name].dims == export.EXPORT_DIMS
    assert data[name].attrs["pressure_level_hpa"] == 250.0
    assert data[name].attrs["units"] == "m s-1"
~~~

- [ ] **Step 2: Run the exporter test and observe the expected failure**

Run:

~~~bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_export_sae_dynamics_6hourly.py -q
~~~

Expected: failures show 29 states and missing `u250/v250`.

- [ ] **Step 3: Extend exporter constants and fields**

Use:

~~~python
EXPORT_STEP_HOURS = 6
EXPORT_DAYS = 7
STATES_PER_DAY = 24 // EXPORT_STEP_HOURS
N_EXPORT_STATES = (EXPORT_DAYS + 1) * STATES_PER_DAY

FIELDS = {
    "u250": ("u", 250.0), "v250": ("v", 250.0),
    "z300": ("z", 300.0), "u300": ("u", 300.0), "v300": ("v", 300.0),
    "z500": ("z", 500.0), "u500": ("u", 500.0), "v500": ("v", 500.0),
    "z600": ("z", 600.0), "u600": ("u", 600.0), "v600": ("v", 600.0),
    "z700": ("z", 700.0), "u700": ("u", 700.0), "v700": ("v", 700.0),
}
~~~

Update module docs, parser description, title, and sampling metadata. Keep `HEIGHT_RANGES` unchanged because no `z250` is exported.

- [ ] **Step 4: Guard the complete time slice**

Before `build_case()` slices `full`, add:

~~~python
if full.sizes["time"] < N_EXPORT_STATES:
    raise ExportCheckError(
        f"The rollout has {full.sizes['time']} states; "
        f"{N_EXPORT_STATES} are required through lead 186 h."
    )
~~~

Let existing `_check_time_axis()` enforce 32 states and 0–186 h through the updated constant.

- [ ] **Step 5: Run exporter and existing WAF regression tests**

~~~bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_export_sae_dynamics_6hourly.py \
  tests/test_sae_analyze_sae_tn_waf.py -q
~~~

Expected: pass; the old WAF reader ignores new variables and accepts the longer axis.

- [ ] **Step 6: Commit**

~~~bash
git add evaluation/sae/export_sae_dynamics_6hourly.py \
  tests/test_sae_export_sae_dynamics_6hourly.py
git commit -m "feat: export complete 250 hPa SAE winds"
~~~

### Task 2: Implement the climatology and T–N numerical core

**Files:**
- Create: `evaluation/sae/analyze_sae_absolute_tn_waf.py`
- Create: `tests/test_sae_analyze_sae_absolute_tn_waf.py`

- [ ] **Step 1: Write failing circular-window and grid tests**

~~~python
def test_circular_31_day_mean_wraps_calendar_edges():
    field = xr.DataArray(np.arange(1.0, 367.0), dims="dayofyear",
                         coords={"dayofyear": np.arange(1, 367)})
    smoothed = absolute.circular_day_mean(field, half_window=15)
    expected = np.mean(np.r_[np.arange(352.0, 367.0),
                             np.arange(1.0, 17.0)])
    assert float(smoothed.sel(dayofyear=1)) == pytest.approx(expected)
    assert float(smoothed.sel(dayofyear=200)) == pytest.approx(200.0)
    assert smoothed.attrs["calendar_window_days"] == 31
~~~

Also test that `standardize_grid()` converts 0–360 longitude to increasing
`[-180,180)` and returns north-to-south latitude without separating paired
wind values.

- [ ] **Step 2: Run tests and observe missing-module failure**

~~~bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_analyze_sae_absolute_tn_waf.py -q
~~~

Expected: collection fails because the module does not exist.

- [ ] **Step 3: Add constants, dependency gate, and circular mean**

~~~python
LEVEL_HPA = 250.0
PRESSURE_FACTOR = LEVEL_HPA / 1000.0
EARTH_RADIUS_M = 6.371e6
CLIM_HALF_WINDOW = 15
CLIM_WINDOW_DAYS = 31
MIN_BACKGROUND_SPEED = 5.0
MIN_LATITUDE = 15.0
LEAD_DAYS = tuple(range(1, 8))
OUTPUT_SUBDIR = "tn_waf_250hpa_absolute"
SIX_HOURLY_FILE = "tn_waf_250hpa_absolute_6hourly.nc"
DAILY_FILE = "tn_waf_250hpa_absolute_daily.nc"
INPUT_FIELDS = {"u250": "u", "v250": "v"}

try:
    from windspharm.standard import VectorWind
except (ImportError, OSError) as error:
    VectorWind = None
    WINDSPHARM_IMPORT_ERROR = error
else:
    WINDSPHARM_IMPORT_ERROR = None

def require_windspharm() -> None:
    if VectorWind is None:
        raise RuntimeError(
            "windspharm is required; install windspharm and pyspharm "
            "in the MyModel environment."
        ) from WINDSPHARM_IMPORT_ERROR

def circular_day_mean(field: xr.DataArray, half_window: int = 15) -> xr.DataArray:
    days = np.asarray(field["dayofyear"].values)
    if not np.array_equal(days, np.arange(1, 367)):
        raise ValueError("The climatology must hold dayofyear 1-366 once each.")
    offsets = tuple(range(-int(half_window), int(half_window) + 1))
    mean = sum(field.roll(dayofyear=offset, roll_coords=False)
               for offset in offsets) / len(offsets)
    mean.attrs = {**field.attrs, "calendar_window_days": len(offsets),
                  "calendar_window": "circular +/-15 calendar days"}
    return mean
~~~

- [ ] **Step 4: Write failing streamfunction, derivative, and mask-order tests**

Monkeypatch `VectorWind` with a deterministic stub to verify reshaping.
On a global 32 x 64 grid set background wind to 20 m/s except at one point
where it is zero. Assert `raw_tn_flux()` is finite everywhere, then assert
`apply_physical_mask()` masks only the weak point and latitudes below 15 N;
an adjacent valid divergence must remain finite. Add periodic derivative tests
with `sin(longitude)` and descending-latitude tests with a field linear in
latitude radians.

- [ ] **Step 5: Implement streamfunction inversion**

~~~python
def streamfunction(u: xr.DataArray, v: xr.DataArray) -> xr.DataArray:
    require_windspharm()
    u, v = xr.align(u, v, join="exact")
    leading = [dim for dim in u.dims
               if dim not in ("latitude", "longitude")]
    su = u.stack(sample=leading).transpose("latitude", "longitude", "sample")
    sv = v.stack(sample=leading).transpose("latitude", "longitude", "sample")
    values = VectorWind(np.asarray(su), np.asarray(sv)).streamfunction()
    result = xr.DataArray(values, dims=su.dims, coords=su.coords)
    result = result.unstack("sample").transpose(*u.dims)
    result.name = "streamfunction"
    result.attrs = {"units": "m2 s-1",
                    "method": "windspharm.standard.VectorWind.streamfunction"}
    return result
~~~

- [ ] **Step 6: Implement raw spherical flux/divergence and final mask**

Implement wrapped centered longitude differences and
`np.gradient(values, latitude_radians, axis=-2)`. Use the exact `TN_flux.py`
A/B/C terms. Before converting to NumPy, broadcast the common background onto
the source dimension and restore the perturbation dimension order:

~~~python
psi_prime, u_base = xr.broadcast(psi_prime, u_clim)
_, v_base = xr.broadcast(psi_prime, v_clim)
u_base = u_base.transpose(*psi_prime.dims)
v_base = v_base.transpose(*psi_prime.dims)
~~~

Then calculate:

~~~python
speed = np.hypot(U, V)
coefficient = PRESSURE_FACTOR * cos_lat / (
    2.0 * np.maximum(speed, 1e-6)
)
waf_x = coefficient * (U * term_xx + V * term_xy)
waf_y = coefficient * (U * term_xy + V * term_yy)
divergence = (
    _d_dlon(waf_x, dlon) + _d_dlat(waf_y * cos_lat, lat_rad)
) / (EARTH_RADIUS_M * np.maximum(cos_lat, 1e-6))
~~~

Return `waf_x`, `waf_y`, and `waf_divergence` with units `m2 s-2`,
`m2 s-2`, and `m s-2`. Do not mask inside this function.

Apply the final mask separately:

~~~python
def apply_physical_mask(fields, u_clim, v_clim):
    speed = np.hypot(u_clim, v_clim)
    valid = ((speed >= MIN_BACKGROUND_SPEED)
             & (u_clim["latitude"] >= MIN_LATITUDE))
    result = fields.where(valid)
    result["background_speed"] = speed
    result["valid_mask"] = valid
    return result
~~~

Do not add an upper-latitude condition.

- [ ] **Step 7: Run numerical-core tests**

~~~bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_analyze_sae_absolute_tn_waf.py \
  -k 'circular or grid or streamfunction or derivative or mask or raw' -q
~~~

Expected: pass, including a real `windspharm` import check.

- [ ] **Step 8: Commit**

~~~bash
git add evaluation/sae/analyze_sae_absolute_tn_waf.py \
  tests/test_sae_analyze_sae_absolute_tn_waf.py
git commit -m "feat: add absolute 250 hPa TN flux core"
~~~

### Task 3: Add calculation CLI, exact daily means, and NetCDF output

**Files:**
- Modify: `evaluation/sae/analyze_sae_absolute_tn_waf.py`
- Modify: `tests/test_sae_analyze_sae_absolute_tn_waf.py`

- [ ] **Step 1: Write failing parser and daily-window tests**

~~~python
def test_parser_defaults_to_top10():
    args = absolute.build_parser().parse_args(
        ["--init-group", "non_blocking"])
    assert args.n_top == 10
    assert args.dynamics_dir is None
    assert args.climatology is None
    assert not args.overwrite

def test_daily_means_use_four_exact_times(fields):
    daily = absolute.daily_flux_means(fields)
    assert daily["lead_day"].values.tolist() == list(range(1, 8))
    assert float(daily["waf_x"].sel(lead_day=1)) == pytest.approx(33.0)
    assert float(daily["waf_x"].sel(lead_day=7)) == pytest.approx(177.0)
    assert int(daily["valid_sample_count"].sel(lead_day=7)) == 4
~~~

The fixture values equal lead hours 0–186. Delete hour 180 and assert an error
names Day +7 and the missing hour.

- [ ] **Step 2: Implement parser and run resolution**

~~~python
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Absolute 250 hPa T-N WAF relative to common ERA5 climatology."
    )
    gradient.add_run_arguments(parser)
    parser.set_defaults(n_top=dynamics_export.DEFAULT_N_TOP)
    parser.add_argument("--dynamics-dir", type=Path, default=None)
    parser.add_argument("--climatology", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser
~~~

`load_context()` calls `gradient.run_directory`, `load_run`,
`check_selection`, `select_sources`, and `select_inits`. It reads
`climatology_input` from `run_parameters.json` and preserves source order
`[analysis, original, *steered]`. Resolve the input directory as
`args.dynamics_dir or run_dir / dynamics_export.OUTPUT_SUBDIR`, and resolve the
output root as `args.output_dir or dynamics_dir / OUTPUT_SUBDIR`.

- [ ] **Step 3: Load and smooth the hourly climatological winds**

Reuse validated packed-variable selectors:

~~~python
clim = legacy_waf.load_background(
    clim_path, dynamics, sampling="hourly", z_units="auto",
    fields=INPUT_FIELDS,
)
smoothed = xr.Dataset({
    name: circular_day_mean(field, CLIM_HALF_WINDOW)
    for name, field in clim.data_vars.items()
})
background = legacy_waf.background_at(
    smoothed, dynamics["valid_time"], sampling="hourly",
)
~~~

Validate exact fields, 250 hPa attributes, units, and forecast/climatology grids
before inversion.

- [ ] **Step 4: Assemble 6-hourly and daily datasets**

~~~python
psi_clim = streamfunction(background["u250_clim"],
                          background["v250_clim"])
psi_source = streamfunction(dynamics["u250"], dynamics["v250"])
psi_prime = psi_source - psi_clim
raw = raw_tn_flux(background["u250_clim"],
                  background["v250_clim"], psi_prime)
masked = apply_physical_mask(raw, background["u250_clim"],
                             background["v250_clim"])
~~~

The 6-hourly file contains:
`streamfunction`, `climatological_streamfunction`,
`perturbation_streamfunction`, `climatological_u`,
`climatological_v`, `background_speed`, `valid_mask`, `waf_x`,
`waf_y`, and `waf_divergence`.

`daily_flux_means()` selects exact sets
`day * 24 + [0,6,12,18]`, averages masked WAF with `skipna=True`, and
counts source-independent valid samples. It saves days 1–7 and day-start valid
times.

- [ ] **Step 5: Write failing output/provenance tests**

Use temporary inputs and monkeypatch streamfunction. Assert both files,
all source names, seven days, all gamma values, 31-day metadata, 250 hPa,
and mask text. Pre-create an output and assert `FileExistsError` without
`--overwrite` before either product changes.

- [ ] **Step 6: Implement atomic writing and main**

~~~python
def main(argv: list[str] | None = None) -> tuple[Path, Path]:
    args = build_parser().parse_args(argv)
    require_windspharm()
    context = load_context(args)
    dynamics = load_dynamics(context)
    background = load_smoothed_background(context, dynamics)
    six_hourly = compute_fields(dynamics, background)
    daily = daily_flux_means(six_hourly)
    check_outputs(six_hourly, daily, context)
    return write_outputs(six_hourly, daily, context, args.overwrite)
~~~

Write sibling partial NetCDF files, close them, then replace final paths.
Record input paths/checksum, run, cases, sources/gammas, 31-day window,
pressure, equations, derivative conventions, post-divergence mask, creation
time, and git commit.

- [ ] **Step 7: Run calculation tests and compile**

~~~bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_analyze_sae_absolute_tn_waf.py -q
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m py_compile \
  evaluation/sae/analyze_sae_absolute_tn_waf.py
~~~

Expected: tests pass; compile emits no output.

- [ ] **Step 8: Commit**

~~~bash
git add evaluation/sae/analyze_sae_absolute_tn_waf.py \
  tests/test_sae_analyze_sae_absolute_tn_waf.py
git commit -m "feat: calculate absolute SAE TN wave flux"
~~~

### Task 4: Implement plotting data, max gamma, event mean, and scales

**Files:**
- Create: `evaluation/sae/plot_sae_absolute_tn_waf.py`
- Create: `tests/test_sae_plot_sae_absolute_tn_waf.py`

- [ ] **Step 1: Write failing selection and event-mean tests**

~~~python
def test_select_rows_uses_numeric_maximum_gamma(daily):
    rows, gamma = plot_waf.select_rows(daily)
    assert gamma == pytest.approx(0.1)
    assert rows["source"].values.tolist() == [
        "analysis", "original", "swap,gamma=0.1"]

def test_event_mean_averages_components(daily):
    mean = plot_waf.event_mean(daily)
    xr.testing.assert_allclose(mean["waf_x"], daily["waf_x"].mean("init"))
    xr.testing.assert_allclose(mean["waf_y"], daily["waf_y"].mean("init"))
~~~

Reject absent days, ERA5/Original, or finite steered gamma.

- [ ] **Step 2: Implement parser, loading, and row selection**

Use the calculator's run defaults, plus `--input-dir`, `--output-dir`,
`--dpi 300`, and `--overwrite`. Load the daily NetCDF, validate units and
days, select requested cases, then select `analysis`, `original`, and the
source with the numerically largest finite gamma coordinate. Resolve the input
root as
`args.input_dir or run_dir / dynamics_export.OUTPUT_SUBDIR / calculator.OUTPUT_SUBDIR`
and figures as `args.output_dir or input_root / "figures"`.

- [ ] **Step 3: Write failing shared-scale tests**

~~~python
levels, ticks = plot_waf.divergence_scale(rows)
assert levels[0] == pytest.approx(-levels[-1])
assert 0.0 in ticks
assert all(any(np.isclose(t, level) for level in levels) for t in ticks)
assert np.allclose(levels[::plot_waf.BINS_PER_TICK], ticks)
~~~

A constant 23 `m2 s-2` flux magnitude must give a rounded 20 `m2 s-2`
arrow key.

- [ ] **Step 4: Implement scale and layout helpers**

~~~python
MAP_REGION = (-80.0, 80.0, 20.0, 85.0)
BLOCKING_BOX = (0.0, 60.0, 35.0, 85.0)
LEAD_DAYS = tuple(range(1, 8))
SPREAD_PERCENTILE = 99.0
BINS_PER_TICK = 5
VECTOR_STRIDE = 2
FIGURE_NAME = "tn_waf_250hpa_absolute.png"
~~~

Pass all 21 regional divergence fields through the robust 99th-percentile and
round-scale logic used by `plot_sae_response_overview`. Determine one arrow
scale from all 21 vector magnitudes with the existing `1/2/5 x 10^n` helper.
Create an inch-based 3 x 7 layout and one right colorbar rectangle whose bottom
and top exactly match the whole three-row map stack.

- [ ] **Step 5: Run non-rendering plot tests**

~~~bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_plot_sae_absolute_tn_waf.py \
  -k 'select or event_mean or scale or layout' -q
~~~

Expected: pass.

- [ ] **Step 6: Commit**

~~~bash
git add evaluation/sae/plot_sae_absolute_tn_waf.py \
  tests/test_sae_plot_sae_absolute_tn_waf.py
git commit -m "feat: prepare absolute TN WAF figure data"
~~~

### Task 5: Render per-event and event-mean 3 x 7 figures

**Files:**
- Modify: `evaluation/sae/plot_sae_absolute_tn_waf.py`
- Modify: `tests/test_sae_plot_sae_absolute_tn_waf.py`

- [ ] **Step 1: Write failing rendering smoke tests**

With an `Agg` synthetic daily file, call `main()` and assert two dated PNGs
plus `event_mean/tn_waf_250hpa_absolute.png`. Inspect `draw_figure()`:

~~~python
map_axes = [ax for ax in figure.axes if getattr(ax, "_waf_map", False)]
assert len(map_axes) == 21
assert [ax.get_title() for ax in map_axes[:7]] == [
    f"Day +{day}" for day in range(1, 8)]
assert len(figure.axes) == 22
~~~

- [ ] **Step 2: Implement publication rendering**

For each map:

~~~python
mesh = jet._shade(axis, divergence, levels, MAP_REGION, cmap, norm)
arrows = plot_vectors(axis, waf_x, waf_y, arrow_key)
composites._decorate_panel(
    axis, MAP_REGION, BLOCKING_BOX, grid_ticks,
    left=(column == 0), bottom=(row == 2), font_size=FONTS["tick"],
)
axis.set_aspect(overview.MAP_STRETCH)
axis._waf_map = True
~~~

Use stride-2 arrows and one shared scale/key. Add one vertical colorbar using
`BoundaryNorm`, only the returned major ticks, no minor ticks, and:

~~~python
bar.set_label(r"$\nabla_h\!\cdot\mathbf{W}$ (m s$^{-2}$)",
              fontsize=FONTS["bar"], labelpad=8)
~~~

Use a left-aligned main title, bold Day +1–Day +7 headings, and row labels
`ERA5`, `Original`, and `Steered (gamma = ...)`. Add no footer.

- [ ] **Step 3: Implement output traversal**

Write every initialization to
`<output>/YYYY-MM-DD/tn_waf_250hpa_absolute.png`, then average `waf_x`,
`waf_y`, and divergence independently across events and write the event mean.
Validate all inputs before creating directories; reject existing figures unless
`--overwrite`; close every saved figure.

- [ ] **Step 4: Run rendering tests and inspect a 72-dpi preview**

~~~bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_plot_sae_absolute_tn_waf.py -q
~~~

Inspect the preview with the local image viewer for alignment, dashed box,
single full-height colorbar, tick/bin alignment, text overlap, and arrow
legibility.

- [ ] **Step 5: Commit**

~~~bash
git add evaluation/sae/plot_sae_absolute_tn_waf.py \
  tests/test_sae_plot_sae_absolute_tn_waf.py
git commit -m "feat: plot absolute SAE TN wave flux"
~~~

### Task 6: Integration verification and production handoff

**Files:**
- Verify all three source modules and their three focused test modules.

- [ ] **Step 1: Run all focused tests**

~~~bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m pytest \
  tests/test_sae_export_sae_dynamics_6hourly.py \
  tests/test_sae_analyze_sae_absolute_tn_waf.py \
  tests/test_sae_plot_sae_absolute_tn_waf.py \
  tests/test_sae_analyze_sae_tn_waf.py \
  tests/test_sae_plot_sae_dynamics.py -q
~~~

Expected: pass. Report unrelated pre-existing failures separately.

- [ ] **Step 2: Run dependency and compile checks**

~~~bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -c \
  "from windspharm.standard import VectorWind; print('windspharm OK')"
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -m py_compile \
  evaluation/sae/export_sae_dynamics_6hourly.py \
  evaluation/sae/analyze_sae_absolute_tn_waf.py \
  evaluation/sae/plot_sae_absolute_tn_waf.py
~~~

Expected: `windspharm OK`; compilation emits no output.

- [ ] **Step 3: Run read-only preflight for both real runs**

Resolve both run directories and verify climatological 250 hPa winds. Until the
exporter is rerun, verify the calculator reports that `u250/v250` and 32
states are required, without creating partial products.

- [ ] **Step 4: Provide production commands**

Blocking:

~~~bash
python -m evaluation.sae.export_sae_dynamics_6hourly \
  --init-group blocking --n-top 10 --overwrite
python -m evaluation.sae.analyze_sae_absolute_tn_waf \
  --init-group blocking --n-top 10
python -m evaluation.sae.plot_sae_absolute_tn_waf \
  --init-group blocking --n-top 10
~~~

Non-blocking:

~~~bash
python -m evaluation.sae.export_sae_dynamics_6hourly \
  --init-group non_blocking --n-top 10 --overwrite
python -m evaluation.sae.analyze_sae_absolute_tn_waf \
  --init-group non_blocking --n-top 10
python -m evaluation.sae.plot_sae_absolute_tn_waf \
  --init-group non_blocking --n-top 10
~~~

- [ ] **Step 5: Review final diff**

~~~bash
git diff --check
git status --short
git log --oneline -6
~~~

Expected: no whitespace errors and only task-scoped files changed by this work.
Stage only task files if verification requires a correction.

