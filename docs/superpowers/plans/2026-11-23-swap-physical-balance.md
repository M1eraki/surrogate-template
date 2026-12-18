# Swap Forecast Physical Balance Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: use
> superpowers:subagent-driven-development (preferred) or
> superpowers:executing-plans to implement this plan task by task.

**Goal:** Measure the hydrostatic and geostrophic balance of ERA5, the
original forecast and every steered forecast along each case of an
onset feature swap run, against the ERA5 2020-2021 reference.

**Spec:** `docs/superpowers/specs/2026-11-23-swap-physical-balance-design.md`

**Architecture:**

1. `wave_flow.export_multilevel` also exports `z` (geopotential height)
   and `q`, with new checks.
2. `physical_balance/analyze_swap_balance.py` reads that export and runs
   `compute_hydrostatic` / `compute_geostrophic` of the ERA5 scripts per
   case and source. It masks every source with the ERA5 surface
   pressure and writes CSV, NetCDF and the parameters.
3. `physical_balance/plot_swap_balance.py` draws the figures from those
   files.

**Tech stack:** numpy, pandas, xarray, matplotlib, cartopy (optional),
pytest.

**Conventions:**

- `PY=/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python`.
- Run tests with `--no-cov -p no:cacheprovider`.
- Only `tests/` and `docs/` are committed: `evaluation/` is a symlink
  outside git.
- Lines < 80, NumPy `r'''` docstrings, type hints.

## File map

| File | Change |
|---|---|
| `evaluation/sae/wave_flow/export_multilevel.py` | add `z`, `q`, their checks, `--humidity-variable`, `--height-tolerance`; docstring states corrected |
| `evaluation/sae/wave_flow/README.md` | note z and q in the export |
| `tests/test_sae_wave_flow.py` | update the field test; new check tests |
| `evaluation/physical_balance/analyze_swap_balance.py` | new: loading, per-case balance, metrics, lead-0 check, background, summary, maps, CLI |
| `evaluation/physical_balance/plot_swap_balance.py` | new: series and map figures per case and event mean |
| `tests/test_physical_balance_swap.py` | new: synthetic export end to end |

---

### Task 1: `export_multilevel` keeps `z` and `q`

**Files:**

- Modify `evaluation/sae/wave_flow/export_multilevel.py`.
- Modify `evaluation/sae/wave_flow/README.md`.
- Modify `tests/test_sae_wave_flow.py`.

- [ ] **Step 1: Update and add the tests in `tests/test_sae_wave_flow.py`**

Replace `test_multilevel_fields_reads_by_name_and_level` with:

```python
    def test_multilevel_fields_reads_by_name_and_level(self) -> None:
        r'''Every channel and level lands at its own place; z in m.'''
        names = ["v_component_of_wind", "temperature",
                 "u_component_of_wind", "geopotential",
                 "specific_humidity"]
        levels = np.array([500, 50, 1000])
        state = np.zeros((5, 3, LONGITUDE.size, LATITUDE.size),
                         dtype=np.float32)
        for i, _ in enumerate(names):
            for j, level in enumerate(levels):
                state[i, j] = 1000.0 * i + level
        times = pd.date_range("2020-01-01", periods=2, freq="6h")

        data = export_multilevel.multilevel_fields(
            [state, state], names, levels,
            export_multilevel.variable_names("temperature"),
            np.array([50.0, 500.0, 1000.0]), times, LONGITUDE, LATITUDE)

        assert data["u"].dims == ("time", "pressure", "latitude",
                                  "longitude")
        np.testing.assert_allclose(
            data["temperature"].isel(time=0, latitude=0,
                                     longitude=0).values,
            [1050.0, 1500.0, 2000.0])
        np.testing.assert_allclose(
            data["u"].isel(time=1, latitude=2, longitude=3).values,
            [2050.0, 2500.0, 3000.0])
        np.testing.assert_allclose(
            data["z"].isel(time=0, latitude=0, longitude=0).values,
            np.array([3050.0, 3500.0, 4000.0]) / 9.80665, rtol=1e-6)
        np.testing.assert_allclose(
            data["q"].isel(time=0, latitude=0, longitude=0).values,
            [4050.0, 4500.0, 5000.0])
        assert data["z"].attrs["units"] == "m"
```

Add these helpers after `_make_case`:

```python
def _make_full_case() -> xr.Dataset:
    r'''One export case of the five fields: ERA5, original, steered.

    z = 7000 ln(1000 / p) m decreases with pressure (z500 = 4852 m);
    the steered u differs from the original at step 1.
    '''
    pressure = np.array([300.0, 500.0, 850.0])
    sources = [common.ANALYSIS, common.ORIGINAL, STEERED[0]]
    shape = (1, len(sources), 2, pressure.size, LATITUDE.size,
             LONGITUDE.size)
    height = 7000.0 * np.log(1000.0 / pressure)
    z = np.broadcast_to(height[None, None, None, :, None, None],
                        shape).copy()
    u = np.full(shape, 10.0)
    u[0, 2, 1] = 12.0
    dims = ("init", "source", "time", "pressure", "latitude", "longitude")
    lead = pd.to_timedelta([0, 6], unit="h")
    return xr.Dataset(
        {"temperature": (dims, np.full(shape, 250.0)), "u": (dims, u),
         "v": (dims, np.zeros(shape)), "z": (dims, z),
         "q": (dims, np.full(shape, 0.005))},
        coords={"init": [INIT], "source": sources, "time": lead,
                "lead_hours": ("time", [0, 6]),
                "valid_time": (("init", "time"),
                               (INIT + lead).values[None, :]),
                "pressure": pressure, "latitude": LATITUDE,
                "longitude": LONGITUDE},
    )


def _reference_for(case: xr.Dataset,
                   z500_offset: float = 0.0) -> xr.Dataset:
    r'''A dynamics_6hourly-like reference of a case, z500 shifted.'''
    data = {}
    for (field, level), name in export_multilevel.REFERENCE_FIELDS.items():
        values = case[field].sel(pressure=level).drop_vars("pressure")
        data[name] = values + z500_offset if name == "z500" else values
    return xr.Dataset(data)
```

Add to `TestWaveFlowUnittest`:

```python
    def test_check_fields_accepts_heights_and_humidity(self) -> None:
        r'''Five plausible fields pass and report their units.'''
        summary = export_multilevel._check_fields(_make_full_case())

        assert summary["z"]["units"] == "m"
        assert summary["q"]["units"] == "kg kg-1"

    def test_check_reference_compares_heights(self) -> None:
        r'''z300 and z500 are compared with the height tolerance.'''
        case = _make_full_case()

        report = export_multilevel._check_reference(
            case, _reference_for(case), 0.05, 0.5)

        assert report["compared"]
        assert f"{STEERED[0]} z500" in report["max_abs_difference"]
        assert report["tolerance_height_m"] == 0.5
```

Add to `TestWaveFlowErrors`:

```python
    def test_check_fields_rejects_rising_pressure_heights(self) -> None:
        r'''z that does not fall with pressure is refused.'''
        case = _make_full_case()
        case["z"] = case["z"].isel(pressure=[2, 1, 0]).assign_coords(
            pressure=case["pressure"].values)

        with pytest.raises(export_multilevel.MultilevelCheckError,
                           match="decrease"):
            export_multilevel._check_fields(case)

    def test_check_fields_rejects_humidity_in_g_per_kg(self) -> None:
        r'''q above 1 is read as g kg-1 and refused.'''
        case = _make_full_case()
        case["q"] = case["q"] * 1000.0

        with pytest.raises(export_multilevel.MultilevelCheckError,
                           match="g kg-1"):
            export_multilevel._check_fields(case)

    def test_check_reference_rejects_another_z500(self) -> None:
        r'''A z500 2 m away from dynamics_6hourly.nc is refused.'''
        case = _make_full_case()

        with pytest.raises(export_multilevel.MultilevelCheckError,
                           match="z500"):
            export_multilevel._check_reference(
                case, _reference_for(case, 2.0), 0.05, 0.5)
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
$PY -m pytest tests/test_sae_wave_flow.py -q --no-cov -p no:cacheprovider
```

Expected: the new tests fail (KeyError `z`, missing arguments).

- [ ] **Step 3: Edit `evaluation/sae/wave_flow/export_multilevel.py`**

(a) **Module docstring.** Replace the first lines of the Purpose
section:

```
    The column-averaged local wave activity of Nakamura and Huang (2018)
    and the isentropic PV of ``configs/sae_pv.yaml`` need temperature
    and winds through the whole column, for ERA5, the original and the
    steered forecasts.
```

with:

```
    The column-averaged local wave activity of Nakamura and Huang (2018)
    and the isentropic PV of ``configs/sae_pv.yaml`` need temperature
    and winds through the whole column, and the balance checks of
    ``physical_balance.analyze_swap_balance`` also geopotential height
    and specific humidity, for ERA5, the original and the steered
    forecasts.
```

Replace `T, U and V are kept on every level of the analysis store.` with
`T, U, V, Z and q are kept on every level of the analysis store.`

Replace

```
    under the run's ``RegionalFeatureScaling`` hook.  States 0 ... 28
    are kept: Day 0 to Day +7 00 UTC every 6 h.
```

with:

```
    under the run's ``RegionalFeatureScaling`` hook.  The
    ``exporter.N_EXPORT_STATES`` = 32 states are kept: Day 0 to Day +7
    18 UTC every 6 h.
```

Replace the checks list

```
    1. 29 states every 6 h from the initial time;
    2. every field finite with dims ``(init, source, time, pressure,
       latitude, longitude)``, T within 150 ... 350 K and winds within
       +-150 m s-1;
    3. step 0 identical in every source (the ERA5 initial condition),
       and every steered source different from the original later;
    4. U and V at 300 and 500 hPa equal those of
       ``<run>/sae_dynamics/dynamics_6hourly.nc`` within
       ``--wind-tolerance`` m s-1 when that export holds the case: the
       same rollouts were made.
```

with:

```
    1. 32 states every 6 h from the initial time;
    2. every field finite with dims ``(init, source, time, pressure,
       latitude, longitude)``, T within 150 ... 350 K, winds within
       +-150 m s-1, q within -0.001 ... 0.04 kg kg-1 (above 1 is
       g kg-1), z falling strictly with pressure everywhere and z500
       within 4000 ... 6500 m;
    3. step 0 identical in every source (the ERA5 initial condition),
       and every steered source different from the original later;
    4. U and V (``--wind-tolerance`` m s-1) and Z (``--height-tolerance``
       m) at 300 and 500 hPa equal those of
       ``<run>/sae_dynamics/dynamics_6hourly.nc`` when that export holds
       the case: the same rollouts were made.
```

Replace

```
    * ``pv_multilevel_6hourly.nc``: ``temperature`` (K), ``u`` and
      ``v`` (m s-1), dims ``(init, source, time, pressure, latitude,
```

with:

```
    * ``pv_multilevel_6hourly.nc``: ``temperature`` (K), ``u`` and
      ``v`` (m s-1), ``z`` (geopotential height, m, converted as
      ``export_sae_dynamics_6hourly`` converts it) and ``q`` (kg kg-1),
      dims ``(init, source, time, pressure, latitude,
```

(b) **Imports.** After `from .. import feature_swap_maintenance_european_blocking as fswap`
add:

```python
from .. import plot_european_blocking_heatwave_forecast_leads as blocking
```

(c) **Constants.** Replace

```python
FIELDS = ("temperature", "u", "v")
UNITS = {"temperature": "K", "u": "m s-1", "v": "m s-1"}
CF_NAMES = {"temperature": ("air_temperature", "Temperature"),
            "u": ("eastward_wind", "Eastward wind"),
            "v": ("northward_wind", "Northward wind")}
TEMPERATURE_RANGE = (150.0, 350.0)
MAX_WIND_SPEED = exporter.MAX_WIND_SPEED
```

with:

```python
FIELDS = ("temperature", "u", "v", "z", "q")
UNITS = {"temperature": "K", "u": "m s-1", "v": "m s-1", "z": "m",
         "q": "kg kg-1"}
CF_NAMES = {"temperature": ("air_temperature", "Temperature"),
            "u": ("eastward_wind", "Eastward wind"),
            "v": ("northward_wind", "Northward wind"),
            "z": ("geopotential_height", "Geopotential height"),
            "q": ("specific_humidity", "Specific humidity")}
TEMPERATURE_RANGE = (150.0, 350.0)
MAX_WIND_SPEED = exporter.MAX_WIND_SPEED
HUMIDITY_RANGE = (-1.0e-3, 0.04)
Z500_RANGE = blocking.GPM_RANGE
# Plausible ranges of the fields; z is checked by its order instead.
FIELD_RANGES = {"temperature": TEMPERATURE_RANGE,
                "u": (-MAX_WIND_SPEED, MAX_WIND_SPEED),
                "v": (-MAX_WIND_SPEED, MAX_WIND_SPEED),
                "q": HUMIDITY_RANGE}
```

Replace

```python
REFERENCE_FIELDS = {("u", 300.0): "u300", ("u", 500.0): "u500",
                    ("v", 300.0): "v300", ("v", 500.0): "v500"}
DEFAULT_WIND_TOLERANCE = 0.05
```

with:

```python
REFERENCE_FIELDS = {("u", 300.0): "u300", ("u", 500.0): "u500",
                    ("v", 300.0): "v300", ("v", 500.0): "v500",
                    ("z", 300.0): "z300", ("z", 500.0): "z500"}
DEFAULT_WIND_TOLERANCE = 0.05
DEFAULT_HEIGHT_TOLERANCE = 0.5
```

(d) **`build_parser`.** After the `--temperature-variable` argument
add:

```python
    out.add_argument("--humidity-variable", default="specific_humidity",
                     help="Specific-humidity channel of the packed state.")
```

After the `--wind-tolerance` argument add:

```python
    out.add_argument(
        "--height-tolerance", type=float, default=DEFAULT_HEIGHT_TOLERANCE,
        help="Largest Z difference to dynamics_6hourly.nc, m.",
    )
```

(e) **`variable_names`.** Replace it with:

```python
def variable_names(
        temperature_variable: str,
        geopotential_variable: str = "geopotential",
        humidity_variable: str = "specific_humidity",
) -> dict[str, str]:
    r'''Packed channel of every exported field.

    Examples
    --------
    >>> variable_names("temperature")["u"]
    'u_component_of_wind'
    >>> variable_names("temperature")["z"]
    'geopotential'
    '''
    return {"temperature": str(temperature_variable), **jet.WINDS,
            "z": str(geopotential_variable), "q": str(humidity_variable)}
```

(f) **`multilevel_fields`.**

- Add the parameter `geopotential_units: str = "geopotential",` after
  `latitude: np.ndarray,`.
- Document it under Parameters:

```
    geopotential_units : {"geopotential", "gpm"}
        Units of the geopotential channel; ``z`` is converted to
        geopotential height (m) as ``to_geopotential_height`` does.
```

- Replace

```python
        values = np.stack([
            np.stack([packed_field(state, var_names, levels, variable,
                                   float(level)) for level in pressure])
            for state in states
        ]).astype(np.float32)
```

with:

```python
        values = np.stack([
            np.stack([packed_field(state, var_names, levels, variable,
                                   float(level)) for level in pressure])
            for state in states
        ])
        if field == "z":
            values = blocking.to_geopotential_height(values,
                                                     geopotential_units)
        values = np.asarray(values).astype(np.float32)
```

(g) **`check_case`.**

- Add `height_tolerance: float = DEFAULT_HEIGHT_TOLERANCE,` after
  `tolerance: float = DEFAULT_WIND_TOLERANCE,`.
- Document it:

```
    height_tolerance : float
        Largest Z difference to ``reference``, m.
```

- Replace
  `"reference": _check_reference(case, reference, tolerance),` with:

```python
        "reference": _check_reference(case, reference, tolerance,
                                      height_tolerance),
```

(h) **`export_run`.**

- Replace `names = variable_names(args.temperature_variable)` with:

```python
        names = variable_names(args.temperature_variable,
                               run_args.variable, args.humidity_variable)
        resolved = exporter.load_truth(run_args, inits).attrs[
            "source_units"]
```

- Replace

```python
                [multilevel_fields(states.pop(name)[:n_states], var_names,
                                   levels, names, pressure, times, *grid)
                 for name in sources],
```

with:

```python
                [multilevel_fields(states.pop(name)[:n_states], var_names,
                                   levels, names, pressure, times, *grid,
                                   resolved)
                 for name in sources],
```

- Replace

```python
            report = check_case(case, steered, reference,
                                args.wind_tolerance)
```

with:

```python
            report = check_case(case, steered, reference,
                                args.wind_tolerance, args.height_tolerance)
```

- Replace the title
  `"title": "6-hourly T, U and V on pressure levels: ERA5, original "`
  with
  `"title": "6-hourly T, U, V, Z and q on pressure levels: ERA5, "`
  and the next line
  `"and steered forecasts of an SAE feature swap",` with
  `"original and steered forecasts of an SAE feature swap",`.

(i) **`main`.** After the `--wind-tolerance` check add:

```python
    if not args.height_tolerance >= 0.0:
        raise ValueError("--height-tolerance must be >= 0.")
```

(j) **`_check_fields`.** Replace it with:

```python
def _check_fields(case: xr.Dataset) -> dict:
    r'''Dims, finite values and plausible magnitudes of every field.'''
    summary = {}
    for name in FIELDS:
        field = case[name]
        if field.dims != DIMS:
            raise MultilevelCheckError(f"{name} has dims {field.dims}, not "
                                       f"{DIMS}.")
        values = np.asarray(field.values, dtype=float)
        if not np.isfinite(values).all():
            raise MultilevelCheckError(f"{name} has non-finite values.")
        if name == "q" and values.max() > 1.0:
            raise MultilevelCheckError(
                f"q reaches {values.max():.3g}: it looks like g kg-1, "
                "not kg kg-1."
            )
        low, high = FIELD_RANGES.get(name, (-np.inf, np.inf))
        if values.min() < low or values.max() > high:
            raise MultilevelCheckError(
                f"{name} spans {values.min():.1f} ... {values.max():.1f} "
                f"{UNITS[name]}, outside {low:g} ... {high:g}: wrong "
                "units or channel."
            )
        summary[name] = {"units": UNITS[name], "min": float(values.min()),
                         "max": float(values.max())}
    _check_heights(case)
    return summary


def _check_heights(case: xr.Dataset) -> None:
    r'''z falls strictly with pressure and z500 is a 500 hPa height.'''
    height = np.asarray(case["z"].values, dtype=float)
    if np.any(np.diff(height, axis=DIMS.index("pressure")) >= 0.0):
        raise MultilevelCheckError(
            "z does not decrease with increasing pressure everywhere: "
            "wrong channel, units or level order."
        )
    pressure = np.asarray(case["pressure"].values, dtype=float)
    match = np.flatnonzero(np.isclose(pressure, 500.0))
    if match.size:
        z500 = np.take(height, int(match[0]), axis=DIMS.index("pressure"))
        low, high = Z500_RANGE
        if z500.min() < low or z500.max() > high:
            raise MultilevelCheckError(
                f"z500 spans {z500.min():.1f} ... {z500.max():.1f} m, "
                f"outside {low:g} ... {high:g} m: wrong units."
            )
```

(k) **`_check_reference`.** Replace it with:

```python
def _check_reference(
        case: xr.Dataset,
        reference: xr.Dataset | None,
        tolerance: float,
        height_tolerance: float = DEFAULT_HEIGHT_TOLERANCE,
) -> dict:
    r'''U, V and Z at 300 and 500 hPa as in ``dynamics_6hourly.nc``.'''
    init = pd.Timestamp(case["init"].values[0])
    if reference is None or init not in pd.DatetimeIndex(
            reference["init"].values):
        return {"compared": False,
                "reason": "dynamics_6hourly.nc absent or without the case"}
    stored = reference.sel(init=init)
    one = case.isel(init=0)
    sources = [str(name) for name in one["source"].values
               if name in stored["source"].values]
    gaps = {}
    for (field, level), name in REFERENCE_FIELDS.items():
        if (not np.isclose(one["pressure"].values, level).any()
                or name not in stored):
            continue
        limit, units = ((height_tolerance, "m") if field == "z"
                        else (tolerance, "m s-1"))
        mine = one[field].sel(pressure=level, method="nearest")
        for source in sources:
            ours = mine.sel(source=source).transpose(
                "time", "latitude", "longitude").values
            theirs = stored[name].sel(source=source).transpose(
                "time", "latitude", "longitude").values
            if ours.shape != theirs.shape:
                raise MultilevelCheckError(
                    f"{name} of {source}: shape {ours.shape} differs from "
                    f"dynamics_6hourly.nc {theirs.shape}."
                )
            gap = float(np.abs(ours.astype(float) - theirs).max())
            if gap > limit:
                raise MultilevelCheckError(
                    f"{init:%Y-%m-%d} {source} {name}: differs from "
                    f"dynamics_6hourly.nc by {gap:.3g} {units} (tolerance "
                    f"{limit:g}): not the same rollout."
                )
            gaps[f"{source} {name}"] = gap
    return {"compared": True, "tolerance_m_s": float(tolerance),
            "tolerance_height_m": float(height_tolerance),
            "max_abs_difference": gaps}
```

(l) **README.** In `evaluation/sae/wave_flow/README.md` replace
`` `export_multilevel` 输出的 `pv_multilevel_6hourly.nc` 与 `configs/sae_pv.yaml` 中 `minimal_required_export` 的格式一致， ``
with
`` `export_multilevel` 输出的 `pv_multilevel_6hourly.nc` 与 `configs/sae_pv.yaml` 中 `minimal_required_export` 的格式一致，另含位势高度 `z`（m）和比湿 `q`，供 `physical_balance.analyze_swap_balance` 使用（旧文件需加 `--overwrite` 重新导出）； ``

- [ ] **Step 4: Run the tests and doctests**

```bash
$PY -m pytest tests/test_sae_wave_flow.py \
    --doctest-modules evaluation/sae/wave_flow/export_multilevel.py \
    -q --no-cov -p no:cacheprovider
```

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add tests/test_sae_wave_flow.py
git commit -m "test: export z and q in the multilevel swap export"
```

---

### Task 2: `analyze_swap_balance.py`

**Files:**

- Create `evaluation/physical_balance/analyze_swap_balance.py`.
- Create `tests/test_physical_balance_swap.py` (the analysis tests;
  Task 3 adds the figure tests).

- [ ] **Step 1: Write the failing tests**

`tests/test_physical_balance_swap.py`:

```python
# -*- coding: utf-8 -*-
r'''Tests for evaluation/physical_balance/analyze_swap_balance.py and
plot_swap_balance.py.

A synthetic multi-level export of one case holds ERA5, the original and
one steered forecast.  All are isothermal (T = 250 K, q = 0), with a
horizontal geopotential pattern and its geostrophic wind.  The steered
forecast is warmer by DELTA_T from lead 6 h on, Z unchanged.  One
region cell has a surface pressure of 840 hPa.  The run lookup is
monkeypatched; the export, surface pressure and ERA5 reference are
files.
'''

# System modules
import json
import pathlib

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.physical_balance import analyze_swap_balance as swap
from evaluation.physical_balance import common
from evaluation.physical_balance import physics


LATITUDE = -87.1875 + 5.625 * np.arange(32)
LONGITUDE = 5.625 * np.arange(64)
PRESSURE = np.array([300.0, 400.0, 500.0, 600.0, 700.0, 850.0])
INIT = pd.Timestamp("2020-01-17")
N_STATES = 8
LEAD = pd.to_timedelta(np.arange(N_STATES) * 6, unit="h")
STEERED = "swap,gamma=0.1"
SOURCES = [swap.ANALYSIS, swap.ORIGINAL, STEERED]
T0 = 250.0
U0 = 10.0
WAVE = 2.0e3
DELTA_T = 2.0
HIGH_ROW, HIGH_COL = 24, 4


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _pattern() -> np.ndarray:
    r'''Horizontal geopotential pattern (latitude, longitude), m2 s-2.'''
    phi = np.deg2rad(LATITUDE)[:, None]
    lam = np.deg2rad(LONGITUDE)[None, :]
    return (2.0 * physics.OMEGA * physics.EARTH_RADIUS * U0 * np.cos(phi)
            + WAVE * np.cos(phi) ** 2 * np.sin(2.0 * lam))


def _make_export(
        delta_t: float = DELTA_T,
        lead_zero_offset: float = 0.0,
        drop: tuple[str, ...] = (),
) -> xr.Dataset:
    r'''The export of one case; the steered T is warmer from lead 6 h.'''
    vertical = -physics.R_DRY * T0 * np.log(PRESSURE / 1000.0)
    height = (vertical[:, None, None] + _pattern()[None]) / physics.G0
    u_g, v_g = physics.geostrophic_wind(_pattern(), LATITUDE, LONGITUDE)
    shape = (1, len(SOURCES), N_STATES, PRESSURE.size, LATITUDE.size,
             LONGITUDE.size)
    temperature = np.full(shape, T0)
    temperature[0, 2, 1:] += delta_t
    temperature[0, 2, 0] += lead_zero_offset
    dims = ("init", "source", "time", "pressure", "latitude", "longitude")
    data = xr.Dataset(
        {"z": (dims, np.broadcast_to(height, shape).astype(np.float32)),
         "temperature": (dims, temperature.astype(np.float32)),
         "q": (dims, np.zeros(shape, dtype=np.float32)),
         "u": (dims, np.broadcast_to(np.nan_to_num(u_g),
                                     shape).astype(np.float32)),
         "v": (dims, np.broadcast_to(np.nan_to_num(v_g),
                                     shape).astype(np.float32))},
        coords={"init": [INIT], "source": np.array(SOURCES, dtype=str),
                "time": LEAD, "lead_hours": ("time", np.arange(N_STATES)
                                             * 6),
                "valid_time": (("init", "time"),
                               (INIT + LEAD).values[None, :]),
                "pressure": PRESSURE, "latitude": LATITUDE,
                "longitude": LONGITUDE,
                "gamma": ("source", [np.nan, np.nan, 0.1])},
    )
    return data.drop_vars(list(drop))


def _write_export(tmp_path: pathlib.Path, export: xr.Dataset | None
                  ) -> pathlib.Path:
    r'''A run directory holding the export (none for ``None``).'''
    run_dir = tmp_path / "run"
    path = run_dir / "sae_dynamics" / "pv_multilevel_6hourly.nc"
    path.parent.mkdir(parents=True, exist_ok=True)
    if export is not None:
        export.to_netcdf(path)
    return run_dir


def _write_surface(tmp_path: pathlib.Path) -> pathlib.Path:
    r'''ERA5 surface pressure at the valid times, 840 hPa at one cell.'''
    times = INIT + LEAD
    values = np.full((times.size, LONGITUDE.size, LATITUDE.size),
                     101000.0, dtype=np.float32)
    values[:, HIGH_COL, HIGH_ROW] = 84000.0
    path = tmp_path / "sp.nc"
    xr.Dataset(
        {"surface_pressure": (("time", "longitude", "latitude"), values,
                              {"units": "Pa"})},
        coords={"time": times, "longitude": LONGITUDE,
                "latitude": LATITUDE},
    ).to_netcdf(path)
    return path


def _write_reference(
        tmp_path: pathlib.Path,
        region: list[float] = list(common.DEFAULT_REGION),
) -> pathlib.Path:
    r'''ERA5 reference metrics: January small, July large.'''
    directory = tmp_path / "reference"
    directory.mkdir()
    times = list(pd.date_range("2020-01-05", periods=4, freq="6h")) \
        + list(pd.date_range("2020-07-05", periods=4, freq="6h"))
    values = [1.0] * 4 + [100.0] * 4
    hydro = pd.DataFrame([
        {"time": time, "layer": layer, "tv_mode": "virtual", "rmse": value,
         "bias": value, "mae": value, "p95": value}
        for layer in ("850-500", "700-300")
        for time, value in zip(times, values)])
    geo = pd.DataFrame([
        {"time": time, "level_hpa": level, "rmse_g": value,
         "relative_g": value, "corr_u": value, "corr_v": value,
         "ageo_p95": value}
        for level in (500.0, 300.0, 850.0)
        for time, value in zip(times, values)])
    hydro.to_csv(directory / "era5_hydrostatic_metrics.csv", index=False)
    geo.to_csv(directory / "era5_geostrophic_metrics.csv", index=False)
    (directory / "era5_hydrostatic_run_parameters.json").write_text(
        json.dumps({"arguments": {"region": region}}))
    return directory


def _serve_run(monkeypatch: pytest.MonkeyPatch,
               run_dir: pathlib.Path) -> None:
    r'''Replace the run lookup by one case and one steered gamma.'''
    def _resolve(args: object) -> dict:
        return {"run_dir": run_dir, "inits": [INIT],
                "sources": {STEERED: 0.1}, "init_group": "blocking",
                "output_dir": pathlib.Path(args.output_dir) / run_dir.name}

    monkeypatch.setattr(swap.wave_common, "resolve_run", _resolve)


def _args(tmp_path: pathlib.Path, reference: pathlib.Path,
          *extra: str) -> list[str]:
    r'''Command line on the synthetic files.'''
    return ["--surface-pressure", str(tmp_path / "sp.nc"),
            "--reference-dir", str(reference),
            "--output-dir", str(tmp_path / "out"), "--map-days", "1",
            "--dpi", "30", *extra]


def _run(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
         export: xr.Dataset | None, *extra: str,
         region: list[float] = list(common.DEFAULT_REGION)
         ) -> pathlib.Path:
    r'''Write every input and run the analysis.'''
    run_dir = _write_export(tmp_path, export)
    _write_surface(tmp_path)
    reference = _write_reference(tmp_path, region)
    _serve_run(monkeypatch, run_dir)
    return swap.main(_args(tmp_path, reference, *extra))


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestSwapBalanceFunctional:
    r'''The analysis end to end on the synthetic export.'''

    def test_main_measures_every_source(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Balanced ERA5 and original; the steered E_H of dT.'''
        out = _run(tmp_path, monkeypatch, _make_export())

        hydro = pd.read_csv(out / swap.HYDRO_FILE, dtype={"target": str})
        geo = pd.read_csv(out / swap.GEO_FILE, dtype={"target": str})
        assert len(hydro) == len(SOURCES) * N_STATES * 2
        assert len(geo) == len(SOURCES) * N_STATES * 3
        rows = hydro[hydro["target"] == "850-500"]
        assert rows[rows["source"] != STEERED]["rmse"].max() < 0.02
        later = rows[(rows["source"] == STEERED) & (rows["lead_hours"] > 0)]
        expected = (-physics.R_DRY / physics.G0 * DELTA_T
                    * np.log(850.0 / 500.0))
        np.testing.assert_allclose(later["bias"], expected, rtol=1e-3)
        assert rows[rows["lead_hours"] == 0.0]["rmse"].nunique() == 1
        assert (rows["n_valid"] == 98).all()
        at_500 = geo[geo["target"] == "500"]
        assert (at_500["relative_g"] < 1e-4).all()
        assert (at_500["corr_u"] > 0.999).all()
        for name in (swap.SUMMARY_FILE, swap.BACKGROUND_FILE,
                     swap.MAPS_FILE, swap.PARAMETERS_FILE):
            assert (out / name).is_file()
        summary = pd.read_csv(out / swap.SUMMARY_FILE,
                              dtype={"target": str})
        shift = summary[(summary["comparison"] == f"{STEERED} - original")
                        & (summary["metric"] == "bias")
                        & (summary["target"] == "850-500")
                        & (summary["lead_hours"] == 6.0)]
        assert shift["mean"].iloc[0] == pytest.approx(expected, rel=1e-3)

    def test_maps_hold_the_lead_days_on_the_map_region(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Daily means of E_H, |V_a| and Z500 on 80 W-80 E, 20-85 N.'''
        out = _run(tmp_path, monkeypatch, _make_export())

        with xr.open_dataset(out / swap.MAPS_FILE) as stored:
            maps = stored.load()

        assert maps["E_H"].dims == ("init", "source", "lead_day",
                                    "latitude", "longitude")
        assert maps["lead_day"].values.tolist() == [1]
        assert maps.sizes["longitude"] == 29
        steered = maps["E_H"].sel(source=STEERED).values
        assert float(np.nanmean(steered)) == pytest.approx(
            -physics.R_DRY / physics.G0 * DELTA_T * np.log(850.0 / 500.0),
            rel=1e-3)

    def test_background_takes_the_season_of_the_case(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A January case takes the January rows, not July.'''
        out = _run(tmp_path, monkeypatch, _make_export())

        background = pd.read_csv(out / swap.BACKGROUND_FILE,
                                 dtype={"target": str})

        assert set(background["group"]) == {"DJF", swap.EVENT_GROUP}
        rows = background[(background["group"] == "DJF")
                          & (background["target"] == "850-500")
                          & (background["metric"] == "rmse")]
        assert rows["p95"].iloc[0] == 1.0
        assert rows["n_times"].iloc[0] == 4

    def test_reference_of_another_region_is_left_out(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A reference of another region draws no band, with a warning.'''
        with pytest.warns(UserWarning, match="background band"):
            out = _run(tmp_path, monkeypatch, _make_export(),
                       region=[0.0, 60.0, 40.0, 80.0])

        assert pd.read_csv(out / swap.BACKGROUND_FILE).empty


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestSwapBalanceUnittest:
    r'''Fields, lead days, names and the summary.'''

    def test_source_fields_follow_the_balance_functions(self) -> None:
        r'''Renamed fields on (time, level, lat, lon), valid times.'''
        fields = swap.source_fields(_make_export(), INIT, swap.ORIGINAL)

        assert set(fields.data_vars) == {"geopotential", "temperature",
                                         "specific_humidity", "u", "v"}
        assert fields["geopotential"].dims == ("time", "level",
                                               "latitude", "longitude")
        assert pd.Timestamp(fields["time"].values[1]) == INIT \
            + pd.Timedelta(hours=6)

    def test_daily_means_take_the_states_of_the_day(self) -> None:
        r'''Lead day 1 averages the states at 24 to 42 h.'''
        field = xr.DataArray(
            np.arange(8.0)[:, None, None] * np.ones((8, 1, 1)),
            dims=("time", "latitude", "longitude"),
            coords={"latitude": [50.0], "longitude": [0.0]})

        daily = swap.daily_means(field, np.arange(8) * 6.0, [1])

        assert daily.values.ravel().tolist() == [5.5]

    def test_season_and_target_names(self) -> None:
        r'''Seasons by month; levels written without decimals.'''
        assert swap.season_of(pd.Timestamp("2021-05-29")) == "MAM"
        assert swap.season_of(pd.Timestamp("2020-12-01")) == "DJF"
        assert swap.target_name(500.0) == "500"
        assert swap.target_name("850-500") == "850-500"

    def test_lead_summary_differences(self) -> None:
        r'''original - ERA5 and steered - original, mean over cases.'''
        base = {"init_date": "2020-01-17", "lead_hours": 6.0}
        hydro = pd.DataFrame([
            {**base, "source": source, "target": "850-500", "rmse": value,
             "bias": 0.0, "mae": 0.0, "p95": 0.0}
            for source, value in zip(SOURCES, [1.0, 3.0, 4.0])])
        geo = pd.DataFrame([
            {**base, "source": source, "target": "500", "rmse_g": value,
             "relative_g": 0.0, "corr_u": 1.0, "corr_v": 1.0,
             "ageo_p95": 0.0}
            for source, value in zip(SOURCES, [2.0, 2.5, 2.5])])

        summary = swap.lead_summary(hydro, geo, [STEERED])

        def _mean(comparison: str, metric: str) -> float:
            row = summary[(summary["comparison"] == comparison)
                          & (summary["metric"] == metric)]
            return float(row["mean"].iloc[0])

        assert _mean("original - ERA5", "rmse") == 2.0
        assert _mean(f"{STEERED} - original", "rmse") == 1.0
        assert _mean("original - ERA5", "rmse_g") == 0.5


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestSwapBalanceErrors:
    r'''Refused exports.'''

    def test_lead_zero_difference_raises(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Sources not starting from one state are refused.'''
        with pytest.raises(ValueError, match="Lead 0"):
            _run(tmp_path, monkeypatch, _make_export(lead_zero_offset=1.0))

    def test_export_without_heights_raises(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''An export of before z and q asks for a new export.'''
        with pytest.raises(ValueError, match="--overwrite"):
            _run(tmp_path, monkeypatch, _make_export(drop=("z",)))

    def test_missing_export_raises(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''No export names export_multilevel.'''
        with pytest.raises(FileNotFoundError, match="export_multilevel"):
            _run(tmp_path, monkeypatch, None)
```

Map region check: `--map-region` -80 80 20 85 holds the longitudes
281.25 ... 354.375 (14) and 0 ... 78.75 (15), so 29 columns.

- [ ] **Step 2: Run them to verify they fail**

```bash
$PY -m pytest tests/test_physical_balance_swap.py -q --no-cov \
    -p no:cacheprovider
```

Expected: ImportError on `analyze_swap_balance`.

- [ ] **Step 3: Write `evaluation/physical_balance/analyze_swap_balance.py`**

```python
#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Hydrostatic and geostrophic balance along the swap forecasts.

For every case of an onset feature swap run, the balance of
``analyze_era5_hydrostatic_balance`` and
``analyze_era5_geostrophic_balance`` is computed for ERA5 at the valid
times, the original forecast and every steered forecast, on every
6-hourly state of ``<run>/sae_dynamics/pv_multilevel_6hourly.nc``
(``wave_flow.export_multilevel`` with ``z`` and ``q``):

* E_H of 850-500 and 700-300 hPa with the virtual temperature;
* U_g, V_g, the ageostrophic wind and the force residual at 500, 300
  and 850 hPa.

Every source is masked by the ERA5 surface pressure of its valid time,
so all mask the same cells; the model predicts no surface pressure.
The statistics are those of the ERA5 reference over ``--region``
(default 0-60 E, 35-85 N, the token region of the intervention); the
maps are computed again on ``--map-region``.  All sources start from
the ERA5 analysis, so their lead-0 metrics must agree.

The ERA5 background of every metric is the P5, P50 and P95 of the
6-hourly reference metrics (``--reference-dir``) of the season of the
case's initial time; the event mean pools the seasons of its cases.

Outputs, in ``--output-dir/<run>/``: ``swap_hydrostatic_metrics.csv``,
``swap_geostrophic_metrics.csv``, ``swap_balance_lead_summary.csv``,
``era5_background.csv``, ``swap_balance_maps.nc``,
``run_parameters.json`` and the figures of ``plot_swap_balance``.

Examples
--------
::

    python -m evaluation.physical_balance.analyze_swap_balance \
        --init-group blocking --surface-pressure <sp>.nc
'''

# System modules
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

# External modules
import numpy as np
import pandas as pd
import xarray as xr

# Internal modules
from ..sae import analyze_blocking_meridional_gradient as gradient
from ..sae.wave_flow import common as wave_common
from . import analyze_era5_geostrophic_balance as geostrophic
from . import analyze_era5_hydrostatic_balance as hydrostatic
from . import common


__all__ = ["background_table", "build_parser", "case_metrics",
           "check_lead_zero", "daily_means", "lead_summary",
           "load_export", "load_reference", "main", "map_fields",
           "season_of", "source_fields", "target_name"]

ANALYSIS = wave_common.ANALYSIS
ORIGINAL = wave_common.ORIGINAL
OUTPUT_DIR = common.PACKAGE_DIR / "swap"
REFERENCE_DIR = common.OUTPUT_DIR
HYDRO_FILE = "swap_hydrostatic_metrics.csv"
GEO_FILE = "swap_geostrophic_metrics.csv"
SUMMARY_FILE = "swap_balance_lead_summary.csv"
BACKGROUND_FILE = "era5_background.csv"
MAPS_FILE = "swap_balance_maps.nc"
PARAMETERS_FILE = "run_parameters.json"
EXPORT_FIELDS = ("z", "temperature", "q", "u", "v")
LAYERS = ((850.0, 500.0), (700.0, 300.0))
GEO_LEVELS = (500.0, 300.0, 850.0)
TV_MODE = "virtual"
MAP_LAYER = "850-500"
MAP_LEVEL = 500.0
# The swap map region (plot_swap_z500_maps.REGION): 80 W-80 E, 20-85 N.
MAP_REGION = (-80.0, 80.0, 20.0, 85.0)
MAP_DAYS = (1, 3, 5, 7)
# Metrics compared between sources, summarised and banded.
HYDRO_METRICS = ("rmse", "bias", "mae", "p95")
GEO_METRICS = ("rmse_g", "relative_g", "corr_u", "corr_v", "ageo_p95")
LEAD0_TOLERANCE = 1.0e-6
EVENT_GROUP = "event_mean"
BACKGROUND_COLUMNS = ("group", "kind", "target", "metric", "p5", "p50",
                      "p95", "n_times")


def build_parser() -> argparse.ArgumentParser:
    r'''Command-line controls.

    Returns
    -------
    argparse.ArgumentParser
        The run options of ``analyze_blocking_meridional_gradient`` (top
        10 features), the data, region and figure options.

    Examples
    --------
    >>> args = build_parser().parse_args(["--surface-pressure", "sp.nc"])
    >>> args.init_group, args.n_top, args.map_days
    ('blocking', 10, [1, 3, 5, 7])
    '''
    parser = argparse.ArgumentParser(
        description=("Hydrostatic and geostrophic balance of ERA5, the "
                     "original and the steered forecasts of a swap run."),
    )
    gradient.add_run_arguments(parser)
    parser.set_defaults(n_top=wave_common.DEFAULT_N_TOP)
    data = parser.add_argument_group("data and output")
    data.add_argument("--surface-pressure", type=Path, required=True,
                      help="ERA5 surface_pressure file (Pa) of the grid.")
    data.add_argument("--reference-dir", type=Path, default=REFERENCE_DIR,
                      help="ERA5 balance reference of the background.")
    data.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                      help="Results go to <output-dir>/<run>/.")
    maps = parser.add_argument_group("regions and figures")
    maps.add_argument("--region", type=float, nargs=4,
                      default=list(common.DEFAULT_REGION),
                      metavar=("WEST", "EAST", "SOUTH", "NORTH"),
                      help="Statistics region (default 0 60 35 85).")
    maps.add_argument("--map-region", type=float, nargs=4,
                      default=list(MAP_REGION),
                      metavar=("WEST", "EAST", "SOUTH", "NORTH"),
                      help="Map region (default -80 80 20 85).")
    maps.add_argument("--map-days", type=int, nargs="+",
                      default=list(MAP_DAYS), help="Lead days mapped.")
    maps.add_argument("--gamma", type=float, default=None,
                      help="Steered gamma of the maps (default: largest).")
    maps.add_argument("--dpi", type=int, default=300)
    return parser


def load_export(run_dir: Path) -> xr.Dataset:
    r'''The multi-level export of a run, opened lazily.

    Raises
    ------
    FileNotFoundError
        If the export is missing.
    ValueError
        If it lacks ``z`` or ``q``: an export of before they were kept.

    Examples
    --------
    >>> export = load_export(Path("run"))  # doctest: +SKIP
    '''
    path = wave_common.multilevel_path(run_dir)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}: run evaluation.sae.wave_flow."
            "export_multilevel for this run first."
        )
    data = xr.open_dataset(path, decode_timedelta=True)
    missing = [name for name in EXPORT_FIELDS if name not in data]
    if missing:
        data.close()
        raise ValueError(
            f"{path} lacks {missing}: export it again with "
            "evaluation.sae.wave_flow.export_multilevel --overwrite."
        )
    return data


def source_fields(
        export: xr.Dataset,
        init: pd.Timestamp,
        source: str,
) -> xr.Dataset:
    r'''One forecast of the export as the balance functions take it.

    ``z`` becomes ``geopotential`` (height, gpm), ``q``
    ``specific_humidity`` and ``pressure`` ``level``; ``time`` holds
    the valid times.

    Raises
    ------
    KeyError
        If the case or the source is absent from the export.

    Examples
    --------
    >>> fields = source_fields(export, init, "original")  # doctest: +SKIP
    '''
    stamp = pd.Timestamp(init)
    if stamp not in pd.DatetimeIndex(export["init"].values):
        raise KeyError(f"The export has no case {stamp:%Y-%m-%d}; export "
                       "it again with export_multilevel.")
    sources = [str(name) for name in export["source"].values]
    if source not in sources:
        raise KeyError(f"The export has no source {source!r}; it holds "
                       f"{sources}.")
    part = export.sel(init=stamp, source=source)
    valid = pd.DatetimeIndex(part["valid_time"].values)
    fields = xr.Dataset({
        "geopotential": part["z"], "temperature": part["temperature"],
        "specific_humidity": part["q"], "u": part["u"], "v": part["v"],
    }).reset_coords(drop=True)
    fields = fields.rename({"pressure": "level"}).assign_coords(
        time=valid.values)
    return fields.transpose("time", "level", "latitude",
                            "longitude").load()


def _lead_hours(times: np.ndarray, init: pd.Timestamp) -> np.ndarray:
    r'''Hours from ``init`` of every time.

    Examples
    --------
    >>> _lead_hours(pd.date_range("2020-01-01", periods=2, freq="6h"),
    ...             pd.Timestamp("2020-01-01")).tolist()
    [0.0, 6.0]
    '''
    return np.asarray((pd.DatetimeIndex(times) - pd.Timestamp(init))
                      / pd.Timedelta(hours=1), dtype=float)


def daily_means(
        field: xr.DataArray,
        lead_hours: np.ndarray,
        days: list[int],
) -> xr.DataArray:
    r'''Mean of the states of every lead day, NaN cells left out.

    Lead day d holds the states from 24 d to 24 d + 18 h, as the run's
    daily-mean sampling.

    Raises
    ------
    ValueError
        If a lead day has no state.

    Examples
    --------
    >>> field = xr.DataArray(np.arange(8.0)[:, None, None]
    ...                      * np.ones((8, 1, 1)),
    ...                      dims=("time", "latitude", "longitude"),
    ...                      coords={"latitude": [50.0],
    ...                              "longitude": [0.0]})
    >>> daily_means(field, np.arange(8) * 6.0, [1]).values.ravel().tolist()
    [5.5]
    '''
    values = np.asarray(field.values, dtype=float)
    lead = np.asarray(lead_hours, dtype=float)
    means = []
    for day in days:
        pick = (lead >= 24.0 * day) & (lead < 24.0 * (day + 1))
        if not pick.any():
            raise ValueError(f"No state on lead day {day}.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            means.append(np.nanmean(values[pick], axis=0))
    return xr.DataArray(
        np.stack(means).astype(np.float32),
        dims=("lead_day", "latitude", "longitude"),
        coords={"lead_day": [int(day) for day in days],
                "latitude": field["latitude"].values,
                "longitude": field["longitude"].values},
    )


def map_fields(
        fields: xr.Dataset,
        surface: xr.DataArray,
        init: pd.Timestamp,
        region: tuple[float, float, float, float],
        days: list[int],
) -> xr.Dataset:
    r'''Daily E_H (850-500 hPa), |V_a| and Z at 500 hPa on a region.

    Examples
    --------
    >>> maps = map_fields(fields, surface, init, (-80, 80, 20, 85),
    ...                   [1, 3])  # doctest: +SKIP
    '''
    hydro = hydrostatic.compute_hydrostatic(
        fields, surface, [LAYERS[0]], (TV_MODE,), region, "gpm")
    geo = geostrophic.compute_geostrophic(
        fields.sel(level=[MAP_LEVEL]), surface, region, "gpm")
    lead = _lead_hours(fields["time"].values, init)
    return xr.Dataset({
        "E_H": daily_means(hydro["E_H"].sel(layer=MAP_LAYER,
                                            tv_mode=TV_MODE), lead, days),
        "speed_a": daily_means(geo["speed_a"].sel(level=MAP_LEVEL), lead,
                               days),
        "Z500": daily_means(geo["Z"].sel(level=MAP_LEVEL), lead, days),
    })


def target_name(value: object) -> str:
    r'''Name of a layer or level in the tables.

    Examples
    --------
    >>> target_name(500.0), target_name("850-500")
    ('500', '850-500')
    '''
    if isinstance(value, (int, float, np.number)):
        return f"{float(value):g}"
    return str(value)


def case_metrics(
        hydro_data: xr.Dataset,
        geo_data: xr.Dataset,
        init: pd.Timestamp,
        source: str,
        gamma: float,
) -> tuple[list[dict], list[dict]]:
    r'''Metric rows of one case and source, every state.

    Examples
    --------
    >>> hydro_rows, geo_rows = case_metrics(hydro, geo, init, "original",
    ...                                     np.nan)  # doctest: +SKIP
    '''
    weights = common.area_weights(hydro_data["latitude"].values)[:, None]
    times = pd.DatetimeIndex(hydro_data["time"].values)
    lead = _lead_hours(times, init)
    base = {"init_date": pd.Timestamp(init), "source": source,
            "gamma": float(gamma)}
    hydro_rows = []
    for layer in hydro_data["layer"].values:
        h_z = hydro_data["H_Z"].sel(layer=layer).values
        valid = hydro_data["valid"].sel(layer=layer).values
        h_t = hydro_data["H_T"].sel(layer=layer, tv_mode=TV_MODE).values
        errors = hydro_data["E_H"].sel(layer=layer, tv_mode=TV_MODE).values
        for index, time in enumerate(times):
            hydro_rows.append({
                **base, "lead_hours": float(lead[index]),
                "valid_time": time, "layer": str(layer),
                "target": target_name(str(layer)),
                **hydrostatic.error_statistics(errors[index], h_z[index],
                                               h_t[index], weights),
                **common.coverage_statistics(valid[index], weights),
            })
    geo_rows = []
    for level in geo_data["level"].values:
        arrays = {name: geo_data[name].sel(level=level).values
                  for name in geostrophic.FIELD_ATTRS}
        valid = geo_data["valid"].sel(level=level).values
        for index, time in enumerate(times):
            geo_rows.append({
                **base, "lead_hours": float(lead[index]),
                "valid_time": time, "level_hpa": float(level),
                "target": target_name(float(level)),
                **geostrophic.balance_statistics(
                    {name: array[index] for name, array in arrays.items()},
                    weights),
                **common.coverage_statistics(valid[index], weights),
            })
    return hydro_rows, geo_rows


def check_lead_zero(hydro: pd.DataFrame, geo: pd.DataFrame) -> None:
    r'''All sources start from the ERA5 analysis: lead-0 metrics agree.

    Raises
    ------
    ValueError
        If a lead-0 metric differs between the sources of a case.

    Examples
    --------
    >>> table = pd.DataFrame({"init_date": ["a", "a"],
    ...                       "target": ["500", "500"],
    ...                       "lead_hours": [0.0, 0.0],
    ...                       "rmse": [1.0, 1.0], "bias": [0.0, 0.0],
    ...                       "rmse_g": [2.0, 2.0],
    ...                       "relative_g": [0.2, 0.2]})
    >>> check_lead_zero(table, table)
    '''
    for table, metrics in ((hydro, ("rmse", "bias")),
                           (geo, ("rmse_g", "relative_g"))):
        lead = table["lead_hours"].to_numpy(dtype=float)
        zero = table[np.isclose(lead, 0.0)]
        for (init, target), part in zero.groupby(["init_date", "target"]):
            values = part[list(metrics)].to_numpy(dtype=float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                spread = (np.nanmax(values, axis=0)
                          - np.nanmin(values, axis=0))
                scale = np.maximum(np.nanmax(np.abs(values), axis=0),
                                   1.0e-12)
            if np.any(spread > LEAD0_TOLERANCE * scale):
                raise ValueError(
                    f"Lead 0 of {init} {target}: the sources differ "
                    f"({dict(zip(metrics, spread.tolist()))}); they must "
                    "all start from the ERA5 analysis."
                )


def season_of(time: pd.Timestamp) -> str:
    r'''Season (DJF, MAM, JJA, SON) of a time.

    Examples
    --------
    >>> season_of(pd.Timestamp("2021-05-29"))
    'MAM'
    '''
    month = pd.Timestamp(time).month
    for name, months in common.SEASONS.items():
        if month in months:
            return name
    raise ValueError(f"No season holds month {month}.")


def load_reference(
        reference_dir: Path,
        region: tuple[float, float, float, float],
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    r'''6-hourly ERA5 reference metrics of the same region, or None.

    A missing reference, or one of another region, gives a warning and
    None: no background band is drawn.

    Examples
    --------
    >>> reference = load_reference(Path("era5_reference"),
    ...                            (0, 60, 35, 85))  # doctest: +SKIP
    '''
    directory = Path(reference_dir)
    paths = (directory / hydrostatic.METRICS_FILE,
             directory / geostrophic.METRICS_FILE,
             directory / hydrostatic.PARAMETERS_FILE)
    if not all(path.is_file() for path in paths):
        warnings.warn(f"No ERA5 reference in {directory}: the background "
                      "band is left out.", UserWarning, stacklevel=2)
        return None
    with open(paths[2]) as stream:
        recorded = json.load(stream)["arguments"]["region"]
    if not np.allclose(np.asarray(recorded, dtype=float),
                       np.asarray(region, dtype=float)):
        warnings.warn(f"The ERA5 reference covers {recorded}, not "
                      f"{list(region)}: the background band is left out.",
                      UserWarning, stacklevel=2)
        return None
    hydro = pd.read_csv(paths[0], parse_dates=["time"])
    if "tv_mode" in hydro and (hydro["tv_mode"] == TV_MODE).any():
        hydro = hydro[hydro["tv_mode"] == TV_MODE]
    geo = pd.read_csv(paths[1], parse_dates=["time"])
    return hydro, geo


def background_table(
        reference: tuple[pd.DataFrame, pd.DataFrame] | None,
        groups: dict[str, set[int]],
) -> pd.DataFrame:
    r'''P5, P50 and P95 of every reference metric per group of months.

    Examples
    --------
    >>> background_table(None, {"DJF": {12, 1, 2}}).empty
    True
    '''
    rows = []
    if reference is not None:
        hydro, geo = reference
        for group, months in groups.items():
            for kind, table, column, metrics in (
                    ("hydrostatic", hydro, "layer", HYDRO_METRICS),
                    ("geostrophic", geo, "level_hpa", GEO_METRICS)):
                chosen = table[table["time"].dt.month.isin(sorted(months))]
                for target, part in chosen.groupby(column, sort=False):
                    for metric in metrics:
                        values = part[metric].to_numpy(dtype=float)
                        values = values[np.isfinite(values)]
                        stats = (np.percentile(values, [5.0, 50.0, 95.0])
                                 if values.size else [np.nan] * 3)
                        rows.append({
                            "group": group, "kind": kind,
                            "target": target_name(target),
                            "metric": metric, "p5": float(stats[0]),
                            "p50": float(stats[1]), "p95": float(stats[2]),
                            "n_times": int(values.size),
                        })
    return pd.DataFrame(rows, columns=list(BACKGROUND_COLUMNS))


def lead_summary(
        hydro: pd.DataFrame,
        geo: pd.DataFrame,
        steered: list[str],
) -> pd.DataFrame:
    r'''Mean over the cases per source and lead, and the differences.

    Rows: ``kind``, ``target``, ``comparison`` (a source, ``original -
    ERA5`` or ``<steered> - original``), ``metric``, ``lead_hours``,
    ``mean`` and ``n_cases``.

    Examples
    --------
    >>> summary = lead_summary(hydro, geo,
    ...                        ["swap,gamma=0.1"])  # doctest: +SKIP
    '''
    rows = []
    for kind, table, metrics in (("hydrostatic", hydro, HYDRO_METRICS),
                                 ("geostrophic", geo, GEO_METRICS)):
        for target, part in table.groupby("target", sort=False):
            for metric in metrics:
                wide = part.pivot(index=["init_date", "lead_hours"],
                                  columns="source", values=metric)
                series = {str(name): wide[name] for name in wide.columns}
                if ORIGINAL in wide and ANALYSIS in wide:
                    series["original - ERA5"] = (wide[ORIGINAL]
                                                 - wide[ANALYSIS])
                for source in steered:
                    if source in wide and ORIGINAL in wide:
                        series[f"{source} - original"] = (wide[source]
                                                          - wide[ORIGINAL])
                for label, values in series.items():
                    grouped = values.groupby(level="lead_hours")
                    for lead, mean in grouped.mean().items():
                        rows.append({
                            "kind": kind, "target": str(target),
                            "comparison": label, "metric": metric,
                            "lead_hours": float(lead), "mean": float(mean),
                            "n_cases": int(grouped.count()[lead]),
                        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> Path:
    r'''Measure every case and source, write the tables and figures.

    Parameters
    ----------
    argv : list[str] or None
        Command line; None reads ``sys.argv``.

    Returns
    -------
    Path
        The output directory of the run.

    Raises
    ------
    FileNotFoundError, KeyError, ValueError
        From the export, the surface pressure and the lead-0 check.

    Examples
    --------
    >>> main(["--init-group", "blocking", "--surface-pressure",
    ...       "sp.nc"])  # doctest: +SKIP
    '''
    args = build_parser().parse_args(argv)
    region = tuple(float(value) for value in args.region)
    map_region = tuple(float(value) for value in args.map_region)
    context = wave_common.resolve_run(args)
    run_dir, inits = Path(context["run_dir"]), list(context["inits"])
    gammas = {str(name): float(value)
              for name, value in context["sources"].items()}
    order = [ANALYSIS, ORIGINAL, *gammas]
    reference = load_reference(args.reference_dir, region)
    hydro_rows, geo_rows, map_cases = [], [], []
    export = load_export(run_dir)
    try:
        for init in inits:
            valid = pd.DatetimeIndex(
                export["valid_time"].sel(init=pd.Timestamp(init)).values)
            surface = common.load_surface_pressure(args.surface_pressure,
                                                   valid)
            per_source = []
            for source in order:
                fields = source_fields(export, init, source)
                common.check_same_grid(fields, surface)
                hydro_data = hydrostatic.compute_hydrostatic(
                    fields, surface, list(LAYERS), (TV_MODE,), region,
                    "gpm")
                geo_data = geostrophic.compute_geostrophic(
                    fields.sel(level=list(GEO_LEVELS)), surface, region,
                    "gpm")
                rows = case_metrics(hydro_data, geo_data, init, source,
                                    gammas.get(source, np.nan))
                hydro_rows += rows[0]
                geo_rows += rows[1]
                per_source.append(map_fields(fields, surface, init,
                                             map_region, args.map_days))
            map_cases.append(xr.concat(per_source,
                                       dim=pd.Index(order, name="source")))
            print(f"Case {pd.Timestamp(init):%Y-%m-%d}: {len(order)} "
                  "sources measured")
    finally:
        export.close()
    hydro, geo = pd.DataFrame(hydro_rows), pd.DataFrame(geo_rows)
    check_lead_zero(hydro, geo)
    groups = {}
    for init in inits:
        season = season_of(init)
        groups[season] = set(common.SEASONS[season])
    groups[EVENT_GROUP] = set().union(*groups.values())
    output_dir = Path(context["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    hydro.to_csv(output_dir / HYDRO_FILE, index=False)
    geo.to_csv(output_dir / GEO_FILE, index=False)
    summary = lead_summary(hydro, geo, list(gammas))
    summary.to_csv(output_dir / SUMMARY_FILE, index=False)
    background_table(reference, groups).to_csv(
        output_dir / BACKGROUND_FILE, index=False)
    maps = xr.concat(map_cases, dim=pd.Index(pd.DatetimeIndex(inits),
                                             name="init"))
    maps = maps.assign_coords(
        source=np.array(order, dtype=str),
        gamma=("source", [gammas.get(name, np.nan) for name in order]),
    )
    maps.attrs = {"region": list(region), "map_region": list(map_region),
                  "layer": MAP_LAYER, "level_hpa": MAP_LEVEL}
    common.write_netcdf(maps, output_dir / MAPS_FILE)
    common.write_json(output_dir / PARAMETERS_FILE, {
        "arguments": vars(args), "run_dir": str(run_dir),
        "init_group": context.get("init_group"),
        "inits": [f"{pd.Timestamp(init):%Y-%m-%d}" for init in inits],
        "sources": order, "gammas": gammas, "region": list(region),
        "map_region": list(map_region),
        "map_days": [int(day) for day in args.map_days],
        "background": reference is not None,
    })
    last = summary["lead_hours"].max()
    shown = summary[(summary["lead_hours"] == last)
                    & summary["metric"].isin(["rmse", "rmse_g"])]
    print(shown.to_string(index=False))
    from . import plot_swap_balance
    plot_swap_balance.draw_run(output_dir, dpi=args.dpi, gamma=args.gamma)
    print(f"Wrote {output_dir}")
    return output_dir


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Note on running.** `main` imports `plot_swap_balance`
  (Task 3), so the functional tests pass only after Task 3. Run the
  unit and error tests now:

```bash
$PY -m pytest tests/test_physical_balance_swap.py \
    -k "Unittest or lead_zero or heights or missing_export" \
    --doctest-modules \
    evaluation/physical_balance/analyze_swap_balance.py \
    -q --no-cov -p no:cacheprovider
```

  `test_lead_zero_difference_raises` raises before the figures are
  drawn. The two other error tests raise while loading the export.

- [ ] **Step 5: Commit**

```bash
git add tests/test_physical_balance_swap.py
git commit -m "test: balance of the swap forecasts"
```

---

### Task 3: `plot_swap_balance.py`

**Files:**

- Create `evaluation/physical_balance/plot_swap_balance.py`.
- Modify `tests/test_physical_balance_swap.py`.

- [ ] **Step 1: Add the figure tests**

Add the import:

```python
from evaluation.physical_balance import plot_swap_balance as plot
```

Append:

```python
class TestSwapPlotFunctional:
    r'''Figures of a case and of the event mean.'''

    def test_figures_are_written(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Series and the two map figures, per case and mean.'''
        out = _run(tmp_path, monkeypatch, _make_export())

        for directory in (out / "2020-01-17", out / plot.EVENT_DIR):
            for name in (plot.SERIES_FILE, plot.HYDRO_MAPS_FILE,
                         plot.GEO_MAPS_FILE):
                assert (directory / name).is_file()

    def test_steered_choice_defaults_to_the_largest_gamma(self) -> None:
        r'''The largest gamma, or the one asked.'''
        gammas = {"swap,gamma=0.01": 0.01, "swap,gamma=0.1": 0.1}

        assert plot.choose_steered(gammas) == "swap,gamma=0.1"
        assert plot.choose_steered(gammas, 0.01) == "swap,gamma=0.01"
        with pytest.raises(ValueError, match="gamma"):
            plot.choose_steered(gammas, 0.5)
```

- [ ] **Step 2: Run them to verify they fail**

```bash
$PY -m pytest tests/test_physical_balance_swap.py -q --no-cov \
    -p no:cacheprovider
```

Expected: ImportError on `plot_swap_balance`.

- [ ] **Step 3: Write `evaluation/physical_balance/plot_swap_balance.py`**

```python
#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Figures of the balance along the swap forecasts.

Read from the outputs of ``analyze_swap_balance`` in a run directory;
nothing is recomputed.  Per case in ``<YYYY-MM-DD>/`` and for the mean
over the cases in ``event_mean/``, PNG only, no grid lines:

* ``balance_series.png``: 3 x 3 panels against lead: E_H RMSE at
  850-500 and 700-300 hPa and the 850-500 hPa bias; RMSE_G, R_G and
  the correlations (U solid, V dashed) at 500 and at 300 hPa.  ERA5
  black, original blue, the gammas orange, vermillion and reddish
  purple; the ERA5 P5-P95 of the season grey, its median dashed;
* ``hydrostatic_maps.png``: E_H of 850-500 hPa, rows ERA5, original,
  steered (the largest gamma, or ``gamma``) and steered - original,
  columns the lead days, the statistics region outlined;
* ``geostrophic_maps.png``: |V_a| at 500 hPa with Z500 contours,
  laid out alike.

Examples
--------
::

    python -m evaluation.physical_balance.plot_swap_balance \
        evaluation/physical_balance/swap/<run>
'''

# System modules
from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

PACKAGE_DIR = Path(__file__).absolute().parent
EVALUATION_DIR = PACKAGE_DIR.parent
MPLCONFIGDIR = EVALUATION_DIR / ".mplconfig"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

# External modules
import matplotlib
import numpy as np
import pandas as pd
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Internal modules
from . import analyze_swap_balance as swap
from . import plot_era5_balance as base


__all__ = ["build_parser", "choose_steered", "draw_run", "long_metrics",
           "main", "plot_maps", "plot_series"]

SERIES_FILE = "balance_series.png"
HYDRO_MAPS_FILE = "hydrostatic_maps.png"
GEO_MAPS_FILE = "geostrophic_maps.png"
EVENT_DIR = "event_mean"
SOURCE_COLORS = {swap.ANALYSIS: "#000000", swap.ORIGINAL: "#0072B2"}
STEERED_COLORS = ("#E69F00", "#D55E00", "#CC79A7", "#009E73", "#56B4E9")
BAND_COLOR = "0.55"
# Panels: kind, target, metrics (the second dashed) and title.
SERIES_PANELS = (
    ("hydrostatic", "850-500", ("rmse",), "$E_H$ RMSE, 850-500 hPa (m)"),
    ("hydrostatic", "700-300", ("rmse",), "$E_H$ RMSE, 700-300 hPa (m)"),
    ("hydrostatic", "850-500", ("bias",), "$E_H$ bias, 850-500 hPa (m)"),
    ("geostrophic", "500", ("rmse_g",), "$RMSE_G$, 500 hPa (m s$^{-1}$)"),
    ("geostrophic", "500", ("relative_g",), "$R_G$, 500 hPa"),
    ("geostrophic", "500", ("corr_u", "corr_v"),
     "Correlation $U$-$U_g$, $V$-$V_g$, 500 hPa"),
    ("geostrophic", "300", ("rmse_g",), "$RMSE_G$, 300 hPa (m s$^{-1}$)"),
    ("geostrophic", "300", ("relative_g",), "$R_G$, 300 hPa"),
    ("geostrophic", "300", ("corr_u", "corr_v"),
     "Correlation $U$-$U_g$, $V$-$V_g$, 300 hPa"),
)
ID_COLUMNS = ["init_date", "source", "lead_hours", "target"]


def build_parser() -> argparse.ArgumentParser:
    r'''Command-line controls.

    Examples
    --------
    >>> build_parser().parse_args(["out"]).dpi
    300
    '''
    parser = argparse.ArgumentParser(
        description="Figures of the balance along the swap forecasts.",
    )
    parser.add_argument("run_output", type=Path,
                        help="Output directory of analyze_swap_balance.")
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def choose_steered(
        gammas: dict[str, float],
        gamma: float | None = None,
) -> str:
    r'''Steered source of the maps: the largest gamma or ``gamma``.

    Raises
    ------
    ValueError
        If there is no steered source or no source of ``gamma``.

    Examples
    --------
    >>> choose_steered({"a": 0.01, "b": 0.1})
    'b'
    '''
    if not gammas:
        raise ValueError("No steered source in the outputs.")
    if gamma is None:
        return max(gammas, key=gammas.get)
    for source, value in gammas.items():
        if np.isclose(value, float(gamma)):
            return source
    raise ValueError(f"No steered source of gamma {gamma:g}; the run holds "
                     f"{sorted(gammas.values())}.")


def _labels(order: list[str], gammas: dict[str, float]) -> dict[str, str]:
    r'''Legend label of every source.

    Examples
    --------
    >>> _labels(["analysis", "original", "s"], {"s": 0.1})["s"]
    'Steered, γ = 0.1'
    '''
    names = {swap.ANALYSIS: "ERA5", swap.ORIGINAL: "Original"}
    for source in order:
        if source in gammas:
            names[source] = f"Steered, γ = {gammas[source]:g}"
    return {source: names.get(source, source) for source in order}


def _colors(order: list[str]) -> dict[str, str]:
    r'''Line colour of every source.'''
    colors = dict(SOURCE_COLORS)
    steered = [source for source in order if source not in colors]
    for index, source in enumerate(steered):
        colors[source] = STEERED_COLORS[index % len(STEERED_COLORS)]
    return colors


def long_metrics(hydro: pd.DataFrame, geo: pd.DataFrame) -> pd.DataFrame:
    r'''Metric rows in long form: kind, target, source, lead, metric.

    Examples
    --------
    >>> table = long_metrics(hydro, geo)  # doctest: +SKIP
    '''
    parts = []
    for kind, table, metrics in (
            ("hydrostatic", hydro, swap.HYDRO_METRICS),
            ("geostrophic", geo, swap.GEO_METRICS)):
        melted = table.melt(id_vars=ID_COLUMNS, value_vars=list(metrics),
                            var_name="metric", value_name="value")
        parts.append(melted.assign(kind=kind))
    return pd.concat(parts, ignore_index=True)


def plot_series(
        values: pd.DataFrame,
        background: pd.DataFrame,
        order: list[str],
        gammas: dict[str, float],
        title: str,
        path: Path,
        dpi: int = 300,
) -> Path:
    r'''Balance metrics against lead of one case or of the mean.

    Examples
    --------
    >>> plot_series(values, band, order, gammas, "t",
    ...             Path("s.png"))  # doctest: +SKIP
    '''
    labels, colors = _labels(order, gammas), _colors(order)
    last = float(values["lead_hours"].max())
    ticks = np.arange(0.0, last + 1.0, 24.0)
    with plt.rc_context(base.STYLE):
        figure, axes = plt.subplots(3, 3, figsize=(13.5, 10.5),
                                    layout="constrained")
        for axis, (kind, target, metrics, text) in zip(axes.ravel(),
                                                       SERIES_PANELS):
            for position, metric in enumerate(metrics):
                band = background[(background["kind"] == kind)
                                  & (background["target"] == target)
                                  & (background["metric"] == metric)]
                if len(band):
                    row = band.iloc[0]
                    axis.axhspan(row["p5"], row["p95"], color=BAND_COLOR,
                                 alpha=0.2 if position == 0 else 0.1,
                                 linewidth=0)
                    axis.axhline(row["p50"], color=BAND_COLOR,
                                 linestyle="--", linewidth=0.8)
                for source in order:
                    part = values[(values["kind"] == kind)
                                  & (values["target"] == target)
                                  & (values["metric"] == metric)
                                  & (values["source"] == source)]
                    part = part.sort_values("lead_hours")
                    if part.empty:
                        continue
                    axis.plot(part["lead_hours"], part["value"],
                              color=colors[source],
                              linestyle="--" if position else "-",
                              linewidth=1.4,
                              label=labels[source] if position == 0
                              else None)
            axis.set_title(text)
            axis.set_xticks(ticks)
            axis.set_xticklabels([f"Day {int(tick // 24)}"
                                  for tick in ticks])
        handles, names = axes.ravel()[0].get_legend_handles_labels()
        figure.legend(handles, names, loc="outside lower center",
                      ncols=len(names), frameon=False)
        figure.suptitle(title, fontweight="bold")
        return base._save(figure, path, dpi)


def _draw_box(axis: plt.Axes,
              region: tuple[float, float, float, float]) -> None:
    r'''Outline of the statistics region.'''
    west, east, south, north = (float(value) for value in region)
    start = float(base._display_longitude(np.array([west]))[0])
    axis.add_patch(Rectangle((start, south), east - west, north - south,
                             fill=False, edgecolor="black", linewidth=1.0,
                             **base._transform()))


def plot_maps(
        maps: xr.Dataset,
        field: str,
        steered: str,
        labels: dict[str, str],
        region: tuple[float, float, float, float],
        title: str,
        path: Path,
        dpi: int = 300,
) -> Path:
    r'''ERA5, original, steered and steered - original per lead day.

    ``field`` is ``E_H`` (symmetric scale) or ``speed_a`` (scale from 0,
    with Z500 contours).

    Examples
    --------
    >>> plot_maps(maps, "E_H", "swap,gamma=0.1", labels, (0, 60, 35, 85),
    ...           "t", Path("m.png"))  # doctest: +SKIP
    '''
    days = [int(day) for day in maps["lead_day"].values]
    rows = [swap.ANALYSIS, swap.ORIGINAL, steered]
    picks = {source: [maps[field].sel(source=source, lead_day=day)
                      for day in days] for source in rows}
    differences = [picks[steered][index] - picks[swap.ORIGINAL][index]
                   for index in range(len(days))]
    flat = [item for source in rows for item in picks[source]]
    if field == "E_H":
        cmap, norm, unit = "RdBu_r", base._symmetric_norm(flat), "m"
        name = "$E_H$, 850-500 hPa"
    else:
        cmap, norm, unit = "YlOrRd", base._magnitude_norm(flat), "m s$^{-1}$"
        name = "$|V_a|$, 500 hPa"
    with plt.rc_context(base.STYLE):
        figure = plt.figure(
            figsize=(base.PANEL_IN[0] * len(days) + 1.6,
                     base.PANEL_IN[1] * 4 + 0.6),
            layout="constrained",
        )
        grid = figure.add_gridspec(4, len(days))
        upper, mesh = [], None
        for row, source in enumerate(rows):
            for column, day in enumerate(days):
                axis = base._new_axes(figure, grid[row, column])
                mesh = base._draw_map(axis, picks[source][column], cmap,
                                      norm)
                if field == "speed_a":
                    base._draw_contours(axis, maps["Z500"].sel(
                        source=source, lead_day=day))
                _draw_box(axis, region)
                if row == 0:
                    axis.set_title(f"Day +{day}")
                if column == 0:
                    axis.text(-0.32, 0.5, labels[source], rotation=90,
                              transform=axis.transAxes, ha="center",
                              va="center", fontweight="bold")
                upper.append(axis)
        figure.colorbar(mesh, ax=upper, shrink=0.8,
                        label=f"{name} ({unit})")
        lower, delta = [], None
        for column, day in enumerate(days):
            axis = base._new_axes(figure, grid[3, column])
            delta = base._draw_map(axis, differences[column], "RdBu_r",
                                   base._symmetric_norm(differences))
            _draw_box(axis, region)
            if column == 0:
                axis.text(-0.32, 0.5, "Steered - original", rotation=90,
                          transform=axis.transAxes, ha="center",
                          va="center", fontweight="bold")
            lower.append(axis)
        figure.colorbar(delta, ax=lower, shrink=0.8,
                        label=f"$\\Delta$ {name} ({unit})")
        figure.suptitle(title, fontweight="bold")
        return base._save(figure, path, dpi)


def draw_run(
        output_dir: Path,
        dpi: int = 300,
        gamma: float | None = None,
) -> list[Path]:
    r'''Every figure of every case and of the event mean.

    Examples
    --------
    >>> draw_run(Path("swap/run"), dpi=100)  # doctest: +SKIP
    '''
    directory = Path(output_dir)
    with open(directory / swap.PARAMETERS_FILE) as stream:
        parameters = json.load(stream)
    order = list(parameters["sources"])
    gammas = {str(key): float(value)
              for key, value in parameters["gammas"].items()}
    region = tuple(parameters["region"])
    labels = _labels(order, gammas)
    steered = choose_steered(gammas, gamma)
    hydro = pd.read_csv(directory / swap.HYDRO_FILE,
                        parse_dates=["init_date"], dtype={"target": str})
    geo = pd.read_csv(directory / swap.GEO_FILE,
                      parse_dates=["init_date"], dtype={"target": str})
    background = pd.read_csv(directory / swap.BACKGROUND_FILE,
                             dtype={"target": str})
    with xr.open_dataset(directory / swap.MAPS_FILE) as stored:
        maps = stored.load()
    values = long_metrics(hydro, geo)
    written = []
    for init in sorted(values["init_date"].unique()):
        stamp = pd.Timestamp(init)
        case_dir = directory / f"{stamp:%Y-%m-%d}"
        band = background[background["group"] == swap.season_of(stamp)]
        title = f"Forecasts from {stamp:%Y-%m-%d} 00 UTC"
        written.append(plot_series(
            values[values["init_date"] == init], band, order, gammas,
            title, case_dir / SERIES_FILE, dpi))
        case_maps = maps.sel(init=stamp)
        written.append(plot_maps(case_maps, "E_H", steered, labels, region,
                                 title, case_dir / HYDRO_MAPS_FILE, dpi))
        written.append(plot_maps(case_maps, "speed_a", steered, labels,
                                 region, title, case_dir / GEO_MAPS_FILE,
                                 dpi))
    mean = values.groupby(["kind", "target", "source", "lead_hours",
                           "metric"], as_index=False)["value"].mean()
    count = values["init_date"].nunique()
    title = f"Mean over {count} cases"
    event_dir = directory / EVENT_DIR
    band = background[background["group"] == swap.EVENT_GROUP]
    written.append(plot_series(mean, band, order, gammas, title,
                               event_dir / SERIES_FILE, dpi))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_maps = maps.mean("init", skipna=True)
    written.append(plot_maps(mean_maps, "E_H", steered, labels, region,
                             title, event_dir / HYDRO_MAPS_FILE, dpi))
    written.append(plot_maps(mean_maps, "speed_a", steered, labels, region,
                             title, event_dir / GEO_MAPS_FILE, dpi))
    return written


def main(argv: list[str] | None = None) -> list[Path]:
    r'''Redraw the figures of a finished run.

    Examples
    --------
    >>> main(["evaluation/physical_balance/swap/run"])  # doctest: +SKIP
    '''
    args = build_parser().parse_args(argv)
    written = draw_run(args.run_output, args.dpi, args.gamma)
    for path in written:
        print(f"Wrote {path}")
    return written


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run every test and doctest**

```bash
$PY -m pytest tests/test_physical_balance_swap.py \
    --doctest-modules \
    evaluation/physical_balance/analyze_swap_balance.py \
    evaluation/physical_balance/plot_swap_balance.py \
    -q --no-cov -p no:cacheprovider
```

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add tests/test_physical_balance_swap.py
git commit -m "test: figures of the swap forecast balance"
```

---

### Task 4: Real runs

- [ ] **Step 1: Re-export both runs (GPU)**

```bash
$PY -m evaluation.sae.wave_flow.export_multilevel --init-group blocking --overwrite
$PY -m evaluation.sae.wave_flow.export_multilevel --init-group non_blocking --overwrite
```

- [ ] **Step 2: Analyse**

```bash
SP=/net/libre/camelot/chaopeng.ji/data/more_level_val_data/era5_surface_pressure_5p625.nc
$PY -m evaluation.physical_balance.analyze_swap_balance --init-group blocking --surface-pressure $SP
$PY -m evaluation.physical_balance.analyze_swap_balance --init-group non_blocking --surface-pressure $SP
```

Expected: `evaluation/physical_balance/swap/<run>/` holds the tables,
the maps NetCDF and the figures per case and `event_mean/`.

- [ ] **Step 3: Commit the plan**

```bash
git add docs/superpowers/plans/2026-11-23-swap-physical-balance.md
git commit -m "docs: plan swap forecast balance"
```
