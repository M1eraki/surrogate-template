# ERA5 Physical Balance Reference Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: use
> superpowers:subagent-driven-development (preferred) or
> superpowers:executing-plans to implement this plan task by task.

**Goal:** Measure the hydrostatic and geostrophic balance of ERA5 on the
5.625 deg grid over 0-60 E, 35-85 N, as the reference for later
Original/Steered diagnostics.

**Spec:** `docs/superpowers/specs/2026-11-23-era5-physical-balance-design.md`

**Architecture:** A new package `evaluation/physical_balance/`.
- `physics.py` holds the pure formulas.
- `common.py` holds data, units, region and statistics.
- Four thin command-line scripts:
  - two analyses write NetCDF and CSV;
  - a plotting script reads only those files;
  - a validation script writes a Markdown report.

The tests use synthetic, analytic fields. The data loader is
monkeypatched to serve in-memory packed stores, as
`tests/test_sae_wave_flow_train_flux_capacity.py` does, so no zarr file
is written.

**Tech stack:** numpy, pandas, xarray, matplotlib, cartopy (optional),
pytest.

**Conventions**

- `PY=/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python`.
- Single-file test runs need `--no-cov -p no:cacheprovider`.
- `evaluation/` is a symlink outside git, so only `tests/` and `docs/`
  are committed.
- Never `cd` out of the repository.
- Code style follows `.claude/rules/python-coding-style.md`:
  - lines < 80;
  - NumPy `r'''` docstrings;
  - type hints;
  - three import groups.

## File map

| File | Responsibility |
|---|---|
| `evaluation/physical_balance/__init__.py` | Package docstring |
| `evaluation/physical_balance/physics.py` | T_v, thicknesses, layer nodes, level validity, f, spherical derivatives, geostrophic and ageostrophic wind, force residual, angle |
| `evaluation/physical_balance/common.py` | CLI data options, opening and normalising data, loading by name and level, surface pressure, unit checks, time axis, region, weights, weighted statistics, groups, writers, Markdown tables |
| `evaluation/physical_balance/analyze_era5_hydrostatic_balance.py` | H_Z, H_T and E_H; metrics; aggregation |
| `evaluation/physical_balance/analyze_era5_geostrophic_balance.py` | U_g, V_g, U_a, V_a, speeds, angle and force residual; metrics; aggregation |
| `evaluation/physical_balance/plot_era5_balance.py` | Figures 1-4 from the outputs |
| `evaluation/physical_balance/validate_era5_balance.py` | `era5_balance_validation.md` |
| `tests/test_physical_balance_physics.py` | Unit tests of `physics` (spec checks 1-8 and 10) |
| `tests/test_physical_balance_common.py` | Unit tests of `common` (checks 3, 9 and 12) |
| `tests/test_physical_balance_scripts.py` | End-to-end tests of the four scripts (checks 8, 9 and 11) |

---

### Task 1: Package and hydrostatic formulas

**Files:**
- Create `evaluation/physical_balance/__init__.py`.
- Create `evaluation/physical_balance/physics.py`, holding the
  hydrostatic part.
- Create `tests/test_physical_balance_physics.py`.

- [ ] **Step 1: Write the failing tests**

`tests/test_physical_balance_physics.py`:

```python
# -*- coding: utf-8 -*-
r'''Tests for evaluation/physical_balance/physics.py.

Analytic checks of the hypsometric equation, the ln p trapezoid and its
direction, geopotential against height, the validity of levels over
high terrain, the geostrophic wind and force residual on the 5.625 deg
model grid, f, the periodic longitude, the polar rows and the second
order convergence of the centred differences.
'''

# System modules

# External modules
import numpy as np
import pytest

# Internal modules
from evaluation.physical_balance import physics


LATITUDE = -87.1875 + 5.625 * np.arange(32)
LONGITUDE = 5.625 * np.arange(64)
LEVELS = np.array([850.0, 700.0, 600.0, 500.0])
T0 = 250.0
U0 = 10.0
# Centred differences over two cells of h: d/dx sin(x) = cos(x) sinc.
H = np.deg2rad(5.625)
SINC = np.sin(H) / H


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_grid(resolution: float) -> tuple[np.ndarray, np.ndarray]:
    r'''Latitude and longitude of a global grid of cell centres.'''
    n_lat = int(round(180.0 / resolution))
    n_lon = int(round(360.0 / resolution))
    latitude = -90.0 + resolution * (np.arange(n_lat) + 0.5)
    return latitude, resolution * np.arange(n_lon)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestHydrostaticUnittest:
    r'''Thickness from geopotential and from temperature.'''

    def test_isothermal_thickness_matches_hypsometric_equation(
            self,
    ) -> None:
        r'''H_T = H_Z = (R_d T0 / g0) ln(850 / 500) for T = T0.'''
        geopotential = -physics.R_DRY * T0 * np.log(LEVELS / 1000.0)
        expected = physics.R_DRY / physics.G0 * T0 * np.log(850.0 / 500.0)

        h_t = physics.thickness_from_temperature(
            np.full(4, T0), LEVELS, 850.0, 500.0,
        )
        h_z = physics.thickness_from_geopotential(
            geopotential[3], geopotential[0],
        )

        assert float(h_t) == pytest.approx(expected, rel=1e-12)
        assert float(h_z) == pytest.approx(expected, rel=1e-12)
        assert expected == pytest.approx(3883.0, abs=1.0)

    def test_linear_temperature_in_ln_p_is_exact(self) -> None:
        r'''The trapezoid integrates T linear in ln p exactly.'''
        temperature = 250.0 + 20.0 * np.log(LEVELS / 500.0)
        span = np.log(850.0 / 500.0)
        expected = (physics.R_DRY / physics.G0
                    * (250.0 * span + 10.0 * span ** 2))

        h_t = physics.thickness_from_temperature(
            temperature, LEVELS, 850.0, 500.0,
        )

        assert float(h_t) == pytest.approx(expected, rel=1e-12)

    def test_bound_between_levels_is_interpolated_in_ln_p(self) -> None:
        r'''A bottom at 800 hPa is interpolated between 850 and 700.'''
        temperature = 250.0 + 20.0 * np.log(LEVELS / 500.0)
        span = np.log(800.0 / 500.0)
        expected = (physics.R_DRY / physics.G0
                    * (250.0 * span + 10.0 * span ** 2))

        h_t = physics.thickness_from_temperature(
            temperature, LEVELS, 800.0, 500.0,
        )

        assert float(h_t) == pytest.approx(expected, rel=1e-12)
        assert physics.layer_pressures(LEVELS, 800.0, 500.0).tolist() == [
            500.0, 600.0, 700.0, 800.0,
        ]

    def test_level_order_keeps_a_positive_thickness(self) -> None:
        r'''Reversed levels give the same positive H_T, in m.'''
        temperature = np.array([280.0, 270.0, 262.0, 255.0])

        forward = physics.thickness_from_temperature(
            temperature, LEVELS, 850.0, 500.0,
        )
        backward = physics.thickness_from_temperature(
            temperature[::-1], LEVELS[::-1], 850.0, 500.0,
        )

        assert float(forward) > 3000.0
        assert float(backward) == pytest.approx(float(forward), rel=1e-14)

    def test_thickness_along_the_level_axis_of_fields(self) -> None:
        r'''Fields (time, level, lat, lon) give H_T (time, lat, lon).'''
        fields = np.full((2, 4, 3, 5), T0)
        expected = physics.R_DRY / physics.G0 * T0 * np.log(850.0 / 500.0)

        h_t = physics.thickness_from_temperature(
            fields, LEVELS, 850.0, 500.0, axis=1,
        )

        assert h_t.shape == (2, 3, 5)
        np.testing.assert_allclose(h_t, expected, rtol=1e-12)

    def test_geopotential_and_height_give_one_thickness(self) -> None:
        r'''Phi is divided by g0 once; height is not divided again.'''
        from_phi = physics.thickness_from_geopotential(
            physics.G0 * 5500.0, physics.G0 * 1500.0, "geopotential",
        )
        from_height = physics.thickness_from_geopotential(
            5500.0, 1500.0, "gpm",
        )

        assert float(from_phi) == pytest.approx(4000.0, rel=1e-12)
        assert float(from_height) == 4000.0

    def test_virtual_temperature_adds_the_humidity_term(self) -> None:
        r'''T_v = T (1 + 0.61 q); without q it is T.'''
        virtual = physics.virtual_temperature(np.array(300.0),
                                              np.array(0.01))
        dry = physics.virtual_temperature(np.array(300.0))

        assert float(virtual) == pytest.approx(301.83, rel=1e-12)
        assert float(dry) == 300.0


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestHydrostaticErrors:
    r'''Layers beyond the levels and unknown units are refused.'''

    def test_layer_beyond_the_levels_is_not_extrapolated(self) -> None:
        r'''A bottom at 1000 hPa needs levels down to 1000 hPa.'''
        with pytest.raises(ValueError, match="extrapolated"):
            physics.thickness_from_temperature(
                np.full(4, T0), LEVELS, 1000.0, 500.0,
            )

    def test_top_must_have_the_smaller_pressure(self) -> None:
        r'''A layer written top first is refused.'''
        with pytest.raises(ValueError, match="smaller pressure"):
            physics.layer_pressures(LEVELS, 500.0, 850.0)

    def test_unknown_geopotential_units(self) -> None:
        r'''Only geopotential and gpm are known.'''
        with pytest.raises(ValueError, match="units"):
            physics.thickness_from_geopotential(1.0, 0.0, "dam")
```

- [ ] **Step 2: Run it to verify it fails**

```bash
$PY -m pytest tests/test_physical_balance_physics.py -q --no-cov \
    -p no:cacheprovider
```

Expected: an ImportError, because `evaluation.physical_balance` does not
exist yet.

- [ ] **Step 3: Write the package and the hydrostatic formulas**

`evaluation/physical_balance/__init__.py`:

```python
# -*- coding: utf-8 -*-
r'''Hydrostatic and geostrophic balance of ERA5 on the model grid.'''
```

`evaluation/physical_balance/physics.py` (the module docstring, header,
constants and the hydrostatic functions; Task 2 appends the rest):

```python
#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Formulas of hydrostatic and geostrophic balance on a lat-lon grid.

Every function works on numpy arrays.  Horizontal fields end with the
axes ``(latitude, longitude)``: latitude strictly increasing (south to
north) and longitude an evenly spaced, increasing full circle, both in
degrees and converted to radians here.

Hydrostatic balance
    H_Z = (Phi_top - Phi_bottom) / g0 and
    H_T = (R_d / g0) int T_v d ln p, trapezoids in ln p from the
    layer's top to its bottom, so H_T > 0.  A layer bound between two
    levels takes the values interpolated linearly in ln p; nothing is
    extrapolated.

Geostrophic balance
    f = 2 Omega sin(phi), NaN within ``EQUATOR_BAND_DEG`` of the
    equator; U_g = -(1 / (f a)) dPhi/dphi and
    V_g = (1 / (f a cos(phi))) dPhi/dlambda by centred differences,
    periodic in longitude, NaN on the first and last latitude.  The
    force residual R_x = -(1 / (a cos(phi))) dPhi/dlambda + f V and
    R_y = -(1 / a) dPhi/dphi - f U equals f V_a and -f U_a.
'''

# System modules
from __future__ import annotations

# External modules
import numpy as np


__all__ = [
    "EARTH_RADIUS", "G0", "OMEGA", "R_DRY", "ageostrophic_wind",
    "coriolis", "force_residual", "geostrophic_wind", "layer_pressures",
    "level_valid", "spherical_gradients", "stencil_valid",
    "thickness_from_geopotential", "thickness_from_temperature",
    "value_at_pressure", "virtual_temperature", "wind_angle",
]

R_DRY = 287.05
G0 = 9.80665
OMEGA = 7.292115e-5
EARTH_RADIUS = 6371000.0
VIRTUAL_FACTOR = 0.61
# f vanishes at the equator: no geostrophic wind is formed closer.
EQUATOR_BAND_DEG = 10.0
GEOPOTENTIAL_UNITS = ("geopotential", "gpm")
# Relative tolerance under which two pressures are one level.
PRESSURE_TOLERANCE = 1.0e-9


def virtual_temperature(
        temperature: np.ndarray,
        specific_humidity: np.ndarray | None = None,
) -> np.ndarray:
    r'''Virtual temperature T (1 + 0.61 q), or T without humidity.

    Parameters
    ----------
    temperature : np.ndarray
        Temperature, K.
    specific_humidity : np.ndarray or None
        Specific humidity, kg kg-1; None gives the dry-air
        approximation T_v = T.

    Returns
    -------
    np.ndarray
        Virtual temperature, K, float64.

    Examples
    --------
    >>> round(float(virtual_temperature(np.array(300.0),
    ...                                 np.array(0.01))), 6)
    301.83
    >>> float(virtual_temperature(np.array(300.0)))
    300.0
    '''
    values = np.asarray(temperature, dtype=np.float64)
    if specific_humidity is None:
        return values.copy()
    humidity = np.asarray(specific_humidity, dtype=np.float64)
    return values * (1.0 + VIRTUAL_FACTOR * humidity)


def thickness_from_geopotential(
        top: np.ndarray,
        bottom: np.ndarray,
        units: str = "geopotential",
) -> np.ndarray:
    r'''Layer thickness H_Z from the geopotential of its bounds, m.

    Parameters
    ----------
    top, bottom : np.ndarray
        Geopotential (m2 s-2) or geopotential height (m) at the top and
        the bottom of the layer.
    units : {"geopotential", "gpm"}
        Units of ``top`` and ``bottom``: geopotential is divided by g0,
        height is not.

    Returns
    -------
    np.ndarray
        H_Z = Z_top - Z_bottom, m.

    Raises
    ------
    ValueError
        If ``units`` is unknown.

    Examples
    --------
    >>> round(float(thickness_from_geopotential(G0 * 5500.0,
    ...                                         G0 * 1500.0)), 6)
    4000.0
    >>> float(thickness_from_geopotential(5500.0, 1500.0, "gpm"))
    4000.0
    '''
    if units not in GEOPOTENTIAL_UNITS:
        raise ValueError(
            f"units must be one of {GEOPOTENTIAL_UNITS}, got {units!r}."
        )
    difference = (np.asarray(top, dtype=np.float64)
                  - np.asarray(bottom, dtype=np.float64))
    return difference / G0 if units == "geopotential" else difference


def layer_pressures(
        pressure: np.ndarray,
        bottom: float,
        top: float,
) -> np.ndarray:
    r'''Trapezoid nodes of a layer: its top, the levels between, its bottom.

    Parameters
    ----------
    pressure : np.ndarray
        Available levels, hPa, in any order.
    bottom, top : float
        Layer bounds, hPa, ``top < bottom``.

    Returns
    -------
    np.ndarray
        Node pressures, hPa, increasing.

    Raises
    ------
    ValueError
        If ``top >= bottom`` or a bound lies outside the levels:
        nothing is extrapolated.

    Examples
    --------
    >>> layer_pressures(np.array([1000, 850, 700, 600, 500, 400]),
    ...                 850, 500).tolist()
    [500.0, 600.0, 700.0, 850.0]
    >>> layer_pressures(np.array([1000, 700, 500]), 850, 500).tolist()
    [500.0, 700.0, 850.0]
    '''
    levels = np.unique(np.asarray(pressure, dtype=np.float64))
    bottom, top = float(bottom), float(top)
    if not top < bottom:
        raise ValueError(
            f"The layer top {top:g} hPa must have a smaller pressure "
            f"than its bottom {bottom:g} hPa."
        )
    slack = 1.0 + PRESSURE_TOLERANCE
    if top * slack < levels.min() or bottom > levels.max() * slack:
        raise ValueError(
            f"Layer {bottom:g}-{top:g} hPa reaches beyond the levels "
            f"{levels.tolist()}; nothing is extrapolated."
        )
    inside = levels[(levels > top * slack) & (levels * slack < bottom)]
    return np.concatenate([[top], inside, [bottom]])


def value_at_pressure(
        values: np.ndarray,
        pressure: np.ndarray,
        target: float,
        axis: int = 0,
) -> np.ndarray:
    r'''Values at ``target`` hPa: the level itself, else linear in ln p.

    Parameters
    ----------
    values : np.ndarray
        Field with the levels along ``axis``.
    pressure : np.ndarray
        Levels of ``values``, hPa, in any order.
    target : float
        Pressure wanted, hPa.
    axis : int
        Level axis of ``values``.

    Returns
    -------
    np.ndarray
        ``values`` without ``axis``, float64.

    Raises
    ------
    ValueError
        If ``target`` lies outside the levels.

    Examples
    --------
    >>> round(float(value_at_pressure(np.array([0.0, 10.0]),
    ...                               np.array([1000.0, 100.0]),
    ...                               float(np.sqrt(1.0e5)))), 6)
    5.0
    '''
    levels = np.asarray(pressure, dtype=np.float64)
    data = np.asarray(values, dtype=np.float64)
    log_levels = np.log(levels)
    log_target = np.log(float(target))
    exact = np.flatnonzero(
        np.abs(log_levels - log_target) <= PRESSURE_TOLERANCE,
    )
    if exact.size:
        return np.take(data, int(exact[0]), axis=axis)
    below = np.flatnonzero(log_levels < log_target)
    above = np.flatnonzero(log_levels > log_target)
    if not below.size or not above.size:
        raise ValueError(
            f"{float(target):g} hPa lies outside the levels "
            f"{levels.tolist()}; nothing is extrapolated."
        )
    low = int(below[np.argmax(log_levels[below])])
    high = int(above[np.argmin(log_levels[above])])
    weight = ((log_target - log_levels[low])
              / (log_levels[high] - log_levels[low]))
    return ((1.0 - weight) * np.take(data, low, axis=axis)
            + weight * np.take(data, high, axis=axis))


def thickness_from_temperature(
        temperature: np.ndarray,
        pressure: np.ndarray,
        bottom: float,
        top: float,
        axis: int = 0,
) -> np.ndarray:
    r'''Thickness H_T = (R_d / g0) int T_v d ln p of a layer, m.

    Trapezoids in ln p over ``layer_pressures``, from the top to the
    bottom, so the result is positive for any level order.

    Parameters
    ----------
    temperature : np.ndarray
        Virtual (or dry) temperature, K, levels along ``axis``.
    pressure : np.ndarray
        Levels, hPa.
    bottom, top : float
        Layer bounds, hPa.
    axis : int
        Level axis.

    Returns
    -------
    np.ndarray
        H_T without ``axis``, m.

    Raises
    ------
    ValueError
        As ``layer_pressures``.

    Examples
    --------
    >>> levels = np.array([850.0, 700.0, 600.0, 500.0])
    >>> h_t = thickness_from_temperature(np.full(4, 250.0), levels,
    ...                                  850.0, 500.0)
    >>> bool(np.isclose(h_t, R_DRY / G0 * 250.0 * np.log(850 / 500)))
    True
    '''
    nodes = layer_pressures(pressure, bottom, top)
    values = [value_at_pressure(temperature, pressure, node, axis)
              for node in nodes]
    logs = np.log(nodes)
    total = np.zeros(np.shape(values[0]))
    for index in range(nodes.size - 1):
        total = total + (0.5 * (values[index] + values[index + 1])
                         * (logs[index + 1] - logs[index]))
    return R_DRY / G0 * total
```

- [ ] **Step 4: Run the tests and doctests to verify they pass**

```bash
$PY -m pytest tests/test_physical_balance_physics.py \
    --doctest-modules evaluation/physical_balance/physics.py \
    -q --no-cov -p no:cacheprovider
```

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add tests/test_physical_balance_physics.py
git commit -m "test: hydrostatic formulas of the ERA5 balance check"
```

---

### Task 2: Validity, derivatives, geostrophic wind and residuals

**Files:**
- Modify `evaluation/physical_balance/physics.py` (append the functions
  below).
- Modify `tests/test_physical_balance_physics.py` (append the classes
  below).

- [ ] **Step 1: Append the failing tests**

```python
class TestGeostrophicUnittest:
    r'''f, derivatives, geostrophic wind, residuals and validity.'''

    def test_coriolis_value_and_equator_band(self) -> None:
        r'''f(45 N) = 1.0313e-4 s-1, negative south, NaN near 0.'''
        assert float(physics.coriolis(np.array(45.0))) == pytest.approx(
            1.0313e-4, rel=1e-4,
        )
        assert float(physics.coriolis(np.array(-45.0))) < 0.0
        assert np.isnan(physics.coriolis(np.array([5.0, -9.9]))).all()

    def test_uniform_westerly_from_cosine_geopotential(self) -> None:
        r'''Phi = 2 Omega a U0 cos(phi) gives U_g = U0 sinc, V_g = 0.'''
        profile = (2.0 * physics.OMEGA * physics.EARTH_RADIUS * U0
                   * np.cos(np.deg2rad(LATITUDE)))
        field = np.repeat(profile[:, None], LONGITUDE.size, axis=1)

        u_g, v_g = physics.geostrophic_wind(field, LATITUDE, LONGITUDE)

        rows = np.abs(LATITUDE[1:-1]) >= 10.0
        np.testing.assert_allclose(u_g[1:-1][rows], U0 * SINC, rtol=1e-10)
        assert float(np.nanmax(np.abs(v_g))) == 0.0
        assert 1.0 - SINC == pytest.approx(H ** 2 / 6.0, rel=1e-2)

    def test_meridional_wind_from_a_longitude_wave(self) -> None:
        r'''Phi = A sin(lambda) gives the analytic V_g, U_g = 0.'''
        amplitude = 1.0e4
        lam = np.deg2rad(LONGITUDE)
        phi = np.deg2rad(LATITUDE)
        field = amplitude * np.tile(np.sin(lam), (LATITUDE.size, 1))
        f = 2.0 * physics.OMEGA * np.sin(phi)
        expected = (amplitude * np.cos(lam)[None, :] * SINC
                    / (f * physics.EARTH_RADIUS * np.cos(phi))[:, None])

        u_g, v_g = physics.geostrophic_wind(field, LATITUDE, LONGITUDE)

        rows = np.abs(LATITUDE) >= 10.0
        np.testing.assert_allclose(v_g[rows], expected[rows], rtol=1e-10,
                                   atol=1e-12)
        inner = rows[1:-1]
        np.testing.assert_allclose(u_g[1:-1][inner], 0.0, atol=1e-12)

    def test_force_residual_identity_and_balanced_zero(self) -> None:
        r'''R_x = f V_a, R_y = -f U_a; a geostrophic wind gives 0.'''
        rng = np.random.default_rng(seed=19921225)
        lam = np.deg2rad(LONGITUDE)
        field = 5.0e4 + 1.0e4 * np.outer(np.cos(np.deg2rad(LATITUDE)),
                                         np.sin(2.0 * lam))
        u_g, v_g = physics.geostrophic_wind(field, LATITUDE, LONGITUDE)
        u = u_g + rng.normal(size=u_g.shape)
        v = v_g + rng.normal(size=v_g.shape)
        f = physics.coriolis(LATITUDE)[:, None]

        r_x, r_y, pgf = physics.force_residual(field, u, v, LATITUDE,
                                               LONGITUDE)
        balanced = physics.force_residual(field, u_g, v_g, LATITUDE,
                                          LONGITUDE)

        np.testing.assert_allclose(r_x, f * (v - v_g), rtol=1e-9,
                                   atol=1e-15)
        np.testing.assert_allclose(r_y, -f * (u - u_g), rtol=1e-9,
                                   atol=1e-15)
        rows = np.abs(LATITUDE) >= 10.0
        np.testing.assert_allclose(
            pgf[rows], (np.abs(f) * np.hypot(u_g, v_g))[rows], rtol=1e-9,
        )
        assert float(np.nanmax(np.abs(balanced[0]))) < 1e-15
        assert float(np.nanmax(np.abs(balanced[1]))) < 1e-15

    def test_ageostrophic_wind_is_the_difference(self) -> None:
        r'''U = U_g + 1 gives U_a = 1; the speed is the vector norm.'''
        u_a, v_a, speed = physics.ageostrophic_wind(
            np.array([11.0]), np.array([3.0]), np.array([10.0]),
            np.array([7.0]),
        )

        assert u_a.tolist() == [1.0]
        assert v_a.tolist() == [-4.0]
        assert speed[0] == pytest.approx(np.sqrt(17.0))

    def test_wind_angle_masks_slow_winds(self) -> None:
        r'''Perpendicular winds are 90 deg apart; slow ones are NaN.'''
        angle = physics.wind_angle(
            np.array([10.0, 1.0]), np.array([0.0, 0.0]),
            np.array([0.0, 1.0]), np.array([10.0, 0.0]), 5.0,
        )

        assert angle[0] == pytest.approx(90.0)
        assert np.isnan(angle[1])

    def test_high_terrain_invalidates_850_and_its_stencil(self) -> None:
        r'''sp = 840 hPa: 850 hPa invalid there and for its neighbours.'''
        surface = np.full((5, 6), 101000.0)
        surface[2, 3] = 84000.0
        expected = np.ones((5, 6), dtype=bool)
        expected[[0, -1]] = False
        for row, column in ((2, 3), (1, 3), (3, 3), (2, 2), (2, 4)):
            expected[row, column] = False

        valid_850 = physics.level_valid(850.0, surface)
        valid_700 = physics.level_valid(700.0, surface)

        assert not valid_850[2, 3]
        assert valid_700.all()
        np.testing.assert_array_equal(physics.stencil_valid(valid_850),
                                      expected)


class TestGeostrophicEdgeCases:
    r'''Periodic longitude, polar rows and the order of accuracy.'''

    def test_periodic_longitude_wraps_at_zero(self) -> None:
        r'''The 0 E column uses 354.375 E: d sin / d lambda = sinc.'''
        lam = np.deg2rad(LONGITUDE)
        field = np.tile(np.sin(lam), (LATITUDE.size, 1))

        _, d_lambda = physics.spherical_gradients(field, LATITUDE,
                                                  LONGITUDE)

        np.testing.assert_allclose(d_lambda[10], np.cos(lam) * SINC,
                                   atol=1e-12)
        assert d_lambda[10, 0] == pytest.approx(SINC, rel=1e-12)

    def test_polar_rows_have_no_meridional_derivative(self) -> None:
        r'''The first and last latitude are NaN, the next ones not.'''
        field = np.tile(np.cos(np.deg2rad(LATITUDE))[:, None], (1, 64))

        d_phi, _ = physics.spherical_gradients(field, LATITUDE, LONGITUDE)

        assert np.isnan(d_phi[[0, -1]]).all()
        assert np.isfinite(d_phi[1:-1]).all()

    def test_centred_differences_are_second_order(self) -> None:
        r'''Four times finer gives about sixteen times smaller errors.'''
        errors = []
        for resolution in (5.625, 1.40625):
            latitude, longitude = _make_grid(resolution)
            lam = np.deg2rad(longitude)
            field = np.tile(np.sin(3.0 * lam), (latitude.size, 1))
            _, d_lambda = physics.spherical_gradients(field, latitude,
                                                      longitude)
            errors.append(np.max(np.abs(d_lambda[0]
                                        - 3.0 * np.cos(3.0 * lam))))

        assert errors[0] / errors[1] == pytest.approx(16.0, rel=0.05)

    def test_wider_stencil_halves_the_resolution(self) -> None:
        r'''step=2 differences over 4 cells; the two polar rows twice.'''
        lam = np.deg2rad(LONGITUDE)
        field = np.tile(np.sin(lam), (LATITUDE.size, 1))

        d_phi, d_lambda = physics.spherical_gradients(
            field, LATITUDE, LONGITUDE, step=2,
        )

        sinc_2 = np.sin(2.0 * H) / (2.0 * H)
        np.testing.assert_allclose(d_lambda[10], np.cos(lam) * sinc_2,
                                   atol=1e-12)
        assert np.isnan(d_phi[[0, 1, -2, -1]]).all()


class TestGeostrophicErrors:
    r'''Grids the derivatives cannot use are refused.'''

    def test_descending_latitude_is_refused(self) -> None:
        r'''Latitude must run south to north.'''
        with pytest.raises(ValueError, match="south to north"):
            physics.spherical_gradients(np.zeros((32, 64)),
                                        LATITUDE[::-1], LONGITUDE)

    def test_partial_longitude_circle_is_refused(self) -> None:
        r'''Periodic differences need the full circle.'''
        with pytest.raises(ValueError, match="full circle"):
            physics.spherical_gradients(np.zeros((32, 10)), LATITUDE,
                                        LONGITUDE[:10])
```

- [ ] **Step 2: Run them to verify they fail**

```bash
$PY -m pytest tests/test_physical_balance_physics.py -q --no-cov \
    -p no:cacheprovider
```

Expected: AttributeError, because `coriolis` and the other new functions
are missing.

- [ ] **Step 3: Append to `evaluation/physical_balance/physics.py`**

```python
def level_valid(
        pressure_hpa: float,
        surface_pressure: np.ndarray,
) -> np.ndarray:
    r'''Whether a pressure level lies above the ground, p < sp.

    Parameters
    ----------
    pressure_hpa : float
        Level, hPa.
    surface_pressure : np.ndarray
        Surface pressure, Pa; NaN gives False.

    Returns
    -------
    np.ndarray
        Boolean, the shape of ``surface_pressure``.

    Examples
    --------
    >>> level_valid(850.0, np.array([101000.0, 84000.0, np.nan])).tolist()
    [True, False, False]
    '''
    surface = np.asarray(surface_pressure, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return float(pressure_hpa) * 100.0 < surface


def stencil_valid(valid: np.ndarray) -> np.ndarray:
    r'''Cells whose centred-difference stencil is entirely valid.

    A cell needs itself, its western and eastern neighbours (periodic)
    and its southern and northern neighbours; the first and last
    latitude have no stencil.

    Parameters
    ----------
    valid : np.ndarray
        Boolean, ``(..., latitude, longitude)``.

    Returns
    -------
    np.ndarray
        Boolean, the shape of ``valid``.

    Examples
    --------
    >>> flags = np.ones((3, 4), dtype=bool)
    >>> flags[1, 1] = False
    >>> stencil_valid(flags).astype(int).tolist()
    [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0]]
    '''
    flags = np.asarray(valid, dtype=bool)
    result = (flags & np.roll(flags, 1, axis=-1)
              & np.roll(flags, -1, axis=-1))
    north = np.zeros_like(flags)
    south = np.zeros_like(flags)
    north[..., :-1, :] = flags[..., 1:, :]
    south[..., 1:, :] = flags[..., :-1, :]
    return result & north & south


def coriolis(
        latitude: np.ndarray,
        band: float = EQUATOR_BAND_DEG,
) -> np.ndarray:
    r'''Coriolis parameter f = 2 Omega sin(phi), NaN near the equator.

    Parameters
    ----------
    latitude : np.ndarray
        Latitude, degrees.
    band : float
        Half-width of the equatorial band left NaN, degrees.

    Returns
    -------
    np.ndarray
        f, s-1.

    Examples
    --------
    >>> round(float(coriolis(np.array(45.0))) * 1.0e4, 4)
    1.0313
    >>> bool(np.isnan(coriolis(np.array(5.0))))
    True
    '''
    lat = np.asarray(latitude, dtype=np.float64)
    f = 2.0 * OMEGA * np.sin(np.deg2rad(lat))
    return np.where(np.abs(lat) < float(band), np.nan, f)


def _check_grid(
        latitude: np.ndarray,
        longitude: np.ndarray,
        shape: tuple[int, ...],
) -> None:
    r'''Require the grid the centred differences assume.'''
    if tuple(shape[-2:]) != (latitude.size, longitude.size):
        raise ValueError(
            f"Field shape {tuple(shape)} does not end with (latitude "
            f"{latitude.size}, longitude {longitude.size})."
        )
    if latitude.size < 3 or np.any(np.diff(latitude) <= 0.0):
        raise ValueError(
            "Latitude must increase strictly, south to north, over at "
            "least three rows."
        )
    steps = np.diff(longitude)
    full = (longitude.size >= 3 and np.all(steps > 0.0)
            and np.allclose(steps, steps[0])
            and np.isclose(steps[0] * longitude.size, 360.0))
    if not full:
        raise ValueError(
            "Longitude must be an evenly spaced, increasing full circle "
            "for periodic differences."
        )


def spherical_gradients(
        field: np.ndarray,
        latitude: np.ndarray,
        longitude: np.ndarray,
        step: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    r'''Centred derivatives d/dphi and d/dlambda, per radian.

    Longitude differences are periodic, (X_i+s - X_i-s) / (2 s dlambda);
    latitude differences are (X_j+s - X_j-s) / (phi_j+s - phi_j-s), NaN
    on the ``step`` rows at each end.  ``step = 2`` spans four cells
    instead of two, for the grid sensitivity.

    Parameters
    ----------
    field : np.ndarray
        ``(..., latitude, longitude)``.
    latitude, longitude : np.ndarray
        Grid, degrees (``_check_grid``).
    step : int
        Neighbour distance in cells.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``dX/dphi`` and ``dX/dlambda``, the shape of ``field``.

    Raises
    ------
    ValueError
        If the grid is not as required or ``step < 1``.

    Examples
    --------
    >>> lat = np.array([-10.0, 0.0, 10.0])
    >>> lon = np.arange(4) * 90.0
    >>> field = np.tile(np.sin(np.deg2rad(lon)), (3, 1))
    >>> d_phi, d_lambda = spherical_gradients(field, lat, lon)
    >>> (d_lambda[1].round(6) + 0.0).tolist()
    [0.63662, 0.0, -0.63662, 0.0]
    >>> bool(np.isnan(d_phi[[0, 2]]).all())
    True
    '''
    values = np.asarray(field, dtype=np.float64)
    lat = np.asarray(latitude, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64)
    _check_grid(lat, lon, values.shape)
    step = int(step)
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}.")
    spacing = np.deg2rad(lon[1] - lon[0])
    d_lambda = ((np.roll(values, -step, axis=-1)
                 - np.roll(values, step, axis=-1))
                / (2.0 * step * spacing))
    phi = np.deg2rad(lat)
    d_phi = np.full(values.shape, np.nan)
    if lat.size > 2 * step:
        span = (phi[2 * step:] - phi[:-2 * step])[:, None]
        d_phi[..., step:-step, :] = (
            values[..., 2 * step:, :] - values[..., :-2 * step, :]
        ) / span
    return d_phi, d_lambda


def geostrophic_wind(
        geopotential: np.ndarray,
        latitude: np.ndarray,
        longitude: np.ndarray,
        step: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    r'''Geostrophic wind of a geopotential field, m s-1.

    U_g = -(1 / (f a)) dPhi/dphi, V_g = (1 / (f a cos(phi)))
    dPhi/dlambda, NaN near the equator and on the edge rows.

    Parameters
    ----------
    geopotential : np.ndarray
        Phi, m2 s-2, ``(..., latitude, longitude)``.
    latitude, longitude : np.ndarray
        Grid, degrees.
    step : int
        Neighbour distance of the differences.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        U_g and V_g.

    Raises
    ------
    ValueError
        As ``spherical_gradients``.

    Examples
    --------
    >>> lat = -87.1875 + 5.625 * np.arange(32)
    >>> lon = 5.625 * np.arange(64)
    >>> profile = 2 * OMEGA * EARTH_RADIUS * 10.0 * np.cos(np.deg2rad(lat))
    >>> u_g, v_g = geostrophic_wind(np.repeat(profile[:, None], 64, 1),
    ...                             lat, lon)
    >>> round(float(u_g[22, 0]), 2), float(np.nanmax(np.abs(v_g)))
    (9.98, 0.0)
    '''
    d_phi, d_lambda = spherical_gradients(geopotential, latitude,
                                          longitude, step)
    lat = np.asarray(latitude, dtype=np.float64)
    f = coriolis(lat)[:, None]
    cos = np.cos(np.deg2rad(lat))[:, None]
    u_g = -d_phi / (f * EARTH_RADIUS)
    v_g = d_lambda / (f * EARTH_RADIUS * cos)
    return u_g, v_g


def ageostrophic_wind(
        u: np.ndarray,
        v: np.ndarray,
        u_g: np.ndarray,
        v_g: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r'''Ageostrophic wind U - U_g, V - V_g and its speed, m s-1.

    Parameters
    ----------
    u, v : np.ndarray
        Wind.
    u_g, v_g : np.ndarray
        Geostrophic wind.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        U_a, V_a and sqrt(U_a^2 + V_a^2).

    Examples
    --------
    >>> u_a, v_a, speed = ageostrophic_wind(np.array(11.0), np.array(3.0),
    ...                                     np.array(10.0), np.array(7.0))
    >>> float(u_a), float(v_a), round(float(speed), 6)
    (1.0, -4.0, 4.123106)
    '''
    u_a = np.asarray(u, dtype=np.float64) - np.asarray(u_g,
                                                       dtype=np.float64)
    v_a = np.asarray(v, dtype=np.float64) - np.asarray(v_g,
                                                       dtype=np.float64)
    return u_a, v_a, np.hypot(u_a, v_a)


def force_residual(
        geopotential: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        latitude: np.ndarray,
        longitude: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r'''Horizontal force residual of geostrophic balance, m s-2.

    R_x = -(1 / (a cos(phi))) dPhi/dlambda + f V and
    R_y = -(1 / a) dPhi/dphi - f U, so R_x = f V_a and R_y = -f U_a;
    both vanish for the geostrophic wind.  The pressure gradient force
    |PGF| = |f| |V_g| is returned to scale them.

    Parameters
    ----------
    geopotential : np.ndarray
        Phi, m2 s-2.
    u, v : np.ndarray
        Wind, m s-1.
    latitude, longitude : np.ndarray
        Grid, degrees.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        R_x, R_y and |PGF|.

    Raises
    ------
    ValueError
        As ``spherical_gradients``.

    Examples
    --------
    >>> lat = -87.1875 + 5.625 * np.arange(32)
    >>> lon = 5.625 * np.arange(64)
    >>> phi = 1.0e4 * np.outer(np.cos(np.deg2rad(lat)),
    ...                        np.sin(np.deg2rad(lon)))
    >>> u_g, v_g = geostrophic_wind(phi, lat, lon)
    >>> r_x, r_y, _ = force_residual(phi, u_g, v_g, lat, lon)
    >>> bool(np.nanmax(np.abs(r_x)) < 1e-15)
    True
    '''
    d_phi, d_lambda = spherical_gradients(geopotential, latitude,
                                          longitude)
    lat = np.asarray(latitude, dtype=np.float64)
    f = coriolis(lat)[:, None]
    cos = np.cos(np.deg2rad(lat))[:, None]
    grad_x = d_lambda / (EARTH_RADIUS * cos)
    grad_y = d_phi / EARTH_RADIUS
    r_x = -grad_x + f * np.asarray(v, dtype=np.float64)
    r_y = -grad_y - f * np.asarray(u, dtype=np.float64)
    return r_x, r_y, np.hypot(grad_x, grad_y)


def wind_angle(
        u: np.ndarray,
        v: np.ndarray,
        u_g: np.ndarray,
        v_g: np.ndarray,
        min_speed: float = 5.0,
) -> np.ndarray:
    r'''Angle between the wind and the geostrophic wind, degrees.

    NaN where either speed is below ``min_speed``, where the direction
    is not defined well.

    Parameters
    ----------
    u, v, u_g, v_g : np.ndarray
        Wind and geostrophic wind, m s-1.
    min_speed : float
        Slowest speed with an angle, m s-1.

    Returns
    -------
    np.ndarray
        Angle in [0, 180].

    Examples
    --------
    >>> angle = wind_angle(np.array([10.0, 1.0]), np.array([0.0, 0.0]),
    ...                    np.array([0.0, 1.0]), np.array([10.0, 0.0]))
    >>> [round(float(value), 6) for value in angle]
    [90.0, nan]
    '''
    u, v, u_g, v_g = (np.asarray(value, dtype=np.float64)
                      for value in (u, v, u_g, v_g))
    speed = np.hypot(u, v)
    speed_g = np.hypot(u_g, v_g)
    with np.errstate(invalid="ignore", divide="ignore"):
        keep = (speed >= float(min_speed)) & (speed_g >= float(min_speed))
        cosine = (u * u_g + v * v_g) / (speed * speed_g)
    cosine = np.where(keep, np.clip(cosine, -1.0, 1.0), np.nan)
    return np.degrees(np.arccos(cosine))
```

- [ ] **Step 4: Run the tests and doctests**

```bash
$PY -m pytest tests/test_physical_balance_physics.py \
    --doctest-modules evaluation/physical_balance/physics.py \
    -q --no-cov -p no:cacheprovider
```

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add tests/test_physical_balance_physics.py
git commit -m "test: geostrophic formulas of the ERA5 balance check"
```

---

### Task 3: Region, weights and statistics in `common`

**Files:**
- Create `evaluation/physical_balance/common.py`, holding the statistics
  part. Task 4 appends the data part.
- Create `tests/test_physical_balance_common.py`.

- [ ] **Step 1: Write the failing tests**

`tests/test_physical_balance_common.py`:

```python
# -*- coding: utf-8 -*-
r'''Tests for evaluation/physical_balance/common.py.

Covers the region cells on the model grid, the area weights and the
weighted mean, RMSE, standard deviation, correlation and quantiles, the
coverage, the time axis and its groups, the Markdown table, and the
loading of packed stores and surface pressure by name, level and time
with their unit checks.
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
from evaluation.physical_balance import common
from evaluation.physical_balance import physics


LATITUDE = -87.1875 + 5.625 * np.arange(32)
LONGITUDE = 5.625 * np.arange(64)
LEVELS = np.array([300, 500, 850])
TIMES = pd.date_range("2020-01-01", periods=4, freq="6h")
NAMES = ["geopotential", "temperature", "specific_humidity",
         "u_component_of_wind", "v_component_of_wind"]


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_store(
        names: list[str] = NAMES,
        humidity: float = 0.005,
        wind: float = 10.0,
        geopotential_scale: float = 1.0,
        latitude: np.ndarray = LATITUDE,
        longitude: np.ndarray = LONGITUDE,
) -> xr.Dataset:
    r'''Packed store: isothermal Phi, T = 250 + lat / 10, u = lon / 10.'''
    shape = (TIMES.size, len(names), LEVELS.size, longitude.size,
             latitude.size)
    truth = np.zeros(shape, dtype=np.float32)
    profile = -physics.R_DRY * 250.0 * np.log(LEVELS / 1000.0)
    fill = {
        "geopotential": geopotential_scale * profile[:, None, None],
        "temperature": 250.0 + latitude[None, None, :] / 10.0,
        "specific_humidity": humidity,
        "u_component_of_wind": wind + longitude[None, :, None] / 10.0,
        "v_component_of_wind": -5.0,
    }
    for index, name in enumerate(names):
        truth[:, index] = np.broadcast_to(
            fill[name], (LEVELS.size, longitude.size, latitude.size),
        )
    return xr.Dataset(
        {"truth": (("time", "var_name", "level", "longitude", "latitude"),
                   truth, {"units": "m**2 s**-2",
                           "standard_name": "geopotential"})},
        coords={"time": TIMES, "var_name": names, "level": LEVELS,
                "longitude": longitude, "latitude": latitude},
    )


def _make_surface(times: pd.DatetimeIndex = TIMES) -> xr.Dataset:
    r'''Surface pressure of 1010 hPa, dims (time, longitude, latitude).'''
    values = np.full((times.size, LONGITUDE.size, LATITUDE.size),
                     101000.0, dtype=np.float32)
    return xr.Dataset(
        {"surface_pressure": (("time", "longitude", "latitude"), values,
                              {"units": "Pa"})},
        coords={"time": times, "longitude": LONGITUDE,
                "latitude": LATITUDE},
    )


def _serve(
        monkeypatch: pytest.MonkeyPatch,
        store: xr.Dataset,
        surface: xr.Dataset | None = None,
) -> None:
    r'''Open the store for *.zarr paths and the surface pressure else.'''
    def _open(path: pathlib.Path) -> xr.Dataset:
        return store if str(path).endswith(".zarr") else surface

    monkeypatch.setattr(common, "open_dataset", _open)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestStatisticsUnittest:
    r'''Region, weights and weighted statistics.'''

    def test_region_of_the_model_grid(self) -> None:
        r'''0-60 E, 35-85 N holds 9 latitudes by 11 longitudes.'''
        rows, cols = common.region_indices(LATITUDE, LONGITUDE,
                                           common.DEFAULT_REGION)

        assert (rows.size, cols.size) == (9, 11)
        assert LATITUDE[rows][[0, -1]].tolist() == [36.5625, 81.5625]
        assert LONGITUDE[cols][[0, -1]].tolist() == [0.0, 56.25]

    def test_region_across_zero_runs_west_to_east(self) -> None:
        r'''60 W - 0 E starts at 303.75 E and ends at 0 E.'''
        _, cols = common.region_indices(LATITUDE, LONGITUDE,
                                        (-60.0, 0.0, 35.0, 85.0))

        assert LONGITUDE[cols][[0, -1]].tolist() == [303.75, 0.0]

    def test_cut_region_takes_the_last_two_axes(self) -> None:
        r'''Rows and columns are taken from the trailing axes.'''
        values = np.arange(2 * 4 * 5).reshape(2, 4, 5)

        cut = common.cut_region(values, np.array([1, 2]), np.array([4, 0]))

        assert cut.shape == (2, 2, 2)
        assert cut[0].tolist() == [[9, 5], [14, 10]]

    def test_weighted_statistics_match_hand_computation(self) -> None:
        r'''Mean, RMSE, std and correlation with unequal weights.'''
        values = np.array([1.0, 3.0, np.nan])
        weights = np.array([1.0, 3.0, 1.0])

        assert common.weighted_mean(values, weights) == 2.5
        assert common.weighted_rmse(values, weights) == pytest.approx(
            np.sqrt(7.0),
        )
        assert common.weighted_std(values, weights) == pytest.approx(
            np.sqrt(0.75),
        )
        assert common.weighted_corr(np.array([1.0, 2.0, 3.0]),
                                    np.array([2.0, 4.0, 6.0]),
                                    np.ones(3)) == pytest.approx(1.0)

    def test_weighted_quantiles_follow_the_hazen_rule(self) -> None:
        r'''Equal weights give the midpoint rule; weights shift it.'''
        quantiles = common.weighted_quantiles(
            np.array([1.0, 2.0, 3.0, 4.0]), np.ones(4), [0.5, 0.0, 1.0],
        )
        heavy = common.weighted_quantiles(
            np.array([1.0, 2.0]), np.array([3.0, 1.0]), [0.5],
        )

        assert quantiles.tolist() == [2.5, 1.0, 4.0]
        assert heavy.tolist() == [1.25]

    def test_constant_field_is_invariant(self) -> None:
        r'''A constant keeps its mean and quantiles; no correlation.'''
        field = np.full((3, 4), 7.0)
        weights = np.cos(np.deg2rad([40.0, 50.0, 60.0]))[:, None]

        assert common.weighted_mean(field, weights) == pytest.approx(7.0)
        assert common.weighted_rmse(field, weights) == pytest.approx(7.0)
        np.testing.assert_allclose(
            common.weighted_quantiles(field, weights, common.QUANTILES),
            7.0,
        )
        assert np.isnan(common.weighted_corr(field, field, weights))

    def test_coverage_and_series_statistics(self) -> None:
        r'''Valid area share, and the mean, P5 and P95 of a series.'''
        valid = np.array([[True, False], [True, True]])
        weights = np.array([[1.0], [3.0]])

        coverage = common.coverage_statistics(valid, weights)
        mean, low, high = common.series_stats(np.arange(101.0))

        assert coverage == {"n_valid": 3, "valid_area_fraction": 0.875}
        assert (mean, low, high) == (50.0, 5.0, 95.0)

    def test_time_axis_lists_gaps(self) -> None:
        r'''A 12 h step is one missing time, listed not refused.'''
        times = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 06:00",
                                "2020-01-01 18:00"])

        axis = common.check_time_axis(times)

        assert axis["count"] == 3
        assert axis["gaps"] == [{"after": "2020-01-01 06:00:00",
                                 "missing_times": 1}]

    def test_time_groups_days_and_seasons(self) -> None:
        r'''Calendar days, the whole period and the seasons present.'''
        times = pd.to_datetime(["2020-02-29 12:00", "2020-02-29 18:00",
                                "2020-03-01 00:00"])

        groups = common.time_groups(times)

        assert {key: value.tolist()
                for key, value in groups["daily"].items()} == {
            "2020-02-29": [0, 1], "2020-03-01": [2],
        }
        assert {key: value.tolist()
                for key, value in groups["summary"].items()} == {
            "all": [0, 1, 2], "DJF": [0, 1], "MAM": [2],
        }

    def test_markdown_table(self) -> None:
        r'''Floats get four significant digits.'''
        table = common.markdown_table([{"a": 1.23456, "b": "x"}],
                                      ["a", "b"])

        assert table.splitlines() == ["| a | b |", "|---|---|",
                                      "| 1.235 | x |"]


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestStatisticsErrors:
    r'''Bad regions and time axes are refused.'''

    def test_empty_region_is_refused(self) -> None:
        r'''A region between two grid rows holds no cell.'''
        with pytest.raises(ValueError, match="no grid cell"):
            common.region_indices(LATITUDE, LONGITUDE,
                                  (0.0, 60.0, 37.0, 38.0))

    def test_repeated_time_is_refused(self) -> None:
        r'''A time given twice raises.'''
        times = pd.to_datetime(["2020-01-01", "2020-01-01"])

        with pytest.raises(ValueError, match="repeats"):
            common.check_time_axis(times)

    def test_step_off_the_six_hours_is_refused(self) -> None:
        r'''A 3 h step is not a multiple of 6 h.'''
        times = pd.to_datetime(["2020-01-01 00:00", "2020-01-01 03:00"])

        with pytest.raises(ValueError, match="multiple of 6 h"):
            common.check_time_axis(times)
```

- [ ] **Step 2: Run them to verify they fail**

```bash
$PY -m pytest tests/test_physical_balance_common.py -q --no-cov \
    -p no:cacheprovider
```

Expected: an ImportError, because `common` does not exist yet.

- [ ] **Step 3: Write `evaluation/physical_balance/common.py`**

This is the statistics part. Task 4 appends the data part; the module
docstring already describes both.

```python
#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Data, units, region and area-weighted statistics of the balance checks.

Data
    ``load_pressure_fields`` reads a packed WeatherBench2 store
    (``truth (time, var_name, level, longitude, latitude)``), or a
    dataset whose data variables carry the names, by variable name and
    pressure level, never by channel position.  ``load_surface_pressure``
    reads ``surface_pressure`` and matches every analysis time exactly.
    Axes are normalised: latitude south to north, longitude 0 ... 360 E.

Units
    The packed array carries one ``units`` attribute, that of
    geopotential; the other channels are checked by magnitude
    (``check_units``), and the basis of every unit is returned.

Region and statistics
    A cell belongs to the region when its centre lies inside it, edges
    included.  Statistics use cos(latitude) weights over the finite
    cells; the weighted quantiles interpolate linearly in the cumulative
    weight at the cell midpoints, p_i = (C_i - w_i / 2) / W (the Hazen
    rule for equal weights).
'''

# System modules
from __future__ import annotations

import argparse
import json
from pathlib import Path

# External modules
import numpy as np
import pandas as pd
import xarray as xr

# Internal modules
from . import physics


__all__ = [
    "DEFAULT_REGION", "OUTPUT_DIR", "QUANTILES", "VARIABLE_NAMES",
    "add_data_arguments", "area_weights", "check_same_grid",
    "check_time_axis", "check_units", "coverage_statistics",
    "cut_region", "load_pressure_fields", "load_surface_pressure",
    "markdown_table", "normalize_grid", "open_dataset", "ratio",
    "region_indices", "series_stats", "store_levels", "time_groups",
    "weighted_corr", "weighted_mean", "weighted_quantiles",
    "weighted_rmse", "weighted_std", "write_json", "write_netcdf",
]

PACKAGE_DIR = Path(__file__).absolute().parent
OUTPUT_DIR = PACKAGE_DIR / "era5_reference"
DEFAULT_REGION = (0.0, 60.0, 35.0, 85.0)
# Keys used by the scripts and the WeatherBench2 names of the store.
VARIABLE_NAMES = {
    "geopotential": "geopotential",
    "temperature": "temperature",
    "specific_humidity": "specific_humidity",
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
}
SURFACE_PRESSURE = "surface_pressure"
TIME_STEP_HOURS = 6.0
LAT_ALIASES = ("latitude", "lat", "y")
LON_ALIASES = ("longitude", "lon", "x")
LEVEL_ALIASES = ("level", "plev", "pressure_level", "isobaricInhPa")
GEOPOTENTIAL_SPELLINGS = ("m**2s**-2", "m2s-2", "m^2s^-2", "m2/s2")
HEIGHT_SPELLINGS = ("m", "gpm")
# Plausible magnitudes: 500 hPa height (m), temperature (K), specific
# humidity (kg kg-1), wind (m s-1) and surface pressure (Pa).
Z500_RANGE = (4000.0, 6500.0)
TEMPERATURE_RANGE = (150.0, 350.0)
HUMIDITY_RANGE = (-1.0e-3, 0.04)
MAX_WIND = 150.0
SURFACE_PRESSURE_RANGE = (30000.0, 110000.0)
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8),
           "SON": (9, 10, 11)}
QUANTILES = (0.5, 0.9, 0.95, 0.99)


def region_indices(
        latitude: np.ndarray,
        longitude: np.ndarray,
        region: tuple[float, float, float, float] = DEFAULT_REGION,
) -> tuple[np.ndarray, np.ndarray]:
    r'''Rows and columns of the cells whose centre lies in a region.

    Columns run west to east from the region's western edge, so a
    region across 0 E stays contiguous.

    Parameters
    ----------
    latitude, longitude : np.ndarray
        Cell centres, degrees.
    region : tuple[float, float, float, float]
        ``(west, east, south, north)``, edges included; ``west`` may be
        negative.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Row and column indices.

    Raises
    ------
    ValueError
        If the region is empty, inverted or wider than 360 degrees.

    Examples
    --------
    >>> lat = -87.1875 + 5.625 * np.arange(32)
    >>> lon = 5.625 * np.arange(64)
    >>> rows, cols = region_indices(lat, lon)
    >>> rows.size, cols.size
    (9, 11)
    '''
    west, east, south, north = (float(value) for value in region)
    if not (south < north and 0.0 < east - west <= 360.0):
        raise ValueError(
            f"Invalid region {tuple(region)}: need south < north and "
            "0 < east - west <= 360."
        )
    lat = np.asarray(latitude, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64)
    rows = np.flatnonzero((lat >= south) & (lat <= north))
    shifted = np.mod(lon - west, 360.0)
    cols = np.flatnonzero(shifted <= east - west)
    cols = cols[np.argsort(shifted[cols], kind="stable")]
    if not rows.size or not cols.size:
        raise ValueError(f"Region {tuple(region)} holds no grid cell.")
    return rows, cols


def cut_region(
        values: np.ndarray,
        rows: np.ndarray,
        cols: np.ndarray,
) -> np.ndarray:
    r'''The region of a field ``(..., latitude, longitude)``.

    Examples
    --------
    >>> cut_region(np.arange(12).reshape(3, 4), np.array([0, 2]),
    ...            np.array([3])).tolist()
    [[3], [11]]
    '''
    return np.take(np.take(np.asarray(values), rows, axis=-2), cols,
                   axis=-1)


def area_weights(latitude: np.ndarray) -> np.ndarray:
    r'''cos(latitude) weights of the rows.

    Examples
    --------
    >>> area_weights(np.array([0.0, 60.0])).round(6).tolist()
    [1.0, 0.5]
    '''
    return np.cos(np.deg2rad(np.asarray(latitude, dtype=np.float64)))


def _pairs(
        values: np.ndarray,
        weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    r'''Finite values and their positive weights, flattened.'''
    data = np.asarray(values, dtype=np.float64)
    weight = np.broadcast_to(np.asarray(weights, dtype=np.float64),
                             data.shape)
    keep = np.isfinite(data) & np.isfinite(weight) & (weight > 0.0)
    return data[keep], weight[keep]


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    r'''Weighted mean of the finite values; NaN without any.

    Examples
    --------
    >>> weighted_mean(np.array([1.0, 3.0, np.nan]),
    ...               np.array([1.0, 3.0, 1.0]))
    2.5
    '''
    data, weight = _pairs(values, weights)
    if not data.size:
        return float("nan")
    return float(np.sum(weight * data) / np.sum(weight))


def weighted_rmse(values: np.ndarray, weights: np.ndarray) -> float:
    r'''Weighted root mean square of the finite values.

    Examples
    --------
    >>> weighted_rmse(np.array([3.0, -3.0]), np.ones(2))
    3.0
    '''
    squares = np.square(np.asarray(values, dtype=np.float64))
    return float(np.sqrt(weighted_mean(squares, weights)))


def weighted_std(values: np.ndarray, weights: np.ndarray) -> float:
    r'''Weighted standard deviation about the weighted mean.

    Examples
    --------
    >>> weighted_std(np.array([1.0, 3.0]), np.ones(2))
    1.0
    '''
    data, weight = _pairs(values, weights)
    if not data.size:
        return float("nan")
    mean = np.sum(weight * data) / np.sum(weight)
    return float(np.sqrt(np.sum(weight * (data - mean) ** 2)
                         / np.sum(weight)))


def weighted_corr(
        first: np.ndarray,
        second: np.ndarray,
        weights: np.ndarray,
) -> float:
    r'''Weighted Pearson correlation over the cells finite in both.

    NaN with fewer than two cells or a constant field.

    Examples
    --------
    >>> weighted_corr(np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0]),
    ...               np.ones(3))
    1.0
    '''
    x = np.asarray(first, dtype=np.float64)
    y = np.asarray(second, dtype=np.float64)
    weight = np.broadcast_to(np.asarray(weights, dtype=np.float64), x.shape)
    keep = (np.isfinite(x) & np.isfinite(y) & np.isfinite(weight)
            & (weight > 0.0))
    if keep.sum() < 2:
        return float("nan")
    x, y, weight = x[keep], y[keep], weight[keep]
    total = np.sum(weight)
    dx = x - np.sum(weight * x) / total
    dy = y - np.sum(weight * y) / total
    var_x = np.sum(weight * dx * dx)
    var_y = np.sum(weight * dy * dy)
    if var_x <= 0.0 or var_y <= 0.0:
        return float("nan")
    return float(np.sum(weight * dx * dy) / np.sqrt(var_x * var_y))


def weighted_quantiles(
        values: np.ndarray,
        weights: np.ndarray,
        quantiles: tuple[float, ...] | list[float],
) -> np.ndarray:
    r'''Weighted quantiles, linear in the cumulative weight at midpoints.

    Parameters
    ----------
    values, weights : np.ndarray
        Values and broadcastable weights; NaN values are left out.
    quantiles : sequence of float
        Probabilities in [0, 1].

    Returns
    -------
    np.ndarray
        One value per quantile; NaN without finite values.

    Examples
    --------
    >>> weighted_quantiles(np.array([1.0, 2.0, 3.0, 4.0]), np.ones(4),
    ...                    [0.5]).tolist()
    [2.5]
    '''
    data, weight = _pairs(values, weights)
    wanted = np.asarray(quantiles, dtype=np.float64)
    if not data.size:
        return np.full(wanted.shape, np.nan)
    order = np.argsort(data, kind="stable")
    data, weight = data[order], weight[order]
    cumulative = np.cumsum(weight)
    positions = (cumulative - 0.5 * weight) / cumulative[-1]
    return np.interp(wanted, positions, data)


def ratio(numerator: float, denominator: float) -> float:
    r'''Ratio, NaN unless both are finite and the denominator positive.

    Examples
    --------
    >>> ratio(1.0, 4.0), ratio(1.0, 0.0)
    (0.25, nan)
    '''
    if (np.isfinite(numerator) and np.isfinite(denominator)
            and denominator > 0.0):
        return float(numerator / denominator)
    return float("nan")


def coverage_statistics(
        valid: np.ndarray,
        weights: np.ndarray,
) -> dict[str, float]:
    r'''Valid cells and their share of the region's area.

    Examples
    --------
    >>> coverage_statistics(np.array([[True], [False]]),
    ...                     np.array([[3.0], [1.0]]))
    {'n_valid': 1, 'valid_area_fraction': 0.75}
    '''
    flags = np.asarray(valid, dtype=bool)
    weight = np.broadcast_to(np.asarray(weights, dtype=np.float64),
                             flags.shape)
    total = float(weight.sum())
    fraction = float(weight[flags].sum() / total) if total > 0 else np.nan
    return {"n_valid": int(flags.sum()), "valid_area_fraction": fraction}


def series_stats(values: np.ndarray) -> tuple[float, float, float]:
    r'''Mean, P5 and P95 of the finite values of a series.

    Examples
    --------
    >>> tuple(round(value, 6)
    ...       for value in series_stats(np.array([1.0, np.nan, 3.0])))
    (2.0, 1.1, 2.9)
    '''
    data = np.asarray(values, dtype=np.float64)
    data = data[np.isfinite(data)]
    if not data.size:
        return float("nan"), float("nan"), float("nan")
    low, high = np.percentile(data, [5.0, 95.0])
    return float(data.mean()), float(low), float(high)


def check_time_axis(times: np.ndarray) -> dict:
    r'''Period, count and gaps of a 6-hourly time axis.

    A step that is a multiple of 6 h longer than 6 h is a gap, listed;
    any other step, or a repeated or decreasing time, raises.

    Parameters
    ----------
    times : np.ndarray
        Times, at least one.

    Returns
    -------
    dict
        ``start``, ``end``, ``count`` and ``gaps`` (``after`` and
        ``missing_times``).

    Raises
    ------
    ValueError
        If a time repeats, times decrease or a step is not a multiple
        of 6 h.

    Examples
    --------
    >>> check_time_axis(pd.date_range("2020-01-01", periods=3,
    ...                               freq="6h"))["count"]
    3
    '''
    index = pd.DatetimeIndex(times).as_unit("ns")
    if index.has_duplicates:
        raise ValueError(f"Time {index[index.duplicated()][0]} repeats.")
    hours = np.diff(index.asi8) / 3.6e12
    if np.any(hours <= 0.0):
        raise ValueError("Times must increase.")
    off = np.abs(np.mod(hours, TIME_STEP_HOURS)) > 1.0e-9
    if np.any(off):
        first = int(np.flatnonzero(off)[0])
        raise ValueError(
            f"The step after {index[first]} is {hours[first]:g} h, not a "
            "multiple of 6 h."
        )
    gaps = [
        {"after": str(index[position]),
         "missing_times": int(round(hours[position] / TIME_STEP_HOURS))
         - 1}
        for position in np.flatnonzero(hours > TIME_STEP_HOURS + 1.0e-9)
    ]
    return {"start": str(index[0]), "end": str(index[-1]),
            "count": int(index.size), "gaps": gaps}


def time_groups(times: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    r'''Indices of the calendar days, the whole period and the seasons.

    Examples
    --------
    >>> groups = time_groups(pd.date_range("2020-01-01", periods=5,
    ...                                    freq="6h"))
    >>> list(groups["daily"]), list(groups["summary"])
    (['2020-01-01', '2020-01-02'], ['all', 'DJF'])
    '''
    index = pd.DatetimeIndex(times)
    days = index.normalize()
    daily = {f"{day:%Y-%m-%d}": np.flatnonzero(days == day)
             for day in days.unique()}
    summary = {"all": np.arange(index.size)}
    for name, months in SEASONS.items():
        found = np.flatnonzero(np.isin(index.month, months))
        if found.size:
            summary[name] = found
    return {"daily": daily, "summary": summary}


def markdown_table(rows: list[dict], columns: list[str]) -> str:
    r'''A Markdown table, floats with four significant digits.

    Examples
    --------
    >>> print(markdown_table([{"a": 0.5}], ["a"]))
    | a |
    |---|
    | 0.5 |
    '''
    def _cell(value: object) -> str:
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.4g}"
        return str(value)

    lines = ["| " + " | ".join(columns) + " |",
             "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(_cell(row.get(column, ""))
                                       for column in columns) + " |")
    return "\n".join(lines)
```

- [ ] **Step 4: Run the tests and doctests**

```bash
$PY -m pytest tests/test_physical_balance_common.py \
    --doctest-modules evaluation/physical_balance/common.py \
    -q --no-cov -p no:cacheprovider
```

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add tests/test_physical_balance_common.py
git commit -m "test: weighted statistics of the ERA5 balance check"
```

---

### Task 4: Loading, units and writers in `common`

**Files:**
- Modify `evaluation/physical_balance/common.py` (append the functions
  below).
- Modify `tests/test_physical_balance_common.py` (append the classes
  below).

- [ ] **Step 1: Append the failing tests**

```python
class TestLoadingFunctional:
    r'''Packed stores and surface pressure through the loaders.'''

    def test_fields_are_read_by_name_and_level(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Levels in the asked order, axes normalised, float32.'''
        _serve(monkeypatch, _make_store(latitude=LATITUDE[::-1],
                                        longitude=LONGITUDE - 180.0))

        fields = common.load_pressure_fields(
            "store.zarr", common.VARIABLE_NAMES, [850.0, 500.0],
        )

        temperature = fields["temperature"]
        assert temperature.dims == ("time", "level", "latitude",
                                    "longitude")
        assert fields["level"].values.tolist() == [850.0, 500.0]
        assert float(fields["latitude"][0]) == -87.1875
        assert fields["longitude"].values[[0, -1]].tolist() == [0.0,
                                                                354.375]
        assert float(temperature[0, 0, -1, 0]) == pytest.approx(258.71875)
        u_270 = fields["u"].sel(longitude=270.0).values
        np.testing.assert_allclose(u_270, 10.0 - 9.0, rtol=1e-6)
        assert temperature.dtype == np.float32

    def test_optional_humidity_may_be_missing(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''An absent optional variable is skipped and recorded.'''
        names = [name for name in NAMES if name != "specific_humidity"]
        _serve(monkeypatch, _make_store(names=names))

        fields = common.load_pressure_fields(
            "store.zarr", common.VARIABLE_NAMES, [500.0],
            optional=("specific_humidity",),
        )

        assert "specific_humidity" not in fields
        assert json.loads(fields.attrs["missing_optional"]) == [
            "specific_humidity",
        ]

    def test_store_levels_and_period(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''The levels of the store, and --start/--end slices time.'''
        _serve(monkeypatch, _make_store())

        levels = common.store_levels("store.zarr")
        fields = common.load_pressure_fields(
            "store.zarr", {"temperature": "temperature"}, [500.0],
            "2020-01-01 06:00", "2020-01-01 12:00",
        )

        assert levels.tolist() == [300.0, 500.0, 850.0]
        assert fields.sizes["time"] == 2

    def test_surface_pressure_matches_the_times(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Extra times are dropped; axes normalised; Pa kept.'''
        longer = pd.date_range("2019-12-31", periods=12, freq="6h")
        _serve(monkeypatch, _make_store(), _make_surface(longer))

        surface = common.load_surface_pressure("sp.nc", TIMES)

        assert surface.dims == ("time", "latitude", "longitude")
        assert surface.sizes["time"] == TIMES.size
        assert surface.attrs["units"] == "Pa"

    def test_units_are_checked_with_their_basis(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Geopotential by attribute and magnitude; others by magnitude.'''
        _serve(monkeypatch, _make_store(), _make_surface())
        fields = common.load_pressure_fields(
            "store.zarr", common.VARIABLE_NAMES, [500.0, 850.0],
        )
        surface = common.load_surface_pressure("sp.nc", TIMES)

        units = common.check_units(fields, surface)

        assert units["geopotential"]["units"] == "geopotential"
        assert "m**2 s**-2" in units["geopotential"]["basis"]
        assert units["temperature"]["units"] == "K"
        assert "magnitude" in units["u"]["basis"]
        assert units["surface_pressure"]["units"] == "Pa"

    def test_netcdf_input_is_opened(self, tmp_path: pathlib.Path) -> None:
        r'''A NetCDF file is opened as a dataset.'''
        path = tmp_path / "sp.nc"
        _make_surface().to_netcdf(path)

        with common.open_dataset(path) as opened:
            assert "surface_pressure" in opened


class TestLoadingErrors:
    r'''Missing data and wrong units are refused.'''

    def test_missing_variable_and_level(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A required variable or a level absent from the store raises.'''
        names = [name for name in NAMES if name != "temperature"]
        _serve(monkeypatch, _make_store(names=names))

        with pytest.raises(KeyError, match="temperature"):
            common.load_pressure_fields("store.zarr",
                                        common.VARIABLE_NAMES, [500.0])
        with pytest.raises(KeyError, match="700"):
            common.load_pressure_fields("store.zarr",
                                        {"u": "u_component_of_wind"},
                                        [700.0])

    def test_surface_pressure_missing_or_repeated_time(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''An analysis time absent or repeated in sp raises.'''
        _serve(monkeypatch, _make_store(), _make_surface(TIMES[:-1]))
        with pytest.raises(ValueError, match="lacks 1"):
            common.load_surface_pressure("sp.nc", TIMES)

        repeated = TIMES.insert(0, TIMES[0])
        _serve(monkeypatch, _make_store(), _make_surface(repeated))
        with pytest.raises(ValueError, match="repeats"):
            common.load_surface_pressure("sp.nc", TIMES)

    @pytest.mark.parametrize(
        "options, match",
        [({"humidity": 5.0}, "g kg-1"),
         ({"wind": 200.0}, "150"),
         ({"geopotential_scale": 0.5}, "geopotential")],
    )
    def test_wrong_units_are_refused(
            self,
            monkeypatch: pytest.MonkeyPatch,
            options: dict,
            match: str,
    ) -> None:
        r'''q in g/kg, winds too fast and halved geopotential raise.'''
        _serve(monkeypatch, _make_store(**options))
        fields = common.load_pressure_fields(
            "store.zarr", common.VARIABLE_NAMES, [500.0, 850.0],
        )

        with pytest.raises(ValueError, match=match):
            common.check_units(fields)

    def test_missing_input_path(self, tmp_path: pathlib.Path) -> None:
        r'''A path that does not exist raises FileNotFoundError.'''
        with pytest.raises(FileNotFoundError):
            common.open_dataset(tmp_path / "absent.zarr")
```

In `test_fields_are_read_by_name_and_level`, the temperature is
T = 250 + lat / 10. After normalisation the last row is 87.1875 N, so
T = 258.71875. The store's longitude -90 E becomes 270 E, so
u = 10 + (-90) / 10 = 1.

For the geopotential scaled by 0.5, the median Phi500 is 0.5 x 49 742,
about 24 871 m2 s-2. That is neither a height (4000-6500 m) nor a
geopotential (39 227-63 743 m2 s-2), so the check raises.

- [ ] **Step 2: Run them to verify they fail**

```bash
$PY -m pytest tests/test_physical_balance_common.py -q --no-cov \
    -p no:cacheprovider
```

Expected: AttributeError, because `load_pressure_fields` and the other
loaders are missing.

- [ ] **Step 3: Append to `evaluation/physical_balance/common.py`**

```python
def add_data_arguments(parser: argparse.ArgumentParser) -> None:
    r'''Input, period, region and output options of the balance scripts.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        Parser the options are added to.

    Returns
    -------
    None

    Examples
    --------
    >>> parser = argparse.ArgumentParser()
    >>> add_data_arguments(parser)
    >>> args = parser.parse_args(["--input", "a", "--surface-pressure",
    ...                           "b"])
    >>> args.region, args.start, args.output_dir == OUTPUT_DIR
    ([0.0, 60.0, 35.0, 85.0], None, True)
    '''
    data = parser.add_argument_group("data")
    data.add_argument(
        "--input", type=Path, required=True,
        help="Packed pressure-level store (zarr) or NetCDF file of ERA5.",
    )
    data.add_argument(
        "--surface-pressure", type=Path, required=True,
        help="NetCDF file of surface_pressure (Pa) at every analysis "
             "time.",
    )
    data.add_argument("--start", default=None,
                      help="First time, inclusive (e.g. 2020-01-01).")
    data.add_argument("--end", default=None,
                      help="Last day or time, inclusive.")
    data.add_argument(
        "--region", type=float, nargs=4, default=list(DEFAULT_REGION),
        metavar=("WEST", "EAST", "SOUTH", "NORTH"),
        help="Analysis region, degrees (default 0 60 35 85).",
    )
    data.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                      help="Directory of the outputs.")


def open_dataset(path: Path) -> xr.Dataset:
    r'''Open a zarr store (directory or *.zarr) or a NetCDF file.

    Raises
    ------
    FileNotFoundError
        If the path does not exist.

    Examples
    --------
    >>> open_dataset(Path("store.zarr"))  # doctest: +SKIP
    '''
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input not found: {path}")
    if path.is_dir() or path.suffix == ".zarr":
        try:
            return xr.open_zarr(path, consolidated=True)
        except Exception:
            return xr.open_zarr(path, consolidated=False)
    return xr.open_dataset(path)


def _find_dim(data: xr.DataArray, aliases: tuple[str, ...]) -> str | None:
    r'''First dimension of ``data`` named as one of ``aliases``.'''
    for name in aliases:
        if name in data.dims:
            return name
    return None


def normalize_grid(data: xr.DataArray) -> xr.DataArray:
    r'''Name, order and range the horizontal axes.

    ``latitude`` south to north, ``longitude`` in [0, 360) west to
    east, the two last; other dimensions keep their order.

    Raises
    ------
    ValueError
        If an axis is missing or longitudes collide after wrapping.

    Examples
    --------
    >>> field = xr.DataArray(np.arange(4.0).reshape(2, 2),
    ...                      dims=("lon", "lat"),
    ...                      coords={"lon": [-90.0, 0.0],
    ...                              "lat": [10.0, -10.0]})
    >>> out = normalize_grid(field)
    >>> out.dims, out["latitude"].values.tolist()
    (('latitude', 'longitude'), [-10.0, 10.0])
    >>> out["longitude"].values.tolist()
    [0.0, 270.0]
    '''
    lat = _find_dim(data, LAT_ALIASES)
    lon = _find_dim(data, LON_ALIASES)
    if lat is None or lon is None:
        raise ValueError(
            f"Expected latitude and longitude dims, got {data.dims}."
        )
    renames = {old: new for old, new in ((lat, "latitude"),
                                         (lon, "longitude"))
               if old != new}
    if renames:
        data = data.rename(renames)
    longitude = np.mod(np.asarray(data["longitude"].values,
                                  dtype=np.float64), 360.0)
    if np.unique(np.round(longitude, 6)).size != longitude.size:
        raise ValueError("Longitudes collide after wrapping to [0, 360).")
    data = data.assign_coords(longitude=longitude)
    data = data.sortby("latitude").sortby("longitude")
    others = [dim for dim in data.dims
              if dim not in ("latitude", "longitude")]
    return data.transpose(*others, "latitude", "longitude")


def _available(dataset: xr.Dataset) -> list[str]:
    r'''Names of the data variables and of the packed var_name entries.'''
    names = [str(name) for name in dataset.data_vars]
    if "var_name" in dataset.variables:
        names += [str(name) for name in dataset["var_name"].values]
    return names


def _select_variable(
        dataset: xr.Dataset,
        name: str,
) -> tuple[xr.DataArray, str | None]:
    r'''A variable and its own units attribute, if it has one.

    In a packed store the ``units`` of the array belong to the variable
    its ``standard_name`` names (geopotential); others have none.
    '''
    if name in dataset.data_vars:
        data = dataset[name]
        return data, data.attrs.get("units")
    packed = [key for key, value in dataset.data_vars.items()
              if "var_name" in value.dims]
    if len(packed) != 1:
        raise KeyError(
            f"{name!r} is neither a data variable nor a unique packed "
            f"var_name entry ({len(packed)} packed arrays)."
        )
    names = [str(value) for value in dataset["var_name"].values]
    if name not in names:
        raise KeyError(f"{name!r} is absent from var_name {names}.")
    array = dataset[packed[0]]
    units = (array.attrs.get("units")
             if array.attrs.get("standard_name") == name else None)
    selected = array.isel(var_name=names.index(name))
    return selected.drop_vars("var_name", errors="ignore"), units


def store_levels(path: Path, name: str = "temperature") -> np.ndarray:
    r'''Pressure levels of a variable of the input, hPa.

    Raises
    ------
    KeyError
        If the variable is absent or has no level axis.

    Examples
    --------
    >>> store_levels(Path("store.zarr"))  # doctest: +SKIP
    array([  50.,  100., ..., 1000.])
    '''
    data, _ = _select_variable(open_dataset(path), name)
    dim = _find_dim(data, LEVEL_ALIASES)
    if dim is None:
        raise KeyError(f"{name!r} has no pressure-level axis.")
    return np.asarray(data[dim].values, dtype=np.float64)


def load_pressure_fields(
        path: Path,
        variables: dict[str, str],
        levels: list[float],
        start: str | None = None,
        end: str | None = None,
        optional: tuple[str, ...] = (),
) -> xr.Dataset:
    r'''Fields of the input by name and pressure level, in memory.

    Parameters
    ----------
    path : Path
        Packed store or dataset.
    variables : dict[str, str]
        Key of the output to the name in the input
        (``VARIABLE_NAMES``).
    levels : list[float]
        Levels, hPa, in the order wanted.
    start, end : str or None
        Inclusive period; None keeps every time.
    optional : tuple[str, ...]
        Keys that may be absent; they are skipped and listed in the
        ``missing_optional`` attribute.

    Returns
    -------
    xr.Dataset
        One float32 variable per key, ``(time, level, latitude,
        longitude)``; attributes ``source``, ``units_attributes``
        (JSON, the units attribute of each variable or null) and
        ``missing_optional`` (JSON).

    Raises
    ------
    KeyError
        If a required variable or a level is absent.
    ValueError
        If the period holds no time.

    Examples
    --------
    >>> fields = load_pressure_fields(Path("store.zarr"), VARIABLE_NAMES,
    ...                               [500.0])  # doctest: +SKIP
    '''
    dataset = open_dataset(path)
    present = set(_available(dataset))
    fields, attributes, missing = {}, {}, []
    for key, name in variables.items():
        if name not in present:
            if key in optional:
                missing.append(key)
                continue
            raise KeyError(
                f"Variable {name!r} is not in {path}; it holds "
                f"{sorted(present)}."
            )
        data, units = _select_variable(dataset, name)
        dim = _find_dim(data, LEVEL_ALIASES)
        if dim is None:
            raise KeyError(f"{name!r} has no pressure-level axis.")
        stored = np.asarray(data[dim].values, dtype=np.float64)
        index = []
        for level in levels:
            match = np.flatnonzero(np.isclose(stored, float(level)))
            if match.size != 1:
                raise KeyError(
                    f"Level {float(level):g} hPa is absent from or "
                    f"repeated in {name!r}: {stored.tolist()}."
                )
            index.append(int(match[0]))
        data = data.sel(time=slice(start, end)).isel({dim: index})
        if dim != "level":
            data = data.rename({dim: "level"})
        data = data.assign_coords(
            level=np.asarray(levels, dtype=np.float64),
        )
        fields[key] = normalize_grid(data).astype(np.float32).load()
        attributes[key] = units
    result = xr.Dataset(fields)
    if result.sizes.get("time", 0) == 0:
        raise ValueError(f"No time of {path} in [{start}, {end}].")
    result.attrs = {"source": str(path),
                    "units_attributes": json.dumps(attributes),
                    "missing_optional": json.dumps(missing)}
    return result


def load_surface_pressure(
        path: Path,
        times: np.ndarray,
        variable: str = SURFACE_PRESSURE,
) -> xr.DataArray:
    r'''Surface pressure at exactly the analysis times, Pa.

    Parameters
    ----------
    path : Path
        NetCDF file (or store) holding ``variable``.
    times : np.ndarray
        Analysis times; each needs one exact match.
    variable : str
        Name of the surface pressure.

    Returns
    -------
    xr.DataArray
        float32 ``(time, latitude, longitude)``, normalised axes, with
        ``units`` and ``source``.

    Raises
    ------
    KeyError
        If the variable is absent.
    ValueError
        If a time repeats in the file or an analysis time is missing;
        nothing is interpolated in time.

    Examples
    --------
    >>> surface = load_surface_pressure(Path("sp.nc"),
    ...                                 times)  # doctest: +SKIP
    '''
    dataset = open_dataset(path)
    if variable not in dataset.data_vars:
        raise KeyError(f"{path} has no {variable!r}; it holds "
                       f"{list(dataset.data_vars)}.")
    data = normalize_grid(dataset[variable])
    stored = pd.DatetimeIndex(data["time"].values).as_unit("ns")
    if stored.has_duplicates:
        raise ValueError(
            f"Surface pressure time {stored[stored.duplicated()][0]} "
            "repeats."
        )
    wanted = pd.DatetimeIndex(times).as_unit("ns")
    missing = wanted.difference(stored)
    if len(missing):
        raise ValueError(
            f"Surface pressure lacks {len(missing)} analysis time(s), the "
            f"first {missing[0]}; it is never interpolated in time."
        )
    result = data.sel(time=wanted.values).astype(np.float32).load()
    result.attrs = {"units": str(dataset[variable].attrs.get("units", "")),
                    "source": str(path)}
    return result


def check_same_grid(first: xr.DataArray | xr.Dataset,
                    second: xr.DataArray | xr.Dataset) -> None:
    r'''Require one latitude and longitude axis in both.

    Raises
    ------
    ValueError
        If an axis differs.

    Examples
    --------
    >>> check_same_grid(fields, surface)  # doctest: +SKIP
    '''
    for name in ("latitude", "longitude"):
        a = np.asarray(first[name].values, dtype=np.float64)
        b = np.asarray(second[name].values, dtype=np.float64)
        if a.shape != b.shape or not np.allclose(a, b):
            raise ValueError(
                f"The {name} of the surface pressure differs from that "
                "of the pressure levels."
            )


def _range_units(
        data: xr.DataArray,
        name: str,
        units: str,
        bounds: tuple[float, float],
) -> dict[str, str]:
    r'''Units of a field whose range must lie within ``bounds``.'''
    low_found = float(np.nanmin(data.values))
    high_found = float(np.nanmax(data.values))
    low, high = bounds
    if not (low <= low_found and high_found <= high):
        raise ValueError(
            f"{name} spans {low_found:.4g} to {high_found:.4g}, outside "
            f"{low:g} to {high:g} {units}: wrong units or variable."
        )
    return {"units": units,
            "basis": f"magnitude: {low_found:.4g} to {high_found:.4g} "
                     f"within {low:g} to {high:g} {units}"}


def _geopotential_units(
        data: xr.DataArray,
        attribute: str | None,
) -> dict[str, str]:
    r'''Geopotential or height, from the attribute and the 500 hPa level.'''
    spelled = str(attribute or "").replace(" ", "").lower()
    by_attribute = ("geopotential" if spelled in GEOPOTENTIAL_SPELLINGS
                    else "gpm" if spelled in HEIGHT_SPELLINGS else None)
    levels = np.asarray(data["level"].values, dtype=np.float64)
    match = np.flatnonzero(np.isclose(levels, 500.0))
    by_magnitude, text = None, "no 500 hPa level to check"
    if match.size:
        median = float(np.nanmedian(data.isel(level=int(match[0])).values))
        low, high = Z500_RANGE
        if low <= median <= high:
            by_magnitude = "gpm"
        elif low * physics.G0 <= median <= high * physics.G0:
            by_magnitude = "geopotential"
        else:
            raise ValueError(
                f"The 500 hPa geopotential median {median:.1f} is neither "
                f"a height ({low:g}-{high:g} m) nor a geopotential "
                f"({low * physics.G0:.0f}-{high * physics.G0:.0f} "
                "m2 s-2)."
            )
        text = f"500 hPa median {median:.1f}"
    if by_attribute is None and by_magnitude is None:
        raise ValueError(
            f"Cannot tell the geopotential units (attribute "
            f"{attribute!r}, {text})."
        )
    if by_attribute and by_magnitude and by_attribute != by_magnitude:
        raise ValueError(
            f"The geopotential attribute {attribute!r} says "
            f"{by_attribute} but the {text} looks like {by_magnitude}."
        )
    return {"units": by_attribute or by_magnitude,
            "basis": f"attribute {attribute!r}; {text}"}


def check_units(
        fields: xr.Dataset,
        surface_pressure: xr.DataArray | None = None,
) -> dict[str, dict[str, str]]:
    r'''Units of every loaded variable and the basis of each.

    Geopotential: its ``units`` attribute and the 500 hPa median, either
    a height (4000-6500 m) or that times g0.  Temperature 150-350 K,
    specific humidity -0.001-0.04 kg kg-1 (a maximum above 1 is g kg-1),
    winds within +-150 m s-1 and surface pressure 30000-110000 Pa (and
    its ``Pa`` attribute) by magnitude.

    Parameters
    ----------
    fields : xr.Dataset
        Output of ``load_pressure_fields``.
    surface_pressure : xr.DataArray or None
        Output of ``load_surface_pressure``.

    Returns
    -------
    dict[str, dict[str, str]]
        Per variable its ``units`` and ``basis``.

    Raises
    ------
    ValueError
        If a variable fails its check.

    Examples
    --------
    >>> check_units(fields)["temperature"]["units"]  # doctest: +SKIP
    'K'
    '''
    attributes = json.loads(fields.attrs.get("units_attributes", "{}"))
    found = {}
    if "geopotential" in fields:
        found["geopotential"] = _geopotential_units(
            fields["geopotential"], attributes.get("geopotential"),
        )
    if "temperature" in fields:
        found["temperature"] = _range_units(
            fields["temperature"], "temperature", "K", TEMPERATURE_RANGE,
        )
    if "specific_humidity" in fields:
        peak = float(np.nanmax(fields["specific_humidity"].values))
        if peak > 1.0:
            raise ValueError(
                f"Specific humidity reaches {peak:.3g}: it looks like "
                "g kg-1, not kg kg-1."
            )
        found["specific_humidity"] = _range_units(
            fields["specific_humidity"], "specific humidity", "kg kg-1",
            HUMIDITY_RANGE,
        )
    for key in ("u", "v"):
        if key in fields:
            peak = float(np.nanmax(np.abs(fields[key].values)))
            if peak > MAX_WIND:
                raise ValueError(
                    f"|{key}| reaches {peak:.1f}, beyond {MAX_WIND:g} "
                    "m s-1: wrong units or variable."
                )
            found[key] = {"units": "m s-1",
                          "basis": f"magnitude: max |{key}| {peak:.1f} <= "
                                   f"{MAX_WIND:g} m s-1 (no units "
                                   "attribute)"}
    if surface_pressure is not None:
        attribute = str(surface_pressure.attrs.get("units", ""))
        if attribute and attribute.replace(" ", "") != "Pa":
            raise ValueError(
                f"Surface pressure units {attribute!r}, expected Pa."
            )
        result = _range_units(surface_pressure, "surface pressure", "Pa",
                              SURFACE_PRESSURE_RANGE)
        result["basis"] = f"attribute {attribute!r}; {result['basis']}"
        found["surface_pressure"] = result
    return found


def write_netcdf(dataset: xr.Dataset, path: Path) -> Path:
    r'''Write a dataset under a partial name, then rename it.

    Examples
    --------
    >>> write_netcdf(dataset, Path("out.nc"))  # doctest: +SKIP
    '''
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    dataset.to_netcdf(partial)
    partial.replace(path)
    return path


def write_json(path: Path, payload: dict) -> Path:
    r'''Write a JSON file, paths and other objects as text.

    Examples
    --------
    >>> write_json(Path("p.json"), {"a": 1})  # doctest: +SKIP
    '''
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as stream:
        json.dump(payload, stream, indent=2, default=str)
    return path
```

- [ ] **Step 4: Run the tests and doctests**

```bash
$PY -m pytest tests/test_physical_balance_common.py \
    --doctest-modules evaluation/physical_balance/common.py \
    -q --no-cov -p no:cacheprovider
```

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add tests/test_physical_balance_common.py
git commit -m "test: ERA5 loading and unit checks of the balance check"
```

---

### Task 5: Hydrostatic analysis script

**Files:**
- Create `evaluation/physical_balance/analyze_era5_hydrostatic_balance.py`.
- Create `tests/test_physical_balance_scripts.py`.

- [ ] **Step 1: Write the failing tests**

`tests/test_physical_balance_scripts.py`:

```python
# -*- coding: utf-8 -*-
r'''Tests of the ERA5 balance scripts on a synthetic packed store.

The store is isothermal (T = 250 K) on the 5.625 deg grid.  Its
geopotential is the hypsometric profile plus a horizontal pattern that
is the same on every level, and its winds are the geostrophic wind of
that pattern.  So the dry hydrostatic residual vanishes, the virtual
one is -0.61 q H_Z, and the ageostrophic wind vanishes.  One cell of
the region has a surface pressure of 840 hPa.  The data loader is
monkeypatched to serve the in-memory store.
'''

# System modules
import pathlib

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.physical_balance import analyze_era5_geostrophic_balance \
    as geostrophic
from evaluation.physical_balance import analyze_era5_hydrostatic_balance \
    as hydrostatic
from evaluation.physical_balance import common
from evaluation.physical_balance import physics
from evaluation.physical_balance import plot_era5_balance as plot
from evaluation.physical_balance import validate_era5_balance as validate


LATITUDE = -87.1875 + 5.625 * np.arange(32)
LONGITUDE = 5.625 * np.arange(64)
LEVELS = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850,
                   925, 1000])
NAMES = ["geopotential", "temperature", "specific_humidity",
         "u_component_of_wind", "v_component_of_wind", "vertical_velocity",
         "10m_u_component_of_wind", "10m_v_component_of_wind",
         "mean_sea_level_pressure", "2m_temperature"]
TIMES = pd.date_range("2020-01-01", periods=8, freq="6h")
T0 = 250.0
U0 = 10.0
WAVE = 2.0e3
# One region cell (47.8125 N, 22.5 E) where 850 hPa is below ground.
HIGH_ROW, HIGH_COL = 24, 4
HIGH_PRESSURE = 84000.0
# The same cell in the region (rows from 36.5625 N, columns from 0 E).
REGION_ROW, REGION_COL = HIGH_ROW - 22, HIGH_COL


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_geopotential() -> np.ndarray:
    r'''Phi (level, latitude, longitude): hypsometric plus a pattern.'''
    vertical = -physics.R_DRY * T0 * np.log(LEVELS / 1000.0)
    phi = np.deg2rad(LATITUDE)[:, None]
    lam = np.deg2rad(LONGITUDE)[None, :]
    pattern = (2.0 * physics.OMEGA * physics.EARTH_RADIUS * U0
               * np.cos(phi) + WAVE * np.cos(phi) ** 2 * np.sin(2.0 * lam))
    return vertical[:, None, None] + pattern[None]


def _make_store(humidity: float | None = 0.0) -> xr.Dataset:
    r'''Packed store; without humidity the channel is left out.'''
    geopotential = _make_geopotential()
    u_g, v_g = physics.geostrophic_wind(geopotential[0], LATITUDE,
                                        LONGITUDE)
    names = (NAMES if humidity is not None
             else [name for name in NAMES if name != "specific_humidity"])
    fill = {"geopotential": geopotential, "temperature": T0,
            "specific_humidity": humidity,
            "u_component_of_wind": np.nan_to_num(u_g),
            "v_component_of_wind": np.nan_to_num(v_g)}
    shape = (TIMES.size, len(names), LEVELS.size, LONGITUDE.size,
             LATITUDE.size)
    truth = np.zeros(shape, dtype=np.float32)
    for index, name in enumerate(names):
        if name in fill:
            value = np.broadcast_to(
                fill[name], (LEVELS.size, LATITUDE.size, LONGITUDE.size),
            )
            truth[:, index] = np.swapaxes(value, -1, -2)[None]
    return xr.Dataset(
        {"truth": (("time", "var_name", "level", "longitude", "latitude"),
                   truth, {"units": "m**2 s**-2",
                           "standard_name": "geopotential"})},
        coords={"time": TIMES, "var_name": names, "level": LEVELS,
                "longitude": LONGITUDE, "latitude": LATITUDE},
    )


def _make_surface(times: pd.DatetimeIndex = TIMES) -> xr.Dataset:
    r'''1010 hPa everywhere but 840 hPa at the high cell.'''
    values = np.full((times.size, LONGITUDE.size, LATITUDE.size),
                     101000.0, dtype=np.float32)
    values[:, HIGH_COL, HIGH_ROW] = HIGH_PRESSURE
    return xr.Dataset(
        {"surface_pressure": (("time", "longitude", "latitude"), values,
                              {"units": "Pa"})},
        coords={"time": times, "longitude": LONGITUDE,
                "latitude": LATITUDE},
    )


def _serve(
        monkeypatch: pytest.MonkeyPatch,
        store: xr.Dataset,
        surface: xr.Dataset,
) -> None:
    r'''Open the store for *.zarr paths and the surface pressure else.'''
    def _open(path: pathlib.Path) -> xr.Dataset:
        return store if str(path).endswith(".zarr") else surface

    monkeypatch.setattr(common, "open_dataset", _open)


def _args(tmp_path: pathlib.Path, *extra: str) -> list[str]:
    r'''Command line of the analyses on the synthetic inputs.'''
    return ["--input", str(tmp_path / "store.zarr"),
            "--surface-pressure", str(tmp_path / "sp.nc"),
            "--output-dir", str(tmp_path / "out"), *extra]


def _load(path: pathlib.Path) -> xr.Dataset:
    r'''A NetCDF output, in memory.'''
    with xr.open_dataset(path) as stored:
        return stored.load()


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestHydrostaticFunctional:
    r'''The hydrostatic analysis end to end.'''

    def test_main_closes_the_isothermal_balance(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''E_H vanishes; the high cell drops out of 850-500 only.'''
        _serve(monkeypatch, _make_store(0.0), _make_surface())

        out = hydrostatic.main(_args(tmp_path))

        data = _load(out / hydrostatic.FIELD_FILE)
        assert data["E_H"].dims == ("time", "layer", "tv_mode",
                                    "latitude", "longitude")
        assert (data.sizes["latitude"], data.sizes["longitude"]) == (9, 11)
        assert data["layer"].values.tolist() == ["850-500", "700-300"]
        assert float(np.nanmax(np.abs(data["E_H"].values))) < 0.02
        valid = data["valid"].values
        assert not valid[:, 0, REGION_ROW, REGION_COL].any()
        assert valid[:, 1, REGION_ROW, REGION_COL].all()
        assert np.isnan(data["E_H"].values[:, 0, :, REGION_ROW,
                                           REGION_COL]).all()
        expected = physics.R_DRY / physics.G0 * T0 * np.log(850.0 / 500.0)
        metrics = pd.read_csv(out / hydrostatic.METRICS_FILE)
        assert len(metrics) == TIMES.size * 2 * 2
        primary = metrics[metrics["layer"] == "850-500"]
        np.testing.assert_allclose(primary["mean_hz"], expected, rtol=1e-6)
        assert set(pd.read_csv(out / hydrostatic.SUMMARY_FILE)["group"]) \
            == {"all", "DJF"}
        assert set(pd.read_csv(out / hydrostatic.DAILY_FILE)["group"]) \
            == {"2020-01-01", "2020-01-02"}
        assert (out / hydrostatic.PARAMETERS_FILE).is_file()

    def test_humidity_lowers_the_virtual_residual(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Virtual E_H = -0.61 q H_Z; dry E_H stays zero.'''
        _serve(monkeypatch, _make_store(0.005), _make_surface())

        data = _load(hydrostatic.main(_args(tmp_path))
                     / hydrostatic.FIELD_FILE)

        expected = -physics.VIRTUAL_FACTOR * 0.005 * data["H_Z"].values
        np.testing.assert_allclose(
            data["E_H"].sel(tv_mode="virtual").values, expected, rtol=1e-3,
        )
        dry = data["E_H"].sel(tv_mode="dry").values
        assert float(np.nanmax(np.abs(dry))) < 0.02

    def test_store_without_humidity_falls_back_to_dry(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Only dry results, flagged as the dry-air approximation.'''
        _serve(monkeypatch, _make_store(None), _make_surface())

        with pytest.warns(UserWarning, match="dry-air"):
            out = hydrostatic.main(_args(tmp_path))

        data = _load(out / hydrostatic.FIELD_FILE)
        assert data["tv_mode"].values.tolist() == ["dry"]
        assert int(data.attrs["dry_air_approximation"]) == 1


class TestHydrostaticErrors:
    r'''Refused settings and inputs.'''

    def test_virtual_mode_needs_humidity(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--tv-mode virtual without specific humidity raises.'''
        _serve(monkeypatch, _make_store(None), _make_surface())

        with pytest.raises(ValueError, match="specific_humidity"):
            hydrostatic.main(_args(tmp_path, "--tv-mode", "virtual"))

    def test_surface_pressure_must_cover_every_time(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A missing surface-pressure time raises.'''
        _serve(monkeypatch, _make_store(0.0), _make_surface(TIMES[:-1]))

        with pytest.raises(ValueError, match="lacks"):
            hydrostatic.main(_args(tmp_path))

    @pytest.mark.parametrize("layer, match",
                             [("1100-500", "extrapolated"),
                              ("500-850", "bottom")])
    def test_bad_layers(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
            layer: str,
            match: str,
    ) -> None:
        r'''Layers beyond the levels or written top first raise.'''
        _serve(monkeypatch, _make_store(0.0), _make_surface())

        with pytest.raises(ValueError, match=match):
            hydrostatic.main(_args(tmp_path, "--layers", layer))
```

The imports of `geostrophic`, `plot` and `validate` are used by Tasks 6
to 8. Until those modules exist, the test run fails at import. That is
expected while this task is in progress. To run this task's tests on
their own, keep those three import lines out until their tasks add the
modules.

- [ ] **Step 2: Run them to verify they fail**

Comment out the three imports first. Then run:

```bash
$PY -m pytest tests/test_physical_balance_scripts.py -q --no-cov \
    -p no:cacheprovider
```

Expected: an ImportError on `analyze_era5_hydrostatic_balance`.

- [ ] **Step 3: Write `evaluation/physical_balance/analyze_era5_hydrostatic_balance.py`**

```python
#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Hydrostatic balance of ERA5: layer thickness against temperature.

For every 6-hourly time and every layer of ``--layers`` (default
850-500 hPa, the primary check, and 700-300 hPa):

* H_Z = (Phi_top - Phi_bottom) / g0 from the geopotential;
* H_T = (R_d / g0) int T_v d ln p, trapezoids in ln p over the levels
  of the layer, with T_v = T (1 + 0.61 q) (``virtual``) and T_v = T
  (``dry``); ``--tv-mode both`` (default) gives both;
* E_H = H_Z - H_T and |E_H|.

A cell is valid at a time when the layer's bottom pressure is below
its surface pressure; otherwise every field of the cell is NaN then.
The fields are computed on the whole grid and cut to ``--region``
(default 0-60 E, 35-85 N).

Metrics (cos(latitude) weights over the valid cells), per time, layer
and mode: bias, RMSE, MAE, P50/P90/P95/P99 of |E_H|, the RMSE relative
to the RMS of H_Z (%) and to its spatial standard deviation, the mean
H_Z and H_T, the valid cells and area share.  Days, seasons and the
whole period pool the 6-hourly residuals; the RMSE and the relative
RMSEs are also summarised by their 6-hourly mean, P5 and P95.

Outputs, in ``--output-dir`` (default
``evaluation/physical_balance/era5_reference``):
``era5_hydrostatic_balance.nc``, ``era5_hydrostatic_metrics.csv`` and
its ``_daily.csv`` and ``_summary.csv``, and
``era5_hydrostatic_run_parameters.json``.

Examples
--------
::

    python -m evaluation.physical_balance.analyze_era5_hydrostatic_balance \
        --input <store>.zarr --surface-pressure <sp>.nc \
        --start 2020-01-01 --end 2021-12-31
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
from . import common
from . import physics


__all__ = ["aggregate_metrics", "build_parser", "compute_hydrostatic",
           "error_statistics", "main", "metrics_table", "needed_levels",
           "parse_layer", "tv_modes"]

FIELD_FILE = "era5_hydrostatic_balance.nc"
METRICS_FILE = "era5_hydrostatic_metrics.csv"
DAILY_FILE = "era5_hydrostatic_metrics_daily.csv"
SUMMARY_FILE = "era5_hydrostatic_metrics_summary.csv"
PARAMETERS_FILE = "era5_hydrostatic_run_parameters.json"
DEFAULT_LAYERS = ("850-500", "700-300")
TV_CHOICES = ("both", "virtual", "dry")
QUANTILE_COLUMNS = tuple(f"p{round(100 * value)}"
                         for value in common.QUANTILES)
# Summarised by their 6-hourly mean, P5 and P95; the RMSE is also
# pooled, the relative ones are not.
SERIES_COLUMNS = ("rmse", "relative_rmse_pct", "rmse_over_std_hz")
VARIABLE_ATTRS = {
    "H_Z": ("thickness from the geopotential", "m"),
    "H_T": ("thickness from the virtual temperature", "m"),
    "E_H": ("hydrostatic residual H_Z - H_T", "m"),
    "abs_E_H": ("absolute hydrostatic residual", "m"),
    "valid": ("layer bottom above the ground", "1"),
}


def build_parser() -> argparse.ArgumentParser:
    r'''Command-line controls.

    Returns
    -------
    argparse.ArgumentParser
        The data options of ``common`` and the layers, mode and plot
        options.

    Examples
    --------
    >>> args = build_parser().parse_args(
    ...     ["--input", "store.zarr", "--surface-pressure", "sp.nc"])
    >>> args.layers, args.tv_mode, args.plot
    (['850-500', '700-300'], 'both', False)
    '''
    parser = argparse.ArgumentParser(
        description=("Hydrostatic balance of ERA5: thickness from the "
                     "geopotential against the temperature integral."),
    )
    common.add_data_arguments(parser)
    parser.add_argument(
        "--layers", nargs="+", default=list(DEFAULT_LAYERS),
        help="Layers BOTTOM-TOP in hPa (default 850-500 700-300).",
    )
    parser.add_argument(
        "--tv-mode", choices=TV_CHOICES, default="both",
        help="Virtual temperature, dry air, or both (default).",
    )
    parser.add_argument("--plot", action="store_true",
                        help="Draw the figures after the analysis.")
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def parse_layer(text: str) -> tuple[float, float]:
    r'''Bottom and top of a layer written ``"850-500"`` (hPa).

    Raises
    ------
    ValueError
        If the text is not two numbers or the bottom is not the larger.

    Examples
    --------
    >>> parse_layer("850-500")
    (850.0, 500.0)
    '''
    parts = str(text).split("-")
    if len(parts) != 2:
        raise ValueError(f"Layer {text!r} is not written BOTTOM-TOP.")
    bottom, top = (float(part) for part in parts)
    if not top < bottom:
        raise ValueError(
            f"Layer {text!r}: the bottom (first) must have the larger "
            "pressure."
        )
    return bottom, top


def layer_name(bottom: float, top: float) -> str:
    r'''Name of a layer.

    Examples
    --------
    >>> layer_name(850.0, 500.0)
    '850-500'
    '''
    return f"{float(bottom):g}-{float(top):g}"


def tv_modes(
        requested: str,
        has_humidity: bool,
) -> tuple[tuple[str, ...], bool]:
    r'''Temperature modes computed and the dry-air approximation flag.

    Without specific humidity ``both`` falls back to ``dry`` with a
    warning and ``virtual`` raises.  The flag is True when only dry
    results exist.

    Raises
    ------
    ValueError
        If ``requested`` is unknown or needs the missing humidity.

    Examples
    --------
    >>> tv_modes("both", True)
    (('virtual', 'dry'), False)
    '''
    if requested not in TV_CHOICES:
        raise ValueError(f"tv_mode must be one of {TV_CHOICES}.")
    if not has_humidity:
        if requested == "virtual":
            raise ValueError(
                "--tv-mode virtual needs specific_humidity, absent from "
                "the input; use dry or both."
            )
        warnings.warn("No specific humidity: the dry-air approximation "
                      "T_v = T is used.", UserWarning, stacklevel=2)
        return ("dry",), True
    modes = ("virtual", "dry") if requested == "both" else (requested,)
    return modes, requested == "dry"


def needed_levels(
        levels: np.ndarray,
        layers: list[tuple[float, float]],
) -> list[float]:
    r'''Levels of the input every layer needs, bounds' neighbours too.

    Raises
    ------
    ValueError
        As ``physics.layer_pressures``.

    Examples
    --------
    >>> needed_levels(np.array([300, 500, 600, 700, 850, 1000]),
    ...               [(850.0, 500.0), (800.0, 600.0)])
    [500.0, 600.0, 700.0, 850.0]
    '''
    available = np.unique(np.asarray(levels, dtype=np.float64))
    slack = 1.0 + physics.PRESSURE_TOLERANCE
    keep = set()
    for bottom, top in layers:
        physics.layer_pressures(available, bottom, top)
        upper = available[available <= top * slack].max()
        lower = available[available * slack >= bottom].min()
        keep.update(available[(available >= upper)
                              & (available <= lower)].tolist())
    return sorted(keep)


def compute_hydrostatic(
        fields: xr.Dataset,
        surface_pressure: xr.DataArray,
        layers: list[tuple[float, float]],
        modes: tuple[str, ...],
        region: tuple[float, float, float, float],
        units: str = "geopotential",
) -> xr.Dataset:
    r'''H_Z, H_T, E_H and validity of every layer, cut to the region.

    Parameters
    ----------
    fields : xr.Dataset
        ``geopotential``, ``temperature`` and optionally
        ``specific_humidity`` ``(time, level, latitude, longitude)``.
    surface_pressure : xr.DataArray
        Pa, ``(time, latitude, longitude)`` on the same grid.
    layers : list[tuple[float, float]]
        ``(bottom, top)`` in hPa.
    modes : tuple[str, ...]
        ``virtual`` and/or ``dry``.
    region : tuple[float, float, float, float]
        ``(west, east, south, north)``.
    units : {"geopotential", "gpm"}
        Units of ``geopotential``.

    Returns
    -------
    xr.Dataset
        ``H_Z`` and ``valid`` ``(time, layer, latitude, longitude)``,
        ``H_T``, ``E_H`` and ``abs_E_H`` ``(time, layer, tv_mode,
        latitude, longitude)``, NaN where invalid; attribute
        ``layer_levels_hpa`` (JSON).

    Raises
    ------
    ValueError
        If ``virtual`` is asked without humidity, or as
        ``physics.layer_pressures``.

    Examples
    --------
    >>> data = compute_hydrostatic(fields, surface, [(850.0, 500.0)],
    ...                            ("dry",), (0, 60, 35, 85))
    ... # doctest: +SKIP
    '''
    levels = np.asarray(fields["level"].values, dtype=np.float64)
    latitude = np.asarray(fields["latitude"].values, dtype=np.float64)
    longitude = np.asarray(fields["longitude"].values, dtype=np.float64)
    rows, cols = common.region_indices(latitude, longitude, region)
    geopotential = np.asarray(fields["geopotential"].values)
    temperature = np.asarray(fields["temperature"].values)
    humidity = (np.asarray(fields["specific_humidity"].values)
                if "specific_humidity" in fields else None)
    if "virtual" in modes and humidity is None:
        raise ValueError("The virtual mode needs specific_humidity.")
    pressure = np.asarray(surface_pressure.values, dtype=np.float64)
    names, h_z_all, h_t_all, valid_all, nodes = [], [], [], [], {}
    for bottom, top in layers:
        name = layer_name(bottom, top)
        names.append(name)
        nodes[name] = physics.layer_pressures(levels, bottom, top).tolist()
        inside = physics.level_valid(bottom, pressure)
        h_z = physics.thickness_from_geopotential(
            physics.value_at_pressure(geopotential, levels, top, axis=1),
            physics.value_at_pressure(geopotential, levels, bottom,
                                      axis=1),
            units,
        )
        per_mode = []
        for mode in modes:
            virtual = physics.virtual_temperature(
                temperature, humidity if mode == "virtual" else None,
            )
            per_mode.append(physics.thickness_from_temperature(
                virtual, levels, bottom, top, axis=1,
            ))
        h_t = np.stack(per_mode, axis=1)
        h_z_all.append(common.cut_region(np.where(inside, h_z, np.nan),
                                         rows, cols))
        h_t_all.append(common.cut_region(
            np.where(inside[:, None], h_t, np.nan), rows, cols,
        ))
        valid_all.append(common.cut_region(inside, rows, cols))
    h_z = np.stack(h_z_all, axis=1)
    h_t = np.stack(h_t_all, axis=1)
    residual = h_z[:, :, None] - h_t
    plane = ("latitude", "longitude")
    by_mode = ("time", "layer", "tv_mode", *plane)
    dataset = xr.Dataset(
        {
            "H_Z": (("time", "layer", *plane), h_z.astype(np.float32)),
            "H_T": (by_mode, h_t.astype(np.float32)),
            "E_H": (by_mode, residual.astype(np.float32)),
            "abs_E_H": (by_mode, np.abs(residual).astype(np.float32)),
            "valid": (("time", "layer", *plane),
                      np.stack(valid_all, axis=1)),
        },
        coords={
            "time": fields["time"].values,
            "layer": np.array(names, dtype=str),
            "tv_mode": np.array(modes, dtype=str),
            "latitude": latitude[rows],
            "longitude": longitude[cols],
        },
    )
    for name, (long_name, unit) in VARIABLE_ATTRS.items():
        dataset[name].attrs = {"long_name": long_name, "units": unit}
    dataset.attrs = {"R_d": physics.R_DRY, "g0": physics.G0,
                     "layer_levels_hpa": json.dumps(nodes),
                     "region": [float(value) for value in region]}
    return dataset


def error_statistics(
        errors: np.ndarray,
        h_z: np.ndarray,
        h_t: np.ndarray,
        weights: np.ndarray,
) -> dict[str, float]:
    r'''Weighted statistics of E_H, H_Z and H_T over the finite cells.

    Examples
    --------
    >>> stats = error_statistics(np.array([[1.0, -1.0]]),
    ...                          np.array([[4000.0, 4000.0]]),
    ...                          np.array([[3999.0, 4001.0]]),
    ...                          np.ones((1, 1)))
    >>> stats["bias"], stats["rmse"], stats["mae"]
    (0.0, 1.0, 1.0)
    '''
    rmse = common.weighted_rmse(errors, weights)
    absolute = np.abs(np.asarray(errors, dtype=np.float64))
    quantiles = common.weighted_quantiles(absolute, weights,
                                          common.QUANTILES)
    return {
        "bias": common.weighted_mean(errors, weights),
        "rmse": rmse,
        "mae": common.weighted_mean(absolute, weights),
        **{name: float(value)
           for name, value in zip(QUANTILE_COLUMNS, quantiles)},
        "relative_rmse_pct": 100.0 * common.ratio(
            rmse, common.weighted_rmse(h_z, weights)),
        "rmse_over_std_hz": common.ratio(
            rmse, common.weighted_std(h_z, weights)),
        "mean_hz": common.weighted_mean(h_z, weights),
        "mean_ht": common.weighted_mean(h_t, weights),
    }


def metrics_table(dataset: xr.Dataset) -> pd.DataFrame:
    r'''One row of statistics per time, layer and mode.

    Examples
    --------
    >>> table = metrics_table(dataset)  # doctest: +SKIP
    '''
    weights = common.area_weights(dataset["latitude"].values)[:, None]
    times = pd.DatetimeIndex(dataset["time"].values)
    rows = []
    for layer in dataset["layer"].values:
        h_z = dataset["H_Z"].sel(layer=layer).values
        valid = dataset["valid"].sel(layer=layer).values
        for mode in dataset["tv_mode"].values:
            h_t = dataset["H_T"].sel(layer=layer, tv_mode=mode).values
            errors = dataset["E_H"].sel(layer=layer, tv_mode=mode).values
            for index, time in enumerate(times):
                rows.append({
                    "time": time, "layer": str(layer),
                    "tv_mode": str(mode),
                    **error_statistics(errors[index], h_z[index],
                                       h_t[index], weights),
                    **common.coverage_statistics(valid[index], weights),
                })
    return pd.DataFrame(rows)


def aggregate_metrics(
        dataset: xr.Dataset,
        per_time: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    r'''Daily and summary (period and seasons) statistics.

    Every group pools the 6-hourly residuals of its times and cells;
    the RMSE and the relative RMSEs also get the mean, P5 and P95 of
    their 6-hourly values.

    Examples
    --------
    >>> daily, summary = aggregate_metrics(dataset,
    ...                                    table)  # doctest: +SKIP
    '''
    weights = common.area_weights(dataset["latitude"].values)[:, None]
    groups = common.time_groups(dataset["time"].values)
    tables = {}
    for kind, members in groups.items():
        rows = []
        for layer in dataset["layer"].values:
            h_z = dataset["H_Z"].sel(layer=layer).values
            valid = dataset["valid"].sel(layer=layer).values
            for mode in dataset["tv_mode"].values:
                h_t = dataset["H_T"].sel(layer=layer, tv_mode=mode).values
                errors = dataset["E_H"].sel(layer=layer,
                                            tv_mode=mode).values
                series = per_time[(per_time["layer"] == str(layer))
                                  & (per_time["tv_mode"] == str(mode))]
                for label, index in members.items():
                    pooled = error_statistics(errors[index], h_z[index],
                                              h_t[index], weights)
                    for name in SERIES_COLUMNS[1:]:
                        pooled.pop(name)
                    row = {"group": label, "layer": str(layer),
                           "tv_mode": str(mode), "n_times": int(index.size),
                           **pooled,
                           **common.coverage_statistics(valid[index],
                                                        weights)}
                    for name in SERIES_COLUMNS:
                        values = series[name].to_numpy(
                            dtype=np.float64)[index]
                        mean, low, high = common.series_stats(values)
                        row.update({f"{name}_mean": mean,
                                    f"{name}_p5": low,
                                    f"{name}_p95": high})
                    rows.append(row)
        tables[kind] = pd.DataFrame(rows)
    return tables["daily"], tables["summary"]


def main(argv: list[str] | None = None) -> Path:
    r'''Load, compute, write the fields, metrics and parameters.

    Parameters
    ----------
    argv : list[str] or None
        Command line; None reads ``sys.argv``.

    Returns
    -------
    Path
        The output directory.

    Raises
    ------
    FileNotFoundError, KeyError, ValueError
        From the loaders and checks of ``common`` and ``physics``.

    Examples
    --------
    >>> main(["--input", "store.zarr", "--surface-pressure",
    ...       "sp.nc"])  # doctest: +SKIP
    '''
    args = build_parser().parse_args(argv)
    layers = [parse_layer(text) for text in args.layers]
    region = tuple(float(value) for value in args.region)
    levels = needed_levels(common.store_levels(args.input), layers)
    names = {key: common.VARIABLE_NAMES[key]
             for key in ("geopotential", "temperature",
                         "specific_humidity")}
    fields = common.load_pressure_fields(
        args.input, names, levels, args.start, args.end,
        optional=("specific_humidity",),
    )
    time_axis = common.check_time_axis(fields["time"].values)
    surface = common.load_surface_pressure(args.surface_pressure,
                                           fields["time"].values)
    common.check_same_grid(fields, surface)
    units = common.check_units(fields, surface)
    modes, dry = tv_modes(args.tv_mode, "specific_humidity" in fields)
    dataset = compute_hydrostatic(
        fields, surface, layers, modes, region,
        units["geopotential"]["units"],
    )
    dataset.attrs.update({
        "source": str(args.input),
        "surface_pressure_source": str(args.surface_pressure),
        "period": f"{time_axis['start']} to {time_axis['end']}",
        "unit_basis": json.dumps(units),
        "dry_air_approximation": int(dry),
    })
    output_dir = Path(args.output_dir)
    common.write_netcdf(dataset, output_dir / FIELD_FILE)
    per_time = metrics_table(dataset)
    per_time.to_csv(output_dir / METRICS_FILE, index=False)
    daily, summary = aggregate_metrics(dataset, per_time)
    daily.to_csv(output_dir / DAILY_FILE, index=False)
    summary.to_csv(output_dir / SUMMARY_FILE, index=False)
    common.write_json(output_dir / PARAMETERS_FILE, {
        "arguments": vars(args), "levels_loaded_hpa": levels,
        "layer_levels_hpa": json.loads(dataset.attrs["layer_levels_hpa"]),
        "modes": list(modes), "dry_air_approximation": bool(dry),
        "units": units, "time_axis": time_axis,
    })
    period = summary[summary["group"] == "all"]
    print(period[["layer", "tv_mode", "bias", "rmse", "mae",
                  "p95"]].to_string(index=False))
    if args.plot:
        from . import plot_era5_balance
        plot_era5_balance.draw_available(output_dir, dpi=args.dpi)
    print(f"Wrote {output_dir}")
    return output_dir


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the tests and doctests**

```bash
$PY -m pytest tests/test_physical_balance_scripts.py \
    --doctest-modules \
    evaluation/physical_balance/analyze_era5_hydrostatic_balance.py \
    -q --no-cov -p no:cacheprovider
```

Expected: the hydrostatic tests pass.

- [ ] **Step 5: Commit**

```bash
git add tests/test_physical_balance_scripts.py
git commit -m "test: ERA5 hydrostatic balance analysis"
```

---

### Task 6: Geostrophic analysis script

**Files:**
- Create `evaluation/physical_balance/analyze_era5_geostrophic_balance.py`.
- Modify `tests/test_physical_balance_scripts.py`: restore the
  `geostrophic` import and append the classes below.

- [ ] **Step 1: Append the failing tests**

```python
class TestGeostrophicFunctional:
    r'''The geostrophic analysis end to end.'''

    def test_main_recovers_the_geostrophic_wind(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''The store's winds are geostrophic: V_a vanishes, r = 1.'''
        _serve(monkeypatch, _make_store(0.0), _make_surface())

        out = geostrophic.main(_args(tmp_path))

        data = _load(out / geostrophic.FIELD_FILE)
        assert data["U_a"].dims == ("time", "level", "latitude",
                                    "longitude")
        assert data["level"].values.tolist() == [500.0, 300.0, 850.0]
        at_500 = data.sel(level=500.0)
        assert float(np.nanmax(at_500["speed_a"].values)) < 1e-3
        assert bool(at_500["valid"].values.all())
        metrics = pd.read_csv(out / geostrophic.METRICS_FILE)
        rows = metrics[metrics["level_hpa"] == 500.0]
        assert (rows["corr_u"] > 0.999).all()
        assert (rows["corr_v"] > 0.999).all()
        assert (rows["relative_g"] < 1e-4).all()
        assert {"alpha_mean", "ageo_p95", "force_relative"} <= set(
            metrics.columns)
        assert set(pd.read_csv(out / geostrophic.SUMMARY_FILE)["group"]) \
            == {"all", "DJF"}

    def test_high_terrain_masks_850_and_its_neighbours(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''850 hPa is invalid at the high cell and its four neighbours.'''
        _serve(monkeypatch, _make_store(0.0), _make_surface())

        data = _load(geostrophic.main(_args(tmp_path))
                     / geostrophic.FIELD_FILE)

        valid = data["valid"].sel(level=850.0).values[0]
        for row, col in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            assert not valid[REGION_ROW + row, REGION_COL + col]
        assert valid[REGION_ROW + 3, REGION_COL + 3]
        assert np.isnan(data["U_g"].sel(level=850.0).values[
            0, REGION_ROW, REGION_COL])
```

- [ ] **Step 2: Run them to verify they fail**

```bash
$PY -m pytest tests/test_physical_balance_scripts.py -q --no-cov \
    -p no:cacheprovider
```

Expected: an ImportError on `analyze_era5_geostrophic_balance`.

- [ ] **Step 3: Write `evaluation/physical_balance/analyze_era5_geostrophic_balance.py`**

```python
#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Geostrophic balance of ERA5: the wind against the geostrophic wind.

On every level of ``--levels`` (default 500 hPa, the primary check,
300 hPa and 850 hPa) and every 6-hourly time, on the whole grid with
spherical centred differences (``physics``):

* U_g = -(1 / (f a)) dPhi/dphi and V_g = (1 / (f a cos(phi)))
  dPhi/dlambda, f = 2 Omega sin(phi);
* U_a = U - U_g, V_a = V - V_g and the speeds |V|, |V_g| and |V_a|;
* alpha, the angle between V and V_g, where both are at least
  ``--min-speed`` (5 m s-1);
* R_x = -(1 / (a cos(phi))) dPhi/dlambda + f V and
  R_y = -(1 / a) dPhi/dphi - f U, so |R_force| = |f| |V_a|, and the
  pressure gradient force |PGF| = |f| |V_g|.

A cell is valid on level p at a time when p is below the surface
pressure at the cell and at the four neighbours of its differences.
Everything is cut to ``--region`` (default 0-60 E, 35-85 N).

Metrics (cos(latitude) weights over the valid cells), per time and
level: correlations of U with U_g and of V with V_g, the bias and RMSE
of U_a and V_a, RMSE_G = sqrt(<U_a^2 + V_a^2>), R_G = RMSE_G /
sqrt(<U^2 + V^2>), the mean and median angle, P50/P90/P95/P99 of
|V_a|, <|R_force|> and <|R_force|> / <|PGF|>, the valid cells and
area.  Days, seasons and the whole period pool the residuals; the
correlations, R_G and the angle are summarised by their 6-hourly mean,
P5 and P95, as is RMSE_G.

A non-zero ageostrophic wind holds inertial, curvature and frictional
effects: it is not evidence that ERA5 breaks physics.

Outputs, in ``--output-dir``: ``era5_geostrophic_balance.nc``,
``era5_geostrophic_metrics.csv`` and its ``_daily.csv`` and
``_summary.csv``, and ``era5_geostrophic_run_parameters.json``.

Examples
--------
::

    python -m evaluation.physical_balance.analyze_era5_geostrophic_balance \
        --input <store>.zarr --surface-pressure <sp>.nc \
        --start 2020-01-01 --end 2021-12-31
'''

# System modules
from __future__ import annotations

import argparse
import json
from pathlib import Path

# External modules
import numpy as np
import pandas as pd
import xarray as xr

# Internal modules
from . import common
from . import physics


__all__ = ["aggregate_metrics", "balance_statistics", "build_parser",
           "compute_geostrophic", "level_fields", "main",
           "metrics_table"]

FIELD_FILE = "era5_geostrophic_balance.nc"
METRICS_FILE = "era5_geostrophic_metrics.csv"
DAILY_FILE = "era5_geostrophic_metrics_daily.csv"
SUMMARY_FILE = "era5_geostrophic_metrics_summary.csv"
PARAMETERS_FILE = "era5_geostrophic_run_parameters.json"
DEFAULT_LEVELS = (500.0, 300.0, 850.0)
DEFAULT_MIN_SPEED = 5.0
QUANTILE_COLUMNS = tuple(f"ageo_p{round(100 * value)}"
                         for value in common.QUANTILES)
# Summarised by their 6-hourly mean, P5 and P95; RMSE_G is also
# pooled, the others are not.
SERIES_COLUMNS = ("rmse_g", "corr_u", "corr_v", "relative_g",
                  "alpha_mean", "alpha_median")
FIELD_ATTRS = {
    "Z": ("geopotential height", "m"),
    "U": ("zonal wind", "m s-1"),
    "V": ("meridional wind", "m s-1"),
    "U_g": ("geostrophic zonal wind", "m s-1"),
    "V_g": ("geostrophic meridional wind", "m s-1"),
    "U_a": ("ageostrophic zonal wind U - U_g", "m s-1"),
    "V_a": ("ageostrophic meridional wind V - V_g", "m s-1"),
    "speed": ("wind speed", "m s-1"),
    "speed_g": ("geostrophic wind speed", "m s-1"),
    "speed_a": ("ageostrophic wind speed", "m s-1"),
    "alpha": ("angle between the wind and the geostrophic wind",
              "degree"),
    "R_x": ("zonal force residual -dPhi/dx + f V", "m s-2"),
    "R_y": ("meridional force residual -dPhi/dy - f U", "m s-2"),
    "R_force": ("magnitude of the force residual", "m s-2"),
    "PGF": ("magnitude of the pressure gradient force", "m s-2"),
}


def build_parser() -> argparse.ArgumentParser:
    r'''Command-line controls.

    Returns
    -------
    argparse.ArgumentParser
        The data options of ``common`` and the levels, speed and plot
        options.

    Examples
    --------
    >>> args = build_parser().parse_args(
    ...     ["--input", "store.zarr", "--surface-pressure", "sp.nc"])
    >>> args.levels, args.min_speed
    ([500.0, 300.0, 850.0], 5.0)
    '''
    parser = argparse.ArgumentParser(
        description=("Geostrophic balance of ERA5: the wind against the "
                     "geostrophic wind and the force residual."),
    )
    common.add_data_arguments(parser)
    parser.add_argument(
        "--levels", type=float, nargs="+", default=list(DEFAULT_LEVELS),
        help="Pressure levels, hPa (default 500 300 850).",
    )
    parser.add_argument(
        "--min-speed", type=float, default=DEFAULT_MIN_SPEED,
        help="Slowest wind and geostrophic wind with an angle, m s-1.",
    )
    parser.add_argument("--plot", action="store_true",
                        help="Draw the figures after the analysis.")
    parser.add_argument("--dpi", type=int, default=300)
    return parser


def level_fields(
        geopotential: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        latitude: np.ndarray,
        longitude: np.ndarray,
        min_speed: float = DEFAULT_MIN_SPEED,
) -> dict[str, np.ndarray]:
    r'''Every geostrophic diagnostic of one level on the whole grid.

    Parameters
    ----------
    geopotential : np.ndarray
        Phi, m2 s-2, ``(time, latitude, longitude)``.
    u, v : np.ndarray
        Wind, m s-1.
    latitude, longitude : np.ndarray
        Grid, degrees.
    min_speed : float
        Slowest speed with an angle.

    Returns
    -------
    dict[str, np.ndarray]
        The fields of ``FIELD_ATTRS``.

    Examples
    --------
    >>> fields = level_fields(phi, u, v, lat, lon)  # doctest: +SKIP
    '''
    wind_u = np.asarray(u, dtype=np.float64)
    wind_v = np.asarray(v, dtype=np.float64)
    u_g, v_g = physics.geostrophic_wind(geopotential, latitude, longitude)
    u_a, v_a, speed_a = physics.ageostrophic_wind(wind_u, wind_v, u_g, v_g)
    r_x, r_y, pgf = physics.force_residual(geopotential, wind_u, wind_v,
                                           latitude, longitude)
    return {
        "Z": np.asarray(geopotential, dtype=np.float64) / physics.G0,
        "U": wind_u, "V": wind_v, "U_g": u_g, "V_g": v_g,
        "U_a": u_a, "V_a": v_a,
        "speed": np.hypot(wind_u, wind_v),
        "speed_g": np.hypot(u_g, v_g),
        "speed_a": speed_a,
        "alpha": physics.wind_angle(wind_u, wind_v, u_g, v_g, min_speed),
        "R_x": r_x, "R_y": r_y, "R_force": np.hypot(r_x, r_y),
        "PGF": pgf,
    }


def compute_geostrophic(
        fields: xr.Dataset,
        surface_pressure: xr.DataArray,
        region: tuple[float, float, float, float],
        units: str = "geopotential",
        min_speed: float = DEFAULT_MIN_SPEED,
) -> xr.Dataset:
    r'''Fields of every level, NaN where invalid, cut to the region.

    Parameters
    ----------
    fields : xr.Dataset
        ``geopotential``, ``u`` and ``v`` ``(time, level, latitude,
        longitude)``.
    surface_pressure : xr.DataArray
        Pa, ``(time, latitude, longitude)``.
    region : tuple[float, float, float, float]
        ``(west, east, south, north)``.
    units : {"geopotential", "gpm"}
        Units of ``geopotential``.
    min_speed : float
        Slowest speed with an angle.

    Returns
    -------
    xr.Dataset
        ``FIELD_ATTRS`` and ``valid`` ``(time, level, latitude,
        longitude)``.

    Examples
    --------
    >>> data = compute_geostrophic(fields, surface,
    ...                            (0, 60, 35, 85))  # doctest: +SKIP
    '''
    latitude = np.asarray(fields["latitude"].values, dtype=np.float64)
    longitude = np.asarray(fields["longitude"].values, dtype=np.float64)
    rows, cols = common.region_indices(latitude, longitude, region)
    pressure = np.asarray(surface_pressure.values, dtype=np.float64)
    levels = np.asarray(fields["level"].values, dtype=np.float64)
    stacks = {name: [] for name in FIELD_ATTRS}
    valid_stack = []
    for level in levels:
        geopotential = np.asarray(fields["geopotential"].sel(
            level=level).values, dtype=np.float64)
        if units == "gpm":
            geopotential = geopotential * physics.G0
        values = level_fields(
            geopotential, fields["u"].sel(level=level).values,
            fields["v"].sel(level=level).values, latitude, longitude,
            min_speed,
        )
        valid = physics.stencil_valid(physics.level_valid(level, pressure))
        for name, field in values.items():
            stacks[name].append(common.cut_region(
                np.where(valid, field, np.nan), rows, cols,
            ).astype(np.float32))
        valid_stack.append(common.cut_region(valid, rows, cols))
    dims = ("time", "level", "latitude", "longitude")
    dataset = xr.Dataset(
        {name: (dims, np.stack(items, axis=1))
         for name, items in stacks.items()},
        coords={"time": fields["time"].values, "level": levels,
                "latitude": latitude[rows], "longitude": longitude[cols]},
    )
    dataset["valid"] = (dims, np.stack(valid_stack, axis=1))
    for name, (long_name, unit) in FIELD_ATTRS.items():
        dataset[name].attrs = {"long_name": long_name, "units": unit}
    dataset["valid"].attrs = {
        "long_name": "level and its stencil above the ground",
        "units": "1",
    }
    dataset.attrs = {"Omega": physics.OMEGA,
                     "earth_radius": physics.EARTH_RADIUS,
                     "g0": physics.G0, "min_speed": float(min_speed),
                     "region": [float(value) for value in region]}
    return dataset


def balance_statistics(
        values: dict[str, np.ndarray],
        weights: np.ndarray,
) -> dict[str, float]:
    r'''Weighted statistics of the geostrophic fields.

    Examples
    --------
    >>> ones = np.ones((1, 2))
    >>> values = {"U": 10 * ones, "V": 0 * ones, "U_g": 9 * ones,
    ...           "V_g": 0 * ones, "U_a": ones, "V_a": 0 * ones,
    ...           "speed_a": ones, "alpha": 0 * ones,
    ...           "R_force": 1e-4 * ones, "PGF": 9e-4 * ones}
    >>> stats = balance_statistics(values, np.ones((1, 1)))
    >>> stats["rmse_g"], round(stats["relative_g"], 6)
    (1.0, 0.1)
    >>> round(stats["force_relative"], 6)
    0.111111
    '''
    u_a = np.asarray(values["U_a"], dtype=np.float64)
    v_a = np.asarray(values["V_a"], dtype=np.float64)
    u = np.asarray(values["U"], dtype=np.float64)
    v = np.asarray(values["V"], dtype=np.float64)
    rmse_g = float(np.sqrt(common.weighted_mean(u_a ** 2 + v_a ** 2,
                                                weights)))
    speed_rms = float(np.sqrt(common.weighted_mean(u ** 2 + v ** 2,
                                                   weights)))
    quantiles = common.weighted_quantiles(values["speed_a"], weights,
                                          common.QUANTILES)
    force = common.weighted_mean(values["R_force"], weights)
    return {
        "corr_u": common.weighted_corr(u, values["U_g"], weights),
        "corr_v": common.weighted_corr(v, values["V_g"], weights),
        "bias_u": common.weighted_mean(u_a, weights),
        "bias_v": common.weighted_mean(v_a, weights),
        "rmse_u": common.weighted_rmse(u_a, weights),
        "rmse_v": common.weighted_rmse(v_a, weights),
        "rmse_g": rmse_g,
        "relative_g": common.ratio(rmse_g, speed_rms),
        "alpha_mean": common.weighted_mean(values["alpha"], weights),
        "alpha_median": float(common.weighted_quantiles(
            values["alpha"], weights, [0.5])[0]),
        **{name: float(value)
           for name, value in zip(QUANTILE_COLUMNS, quantiles)},
        "force_mean": force,
        "force_relative": common.ratio(
            force, common.weighted_mean(values["PGF"], weights)),
    }


def _level_arrays(dataset: xr.Dataset, level: float) -> dict:
    r'''The fields of one level as numpy arrays.'''
    part = dataset.sel(level=level)
    return {name: part[name].values for name in FIELD_ATTRS}


def metrics_table(dataset: xr.Dataset) -> pd.DataFrame:
    r'''One row of statistics per time and level.

    Examples
    --------
    >>> table = metrics_table(dataset)  # doctest: +SKIP
    '''
    weights = common.area_weights(dataset["latitude"].values)[:, None]
    times = pd.DatetimeIndex(dataset["time"].values)
    rows = []
    for level in dataset["level"].values:
        arrays = _level_arrays(dataset, level)
        valid = dataset["valid"].sel(level=level).values
        for index, time in enumerate(times):
            values = {name: array[index] for name, array in arrays.items()}
            rows.append({
                "time": time, "level_hpa": float(level),
                **balance_statistics(values, weights),
                **common.coverage_statistics(valid[index], weights),
            })
    return pd.DataFrame(rows)


def aggregate_metrics(
        dataset: xr.Dataset,
        per_time: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    r'''Daily and summary (period and seasons) statistics.

    Examples
    --------
    >>> daily, summary = aggregate_metrics(dataset,
    ...                                    table)  # doctest: +SKIP
    '''
    weights = common.area_weights(dataset["latitude"].values)[:, None]
    groups = common.time_groups(dataset["time"].values)
    tables = {}
    for kind, members in groups.items():
        rows = []
        for level in dataset["level"].values:
            arrays = _level_arrays(dataset, level)
            valid = dataset["valid"].sel(level=level).values
            series = per_time[np.isclose(per_time["level_hpa"],
                                         float(level))]
            for label, index in members.items():
                pooled = balance_statistics(
                    {name: array[index]
                     for name, array in arrays.items()}, weights,
                )
                for name in SERIES_COLUMNS[1:]:
                    pooled.pop(name)
                row = {"group": label, "level_hpa": float(level),
                       "n_times": int(index.size), **pooled,
                       **common.coverage_statistics(valid[index],
                                                    weights)}
                for name in SERIES_COLUMNS:
                    values = series[name].to_numpy(dtype=np.float64)[index]
                    mean, low, high = common.series_stats(values)
                    row.update({f"{name}_mean": mean, f"{name}_p5": low,
                                f"{name}_p95": high})
                rows.append(row)
        tables[kind] = pd.DataFrame(rows)
    return tables["daily"], tables["summary"]


def main(argv: list[str] | None = None) -> Path:
    r'''Load, compute, write the fields, metrics and parameters.

    Parameters
    ----------
    argv : list[str] or None
        Command line; None reads ``sys.argv``.

    Returns
    -------
    Path
        The output directory.

    Raises
    ------
    FileNotFoundError, KeyError, ValueError
        From the loaders and checks of ``common`` and ``physics``.

    Examples
    --------
    >>> main(["--input", "store.zarr", "--surface-pressure",
    ...       "sp.nc"])  # doctest: +SKIP
    '''
    args = build_parser().parse_args(argv)
    region = tuple(float(value) for value in args.region)
    names = {key: common.VARIABLE_NAMES[key]
             for key in ("geopotential", "u", "v")}
    levels = [float(level) for level in args.levels]
    fields = common.load_pressure_fields(args.input, names, levels,
                                         args.start, args.end)
    time_axis = common.check_time_axis(fields["time"].values)
    surface = common.load_surface_pressure(args.surface_pressure,
                                           fields["time"].values)
    common.check_same_grid(fields, surface)
    units = common.check_units(fields, surface)
    dataset = compute_geostrophic(fields, surface, region,
                                  units["geopotential"]["units"],
                                  args.min_speed)
    dataset.attrs.update({
        "source": str(args.input),
        "surface_pressure_source": str(args.surface_pressure),
        "period": f"{time_axis['start']} to {time_axis['end']}",
        "unit_basis": json.dumps(units),
    })
    output_dir = Path(args.output_dir)
    common.write_netcdf(dataset, output_dir / FIELD_FILE)
    per_time = metrics_table(dataset)
    per_time.to_csv(output_dir / METRICS_FILE, index=False)
    daily, summary = aggregate_metrics(dataset, per_time)
    daily.to_csv(output_dir / DAILY_FILE, index=False)
    summary.to_csv(output_dir / SUMMARY_FILE, index=False)
    common.write_json(output_dir / PARAMETERS_FILE, {
        "arguments": vars(args), "units": units, "time_axis": time_axis,
    })
    period = summary[summary["group"] == "all"]
    print(period[["level_hpa", "rmse_g", "relative_g_mean",
                  "corr_u_mean", "corr_v_mean",
                  "ageo_p95"]].to_string(index=False))
    if args.plot:
        from . import plot_era5_balance
        plot_era5_balance.draw_available(output_dir, dpi=args.dpi)
    print(f"Wrote {output_dir}")
    return output_dir


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the tests and doctests**

```bash
$PY -m pytest tests/test_physical_balance_scripts.py \
    --doctest-modules \
    evaluation/physical_balance/analyze_era5_geostrophic_balance.py \
    -q --no-cov -p no:cacheprovider
```

Expected: the hydrostatic and geostrophic tests pass.

- [ ] **Step 5: Commit**

```bash
git add tests/test_physical_balance_scripts.py
git commit -m "test: ERA5 geostrophic balance analysis"
```

---

### Task 7: Figures

**Files:**
- Create `evaluation/physical_balance/plot_era5_balance.py`.
- Modify `tests/test_physical_balance_scripts.py`: restore the `plot`
  import and append the classes below.

- [ ] **Step 1: Append the failing tests**

```python
class TestPlotFunctional:
    r'''Figures from the outputs of both analyses.'''

    def test_draw_available_writes_every_figure(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Figures 1-4 as PNG and PDF; one figure 3 per column.'''
        _serve(monkeypatch, _make_store(0.005), _make_surface())
        out = hydrostatic.main(_args(tmp_path))
        geostrophic.main(_args(tmp_path))

        written = plot.draw_available(out, dpi=30, with_850=True)

        names = sorted(path.name for path in written)
        assert names[:2] == ["fig1_hydrostatic_700-300.png",
                             "fig1_hydrostatic_850-500.png"]
        assert "fig2_geostrophic_wind_500.png" in names
        assert "fig3_geostrophic_residuals_mean.png" in names
        assert "fig4_balance_metrics.png" in names
        assert sum(name.startswith("fig3") for name in names) == 3
        for path in written:
            assert path.is_file()
            assert path.with_suffix(".pdf").is_file()


class TestPlotUnittest:
    r'''Columns and their fields.'''

    def test_columns_take_the_median_and_maximum_rmse(self) -> None:
        r'''Median and maximum RMSE times, a day, then the mean.'''
        times = pd.date_range("2020-01-01", periods=5, freq="6h")
        table = pd.DataFrame({"time": times, "layer": "850-500",
                              "tv_mode": "virtual",
                              "rmse": [1.0, 5.0, 3.0, 2.0, 4.0]})

        columns = plot.choose_columns(table, None, None, "2020-01-01")

        assert [kind for _, kind, _ in columns] == ["time", "time", "day",
                                                    "mean"]
        assert columns[0][2] == times[2]
        assert columns[1][2] == times[1]

    def test_select_column_time_day_and_mean(self) -> None:
        r'''One time, a daily mean and the period mean.'''
        times = pd.date_range("2020-01-01", periods=6, freq="6h")
        data = xr.DataArray(
            np.arange(6.0)[:, None, None] * np.ones((6, 2, 2)),
            dims=("time", "latitude", "longitude"),
            coords={"time": times, "latitude": [40.0, 50.0],
                    "longitude": [0.0, 5.625]},
        )

        one = plot.select_column(data, "time", times[1])
        day = plot.select_column(data, "day", pd.Timestamp("2020-01-02"))
        mean = plot.select_column(data, "mean", None)

        assert float(one[0, 0]) == 1.0
        assert float(day[0, 0]) == 4.5
        assert float(mean[0, 0]) == 2.5

    def test_main_without_outputs_raises(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''No balance output in the directory raises.'''
        with pytest.raises(FileNotFoundError, match="analyze_era5"):
            plot.main(["--output-dir", str(tmp_path)])
```

In `test_columns_take_the_median_and_maximum_rmse`, the sorted RMSEs
are [1, 2, 3, 4, 5]. The median position is (5 - 1) // 2 = 2, so the
median is RMSE 3, which is `times[2]`. The maximum is RMSE 5, which is
`times[1]`.

In `test_select_column_time_day_and_mean`, the day 2020-01-02 holds
indices 4 and 5, so its mean is 4.5. The period mean is 2.5.

- [ ] **Step 2: Run them to verify they fail**

```bash
$PY -m pytest tests/test_physical_balance_scripts.py -q --no-cov \
    -p no:cacheprovider
```

Expected: an ImportError on `plot_era5_balance`.

- [ ] **Step 3: Write `evaluation/physical_balance/plot_era5_balance.py`**

```python
#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Maps and time series of the ERA5 balance diagnostics.

Only what the two analyses wrote in ``--output-dir`` is read; nothing is
recomputed.  Figures, PNG at ``--dpi`` and PDF, in
``<output-dir>/figures/``:

* ``fig1_hydrostatic_<layer>``: rows H_Z, H_T (one scale) and E_H
  (symmetric about zero); virtual T_v unless ``--dry``;
* ``fig2_geostrophic_wind_500``: per column (row of the figure) the
  wind, the geostrophic wind (one arrow scale), the ageostrophic wind
  (its own scale) and |V_a|, Z500 contoured on each;
* ``fig3_geostrophic_residuals_<column>``: U_a, V_a, |V_a| and
  |R_force| at 500 and 300 hPa (850 hPa with ``--with-850``);
* ``fig4_balance_metrics``: hydrostatic RMSE and bias, RMSE_G, R_G,
  the correlations and the P95 of |V_a| against time; daily lines,
  6-hourly dots.

Columns: ``--times``, else the times of median and maximum 850-500 hPa
virtual RMSE; ``--day`` adds the mean of one day; the period mean comes
last.  Maps draw the raw grid cells (``pcolormesh``) without any
display interpolation, invalid cells grey, coastlines with cartopy.

Examples
--------
::

    python -m evaluation.physical_balance.plot_era5_balance \
        --output-dir evaluation/physical_balance/era5_reference
'''

# System modules
from __future__ import annotations

import argparse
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
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.ticker import MaxNLocator

try:
    import cartopy.crs as ccrs
except ImportError:  # pragma: no cover - cartopy is optional
    ccrs = None

# Internal modules
from . import analyze_era5_geostrophic_balance as geostrophic
from . import analyze_era5_hydrostatic_balance as hydrostatic
from . import common


__all__ = ["build_parser", "choose_columns", "draw_available",
           "load_outputs", "main", "plot_geostrophic_residuals",
           "plot_geostrophic_wind", "plot_hydrostatic", "plot_metrics",
           "select_column"]

FIGURE_DIR = "figures"
DEFAULT_DPI = 300
PRIMARY_LAYER = "850-500"
PRIMARY_LEVEL = 500.0
MEAN_LABEL = "Period mean"
PANEL_IN = (3.3, 2.9)
INVALID_COLOR = "0.8"
CONTOUR_COLOR = "0.25"
# A wind of the reference speed is drawn this long, in inches.
ARROW_IN = 0.35
LINE_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")
STYLE = {"font.family": "sans-serif", "font.size": 10.0,
         "axes.titlesize": 10.5, "axes.labelsize": 10.0,
         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
         "legend.fontsize": 8.0, "figure.titlesize": 12.0}


def build_parser() -> argparse.ArgumentParser:
    r'''Command-line controls.

    Returns
    -------
    argparse.ArgumentParser
        Output directory, columns, mode, 850 hPa and dpi options.

    Examples
    --------
    >>> args = build_parser().parse_args([])
    >>> args.times, args.dry, args.with_850, args.dpi
    (None, False, False, 300)
    '''
    parser = argparse.ArgumentParser(
        description="Figures of the ERA5 balance diagnostics.",
    )
    parser.add_argument("--output-dir", type=Path,
                        default=common.OUTPUT_DIR)
    parser.add_argument("--times", nargs="+", default=None,
                        help="6-hourly times of the columns.")
    parser.add_argument("--day", default=None,
                        help="Add the daily mean of this day.")
    parser.add_argument("--dry", action="store_true",
                        help="Draw the dry-air hydrostatic results.")
    parser.add_argument("--with-850", action="store_true",
                        help="Add 850 hPa to the residual figures.")
    parser.add_argument("--dpi", type=int, default=DEFAULT_DPI)
    return parser


def load_outputs(output_dir: Path) -> dict:
    r'''Fields and metrics of the analyses, None where absent.

    Examples
    --------
    >>> outputs = load_outputs(Path("out"))  # doctest: +SKIP
    '''
    directory = Path(output_dir)

    def _fields(name: str) -> xr.Dataset | None:
        path = directory / name
        if not path.is_file():
            return None
        with xr.open_dataset(path) as stored:
            return stored.load()

    def _table(name: str, dates: list[str]) -> pd.DataFrame | None:
        path = directory / name
        return pd.read_csv(path, parse_dates=dates) if path.is_file() \
            else None

    return {
        "hydro": _fields(hydrostatic.FIELD_FILE),
        "geo": _fields(geostrophic.FIELD_FILE),
        "hydro_metrics": _table(hydrostatic.METRICS_FILE, ["time"]),
        "hydro_daily": _table(hydrostatic.DAILY_FILE, []),
        "geo_metrics": _table(geostrophic.METRICS_FILE, ["time"]),
        "geo_daily": _table(geostrophic.DAILY_FILE, []),
    }


def _reference_series(
        hydro_metrics: pd.DataFrame | None,
        geo_metrics: pd.DataFrame | None,
) -> pd.Series | None:
    r'''RMSE per time of the primary hydrostatic (or 500 hPa) check.'''
    if hydro_metrics is not None and len(hydro_metrics):
        layers = hydro_metrics["layer"].astype(str)
        modes = hydro_metrics["tv_mode"].astype(str)
        layer = (PRIMARY_LAYER if (layers == PRIMARY_LAYER).any()
                 else layers.iloc[0])
        mode = "virtual" if (modes == "virtual").any() else modes.iloc[0]
        part = hydro_metrics[(layers == layer) & (modes == mode)]
        return pd.Series(part["rmse"].to_numpy(dtype=float),
                         index=pd.DatetimeIndex(part["time"]))
    if geo_metrics is not None and len(geo_metrics):
        levels = geo_metrics["level_hpa"].to_numpy(dtype=float)
        level = (PRIMARY_LEVEL if np.isclose(levels, PRIMARY_LEVEL).any()
                 else levels[0])
        part = geo_metrics[np.isclose(levels, level)]
        return pd.Series(part["rmse_g"].to_numpy(dtype=float),
                         index=pd.DatetimeIndex(part["time"]))
    return None


def choose_columns(
        hydro_metrics: pd.DataFrame | None,
        geo_metrics: pd.DataFrame | None,
        times: list[str] | None = None,
        day: str | None = None,
) -> list[tuple[str, str, object]]:
    r'''Columns of the maps: label, kind (time, day, mean) and value.

    Examples
    --------
    >>> choose_columns(None, None, ["2020-01-01 06:00"])[0][:2]
    ('2020-01-01 06 UTC', 'time')
    '''
    columns = []
    if times:
        for text in times:
            stamp = pd.Timestamp(text)
            columns.append((f"{stamp:%Y-%m-%d %H} UTC", "time", stamp))
    else:
        series = _reference_series(hydro_metrics, geo_metrics)
        if series is not None and series.notna().any():
            ordered = series.dropna().sort_values(kind="stable")
            median = ordered.index[(len(ordered) - 1) // 2]
            largest = ordered.index[-1]
            columns += [
                (f"Median RMSE, {median:%Y-%m-%d %H} UTC", "time", median),
                (f"Max RMSE, {largest:%Y-%m-%d %H} UTC", "time", largest),
            ]
    if day is not None:
        stamp = pd.Timestamp(day).normalize()
        columns.append((f"Daily mean {stamp:%Y-%m-%d}", "day", stamp))
    columns.append((MEAN_LABEL, "mean", None))
    return columns


def select_column(
        data: xr.DataArray,
        kind: str,
        value: object,
) -> xr.DataArray:
    r'''The field of one column: one time, a day's mean or the mean.

    Raises
    ------
    ValueError
        If the time or day is not in the outputs.

    Examples
    --------
    >>> field = select_column(data, "mean", None)  # doctest: +SKIP
    '''
    times = pd.DatetimeIndex(data["time"].values)
    if kind == "time":
        stamp = pd.Timestamp(value)
        if stamp not in times:
            raise ValueError(f"{stamp} is not a time of the outputs "
                             f"({times[0]} ... {times[-1]}).")
        return data.sel(time=stamp)
    subset = data
    if kind == "day":
        index = np.flatnonzero(times.normalize()
                               == pd.Timestamp(value).normalize())
        if not index.size:
            raise ValueError(f"No time on {pd.Timestamp(value):%Y-%m-%d}.")
        subset = data.isel(time=index)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return subset.mean("time", skipna=True)


def _column_tag(kind: str, value: object) -> str:
    r'''File-name tag of a column.

    Examples
    --------
    >>> _column_tag("time", pd.Timestamp("2020-01-01 06:00"))
    '2020010106'
    '''
    if kind == "time":
        return f"{pd.Timestamp(value):%Y%m%d%H}"
    if kind == "day":
        return f"day{pd.Timestamp(value):%Y%m%d}"
    return "mean"


def _display_longitude(longitude: np.ndarray) -> np.ndarray:
    r'''Longitudes in [-180, 180).

    Examples
    --------
    >>> _display_longitude(np.array([0.0, 354.375])).tolist()
    [0.0, -5.625]
    '''
    return np.mod(np.asarray(longitude, dtype=float) + 180.0, 360.0) \
        - 180.0


def _cell_edges(centres: np.ndarray) -> np.ndarray:
    r'''Edges of evenly spaced cells around their centres.

    Examples
    --------
    >>> _cell_edges(np.array([0.0, 5.625])).tolist()
    [-2.8125, 2.8125, 8.4375]
    '''
    values = np.asarray(centres, dtype=float)
    step = float(np.mean(np.diff(values))) if values.size > 1 else 5.625
    return np.concatenate([values - 0.5 * step,
                           [values[-1] + 0.5 * step]])


def _transform() -> dict:
    r'''Map transform keyword when cartopy is available.'''
    return {"transform": ccrs.PlateCarree()} if ccrs is not None else {}


def _new_axes(figure: plt.Figure, spec: object) -> plt.Axes:
    r'''A map axis: PlateCarree with cartopy, plain otherwise.'''
    if ccrs is not None:
        return figure.add_subplot(spec, projection=ccrs.PlateCarree())
    return figure.add_subplot(spec)


def _decorate(axis: plt.Axes, x: np.ndarray, y: np.ndarray) -> None:
    r'''Extent, coastlines and grid labels of a map.'''
    if ccrs is not None:
        axis.set_extent([x[0], x[-1], y[0], y[-1]],
                        crs=ccrs.PlateCarree())
        axis.coastlines(linewidth=0.6, color="0.2")
        grid = axis.gridlines(draw_labels=True, linewidth=0.3,
                              color="0.6")
        grid.top_labels = False
        grid.right_labels = False
    else:
        axis.set_xlim(x[0], x[-1])
        axis.set_ylim(y[0], y[-1])
        axis.set_xlabel("Longitude (°E)")
        axis.set_ylabel("Latitude (°N)")


def _draw_validity(axis: plt.Axes, field: xr.DataArray) -> None:
    r'''Grey invalid cells and the map decorations.'''
    x = _cell_edges(_display_longitude(field["longitude"].values))
    y = _cell_edges(field["latitude"].values)
    values = np.asarray(field.values, dtype=float)
    invalid = np.where(np.isfinite(values), np.nan, 1.0)
    axis.pcolormesh(x, y, np.ma.masked_invalid(invalid),
                    cmap=ListedColormap([INVALID_COLOR]), vmin=0.0,
                    vmax=2.0, shading="flat", **_transform())
    _decorate(axis, x, y)


def _draw_map(
        axis: plt.Axes,
        field: xr.DataArray,
        cmap: str,
        norm: Normalize,
) -> object:
    r'''A field on its raw cells over grey invalid cells.'''
    _draw_validity(axis, field)
    x = _cell_edges(_display_longitude(field["longitude"].values))
    y = _cell_edges(field["latitude"].values)
    return axis.pcolormesh(x, y, np.ma.masked_invalid(
        np.asarray(field.values, dtype=float)), cmap=cmap, norm=norm,
        shading="flat", **_transform())


def _draw_contours(axis: plt.Axes, height: xr.DataArray) -> None:
    r'''Z contours, labelled, where enough cells are finite.'''
    values = np.asarray(height.values, dtype=float)
    if np.isfinite(values).sum() < 4:
        return
    levels = MaxNLocator(8).tick_values(np.nanmin(values),
                                        np.nanmax(values))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        contours = axis.contour(
            _display_longitude(height["longitude"].values),
            height["latitude"].values, np.ma.masked_invalid(values),
            levels=levels, colors=CONTOUR_COLOR, linewidths=0.7,
            **_transform(),
        )
        axis.clabel(contours, fontsize=6, fmt="%.0f")


def _nice(value: float) -> float:
    r'''The next of 1, 2, 5 times a power of ten at or above ``value``.

    Examples
    --------
    >>> _nice(13.0), _nice(0.3)
    (20.0, 0.5)
    '''
    if not np.isfinite(value) or value <= 0.0:
        return 1.0
    power = 10.0 ** np.floor(np.log10(value))
    for factor in (1.0, 2.0, 5.0, 10.0):
        if factor * power >= value * (1.0 - 1e-12):
            return float(factor * power)
    return float(10.0 * power)


def _arrow_reference(speeds: list[xr.DataArray]) -> float:
    r'''A round speed near the 95th percentile of the speeds drawn.'''
    values = np.concatenate([np.ravel(np.asarray(item, dtype=float))
                             for item in speeds])
    values = values[np.isfinite(values)]
    return _nice(float(np.percentile(values, 95.0))) if values.size \
        else 1.0


def _draw_arrows(
        axis: plt.Axes,
        u: xr.DataArray,
        v: xr.DataArray,
        reference: float,
) -> object:
    r'''Wind arrows on the cell centres, ``reference`` ARROW_IN long.'''
    x, y = np.meshgrid(_display_longitude(u["longitude"].values),
                       u["latitude"].values)
    return axis.quiver(
        x, y, np.ma.masked_invalid(np.asarray(u.values, dtype=float)),
        np.ma.masked_invalid(np.asarray(v.values, dtype=float)),
        units="inches", scale=reference / ARROW_IN,
        scale_units="inches", width=0.012, color="0.1", **_transform(),
    )


def _finite(fields: list[xr.DataArray], absolute: bool = False) -> np.ndarray:
    r'''Finite values of several fields, flattened.'''
    values = np.concatenate([np.ravel(np.asarray(item.values, dtype=float))
                             for item in fields])
    values = values[np.isfinite(values)]
    return np.abs(values) if absolute else values


def _shared_norm(fields: list[xr.DataArray]) -> Normalize:
    r'''One scale from the 1st to the 99th percentile of the fields.'''
    values = _finite(fields)
    if not values.size:
        return Normalize(0.0, 1.0)
    low, high = np.percentile(values, [1.0, 99.0])
    return Normalize(low, high if high > low else low + 1.0)


def _symmetric_norm(fields: list[xr.DataArray]) -> Normalize:
    r'''A scale symmetric about zero, to the 99th percentile of |x|.'''
    values = _finite(fields, absolute=True)
    limit = float(np.percentile(values, 99.0)) if values.size else 1.0
    limit = limit if limit > 0.0 else 1.0
    return Normalize(-limit, limit)


def _magnitude_norm(fields: list[xr.DataArray]) -> Normalize:
    r'''A scale from zero to the 99th percentile of the fields.'''
    values = _finite(fields, absolute=True)
    limit = float(np.percentile(values, 99.0)) if values.size else 1.0
    return Normalize(0.0, limit if limit > 0.0 else 1.0)


def _save(figure: plt.Figure, path: Path, dpi: int) -> Path:
    r'''Save as PNG at ``dpi`` and as PDF, then close.'''
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi)
    figure.savefig(path.with_suffix(".pdf"))
    plt.close(figure)
    return path


def plot_hydrostatic(
        dataset: xr.Dataset,
        layer: str,
        tv_mode: str,
        columns: list[tuple[str, str, object]],
        path: Path,
        dpi: int = DEFAULT_DPI,
) -> Path:
    r'''Figure 1: H_Z, H_T and E_H of one layer, one column each.

    Examples
    --------
    >>> plot_hydrostatic(hydro, "850-500", "virtual", columns,
    ...                  Path("fig1.png"))  # doctest: +SKIP
    '''
    fields = {
        "H_Z": dataset["H_Z"].sel(layer=layer),
        "H_T": dataset["H_T"].sel(layer=layer, tv_mode=tv_mode),
        "E_H": dataset["E_H"].sel(layer=layer, tv_mode=tv_mode),
    }
    picks = {name: [select_column(field, kind, value)
                    for _, kind, value in columns]
             for name, field in fields.items()}
    thickness = _shared_norm(picks["H_Z"] + picks["H_T"])
    rows = (("H_Z", "viridis", thickness, "$H_Z$ (m)"),
            ("H_T", "viridis", thickness, "$H_T$ (m)"),
            ("E_H", "RdBu_r", _symmetric_norm(picks["E_H"]),
             "$E_H = H_Z - H_T$ (m)"))
    with plt.rc_context(STYLE):
        figure = plt.figure(
            figsize=(PANEL_IN[0] * len(columns) + 1.4,
                     PANEL_IN[1] * len(rows) + 0.4),
            layout="constrained",
        )
        grid = figure.add_gridspec(len(rows), len(columns))
        for row, (name, cmap, norm, label) in enumerate(rows):
            axes, mesh = [], None
            for column, (title, _, _) in enumerate(columns):
                axis = _new_axes(figure, grid[row, column])
                mesh = _draw_map(axis, picks[name][column], cmap, norm)
                if row == 0:
                    axis.set_title(title)
                axes.append(axis)
            figure.colorbar(mesh, ax=axes, shrink=0.85, label=label)
        figure.suptitle(f"Hydrostatic balance, {layer} hPa ({tv_mode} "
                        "$T_v$)", fontweight="bold")
        return _save(figure, path, dpi)


def plot_geostrophic_wind(
        dataset: xr.Dataset,
        columns: list[tuple[str, str, object]],
        path: Path,
        dpi: int = DEFAULT_DPI,
        level: float = PRIMARY_LEVEL,
) -> Path:
    r'''Figure 2: wind, geostrophic and ageostrophic wind, |V_a|.

    Examples
    --------
    >>> plot_geostrophic_wind(geo, columns,
    ...                       Path("fig2.png"))  # doctest: +SKIP
    '''
    data = dataset.sel(level=level)
    picks = {name: [select_column(data[name], kind, value)
                    for _, kind, value in columns]
             for name in ("Z", "U", "V", "U_g", "V_g", "U_a", "V_a",
                          "speed_a")}
    wind_reference = _arrow_reference(
        [np.hypot(u, v) for u, v in zip(picks["U"], picks["V"])]
        + [np.hypot(u, v) for u, v in zip(picks["U_g"], picks["V_g"])],
    )
    panels = (("Wind ($U$, $V$)", "U", "V", wind_reference),
              ("Geostrophic ($U_g$, $V_g$)", "U_g", "V_g",
               wind_reference),
              ("Ageostrophic ($U_a$, $V_a$)", "U_a", "V_a",
               _arrow_reference(picks["speed_a"])))
    speed_norm = _magnitude_norm(picks["speed_a"])
    with plt.rc_context(STYLE):
        figure = plt.figure(
            figsize=(PANEL_IN[0] * 4 + 1.4,
                     PANEL_IN[1] * len(columns) + 0.8),
            layout="constrained",
        )
        grid = figure.add_gridspec(len(columns), 4)
        speed_axes, mesh = [], None
        for row, (label, _, _) in enumerate(columns):
            for column, (title, u_name, v_name, reference) in enumerate(
                    panels):
                axis = _new_axes(figure, grid[row, column])
                _draw_validity(axis, picks["Z"][row])
                _draw_contours(axis, picks["Z"][row])
                arrows = _draw_arrows(axis, picks[u_name][row],
                                      picks[v_name][row], reference)
                axis.quiverkey(arrows, 0.82, -0.14, reference,
                               f"{reference:g} m s$^{{-1}}$",
                               labelpos="E", coordinates="axes")
                if row == 0:
                    axis.set_title(title)
                if column == 0:
                    axis.text(-0.3, 0.5, label, rotation=90,
                              transform=axis.transAxes, ha="center",
                              va="center", fontweight="bold")
            axis = _new_axes(figure, grid[row, 3])
            mesh = _draw_map(axis, picks["speed_a"][row], "YlOrRd",
                             speed_norm)
            _draw_contours(axis, picks["Z"][row])
            if row == 0:
                axis.set_title("$|V_a|$")
            speed_axes.append(axis)
        figure.colorbar(mesh, ax=speed_axes, shrink=0.85,
                        label="$|V_a|$ (m s$^{-1}$)")
        figure.suptitle(f"Geostrophic wind at {level:g} hPa, Z contoured "
                        "(m)", fontweight="bold")
        return _save(figure, path, dpi)


def plot_geostrophic_residuals(
        dataset: xr.Dataset,
        column: tuple[str, str, object],
        levels: list[float],
        path: Path,
        dpi: int = DEFAULT_DPI,
) -> Path:
    r'''Figure 3: U_a, V_a, |V_a| and |R_force|, one row per level.

    Examples
    --------
    >>> plot_geostrophic_residuals(geo, columns[-1], [500.0, 300.0],
    ...                            Path("fig3.png"))  # doctest: +SKIP
    '''
    label, kind, value = column
    names = ("U_a", "V_a", "speed_a", "R_force")
    picks = {(level, name): select_column(
        dataset[name].sel(level=level), kind, value)
        for level in levels for name in names}
    components = [picks[(level, name)] for level in levels
                  for name in ("U_a", "V_a")]
    norms = {"U_a": _symmetric_norm(components),
             "V_a": _symmetric_norm(components),
             "speed_a": _magnitude_norm([picks[(level, "speed_a")]
                                         for level in levels]),
             "R_force": _magnitude_norm([picks[(level, "R_force")]
                                         for level in levels])}
    styles = {"U_a": ("RdBu_r", "$U_a$ (m s$^{-1}$)", None),
              "V_a": ("RdBu_r", "$V_a$ (m s$^{-1}$)", None),
              "speed_a": ("YlOrRd", "$|V_a|$ (m s$^{-1}$)", None),
              "R_force": ("YlOrRd", "$|R_{force}|$ (m s$^{-2}$)",
                          "%.1e")}
    with plt.rc_context(STYLE):
        figure = plt.figure(
            figsize=(PANEL_IN[0] * 4 + 1.0,
                     PANEL_IN[1] * len(levels) + 1.2),
            layout="constrained",
        )
        grid = figure.add_gridspec(len(levels), 4)
        for position, name in enumerate(names):
            cmap, title, fmt = styles[name]
            axes, mesh = [], None
            for row, level in enumerate(levels):
                axis = _new_axes(figure, grid[row, position])
                mesh = _draw_map(axis, picks[(level, name)], cmap,
                                 norms[name])
                if position == 0:
                    axis.text(-0.3, 0.5, f"{level:g} hPa", rotation=90,
                              transform=axis.transAxes, ha="center",
                              va="center", fontweight="bold")
                axes.append(axis)
            figure.colorbar(mesh, ax=axes, location="bottom", shrink=0.9,
                            label=title, format=fmt)
        figure.suptitle(f"Geostrophic balance residuals, {label}",
                        fontweight="bold")
        return _save(figure, path, dpi)


def _line_specs(
        per_time: pd.DataFrame,
        daily: pd.DataFrame,
        source: str,
) -> list[tuple[str, str, str, pd.DataFrame, pd.DataFrame]]:
    r'''Label, colour, style and rows of every series of a source.'''
    specs = []
    if source == "hydro":
        layers = list(dict.fromkeys(per_time["layer"].astype(str)))
        for layer_index, layer in enumerate(layers):
            for mode in dict.fromkeys(per_time["tv_mode"].astype(str)):
                pick = ((per_time["layer"].astype(str) == layer)
                        & (per_time["tv_mode"].astype(str) == mode))
                days = ((daily["layer"].astype(str) == layer)
                        & (daily["tv_mode"].astype(str) == mode))
                specs.append((f"{layer} hPa, {mode}",
                              LINE_COLORS[layer_index % len(LINE_COLORS)],
                              "-" if mode == "virtual" else "--",
                              per_time[pick], daily[days]))
        return specs
    levels = list(dict.fromkeys(per_time["level_hpa"].astype(float)))
    for level_index, level in enumerate(levels):
        specs.append((f"{level:g} hPa",
                      LINE_COLORS[level_index % len(LINE_COLORS)], "-",
                      per_time[np.isclose(per_time["level_hpa"], level)],
                      daily[np.isclose(daily["level_hpa"], level)]))
    return specs


def plot_metrics(outputs: dict, path: Path, dpi: int = DEFAULT_DPI) -> Path:
    r'''Figure 4: balance metrics against time.

    Examples
    --------
    >>> plot_metrics(load_outputs(Path("out")),
    ...              Path("fig4.png"))  # doctest: +SKIP
    '''
    panels = (
        ("Hydrostatic RMSE (m)", "hydro", (("rmse", "rmse"),)),
        ("Hydrostatic bias (m)", "hydro", (("bias", "bias"),)),
        ("$RMSE_G$ (m s$^{-1}$)", "geo", (("rmse_g", "rmse_g"),)),
        ("Relative imbalance $R_G$", "geo",
         (("relative_g", "relative_g_mean"),)),
        ("Correlation $U$-$U_g$ (solid), $V$-$V_g$ (dashed)", "geo",
         (("corr_u", "corr_u_mean"), ("corr_v", "corr_v_mean"))),
        ("$|V_a|$ P95 (m s$^{-1}$)", "geo", (("ageo_p95", "ageo_p95"),)),
    )
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(3, 2, figsize=(12.0, 10.0),
                                    layout="constrained")
        for axis, (title, source, columns) in zip(axes.ravel(), panels):
            per_time = outputs[f"{source}_metrics"]
            daily = outputs[f"{source}_daily"]
            axis.set_title(title)
            if per_time is None or daily is None:
                axis.text(0.5, 0.5, "not computed", ha="center",
                          va="center", transform=axis.transAxes)
                continue
            for label, color, style, rows, days in _line_specs(
                    per_time, daily, source):
                for position, (column, daily_column) in enumerate(columns):
                    line = "--" if position else style
                    axis.scatter(rows["time"], rows[column], s=2,
                                 color=color, alpha=0.25, linewidths=0)
                    axis.plot(pd.to_datetime(days["group"]),
                              days[daily_column], color=color,
                              linestyle=line, linewidth=1.2,
                              label=label if position == 0 else None)
            axis.tick_params(axis="x", rotation=30)
            axis.legend(frameon=False)
        figure.suptitle("ERA5 balance metrics, 6-hourly (dots) and daily "
                        "(lines)", fontweight="bold")
        return _save(figure, path, dpi)


def draw_available(
        output_dir: Path,
        dpi: int = DEFAULT_DPI,
        times: list[str] | None = None,
        day: str | None = None,
        dry: bool = False,
        with_850: bool = False,
) -> list[Path]:
    r'''Every figure whose inputs exist in ``output_dir``.

    Parameters
    ----------
    output_dir : Path
        Directory of the analyses' outputs.
    dpi : int
        PNG resolution.
    times, day : list[str] or None, str or None
        Columns (``choose_columns``).
    dry : bool
        Draw the dry-air hydrostatic results.
    with_850 : bool
        Add 850 hPa to figure 3.

    Returns
    -------
    list[Path]
        The PNG files written.

    Raises
    ------
    FileNotFoundError
        If neither analysis has written its fields.
    ValueError
        If the dry results are asked but were not computed.

    Examples
    --------
    >>> draw_available(Path("out"), dpi=100)  # doctest: +SKIP
    '''
    directory = Path(output_dir)
    outputs = load_outputs(directory)
    if outputs["hydro"] is None and outputs["geo"] is None:
        raise FileNotFoundError(
            f"No balance output in {directory}: run "
            "analyze_era5_hydrostatic_balance or "
            "analyze_era5_geostrophic_balance first."
        )
    columns = choose_columns(outputs["hydro_metrics"],
                             outputs["geo_metrics"], times, day)
    figures = directory / FIGURE_DIR
    written = []
    hydro = outputs["hydro"]
    if hydro is not None:
        modes = [str(mode) for mode in hydro["tv_mode"].values]
        mode = "dry" if dry else ("virtual" if "virtual" in modes
                                  else modes[0])
        if mode not in modes:
            raise ValueError(f"tv_mode {mode!r} was not computed; the "
                             f"outputs hold {modes}.")
        for layer in hydro["layer"].values:
            written.append(plot_hydrostatic(
                hydro, str(layer), mode, columns,
                figures / f"fig1_hydrostatic_{layer}.png", dpi,
            ))
    geo = outputs["geo"]
    if geo is not None:
        levels = [float(level) for level in geo["level"].values]
        if any(np.isclose(level, PRIMARY_LEVEL) for level in levels):
            written.append(plot_geostrophic_wind(
                geo, columns, figures / "fig2_geostrophic_wind_500.png",
                dpi,
            ))
        shown = [level for level in levels
                 if with_850 or not np.isclose(level, 850.0)]
        for column in columns:
            tag = _column_tag(column[1], column[2])
            written.append(plot_geostrophic_residuals(
                geo, column, shown,
                figures / f"fig3_geostrophic_residuals_{tag}.png", dpi,
            ))
    if (outputs["hydro_metrics"] is not None
            and outputs["geo_metrics"] is not None):
        written.append(plot_metrics(
            outputs, figures / "fig4_balance_metrics.png", dpi,
        ))
    return written


def main(argv: list[str] | None = None) -> list[Path]:
    r'''Draw every available figure.

    Parameters
    ----------
    argv : list[str] or None
        Command line; None reads ``sys.argv``.

    Returns
    -------
    list[Path]
        The PNG files written.

    Examples
    --------
    >>> main(["--output-dir", "out"])  # doctest: +SKIP
    '''
    args = build_parser().parse_args(argv)
    written = draw_available(args.output_dir, args.dpi, args.times,
                             args.day, args.dry, args.with_850)
    for path in written:
        print(f"Wrote {path}")
    return written


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the tests and doctests**

```bash
$PY -m pytest tests/test_physical_balance_scripts.py \
    --doctest-modules evaluation/physical_balance/plot_era5_balance.py \
    -q --no-cov -p no:cacheprovider
```

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add tests/test_physical_balance_scripts.py
git commit -m "test: figures of the ERA5 balance check"
```

---

### Task 8: Validation report

**Files:**
- Create `evaluation/physical_balance/validate_era5_balance.py`.
- Modify `tests/test_physical_balance_scripts.py`: restore the
  `validate` import and append the classes below.

- [ ] **Step 1: Append the failing tests**

```python
class TestValidateFunctional:
    r'''The validation report on the synthetic outputs.'''

    def test_main_writes_every_section(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Twelve numbered sections; the identity and checks close.'''
        _serve(monkeypatch, _make_store(0.005), _make_surface())
        hydrostatic.main(_args(tmp_path))
        geostrophic.main(_args(tmp_path))

        report = validate.main(_args(tmp_path))

        text = report.read_text()
        for number in range(1, 13):
            assert f"## {number}. " in text
        identity = validate.identity_rows(_load(
            tmp_path / "out" / geostrophic.FIELD_FILE))
        assert max(row["max_abs_rx_minus_f_va"] for row in identity) < 1e-9
        checks = validate.synthetic_checks(LATITUDE, LONGITUDE)
        values = {row["check"]: row["value"] for row in checks}
        assert values["isothermal H_T - analytic (m)"] < 1e-9
        assert values["force identity max |R_x - f V_a| (m s-2)"] < 1e-15


class TestValidateErrors:
    r'''The validation needs the analyses' outputs.'''

    def test_missing_outputs_name_the_scripts(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Without the NetCDF outputs the report is not written.'''
        _serve(monkeypatch, _make_store(0.0), _make_surface())

        with pytest.raises(FileNotFoundError,
                           match="analyze_era5_hydrostatic_balance"):
            validate.main(_args(tmp_path))
```

- [ ] **Step 2: Run them to verify they fail**

```bash
$PY -m pytest tests/test_physical_balance_scripts.py -q --no-cov \
    -p no:cacheprovider
```

Expected: an ImportError on `validate_era5_balance`.

- [ ] **Step 3: Write `evaluation/physical_balance/validate_era5_balance.py`**

```python
#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Checks of the ERA5 balance outputs on the data, as a report.

Run after ``analyze_era5_hydrostatic_balance`` and
``analyze_era5_geostrophic_balance`` with the same ``--input``,
``--surface-pressure``, ``--start``, ``--end`` and ``--region``.  No
threshold is set: every check lists its numbers.  Large residuals are
first checked against coordinates, units, derivatives, levels and
interpolation, never read as ERA5 breaking physics.

Sections of ``era5_balance_validation.md`` in ``--output-dir``:

1. units found and their basis;
2. time axis and surface pressure;
3. levels of every layer and level;
4. valid area per layer and level;
5. plausible ranges of H_Z and of the inputs in the region;
6. the force identity R_x = f V_a, R_y = -f U_a;
7. horizontal grid sensitivity: U_g, V_g over 2 dx against 4 dx and
   the Richardson estimate |D_h - D_2h| / 3;
8. vertical sensitivity: 850-500 hPa H_T without 600 hPa;
9. virtual against dry temperature;
10. the largest |E_H| and |V_a| with their inputs;
11. synthetic checks of ``physics`` on the grid of the data;
12. the scientific summary, written after the run.

Examples
--------
::

    python -m evaluation.physical_balance.validate_era5_balance \
        --input <store>.zarr --surface-pressure <sp>.nc \
        --start 2020-01-01 --end 2021-12-31
'''

# System modules
from __future__ import annotations

import argparse
import json
from pathlib import Path

# External modules
import numpy as np
import pandas as pd
import xarray as xr

# Internal modules
from . import analyze_era5_geostrophic_balance as geostrophic
from . import analyze_era5_hydrostatic_balance as hydrostatic
from . import common
from . import physics


__all__ = ["build_parser", "coverage_rows", "horizontal_sensitivity",
           "humidity_rows", "identity_rows", "largest_residuals",
           "load_outputs", "main", "range_row", "synthetic_checks",
           "vertical_sensitivity"]

REPORT_FILE = "era5_balance_validation.md"
N_LARGEST = 10
VERTICAL_LEVELS = (850.0, 700.0, 600.0, 500.0)
DROPPED_LEVEL = 600.0
SYNTHETIC_SPEED = 10.0
SYNTHETIC_AMPLITUDE = 1.0e4
MAX_EXAMPLES = 10


def build_parser() -> argparse.ArgumentParser:
    r'''Command-line controls: the data options of ``common``.

    Returns
    -------
    argparse.ArgumentParser
        The parser.

    Examples
    --------
    >>> args = build_parser().parse_args(
    ...     ["--input", "store.zarr", "--surface-pressure", "sp.nc"])
    >>> args.region
    [0.0, 60.0, 35.0, 85.0]
    '''
    parser = argparse.ArgumentParser(
        description="Validation report of the ERA5 balance outputs.",
    )
    common.add_data_arguments(parser)
    return parser


def load_outputs(output_dir: Path) -> tuple[xr.Dataset, xr.Dataset]:
    r'''The fields of both analyses.

    Raises
    ------
    FileNotFoundError
        If an output is missing, naming the script that writes it.

    Examples
    --------
    >>> hydro, geo = load_outputs(Path("out"))  # doctest: +SKIP
    '''
    directory = Path(output_dir)
    paths = ((directory / hydrostatic.FIELD_FILE,
              "analyze_era5_hydrostatic_balance"),
             (directory / geostrophic.FIELD_FILE,
              "analyze_era5_geostrophic_balance"))
    missing = [f"{path} (run evaluation.physical_balance.{script} first)"
               for path, script in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing outputs:\n  "
                                + "\n  ".join(missing))
    loaded = []
    for path, _ in paths:
        with xr.open_dataset(path) as stored:
            loaded.append(stored.load())
    return loaded[0], loaded[1]


def _nanmax(values: np.ndarray) -> float:
    r'''Largest finite value, NaN without any.'''
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]
    return float(data.max()) if data.size else float("nan")


def _weights(data: xr.Dataset) -> np.ndarray:
    r'''Row weights of the region, broadcastable over (lat, lon).'''
    return common.area_weights(data["latitude"].values)[:, None]


def coverage_rows(valid: xr.DataArray, dim: str) -> list[dict]:
    r'''Valid area per entry of ``dim`` and the cells ever invalid.

    Examples
    --------
    >>> rows = coverage_rows(geo["valid"], "level")  # doctest: +SKIP
    '''
    weights = common.area_weights(valid["latitude"].values)[:, None]
    rows = []
    for key in valid[dim].values:
        flags = np.asarray(valid.sel({dim: key}).values, dtype=bool)
        fractions = [common.coverage_statistics(flags[index], weights)[
            "valid_area_fraction"] for index in range(flags.shape[0])]
        lat_index, lon_index = np.nonzero(~flags.all(axis=0))
        cells = [f"{valid['latitude'].values[i]:.2f}N "
                 f"{valid['longitude'].values[j]:.2f}E"
                 for i, j in zip(lat_index, lon_index)]
        rows.append({dim: str(key),
                     "mean_valid_fraction": float(np.mean(fractions)),
                     "min_valid_fraction": float(np.min(fractions)),
                     "cells_ever_invalid": len(cells),
                     "examples": ", ".join(cells[:MAX_EXAMPLES])})
    return rows


def range_row(name: str, values: np.ndarray, units: str) -> dict:
    r'''Minimum, P1, median, P99 and maximum of the finite values.

    Examples
    --------
    >>> range_row("x", np.arange(101.0), "m")["median"]
    50.0
    '''
    data = np.asarray(values, dtype=float).ravel()
    data = data[np.isfinite(data)]
    row = {"quantity": name, "units": units}
    keys = ("min", "p1", "median", "p99", "max")
    if not data.size:
        return {**row, **{key: float("nan") for key in keys}}
    stats = np.percentile(data, [0.0, 1.0, 50.0, 99.0, 100.0])
    return {**row, **{key: float(value)
                      for key, value in zip(keys, stats)}}


def identity_rows(geo: xr.Dataset) -> list[dict]:
    r'''Largest |R_x - f V_a| and |R_y + f U_a| per level.

    Examples
    --------
    >>> rows = identity_rows(geo)  # doctest: +SKIP
    '''
    f = physics.coriolis(geo["latitude"].values)[:, None]
    rows = []
    for level in geo["level"].values:
        part = geo.sel(level=level)
        rows.append({
            "level_hpa": float(level),
            "max_abs_rx_minus_f_va": _nanmax(np.abs(
                part["R_x"].values - f * part["V_a"].values)),
            "max_abs_ry_plus_f_ua": _nanmax(np.abs(
                part["R_y"].values + f * part["U_a"].values)),
            "max_r_force": _nanmax(part["R_force"].values),
        })
    return rows


def horizontal_sensitivity(
        fields: xr.Dataset,
        geo: xr.Dataset,
        region: tuple[float, float, float, float],
        units: str = "geopotential",
) -> list[dict]:
    r'''U_g and V_g over 2 dx against 4 dx at the valid region cells.

    For second-order differences D_h - D_2h is about -3 C h^2, so
    |D_h - D_2h| / 3 estimates the truncation error of the native
    geostrophic wind.

    Examples
    --------
    >>> rows = horizontal_sensitivity(fields, geo,
    ...                               (0, 60, 35, 85))  # doctest: +SKIP
    '''
    latitude = np.asarray(fields["latitude"].values, dtype=float)
    longitude = np.asarray(fields["longitude"].values, dtype=float)
    rows_index, cols = common.region_indices(latitude, longitude, region)
    weights = common.area_weights(latitude[rows_index])[:, None]
    result = []
    for level in geo["level"].values:
        phi = np.asarray(fields["geopotential"].sel(level=level).values,
                         dtype=float)
        if units == "gpm":
            phi = phi * physics.G0
        fine = physics.geostrophic_wind(phi, latitude, longitude, step=1)
        coarse = physics.geostrophic_wind(phi, latitude, longitude, step=2)
        valid = np.asarray(geo["valid"].sel(level=level).values,
                           dtype=bool)
        row = {"level_hpa": float(level)}
        for name, native, wide in (("U_g", fine[0], coarse[0]),
                                   ("V_g", fine[1], coarse[1])):
            native = np.where(valid, common.cut_region(native, rows_index,
                                                       cols), np.nan)
            difference = native - common.cut_region(wide, rows_index,
                                                    cols)
            row[f"rms_{name}"] = common.weighted_rmse(native, weights)
            row[f"rms_{name}_2dx_minus_4dx"] = common.weighted_rmse(
                difference, weights)
            row[f"richardson_{name}"] = common.weighted_mean(
                np.abs(difference) / 3.0, weights)
        result.append(row)
    return result


def vertical_sensitivity(
        fields: xr.Dataset,
        surface: xr.DataArray,
        region: tuple[float, float, float, float],
) -> dict | None:
    r'''850-500 hPa H_T with and without 600 hPa; None without levels.

    Examples
    --------
    >>> row = vertical_sensitivity(fields, surface,
    ...                            (0, 60, 35, 85))  # doctest: +SKIP
    '''
    levels = np.asarray(fields["level"].values, dtype=float)
    if not all(np.isclose(levels, level).any()
               for level in VERTICAL_LEVELS):
        return None
    humidity = (fields["specific_humidity"].values
                if "specific_humidity" in fields else None)
    virtual = physics.virtual_temperature(fields["temperature"].values,
                                          humidity)
    full = physics.thickness_from_temperature(virtual, levels, 850.0,
                                              500.0, axis=1)
    keep = ~np.isclose(levels, DROPPED_LEVEL)
    reduced = physics.thickness_from_temperature(
        virtual[:, keep], levels[keep], 850.0, 500.0, axis=1,
    )
    valid = physics.level_valid(850.0, surface.values)
    latitude = np.asarray(fields["latitude"].values, dtype=float)
    rows, cols = common.region_indices(
        latitude, np.asarray(fields["longitude"].values, dtype=float),
        region,
    )
    difference = common.cut_region(np.where(valid, full - reduced, np.nan),
                                   rows, cols)
    weights = common.area_weights(latitude[rows])[:, None]
    return {"mode": "virtual" if humidity is not None else "dry",
            "mean_m": common.weighted_mean(difference, weights),
            "rms_m": common.weighted_rmse(difference, weights),
            "max_abs_m": _nanmax(np.abs(difference))}


def humidity_rows(hydro: xr.Dataset) -> list[dict]:
    r'''H_T(virtual) - H_T(dry) per layer; empty without both modes.

    Examples
    --------
    >>> rows = humidity_rows(hydro)  # doctest: +SKIP
    '''
    modes = {str(mode) for mode in hydro["tv_mode"].values}
    if not {"virtual", "dry"} <= modes:
        return []
    weights = _weights(hydro)
    rows = []
    for layer in hydro["layer"].values:
        part = hydro["H_T"].sel(layer=layer)
        difference = (part.sel(tv_mode="virtual").values
                      - part.sel(tv_mode="dry").values)
        rows.append({"layer": str(layer),
                     "mean_m": common.weighted_mean(difference, weights),
                     "rms_m": common.weighted_rmse(difference, weights),
                     "max_abs_m": _nanmax(np.abs(difference))})
    return rows


def _largest(values: np.ndarray, count: int) -> list[tuple[int, ...]]:
    r'''Indices of the ``count`` largest finite values, largest first.'''
    data = np.asarray(values, dtype=float)
    flat = np.where(np.isfinite(data), data, -np.inf).ravel()
    count = min(int(count), int(np.isfinite(data).sum()))
    if count <= 0:
        return []
    top = np.argpartition(flat, -count)[-count:]
    top = top[np.argsort(-flat[top], kind="stable")]
    return [np.unravel_index(int(index), data.shape) for index in top]


def largest_residuals(
        hydro: xr.Dataset,
        geo: xr.Dataset,
        count: int = N_LARGEST,
) -> tuple[list[dict], list[dict]]:
    r'''The largest |E_H| (virtual if computed) and |V_a| with inputs.

    Examples
    --------
    >>> hydro_rows, geo_rows = largest_residuals(hydro,
    ...                                          geo)  # doctest: +SKIP
    '''
    modes = [str(mode) for mode in hydro["tv_mode"].values]
    mode = "virtual" if "virtual" in modes else modes[0]
    hydro_rows = []
    for layer in hydro["layer"].values:
        errors = hydro["E_H"].sel(layer=layer, tv_mode=mode).values
        h_z = hydro["H_Z"].sel(layer=layer).values
        h_t = hydro["H_T"].sel(layer=layer, tv_mode=mode).values
        for t, i, j in _largest(np.abs(errors), count):
            hydro_rows.append({
                "layer": str(layer), "tv_mode": mode,
                "time": str(pd.Timestamp(hydro["time"].values[t])),
                "latitude": float(hydro["latitude"].values[i]),
                "longitude": float(hydro["longitude"].values[j]),
                "E_H": float(errors[t, i, j]), "H_Z": float(h_z[t, i, j]),
                "H_T": float(h_t[t, i, j]),
            })
    geo_rows = []
    for level in geo["level"].values:
        part = geo.sel(level=level)
        for t, i, j in _largest(part["speed_a"].values, count):
            geo_rows.append({
                "level_hpa": float(level),
                "time": str(pd.Timestamp(geo["time"].values[t])),
                "latitude": float(geo["latitude"].values[i]),
                "longitude": float(geo["longitude"].values[j]),
                **{name: float(part[name].values[t, i, j])
                   for name in ("speed_a", "U", "V", "U_g", "V_g")},
            })
    return hydro_rows, geo_rows


def synthetic_checks(
        latitude: np.ndarray,
        longitude: np.ndarray,
) -> list[dict]:
    r'''Analytic cases of ``physics`` on the grid of the data.

    Examples
    --------
    >>> lat = -87.1875 + 5.625 * np.arange(32)
    >>> rows = synthetic_checks(lat, 5.625 * np.arange(64))
    >>> rows[0]["check"]
    'isothermal H_T - analytic (m)'
    '''
    lat = np.asarray(latitude, dtype=float)
    lon = np.asarray(longitude, dtype=float)
    rows = []
    pressure = np.asarray(VERTICAL_LEVELS)
    phi = -physics.R_DRY * 250.0 * np.log(pressure / 1000.0)
    exact = physics.R_DRY / physics.G0 * 250.0 * np.log(850.0 / 500.0)
    h_t = float(physics.thickness_from_temperature(
        np.full(pressure.size, 250.0), pressure, 850.0, 500.0))
    h_z = float(physics.thickness_from_geopotential(phi[-1], phi[0]))
    rows.append({"check": "isothermal H_T - analytic (m)",
                 "value": abs(h_t - exact), "expected": "0 (rounding)"})
    rows.append({"check": "isothermal H_Z - H_T (m)",
                 "value": abs(h_z - h_t), "expected": "0 (rounding)"})
    h_lat = np.deg2rad(float(np.mean(np.diff(lat))))
    h_lon = np.deg2rad(float(lon[1] - lon[0]))
    profile = (2.0 * physics.OMEGA * physics.EARTH_RADIUS * SYNTHETIC_SPEED
               * np.cos(np.deg2rad(lat)))
    u_g, v_g = physics.geostrophic_wind(
        np.repeat(profile[:, None], lon.size, axis=1), lat, lon,
    )
    rows.append({"check": "uniform westerly max |U_g / U0 - 1|",
                 "value": _nanmax(np.abs(u_g / SYNTHETIC_SPEED - 1.0)),
                 "expected": f"{h_lat ** 2 / 6.0:.4g} (h^2 / 6)"})
    rows.append({"check": "uniform westerly max |V_g| (m s-1)",
                 "value": _nanmax(np.abs(v_g)), "expected": "0"})
    lam = np.deg2rad(lon)
    field = SYNTHETIC_AMPLITUDE * np.tile(np.sin(lam), (lat.size, 1))
    _, v_wave = physics.geostrophic_wind(field, lat, lon)
    f = physics.coriolis(lat)[:, None]
    analytic = (SYNTHETIC_AMPLITUDE * np.cos(lam)[None, :]
                / (f * physics.EARTH_RADIUS
                   * np.cos(np.deg2rad(lat))[:, None]))
    rows.append({"check": "longitude wave max |V_g - analytic| / max|V_g|",
                 "value": _nanmax(np.abs(v_wave - analytic))
                 / _nanmax(np.abs(analytic)),
                 "expected": f"{h_lon ** 2 / 6.0:.4g} (h^2 / 6)"})
    rng = np.random.default_rng(seed=19921225)
    u = np.nan_to_num(u_g) + rng.normal(size=u_g.shape)
    v = rng.normal(size=u_g.shape)
    r_x, _, _ = physics.force_residual(field, u, v, lat, lon)
    _, v_field = physics.geostrophic_wind(field, lat, lon)
    rows.append({"check": "force identity max |R_x - f V_a| (m s-2)",
                 "value": _nanmax(np.abs(r_x - f * (v - v_field))),
                 "expected": "0 (rounding)"})
    _, d_lambda = physics.spherical_gradients(field, lat, lon)
    rows.append({"check": "periodic d/dlambda at 0 E - A sinc(h)",
                 "value": abs(float(d_lambda[lat.size // 2, 0])
                              - SYNTHETIC_AMPLITUDE * np.sin(h_lon)
                              / h_lon),
                 "expected": "0 (rounding)"})
    return rows


def _section(number: int, title: str, body: list[str]) -> list[str]:
    r'''Lines of one numbered section.'''
    return [f"## {number}. {title}", "", *body, ""]


def main(argv: list[str] | None = None) -> Path:
    r'''Check the outputs on the data and write the report.

    Parameters
    ----------
    argv : list[str] or None
        Command line; None reads ``sys.argv``.

    Returns
    -------
    Path
        The report.

    Raises
    ------
    FileNotFoundError
        If an analysis output is missing.
    ValueError
        If the outputs cover another period than the input read.

    Examples
    --------
    >>> main(["--input", "store.zarr", "--surface-pressure",
    ...       "sp.nc"])  # doctest: +SKIP
    '''
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    hydro, geo = load_outputs(output_dir)
    region = tuple(float(value) for value in args.region)
    levels = sorted({float(level) for level in geo["level"].values}
                    | set(VERTICAL_LEVELS))
    fields = common.load_pressure_fields(
        args.input, common.VARIABLE_NAMES, levels, args.start, args.end,
        optional=("specific_humidity",),
    )
    times = pd.DatetimeIndex(fields["time"].values).as_unit("ns")
    for name, data in (("hydrostatic", hydro), ("geostrophic", geo)):
        stored = pd.DatetimeIndex(data["time"].values).as_unit("ns")
        if not times.equals(stored):
            raise ValueError(
                f"The {name} outputs cover other times than "
                f"{args.start} ... {args.end}; validate the period the "
                "analyses ran on."
            )
    time_axis = common.check_time_axis(times)
    surface = common.load_surface_pressure(args.surface_pressure, times)
    common.check_same_grid(fields, surface)
    units = common.check_units(fields, surface)
    geo_units = units["geopotential"]["units"]
    hydro_rows, geo_rows = largest_residuals(hydro, geo)
    vertical = vertical_sensitivity(fields, surface, region)
    weights_hydro = _weights(hydro)
    ranges = [range_row(f"H_Z {layer}",
                        hydro["H_Z"].sel(layer=layer).values, "m")
              for layer in hydro["layer"].values]
    lat = np.asarray(fields["latitude"].values, dtype=float)
    rows, cols = common.region_indices(
        lat, np.asarray(fields["longitude"].values, dtype=float), region,
    )
    phi_500 = common.cut_region(
        fields["geopotential"].sel(level=500.0).values, rows, cols)
    ranges.append(range_row(
        "Z500", phi_500 / physics.G0 if geo_units == "geopotential"
        else phi_500, "m"))
    for key, unit in (("temperature", "K"), ("specific_humidity",
                                             "kg kg-1"),
                      ("u", "m s-1"), ("v", "m s-1")):
        if key in fields:
            ranges.append(range_row(
                key, common.cut_region(fields[key].values, rows, cols),
                unit))
    dry_flag = int(hydro.attrs.get("dry_air_approximation", 0))
    lines = [
        "# ERA5 hydrostatic and geostrophic balance: validation",
        "",
        f"Input: `{args.input}`; surface pressure: "
        f"`{args.surface_pressure}`; region {list(region)}; outputs "
        f"`{output_dir}`.  No pass threshold is set.",
        "",
    ]
    lines += _section(1, "Units", [common.markdown_table(
        [{"variable": key, **value} for key, value in units.items()],
        ["variable", "units", "basis"])])
    lines += _section(2, "Time axis and surface pressure", [
        f"Period {time_axis['start']} to {time_axis['end']}, "
        f"{time_axis['count']} times; {len(time_axis['gaps'])} gap(s): "
        f"{json.dumps(time_axis['gaps'][:MAX_EXAMPLES])}.",
        f"Surface pressure matched every one of the {times.size} times "
        "exactly (no interpolation).",
    ])
    lines += _section(3, "Levels", [
        f"Layers and their trapezoid nodes (hPa): "
        f"{hydro.attrs.get('layer_levels_hpa', '')}.",
        f"Geostrophic levels (hPa): "
        f"{[float(level) for level in geo['level'].values]}.",
        f"Dry-air approximation only: {bool(dry_flag)}.",
    ])
    lines += _section(4, "Valid area", [
        common.markdown_table(coverage_rows(hydro["valid"], "layer"),
                              ["layer", "mean_valid_fraction",
                               "min_valid_fraction", "cells_ever_invalid",
                               "examples"]),
        "",
        common.markdown_table(coverage_rows(geo["valid"], "level"),
                              ["level", "mean_valid_fraction",
                               "min_valid_fraction", "cells_ever_invalid",
                               "examples"]),
    ])
    lines += _section(5, "Plausible ranges in the region", [
        common.markdown_table(ranges, ["quantity", "units", "min", "p1",
                                       "median", "p99", "max"]),
        "",
        "850-500 hPa thickness is expected near 3.5-4.2 km.",
    ])
    lines += _section(6, "Force identity", [common.markdown_table(
        identity_rows(geo), ["level_hpa", "max_abs_rx_minus_f_va",
                             "max_abs_ry_plus_f_ua", "max_r_force"])])
    lines += _section(7, "Horizontal grid sensitivity", [
        common.markdown_table(
            horizontal_sensitivity(fields, geo, region, geo_units),
            ["level_hpa", "rms_U_g", "rms_U_g_2dx_minus_4dx",
             "richardson_U_g", "rms_V_g", "rms_V_g_2dx_minus_4dx",
             "richardson_V_g"]),
        "",
        "Richardson: |D_h - D_2h| / 3 estimates the truncation error of "
        "the native (11.25 deg span) geostrophic wind.",
    ])
    lines += _section(8, "Vertical sensitivity", [
        "No 850, 700, 600 and 500 hPa levels to test." if vertical is None
        else common.markdown_table([vertical], ["mode", "mean_m", "rms_m",
                                                "max_abs_m"]),
        "",
        "H_T(850-500 with 600 hPa) - H_T(without 600 hPa).",
    ])
    humidity = humidity_rows(hydro)
    lines += _section(9, "Virtual against dry temperature", [
        common.markdown_table(humidity, ["layer", "mean_m", "rms_m",
                                         "max_abs_m"])
        if humidity else "Only one temperature mode was computed.",
    ])
    lines += _section(10, "Largest residuals", [
        common.markdown_table(hydro_rows, ["layer", "tv_mode", "time",
                                           "latitude", "longitude", "E_H",
                                           "H_Z", "H_T"]),
        "",
        common.markdown_table(geo_rows, ["level_hpa", "time", "latitude",
                                         "longitude", "speed_a", "U", "V",
                                         "U_g", "V_g"]),
    ])
    lines += _section(11, "Synthetic checks on the data grid", [
        common.markdown_table(synthetic_checks(
            fields["latitude"].values, fields["longitude"].values),
            ["check", "value", "expected"]),
    ])
    lines += _section(12, "Scientific summary", [
        "Written after the run, from the numbers above.",
    ])
    path = output_dir / REPORT_FILE
    path.write_text("\n".join(lines))
    print(f"Wrote {path} (hydrostatic weights over "
          f"{weights_hydro.size} rows)")
    return path


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the tests and doctests**

```bash
$PY -m pytest tests/test_physical_balance_scripts.py \
    --doctest-modules evaluation/physical_balance/validate_era5_balance.py \
    -q --no-cov -p no:cacheprovider
```

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add tests/test_physical_balance_scripts.py
git commit -m "test: validation report of the ERA5 balance check"
```

---

### Task 9: Full verification and the real run

- [ ] **Step 1: Run every test and doctest of the package**

```bash
$PY -m pytest tests/test_physical_balance_physics.py \
    tests/test_physical_balance_common.py \
    tests/test_physical_balance_scripts.py \
    --doctest-modules evaluation/physical_balance \
    -q --no-cov -p no:cacheprovider
```

Expected: all pass.

- [ ] **Step 2: Check the line lengths of the new files**

```bash
awk 'length > 79 {print FILENAME": "FNR": "length}' \
    evaluation/physical_balance/*.py tests/test_physical_balance_*.py
```

Expected: no output.

- [ ] **Step 3: Run on ERA5 2020-2021**

```bash
D=/net/libre/camelot/chaopeng.ji/data/more_level_val_data
ARGS="--input $D/wb2_test_same_arch_64_32.zarr \
      --surface-pressure $D/era5_surface_pressure_5p625.nc \
      --start 2020-01-01 --end 2021-12-31"
$PY -m evaluation.physical_balance.analyze_era5_hydrostatic_balance $ARGS
$PY -m evaluation.physical_balance.analyze_era5_geostrophic_balance $ARGS
$PY -m evaluation.physical_balance.validate_era5_balance $ARGS
$PY -m evaluation.physical_balance.plot_era5_balance
```

Expected: the outputs of the spec appear in
`evaluation/physical_balance/era5_reference/`.

- [ ] **Step 4: Write the scientific summary**

Write it in English, into section 12 of `era5_balance_validation.md`,
from the numbers of the report and the summary CSVs. It answers spec
questions 1-4 and 6. Question 5 is not asked (the region is 0-60 E
only).

- [ ] **Step 5: Commit the plan state**

```bash
git add docs/superpowers/plans/2026-11-23-era5-physical-balance.md
git commit -m "docs: plan ERA5 hydrostatic and geostrophic balance"
```
