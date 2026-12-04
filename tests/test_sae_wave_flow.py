# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/wave_flow/.

Covers the box, band and face tools of ``common``; the level choice and
multi-level field extraction of ``export_multilevel``; the state
validation, per-state loop and (when ``falwa`` is installed) a zonally
symmetric state of ``compute_lwa``; the interval budget, its exact
cumulative closure, injection metrics, window attribution, Hovmoller
figures (fields, F1/F2/F3 differences) and colour scales of
``analyze_lwa_budget``; alpha, its bootstrap, the flux-capacity fit and
the off-manifold residual of ``analyze_flux_capacity``; and the PV
gradient, lead-day sampling, persistence and paired case summary of
``analyze_pvy_persistence``.
'''

# System modules
from pathlib import Path

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.colors import BoundaryNorm, to_hex

# Internal modules
from evaluation.sae.wave_flow import analyze_flux_capacity as capacity
from evaluation.sae.wave_flow import analyze_lwa_budget as budget
from evaluation.sae.wave_flow import analyze_pvy_persistence as pvy
from evaluation.sae.wave_flow import common
from evaluation.sae.wave_flow import compute_lwa
from evaluation.sae.wave_flow import export_multilevel


SEED = 19921225
LATITUDE = np.array([30.0, 45.0, 60.0, 75.0])
LONGITUDE = np.arange(8) * 45.0
STEERED = ["swap,gamma=0.01", "swap,gamma=0.1"]
SOURCES = [common.ANALYSIS, common.ORIGINAL, *STEERED]
INIT = pd.Timestamp("2020-08-18")


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_field(values: np.ndarray) -> xr.DataArray:
    r'''A (latitude, longitude) field on the test grid.'''
    return xr.DataArray(
        np.asarray(values, dtype=float), dims=("latitude", "longitude"),
        coords={"latitude": LATITUDE, "longitude": LONGITUDE},
    )


def _make_lwa(n_times: int = 5) -> xr.Dataset:
    r'''Synthetic compute_lwa output with known budget terms.

    <A> grows linearly in time at a rate set by the source; the three
    terms are constant, so the residual is the rate minus their sum.
    The parts F1, F2 and F3 are constant (1, 2, 3) and do not add up to
    ``zonal_flux``: only their steered-minus-original differences are
    drawn.
    '''
    rng = np.random.default_rng(SEED)
    shape = (1, len(SOURCES), n_times, LATITUDE.size, LONGITUDE.size)
    hours = np.arange(n_times) * common.STEP_HOURS
    rate = np.array([0.0, 1.0, 2.0, 4.0])[None, :, None, None, None]
    days = (hours / 24.0)[None, None, :, None, None]
    base = rng.uniform(10.0, 20.0, size=(1, 1, 1) + shape[3:])
    data = {
        "lwa": base + rate * days + 0.0 * np.zeros(shape),
        "u_baro": np.full(shape, 15.0),
        "zonal_flux": np.broadcast_to(
            LONGITUDE[None, None, None, None, :], shape).copy(),
        "zonal_flux_f1": np.full(shape, 1.0),
        "zonal_flux_f2": np.full(shape, 2.0),
        "zonal_flux_f3": np.full(shape, 3.0),
        "zonal_flux_convergence": np.full(shape, 0.5),
        "eddy_momentum_term": np.full(shape, 0.25),
        "heat_flux_term": np.full(shape, 0.125),
    }
    dims = ("init", "source", "time", "latitude", "longitude")
    return xr.Dataset(
        {name: (dims, values.astype(np.float64))
         for name, values in data.items()},
        coords={"init": [INIT], "source": SOURCES,
                "time": pd.to_timedelta(hours, unit="h"),
                "lead_hours": ("time", hours),
                "latitude": LATITUDE, "longitude": LONGITUDE},
    )


def _make_diagnostics() -> pd.DataFrame:
    r'''lead_diagnostics rows: steered sources block on more days.'''
    rows = []
    blocked = {common.ANALYSIS: [1, 2], common.ORIGINAL: [1],
               STEERED[0]: [1, 2], STEERED[1]: [1, 2, 3]}
    for source in SOURCES:
        for lead in range(8):
            rows.append({
                "init_date": INIT, "source": source, "lead_days": lead,
                "finite": True,
                "european_blocking_day": lead in blocked[source],
                "max_contiguous_blocked_cells": 3 if lead in
                blocked[source] else 0,
                "blocking_intensity_gpm": 100.0,
            })
    return pd.DataFrame(rows)


def _make_case() -> xr.Dataset:
    r'''One export case: two states, u marks source and step.'''
    pressure = np.array([50.0, 500.0, 1000.0])
    shape = (1, 2, 2, pressure.size, LATITUDE.size, LONGITUDE.size)
    u = np.zeros(shape)
    for k in range(2):
        u[0, :, k] = k + 1.0
    dims = ("init", "source", "time", "pressure", "latitude", "longitude")
    lead = pd.to_timedelta([0, 6], unit="h")
    return xr.Dataset(
        {"u": (dims, u), "v": (dims, np.zeros(shape)),
         "temperature": (dims, np.full(shape, 250.0))},
        coords={"init": [INIT], "source": SOURCES[:2], "time": lead,
                "lead_hours": ("time", [0, 6]),
                "valid_time": (("init", "time"),
                               (INIT + lead).values[None, :]),
                "pressure": pressure, "latitude": LATITUDE,
                "longitude": LONGITUDE},
    )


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


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestWaveFlowFunctional:
    r'''End-to-end tests of the analysis chains on synthetic data.'''

    def test_budget_chain_closes_exactly(self) -> None:
        r'''Box cumulative contributions sum to Delta<A> at every end.'''
        lwa = _make_lwa()
        box = (0.0, 90.0, 40.0, 70.0)

        data = budget.interval_budget(lwa)
        delta = budget.paired_differences(
            data[list(budget.BUDGET_VARS)], STEERED)
        state = budget.paired_differences(lwa[["lwa"]], STEERED)
        series = xr.Dataset({
            name: common.box_mean(delta[name], box).reset_coords(drop=True)
            for name in budget.BUDGET_VARS})
        cumulative = budget.cumulative_budget(
            series, common.box_mean(state["lwa"], box))

        np.testing.assert_allclose(cumulative["closure_error"].values, 0.0,
                                   atol=1e-10)
        np.testing.assert_allclose(
            cumulative["delta_lwa_end"].sel(source=STEERED[1]).values[0],
            [0.75, 1.5, 2.25, 3.0])

    def test_window_summary_attributes_residual(self) -> None:
        r'''Equal conservative terms put the steered change into IV.'''
        lwa = _make_lwa()
        box = (0.0, 90.0, 40.0, 70.0)
        data = budget.interval_budget(lwa)
        delta = budget.paired_differences(
            data[list(budget.BUDGET_VARS)], STEERED)
        state = budget.paired_differences(lwa[["lwa", "zonal_flux"]],
                                          STEERED)
        series = xr.Dataset({
            name: common.box_mean(delta[name], box).reset_coords(drop=True)
            for name in budget.BUDGET_VARS})
        cumulative = budget.cumulative_budget(
            series, common.box_mean(state["lwa"], box)).assign_coords(
            lead_end_hours=data["lead_end_hours"])
        flux_in, flux_out, _ = common.face_fluxes(state["zonal_flux"], box)
        faces = xr.Dataset({"delta_flux_in": flux_in.reset_coords(
            drop=True), "delta_flux_out": flux_out.reset_coords(drop=True)})
        injection = budget.injection_metrics(delta["residual"],
                                             (0.0, 60.0, 35.0, 85.0))
        floor = common.box_mean(
            data["residual"].sel(source=SOURCES[:2]), box).reset_coords(
            drop=True)
        gammas = {STEERED[0]: 0.01, STEERED[1]: 0.1}

        table = budget.window_summary(cumulative, series, faces, injection,
                                      floor, _make_diagnostics(), gammas,
                                      "non_blocking")

        row = table[table["source"] == STEERED[1]].iloc[0]
        assert row["direction"] == "intended"
        assert row["share_IV"] == pytest.approx(1.0)
        assert row["share_I"] == pytest.approx(0.0, abs=1e-12)
        assert row["tm_days_original"] == 1
        assert row["tm_days_steered"] == 3
        assert row["delta_flux_net"] == pytest.approx(0.0, abs=1e-12)

    def test_plot_cumulative_draws_era5_and_original_budgets(
            self,
            tmp_path: Path,
    ) -> None:
        r'''ERA5 and the original get their own budgets before the gammas.'''
        lwa = _make_lwa()
        box = (0.0, 90.0, 40.0, 70.0)
        data = budget.interval_budget(lwa)
        lead_coords = {name: data[name] for name in (
            "lead_start_hours", "lead_end_hours", "lead_mid_hours")}
        terms = data[list(budget.BUDGET_VARS)]
        _, cumulative = budget._box_cumulative(
            budget.paired_differences(terms, STEERED),
            budget.paired_differences(lwa[["lwa"]], STEERED)["lwa"], box,
            lead_coords)
        references = list(budget.REFERENCE_SOURCES)
        _, reference = budget._box_cumulative(
            terms.sel(source=references), lwa["lwa"].sel(source=references),
            box, lead_coords)
        texts = {source: f"note {source}" for source in SOURCES}
        path = tmp_path / "cumulative_budget.png"

        figure = budget._plot_cumulative(
            cumulative.sel(init=INIT), reference.sel(init=INIT),
            {STEERED[0]: 0.01, STEERED[1]: 0.1}, texts, "t", path, 40)

        assert path.is_file()
        assert [axis.get_title() for axis in figure.axes] == [
            "ERA5", "Original", "gamma = 0.01, steered - original",
            "gamma = 0.1, steered - original"]
        assert figure.axes[0].texts[0].get_text() == (
            f"note {common.ANALYSIS}")
        # Lines: the zero line, the box <A> change, then I ... IV.
        steps = np.arange(1, 5)
        # <A> grows at 0 (ERA5), 1 (original) and 4 (gamma 0.1) m/s per
        # day; I ... III are 0.5, 0.25 and 0.125 m/s per day in every
        # source, so IV takes the rest, each over 0.25 day.
        for k, rate in ((0, 0.0), (1, 1.0)):
            lines = figure.axes[k].lines
            np.testing.assert_allclose(lines[1].get_ydata(),
                                       0.25 * rate * steps)
            np.testing.assert_allclose(lines[2].get_ydata(),
                                       0.125 * steps)
            np.testing.assert_allclose(lines[5].get_ydata(),
                                       0.25 * (rate - 0.875) * steps)
        delta = figure.axes[3].lines
        np.testing.assert_allclose(delta[1].get_ydata(), 0.75 * steps)
        np.testing.assert_allclose(delta[2].get_ydata(), 0.0, atol=1e-12)
        np.testing.assert_allclose(delta[5].get_ydata(), 0.75 * steps)
        # One y axis for the budgets, another for the differences.
        shared = figure.axes[0].get_shared_y_axes()
        assert shared.joined(figure.axes[0], figure.axes[1])
        assert shared.joined(figure.axes[2], figure.axes[3])
        assert not shared.joined(figure.axes[1], figure.axes[2])
        assert "Delta" not in figure.axes[0].get_ylabel()
        assert "Delta" in figure.axes[2].get_ylabel()

    def test_pvy_paired_summary_labels_luo_consistency(self) -> None:
        r'''A PVy drop with gained blocking days reads consistent.'''
        leads = np.arange(7)
        delta = np.array([[-0.1, -0.2, -0.3, -0.3, -0.2, -0.1, -0.1],
                          [0.1, 0.2, 0.3, 0.3, 0.2, 0.1, 0.1]])
        series = xr.Dataset(
            {"pvy_box": (("init", "source", "lead_day"),
                         np.full((1, len(SOURCES), 7), 2.0)),
             "delta_pvy_box": (("init", "steered", "lead_day"),
                               delta[None]),
             "delta_curvature_box": (("init", "steered", "lead_day"),
                                     delta[None]),
             "delta_stretching_box": (("init", "steered", "lead_day"),
                                      np.zeros((1, 2, 7))),
             "delta_pvy_upstream": (("init", "steered", "lead_day"),
                                    np.zeros((1, 2, 7))),
             "delta_flux_out": (("init", "steered", "lead_day"),
                                delta[None])},
            coords={"init": [INIT], "source": SOURCES, "steered": STEERED,
                    "lead_day": leads})
        gammas = {STEERED[0]: 0.01, STEERED[1]: 0.1}

        table = pvy.paired_summary(series, _make_diagnostics(), gammas,
                                   "non_blocking")

        first = table[table["source"] == STEERED[0]].iloc[0]
        second = table[table["source"] == STEERED[1]].iloc[0]
        assert first["delta_tm_days"] == 1
        assert first["first_change_lead"] == pytest.approx(2.0)
        assert first["change_type"] == "gain"
        assert first["luo_consistency"] == "consistent"
        assert first["dispersion_consistency"] == "consistent"
        assert first["delta_pvy_before_change"] == pytest.approx(-0.2)
        assert second["luo_consistency"] == "inconsistent"


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestWaveFlowUnittest:
    r'''Isolated unit tests of the numerical kernels.'''

    def test_box_mask_wraps_longitude(self) -> None:
        r'''A box west of 0 E selects cells east of 300 E.'''
        mask = common.box_mask(LATITUDE, LONGITUDE, (-60.0, 0.0, 40.0, 70.0))

        assert mask[:, 0].tolist() == [False, True, True, False]
        assert mask[1, LONGITUDE == 315.0].item()
        assert not mask[1, LONGITUDE == 270.0].item()

    def test_box_mean_weights_by_cosine(self) -> None:
        r'''box_mean weights rows by cos(latitude).'''
        field = _make_field(np.repeat(LATITUDE[:, None], 8, axis=1))
        weights = np.cos(np.deg2rad(LATITUDE[1:3]))

        value = float(common.box_mean(field, (0.0, 360.0, 40.0, 70.0)))

        assert value == pytest.approx(
            np.sum(weights * LATITUDE[1:3]) / weights.sum())

    def test_face_fluxes_average_neighbours(self) -> None:
        r'''Face values average the two cells beside each face.'''
        field = _make_field(np.tile(LONGITUDE, (4, 1)))

        west, east, faces = common.face_fluxes(field,
                                               (45.0, 90.0, 40.0, 70.0))

        assert float(west) == pytest.approx(22.5)
        assert float(east) == pytest.approx(112.5)
        assert faces == {"west": 22.5, "east": 112.5}

    def test_select_levels_sorts_and_keeps_requested(self) -> None:
        r'''select_levels returns the requested levels increasing.'''
        levels = export_multilevel.select_levels(
            np.array([1000, 50, 500, 250]), [500.0, 50.0, 1000.0])

        np.testing.assert_allclose(levels, [50.0, 500.0, 1000.0])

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

    def test_check_fields_reports_forecast_humidity_outside_range(
            self,
    ) -> None:
        r'''A forecast q below -0.001 is recorded and noted, not refused.'''
        case = _make_full_case()
        humidity = case["q"].values.copy()
        humidity[0, 2, 1, 0, 0, 0] = -0.002
        case["q"] = (case["q"].dims, humidity)

        summary = export_multilevel._check_fields(case)

        record = summary["q"]["outside_range"]
        assert record[STEERED[0]]["min"] == pytest.approx(-0.002)
        assert record[STEERED[0]]["fraction_outside"] > 0.0
        assert record[common.ANALYSIS]["fraction_outside"] == 0.0
        notes = export_multilevel._range_notes(summary)
        assert len(notes) == 1
        assert notes[0].startswith(f"{STEERED[0]} q: -0.002")

    def test_check_fields_reports_forecast_temperature_outside_range(
            self,
    ) -> None:
        r'''A forecast T of 369 K is recorded and noted, not refused.'''
        case = _make_full_case()
        temperature = case["temperature"].values.copy()
        temperature[0, 2, 1, 1, 0, 0] = 369.0
        case["temperature"] = (case["temperature"].dims, temperature)

        summary = export_multilevel._check_fields(case)

        record = summary["temperature"]["outside_range"]
        assert record[STEERED[0]]["max"] == pytest.approx(369.0)
        assert record[common.ANALYSIS]["fraction_outside"] == 0.0
        notes = export_multilevel._range_notes(summary)
        assert len(notes) == 1
        assert notes[0].startswith(f"{STEERED[0]} temperature: 250 ... 369 K")

    def test_check_fields_reports_forecast_heights_out_of_order(
            self,
    ) -> None:
        r'''A forecast z rising with pressure is recorded, not refused.'''
        case = _make_full_case()
        height = case["z"].values.copy()
        height[0, 2, 1, :, 0, 0] = height[0, 2, 1, ::-1, 0, 0].copy()
        case["z"] = (case["z"].dims, height)

        summary = export_multilevel._check_fields(case)

        order = summary["z"]["order"]
        assert order[STEERED[0]]["fraction_not_decreasing"] > 0.0
        assert order[common.ANALYSIS]["fraction_not_decreasing"] == 0.0
        notes = export_multilevel._range_notes(summary)
        assert notes == [note for note in notes
                         if note.startswith(f"{STEERED[0]} z:")]
        assert len(notes) == 1

    def test_compute_case_fills_every_state(self) -> None:
        r'''compute_case calls the terms once per source and state.'''
        calls = []
        grids = set()

        def _terms(lon: np.ndarray, lat: np.ndarray, plev: np.ndarray,
                   u: np.ndarray, v: np.ndarray, t: np.ndarray,
                   kmax: int, dz: float, refine: int,
                   npart: int | None) -> dict:
            calls.append(float(u[0, 0, 0]))
            grids.add((refine, npart))
            return {name: np.full((lat.size, lon.size), u[0, 0, 0])
                    for name in compute_lwa.OUTPUT_FIELDS}

        case = _make_case()

        data, failed = compute_lwa.compute_case(case, SOURCES[:2],
                                                terms=_terms)

        assert failed == []
        assert len(calls) == 2 * case.sizes["time"]
        assert grids == {(compute_lwa.DEFAULT_REFINE, None)}
        assert data["lwa"].dims == ("init", "source", "time", "latitude",
                                    "longitude")
        np.testing.assert_allclose(
            data["lwa"].sel(source=common.ORIGINAL).values[0, :, 0, 0],
            [1.0, 2.0])

    def test_fine_grid_holds_model_points(self) -> None:
        r'''Refining 5.625 degrees by 4 gives 256 x 129 with the poles.'''
        lon = np.arange(64) * 5.625
        lat = np.linspace(-87.1875, 87.1875, 32)

        grid = compute_lwa._fine_grid(lon, lat, 4)

        assert grid["refined"]
        assert (grid["lon"].size, grid["lat"].size) == (256, 129)
        np.testing.assert_allclose(grid["lat"][[0, 64, -1]],
                                   [-90.0, 0.0, 90.0])
        np.testing.assert_allclose(grid["lat"][grid["rows"]], lat)
        np.testing.assert_allclose(grid["lon"][grid["cols"]], lon)

    def test_interpolate_is_bilinear_and_periodic(self) -> None:
        r'''Linear in latitude to the poles, wrapping past 360 E.'''
        field = (LATITUDE[:, None] + 0.0 * LONGITUDE[None, :]
                 + np.arange(8.0)[None, :])

        out = compute_lwa._interpolate(field[None], LONGITUDE, LATITUDE,
                                       np.array([22.5, 337.5]),
                                       np.array([90.0, 52.5]))

        np.testing.assert_allclose(out[0], [[90.5, 93.5], [53.0, 56.0]])

    def test_interval_budget_residual(self) -> None:
        r'''IV is the tendency minus the mean of the three terms.'''
        data = budget.interval_budget(_make_lwa())

        np.testing.assert_allclose(
            data["residual"].sel(source=STEERED[1]).values, 4.0 - 0.875)
        np.testing.assert_allclose(data["lead_mid_hours"].values,
                                   [3.0, 9.0, 15.0, 21.0])

    def test_injection_metrics_first_interval_is_one(self) -> None:
        r'''The first map correlates perfectly with itself.'''
        rng = np.random.default_rng(SEED)
        field = xr.DataArray(
            rng.normal(size=(3, LATITUDE.size, LONGITUDE.size)),
            dims=("interval", "latitude", "longitude"),
            coords={"interval": np.arange(3), "latitude": LATITUDE,
                    "longitude": LONGITUDE})

        metrics = budget.injection_metrics(field, (0.0, 90.0, 40.0, 70.0),
                                           (0.0, 360.0, 0.0, 90.0))

        assert float(metrics["footprint_correlation"][0]) == pytest.approx(
            1.0)
        assert 0.0 < float(metrics["inside_token_fraction"][1]) < 1.0

    def test_plot_hovmoller_draws_era5_original_strongest(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Rows <A> and F; ERA5, original, strongest gamma, difference.'''
        case = _make_lwa(n_times=9).sel(init=INIT)
        gammas = {STEERED[0]: 0.01, STEERED[1]: 0.1}
        path = tmp_path / "h.png"

        figure = budget._plot_hovmoller(
            case, gammas, (40.0, 70.0), (0.0, 60.0, 35.0, 85.0),
            "t", path, 40)

        assert path.is_file()
        assert len(figure.axes) == 16
        assert [axis.get_title() for axis in figure.axes[:4]] == [
            "ERA5", "Original", "Steered, γ = 0.1",
            "Steered minus original"]
        # Third row: Delta F1, F2 and F3 on one scale with one bar, below
        # the panels above, wider (across their four columns) and in
        # about their aspect.
        terms = figure.axes[12:15]
        assert [axis.get_title() for axis in terms] == [
            budget.FLUX_TERM_TITLES[name] for name in budget.FLUX_TERMS]
        assert terms[0].get_ylabel() == budget.FLUX_TERMS_NAME
        assert terms[2].collections[0].colorbar.ax is figure.axes[15]
        for axis in terms[1:]:
            np.testing.assert_allclose(
                axis.collections[0].norm.boundaries,
                terms[0].collections[0].norm.boundaries)
        # In display units: get_position is relative to each subfigure.
        above, below = (figure.axes[0].get_window_extent(),
                        terms[0].get_window_extent())
        assert below.width > 1.2 * above.width
        assert below.height / below.width == pytest.approx(
            above.height / above.width, rel=0.2)
        assert below.y1 < figure.axes[4].get_window_extent().y0
        assert figure.axes[0].title.get_fontweight() == "bold"
        # Drawn enlarged for print; the module constants are restored.
        assert figure.axes[0].title.get_fontsize() == pytest.approx(
            budget.HOVMOLLER_FONTS["column"]
            * budget.event_mean.PAPER_FONT_SCALE)
        assert budget.HOVMOLLER_FONTS["column"] == 55.0
        # The panels are laid out below the extra gap under the title.
        gap = (budget.HOVMOLLER_TITLE_GAP_IN
               * budget.event_mean.PAPER_FIGURE_SCALE)
        rect = figure.get_layout_engine().get()["rect"]
        assert rect[3] == pytest.approx(1.0 - gap / figure.get_figheight())
        assert figure.axes[0].get_ylabel() == "LWA"
        assert figure.axes[4].get_ylabel() == "Zonal LWA flux"
        assert figure.axes[4].yaxis.label.get_fontweight() == "bold"
        assert [text.get_text() for text in figure.texts] == ["t"]
        np.testing.assert_allclose(figure.axes[4].get_xticks(),
                                   budget.HOVMOLLER_LON_TICKS)
        # 9 states every 6 h (Day 0 ... +2): of Day +1, +3, +5 and +7
        # only Day +1 is within the leads.
        np.testing.assert_allclose(figure.axes[0].get_yticks(), [1.0])
        assert figure.axes[0].lines[0].get_linewidth() == pytest.approx(
            budget.TOKEN_LINE["linewidth"]
            * budget.event_mean.PAPER_FIGURE_SCALE)
        lwa = figure.axes[0].collections[0]
        flux = figure.axes[4].collections[0]
        delta = figure.axes[3].collections[0]
        assert lwa.norm.vmin == 0.0
        assert flux.norm.vmin == pytest.approx(-flux.norm.vmax)
        assert delta.norm.vmin == pytest.approx(-delta.norm.vmax)
        assert delta.norm.vmax != pytest.approx(lwa.norm.vmax)
        assert isinstance(lwa.norm, BoundaryNorm)
        # <A>cos(phi) of the forecasts is on the fixed LWA scale.
        np.testing.assert_allclose(lwa.norm.boundaries, np.arange(0, 41, 5))
        assert lwa.cmap.N == 8
        # The forecast bars hang on the steered panel, the third column,
        # and read as the difference's without the Delta.
        forecast_bar = figure.axes[2].collections[0].colorbar
        assert forecast_bar.extend == "both"
        flux_bar = figure.axes[6].collections[0].colorbar
        assert flux_bar.extend == "both"
        assert delta.colorbar.extend == "both"
        assert forecast_bar.ax.get_ylabel() == budget.HOVMOLLER_LABELS["lwa"]
        assert delta.colorbar.ax.get_ylabel() == (
            budget.HOVMOLLER_DELTA_LABELS["lwa"])

    def test_plot_hovmoller_draws_six_hourly_falwa_output(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Panels are the 6-hourly fields times cos(latitude).'''
        case = _make_lwa(n_times=9).sel(init=INIT)
        weights = np.cos(np.deg2rad(LATITUDE[1:3]))
        base = case["lwa"].sel(source=common.ORIGINAL).values[0]
        window = [6, 7, 0, 1, 2]
        days = (np.arange(9) * 0.25)[:, None]

        figure = budget._plot_hovmoller(
            case, {STEERED[1]: 0.1}, (40.0, 70.0),
            (0.0, 60.0, 35.0, 85.0), "t", tmp_path / "h.png", 40)

        # Original: <A> = base + t (days) at every state; times cos,
        # cos-weighted over 45 and 60 N.
        drawn = np.asarray(figure.axes[1].collections[0].get_array())
        drawn = drawn.reshape(days.size, len(window))
        band = np.sum(weights[:, None] ** 2 * base[1:3], axis=0)
        expected = band[window][None, :] + days * np.sum(weights ** 2)
        np.testing.assert_allclose(drawn, expected / weights.sum())
        # Steered grows at 4 m/s per day, the original at 1: base cancels.
        delta = np.asarray(figure.axes[3].collections[0].get_array())
        np.testing.assert_allclose(
            delta.reshape(days.size, len(window)),
            np.broadcast_to(3.0 * days * np.sum(weights ** 2)
                            / weights.sum(), (days.size, len(window))))

    def test_lead_axis_marks_odd_days_only(self, tmp_path: Path) -> None:
        r'''A week of leads is labelled at Day +1, +3, +5 and +7 only.'''
        case = _make_lwa(n_times=32).sel(init=INIT)

        figure = budget._plot_hovmoller(
            case, {STEERED[1]: 0.1}, (40.0, 70.0),
            (0.0, 60.0, 35.0, 85.0), "t", tmp_path / "h.png", 40)

        np.testing.assert_allclose(figure.axes[0].get_yticks(),
                                   [1.0, 3.0, 5.0, 7.0])
        np.testing.assert_allclose(figure.axes[12].get_yticks(),
                                   [1.0, 3.0, 5.0, 7.0])

    def test_plot_convergence_draws_falwa_term_one(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Daily means of falwa's I at 45 N: forecasts and difference.'''
        case = _make_lwa(n_times=9).sel(init=INIT)
        steered = case["source"] == STEERED[1]
        name = budget.CONVERGENCE_FIELD
        # The lead in hours; the strongest gamma 1.5 more.
        hours = case["lead_hours"]
        case[name] = (case[name] * 0.0 + hours).where(~steered,
                                                      hours + 1.5)
        # Stored divided by cos: times cos(45 N), a grid latitude, it is
        # falwa's convergence_zonal_advective_flux there, per day; no
        # latitude mean.
        factor = np.cos(np.deg2rad(45.0))
        path = tmp_path / budget.CONVERGENCE_FIGURE

        figure = budget._plot_convergence(
            case, {STEERED[0]: 0.01, STEERED[1]: 0.1},
            (0.0, 60.0, 35.0, 85.0), "t", path, 40)

        assert path.is_file()
        # Four panels, then the bars of the forecasts and of the change.
        assert len(figure.axes) == 6
        assert [axis.get_title() for axis in figure.axes[:4]] == [
            "ERA5", "Original", "Steered, γ = 0.1",
            budget.HOVMOLLER_DELTA_TITLE]
        assert figure.axes[0].get_ylabel() == (
            f"{budget.HOVMOLLER_NAMES[name]}\n45°N")
        meshes = [axis.collections[0] for axis in figure.axes[:4]]
        # States 0 ... 48 h: lead day 0 (0-18 h), 1 (24-42 h) and 2
        # (48 h), rows of the five longitudes of the window.
        daily = np.repeat([[9.0], [33.0], [48.0]], 5, axis=1)
        for mesh, shift in zip(meshes[:3], [0.0, 0.0, 1.5]):
            drawn = np.asarray(mesh.get_array()).reshape(daily.shape)
            np.testing.assert_allclose(drawn, (daily + shift) * factor)
        np.testing.assert_allclose(
            np.asarray(meshes[3].get_array()).reshape(daily.shape),
            1.5 * factor)
        np.testing.assert_allclose(figure.axes[0].get_yticks(), [1.0])
        np.testing.assert_allclose(figure.axes[3].get_xticks(),
                                   budget.HOVMOLLER_LON_TICKS)
        forecast, delta = meshes[2], meshes[3]
        assert forecast.norm.vmin == pytest.approx(-forecast.norm.vmax)
        assert delta.norm.vmin == pytest.approx(-delta.norm.vmax)
        for mesh in meshes[:2]:
            np.testing.assert_allclose(mesh.norm.boundaries,
                                       forecast.norm.boundaries)
        assert forecast.colorbar.ax is figure.axes[4]
        assert forecast.colorbar.ax.get_ylabel() == (
            budget.HOVMOLLER_LABELS[name])
        assert delta.colorbar.ax is figure.axes[5]
        assert delta.colorbar.ax.get_ylabel() == (
            budget.HOVMOLLER_DELTA_LABELS[name])
        assert [text.get_text() for text in figure.texts] == ["t"]

    def test_plot_convergence_takes_next_latitude_north(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Without 45 N the row is the nearest grid latitude north of it.'''
        case = _make_lwa(n_times=9).sel(init=INIT).assign_coords(
            latitude=[30.0, 42.0, 48.0, 75.0])
        steered = case["source"] == STEERED[1]
        name = budget.CONVERGENCE_FIELD
        # 1 at 42 N (nearer 45 N), 2 at 48 N; the steered 1 more.
        rows = xr.DataArray([0.0, 1.0, 2.0, 3.0], dims="latitude",
                            coords={"latitude": case["latitude"]})
        case[name] = case[name] * 0.0 + rows
        case[name] = case[name].where(~steered, case[name] + 1.0)

        figure = budget._plot_convergence(
            case, {STEERED[1]: 0.1}, (0.0, 60.0, 35.0, 85.0), "t",
            tmp_path / "c.png", 40)

        assert figure.axes[0].get_ylabel() == (
            f"{budget.HOVMOLLER_NAMES[name]}\n48°N")
        np.testing.assert_allclose(
            np.asarray(figure.axes[1].collections[0].get_array()),
            2.0 * np.cos(np.deg2rad(48.0)))

    def test_convergence_latitude_takes_grid_value_near_target(
            self,
    ) -> None:
        r'''A grid latitude within LATITUDE_ATOL of 45 N counts as 45 N.'''
        lat = np.array([30.0, 44.9999, 46.0, 60.0])

        assert budget._convergence_latitude(lat) == pytest.approx(44.9999)
        assert budget._convergence_latitude(lat, 45.5) == 46.0

    def test_lat_text_labels_north_and_south(self) -> None:
        r'''Latitude labels read in degrees north and south.'''
        assert [budget._lat_text(lat) for lat in (45.0, 0.0, -30.0)] == [
            "45°N", "0°", "30°S"]

    def test_daily_means_skip_nan_states(self) -> None:
        r'''A day averages its finite states; one without any is NaN.'''
        days = np.arange(12) * 0.25
        values = np.arange(12.0)[None, :, None].copy()
        values[0, 4:6, 0] = np.nan
        values[0, 8:, 0] = np.nan

        whole, means = budget._daily_means(days, values)

        np.testing.assert_allclose(whole, [0.0, 1.0, 2.0])
        np.testing.assert_allclose(means[0, :2, 0], [1.5, 6.5])
        assert np.isnan(means[0, 2, 0])

    def test_day_text_labels_lead_days(self) -> None:
        r'''Lead ticks read Day 0, Day +1, ... as the overview columns.'''
        assert [budget._day_text(day) for day in (0.0, 1.0, 7.0)] == [
            "Day 0", "Day +1", "Day +7"]

    def test_lon_text_labels_east_and_west(self) -> None:
        r'''Longitude ticks read in degrees west and east.'''
        assert [budget._lon_text(lon) for lon in (-60.0, 0.0, 120.0)] == [
            "60°W", "0°", "120°E"]

    def test_plot_flux_terms_draws_steered_minus_original(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Original, strongest gamma and difference of F1, F2 and F3.'''
        case = _make_lwa(n_times=9).sel(init=INIT)
        steered = case["source"] == STEERED[1]
        case["zonal_flux_f2"] = case["zonal_flux_f2"].where(~steered, 5.0)
        weights = np.cos(np.deg2rad(LATITUDE[1:3]))
        # Times cos and cos-weighted over the band, in 10^2 m2 s-2.
        factor = (budget.FLUX_DISPLAY_SCALE * np.sum(weights ** 2)
                  / weights.sum())
        path = tmp_path / "f.png"

        figure = budget._plot_flux_terms(
            case, {STEERED[0]: 0.01, STEERED[1]: 0.1},
            (40.0, 70.0), (0.0, 60.0, 35.0, 85.0), "t", path, 40)

        assert path.is_file()
        # Nine panels, then the bars of the forecasts and of the change.
        assert len(figure.axes) == 11
        assert [axis.get_title() for axis in figure.axes[:3]] == [
            budget.FLUX_TERM_NAMES[name] for name in budget.FLUX_TERMS]
        assert all(axis.get_title() == "" for axis in figure.axes[3:9])
        assert [figure.axes[k].get_ylabel() for k in (0, 3, 6)] == [
            "Original", "Steered, γ = 0.1", budget.HOVMOLLER_DELTA_TITLE]
        meshes = [axis.collections[0] for axis in figure.axes[:9]]
        # F1 = 1, F2 = 2 (steered 5) and F3 = 3 in both forecasts.
        for k, value in enumerate([1.0, 2.0, 3.0, 1.0, 5.0, 3.0]):
            np.testing.assert_allclose(np.asarray(meshes[k].get_array()),
                                       value * factor)
        np.testing.assert_allclose(np.asarray(meshes[6].get_array()), 0.0)
        np.testing.assert_allclose(np.asarray(meshes[7].get_array()),
                                   3.0 * factor)
        np.testing.assert_allclose(np.asarray(meshes[8].get_array()), 0.0)
        # One scale for the six forecast panels, another for the change.
        for mesh in meshes[1:6]:
            np.testing.assert_allclose(mesh.norm.boundaries,
                                       meshes[0].norm.boundaries)
        for mesh in meshes[7:]:
            np.testing.assert_allclose(mesh.norm.boundaries,
                                       meshes[6].norm.boundaries)
        assert meshes[5].colorbar.ax is figure.axes[9]
        assert meshes[5].colorbar.ax.get_ylabel() == budget.FLUX_TERMS_LABEL
        assert meshes[8].colorbar.ax is figure.axes[10]
        assert meshes[8].colorbar.extend == "both"
        assert "γ = 0.1" in meshes[8].colorbar.ax.get_ylabel()
        # The forecast bar reaches over both forecast rows.
        bar = figure.axes[9].get_position()
        assert bar.height > 1.8 * figure.axes[0].get_position().height
        # As hovmoller.png, a gap under the title (not enlarged here).
        rect = figure.get_layout_engine().get()["rect"]
        assert rect[3] == pytest.approx(
            1.0 - budget.HOVMOLLER_TITLE_GAP_IN / figure.get_figheight())

    def test_hovmoller_scale_rounds_beyond_percentile(self) -> None:
        r'''Scales reach past P99 on round labels; <A> starts at 0.'''
        values = np.linspace(-2.3, 2.3, 101)

        symmetric = budget._hovmoller_scale(values)
        sequential = budget._hovmoller_scale(np.abs(values), "YlOrRd")

        np.testing.assert_allclose(symmetric["ticks"],
                                   [-3.0, -1.5, 0.0, 1.5, 3.0])
        assert symmetric["levels"].size == (
            4 * budget.HOVMOLLER_BINS_PER_TICK + 1)
        assert symmetric["levels"].size == 9
        assert sequential["levels"][0] == 0.0
        assert sequential["levels"][-1] >= np.percentile(np.abs(values), 99)
        assert sequential["cmap"].N == sequential["levels"].size - 1
        # Symmetric scales are drawn on the lighter PiYG.
        expected, _ = budget.maps.scale_cmap(symmetric["levels"], "PiYG")
        np.testing.assert_allclose(symmetric["cmap"].colors,
                                   expected.colors)

    def test_lwa_scale_uses_fixed_colours(self) -> None:
        r'''<A>cos(phi) bins of 5 m/s up to 40, dark brown beyond.'''
        scale = budget._lwa_scale()

        np.testing.assert_allclose(scale["levels"], np.arange(0, 41, 5))
        np.testing.assert_allclose(scale["ticks"], np.arange(0, 41, 10))
        assert scale["cmap"].N == 8
        # White first, deep magenta last, interpolated along LWA_COLORS.
        assert to_hex(scale["cmap"](0)) == "#ffffff"
        assert to_hex(scale["cmap"](7)) == "#6d0749"
        assert to_hex(scale["cmap"].get_over()) == "#230f0c"
        assert to_hex(scale["cmap"].get_under()) == "#ffffff"
        assert scale["norm"](np.array([12.0, 60.0])).tolist() == [2, 8]

    def test_lwa_scale_reaches_60_for_both_runs(self) -> None:
        r'''Suppression and induction runs reach 60 m/s; others keep 40.'''
        blocking = budget._lwa_scale(budget._lwa_top("blocking"))
        induction = budget._lwa_scale(budget._lwa_top("non_blocking"))
        other = budget._lwa_scale(budget._lwa_top("other"))

        np.testing.assert_allclose(blocking["levels"], np.arange(0, 61, 5))
        np.testing.assert_allclose(blocking["ticks"], np.arange(0, 61, 10))
        assert blocking["cmap"].N == 12
        assert to_hex(blocking["cmap"](11)) == "#6d0749"
        np.testing.assert_allclose(induction["levels"], blocking["levels"])
        np.testing.assert_allclose(other["levels"], np.arange(0, 41, 5))

    def test_hovmoller_columns_pick_strongest_gamma(self) -> None:
        r'''The third column is the steered source of the largest gamma.'''
        columns = budget._hovmoller_columns({STEERED[1]: 0.1,
                                             STEERED[0]: 0.01})

        assert [source for source, _ in columns] == [
            common.ANALYSIS, common.ORIGINAL, STEERED[1]]

    def test_within_alpha_recovers_slope(self) -> None:
        r'''alpha of u = u_REF - alpha A plus noise is recovered.'''
        rng = np.random.default_rng(SEED)
        a = rng.uniform(0.0, 50.0, size=(4, 6, 3, 32))
        u_ref = rng.uniform(5.0, 30.0, size=(4, 6, 3, 1))
        u = u_ref - 0.35 * a + rng.normal(scale=0.1, size=a.shape)

        result = capacity.within_alpha(u, a)

        assert result["alpha"] == pytest.approx(0.35, abs=2e-3)
        assert result["r2"] > 0.99

    def test_bootstrap_alpha_brackets_value(self) -> None:
        r'''The case-resampled interval contains alpha.'''
        rng = np.random.default_rng(SEED)
        a = rng.uniform(0.0, 50.0, size=(5, 4, 2, 16))
        u = 20.0 - 0.5 * a + rng.normal(scale=1.0, size=a.shape)

        low, high = capacity.bootstrap_alpha(u, a, n_boot=200)

        assert low < high
        assert low - 0.02 < 0.5 < high + 0.02

    def test_fit_capacity_recovers_parabola(self) -> None:
        r'''C, alpha_F, F_max and A_c of an exact parabola.'''
        a = np.linspace(1.0, 80.0, 200)

        fit = capacity.fit_capacity(a, (40.0 - 0.5 * a) * a)

        assert fit["C"] == pytest.approx(40.0)
        assert fit["alpha_F"] == pytest.approx(0.5)
        assert fit["F_max"] == pytest.approx(800.0)
        assert fit["A_crit"] == pytest.approx(40.0)

    def test_offmanifold_zero_on_coupling(self) -> None:
        r'''r vanishes where u' = -alpha A'.'''
        a = _make_field(np.tile(np.arange(8.0), (4, 1)))

        r = capacity.offmanifold(30.0 - 0.4 * a, a, 0.4)

        np.testing.assert_allclose(r.values, 0.0, atol=1e-12)

    def test_pv_gradient_beta_only_for_uniform_wind(self) -> None:
        r'''Uniform U and no stretching leave PVy = beta inside.'''
        u = _make_field(np.full((4, 8), 10.0))

        out = pvy.meridional_pv_gradient(u, np.inf)

        beta = 2.0 * common.OMEGA * np.cos(np.deg2rad(LATITUDE[1:3]))
        np.testing.assert_allclose(out["pvy"].values[1:3, 0],
                                   beta / common.EARTH_RADIUS)
        assert np.isnan(out["pvy"].values[0, 0])

    def test_pv_gradient_stretching_term(self) -> None:
        r'''The stretching term is U / L_R^2.'''
        u = _make_field(np.full((4, 8), 10.0))

        out = pvy.meridional_pv_gradient(u, 1.0e6)

        np.testing.assert_allclose(out["stretching"].values[1, 0], 1.0e-11)

    def test_daily_sample_matches_tm_sampling(self) -> None:
        r'''daily-mean averages the four states of every lead day.'''
        field = xr.DataArray(
            np.arange(29.0), dims="time",
            coords={"time": pd.to_timedelta(np.arange(29) * 6, unit="h")})

        daily = pvy.daily_sample(field, "daily-mean")

        np.testing.assert_allclose(daily.values,
                                   [1.5 + 4.0 * day for day in range(7)])
        assert daily.dims == ("lead_day",)

    def test_persistence_counts_runs(self) -> None:
        r'''persistence counts days and the longest run from lead 1.'''
        table = _make_diagnostics()
        rows = table[table["source"] == STEERED[1]]

        result = pvy.persistence(rows)

        assert result["tm_days"] == 3
        assert result["longest_run"] == 3
        assert result["last_blocking_lead"] == 3
        assert result["mean_width_cells"] == pytest.approx(3.0)

    def test_parsers_default_to_top_ten(self) -> None:
        r'''Every script defaults to the top-10 swap runs.'''
        parsers = (export_multilevel.build_parser(),
                   compute_lwa.build_parser(), budget.build_parser(),
                   capacity.build_parser(), pvy.build_parser())

        for parser in parsers:
            assert parser.parse_args([]).n_top == 10

    def test_hovmoller_band_defaults_to_box_latitudes(self) -> None:
        r'''The Hovmoller band is 50-75 N, the latitudes of the box.'''
        args = budget.build_parser().parse_args([])

        assert args.hovmoller_band == [50.0, 75.0]
        assert args.box == [0.0, 60.0, 50.0, 75.0]

    def test_hovmoller_lines_weight_by_cosine(self) -> None:
        r'''A uniform <A> is drawn as cos(phi), cos-weighted over 35-85 N.'''
        field = _make_lwa(n_times=2).sel(init=INIT)["u_baro"]
        keep = np.arange(LONGITUDE.size)
        weights = np.cos(np.deg2rad(LATITUDE[1:]))

        days, values = budget._hovmoller_lines(field, (35.0, 85.0), keep)

        np.testing.assert_allclose(days, [0.0, 0.25])
        np.testing.assert_allclose(
            values, 15.0 * np.sum(weights ** 2) / weights.sum())


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestWaveFlowErrors:
    r'''Error condition tests.'''

    def test_box_mask_rejects_empty_box(self) -> None:
        r'''A box with south >= north is rejected.'''
        with pytest.raises(ValueError, match="Invalid box"):
            common.box_mask(LATITUDE, LONGITUDE, (0.0, 10.0, 60.0, 50.0))

    def test_select_levels_rejects_absent_level(self) -> None:
        r'''A level the store lacks is rejected.'''
        with pytest.raises(ValueError, match="not in the store"):
            export_multilevel.select_levels(np.array([50, 500, 1000]),
                                            [850.0])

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

    def test_check_fields_rejects_era5_humidity_outside_range(
            self,
    ) -> None:
        r'''An ERA5 q below -0.001 still means a wrong channel or units.'''
        case = _make_full_case()
        humidity = case["q"].values.copy()
        humidity[0, 0, 1, 0, 0, 0] = -0.002
        case["q"] = (case["q"].dims, humidity)

        with pytest.raises(export_multilevel.MultilevelCheckError,
                           match="q spans -0.002"):
            export_multilevel._check_fields(case)

    def test_validate_state_rejects_tall_column(self) -> None:
        r'''A falwa column above the top level is rejected.'''
        zeros = np.zeros((3, 2, 4))

        with pytest.raises(ValueError, match="lower --kmax"):
            compute_lwa._validate_state(
                np.array([-30.0, 30.0]), np.array([50.0, 500.0, 1000.0]),
                zeros, zeros, zeros, 49, 1000.0)

    def test_fine_grid_rejects_odd_factor(self) -> None:
        r'''An odd refinement would move the model points off the grid.'''
        with pytest.raises(ValueError, match="1 or even"):
            compute_lwa._fine_grid(LONGITUDE, LATITUDE, 3)

    def test_fine_grid_rejects_regional_longitudes(self) -> None:
        r'''Refining needs longitudes all around the globe.'''
        with pytest.raises(ValueError, match="global longitude"):
            compute_lwa._fine_grid(LONGITUDE[:4], LATITUDE, 2)

    def test_compute_case_raises_on_failure(self) -> None:
        r'''A failing state stops compute_case unless skipped.'''

        def _fail(*args: object) -> dict:
            raise ArithmeticError("no convergence")

        with pytest.raises(RuntimeError, match="skip-failed"):
            compute_lwa.compute_case(_make_case(), SOURCES[:1],
                                     terms=_fail)

    def test_interval_budget_rejects_irregular_steps(self) -> None:
        r'''States not 6 h apart are rejected.'''
        lwa = _make_lwa().assign_coords(
            lead_hours=("time", [0, 6, 12, 24, 30]))

        with pytest.raises(ValueError, match="every 6 h"):
            budget.interval_budget(lwa)

    def test_hovmoller_columns_need_steered_source(self) -> None:
        r'''hovmoller.png without a steered source is rejected.'''
        with pytest.raises(ValueError, match="No steered source"):
            budget._hovmoller_columns({})

    def test_hovmoller_lines_reject_empty_band(self) -> None:
        r'''A band between the grid latitudes is rejected.'''
        field = _make_lwa(n_times=2).sel(init=INIT)["lwa"]

        with pytest.raises(ValueError, match="No latitude"):
            budget._hovmoller_lines(field, (46.0, 59.0),
                                    np.arange(LONGITUDE.size))

    def test_tm_text_raises_for_absent_source(self) -> None:
        r'''A source without TM rows raises unless a stand-in is given.'''
        diagnostics = _make_diagnostics()

        with pytest.raises(KeyError, match="no absent rows"):
            budget._tm_text(diagnostics, INIT, "absent")
        assert budget._tm_text(diagnostics, INIT, "absent",
                               missing="n/a") == "n/a"

    def test_convergence_latitude_rejects_target_north_of_grid(
            self,
    ) -> None:
        r'''No grid latitude at or north of the target is rejected.'''
        with pytest.raises(ValueError, match="No grid latitude"):
            budget._convergence_latitude(LATITUDE, 80.0)

    def test_require_flux_terms_names_compute_lwa(self) -> None:
        r'''LWA files without F1, F2 and F3 point to compute_lwa.'''
        lwa = _make_lwa().drop_vars(list(budget.FLUX_TERMS))

        with pytest.raises(KeyError, match="compute_lwa"):
            budget._require_flux_terms(lwa)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestWaveFlowEdgeCases:
    r'''Boundary condition tests.'''

    def test_compute_case_skips_failed_states(self) -> None:
        r'''skip_failed stores NaN and lists the failed state.'''

        def _fail(*args: object) -> dict:
            raise ArithmeticError("no convergence")

        data, failed = compute_lwa.compute_case(
            _make_case(), SOURCES[:1], skip_failed=True, terms=_fail)

        assert len(failed) == 2
        assert np.isnan(data["lwa"].values).all()

    def test_weighted_correlation_needs_variance(self) -> None:
        r'''A constant map has no correlation.'''
        value = common.weighted_correlation(np.ones(5), np.arange(5.0),
                                            np.ones(5))

        assert np.isnan(value)

    def test_fit_capacity_without_points(self) -> None:
        r'''Fewer than three positive points give NaN.'''
        fit = capacity.fit_capacity(np.array([0.0, -1.0]),
                                    np.array([1.0, 2.0]))

        assert np.isnan(fit["C"])

    def test_direction_none_for_tiny_peak(self) -> None:
        r'''A peak below MIN_PEAK has no direction.'''
        assert budget._direction(1e-6, 1.0) == "none"

    @pytest.mark.parametrize("refine", [1, compute_lwa.DEFAULT_REFINE])
    def test_falwa_zonal_state_stays_zonal(self, refine: int) -> None:
        r'''A zonal state gives zonal fields, I = 0 and a small <A>.'''
        pytest.importorskip("falwa")
        lat = np.linspace(-87.1875, 87.1875, 32)
        lon = np.arange(64) * 5.625
        plev = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 250,
                         200, 150, 100, 50], dtype=float)
        shape = (plev.size, lat.size, lon.size)
        u = np.broadcast_to((20.0 * np.cos(np.deg2rad(lat))
                             * np.sin(np.deg2rad(np.abs(lat))))[None, :,
                                                                None],
                            shape).copy()
        t = np.broadcast_to(
            (288.0 - 6.5e-3 * 7000.0 * np.log(1000.0 / plev))[:, None, None]
            - 20.0 * np.sin(np.deg2rad(lat))[None, :, None] ** 2,
            shape).copy()

        out = compute_lwa.falwa_terms(lon, lat, plev, u, np.zeros(shape),
                                      np.clip(t, 200.0, None),
                                      refine=refine)

        for name in compute_lwa.OUTPUT_FIELDS:
            values = np.asarray(out[name], dtype=float)
            np.testing.assert_allclose(
                values, np.broadcast_to(values[:, :1], values.shape),
                rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(out["zonal_flux_convergence"], 0.0,
                                   atol=1e-9)
        np.testing.assert_allclose(
            sum(out[f"zonal_flux_f{k}"] for k in (1, 2, 3)),
            out["zonal_flux"], rtol=1e-12, atol=1e-12)
        # falwa's Qref on the 5.625-degree grid (refine = 1) sits 3-10 %
        # of the q range from a monotonic q, leaving <A> of a few m/s
        # for a zonal state (5.65 m/s at 31 N), not 0; on the grid
        # refined by 4 the floor is at most 0.37 m/s north of 30 N.
        north = np.asarray(out["lwa"])[lat > 30.0]
        assert out["lwa"].shape == (lat.size, lon.size)
        assert np.nanmin(north) >= 0.0
        assert np.nanmax(north) < (10.0 if refine == 1 else 1.0)

