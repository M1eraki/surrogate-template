# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/analyze_sae_temperature_response.py.

Covers the mass-weighted layer weights, the layer mean of packed
states and its daily sampling, the steered-minus-original differences,
the colour scale and layout of the difference figure (the gamma label
centred on its two layer rows), and end-to-end runs with the rollouts
replaced by synthetic fields, then redrawn with --replot.
'''

# System modules
import argparse
import json
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import analyze_sae_temperature_response as temperature
from evaluation.sae import plot_swap_z500_maps as maps


LATITUDE = np.linspace(-87.1875, 87.1875, 32)
LONGITUDE = np.arange(64) * 5.625
INIT = pd.Timestamp("2020-08-18")
STEERED = "swap,gamma=0.01"
SOURCES = ("analysis", "original", STEERED)
N_LEADS = 8
# Steered minus original of the two layers, K.
SHIFTS = {"t_lower": 1.5, "t_mid": 0.5}
TM_SETTINGS = {"ghgs_threshold": 0.0, "ghgn_threshold": -10.0,
               "sector_lon_min": 0.0, "sector_lon_max": 60.0,
               "min_blocked_cells": 2, "zonal_width": "cells"}
WB2_LEVELS = np.array([50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0,
                       500.0, 600.0, 700.0, 850.0, 925.0, 1000.0])
ROW_LABELS = {"t_lower": "750–950\nhPa", "t_mid": "500–700\nhPa"}


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_fields() -> xr.Dataset:
    r'''One case: the steered layers warmer by ``SHIFTS`` everywhere.'''
    shape = (1, len(SOURCES), N_LEADS, LATITUDE.size, LONGITUDE.size)
    base = np.zeros(shape)
    z500 = 5500.0 + base + 2.0 * LATITUDE[None, None, None, :, None]
    cold = np.abs(LATITUDE)[None, None, None, :, None]
    data = {"z500": z500, "t_lower": 285.0 - 0.5 * cold + base,
            "t_mid": 265.0 - 0.4 * cold + base}
    for name, shift in SHIFTS.items():
        data[name][0, 2] += shift
    dims = ("init", "source", "lead", "latitude", "longitude")
    coords = {"init": [INIT], "source": list(SOURCES),
              "lead": np.arange(N_LEADS), "latitude": LATITUDE,
              "longitude": LONGITUDE}
    fields = xr.Dataset({name: (dims, values)
                         for name, values in data.items()}, coords=coords)
    profile_dims = ("init", "source", "lead", "level", "latitude",
                    "longitude")
    profile_shape = (1, len(SOURCES), N_LEADS, WB2_LEVELS.size,
                     LATITUDE.size, LONGITUDE.size)
    pressure = WB2_LEVELS[None, None, None, :, None, None]
    latitude = LATITUDE[None, None, None, None, :, None]
    t_profile = np.broadcast_to(
        260.0 + 0.02 * pressure - 0.2 * np.abs(latitude), profile_shape,
    ).copy()
    u_profile = np.broadcast_to(
        10.0 + 0.01 * pressure + 0.1 * latitude, profile_shape,
    ).copy()
    t_profile[0, 2] += 1.0
    u_profile[0, 2] += 2.0
    fields["temperature_profile"] = (profile_dims, t_profile)
    fields["u_profile"] = (profile_dims, u_profile)
    fields = fields.assign_coords(level=WB2_LEVELS)
    fields.attrs.update({"t_lower_layer_hpa": [750.0, 950.0],
                         "t_mid_layer_hpa": [500.0, 700.0],
                         "token_region": [0.0, 60.0, 35.0, 85.0]})
    return fields


def _create_run(directory: pathlib.Path) -> pathlib.Path:
    r'''A swap run directory whose stored Z500 the fields reproduce.'''
    directory.mkdir(parents=True, exist_ok=True)
    fields = _make_fields()
    xr.Dataset({
        source: fields["z500"].sel(source=source).drop_vars(
            "source",
        ).astype(np.float32)
        for source in SOURCES
    }).to_netcdf(directory / "daily_z500.nc")
    pd.DataFrame([
        {"init_date": INIT, "source": source, "lead_days": lead,
         "valid_date": INIT + pd.Timedelta(days=lead), "finite": True,
         "european_blocking_day": False,
         "max_contiguous_blocked_cells": 0,
         "blocking_intensity_gpm": 100.0}
        for source in SOURCES for lead in range(N_LEADS)
    ]).to_csv(directory / "lead_diagnostics.csv", index=False)
    (directory / "run_parameters.json").write_text(json.dumps({
        "settings": [{"source": STEERED, "gamma": 0.01, "zeroed": True}],
        "amplified": {"colour": "red", "features": [1]},
        "zeroed": {"colour": "blue", "features": [2]},
        "arguments": {**TM_SETTINGS, "init_group": "non_blocking",
                      "lead": 1, "n_top": 10},
    }))
    return directory


def _main(
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        *extra: str,
) -> xr.Dataset:
    r'''Run main on the synthetic run, the rollouts replaced.'''
    run_dir = _create_run(tmp_path / "run")
    monkeypatch.setattr(temperature, "compute_fields",
                        lambda *args, **kwargs: _make_fields())
    return temperature.main(["--run-dir", str(run_dir), "--output-dir",
                             str(tmp_path / "out"), "--dpi", "20",
                             "--map-days", "1", "2", *extra])


def _make_states(n_states: int = 5) -> list[np.ndarray]:
    r'''Packed states: Z500 in gpm, T at 500, 600, 700 hPa rising by 1 K.

    The 500-700 hPa mean of state ``n`` is 262.5 + n K.
    '''
    profile = np.array([250.0, 260.0, 280.0])
    states = []
    for step in range(n_states):
        state = np.zeros((3, 3, LONGITUDE.size, LATITUDE.size))
        state[0, 0] = 5500.0
        state[1] = (profile + step)[:, None, None]
        state[2] = (np.array([10.0, 20.0, 30.0]) + step)[:, None, None]
        states.append(state)
    return states


def _run_args() -> argparse.Namespace:
    r'''Run arguments of 6-hourly states, Z500 in gpm.'''
    return argparse.Namespace(step_hours=6, variable="geopotential",
                              level=500.0, max_lead_days=1,
                              lead_sampling="instant",
                              incomplete_days="error")


def _sample_every_day(
        series: xr.DataArray,
        init: pd.Timestamp,
        max_lead_days: int,
        sampling: str,
        incomplete: str,
) -> xr.DataArray:
    r'''00 UTC of every day of 6-hourly states.'''
    return series.isel(time=slice(0, None, 4))


def _draw(tmp_path: pathlib.Path) -> plt.Figure:
    r'''The difference figure of the synthetic case, two lead days.'''
    differences = temperature.temperature_differences(
        _make_fields(), temperature.DEFAULT_LAYERS,
    )
    return temperature.plot_difference_maps(
        differences.sel(init=INIT), {STEERED: "γ = 0.01"}, ROW_LABELS,
        [1, 2], maps.REGION, (0.0, 60.0, 35.0, 85.0), "t",
        tmp_path / "maps.png", 20,
    )


def _draw_profile(tmp_path: pathlib.Path) -> plt.Figure:
    r'''The maximum-gamma temperature and wind vertical sections.'''
    response = temperature.profile_differences(_make_fields(), STEERED)
    section = temperature.vertical_section_fields(
        response.sel(init=INIT),
    )
    return temperature.plot_vertical_sections(
        section, [1, 3, 5, 7], 0.01, "t",
        tmp_path / "profiles.png", 20,
    )


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestTemperatureResponseFunctional:
    r'''End-to-end runs on synthetic fields.'''

    def test_main_writes_fields_and_figure(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''main saves the fields and draws the figure of every case.'''
        differences = _main(tmp_path, monkeypatch)

        output = tmp_path / "out" / "run"
        assert (output / temperature.FIELD_FILE).is_file()
        assert (output / "2020-08-18" / temperature.FIGURE_NAME).is_file()
        assert (output / "2020-08-18"
                / temperature.PROFILE_FIGURE_NAME).is_file()
        for name, shift in SHIFTS.items():
            np.testing.assert_allclose(
                differences[f"d{name}"].sel(steered=STEERED).values,
                shift, atol=1.0e-9,
            )

    def test_replot_reuses_saved_fields(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--replot draws from the saved fields without rolling out.'''
        _main(tmp_path, monkeypatch)

        def _no_rollout(*args: object, **kwargs: object) -> None:
            raise AssertionError("rolled out again")

        monkeypatch.setattr(temperature, "compute_fields", _no_rollout)
        differences = temperature.main([
            "--run-dir", str(tmp_path / "run"), "--output-dir",
            str(tmp_path / "out"), "--dpi", "20", "--map-days", "1",
            "--replot",
        ])

        np.testing.assert_allclose(differences["dt_mid"].values, 0.5,
                                   atol=1.0e-9)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestTemperatureResponseUnittest:
    r'''Layer means, differences, scale and layout.'''

    def test_parser_defaults_to_top_ten_and_both_layers(self) -> None:
        r'''The default run swaps the top 10 features; layers as asked.'''
        args = temperature.build_parser().parse_args([])

        assert args.n_top == 10
        assert temperature._layers(args) == {
            "t_lower": (750.0, 950.0), "t_mid": (500.0, 700.0),
        }

    def test_mid_layer_weights_are_trapezoidal(self) -> None:
        r'''500-700 hPa on its own levels weighs them 1/4, 1/2, 1/4.'''
        weights = temperature.layer_weights(WB2_LEVELS, 500.0, 700.0)

        expected = np.zeros(WB2_LEVELS.size)
        expected[7:10] = [0.25, 0.5, 0.25]
        np.testing.assert_allclose(weights, expected, atol=1.0e-12)

    def test_lower_layer_bounds_interpolate_in_log_pressure(self) -> None:
        r'''750 and 950 hPa share their weight in ln p with neighbours.'''
        weights = temperature.layer_weights(WB2_LEVELS, 750.0, 950.0)

        top = np.log(750.0 / 700.0) / np.log(850.0 / 700.0)
        bottom = np.log(950.0 / 925.0) / np.log(1000.0 / 925.0)
        expected = np.zeros(WB2_LEVELS.size)
        # Trapezoid over 750, 850, 925, 950: 50, 87.5, 50, 12.5 of 200.
        expected[9] = 0.25 * (1.0 - top)
        expected[10] = 87.5 / 200.0 + 0.25 * top
        expected[11] = 0.25 + 0.0625 * (1.0 - bottom)
        expected[12] = 0.0625 * bottom
        np.testing.assert_allclose(weights, expected, atol=1.0e-12)
        assert weights.sum() == pytest.approx(1.0)

    def test_layer_weights_follow_the_level_order(self) -> None:
        r'''Levels stored bottom up get the same weights, reordered.'''
        weights = temperature.layer_weights(WB2_LEVELS[::-1], 750.0, 950.0)

        np.testing.assert_allclose(
            weights[::-1],
            temperature.layer_weights(WB2_LEVELS, 750.0, 950.0),
        )

    def test_layer_field_is_the_weighted_sum(self) -> None:
        r'''The layer mean of a packed state sums the weighted levels.'''
        state = _make_states(1)[0]
        weights = temperature.layer_weights([500.0, 600.0, 700.0], 500.0,
                                            700.0)

        field = temperature.layer_field(
            state, ["geopotential", "temperature",
                    "u_component_of_wind"],
            np.array([500.0, 600.0, 700.0]), weights,
        )

        assert field.shape == (LONGITUDE.size, LATITUDE.size)
        np.testing.assert_allclose(field, 262.5)

    def test_daily_fields_sample_z500_and_layers(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Daily Z500 and layer means come per lead day from the states.'''
        monkeypatch.setattr(temperature.blocking, "sample_lead_days",
                            _sample_every_day)
        levels = np.array([500.0, 600.0, 700.0])
        weights = {"t_mid": temperature.layer_weights(levels, 500.0,
                                                      700.0)}

        daily = temperature.daily_fields(
            _make_states(), ["geopotential", "temperature",
                             "u_component_of_wind"], levels,
            weights, INIT, _run_args(), "gpm", LONGITUDE, LATITUDE,
        )

        assert daily["t_mid"].dims[0] == "lead"
        assert daily["lead"].values.tolist() == [0, 1]
        np.testing.assert_allclose(daily["t_mid"].sel(lead=1), 266.5)
        np.testing.assert_allclose(daily["z500"].sel(lead=0), 5500.0)

    def test_daily_profile_daily_mean_preserves_pressure_levels(self) -> None:
        r'''Daily means reuse the 2-D sampler independently at every level.'''
        states = _make_states(8)
        values = np.stack([state[1] for state in states])
        times = INIT + pd.to_timedelta(np.arange(8) * 6, unit="h")
        run_args = _run_args()
        run_args.lead_sampling = "daily-mean"

        daily = temperature._daily_profile(
            values, times, np.array([500.0, 600.0, 700.0]),
            LONGITUDE, LATITUDE, INIT, run_args,
        )

        assert daily.dims == ("lead", "level", "latitude", "longitude")
        assert daily["lead"].values.tolist() == [0, 1]
        np.testing.assert_allclose(
            daily.sel(lead=0).isel(latitude=0, longitude=0),
            [251.5, 261.5, 281.5],
        )
        np.testing.assert_allclose(
            daily.sel(lead=1).isel(latitude=0, longitude=0),
            [255.5, 265.5, 285.5],
        )

    def test_full_profile_accepts_extremes_outside_layer_mean_range(
            self,
    ) -> None:
        r'''High-level and near-surface T are not checked as layer means.'''
        levels = np.array([50.0, 500.0, 600.0, 700.0, 1000.0])
        profile = np.array([181.1, 250.0, 260.0, 280.0, 369.2])
        states = []
        for _ in range(5):
            state = np.zeros((3, levels.size, LONGITUDE.size,
                              LATITUDE.size))
            state[0] = 5500.0
            state[1] = profile[:, None, None]
            state[2] = 10.0
            states.append(state)
        weights = {
            "t_mid": temperature.layer_weights(levels, 500.0, 700.0),
        }

        daily = temperature.daily_fields(
            states, ["geopotential", "temperature",
                     "u_component_of_wind"], levels, weights, INIT,
            _run_args(), "gpm", LONGITUDE, LATITUDE,
        )

        assert float(daily["temperature_profile"].min()) == pytest.approx(
            181.1,
        )
        assert float(daily["temperature_profile"].max()) == pytest.approx(
            369.2,
        )
        np.testing.assert_allclose(daily["t_mid"], 262.5)

    def test_pressure_profile_reads_every_level_by_variable_name(self) -> None:
        r'''Full profiles preserve level order and the horizontal grid.'''
        profile = temperature.pressure_profile(
            _make_states(1)[0],
            ["geopotential", "temperature", "u_component_of_wind"],
            np.array([500.0, 600.0, 700.0]), "u_component_of_wind",
        )

        assert profile.shape == (3, LONGITUDE.size, LATITUDE.size)
        np.testing.assert_allclose(profile[:, 0, 0], [10.0, 20.0, 30.0])

    def test_maximum_gamma_source_is_selected_numerically(self) -> None:
        r'''The profile figure uses only the largest selected gamma.'''
        source, gamma = temperature.maximum_gamma_source({
            "swap,gamma=0.01": 0.01,
            "swap,gamma=0.1": 0.1,
            "swap,gamma=0.05": 0.05,
        })

        assert source == "swap,gamma=0.1"
        assert gamma == pytest.approx(0.1)

    def test_vertical_sections_average_requested_longitudes_and_gradient(
            self,
    ) -> None:
        r'''Sections use 60 W-120 E and d(delta T)/dy in K per 1000 km.'''
        latitude = np.array([-30.0, 0.0, 30.0, 60.0, 90.0])
        longitude = np.array([-120.0, -60.0, 0.0, 120.0, 180.0])
        levels = np.array([500.0, 1000.0])
        shape = (2, latitude.size, longitude.size)
        lat_grid = latitude[None, :, None]
        lon_grid = longitude[None, None, :]
        response = xr.Dataset(
            {
                "delta_temperature": (
                    ("level", "latitude", "longitude"),
                    np.broadcast_to(2.0 * lat_grid + lon_grid / 100.0,
                                    shape),
                ),
                "delta_u": (
                    ("level", "latitude", "longitude"),
                    np.broadcast_to(lat_grid - lon_grid / 10.0, shape),
                ),
            },
            coords={"level": levels, "latitude": latitude,
                    "longitude": longitude},
        )

        section = temperature.vertical_section_fields(
            response, longitudes=(-60.0, 120.0),
        )

        assert section["latitude"].values.tolist() == [0.0, 30.0, 60.0,
                                                        90.0]
        # Included longitudes are -60, 0 and 120; their mean is 20 degrees.
        np.testing.assert_allclose(
            section["delta_temperature"].isel(level=0),
            2.0 * section["latitude"] + 0.2,
        )
        km_per_degree = np.pi * 6371.0 / 180.0
        np.testing.assert_allclose(
            section["temperature_gradient"], 2.0 * 1000.0 / km_per_degree,
        )
        assert section["temperature_gradient"].attrs["units"] == (
            "K (1000 km)-1"
        )

    def test_temperature_gradient_contours_are_spaced_by_one_per_1000_km(
            self,
    ) -> None:
        r'''Shared non-zero contours use 1 K per 1000 km.'''
        gradient = xr.DataArray(np.linspace(-2.6, 2.6, 101))

        levels = temperature._gradient_contour_levels([gradient])

        np.testing.assert_allclose(
            levels, [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], atol=1.0e-12,
        )

    def test_profile_differences_subtract_original_at_every_level(self) -> None:
        r'''Maximum-gamma full profiles keep pressure and subtract original.'''
        response = temperature.profile_differences(_make_fields(), STEERED)

        assert response["delta_temperature"].dims == (
            "init", "lead", "level", "latitude", "longitude",
        )
        np.testing.assert_allclose(response["delta_temperature"], 1.0)
        np.testing.assert_allclose(response["delta_u"], 2.0)

    def test_vertical_profile_plot_is_two_by_four_with_log_pressure(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Four leads share two response rows with pressure decreasing up.'''
        figure = _draw_profile(tmp_path)
        try:
            panels = figure.axes[:8]
            assert len(figure.axes) == 10
            assert [axis.get_title(loc="left") for axis in panels[:4]] == [
                "Day +1", "Day +3", "Day +5", "Day +7",
            ]
            assert all(axis.get_yscale() == "log" for axis in panels)
            assert all(axis.yaxis_inverted() for axis in panels)
            assert (tmp_path / "profiles.png").is_file()
        finally:
            plt.close(figure)

    def test_differences_subtract_the_original(self) -> None:
        r'''dT is steered minus original, longitudes in -180 ... 180.'''
        differences = temperature.temperature_differences(
            _make_fields(), temperature.DEFAULT_LAYERS,
        )

        assert differences["steered"].values.tolist() == [STEERED]
        assert float(differences["longitude"].max()) < 180.0
        np.testing.assert_allclose(differences["dt_lower"].values, 1.5)

    def test_difference_scale_labels_lie_on_bin_edges(self) -> None:
        r'''Five symmetric labels, every one a bin edge, cover the data.'''
        field = xr.DataArray(
            np.linspace(-1.2, 1.7, LATITUDE.size * LONGITUDE.size).reshape(
                LATITUDE.size, LONGITUDE.size,
            ),
            dims=("latitude", "longitude"),
            coords={"latitude": LATITUDE, "longitude": LONGITUDE - 180.0},
        )

        levels, ticks = temperature.difference_scale([field], maps.REGION)

        assert len(ticks) == 5
        assert ticks[0] == pytest.approx(-ticks[-1])
        np.testing.assert_allclose(
            levels[::temperature.BINS_PER_TICK], ticks,
        )
        assert ticks[-1] >= 1.0

    def test_layout_keeps_gamma_blocks_apart(self) -> None:
        r'''Two gammas are further apart than the rows of one gamma.'''
        layout = temperature._layout(maps.REGION, 2, 2, 4)

        height = layout["map_height"]
        upper, lower = layout["maps"][0]
        inside = upper[0][1] - (lower[0][1] + height)
        between = layout["blocks"][0][0] - layout["blocks"][1][1]
        assert inside == pytest.approx(temperature.GAPS_IN[1])
        assert between == pytest.approx(temperature.GAPS_IN[2])
        assert between > inside

    def test_gamma_label_is_centred_on_its_two_rows(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The gamma sits midway between its layer rows, left of them.'''
        figure = _draw(tmp_path)
        try:
            layout = temperature._layout(maps.REGION, 1, 2, 2)
            size = layout["size"]
            texts = {text.get_text(): text for text in figure.texts}
            gamma_x, gamma_y = texts["γ = 0.01"].get_position()
            centres = [(box[0][1] + 0.5 * box[0][3]) / size[1]
                       for box in layout["maps"][0]]

            assert gamma_y == pytest.approx(np.mean(centres))
            for name, centre in zip(ROW_LABELS, centres):
                layer_x, layer_y = texts[ROW_LABELS[name]].get_position()
                assert layer_y == pytest.approx(centre)
                assert gamma_x < layer_x
            assert (tmp_path / "maps.png").is_file()
        finally:
            plt.close(figure)

    def test_bracket_spans_the_gamma_block(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''One bracket joins the gamma label to both of its rows.'''
        figure = _draw(tmp_path)
        try:
            layout = temperature._layout(maps.REGION, 1, 2, 2)
            size = layout["size"]
            (bracket,) = figure.artists
            low, high = layout["blocks"][0]

            np.testing.assert_allclose(
                [min(bracket.get_ydata()), max(bracket.get_ydata())],
                [low / size[1], high / size[1]],
            )
            assert min(bracket.get_xdata()) == pytest.approx(
                (temperature.LEFT_IN - temperature.BRACKET_X_IN) / size[0],
            )
        finally:
            plt.close(figure)

    def test_colour_bar_ticks_only_at_labels(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The bar is labelled on bin edges, without minor ticks.'''
        figure = _draw(tmp_path)
        try:
            bar = figure.axes[-1]
            ticks = np.asarray(bar.get_yticks())

            assert len(ticks) == 5
            assert ticks[0] == pytest.approx(-ticks[-1])
            assert len(bar.yaxis.get_minorticklocs()) == 0
        finally:
            plt.close(figure)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestTemperatureResponseErrors:
    r'''Unusable layers, temperatures, options and saved fields.'''

    def test_layer_beyond_the_levels_is_not_extrapolated(self) -> None:
        r'''A bound outside the levels raises instead of extrapolating.'''
        with pytest.raises(ValueError, match="beyond the levels"):
            temperature.layer_weights([500.0, 600.0, 700.0], 450.0, 700.0)

    def test_layer_top_must_lie_above_its_bottom(self) -> None:
        r'''A layer whose top is below its bottom raises.'''
        with pytest.raises(ValueError, match="top must lie above"):
            temperature.layer_weights(WB2_LEVELS, 950.0, 750.0)

    def test_celsius_temperatures_are_rejected(self) -> None:
        r'''Layer means in degrees C are not taken as K.'''
        with pytest.raises(ValueError, match="plausible"):
            temperature._validate_temperature("t_lower",
                                              np.array([-5.0, 20.0]))

    def test_missing_temperatures_are_rejected(self) -> None:
        r'''A NaN layer mean raises.'''
        with pytest.raises(ValueError, match="not finite"):
            temperature._validate_temperature("t_mid",
                                              np.array([250.0, np.nan]))

    def test_inverted_layer_option_is_rejected(self) -> None:
        r'''main refuses a lower layer given bottom first.'''
        with pytest.raises(ValueError, match="--lower-layer"):
            temperature.main(["--lower-layer", "950", "750"])

    def test_replot_without_saved_fields_raises(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''--replot needs the fields of an earlier run.'''
        run_dir = _create_run(tmp_path / "run")

        with pytest.raises(FileNotFoundError, match="run without"):
            temperature.main(["--run-dir", str(run_dir), "--output-dir",
                              str(tmp_path / "out"), "--replot"])

    def test_saved_fields_of_other_layers_are_not_reused(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Saved fields of other layer bounds raise on --replot.'''
        path = tmp_path / temperature.FIELD_FILE
        _make_fields().to_netcdf(path)

        with pytest.raises(FileNotFoundError, match="layers"):
            temperature._load_fields(
                path, [INIT], {STEERED: 0.01},
                {"t_lower": (700.0, 950.0), "t_mid": (500.0, 700.0)},
            )

    def test_old_saved_fields_without_profiles_are_not_reused(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''--replot requires full-level temperature and zonal wind fields.'''
        path = tmp_path / temperature.FIELD_FILE
        _make_fields().drop_vars(
            ["temperature_profile", "u_profile"],
        ).to_netcdf(path)

        with pytest.raises(FileNotFoundError, match="full-level"):
            temperature._load_fields(
                path, [INIT], {STEERED: 0.01}, temperature.DEFAULT_LAYERS,
            )

    def test_figure_needs_a_lead_day(self, tmp_path: pathlib.Path) -> None:
        r'''No lead day to draw raises.'''
        differences = temperature.temperature_differences(
            _make_fields(), temperature.DEFAULT_LAYERS,
        )

        with pytest.raises(ValueError, match="lead day"):
            temperature.plot_difference_maps(
                differences.sel(init=INIT), {STEERED: "γ"}, ROW_LABELS, [],
                maps.REGION, None, "t", tmp_path / "maps.png",
            )

    def test_map_days_outside_the_leads_raise(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Map days the fields do not hold raise before drawing.'''
        with pytest.raises(ValueError, match="No --map-days"):
            _main(tmp_path, monkeypatch, "--map-days", "9")


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestTemperatureResponseEdgeCases:
    r'''Bounds on levels and saved bounds of another shape.'''

    def test_bounds_on_levels_take_those_levels_alone(self) -> None:
        r'''Layer bounds on model levels need no interpolation.'''
        weights = temperature.layer_weights([500.0, 600.0, 700.0, 850.0],
                                            600.0, 850.0)

        np.testing.assert_allclose(weights, [0.0, 0.2, 0.5, 0.3])

    def test_saved_bounds_of_another_shape_differ(self) -> None:
        r'''A single saved value is no pair of layer bounds.'''
        assert not temperature._same_bounds([750.0], (750.0, 950.0))
