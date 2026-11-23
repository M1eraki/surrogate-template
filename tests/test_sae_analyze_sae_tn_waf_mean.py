# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/analyze_sae_tn_waf_mean.py.

The window of the time mean, the TN flux of the mean Z500, its
response and its contrast with the mean of the 6-hourly fluxes, the
regional means, the shared scales and the map figure.
'''

# System modules
import argparse
from pathlib import Path

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import analyze_sae_tn_waf as waf
from evaluation.sae import analyze_sae_tn_waf_mean as mean_waf


LATITUDE = np.linspace(-87.1875, 87.1875, 32)
LONGITUDE = np.arange(64) * 5.625
INIT = pd.Timestamp("2021-05-29")
N_STATES = 29
STEERED = "swap,gamma=0.1"
SOURCES = [waf.ANALYSIS, waf.ORIGINAL, STEERED]
DIMS = ("init", "source", "time", "latitude", "longitude")


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_args(**overrides: object) -> argparse.Namespace:
    r'''Flux options of ``mean_fields`` and the figure options.'''
    values = {"min_wind": 0.0, "band_lats": [20.0, 80.0],
              "boundary": "nan", "mean_hours": [6, 168],
              "map_region": [-80.0, 120.0, 20.0, 80.0], "dpi": 20,
              "arrow_key_in": 0.25}
    values.update(overrides)
    return argparse.Namespace(**values)


def _make_data(
        shift_deg: float = 0.0,
        steered_offset: float = 20.0,
) -> tuple[xr.DataArray, xr.Dataset]:
    r'''Z500 of three sources and a flat south-westerly background.

    A wavenumber-3 wave of 80 m moving east by ``shift_deg`` every 6 h;
    the steered forecast adds a wavenumber-2 wave of ``steered_offset``.
    Every Z' is separable, a(phi) h(lambda), so B = psi_l psi_p - psi
    psi_lp is zero up to rounding: Vbar != 0 gives Wy the term Vbar C,
    so Wy is a signal, not rounding noise, in the comparisons.
    '''
    leads = np.arange(N_STATES) * 6
    phi, lam = np.meshgrid(np.radians(LATITUDE), np.radians(LONGITUDE),
                           indexing="ij")
    weight = np.cos(phi) ** 2
    states = np.stack([
        5600.0 + 80.0 * weight * np.cos(3.0 * (lam - np.radians(
            shift_deg * step)))
        for step in range(N_STATES)
    ])
    steered = states + steered_offset * weight * np.sin(2.0 * lam)
    times = pd.to_timedelta(leads, unit="h")
    valid = INIT + times
    z500 = xr.DataArray(
        np.stack([states, states, steered])[None], dims=DIMS,
        coords={"init": [INIT], "source": SOURCES, "time": times,
                "latitude": LATITUDE, "longitude": LONGITUDE,
                "lead_hours": ("time", leads),
                "valid_time": (("init", "time"), valid.values[None])},
        name="z500",
    )
    shape = (1, N_STATES, LATITUDE.size, LONGITUDE.size)
    grid = {"dims": ("init", "time", "latitude", "longitude"),
            "coords": {"init": [INIT], "time": times,
                       "latitude": LATITUDE, "longitude": LONGITUDE}}
    background = xr.Dataset({
        name: xr.DataArray(np.full(shape, value), **grid)
        for name, value in (("z500_clim", 5600.0), ("u500_clim", 15.0),
                            ("v500_clim", 3.0))
    })
    return z500, background


def _make_fields(shift_deg: float = 0.0) -> xr.Dataset:
    r'''Fields of the default 7-day mean.'''
    z500, background = _make_data(shift_deg)
    return mean_waf.mean_fields(z500, background, [6, 168], _make_args())


def _scale(values: np.ndarray) -> float:
    r'''Largest finite magnitude, an absolute tolerance base.'''
    return float(np.nanmax(np.abs(values)))


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestTnWafMeanFunctional:
    r'''End-to-end behaviour of the time-mean flux.'''

    def test_mean_fields_of_a_steady_wave_equal_the_6hourly_flux(
            self,
    ) -> None:
        r'''A steady wave gives the flux of any single state.'''
        z500, background = _make_data()

        fields = mean_waf.mean_fields(z500, background, [6, 168],
                                      _make_args())

        single = waf.compute_waf_fields(z500.isel(time=[4]),
                                        background.isel(time=[4]),
                                        _make_args()).isel(time=0)
        for name in ("waf_x", "waf_y", "waf_divergence", "delta_waf_x"):
            expected = single[name].values
            np.testing.assert_allclose(fields[name].values, expected,
                                       rtol=1e-8,
                                       atol=1e-8 * _scale(expected))

    def test_mean_fields_drop_time_and_keep_sources(self) -> None:
        r'''The mean fields are (init, source, latitude, longitude).'''
        fields = _make_fields()

        assert fields["waf_x"].dims == ("init", "source", "latitude",
                                        "longitude")
        assert fields["weak_background_wind"].dims == ("init", "latitude",
                                                       "longitude")
        assert list(fields["source"].values) == SOURCES

    def test_flux_contrast_shows_cancelled_moving_wave(self) -> None:
        r'''A moving wave: the flux of the mean is far below the mean.'''
        z500, background = _make_data(shift_deg=7.5)
        args = _make_args()
        fields = mean_waf.mean_fields(z500, background, [6, 168], args)

        report = mean_waf.flux_contrast(z500, background, fields,
                                        [6, 168], args)

        part = report[waf.ORIGINAL]["waf_x"]
        assert part["rms_flux_of_mean"] < 0.1 * part[
            "rms_mean_of_6hourly_flux"]
        assert set(report) == set(SOURCES)

    def test_flux_contrast_of_a_steady_wave_is_zero(self) -> None:
        r'''A steady wave: the flux of the mean is the mean flux.'''
        z500, background = _make_data()
        args = _make_args()
        fields = mean_waf.mean_fields(z500, background, [6, 168], args)

        report = mean_waf.flux_contrast(z500, background, fields,
                                        [6, 168], args)

        for name in mean_waf.CONTRAST_FIELDS:
            assert report[STEERED][name][
                "relative_rms_difference"] == pytest.approx(0.0, abs=1e-8)

    def test_plot_maps_writes_the_figure_and_a_note(
            self,
            tmp_path: Path,
    ) -> None:
        r'''plot_maps draws four rows and appends its scales.'''
        fields = _make_fields()
        scales = mean_waf.map_scales(fields, [STEERED],
                                     (-80.0, 120.0, 20.0, 80.0))
        path = tmp_path / "maps.png"
        notes = []

        figure = mean_waf.plot_maps(fields.sel(init=INIT), STEERED, 0.1,
                                    scales, _make_args(), INIT, path, notes)

        assert path.is_file()
        assert len(notes) == 1 and "0.25 in" in notes[0]
        # Only the title: no caption below the maps.
        assert len(figure.texts) == 1
        plt.close(figure)

    def test_plot_maps_draws_no_contour(self, tmp_path: Path) -> None:
        r'''Shading and arrows only: no line contour on any map.'''
        fields = _make_fields()
        scales = mean_waf.map_scales(fields, [STEERED],
                                     (-80.0, 120.0, 20.0, 80.0))

        figure = mean_waf.plot_maps(fields.sel(init=INIT), STEERED, 0.1,
                                    scales, _make_args(), INIT,
                                    tmp_path / "maps.png", [])

        lines = [child for axis in figure.axes
                 for child in axis.collections
                 if getattr(child, "filled", True) is False]
        assert lines == []
        plt.close(figure)

    def test_map_figure_bars_are_equally_wide(self) -> None:
        r'''The bar of rows 1-3 and of the last row share their width.'''
        figure, axes, bars = mean_waf._map_figure(
            4, (-80.0, 120.0, 20.0, 80.0))

        for name in ("z", "div"):
            tall = bars[name].get_position()
            short = bars["delta_" + name].get_position()
            assert tall.width == pytest.approx(short.width)
            assert tall.x0 == pytest.approx(short.x0)
            assert tall.height > 2.5 * short.height
        assert axes.shape == (4, 2)
        plt.close(figure)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestTnWafMeanUnittest:
    r'''Isolated logic of the window, response, table and scales.'''

    def test_window_indices_default_leaves_out_the_initial_state(
            self,
    ) -> None:
        r'''The default window holds the 28 states after step 0.'''
        keep = mean_waf.window_indices(np.arange(N_STATES) * 6, [6, 168])

        np.testing.assert_array_equal(keep, np.arange(1, N_STATES))

    def test_check_response_accepts_the_mean_fields(self) -> None:
        r'''The responses of the mean fields are as defined.'''
        report = mean_waf.check_response(_make_fields())

        assert report["original_minus_original"] == "exactly zero"

    def test_regional_table_has_a_row_per_region_and_source(self) -> None:
        r'''3 regions x 3 sources; gamma only for the steered source.'''
        table = mean_waf.regional_table(_make_fields(), {STEERED: 0.1})

        assert len(table) == 3 * len(SOURCES)
        steered = table[table["source"] == STEERED]
        assert steered["gamma"].tolist() == [0.1, 0.1, 0.1]
        assert table[table["source"] == waf.ANALYSIS]["gamma"].isna().all()

    def test_regional_table_response_of_original_is_zero(self) -> None:
        r'''The original's steered - original means are zero.'''
        table = mean_waf.regional_table(_make_fields(), {STEERED: 0.1})

        original = table[table["source"] == waf.ORIGINAL]
        np.testing.assert_allclose(
            original["delta_mean_waf_convergence"].to_numpy(float), 0.0)

    def test_map_scales_are_positive(self) -> None:
        r'''Every colour and arrow scale is a positive number.'''
        scales = mean_waf.map_scales(_make_fields(), [STEERED],
                                     (-80.0, 120.0, 20.0, 80.0))

        assert set(scales) == {"z500_prime", "delta_z500",
                               "waf_divergence", "delta_waf_divergence",
                               "waf_key", "delta_waf_key"}
        assert all(value > 0.0 for value in scales.values())

    def test_arrow_speed_rounds_the_percentile_up(self) -> None:
        r'''The reference speed is the next 1, 2 or 5 x 10^n.'''
        assert mean_waf._arrow_speed(np.full(10, 23.0)) == 50.0
        assert mean_waf._arrow_speed(np.full(10, 170.0)) == 200.0
        assert mean_waf._arrow_speed(np.full(10, 20.0)) == 20.0
        assert mean_waf._arrow_speed(np.full(10, 600.0)) == 1000.0

    def test_map_scales_arrow_keys_cover_the_drawn_speeds(self) -> None:
        r'''The 98th-percentile speed is at most the reference speed.'''
        fields = _make_fields()

        scales = mean_waf.map_scales(fields, [STEERED],
                                     (-80.0, 120.0, 20.0, 80.0))

        speed = waf._region(np.hypot(fields["waf_x"], fields["waf_y"]),
                            (-80.0, 120.0, 20.0, 80.0)).values
        assert np.nanpercentile(speed, 98.0) <= scales["waf_key"] * (
            1.0 + 1e-9)

    def test_mean_days_counts_six_hours_per_state(self) -> None:
        r'''28 states of 6 h stand for 7 days.'''
        assert mean_waf._mean_days([6, 168]) == 7.0


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestTnWafMeanErrors:
    r'''Error conditions of the window, arguments and response.'''

    def test_window_indices_raise_on_a_missing_lead(self) -> None:
        r'''A lead absent from the window raises ValueError.'''
        leads = np.delete(np.arange(N_STATES) * 6, 3)

        with pytest.raises(ValueError, match="every 6-hourly lead"):
            mean_waf.window_indices(leads, [6, 168])

    def test_window_indices_raise_beyond_the_export(self) -> None:
        r'''An END after the last exported lead raises ValueError.'''
        with pytest.raises(ValueError, match="every 6-hourly lead"):
            mean_waf.window_indices(np.arange(N_STATES) * 6, [6, 192])

    def test_validate_args_reject_a_decreasing_window(self) -> None:
        r'''START after END raises ValueError.'''
        with pytest.raises(ValueError, match="START <= END"):
            mean_waf._validate_args(_make_args(mean_hours=[168, 6]))

    def test_validate_args_reject_hours_off_the_step(self) -> None:
        r'''Hours that are not multiples of 6 raise ValueError.'''
        with pytest.raises(ValueError, match="multiples"):
            mean_waf._validate_args(_make_args(mean_hours=[3, 168]))

    def test_validate_args_reject_a_reversed_map_region(self) -> None:
        r'''A map region with LON_MIN > LON_MAX raises ValueError.'''
        with pytest.raises(ValueError, match="map-region"):
            mean_waf._validate_args(_make_args(
                map_region=[120.0, -80.0, 20.0, 80.0]))

    def test_validate_args_reject_a_non_positive_arrow_length(self) -> None:
        r'''A zero --arrow-key-in raises ValueError.'''
        with pytest.raises(ValueError, match="arrow-key-in"):
            mean_waf._validate_args(_make_args(arrow_key_in=0.0))

    def test_check_response_raises_on_a_tampered_response(self) -> None:
        r'''A response that is not the difference of fluxes raises.'''
        fields = _make_fields()
        fields["delta_waf_x"] = fields["delta_waf_x"] * 2.0 + 1.0

        with pytest.raises(waf.WafCheckError, match="delta_waf_x"):
            mean_waf.check_response(fields)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestTnWafMeanEdgeCases:
    r'''Boundary values of the window and helpers.'''

    def test_single_lead_window_is_that_state(self) -> None:
        r'''START == END gives the flux of that state.'''
        z500, background = _make_data(shift_deg=7.5)

        fields = mean_waf.mean_fields(z500, background, [48, 48],
                                      _make_args())

        single = waf.compute_waf_fields(z500.isel(time=[8]),
                                        background.isel(time=[8]),
                                        _make_args()).isel(time=0)
        expected = single["waf_y"].values
        np.testing.assert_allclose(fields["waf_y"].values, expected,
                                   rtol=1e-10,
                                   atol=1e-10 * _scale(expected))

    def test_arrow_speed_without_finite_values_is_one(self) -> None:
        r'''No finite speed gives a reference speed of 1.'''
        assert mean_waf._arrow_speed(np.array([np.nan])) == 1.0

    def test_number_and_rms_handle_missing_values(self) -> None:
        r'''NaN becomes None; the RMS skips NaN.'''
        assert mean_waf._number(float("nan")) is None
        assert np.isnan(mean_waf._rms(np.array([np.nan])))
        assert mean_waf._rms(np.array([3.0, -4.0, np.nan])) == (
            pytest.approx(np.sqrt(12.5)))

    def test_parser_defaults(self) -> None:
        r'''Default window, top-10 features and zero wind threshold.'''
        args = mean_waf.build_parser().parse_args([])

        assert args.mean_hours == [6, 168]
        assert args.n_top == 10
        assert args.min_westerly == 0.0
        assert args.stencil == "nested"
        assert args.anomaly_filter == "none"
        assert args.clim_sampling == "daily"
        assert args.arrow_key_in == 0.25
