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


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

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
