# -*- coding: utf-8 -*-
r'''Tests for evaluation/plot_climatology_mean_fields.py.

Covers the time mean of the packed climatology, unit conversion, the
per-level colour scales and both figures.
'''

# System modules
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

# Internal modules
from evaluation import plot_climatology_mean_fields as clim


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_climatology() -> xr.Dataset:
    r'''Packed climatology: value = 100 * level index + hour + day.'''
    hours = np.array([0, 6, 12, 18])
    days = np.arange(1, 4)
    levels = np.array([500, 850, 1000])
    values = (
        100.0 * np.arange(3)[None, None, None, :, None, None]
        + hours[None, :, None, None, None, None]
        + days[None, None, :, None, None, None]
    ) * np.ones((2, 1, 1, 1, 4, 2))
    return xr.Dataset(
        {"climatology": (
            ("var_name", "hour", "dayofyear", "level", "longitude",
             "latitude"),
            values,
        )},
        coords={
            "var_name": ["geopotential", "2m_temperature"],
            "hour": hours, "dayofyear": days, "level": levels,
            "longitude": np.arange(4) * 90.0,
            "latitude": np.array([-45.0, 45.0]),
        },
    )


def _make_yearly_climatology() -> xr.Dataset:
    r'''Packed climatology over 366 days: value = month + 100 * level.'''
    days = np.arange(1, 367)
    months = (
        np.datetime64("2020-01-01") + (days - 1).astype("timedelta64[D]")
    ).astype("datetime64[M]").astype(int) % 12 + 1
    levels = np.array([500, 850])
    values = (
        months[None, None, :, None, None, None]
        + 100.0 * np.arange(2)[None, None, None, :, None, None]
    ) * np.ones((2, 2, 1, 1, 4, 2))
    return xr.Dataset(
        {"climatology": (
            ("var_name", "hour", "dayofyear", "level", "longitude",
             "latitude"),
            values,
        )},
        coords={
            "var_name": ["temperature", "2m_temperature"],
            "hour": [0, 12], "dayofyear": days, "level": levels,
            "longitude": np.arange(4) * 90.0,
            "latitude": np.array([-45.0, 45.0]),
        },
    )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestClimatologyUnittest:
    r'''Isolated tests for averaging, units and colour scales.'''

    def test_time_mean_averages_hours_and_days(self) -> None:
        r'''Mean of hours 0-18 is 9 and of days 1-3 is 2.'''
        dataset = _make_climatology()

        level_mean = clim.time_mean_climatology(dataset, "geopotential")
        surface = clim.time_mean_climatology(dataset, "2m_temperature")

        assert level_mean.dims == ("level", "longitude", "latitude")
        np.testing.assert_allclose(
            level_mean[:, 0, 0], [11.0, 111.0, 211.0],
        )
        assert surface.dims == ("longitude", "latitude")
        np.testing.assert_allclose(surface, 11.0)
        assert "var_name" not in level_mean.coords

    def test_means_combine_into_one_dataset(self) -> None:
        r'''Level and surface means merge without coordinate clashes.'''
        dataset = _make_climatology()

        combined = xr.Dataset({
            name: clim.time_mean_climatology(dataset, name)
            for name in ("geopotential", "2m_temperature")
        })

        assert set(combined.data_vars) == {"geopotential", "2m_temperature"}

    def test_temperature_and_wind_are_symmetric_about_zero(self) -> None:
        r'''T, T2m and every wind component use a zero-centred scale.'''
        for variable in (
                "temperature", "2m_temperature", "u_component_of_wind",
                "v_component_of_wind", "vertical_velocity",
                "10m_u_component_of_wind", "10m_v_component_of_wind",
        ):
            assert clim.DISPLAY[variable][5], variable
        norm = clim.color_norm(np.array([-60.0, 25.0]), True)
        assert (norm.vmin, norm.vcenter, norm.vmax) == (-60.0, 0.0, 60.0)

    def test_temperature_single_sign_uses_one_hue(self) -> None:
        r'''Below 0 degC Blues_r, above Oranges, crossing 0 RdBu_r.'''
        cold_cmap, cold = clim.panel_style(
            np.array([-60.0, -40.0]), "temperature",
        )
        warm_cmap, warm = clim.panel_style(
            np.array([5.0, 30.0]), "2m_temperature",
        )
        mixed_cmap, mixed = clim.panel_style(
            np.array([-10.0, 25.0]), "temperature",
        )

        assert (cold_cmap, cold.vmin, cold.vmax) == ("Blues_r", -60.0, -40.0)
        assert (warm_cmap, warm.vmin, warm.vmax) == ("Oranges", 5.0, 30.0)
        assert (mixed_cmap, mixed.vmin, mixed.vmax) == ("RdBu_r", -25.0,
                                                        25.0)

    def test_negative_wind_stays_diverging(self) -> None:
        r'''The single-hue rule is for temperature only.'''
        cmap, norm = clim.panel_style(
            np.array([-8.0, -2.0]), "u_component_of_wind",
        )

        assert (cmap, norm.vmin, norm.vmax) == ("RdBu_r", -8.0, 8.0)

    def test_level_scale_gives_every_level_its_style(self) -> None:
        r'''Every level gets its own range and, for T, its own colormap.'''
        values = np.array([[[1.0, 3.0]], [[-4.0, 2.0]]])

        _, styles, shared = clim.level_fields(
            values, np.zeros(2), "geopotential", "level",
        )
        _, wind_styles, _ = clim.level_fields(
            values, np.zeros(2), "u_component_of_wind", "level",
        )
        _, temperature_styles, _ = clim.level_fields(
            np.array([[[-60.0, -40.0]], [[-5.0, 10.0]]]), np.zeros(2),
            "temperature", "level",
        )

        assert not shared
        assert [(norm.vmin, norm.vmax) for _, norm in styles] == [
            (1.0, 3.0), (-4.0, 2.0),
        ]
        assert (wind_styles[1][1].vmin, wind_styles[1][1].vmax) == (
            -4.0, 4.0,
        )
        assert [cmap for cmap, _ in temperature_styles] == [
            "Blues_r", "RdBu_r",
        ]

    def test_shared_scale_covers_all_levels(self) -> None:
        r'''One style from the overall minimum to maximum.'''
        values = np.array([[[1.0, 3.0]], [[10.0, 20.0]]])

        fields, styles, shared = clim.level_fields(
            values, np.zeros(2), "geopotential", "shared",
        )

        assert shared
        assert all(
            (norm.vmin, norm.vmax) == (1.0, 20.0) for _, norm in styles
        )
        np.testing.assert_allclose(fields, values)

    def test_anomaly_scale_removes_each_level_mean(self) -> None:
        r'''Each level's area-weighted mean is zero after removal.'''
        values = np.array([[[1.0, 3.0]], [[10.0, 30.0]]])
        latitude = np.array([0.0, 60.0])

        fields, styles, shared = clim.level_fields(
            values, latitude, "geopotential", "anomaly",
        )

        assert shared
        for field in fields:
            assert clim.area_mean(field, latitude) == pytest.approx(0.0)
        assert styles[0][1].vmin == -styles[0][1].vmax

    def test_parse_field_reads_levels_and_surface_names(self) -> None:
        r'''z500 is geopotential at 500 hPa; t2m a surface field.'''
        assert clim.parse_field("z500") == ("geopotential", 500, "Z500")
        assert clim.parse_field("Q700") == (
            "specific_humidity", 700, "Q700",
        )
        assert clim.parse_field("mslp") == (
            "mean_sea_level_pressure", None, "MSLP",
        )

    def test_season_days_use_a_leap_year(self) -> None:
        r'''Day 60 is 29 Feb (DJF) and day 366 is 31 Dec (DJF).'''
        masks = clim.season_days(np.arange(1, 367))

        assert [int(mask.sum()) for mask in masks] == [91, 92, 92, 91]
        assert masks[0][59] and masks[0][365]
        assert masks[1][60]

    def test_seasonal_climatology_averages_each_season(self) -> None:
        r'''Each season averages its days' months, weighted by length.'''
        dataset = _make_yearly_climatology()

        level = clim.seasonal_climatology(dataset, "temperature", 850)
        surface = clim.seasonal_climatology(
            dataset, "2m_temperature", None,
        )

        expected = np.array([
            (31 * 1 + 29 * 2 + 31 * 12) / 91,
            (31 * 3 + 30 * 4 + 31 * 5) / 92,
            (30 * 6 + 31 * 7 + 31 * 8) / 92,
            (30 * 9 + 31 * 10 + 30 * 11) / 91,
        ])
        assert level.shape == (4, 4, 2)
        np.testing.assert_allclose(level[:, 0, 0], expected + 100.0)
        np.testing.assert_allclose(surface[:, 0, 0], expected)

    def test_zonal_anomaly_removes_each_latitude_mean(self) -> None:
        r'''Every latitude averages to zero along longitude afterwards.'''
        rng = np.random.default_rng(seed=19921225)
        values = rng.normal(size=(3, 8, 4)) + np.arange(4.0)[None, None]

        anomaly = clim.zonal_anomaly(values)

        np.testing.assert_allclose(anomaly.mean(axis=1), 0.0, atol=1e-12)
        np.testing.assert_allclose(
            values - anomaly,
            np.broadcast_to(values.mean(axis=1, keepdims=True), (3, 8, 4)),
        )

    def test_zonal_anomaly_of_a_zonal_field_is_zero(self) -> None:
        r'''A field depending on latitude only has no zonal anomaly.'''
        values = np.tile(np.array([250.0, 280.0, 300.0]), (8, 1))

        np.testing.assert_allclose(clim.zonal_anomaly(values), 0.0)

    def test_zonal_scale_is_symmetric_per_level(self) -> None:
        r'''Zonal anomalies get a diverging map and own symmetric norm.'''
        values = np.array([[[1.0, 0.0], [3.0, 0.0]],
                           [[10.0, 5.0], [30.0, 1.0]]])

        fields, styles, shared = clim.level_fields(
            values, np.zeros(2), "geopotential", "zonal",
        )

        assert not shared
        np.testing.assert_allclose(fields[0], [[-1.0, 0.0], [1.0, 0.0]])
        assert [cmap for cmap, _ in styles] == [clim.ZONAL_CMAP] * 2
        assert [(norm.vmin, norm.vmax) for _, norm in styles] == [
            (-1.0, 1.0), (-10.0, 10.0),
        ]


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestClimatologyFunctional:
    r'''Figure-level tests.'''

    def test_level_panels_one_map_per_level_1000_first(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''1000 hPa first, then upwards; own bars; spare axes removed.'''
        rng = np.random.default_rng(seed=19921225)
        values = rng.random((3, 8, 4))

        figure = clim.plot_level_panels(
            values, np.array([500, 1000, 850]), np.arange(8) * 45.0,
            np.linspace(-67.5, 67.5, 4), "geopotential",
            tmp_path / "z.png", columns=2, dpi=40,
        )

        titles = [axis.get_title(loc="left") for axis in figure.axes[:3]]
        assert titles == ["(a) 1000 hPa", "(b) 850 hPa", "(c) 500 hPa"]
        assert figure._suptitle is None
        # The title sits close above the maps: the first map starts
        # HEADER_IN plus its own title below the top edge.
        height = figure.get_size_inches()[1]
        assert figure.axes[0].get_position().y1 == pytest.approx(
            1.0 - (clim.HEADER_IN + clim.MAP_TITLE_IN) / height,
        )
        # Three maps and three colour bars; no empty fourth cell.
        assert len(figure.axes) == 6

    def test_level_bars_are_as_wide_as_their_maps(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Every bar spans exactly its map and sits below it.'''
        values = np.random.default_rng(seed=19921225).random((3, 8, 4))

        figure = clim.plot_level_panels(
            values, np.array([500, 850, 1000]), np.arange(8) * 45.0,
            np.linspace(-67.5, 67.5, 4), "geopotential",
            tmp_path / "z.png", columns=2, dpi=40,
        )

        maps, bars = figure.axes[:3], figure.axes[3:]
        for axis, bar in zip(maps, bars):
            map_box, bar_box = axis.get_position(), bar.get_position()
            assert bar_box.x0 == pytest.approx(map_box.x0)
            assert bar_box.width == pytest.approx(map_box.width)
            assert bar_box.y1 < map_box.y0
        plt.close(figure)
        assert (tmp_path / "z.png").exists()
        plt.close(figure)

    def test_shared_panels_have_one_colour_bar(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A shared scale draws a single bar for all levels.'''
        values = np.random.default_rng(seed=19921225).random((3, 8, 4))

        figure = clim.plot_level_panels(
            values, np.array([500, 850, 1000]), np.arange(8) * 45.0,
            np.linspace(-67.5, 67.5, 4), "temperature",
            tmp_path / "t.png", color_scale="shared", columns=3, dpi=40,
        )

        assert len(figure.axes) == 3 + 1
        plt.close(figure)

    def test_surface_panels_draw_four_maps(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Four surface fields give four titled maps.'''
        rng = np.random.default_rng(seed=19921225)
        fields = {
            name: rng.normal(size=(8, 4)) for name in clim.SURFACE_VARIABLES
        }

        figure = clim.plot_surface_panels(
            fields, np.arange(8) * 45.0, np.linspace(-67.5, 67.5, 4),
            tmp_path / "surface.png", dpi=40,
        )

        assert [axis.get_title(loc="left") for axis in figure.axes[:4]] == [
            "(a) T2m", "(b) MSLP", "(c) U10", "(d) V10",
        ]
        assert (tmp_path / "surface.png").exists()
        plt.close(figure)

    def test_zonal_surface_panels_draw_starred_anomalies(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''zonal=True titles X* and centres every bar on zero.'''
        rng = np.random.default_rng(seed=19921225)
        fields = {
            name: 100.0 + rng.normal(size=(8, 4))
            for name in clim.SURFACE_VARIABLES
        }

        figure = clim.plot_surface_panels(
            fields, np.arange(8) * 45.0, np.linspace(-67.5, 67.5, 4),
            tmp_path / "zonal.png", dpi=40, zonal=True,
        )

        assert [axis.get_title(loc="left") for axis in figure.axes[:4]] == [
            "(a) T2m*", "(b) MSLP*", "(c) U10*", "(d) V10*",
        ]
        bars = figure.axes[4:]
        assert all(
            bar._colorbar.vmin == pytest.approx(-bar._colorbar.vmax)
            for bar in bars
        )
        plt.close(figure)

    def test_zonal_level_panels_label_bars_with_star(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Zonal level maps keep one bar per level, labelled Z*.'''
        values = np.random.default_rng(seed=19921225).random((2, 8, 4))

        figure = clim.plot_level_panels(
            values, np.array([500, 850]), np.arange(8) * 45.0,
            np.linspace(-67.5, 67.5, 4), "geopotential",
            tmp_path / "z.png", color_scale="zonal", columns=2, dpi=40,
        )

        assert len(figure.axes) == 2 + 2
        assert figure.axes[2].get_xlabel() == "Z* [m]"
        assert figure._suptitle is None
        plt.close(figure)

    def test_seasonal_panels_one_row_per_field_one_bar_per_row(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Number all season panels; fields label rows on the left.'''
        rng = np.random.default_rng(seed=19921225)
        fields = [
            ("geopotential", "Z500", 5500.0 + rng.random((4, 8, 4))),
            ("temperature", "T850", rng.normal(size=(4, 8, 4))),
        ]

        figure = clim.plot_seasonal_panels(
            fields, np.arange(8) * 45.0, np.linspace(-67.5, 67.5, 4),
            tmp_path / "seasonal.png", dpi=40,
        )

        maps, bars = figure.axes[:8], figure.axes[8:]
        assert [axis.get_title(loc="left") for axis in maps] == [
            "(a) DJF", "(b) MAM", "(c) JJA", "(d) SON",
            "(e) DJF", "(f) MAM", "(g) JJA", "(h) SON",
        ]
        assert figure._suptitle is None
        row_labels = [
            [text.get_text() for text in maps[index].texts]
            for index in (0, 4)
        ]
        assert row_labels == [["Z500"], ["T850"]]
        assert maps[0].texts[0].get_position()[0] < 0.0
        assert len(bars) == 2
        assert bars[0].get_ylabel() == "Z500 [m]"
        first_row = [axis.get_position() for axis in maps[:4]]
        bar_box = bars[0].get_position()
        assert bar_box.y0 == pytest.approx(min(b.y0 for b in first_row))
        assert bar_box.y1 == pytest.approx(max(b.y1 for b in first_row))
        assert (tmp_path / "seasonal.png").exists()
        plt.close(figure)

    def test_main_draws_seasonal_figure_from_the_zarr(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The seasonal means are computed, cached and drawn.'''
        zarr_path = tmp_path / "clim.zarr"
        _make_yearly_climatology().to_zarr(zarr_path)

        clim.main([
            "--clim-path", str(zarr_path), "--output-dir", str(tmp_path),
            "--seasonal-fields", "t850", "t2m", "--no-zonal-anomaly",
            "--dpi", "30",
        ])

        assert (tmp_path / "seasonal_T850_T2m.png").exists()
        with xr.open_dataset(
                tmp_path / "climatology_seasonal_fields.nc",
        ) as saved:
            assert saved["T850"].dims == ("season", "longitude", "latitude")
            assert saved["season"].values.tolist() == [
                "DJF", "MAM", "JJA", "SON",
            ]

    def test_seasonal_cache_with_other_seasons_is_recomputed(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A cache of JFM ... OND is ignored and rewritten for DJF ....'''
        zarr_path = tmp_path / "clim.zarr"
        _make_yearly_climatology().to_zarr(zarr_path)
        cache = tmp_path / "climatology_seasonal_fields.nc"
        xr.Dataset(
            {"T850": (("season", "longitude", "latitude"),
                      np.zeros((4, 4, 2)))},
            coords={"season": ["JFM", "AMJ", "JAS", "OND"],
                    "longitude": np.arange(4) * 90.0,
                    "latitude": np.array([-45.0, 45.0])},
        ).to_netcdf(cache)

        fields, _, _ = clim._load_seasonal_fields(
            ["t850"], zarr_path, cache, from_mean=True,
        )

        np.testing.assert_allclose(
            fields[0][2][:, 0, 0],
            clim.to_display(
                clim.seasonal_climatology(
                    _make_yearly_climatology(), "temperature", 850,
                )[:, 0, 0],
                "temperature",
            ),
        )
        with xr.open_dataset(cache) as saved:
            assert saved["season"].values.tolist() == [
                "DJF", "MAM", "JJA", "SON",
            ]

    def test_main_redraws_zonal_figures_from_saved_means(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''--from-mean writes the zonal NetCDF and the zonal figures.'''
        clim_data = _make_climatology()
        means = {
            name: clim.time_mean_climatology(clim_data, name)
            for name in ("geopotential", "2m_temperature")
        }
        xr.Dataset(means).to_netcdf(tmp_path / "climatology_time_mean.nc")

        clim.main([
            "--from-mean", "--output-dir", str(tmp_path), "--dpi", "30",
            "--clim-path", str(tmp_path / "missing.zarr"),
        ])

        assert (tmp_path / "climatology_zonal_anomaly.nc").exists()
        assert (tmp_path / "Z_levels_zonal.png").exists()
        assert (tmp_path / "surface_variables_zonal_anomaly.png").exists()
        with xr.open_dataset(tmp_path / "climatology_zonal_anomaly.nc") as z:
            np.testing.assert_allclose(
                z["geopotential"].mean("longitude"), 0.0, atol=1e-9,
            )


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestClimatologyErrors:
    r'''Error condition tests.'''

    def test_unknown_variable_raises(self) -> None:
        r'''A variable outside var_name raises KeyError.'''
        with pytest.raises(KeyError, match="not in the climatology"):
            clim.time_mean_climatology(_make_climatology(), "ozone")

    def test_parse_field_rejects_unknown_names(self) -> None:
        r'''A name neither surface nor <short><level> raises.'''
        with pytest.raises(ValueError, match="Unknown field"):
            clim.parse_field("rh700")

    def test_seasonal_climatology_rejects_missing_level(self) -> None:
        r'''A level outside the climatology raises KeyError.'''
        with pytest.raises(KeyError, match="Level 300"):
            clim.seasonal_climatology(
                _make_yearly_climatology(), "temperature", 300,
            )

    def test_seasonal_panels_need_four_seasons(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A field with three maps raises ValueError.'''
        with pytest.raises(ValueError, match="not 4"):
            clim.plot_seasonal_panels(
                [("temperature", "T850", np.zeros((3, 8, 4)))],
                np.arange(8) * 45.0, np.linspace(-67.5, 67.5, 4),
                tmp_path / "s.png",
            )

    def test_unknown_colour_scale_raises(self) -> None:
        r'''An unknown colour scale raises ValueError.'''
        with pytest.raises(ValueError, match="colour scale"):
            clim.level_fields(
                np.ones((1, 2, 2)), np.zeros(2), "geopotential", "log",
            )
