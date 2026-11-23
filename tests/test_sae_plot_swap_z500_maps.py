# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_swap_z500_maps.py.

Covers the lead-day anomaly, the colour scale of the raw, difference
and anomaly fields (shared with the jet difference maps), the display
grid of a region and of the globe, the row-by-lead map figure with its
one colour bar and the four figures of one swap initial time.
'''

# System modules
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import plot_swap_z500_maps as maps


LATITUDE = np.linspace(-87.1875, 87.1875, 32)
LONGITUDE = np.arange(64) * 5.625
INIT = pd.Timestamp("2020-01-31")


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_z500(n_leads: int = 3) -> xr.Dataset:
    r'''Daily Z500 of one initial time: analysis, original and a swap.'''
    rng = np.random.default_rng(19921225)
    shape = (1, n_leads, LATITUDE.size, LONGITUDE.size)
    base = 5500.0 + 50.0 * rng.normal(size=shape).astype(np.float32)
    coords = {"init": [INIT], "lead": np.arange(n_leads),
              "latitude": LATITUDE, "longitude": LONGITUDE}
    dims = ("init", "lead", "latitude", "longitude")
    return xr.Dataset({
        "analysis": (dims, base + 10.0),
        "original": (dims, base),
        "swap,gamma=0.1": (dims, base + 30.0),
    }, coords=coords)


def _make_climatology(value: float = 5500.0) -> xr.DataArray:
    r'''Day-of-year climatology equal to ``value`` plus the day number.'''
    days = np.arange(1, 367)
    data = value + days[:, None, None] * np.ones(
        (1, LATITUDE.size, LONGITUDE.size),
    )
    return xr.DataArray(
        data, dims=("dayofyear", "latitude", "longitude"),
        coords={"dayofyear": days, "latitude": LATITUDE,
                "longitude": LONGITUDE},
    )


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestSwapZ500MapsFunctional:
    r'''The four figures of one initial time.'''

    def test_plot_init_maps_writes_the_four_figures(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Raw, difference, regional and global anomaly maps are written.'''
        output = maps.plot_init_maps(
            _make_z500(), INIT, {"swap,gamma=0.1": "γ = 0.1"},
            _make_climatology(), "Init 2020-01-31", tmp_path / "init",
            [1, 2], box=(0.0, 60.0, 35.0, 85.0), dpi=30,
        )

        assert output == tmp_path / "init"
        for name in maps.FIGURE_NAMES.values():
            assert (output / name).is_file()


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestSwapZ500MapsUnittest:
    r'''Anomaly, levels, display grid and layout.'''

    def test_lead_anomaly_removes_the_day_of_year(self) -> None:
        r'''Lead l is compared with the climatology of init + l.'''
        field = _make_z500()["original"].sel(init=INIT) * 0.0 + 5500.0

        anomaly = maps.lead_anomaly(field, INIT, _make_climatology())

        assert anomaly.dims == ("lead", "latitude", "longitude")
        np.testing.assert_allclose(
            anomaly.isel(latitude=0, longitude=0).values, [-31, -32, -33],
        )

    def test_contour_levels_of_each_field(self) -> None:
        r'''Raw over 2-98 %, anomaly and difference symmetric, 5 labels.'''
        raw = maps.contour_levels([np.linspace(5410.0, 5590.0, 100)], "raw")
        anomaly = maps.contour_levels([np.array([-30.0, 50.0])], "anomaly")
        difference = maps.contour_levels([np.array([-3.0, 7.0])],
                                         "difference")

        np.testing.assert_allclose(np.diff(raw), np.diff(raw)[0])
        assert raw[0] <= 5420.0 and raw[-1] >= 5580.0
        assert maps.bar_ticks(raw).tolist() == [5400.0, 5450.0, 5500.0,
                                                5550.0, 5600.0]
        assert maps.bar_ticks(anomaly).tolist() == [-50.0, -25.0, 0.0,
                                                    25.0, 50.0]
        assert difference[0] == pytest.approx(-difference[-1])
        assert difference[-1] >= 6.9

    def test_display_field_closes_the_globe(self) -> None:
        r'''A global field runs from -180 to 180 E, refined.'''
        field = _make_z500()["original"].isel(init=0, lead=0)

        lon, lat, values = maps.display_field(field, maps.GLOBAL_REGION, 2)

        assert lon[0] == pytest.approx(-180.0)
        assert lon[-1] == pytest.approx(180.0)
        assert lat[0] == pytest.approx(-90.0)
        assert lat[-1] == pytest.approx(90.0)
        np.testing.assert_allclose(values[:, 0], values[:, -1])
        np.testing.assert_allclose(values[0], values[2])
        assert values.shape == (lat.size, lon.size)

    def test_display_field_keeps_a_margin(self) -> None:
        r'''A regional field covers the region with one cell to spare.'''
        field = _make_z500()["original"].isel(init=0, lead=0)

        lon, lat, _ = maps.display_field(field, maps.REGION)

        assert lon[0] < maps.REGION[0] and lon[-1] > maps.REGION[1]
        assert lat[0] < maps.REGION[2]
        # The 85 N border lies inside the grid, which ends at 87.19 N.
        assert lat[-1] > maps.REGION[3]

    def test_display_field_holds_a_border_beyond_the_grid(self) -> None:
        r'''A region beyond 87.19 N gets the last grid row at its edge.'''
        field = _make_z500()["original"].isel(init=0, lead=0)

        _, lat, _ = maps.display_field(field, (-40.0, 90.0, 20.0, 88.0))

        assert lat[-1] == pytest.approx(88.0)

    def test_difference_maps_share_one_bar(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''All rows share one bar, as tall as the rows, labelled round.'''
        # Exact 30 and 300 gpm differences: float32 Z500 would round.
        difference = xr.full_like(
            _make_z500()["original"].sel(init=INIT), 30.0, dtype=np.float64,
        )
        rows = {"γ = 0.1": difference, "γ = 1": 10.0 * difference}

        figure = maps.plot_z500_rows(
            rows, INIT, [1, 2], "difference", "t", tmp_path / "d.png",
            dpi=30,
        )
        plt.close(figure)

        panels, bars = figure.axes[:4], figure.axes[4:]
        assert len(bars) == 1
        for axis in panels:
            assert axis.get_aspect() == pytest.approx(
                maps._map_stretch(maps.REGION))
        # Placed positions: drawing may shrink a map to its aspect.
        placed = bars[0].get_position(original=True)
        positions = [axis.get_position(original=True) for axis in panels]
        assert placed.x0 > max(position.x1 for position in positions)
        assert placed.y0 == pytest.approx(min(p.y0 for p in positions))
        assert placed.y1 == pytest.approx(max(p.y1 for p in positions))
        # The 99th percentile of |difference| is the 300 gpm of γ = 1.
        np.testing.assert_allclose(bars[0].get_yticks(),
                                   [-300.0, -150.0, 0.0, 150.0, 300.0])
        assert len(bars[0].yaxis.get_minorticklocs()) == 0
        assert (tmp_path / "d.png").is_file()

    def test_column_titles_name_date_and_lead(self) -> None:
        r'''Columns are titled by date and lead.'''
        assert maps._column_titles(pd.Timestamp("2020-12-31"), [1, 2]) == [
            "01-01 (+1 d)", "01-02 (+2 d)",
        ]

    @pytest.mark.parametrize("region, expected", [
        (maps.REGION, [-40.0, 0.0, 40.0]),
        (maps.GLOBAL_REGION, [-90.0, 0.0, 90.0]),
    ])
    def test_lon_ticks_keep_labels_apart(
            self,
            region: tuple[float, float, float, float],
            expected: list[float],
    ) -> None:
        r'''Longitude labels stay apart and inside the print-size panels.'''
        lon_min, lon_max = region[:2]
        width = maps.PANEL_WIDTH_IN
        per_degree = width / (lon_max - lon_min)

        ticks = maps._lon_ticks(lon_min, lon_max, width)

        assert ticks == expected
        sizes = [
            maps.fmod._text_length_in(maps._lon_label(tick), maps.TICK_SIZE)
            for tick in ticks
        ]
        for left, right, size_left, size_right in zip(
                ticks, ticks[1:], sizes, sizes[1:]):
            assert ((right - left) * per_degree
                    >= (size_left + size_right) / 2.0
                    + maps.LON_LABEL_GAP_IN)
        for tick, size in zip(ticks, sizes):
            assert (min(tick - lon_min, lon_max - tick) * per_degree
                    >= size / 2.0)

    def test_lon_label_names_the_hemisphere(self) -> None:
        r'''Longitudes are labelled with degrees and E or W.'''
        assert [maps._lon_label(value) for value in (-120.0, 0.0, 60.0)] == [
            "120°W", "0°", "60°E",
        ]

    def test_round_scale_covers_the_range_with_round_labels(self) -> None:
        r'''Raw Z500 gets labels 200 gpm apart, fine 40 gpm bins.'''
        levels, ticks = maps.round_scale(5223.0, 5876.0)

        np.testing.assert_allclose(ticks, np.arange(5200.0, 6001.0, 200.0))
        np.testing.assert_allclose(np.diff(levels), 40.0)
        assert maps.BINS_PER_TICK == 5
        assert maps.tick_text(ticks[0]) == "5200"

    def test_round_scale_takes_the_bins_per_label(self) -> None:
        r'''The jet maps keep 2 bins per label on the same labels.'''
        coarse, coarse_ticks = maps.round_scale(-23.0, 23.0, 2)
        fine, fine_ticks = maps.round_scale(-23.0, 23.0)

        np.testing.assert_allclose(coarse_ticks, fine_ticks)
        assert (len(coarse), len(fine)) == (9, 21)
        np.testing.assert_allclose(maps.bar_ticks(coarse, 2), coarse_ticks)

    @pytest.mark.parametrize("field, values", [
        ("raw", np.linspace(5210.0, 5890.0, 50)),
        ("anomaly", np.linspace(-310.0, 250.0, 50)),
        ("difference", np.linspace(-37.0, 23.0, 50)),
    ])
    def test_bar_ticks_are_levels_on_bin_edges(
            self,
            field: str,
            values: np.ndarray,
    ) -> None:
        r'''Every colour-bar label is a level, so it marks a bin edge.'''
        levels = maps.contour_levels([values], field)

        ticks = maps.bar_ticks(levels)

        assert 3 <= len(ticks) <= maps.BAR_TICKS
        np.testing.assert_allclose(levels[::maps.BINS_PER_TICK], ticks)
        assert len(levels) - 1 == maps.BINS_PER_TICK * (len(ticks) - 1)
        np.testing.assert_allclose(np.diff(levels), np.diff(levels)[0])
        if field != "raw":
            assert ticks.tolist() == (-ticks[::-1]).tolist()

    def test_scale_cmap_avoids_the_darkest_colours(self) -> None:
        r'''Bins sample the lighter part of the map; extensions go deeper.'''
        levels = maps.round_scale(-20.0, 20.0)[0]

        cmap, norm = maps.scale_cmap(levels)

        base = maps.matplotlib.colormaps[maps.CMAP]
        low, high = maps.CMAP_RANGE
        assert cmap.N == len(levels) - 1
        np.testing.assert_allclose(cmap(0), base(low))
        np.testing.assert_allclose(cmap.get_over(),
                                   base(0.5 * (1.0 + high)))
        np.testing.assert_allclose(norm.boundaries, levels)

    @pytest.mark.parametrize("region, expected", [
        (maps.REGION, [40.0, 60.0, 80.0]),
        (maps.GLOBAL_REGION, [-60.0, 0.0, 60.0]),
    ])
    def test_lat_ticks_keep_labels_apart(
            self,
            region: tuple[float, float, float, float],
            expected: list[float],
    ) -> None:
        r'''Latitude labels of the drawn panels have room between them.'''
        lat_min, lat_max = region[2:]
        height = maps._panel_height(region)

        ticks = maps._lat_ticks(lat_min, lat_max, height)

        assert ticks == expected
        spacing = (ticks[1] - ticks[0]) * height / (lat_max - lat_min)
        assert spacing >= (maps.LAT_LABEL_HEIGHT_EM * maps.TICK_SIZE / 72.0
                           + maps.LAT_LABEL_GAP_IN)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestSwapZ500MapsErrors:
    r'''Unknown fields and empty figures are refused.'''

    def test_contour_levels_rejects_unknown_field(self) -> None:
        r'''Only raw, difference and anomaly are known.'''
        with pytest.raises(ValueError, match="field"):
            maps.contour_levels([np.zeros(2)], "ratio")

    def test_plot_z500_rows_needs_rows(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A figure without rows is refused.'''
        with pytest.raises(ValueError, match="No row"):
            maps.plot_z500_rows({}, INIT, [1], "raw", "t",
                                tmp_path / "m.png")


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestSwapZ500MapsEdgeCases:
    r'''Fields without finite values.'''

    @pytest.mark.parametrize("field", ["raw", "difference", "anomaly"])
    def test_contour_levels_without_finite_values(self, field: str) -> None:
        r'''An all-NaN field still gets increasing levels.'''
        levels = maps.contour_levels([np.full(4, np.nan)], field)

        assert levels.size >= 3
        assert np.all(np.diff(levels) > 0)
