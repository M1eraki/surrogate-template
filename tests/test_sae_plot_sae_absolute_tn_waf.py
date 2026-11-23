#!/bin/env python
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from evaluation.sae import plot_sae_absolute_tn_waf as plot_waf


def _daily() -> xr.Dataset:
    inits = pd.to_datetime(["2021-05-29", "2021-06-16"])
    sources = ["swap,gamma=0.05", "analysis", "swap,gamma=0.1",
               "original"]
    days = np.arange(1, 8)
    lat = np.array([25.0, 45.0, 65.0, 82.0])
    lon = np.arange(-80.0, 81.0, 20.0)
    shape = (len(inits), len(sources), len(days), len(lat), len(lon))
    base = np.arange(np.prod(shape), dtype=float).reshape(shape)
    base = (base - base.mean()) * 1.0e-10
    dataset = xr.Dataset({
        "waf_divergence": (
            ("init", "source", "lead_day", "latitude", "longitude"),
            base,
            {"units": "m s-2"},
        ),
        "waf_x": (
            ("init", "source", "lead_day", "latitude", "longitude"),
            np.full(shape, 23.0), {"units": "m2 s-2"},
        ),
        "waf_y": (
            ("init", "source", "lead_day", "latitude", "longitude"),
            np.zeros(shape), {"units": "m2 s-2"},
        ),
    }, coords={"init": inits, "source": sources, "lead_day": days,
               "latitude": lat, "longitude": lon,
               "gamma": ("source", [0.05, np.nan, 0.1, np.nan])})
    dataset.attrs = {"pressure_level_hpa": 250.0}
    return dataset


def test_parser_defaults_to_top10_and_300_dpi() -> None:
    args = plot_waf.build_parser().parse_args([])

    assert args.n_top == 10
    assert args.dpi == 300
    assert args.input_dir is None
    assert args.output_dir is None


def test_select_rows_uses_numeric_maximum_gamma() -> None:
    rows, gamma = plot_waf.select_rows(_daily().isel(init=0))

    assert gamma == pytest.approx(0.1)
    assert rows["source"].values.tolist() == [
        "analysis", "original", "swap,gamma=0.1"]


def test_event_mean_averages_vector_components() -> None:
    daily = _daily()

    mean = plot_waf.event_mean(daily)

    xr.testing.assert_allclose(mean["waf_x"],
                               daily["waf_x"].mean("init"))
    xr.testing.assert_allclose(mean["waf_y"],
                               daily["waf_y"].mean("init"))


def test_box_mean_divergence_is_cosine_weighted_and_skips_nan() -> None:
    rows, _ = plot_waf.select_rows(_daily().isel(init=0))
    field = rows["waf_divergence"].copy(data=np.full(
        rows["waf_divergence"].shape, np.nan
    ))
    field.loc[{"latitude": 45.0,
               "longitude": [0.0, 20.0, 40.0, 60.0]}] = 1.0e-5
    field.loc[{"latitude": 65.0,
               "longitude": [0.0, 20.0, 40.0, 60.0]}] = 3.0e-5
    field.loc[{"source": "analysis", "lead_day": 1,
               "latitude": 65.0, "longitude": 60.0}] = np.nan
    rows["waf_divergence"] = field

    result = plot_waf.box_mean_divergence(rows)

    subset = field.sel(longitude=[0.0, 20.0, 40.0, 60.0],
                       latitude=[45.0, 65.0])
    weights = np.cos(np.deg2rad(subset["latitude"]))
    expected = subset.weighted(weights).mean(
        ("latitude", "longitude"), skipna=True
    )
    xr.testing.assert_allclose(result, expected)


def test_box_mean_divergence_rejects_an_all_nan_series() -> None:
    rows, _ = plot_waf.select_rows(_daily().isel(init=0))
    rows = rows.copy(deep=True)
    rows["waf_divergence"].loc[{"source": "analysis"}] = np.nan

    with pytest.raises(ValueError, match="no finite box mean"):
        plot_waf.box_mean_divergence(rows)


def test_divergence_scale_is_common_symmetric_and_on_bin_edges() -> None:
    rows, _ = plot_waf.select_rows(_daily().isel(init=0))

    levels, ticks = plot_waf.divergence_scale(rows)

    assert levels[0] == pytest.approx(-levels[-1])
    assert any(np.isclose(ticks, 0.0))
    assert np.allclose(levels[::plot_waf.BINS_PER_TICK], ticks)


def test_arrow_scale_is_rounded_to_one_two_five() -> None:
    rows, _ = plot_waf.select_rows(_daily().isel(init=0))

    assert plot_waf.arrow_scale(rows) == pytest.approx(20.0)


def test_layout_has_maps_six_column_series_and_column7_legend() -> None:
    layout = plot_waf.figure_layout()

    assert len(layout["panels"]) == 3
    assert all(len(row) == 7 for row in layout["panels"])
    columns = layout["panels"][2]
    series = layout["series"]
    legend = layout["legend"]
    assert series[0] == pytest.approx(columns[0][0])
    assert series[0] + series[2] == pytest.approx(
        columns[5][0] + columns[5][2]
    )
    assert legend[0] == pytest.approx(columns[6][0])
    assert legend[2] == pytest.approx(columns[6][2])
    assert legend[1:] == pytest.approx(
        (series[1], columns[6][2], series[3])
    )
    assert series[3] == pytest.approx(
        2.0 * layout["panel_height"] + plot_waf.ROW_GAP_IN
    )
    bottom = columns[0][1]
    assert bottom > series[1] + series[3]
    top = sum((layout["panels"][0][0][1],
               layout["panels"][0][0][3]))
    assert layout["colorbar"][1] == pytest.approx(bottom)
    assert (layout["colorbar"][1] + layout["colorbar"][3]
            == pytest.approx(top))


def test_series_styles_match_response_overview_palette() -> None:
    rows, gamma = plot_waf.select_rows(_daily().isel(init=0))

    styles = plot_waf.series_styles(rows, gamma)

    assert styles["analysis"] == {
        "label": "ERA5", "color": "#000000", "linestyle": "--"
    }
    assert styles["original"] == {
        "label": "Original", "color": "#0072B2", "linestyle": "-"
    }
    assert styles["swap,gamma=0.1"] == {
        "label": r"$\gamma$ = 0.1", "color": "#E69F00",
        "linestyle": "-",
    }


def test_rectangular_maps_share_frame_and_box_widths(monkeypatch) -> None:
    monkeypatch.setattr(plot_waf.composites.blocking, "HAS_CARTOPY", False)
    figure, axis = plt.subplots()
    try:
        plot_waf.composites._decorate_panel(
            axis,
            (-80.0, 80.0, 15.0, 90.0),
            (0.0, 60.0, 35.0, 85.0),
            ([-60.0, 0.0, 60.0], [30.0, 60.0]),
            left=True,
            bottom=True,
            frame_width=1.5,
            box_width=2.0,
        )
        assert all(spine.get_linewidth() == pytest.approx(1.5)
                   for spine in axis.spines.values())
        assert axis.patches[-1].get_linewidth() == pytest.approx(2.0)
        assert plot_waf.MAP_FRAME_WIDTH == pytest.approx(
            plot_waf.overview.MAP_FRAME_WIDTH
        )
        assert plot_waf.MAP_BOX_WIDTH == pytest.approx(
            plot_waf.overview.MAP_BOX_WIDTH
        )
    finally:
        plt.close(figure)


def test_draw_figure_has_21_maps_and_one_colorbar(tmp_path: Path) -> None:
    rows, gamma = plot_waf.select_rows(_daily().isel(init=0))
    output = tmp_path / "figure.png"

    figure = plot_waf.draw_figure(
        rows, gamma, "Initial time 2021-05-29 00 UTC", output, dpi=30,
    )

    maps = [axis for axis in figure.axes
            if getattr(axis, "_waf_map", False)]
    series = [axis for axis in figure.axes
              if getattr(axis, "_waf_series", False)]
    legends = [axis for axis in figure.axes
               if getattr(axis, "_waf_legend", False)]
    assert len(maps) == 21
    assert len(series) == 1
    assert len(legends) == 1
    assert len(figure.axes) == 24
    assert [axis.get_title() for axis in maps[:7]] == [
        f"Day +{day}" for day in range(1, 8)]
    texts = [text.get_text() for text in figure.texts]
    assert not any("Steered" in text for text in texts)
    assert r"$\gamma$ = 0.1" in texts
    lines = [line for line in series[0].lines if line.get_marker() == "o"]
    assert [line.get_color() for line in lines] == [
        "#000000", "#0072B2", "#E69F00"]
    assert output.is_file() and output.stat().st_size > 0

