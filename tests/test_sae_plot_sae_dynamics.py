# -*- coding: utf-8 -*-
r'''Regression tests for ``evaluation.sae.plot_sae_dynamics``.'''

# System modules
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import plot_sae_dynamics as dynamics
from evaluation.sae import plot_swap_z500_maps as maps


def test_waf_map_contract_uses_500hpa_divergence() -> None:
    r'''The WAF map reads divergence fields rather than Z300 shading.'''
    assert "waf_divergence" in dynamics.WAF_MAP_FIELDS
    assert "delta_waf_divergence" in dynamics.WAF_MAP_FIELDS
    assert "z300_prime" not in dynamics.LIMIT_NAMES
    assert "waf_divergence" in dynamics.LIMIT_NAMES
    assert "delta_waf_divergence" in dynamics.LIMIT_NAMES


def test_map_typography_is_publication_scale() -> None:
    r'''The large master canvas remains readable after paper downscaling.'''
    assert dynamics.MAP_STYLE["font.size"] >= 18.0
    assert dynamics.MAP_STYLE["axes.titlesize"] >= 20.0
    assert dynamics.MAP_STYLE["figure.titlesize"] >= 22.0
    assert dynamics.MAP_TICK_SIZE >= 16.0


def test_colorbar_ticks_are_contour_boundaries() -> None:
    r'''Every label meets a drawn divider, including endpoints and zero.'''
    levels = dynamics._levels(7.3)

    ticks = dynamics._colorbar_ticks(levels)

    assert ticks[0] == levels[0]
    assert ticks[-1] == levels[-1]
    assert 0.0 in ticks
    assert set(ticks) <= set(levels)


def test_waf_colorbars_match_their_row_blocks() -> None:
    r'''Dedicated colour-bar axes have the exact associated block heights.'''
    figure, axes, bars = dynamics._waf_map_figure(
        4, 4, dynamics.DEFAULT_MAP_REGION,
    )
    try:
        figure.canvas.draw()
        absolute = bars["absolute"].get_position()
        response = bars["response"].get_position()
        assert absolute.y1 == pytest.approx(axes[0, 0].get_position().y1)
        assert absolute.y0 == pytest.approx(axes[2, 0].get_position().y0)
        assert response.y1 == pytest.approx(axes[3, 0].get_position().y1)
        assert response.y0 == pytest.approx(axes[3, 0].get_position().y0)
        # Leave enough room for large tick and unit labels at paper scale.
        assert absolute.x1 <= 0.91
    finally:
        plt.close(figure)


def test_waf_title_anchor_matches_first_map_column() -> None:
    r'''The left-aligned title starts exactly at the map-grid edge.'''
    figure, axes, _ = dynamics._waf_map_figure(
        4, 4, dynamics.DEFAULT_MAP_REGION,
    )
    try:
        figure.canvas.draw()
        assert dynamics._waf_title_x(axes) == pytest.approx(
            axes[0, 0].get_position().x0,
        )
    finally:
        plt.close(figure)


def test_waf_shared_colorbar_label_fits_without_overlap() -> None:
    r'''One shared unit label and a compact delta marker stay on canvas.'''
    figure, axes, bars = dynamics._waf_map_figure(
        4, 4, dynamics.DEFAULT_MAP_REGION,
    )
    try:
        texts = dynamics._label_waf_colorbars(figure, axes, bars)
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        figure_box = figure.bbox
        shared_box = texts[0].get_window_extent(renderer)
        assert shared_box.x0 > bars["absolute"].get_window_extent().x1
        assert shared_box.x1 <= figure_box.x1
        assert texts[1].get_text() == "Δ"
    finally:
        plt.close(figure)


def test_waf_arrow_scale_goes_to_the_notes() -> None:
    r'''No arrow key is drawn; the notes give the arrow scale instead.'''
    note = dynamics._arrow_note({"absolute": 100.0, "response": 50.0})

    assert not hasattr(dynamics, "_arrow_key")
    assert "W 100" in note and "ΔW 50" in note and "no key" in note


def test_waf_divergence_takes_a_lower_percentile() -> None:
    r'''The spotty TN-flux divergence is shaded on a tighter scale.'''
    assert dynamics.WAF_SPREAD_PERCENTILE < dynamics.SPREAD_PERCENTILE
    values = np.linspace(0.0, 100.0, 101)

    assert dynamics._spread_limit(values, 95.0) == pytest.approx(95.0)


def test_levels_follow_the_z500_map_scale() -> None:
    r'''Shading levels and labels are those of the swap Z500 maps.'''
    levels = dynamics._levels(7.3)

    np.testing.assert_allclose(levels, maps.round_scale(-7.3, 7.3)[0])
    np.testing.assert_allclose(dynamics._colorbar_ticks(levels),
                               [-8.0, -4.0, 0.0, 4.0, 8.0])
    np.testing.assert_allclose(
        dynamics._colorbar_ticks(levels, dynamics.ROW_BAR_TICKS),
        [-8.0, 0.0, 8.0],
    )


def test_spread_limit_leaves_a_few_extremes_out() -> None:
    r'''A single extreme value does not widen the colour scale.'''
    values = np.r_[np.linspace(-10.0, 10.0, 199), 100.0, np.nan]

    assert dynamics._spread_limit(values) == pytest.approx(10.0)
    assert dynamics._abs_limit(values) == pytest.approx(100.0)


def test_waf_colorbar_label_sits_next_to_the_tick_labels() -> None:
    r'''The shared units follow the widest tick label, a short pad away.'''
    figure, axes, bars = dynamics._waf_map_figure(
        4, 4, dynamics.DEFAULT_MAP_REGION,
    )
    try:
        levels = dynamics._levels(7.3)
        cmap, norm = maps.scale_cmap(levels)
        helper = figure.add_axes([0.0, 0.0, 0.01, 0.01])
        mesh = helper.contourf([[-5.0, 5.0], [5.0, -5.0]], levels=levels,
                               cmap=cmap, norm=norm)
        dynamics._colorbar(figure, mesh, axes[:3], "", levels,
                           bars["absolute"])
        dynamics._colorbar(figure, mesh, axes[3:], "", levels,
                           bars["response"], dynamics.ROW_BAR_TICKS)

        shared, _ = dynamics._label_waf_colorbars(figure, axes, bars)

        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        widest = max(label.get_window_extent(renderer).x1
                     for bar in bars.values()
                     for label in bar.get_yticklabels() if label.get_text())
        gap = shared.get_window_extent(renderer).x0 - widest
        pad = dynamics.BAR_LABEL_PAD_PT / 72.0 * figure.dpi
        assert 0.0 < gap <= 1.5 * pad
        assert len(bars["response"].get_yticks()) == dynamics.ROW_BAR_TICKS
        # Ticks only at the labels, none at the other bin edges.
        for bar in bars.values():
            assert len(bar.yaxis.get_minorticklocs()) == 0
        np.testing.assert_allclose(bars["absolute"].get_yticks(),
                                   [-8.0, -4.0, 0.0, 4.0, 8.0])
    finally:
        plt.close(figure)


def test_arrow_key_is_drawn_long() -> None:
    r'''A unit length stands for a small flux, so the arrows read clearly.'''
    assert dynamics.VECTOR_KEY_IN >= 0.5


LAYER_FILES = (dynamics.waf.LAYER_OUTPUT_FILE,
               dynamics.waf.LAYER_REGIONAL_FILE)


def _create_inputs(
        directory: pathlib.Path,
        extra: tuple[str, ...] = (),
) -> None:
    r'''Placeholder files of the export and analyses, and ``extra``.'''
    table = pd.DataFrame({"init_date": ["2020-08-18"],
                          "valid_time": ["2020-08-18"],
                          "time_filter": ["none"]})
    datasets = [dynamics.dynamics_export.OUTPUT_FILE,
                dynamics.waf.OUTPUT_FILE, dynamics.vorticity.OUTPUT_FILE]
    tables = [dynamics.waf.REGIONAL_FILE, dynamics.vorticity.REGIONAL_FILE]
    for name in extra:
        (datasets if name.endswith(".nc") else tables).append(name)
    for name in datasets:
        xr.Dataset({"x": ("t", [1.0])}).to_netcdf(directory / name)
    for name in tables:
        table.to_csv(directory / name, index=False)


def _close(inputs: dict) -> None:
    r'''Close the datasets of ``load_inputs``.'''
    for key in ("dynamics", "waf", "vorticity", "waf_layer"):
        if inputs[key] is not None:
            inputs[key].close()


def _make_tn(scale: float = 1.0) -> xr.Dataset:
    r'''A TN-flux file: one case, three sources, Day 0 to Day +7.'''
    rng = np.random.default_rng(seed=19921225)
    lat = np.arange(20.0, 81.0, 10.0)
    lon = np.arange(0.0, 360.0, 30.0)
    shape = (1, 3, 8, lat.size, lon.size)
    names = ("waf_x", "waf_y", "delta_waf_x", "delta_waf_y",
             "waf_divergence", "delta_waf_divergence",
             "delta_waf_convergence")
    dims = ("init", "source", "time", "latitude", "longitude")
    return xr.Dataset(
        {name: (dims, scale * rng.normal(size=shape)) for name in names},
        coords={"init": pd.DatetimeIndex(["2020-08-18"]),
                "source": ["analysis", "original", "swap,gamma=0.05"],
                "time": np.arange(8),
                "lead_hours": ("time", np.arange(8) * 24),
                "latitude": lat, "longitude": lon},
    )


def test_layer_figures_and_scales_have_their_own_names() -> None:
    r'''The 500-700 hPa figures and scales do not reuse the 500 hPa ones.'''
    for name in dynamics.WAF_LIMIT_NAMES:
        assert name in dynamics.LIMIT_NAMES
        assert dynamics.LAYER_PREFIX + name in dynamics.LIMIT_NAMES
    for key in ("waf_maps", "waf_convergence", "waf_convergence_24h"):
        layer = dynamics.FIGURE_NAMES[dynamics.LAYER_PREFIX + key]
        assert "500_700hpa" in layer
        assert layer != dynamics.FIGURE_NAMES[key]
    assert dynamics.WAF_LEVELS[dynamics.LAYER_PREFIX] == "500–700 hPa mean"


def test_arrow_note_names_the_layer_figure() -> None:
    r'''The arrow scale of the layer maps is noted under their name.'''
    note = dynamics._arrow_note({"absolute": 100.0, "response": 50.0},
                                "waf_maps_500_700hpa")

    assert note.startswith("waf_maps_500_700hpa arrows")


def test_load_inputs_without_layer_files_skips_the_layer(
        tmp_path: pathlib.Path,
) -> None:
    r'''Without the 500-700 hPa files the layer inputs are None.'''
    _create_inputs(tmp_path)

    inputs = dynamics.load_inputs(tmp_path)

    try:
        assert inputs["waf_layer"] is None
        assert inputs["waf_layer_table"] is None
    finally:
        _close(inputs)


def test_load_inputs_reads_the_layer_files(tmp_path: pathlib.Path) -> None:
    r'''Both 500-700 hPa files are read when present.'''
    _create_inputs(tmp_path, LAYER_FILES)

    inputs = dynamics.load_inputs(tmp_path)

    try:
        assert isinstance(inputs["waf_layer"], xr.Dataset)
        assert len(inputs["waf_layer_table"]) == 1
        assert inputs["paths"]["waf_layer"].name == LAYER_FILES[0]
    finally:
        _close(inputs)


def test_load_inputs_refuses_half_of_the_layer(
        tmp_path: pathlib.Path,
) -> None:
    r'''A layer file without its regional table is refused.'''
    _create_inputs(tmp_path, LAYER_FILES[:1])

    with pytest.raises(FileNotFoundError, match="Only one of"):
        dynamics.load_inputs(tmp_path)


def test_waf_limits_follow_the_magnitude_of_each_file() -> None:
    r'''Each TN-flux file gets scales from its own values.'''
    args = dynamics.build_parser().parse_args([])
    sources = {"swap,gamma=0.05": 0.05}
    inits = [pd.Timestamp("2020-08-18")]

    base = dynamics._waf_limits(_make_tn(), inits, sources, args)
    double = dynamics._waf_limits(_make_tn(2.0), inits, sources, args)

    assert set(base) == set(dynamics.WAF_LIMIT_NAMES)
    for name in ("waf_divergence", "delta_waf_divergence", "hovmoller"):
        assert double[name] == pytest.approx(2.0 * base[name], rel=1e-9)
    assert double["waf_key"] >= base["waf_key"]


def test_case_fields_refuses_a_missing_layer() -> None:
    r'''Asking for the layer case without its file names the script.'''
    with pytest.raises(ValueError, match="analyze_sae_tn_waf"):
        dynamics.case_fields({"waf_layer": None}, pd.Timestamp("2020-08-18"),
                             {}, layer=True)


def test_colorbar_uses_the_public_tick_helper() -> None:
    r'''The dynamics figures remain compatible with the public map API.'''
    levels = np.linspace(-10.0, 10.0, 21)
    figure, axis = plt.subplots()
    mesh = axis.contourf([[0.0, 1.0], [1.0, 0.0]], levels=levels)
    try:
        dynamics._colorbar(
            figure, mesh, np.asarray([[axis]]), "diagnostic", levels,
        )
        np.testing.assert_allclose(
            figure.axes[-1].get_yticks(), maps.bar_ticks(levels),
        )
    finally:
        plt.close(figure)
