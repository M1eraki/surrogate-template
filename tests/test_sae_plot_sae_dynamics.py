# -*- coding: utf-8 -*-
r'''Regression tests for ``evaluation.sae.plot_sae_dynamics``.'''

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pytest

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


def test_waf_arrow_keys_are_inside_their_panels() -> None:
    r'''Reference vectors do not form a clipped annotation below the grid.'''
    assert 0.0 < dynamics.WAF_KEY_X < 1.0
    assert 0.0 < dynamics.WAF_KEY_Y < 1.0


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
