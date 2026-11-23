# -*- coding: utf-8 -*-
r'''Publication-size typography contract for the jet difference figure.'''

from evaluation.sae import analyze_sae_jet_response as jet


def test_difference_fonts_are_readable_at_double_column_width() -> None:
    r'''Text stays readable after scaling the canvas to 7.2 inches.'''
    layout = jet._difference_layout(jet.DEFAULT_MAP_REGION, 3, 4)
    scale = 7.2 / layout["size"][0]
    final = {
        name: size * scale
        for name, size in jet.DIFFERENCE_FONTS.items()
    }

    assert final["title"] >= 9.5
    assert final["tick"] >= 8.0
    assert final["label"] >= 8.0
    assert final["legend"] >= 7.5
    assert final["title"] > final["column"] >= final["row"]
    assert final["column"] >= final["series"] >= final["label"]


def test_difference_layout_reserves_space_for_larger_text() -> None:
    r'''Margins and row gap accommodate the enlarged labels.'''
    layout = jet._difference_layout(jet.DEFAULT_MAP_REGION, 3, 4)
    maps = layout["maps"]
    series = layout["series"]

    assert maps[0][0][0] >= 1.8
    assert (maps[-1][0][1] - (series[0][1] + series[0][3])
            >= 1.4)
    assert series[0][1] >= 1.15
    assert layout["size"][0] <= 24.0
