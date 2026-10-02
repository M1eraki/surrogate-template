import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt

from evaluation.sae.plot_sae_european_heatwave_daily_max_feature import (
    SAE_PATH,
    _event_output_path,
    _plot_event,
    _prepare_display_fields,
    _regional_ticks,
    _truth_percentile_norm,
    build_parser,
    kelvin_to_celsius,
    validate_t2m_fields,
)


def test_default_sae_checkpoint_is_best_checkpoint():
    assert SAE_PATH.name == "sae_best.pt"


def test_map_and_colormap_defaults_match_requested_europe_domain():
    args = build_parser().parse_args([])

    assert args.lon_min == -10.0
    assert args.lon_max == 60.0
    assert args.lat_min == 30.0
    assert args.lat_max == 70.0
    assert args.t2m_cmap == "Spectral_r"
    assert args.display_interpolation_factor == 2
    assert args.contour_levels == 24
    assert args.truth_color_percentiles == "2,98"
    assert args.feature_selection_scope == "global"
    assert build_parser().parse_args([
        "--feature-selection-scope", "region",
    ]).feature_selection_scope == "region"


def test_kelvin_to_celsius():
    values = np.asarray([273.15, 303.15])

    np.testing.assert_allclose(kelvin_to_celsius(values), [0.0, 30.0])


def test_validate_t2m_fields_requires_daily_model_grid():
    validate_t2m_fields(np.zeros((3, 64, 32)), n_days=3)

    with pytest.raises(ValueError, match=r"\(3, 64, 32\)"):
        validate_t2m_fields(np.zeros((3, 32, 64)), n_days=3)


def test_event_output_path_identifies_heatwave_and_dates(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        "evaluation.sae.plot_sae_european_heatwave_daily_max_feature."
        "OUTPUT_DIR",
        tmp_path,
    )
    event = pd.Series({
        "event_id": 2,
        "start_date": pd.Timestamp("2020-07-27"),
        "end_date": pd.Timestamp("2020-07-31"),
    })

    assert _event_output_path(event).name == (
        "event_02_20200727_20200731_daily_max_feature_t2m.png"
    )


def test_regional_ticks_start_at_domain_edge_and_avoid_crowding():
    np.testing.assert_array_equal(
        _regional_ticks(-10.0, 60.0, 20.0),
        [-10.0, 10.0, 30.0, 50.0],
    )
    np.testing.assert_array_equal(
        _regional_ticks(30.0, 70.0, 20.0),
        [30.0, 50.0, 70.0],
    )


def test_european_map_panels_keep_regional_aspect_ratio(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        "evaluation.sae.plot_sae_european_heatwave_daily_max_feature."
        "PLOT_DPI",
        30,
    )
    event = pd.Series({
        "event_id": 3,
        "start_date": pd.Timestamp("2020-08-06"),
        "end_date": pd.Timestamp("2020-08-07"),
    })
    times = np.asarray([
        np.datetime64("2020-08-06"),
        np.datetime64("2020-08-07"),
    ])
    longitude = np.linspace(0.0, 360.0, 64, endpoint=False)
    latitude = np.linspace(-87.1875, 87.1875, 32)
    feature_maps = np.ones((2, 64, 32), dtype=np.float32)
    t2m = np.stack([
        np.full((64, 32), 20.0, dtype=np.float32),
        np.full((64, 32), 25.0, dtype=np.float32),
    ])

    figure = _plot_event(
        event=event,
        times=times,
        feature_maps=feature_maps,
        t2m_celsius=t2m,
        longitude=longitude,
        latitude=latitude,
        output_path=tmp_path / "regional-layout.png",
        map_extent=(-10.0, 60.0, 30.0, 70.0),
        t2m_cmap="Spectral_r",
    )
    figure.canvas.draw()
    bounds = figure.axes[0].get_window_extent()
    panel_ratio = bounds.width / bounds.height
    activation_bar = figure.axes[-2]
    t2m_bar = figure.axes[-1]
    assert activation_bar.yaxis.label.get_text() == "SAE activation"
    assert t2m_bar.yaxis.label.get_text() == "T2m [$^\\circ$C]"
    assert activation_bar.yaxis.label.get_rotation() == 90.0
    assert t2m_bar.yaxis.label.get_rotation() == 90.0
    assert len(activation_bar.get_yticks()) == 4
    assert len(t2m_bar.get_yticks()) == 4
    assert activation_bar._colorbar.extend == "neither"
    assert t2m_bar._colorbar.extend == "neither"
    activation_labels = [
        item.get_text() for item in activation_bar.get_yticklabels()
    ]
    t2m_labels = [item.get_text() for item in t2m_bar.get_yticklabels()]
    assert all(label.count(".") == 1 for label in activation_labels)
    assert all(len(label.rsplit(".", 1)[-1]) == 2 for label in activation_labels)
    assert all("." not in label for label in t2m_labels)
    plt.close(figure)

    assert 1.5 < panel_ratio < 2.2



def test_prepare_display_fields_interpolates_regional_grid():
    longitude = np.asarray([350.0, 0.0, 10.0, 20.0])
    latitude = np.asarray([30.0, 40.0, 50.0])
    fields = np.arange(12, dtype=np.float32).reshape(1, 4, 3)

    lon_plot, lat_plot, display = _prepare_display_fields(
        fields,
        longitude,
        latitude,
        map_extent=(-10.0, 20.0, 30.0, 50.0),
        factor=2,
    )

    assert display.shape == (1, 5, 7)
    np.testing.assert_allclose(lon_plot[[0, -1]], [-10.0, 20.0])
    np.testing.assert_allclose(lat_plot[[0, -1]], [30.0, 50.0])


def test_truth_percentile_norm_uses_requested_limits():
    values = np.arange(101, dtype=np.float32)

    norm = _truth_percentile_norm(values, "2,98")

    assert norm.vmin == pytest.approx(2.0)
    assert norm.vmax == pytest.approx(98.0)
