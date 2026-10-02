import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt

from evaluation.sae.plot_sae_european_heatwave_daily_max_feature import (
    _event_output_path,
    _plot_event,
    _regional_ticks,
    build_parser,
    kelvin_to_celsius,
    validate_t2m_fields,
)


def test_map_and_colormap_defaults_match_requested_europe_domain():
    args = build_parser().parse_args([])

    assert args.lon_min == -10.0
    assert args.lon_max == 60.0
    assert args.lat_min == 30.0
    assert args.lat_max == 70.0
    assert args.t2m_cmap == "Spectral_r"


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
    plt.close(figure)

    assert 1.5 < panel_ratio < 2.2
