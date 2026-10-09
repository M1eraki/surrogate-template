import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
import torch

import evaluation.sae.plot_sae_european_heatwave_daily_max_feature as heatwave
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


def test_forecast_remains_the_default_activation_source():
    assert heatwave.ACTIVATION_SOURCE == "forecast"


def test_cache_source_accepts_random_model_metadata_without_checkpoint(
    monkeypatch,
):
    monkeypatch.setattr(heatwave, "LAYER_INDEX", 7)
    monkeypatch.setattr(heatwave, "LOAD_EMA", True)
    monkeypatch.setattr(
        heatwave, "SAE_NORMALISATION_MODE",
        "sample_centered_unit_norm_online",
    )
    info = {
        "layer_index": 7,
        "load_ema": True,
        "ckpt_path": "None",
        "normalisation_mode": "sample_centered_unit_norm_online",
    }

    heatwave._validate_metadata(info, activation_source="cache")

    with pytest.raises(ValueError, match="checkpoint provenance"):
        heatwave._validate_metadata(info, activation_source="forecast")


def test_encode_cached_times_selects_exact_rows_and_encodes_all_tokens():
    class FakeSAE:
        n_input = 2
        n_dict = 3

        def encode(self, values):
            assert tuple(values.shape) == (512, 2)
            encoded = torch.column_stack((
                values[:, 0], values[:, 1], values.sum(dim=1),
            ))
            return encoded, encoded

    cache = np.zeros((2, 512, 2), dtype=np.float32)
    cache[1, :, 0] = 2.0
    cache[1, :, 1] = 3.0
    available = np.asarray([
        np.datetime64("2020-07-27T00"),
        np.datetime64("2020-07-27T06"),
    ])

    encoded = heatwave._encode_cached_times(
        cache=cache,
        cache_times=available,
        requested_times=np.asarray([np.datetime64("2020-07-27T06")]),
        sae=FakeSAE(),
    )

    assert encoded.shape == (1, 512, 3)
    np.testing.assert_allclose(encoded[0, 0], [2.0, 3.0, 5.0])


def test_map_and_colormap_defaults_match_requested_europe_domain():
    args = build_parser().parse_args([])

    assert args.lon_min == -10.0
    assert args.lon_max == 60.0
    assert args.lat_min == 30.0
    assert args.lat_max == 70.0
    assert args.t2m_cmap == "coolwarm"
    assert args.regional_t2m_cmap == "Reds"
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
    # Regional T2m: single-hue reds from the minimum to the maximum.
    assert t2m_bar._colorbar.norm.vmin == pytest.approx(20.0)
    assert t2m_bar._colorbar.norm.vmax == pytest.approx(25.0)
    assert activation_bar._colorbar.cmap.name == "Greys"
    assert t2m_bar._colorbar.cmap.name == "Reds"
    assert build_parser().parse_args([]).feature_cmap == "Greys"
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


def test_zero_activation_points_keep_zero_tokens_inside_map():
    token_map = np.ones((32, 16), dtype=np.float32)
    token_map.ravel()[[0, 1, 2]] = 0.0
    token_lon = np.full(512, 100.0)
    token_lat = np.full(512, 0.0)
    token_lon[[0, 1, 2]] = [355.0, 20.0, 120.0]
    token_lat[[0, 1, 2]] = [50.0, 45.0, 50.0]

    lon, lat = heatwave.zero_activation_points(
        token_map, token_lon, token_lat, (-10.0, 60.0, 30.0, 70.0),
    )

    np.testing.assert_allclose(lon, [-5.0, 20.0])
    np.testing.assert_allclose(lat, [50.0, 45.0])


def test_zero_activation_points_reject_mismatched_coordinates():
    with pytest.raises(ValueError, match="token coordinates"):
        heatwave.zero_activation_points(
            np.zeros((32, 16)), np.zeros(10), np.zeros(10),
            (-10.0, 60.0, 30.0, 70.0),
        )


def test_plot_event_marks_zero_activation_tokens(tmp_path):
    event = pd.Series({
        "event_id": 1,
        "start_date": pd.Timestamp("2020-07-05"),
        "end_date": pd.Timestamp("2020-07-05"),
    })
    zero_points = [(np.asarray([10.0, 20.0]), np.asarray([45.0, 50.0]))]

    figure = _plot_event(
        event=event,
        times=np.asarray([np.datetime64("2020-07-05")]),
        feature_maps=np.ones((1, 64, 32), dtype=np.float32),
        t2m_celsius=np.full((1, 64, 32), 20.0, dtype=np.float32),
        longitude=np.linspace(0.0, 360.0, 64, endpoint=False),
        latitude=np.linspace(-87.1875, 87.1875, 32),
        output_path=tmp_path / "zero-points.png",
        map_extent=(-10.0, 60.0, 30.0, 70.0),
        t2m_cmap="coolwarm",
        feature_zero_points=zero_points,
    )

    feature_axis, t2m_axis = figure.axes[0], figure.axes[1]
    markers = [
        item for item in feature_axis.collections
        if item.get_gid() == "zero_activation"
    ]
    assert len(markers) == 1
    np.testing.assert_allclose(
        markers[0].get_offsets(), [[10.0, 45.0], [20.0, 50.0]],
    )
    assert not any(
        item.get_gid() == "zero_activation"
        for item in t2m_axis.collections
    )
    plt.close(figure)


def test_pre_onset_times_end_the_day_before_onset():
    times = heatwave.pre_onset_times("2020-07-05", 7)

    assert times.astype("datetime64[D]").astype(str).tolist() == [
        "2020-06-28", "2020-06-29", "2020-06-30", "2020-07-01",
        "2020-07-02", "2020-07-03", "2020-07-04",
    ]
    with pytest.raises(ValueError, match="at least one day"):
        heatwave.pre_onset_times("2020-07-05", 0)


def test_pre_onset_output_path_sits_beside_the_event_figure(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(heatwave, "OUTPUT_DIR", tmp_path)
    event = pd.Series({
        "event_id": 1,
        "start_date": pd.Timestamp("2020-07-05"),
        "end_date": pd.Timestamp("2020-07-21"),
    })

    path = heatwave._pre_onset_output_path(event, 7)

    assert path.name == (
        "event_01_20200705_20200721_daily_max_feature_pre7d_t2m_z500.png"
    )


def test_pre_onset_global_view_has_its_own_file_and_is_on_by_default(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(heatwave, "OUTPUT_DIR", tmp_path)
    event = pd.Series({
        "event_id": 1,
        "start_date": pd.Timestamp("2020-07-05"),
        "end_date": pd.Timestamp("2020-07-21"),
    })

    path = heatwave._pre_onset_output_path(event, 7, global_map=True)

    assert path.name.endswith("_pre7d_t2m_z500_global.png")
    assert build_parser().parse_args([]).pre_onset_global
    assert not build_parser().parse_args(
        ["--no-pre-onset-global"]
    ).pre_onset_global


def test_global_maps_drop_the_edge_ticks(tmp_path):
    event = pd.Series({
        "event_id": 1,
        "start_date": pd.Timestamp("2020-07-05"),
        "end_date": pd.Timestamp("2020-07-05"),
    })

    figure = _plot_event(
        event=event,
        times=np.asarray([np.datetime64("2020-07-04")]),
        feature_maps=np.ones((1, 64, 32), dtype=np.float32),
        t2m_celsius=np.full((1, 64, 32), 20.0, dtype=np.float32),
        longitude=np.linspace(0.0, 360.0, 64, endpoint=False),
        latitude=np.linspace(-87.1875, 87.1875, 32),
        output_path=tmp_path / "global.png",
        map_extent=heatwave.GLOBAL_EXTENT,
        t2m_cmap="coolwarm",
    )

    np.testing.assert_allclose(
        figure.axes[0].get_xticks(), [-120.0, -60.0, 0.0, 60.0, 120.0],
    )
    np.testing.assert_allclose(
        figure.axes[0].get_yticks(), [-60.0, -30.0, 0.0, 30.0, 60.0],
    )
    # Global T2m keeps the diverging map, symmetric about 0 degC.
    t2m_bar = figure.axes[-1]
    assert t2m_bar._colorbar.cmap.name == "coolwarm"
    assert t2m_bar._colorbar.norm.vmin == -t2m_bar._colorbar.norm.vmax
    plt.close(figure)


def test_feature_row_uses_coarser_levels_on_the_same_grid(
    monkeypatch,
    tmp_path,
):
    calls = []
    original = heatwave._draw_contour_panel

    def _record(**kwargs):
        calls.append((kwargs["contour_levels"], kwargs["longitude"].size))
        return original(**kwargs)

    monkeypatch.setattr(heatwave, "_draw_contour_panel", _record)
    event = pd.Series({
        "event_id": 1,
        "start_date": pd.Timestamp("2020-07-05"),
        "end_date": pd.Timestamp("2020-07-05"),
    })
    rng = np.random.default_rng(seed=19921225)

    figure = _plot_event(
        event=event,
        times=np.asarray([np.datetime64("2020-07-05")]),
        feature_maps=rng.random((1, 64, 32)).astype(np.float32),
        t2m_celsius=np.full((1, 64, 32), 20.0, dtype=np.float32),
        longitude=np.linspace(0.0, 360.0, 64, endpoint=False),
        latitude=np.linspace(-87.1875, 87.1875, 32),
        output_path=tmp_path / "levels.png",
        map_extent=(-10.0, 60.0, 30.0, 70.0),
        t2m_cmap="coolwarm",
        display_interpolation_factor=2,
        contour_levels=24,
    )

    (feature_levels, feature_lon), (t2m_levels, t2m_lon) = calls
    assert feature_levels == heatwave.DEFAULT_FEATURE_CONTOUR_LEVELS
    assert t2m_levels == 24
    # Same display interpolation, so the feature fills the map as T2m.
    assert feature_lon == t2m_lon
    plt.close(figure)


def test_sequential_t2m_norm_spans_minimum_to_maximum():
    norm = heatwave._sequential_t2m_norm(
        np.asarray([11.4, 33.2, np.nan], dtype=np.float32),
    )

    assert (norm.vmin, norm.vmax) == (11.0, 34.0)
    assert heatwave.is_global_extent(heatwave.GLOBAL_EXTENT)
    assert not heatwave.is_global_extent((-10.0, 60.0, 30.0, 70.0))


def test_z500_norm_rounds_outwards_to_40_m():
    norm = heatwave._z500_norm(np.asarray([5521.0, 5893.0, np.nan]))

    assert (norm.vmin, norm.vmax) == (5520.0, 5920.0)


def test_plot_event_adds_a_z500_row_and_custom_titles(tmp_path):
    event = pd.Series({
        "event_id": 1,
        "start_date": pd.Timestamp("2020-07-05"),
        "end_date": pd.Timestamp("2020-07-05"),
    })
    rng = np.random.default_rng(seed=19921225)

    figure = _plot_event(
        event=event,
        times=heatwave.pre_onset_times("2020-07-05", 2),
        feature_maps=rng.random((2, 64, 32)).astype(np.float32),
        t2m_celsius=np.full((2, 64, 32), 20.0, dtype=np.float32),
        longitude=np.linspace(0.0, 360.0, 64, endpoint=False),
        latitude=np.linspace(-87.1875, 87.1875, 32),
        output_path=tmp_path / "pre-onset.png",
        map_extent=(-10.0, 60.0, 30.0, 70.0),
        t2m_cmap="coolwarm",
        z500_height=5500.0 + 100.0 * rng.random((2, 64, 32)),
        panel_titles=["Day -2 (07-03)", "Day -1 (07-04)"],
        figure_title="pre-onset",
    )

    map_axes = figure.axes[:6]
    bars = figure.axes[6:]
    assert len(bars) == 3
    assert bars[-1].yaxis.label.get_text() == "Z500 [m]"
    assert bars[-1]._colorbar.cmap.name == heatwave.DEFAULT_Z500_CMAP
    assert map_axes[0].get_title() == "Day -2 (07-03)"
    assert figure._suptitle.get_text() == "pre-onset"
    plt.close(figure)


def test_symmetric_full_range_norm_covers_all_values_around_zero():
    values = np.asarray([-57.3, 1.0, 29.2, np.nan], dtype=np.float32)

    norm = heatwave._symmetric_full_range_norm(values)

    assert norm.vmin == pytest.approx(-60.0)
    assert norm.vmax == pytest.approx(60.0)


def test_symmetric_full_range_norm_rejects_empty_values():
    with pytest.raises(ValueError, match="No finite T2m"):
        heatwave._symmetric_full_range_norm(np.asarray([np.nan]))


def test_contour_panel_fills_values_on_the_lower_limit():
    figure, axis = plt.subplots()
    field = np.full((3, 4), -60.0, dtype=np.float32)
    # float32(-57.300002) rounds below this limit; a float32 clip would
    # leave the whole panel outside the lowest level, i.e. white.
    norm = heatwave.Normalize(vmin=-57.300002, vmax=0.0)

    mesh = heatwave._draw_contour_panel(
        axis=axis,
        field=field,
        longitude=np.arange(4.0),
        latitude=np.arange(3.0),
        cmap="coolwarm",
        norm=norm,
        contour_levels=5,
        extend="neither",
        map_extent=(0.0, 3.0, 0.0, 2.0),
        longitude_ticks=np.asarray([0.0]),
        latitude_ticks=np.asarray([0.0]),
        show_left=True,
        show_bottom=True,
    )

    assert len(mesh.allsegs[0]) > 0
    plt.close(figure)


def test_truth_percentile_norm_uses_requested_limits():
    values = np.arange(101, dtype=np.float32)

    norm = _truth_percentile_norm(values, "2,98")

    assert norm.vmin == pytest.approx(2.0)
    assert norm.vmax == pytest.approx(98.0)
