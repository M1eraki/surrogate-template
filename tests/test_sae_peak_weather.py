import matplotlib.pyplot as plt
import numpy as np
import pytest

import evaluation.sae.plot_sae_peak_feature_weather as peak_weather
from evaluation.sae.feature_atlas import (
    _decode_cache_times,
    _period_bounds,
)
from evaluation.sae.plot_sae_peak_feature_weather import (
    _analysis_time_indices,
    _feature_at_total_rank,
    _leading_total_feature,
    _select_separated_peaks,
    _tokens_to_model_grid,
)


def test_decode_cache_times_rounds_float_nanoseconds_to_six_hours():
    expected = np.array(
        ["2020-01-01T00", "2020-01-01T06", "2020-01-01T12"],
        dtype="datetime64[h]",
    )
    raw = expected.astype("datetime64[ns]").astype(np.int64).astype(np.float64)
    raw += np.array([44e9, 22e9, -37e9])

    actual = _decode_cache_times(raw)

    np.testing.assert_array_equal(actual, expected)


def test_period_bounds_uses_half_open_interval():
    stamps = np.arange(
        np.datetime64("2019-12-31T18"),
        np.datetime64("2021-01-01T06"),
        np.timedelta64(6, "h"),
    )

    start, stop = _period_bounds(
        stamps, "2020-01-01T00", "2021-01-01T00"
    )

    assert start == 1
    assert stop - start == 366 * 4
    assert stamps[start] == np.datetime64("2020-01-01T00")
    assert stamps[stop - 1] == np.datetime64("2020-12-31T18")


def test_leading_total_feature_matches_total_activation_ranking():
    geo_mean = np.array(
        [
            [[1.0, 0.0], [0.0, 0.0]],
            [[0.6, 0.6], [0.6, 0.6]],
            [[0.0, 0.0], [0.0, 0.9]],
        ]
    )
    atlas = {"geo_mean": geo_mean, "n_snapshots": np.int64(10)}

    feature, score = _leading_total_feature(atlas)

    assert feature == 1
    assert score == 24.0


def test_select_separated_peaks_is_descending_and_24_hours_apart():
    times = np.arange(
        np.datetime64("2020-01-01T00"),
        np.datetime64("2020-01-03T00"),
        np.timedelta64(6, "h"),
    )
    scores = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 11.0, 5.0, 4.0])

    selected = _select_separated_peaks(
        scores, times, n_select=2, min_separation_hours=24
    )

    assert selected.tolist() == [5, 0]
    assert scores[selected].tolist() == [11.0, 10.0]


def test_temporal_peak_scores_supports_max_and_sum_modes():
    activations = np.zeros((2, 512), dtype=np.float32)
    activations[0, :2] = [4.0, 3.0]
    activations[1, :3] = [3.0, 3.0, 3.0]

    maximum = peak_weather._temporal_peak_scores(activations, "max")
    cumulative = peak_weather._temporal_peak_scores(activations, "sum")

    np.testing.assert_array_equal(maximum, [4.0, 3.0])
    np.testing.assert_array_equal(cumulative, [7.0, 9.0])


def test_temporal_peak_scores_rejects_unknown_mode():
    activations = np.zeros((1, 512), dtype=np.float32)

    with pytest.raises(ValueError, match="PEAK_SELECTION_MODE"):
        peak_weather._temporal_peak_scores(activations, "median")


def test_tokens_to_model_grid_repeats_each_patch_two_by_two():
    tokens = np.arange(512, dtype=np.float32)

    field = _tokens_to_model_grid(tokens)

    assert field.shape == (64, 32)
    assert field[0, 0] == 0
    assert field[1, 1] == 0
    assert field[0, 2] == 1
    assert field[2, 0] == 16


def test_analysis_time_indices_require_exact_unique_matches():
    analysis = np.arange(
        np.datetime64("2020-01-01T00"),
        np.datetime64("2020-01-02T06"),
        np.timedelta64(6, "h"),
    )
    requested = analysis[[3, 0, 4]]

    indices = _analysis_time_indices(requested, analysis)

    assert indices.tolist() == [3, 0, 4]


def test_feature_at_total_rank_selects_requested_rank():
    geo_mean = np.array(
        [
            [[1.0, 0.0], [0.0, 0.0]],
            [[0.6, 0.6], [0.6, 0.6]],
            [[0.0, 0.0], [0.0, 0.9]],
        ]
    )
    atlas = {"geo_mean": geo_mean, "n_snapshots": np.int64(10)}

    feature, score = _feature_at_total_rank(atlas, rank=2)

    assert feature == 0
    assert score == 10.0


@pytest.mark.skipif(
    not peak_weather.HAS_CARTOPY,
    reason="Cartopy is required to verify geographic tick labels.",
)
def test_draw_panel_labels_coordinates_without_grid_lines():
    figure = plt.figure()
    axis = figure.add_subplot(
        111,
        projection=peak_weather.ccrs.PlateCarree(central_longitude=180),
    )

    peak_weather._draw_panel(
        axis=axis,
        field=np.zeros((4, 3), dtype=np.float32),
        lon_edges=np.linspace(0.0, 360.0, 5),
        lat_edges=np.linspace(-90.0, 90.0, 4),
        cmap="YlGnBu",
        norm=peak_weather.Normalize(vmin=0.0, vmax=1.0),
        show_left=True,
        show_bottom=True,
    )
    figure.canvas.draw()

    assert [label.get_text() for label in axis.get_xticklabels()] == [
        "0°", "60°E", "120°E", "180°", "120°W", "60°W",
    ]
    assert [label.get_text() for label in axis.get_yticklabels()] == [
        "60°S", "30°S", "0°", "30°N", "60°N",
    ]
    assert not any(
        line.get_visible()
        for line in axis.get_xgridlines() + axis.get_ygridlines()
    )
    plt.close(figure)
