import numpy as np
import pandas as pd
import pytest

from evaluation.sae.plot_sae_ural_blocking_daily_max_feature import (
    build_parser,
    daily_times,
    filter_events,
    geopotential_to_height,
    panel_title,
    restore_feature_map,
    select_daily_winner,
    validate_map_extent,
)


def test_daily_times_include_start_and_end_at_00_utc():
    actual = daily_times("2020-05-24", "2020-05-28")

    assert actual.astype("datetime64[D]").astype(str).tolist() == [
        "2020-05-24",
        "2020-05-25",
        "2020-05-26",
        "2020-05-27",
        "2020-05-28",
    ]
    assert np.all(actual.astype("datetime64[h]").astype(np.int64) % 24 == 0)


def test_daily_times_reject_reversed_range():
    with pytest.raises(ValueError, match="valid and ordered"):
        daily_times("2020-05-28", "2020-05-24")


def test_select_daily_winner_uses_global_token_feature_maximum():
    activations = np.zeros((512, 4), dtype=np.float32)
    activations[9, 1] = 4.0
    activations[300, 3] = 7.0

    feature, token, peak, token_map = select_daily_winner(activations)

    assert (feature, token, peak) == (3, 300, 7.0)
    np.testing.assert_array_equal(
        token_map,
        activations[:, 3].reshape(32, 16),
    )


def test_select_daily_winner_rejects_wrong_token_axis():
    with pytest.raises(ValueError, match="512"):
        select_daily_winner(np.zeros((511, 4), dtype=np.float32))


def test_filter_events_accepts_requested_ids_and_preserves_table_order():
    events = pd.DataFrame({"event_id": [1, 2, 7]})

    actual = filter_events(events, "7,1")

    assert actual["event_id"].tolist() == [1, 7]


def test_filter_events_rejects_unknown_id():
    events = pd.DataFrame({"event_id": [1, 2, 7]})

    with pytest.raises(ValueError, match="Unknown EVENT_IDS: 9"):
        filter_events(events, "9")


def test_geopotential_height_divides_by_standard_gravity():
    geopotential = np.asarray([0.0, 9806.65], dtype=np.float64)

    np.testing.assert_allclose(
        geopotential_to_height(geopotential),
        [0.0, 1000.0],
    )


def test_restore_feature_map_uses_bilinear_model_grid():
    token_map = np.full((32, 16), 2.5, dtype=np.float32)

    actual = restore_feature_map(token_map)

    assert actual.shape == (64, 32)
    np.testing.assert_allclose(actual, 2.5)


def test_restore_feature_map_rejects_wrong_shape():
    with pytest.raises(ValueError, match=r"\(32, 16\)"):
        restore_feature_map(np.zeros((16, 32), dtype=np.float32))


def test_panel_title_contains_only_the_date():
    assert panel_title(np.datetime64("2020-05-24T00")) == "2020-05-24"


def test_map_argument_defaults_match_requested_ural_domain():
    args = build_parser().parse_args([])

    assert args.z500_map_lon_min == 0.0
    assert args.z500_map_lon_max == 140.0
    assert args.z500_map_lat_min == 20.0
    assert args.z500_map_lat_max == 90.0
    assert args.z500_cmap == "RdBu_r"


def test_validate_map_extent_requires_increasing_bounds():
    assert validate_map_extent(0.0, 140.0, 20.0, 90.0) == (
        0.0,
        140.0,
        20.0,
        90.0,
    )
    with pytest.raises(ValueError, match="longitude minimum"):
        validate_map_extent(140.0, 0.0, 20.0, 90.0)
    with pytest.raises(ValueError, match="latitude minimum"):
        validate_map_extent(0.0, 140.0, 90.0, 20.0)
