import numpy as np
import pandas as pd
import pytest
import xarray as xr

from evaluation.sae.plot_sae_ural_blocking_daily_max_feature import (
    SAE_PATH,
    _event_output_path,
    build_parser,
    daily_times,
    filter_events,
    geopotential_anomaly_to_height,
    geopotential_to_height,
    panel_title,
    _prepare_display_fields,
    restore_feature_map,
    select_daily_winner,
    select_daily_winner_for_scope,
    select_regional_daily_winner,
    select_z500_climatology,
    validate_map_extent,
    z500_anomaly_norm,
)


def test_default_sae_checkpoint_is_best_checkpoint():
    assert SAE_PATH.name == "sae_best.pt"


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


def test_scope_dispatcher_selects_global_or_regional_winner():
    activations = np.zeros((512, 4), dtype=np.float32)
    activations[300, 3] = 9.0
    activations[10, 1] = 5.0
    token_lon = np.full(512, 200.0)
    token_lat = np.zeros(512)
    token_lon[10] = 50.0
    token_lat[10] = 60.0
    extent = (0.0, 140.0, 20.0, 90.0)

    global_result = select_daily_winner_for_scope(
        activations, "global", token_lon, token_lat, extent,
    )
    regional_result = select_daily_winner_for_scope(
        activations, "region", token_lon, token_lat, extent,
    )

    assert global_result[:3] == (3, 300, 9.0)
    assert regional_result[:3] == (1, 10, 5.0)
    np.testing.assert_array_equal(
        regional_result[3], activations[:, 1].reshape(32, 16),
    )


def test_regional_daily_winner_normalizes_west_longitudes():
    activations = np.zeros((512, 3), dtype=np.float32)
    activations[20, 2] = 4.0
    token_lon = np.full(512, 180.0)
    token_lat = np.zeros(512)
    token_lon[20] = 355.0
    token_lat[20] = 50.0

    feature, token, peak, _ = select_regional_daily_winner(
        activations,
        token_lon,
        token_lat,
        map_extent=(-10.0, 60.0, 30.0, 70.0),
    )

    assert (feature, token, peak) == (2, 20, 4.0)


def test_regional_daily_winner_rejects_empty_region():
    activations = np.zeros((512, 3), dtype=np.float32)
    token_lon = np.full(512, 200.0)
    token_lat = np.zeros(512)

    with pytest.raises(ValueError, match="No activation tokens"):
        select_regional_daily_winner(
            activations, token_lon, token_lat,
            map_extent=(0.0, 140.0, 20.0, 90.0),
        )


def test_scope_dispatcher_rejects_unknown_scope():
    with pytest.raises(ValueError, match="Unknown feature selection scope"):
        select_daily_winner_for_scope(
            np.zeros((512, 3), dtype=np.float32),
            "local",
            np.zeros(512),
            np.zeros(512),
            (0.0, 140.0, 20.0, 90.0),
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


def _synthetic_climatology() -> xr.Dataset:
    values = np.zeros((1, 2, 2, 1, 2, 2), dtype=np.float32)
    values[0, 0, 0, 0] = np.asarray([[10.0, 11.0], [12.0, 13.0]])
    values[0, 1, 0, 0] = 20.0
    values[0, 0, 1, 0] = 30.0
    return xr.Dataset(
        {
            "climatology": (
                (
                    "var_name", "hour", "dayofyear", "level",
                    "longitude", "latitude",
                ),
                values,
            ),
        },
        coords={
            "var_name": ["geopotential"],
            "hour": [0, 6],
            "dayofyear": [60, 61],
            "level": [500],
            "longitude": [0.0, 5.625],
            "latitude": [30.0, 35.625],
        },
    )


def test_select_z500_climatology_matches_exact_hour_and_leap_day():
    dataset = _synthetic_climatology()

    selected = select_z500_climatology(
        dataset,
        np.asarray([np.datetime64("2020-02-29T00")]),
        truth_longitude=np.asarray([0.0, 5.625]),
        truth_latitude=np.asarray([30.0, 35.625]),
    )

    assert selected.shape == (1, 2, 2)
    np.testing.assert_array_equal(
        selected[0], np.asarray([[10.0, 11.0], [12.0, 13.0]]),
    )


def test_select_z500_climatology_rejects_missing_hour():
    with pytest.raises(ValueError, match="hour.*3|3.*hour"):
        select_z500_climatology(
            _synthetic_climatology(),
            np.asarray([np.datetime64("2020-02-29T03")]),
            truth_longitude=np.asarray([0.0, 5.625]),
            truth_latitude=np.asarray([30.0, 35.625]),
        )


def test_select_z500_climatology_rejects_spatial_coordinate_mismatch():
    with pytest.raises(ValueError, match="longitude coordinates"):
        select_z500_climatology(
            _synthetic_climatology(),
            np.asarray([np.datetime64("2020-02-29T00")]),
            truth_longitude=np.asarray([0.0, 6.0]),
            truth_latitude=np.asarray([30.0, 35.625]),
        )


def test_geopotential_anomaly_to_height_subtracts_climatology():
    actual = geopotential_anomaly_to_height(
        np.asarray([9806.65, -9806.65]),
        np.asarray([0.0, 0.0]),
    )

    np.testing.assert_allclose(actual, [1000.0, -1000.0])


def test_z500_anomaly_norm_is_zero_centered_and_symmetric():
    norm = z500_anomaly_norm(np.asarray([-20.0, 10.0]))

    assert norm.vmin == -20.0
    assert norm.vcenter == 0.0
    assert norm.vmax == 20.0


def test_event_output_path_identifies_z500_anomaly(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "evaluation.sae.plot_sae_ural_blocking_daily_max_feature.OUTPUT_DIR",
        tmp_path,
    )
    event = pd.Series({
        "event_id": 1,
        "start_date": pd.Timestamp("2020-05-24"),
        "end_date": pd.Timestamp("2020-05-28"),
    })

    assert _event_output_path(event).name == (
        "event_01_20200524_20200528_daily_max_feature_z500_anomaly.png"
    )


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
    assert args.display_interpolation_factor == 2
    assert args.contour_levels == 24
    assert args.feature_selection_scope == "global"
    assert build_parser().parse_args([
        "--feature-selection-scope", "region",
    ]).feature_selection_scope == "region"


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



def test_prepare_display_fields_interpolates_ural_region():
    longitude = np.asarray([0.0, 20.0, 40.0, 60.0])
    latitude = np.asarray([20.0, 40.0, 60.0])
    fields = np.arange(12, dtype=np.float32).reshape(1, 4, 3)

    lon_plot, lat_plot, display = _prepare_display_fields(
        fields,
        longitude,
        latitude,
        map_extent=(0.0, 60.0, 20.0, 60.0),
        factor=2,
    )

    assert display.shape == (1, 5, 7)
    np.testing.assert_allclose(lon_plot[[0, -1]], [0.0, 60.0])
    np.testing.assert_allclose(lat_plot[[0, -1]], [20.0, 60.0])
