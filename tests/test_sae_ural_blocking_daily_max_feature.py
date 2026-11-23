import numpy as np
import pandas as pd
import pytest
import xarray as xr

import evaluation.sae.plot_sae_ural_blocking_daily_max_feature as ural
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


def test_zero_markers_are_off_by_default():
    assert build_parser().parse_args([]).zero_markers is False
    assert build_parser().parse_args(["--zero-markers"]).zero_markers


def test_draw_contour_panel_leaves_zero_activation_blank():
    subplot_kw = (
        {"projection": ural.ccrs.PlateCarree()} if ural.HAS_CARTOPY else {}
    )
    figure, axis = ural.plt.subplots(subplot_kw=subplot_kw)
    longitude = np.linspace(-180.0, 180.0, 8)
    latitude = np.linspace(-80.0, 80.0, 6)
    field = np.ones((6, 8))
    field[:3] = 0.0
    recorded = {}
    original = axis.contourf

    def _recording(*args, **kwargs):
        recorded["field"] = np.asarray(args[2])
        return original(*args, **kwargs)

    axis.contourf = _recording

    ural._draw_contour_panel(
        axis, field, longitude, latitude, "Greens",
        ural.Normalize(vmin=0.0, vmax=1.0), 10, ural.GLOBAL_EXTENT,
        np.array([-90.0, 0.0, 90.0]), np.array([-30.0, 0.0, 30.0]),
        True, True, blank_zero=True,
    )

    assert np.isnan(recorded["field"][:3]).all()
    assert np.isfinite(recorded["field"][3:]).all()
    assert not [
        item for item in axis.collections
        if item.get_gid() == "zero_activation"
    ]
    ural.plt.close(figure)


def test_feature_cmap_and_global_flag_defaults():
    args = build_parser().parse_args([])

    assert args.feature_cmap == "Greys"
    assert args.global_map is True
    assert not build_parser().parse_args(["--no-global-map"]).global_map


def test_global_output_path_does_not_replace_regional_figure():
    event = pd.Series({
        "event_id": 3,
        "start_date": pd.Timestamp("2020-09-25"),
        "end_date": pd.Timestamp("2020-10-05"),
    })

    regional = _event_output_path(event, "raw")
    global_path = _event_output_path(event, "raw", global_map=True)

    assert regional.name.endswith("_z500.png")
    assert global_path.name.endswith("_z500_global.png")


def test_map_tick_steps_widen_for_the_globe():
    assert ural.map_tick_steps((0.0, 140.0, 20.0, 90.0)) == (30.0, 20.0)
    assert ural.map_tick_steps(ural.GLOBAL_EXTENT) == (60.0, 30.0)


def test_zero_activation_points_are_shared_with_heatwave_view():
    from evaluation.sae import plot_sae_european_heatwave_daily_max_feature

    assert (
        plot_sae_european_heatwave_daily_max_feature.zero_activation_points
        is ural.zero_activation_points
    )
    assert (
        plot_sae_european_heatwave_daily_max_feature.DEFAULT_FEATURE_CMAP
        == ural.DEFAULT_FEATURE_CMAP
    )


def test_plot_event_marks_zero_tokens_on_global_feature_row(tmp_path):
    event = pd.Series({
        "event_id": 3,
        "start_date": pd.Timestamp("2020-09-25"),
        "end_date": pd.Timestamp("2020-09-25"),
    })
    token_map = np.ones((32, 16), dtype=np.float32)
    token_map.ravel()[:3] = 0.0
    token_lon = np.linspace(0.0, 354.375, 512)
    token_lat = np.linspace(-80.0, 80.0, 512)
    zero_points = [ural.zero_activation_points(
        token_map, token_lon, token_lat, ural.GLOBAL_EXTENT,
    )]

    figure = ural._plot_event(
        event=event,
        times=np.asarray([np.datetime64("2020-09-25")]),
        feature_maps=np.ones((1, 64, 32), dtype=np.float32),
        z500_values=np.linspace(5000.0, 5800.0, 64 * 32).reshape(1, 64, 32),
        z500_field="raw",
        longitude=np.linspace(0.0, 360.0, 64, endpoint=False),
        latitude=np.linspace(-87.1875, 87.1875, 32),
        output_path=tmp_path / "global.png",
        map_extent=ural.GLOBAL_EXTENT,
        z500_cmap="RdBu_r",
        feature_zero_points=zero_points,
    )

    feature_axis = figure.axes[0]
    markers = [
        item for item in feature_axis.collections
        if item.get_gid() == "zero_activation"
    ]
    assert len(markers) == 1
    assert len(markers[0].get_offsets()) == 3
    feature_bar = figure.axes[-2]
    assert feature_bar._colorbar.cmap.name == "Greys"
    ural.plt.close(figure)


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


def test_event_output_path_distinguishes_raw_and_anomaly(monkeypatch, tmp_path):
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
        "event_01_20200524_20200528_daily_max_feature_z500.png"
    )
    assert _event_output_path(event, "anomaly").name == (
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
    assert args.z500_cmap is None
    assert ural.default_z500_cmap("raw") == "viridis"
    assert ural.default_z500_cmap("anomaly") == "RdBu_r"
    assert args.z500_field == "raw"
    assert args.display_interpolation_factor == 2
    assert args.contour_levels == 24
    assert args.feature_selection_scope == "global"
    assert build_parser().parse_args([
        "--feature-selection-scope", "region",
    ]).feature_selection_scope == "region"
    assert build_parser().parse_args([
        "--z500-field", "anomaly",
    ]).z500_field == "anomaly"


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


def test_forecast_lead_argument_defaults():
    args = build_parser().parse_args([])

    assert args.forecast_leads is True
    assert args.max_lead_days == 7
    assert args.step_hours == 6
    assert args.lead_u850_cmap == "PuOr_r"
    assert args.feature_contour_levels == 10
    assert args.contour_levels == 24
    assert not build_parser().parse_args(
        ["--no-forecast-leads"],
    ).forecast_leads


def test_plot_event_feature_row_uses_its_own_levels(tmp_path):
    event = pd.Series({
        "event_id": 3,
        "start_date": pd.Timestamp("2020-09-25"),
        "end_date": pd.Timestamp("2020-09-25"),
    })
    rng = np.random.default_rng(seed=19921225)

    figure = ural._plot_event(
        event=event,
        times=np.asarray([np.datetime64("2020-09-25")]),
        feature_maps=rng.random((1, 64, 32)),
        z500_values=np.linspace(5000.0, 5800.0, 64 * 32).reshape(1, 64, 32),
        z500_field="raw",
        longitude=np.linspace(0.0, 360.0, 64, endpoint=False),
        latitude=np.linspace(-87.1875, 87.1875, 32),
        output_path=tmp_path / "daily.png",
        map_extent=(0.0, 140.0, 20.0, 90.0),
        z500_cmap="RdBu_r",
        contour_levels=24,
        feature_contour_levels=10,
    )

    from matplotlib.contour import ContourSet

    feature_fill, z500_fill = (
        next(
            item for item in figure.axes[index].collections
            if isinstance(item, ContourSet) and item.filled
        )
        for index in (0, 1)
    )
    assert len(feature_fill.levels) == 10
    assert len(z500_fill.levels) == 24
    ural.plt.close(figure)


def test_lead_valid_times_are_daily_00_utc_from_start():
    actual = ural.lead_valid_times("2020-11-27T00", 3)

    assert actual.astype("datetime64[D]").astype(str).tolist() == [
        "2020-11-27", "2020-11-28", "2020-11-29", "2020-11-30",
    ]
    assert np.all(actual.astype("datetime64[h]").astype(np.int64) % 24 == 0)


def test_lead_output_path_names_init_date_and_leads(monkeypatch, tmp_path):
    monkeypatch.setattr(ural, "OUTPUT_DIR", tmp_path)
    event = pd.Series({
        "event_id": 6,
        "start_date": pd.Timestamp("2020-11-27"),
        "end_date": pd.Timestamp("2020-12-14"),
    })

    assert ural._lead_output_path(event, 7).name == (
        "event_06_20201127_forecast_lead0-7d_max_feature_z500_u850.png"
    )
    assert ural._lead_output_path(event, 7, True).name.endswith(
        "_z500_u850_global.png"
    )
    assert ural._lead_output_path(event, [1, 3, 5, 7], u850=False).name == (
        "event_06_20201127_forecast_lead1-3-5-7d_max_feature_z500.png"
    )


def test_lead_days_and_u850_arguments():
    args = build_parser().parse_args(
        ["--lead-days", "1", "3", "5", "7", "--no-lead-u850"],
    )

    assert args.lead_days == [1, 3, 5, 7]
    assert args.lead_u850 is False
    assert build_parser().parse_args([]).lead_days is None
    assert build_parser().parse_args([]).lead_u850 is True


def test_plot_forecast_leads_without_u850_labels_chosen_leads(tmp_path):
    rng = np.random.default_rng(seed=19921225)
    shape = (2, 64, 32)
    event = pd.Series({
        "event_id": 6, "start_date": pd.Timestamp("2020-11-27"),
    })
    fields = {
        "z500_forecast": 5500.0 + 100.0 * rng.normal(size=shape),
        "z500_truth": 5520.0 + 100.0 * rng.normal(size=shape),
    }
    empty = (np.asarray([]), np.asarray([]))
    args = build_parser().parse_args([])

    figure = ural._plot_forecast_leads(
        event,
        ural.lead_valid_times("2020-11-27", 3)[[1, 3]],
        rng.random(shape),
        [empty, empty],
        fields,
        np.linspace(0.0, 360.0, 64, endpoint=False),
        np.linspace(-87.1875, 87.1875, 32),
        (0.0, 140.0, 20.0, 90.0),
        args,
        tmp_path / "leads.png",
        [1, 3],
    )

    bars = figure.axes[6:]
    assert [bar._colorbar.cmap.name for bar in bars] == [
        args.feature_cmap, "viridis",
    ]
    assert figure.axes[0].get_title() == "Lead 1 d (11-28)"
    assert figure.axes[1].get_title() == "Lead 3 d (11-30)"
    assert "U850" not in figure._suptitle.get_text()
    ural.plt.close(figure)


def test_plot_forecast_leads_draws_z500_and_u850_rows(tmp_path):
    from matplotlib.contour import ContourSet

    rng = np.random.default_rng(seed=19921225)
    shape = (2, 64, 32)
    event = pd.Series({
        "event_id": 6, "start_date": pd.Timestamp("2020-11-27"),
    })
    fields = {
        "z500_forecast": 5500.0 + 100.0 * rng.normal(size=shape),
        "z500_truth": 5520.0 + 100.0 * rng.normal(size=shape),
        "u850_forecast": 8.0 * rng.normal(size=shape),
        "u850_truth": 2.0 + 8.0 * rng.normal(size=shape),
    }
    empty = (np.asarray([]), np.asarray([]))
    args = build_parser().parse_args([])

    figure = ural._plot_forecast_leads(
        event,
        ural.lead_valid_times("2020-11-27", 1),
        rng.random(shape),
        [empty, empty],
        fields,
        np.linspace(0.0, 360.0, 64, endpoint=False),
        np.linspace(-87.1875, 87.1875, 32),
        (0.0, 140.0, 20.0, 90.0),
        args,
        tmp_path / "leads.png",
    )

    maps, bars = figure.axes[:10], figure.axes[10:]
    assert [bar._colorbar.cmap.name for bar in bars] == [
        args.feature_cmap, "viridis", "PuOr_r",
    ]
    assert bars[2]._colorbar.norm.vcenter == 0.0
    assert bars[2]._colorbar.norm.vmin == -bars[2]._colorbar.norm.vmax
    for axis in maps:
        lines = [
            item for item in axis.collections
            if isinstance(item, ContourSet) and not item.filled
        ]
        assert not lines
    assert maps[0].get_title() == "Lead 0 d (11-27)"
    assert (tmp_path / "leads.png").exists()
    ural.plt.close(figure)
