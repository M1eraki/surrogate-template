import matplotlib.pyplot as plt
import numpy as np
import pytest

import evaluation.sae.plot_sae_feature_maps as feature_maps


def test_to_model_grid_nearest_retains_patch_replication():
    maps = np.arange(2 * 32 * 16, dtype=np.float64).reshape(2, 32, 16)
    expected = np.repeat(np.repeat(maps, 2, axis=1), 2, axis=2)

    actual = feature_maps._to_model_grid(maps, method="nearest")

    np.testing.assert_array_equal(actual, expected)


def test_to_model_grid_bilinear_has_model_shape_and_preserves_constant():
    maps = np.full((3, 32, 16), 7.5, dtype=np.float64)

    actual = feature_maps._to_model_grid(maps, method="bilinear")

    assert actual.shape == (3, 64, 32)
    np.testing.assert_allclose(actual, 7.5)


def test_to_model_grid_bilinear_wraps_longitude_and_clamps_latitude():
    maps = np.zeros((1, 32, 16), dtype=np.float64)
    maps[:, -1, :] = 4.0

    actual = feature_maps._to_model_grid(maps, method="bilinear")

    # First output longitude is source index -0.25: 25% of the last
    # longitude plus 75% of the first longitude.
    np.testing.assert_allclose(actual[0, 0, :], 1.0)

    latitude_edge = np.zeros((1, 32, 16), dtype=np.float64)
    latitude_edge[:, :, 0] = 8.0
    edge_actual = feature_maps._to_model_grid(
        latitude_edge, method="bilinear",
    )
    # First output latitude is source index -0.25, so it clamps to the
    # first source latitude instead of extrapolating beyond the pole.
    np.testing.assert_allclose(edge_actual[0, :, 0], 8.0)


def test_to_model_grid_rejects_unknown_method():
    maps = np.zeros((1, 32, 16), dtype=np.float64)

    with pytest.raises(ValueError, match="UPSAMPLE_METHOD"):
        feature_maps._to_model_grid(maps, method="cubic")


def test_zonal_anomaly_removes_every_latitude_mean():
    rng = np.random.default_rng(seed=19921225)
    maps = rng.random((3, 32, 16)) + np.arange(16.0)

    anomaly = feature_maps._zonal_anomaly(maps)

    np.testing.assert_allclose(anomaly.mean(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(
        maps - anomaly, np.broadcast_to(
            maps.mean(axis=1, keepdims=True), maps.shape,
        ),
    )


def test_zonal_anomaly_commutes_with_nearest_upsampling():
    maps = np.random.default_rng(seed=19921225).random((2, 32, 16))

    before = feature_maps._to_model_grid(
        feature_maps._zonal_anomaly(maps), method="nearest",
    )
    after = feature_maps._zonal_anomaly(
        feature_maps._to_model_grid(maps, method="nearest"),
    )

    np.testing.assert_allclose(before, after, atol=1e-12)


def test_eddy_fraction_separates_zonal_and_longitudinal_maps():
    zonal = np.tile(np.arange(16.0), (32, 1))
    longitudinal = np.tile(np.arange(32.0)[:, None], (1, 16))
    flat = np.ones((32, 16))

    fractions = feature_maps._eddy_fraction(
        np.stack([zonal, longitudinal, flat]),
    )

    np.testing.assert_allclose(fractions[:2], [0.0, 1.0])
    assert np.isnan(fractions[2])


def test_render_grid_draws_signed_panels_and_removes_spare_axes(
        tmp_path,
):
    rng = np.random.default_rng(seed=19921225)
    fields = [rng.normal(size=(32, 16)) for _ in range(3)]
    bounds = [float(np.abs(field).max()) for field in fields]
    lon_edges = np.linspace(0.0, 360.0, 33)
    lat_edges = np.linspace(-90.0, 90.0, 17)

    figure = feature_maps._render_grid(
        fields, ["a", "b", "c"], [(-b, b) for b in bounds],
        lon_edges, lat_edges, feature_maps.ZONAL_CMAP, "Zonal anomaly",
        "test", tmp_path / "zonal.png",
    )

    maps = [axis for axis in figure.axes if axis.get_title()]
    assert [axis.get_title() for axis in maps] == ["a", "b", "c"]
    mesh = maps[0].collections[0]
    assert mesh.norm.vmin == pytest.approx(-mesh.norm.vmax)
    assert (tmp_path / "zonal.png").exists()
    plt.close(figure)


@pytest.mark.skipif(
    not feature_maps.HAS_CARTOPY,
    reason="Cartopy is required to verify geographic tick labels.",
)
def test_draw_map_labels_outer_coordinates_without_grid_lines():
    figure = plt.figure()
    axis = figure.add_subplot(
        111,
        projection=feature_maps.ccrs.PlateCarree(central_longitude=180),
    )

    feature_maps._draw_map(
        axis=axis,
        field=np.zeros((4, 3), dtype=np.float32),
        lon_edges=np.linspace(0.0, 360.0, 5),
        lat_edges=np.linspace(-90.0, 90.0, 4),
        vmax=1.0,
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
