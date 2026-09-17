# -*- coding: utf-8 -*-
r'''Tests for SAE top-feature spatial activation maps.'''

# System modules
from pathlib import Path
from typing import Sequence

# External modules
from hydra import compose, initialize_config_dir
import numpy as np
import pytest

# Internal modules


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_spatial_map_config_targets_main_sae_and_one_png() -> None:
    r'''Defaults describe the approved main-SAE figure contract.'''
    with initialize_config_dir(
            config_dir=str(PROJECT_ROOT / "configs"),
            version_base=None,
    ):
        cfg = compose(config_name="sae/sae_spatial_maps")

    assert cfg.layer_index == 7
    assert cfg.atlas_path.endswith("dict_m4096_k32/atlas/atlas.npz")
    assert cfg.top_n == 20
    assert cfg.panel_columns == 4
    assert cfg.panel_rows == 5
    assert cfg.output_name.endswith(".png")
    assert not hasattr(cfg, "c1")
    assert not hasattr(cfg, "c2")
    assert "area_weight" not in str(cfg).lower()


def test_total_scores_equal_explicit_time_token_sum() -> None:
    r'''Atlas means recover total activation after multiplying by time.'''
    from evaluation.sae.plot_sae_spatial_maps import _total_activation_scores

    activations = np.array(
        [
            [
                [[1.0, 4.0], [2.0, 0.0]],
                [[3.0, 2.0], [4.0, 2.0]],
            ],
            [
                [[5.0, 0.0], [6.0, 1.0]],
                [[7.0, 3.0], [8.0, 4.0]],
            ],
        ]
    )  # (time, longitude, latitude, feature)
    geo_mean = activations.mean(axis=0).transpose(2, 0, 1)

    actual = _total_activation_scores(geo_mean, n_snapshots=2)
    expected = activations.sum(axis=(0, 1, 2))

    np.testing.assert_allclose(actual, expected)


def test_ranking_uses_total_sum_not_cosine_area_weight() -> None:
    r'''Large polar totals win even when cosine weighting would not.'''
    from evaluation.sae.plot_sae_spatial_maps import (
        _top_feature_indices,
        _total_activation_scores,
    )

    geo_mean = np.array(
        [
            [[100.0, 0.0, 100.0]],
            [[0.0, 150.0, 0.0]],
        ]
    )
    latitudes = np.array([-80.0, 0.0, 80.0])
    weighted = np.einsum(
        "fxy,y->f", geo_mean, np.cos(np.deg2rad(latitudes))
    )
    scores = _total_activation_scores(geo_mean, n_snapshots=1)

    assert int(np.argmax(weighted)) == 1
    np.testing.assert_array_equal(
        _top_feature_indices(scores, top_n=1), [0]
    )


def test_top_indices_match_requested_descending_argsort() -> None:
    r'''Selection follows argsort(scores)[-top_n:][::-1].'''
    from evaluation.sae.plot_sae_spatial_maps import _top_feature_indices

    scores = np.array([2.0, 9.0, 4.0, 7.0])

    np.testing.assert_array_equal(
        _top_feature_indices(scores, top_n=3),
        np.argsort(scores)[-3:][::-1],
    )


@pytest.mark.parametrize(
    "geo_mean,n_snapshots,message",
    [
        (np.ones((2, 3)), 4, "three-dimensional"),
        (np.array([[[np.nan]]]), 4, "finite"),
        (np.array([[[-1.0]]]), 4, "non-negative"),
        (np.ones((2, 1, 1)), 0, "positive integer"),
    ],
)
def test_score_inputs_reject_invalid_values(
        geo_mean: np.ndarray,
        n_snapshots: int,
        message: str,
) -> None:
    r'''Invalid atlas maps never enter feature ranking.'''
    from evaluation.sae.plot_sae_spatial_maps import _total_activation_scores

    with pytest.raises(ValueError, match=message):
        _total_activation_scores(geo_mean, n_snapshots)


def test_token_coordinates_restore_longitude_major_grid() -> None:
    r'''Latitude varies fastest in the flattened token sequence.'''
    from evaluation.sae.plot_sae_spatial_maps import (
        _grid_coordinates,
        _panel_field,
    )

    token_lon = np.array([0.0, 0.0, 90.0, 90.0])
    token_lat = np.array([-45.0, 45.0, -45.0, 45.0])
    lon, lat = _grid_coordinates(token_lon, token_lat, (2, 2))
    field = _panel_field(np.array([[1.0, 2.0], [3.0, 4.0]]))

    np.testing.assert_allclose(lon, [0.0, 90.0])
    np.testing.assert_allclose(lat, [-45.0, 45.0])
    np.testing.assert_allclose(field, [[1.0, 3.0], [2.0, 4.0]])


def test_panel_style_masks_zero_and_uses_own_linear_maximum() -> None:
    r'''Each feature has a zero-to-own-maximum linear color range.'''
    from evaluation.sae.plot_sae_spatial_maps import _panel_style

    field_a = np.array([[0.0, 2.0], [1.0, 4.0]])
    field_b = np.array([[0.0, 20.0], [10.0, 40.0]])
    masked_a, norm_a, cmap_a = _panel_style(
        field_a, "viridis", "#ffffff"
    )
    masked_b, norm_b, _ = _panel_style(
        field_b, "viridis", "#ffffff"
    )

    assert masked_a.mask[0, 0]
    assert masked_b.mask[0, 0]
    assert norm_a.vmin == 0.0
    assert norm_a.vmax == 4.0
    assert norm_b.vmin == 0.0
    assert norm_b.vmax == 40.0
    assert cmap_a.get_bad()[:3] == pytest.approx((1.0, 1.0, 1.0))
    assert cmap_a.get_bad()[3] == 0.0


@pytest.mark.parametrize(
    "token_lon,token_lat,message",
    [
        (
            [0.0, 90.0, 0.0, 90.0],
            [-45.0, -45.0, 45.0, 45.0],
            "longitude-major",
        ),
        (
            [0.0, 0.0, 90.0],
            [-45.0, 45.0, -45.0],
            "token count",
        ),
        (
            [0.0, np.nan, 90.0, 90.0],
            [-45.0, 45.0, -45.0, 45.0],
            "finite",
        ),
    ],
)
def test_grid_coordinates_reject_bad_metadata(
        token_lon: Sequence[float],
        token_lat: Sequence[float],
        message: str,
) -> None:
    r'''Coordinates must match atlas token ordering exactly.'''
    from evaluation.sae.plot_sae_spatial_maps import _grid_coordinates

    with pytest.raises(ValueError, match=message):
        _grid_coordinates(
            np.asarray(token_lon), np.asarray(token_lat), (2, 2)
        )


def test_render_has_twenty_map_axes_and_no_colorbar(monkeypatch) -> None:
    r'''The figure is exactly a 4-column by 5-row map grid.'''
    import matplotlib.pyplot as plt
    from cartopy.mpl.geoaxes import GeoAxes
    from evaluation.sae.plot_sae_spatial_maps import _render_feature_maps

    monkeypatch.setattr(
        GeoAxes,
        "coastlines",
        lambda self, *args, **kwargs: self,
    )
    n_features, n_lon, n_lat = 20, 2, 2
    geo_mean = np.arange(
        1,
        n_features * n_lon * n_lat + 1,
        dtype=float,
    ).reshape(n_features, n_lon, n_lat)
    figure = _render_feature_maps(
        geo_mean=geo_mean,
        feature_ids=np.arange(n_features),
        scores=np.arange(n_features, dtype=float) + 1.0,
        longitude=np.array([0.0, 180.0]),
        latitude=np.array([-45.0, 45.0]),
        panel_rows=5,
        panel_columns=4,
        colormap="viridis",
        zero_color="#ff0000",
        central_longitude=180.0,
        coastline_resolution="110m",
        coastline_linewidth=0.35,
        gridline_linewidth=0.20,
        figure_width_mm=183.0,
        figure_height_mm=230.0,
    )

    assert len(figure.axes) == 20
    assert [axis.get_title() for axis in figure.axes][0].startswith(
        "#01  F0  S="
    )
    assert figure.axes[0].get_facecolor()[:3] == pytest.approx(
        (1.0, 0.0, 0.0)
    )
    plt.close(figure)


def _write_tiny_atlas(path: Path, n_features: int = 20) -> None:
    r'''Write a valid 2-by-2 atlas for integration tests.'''
    geo_mean = np.arange(
        1,
        n_features * 4 + 1,
        dtype=np.float32,
    ).reshape(n_features, 2, 2)
    np.savez(
        path,
        geo_mean=geo_mean,
        token_lon=np.array([0.0, 0.0, 180.0, 180.0]),
        token_lat=np.array([-45.0, 45.0, -45.0, 45.0]),
        n_snapshots=np.int64(3),
    )


def test_spatial_maps_task_writes_only_png(
        tmp_path: Path,
        monkeypatch,
) -> None:
    r'''A valid atlas produces the single configured PNG.'''
    from cartopy.mpl.geoaxes import GeoAxes
    from omegaconf import OmegaConf
    from evaluation.sae.plot_sae_spatial_maps import spatial_maps_task

    monkeypatch.setattr(
        GeoAxes,
        "coastlines",
        lambda self, *args, **kwargs: self,
    )
    atlas_path = tmp_path / "atlas.npz"
    _write_tiny_atlas(atlas_path)
    cfg = OmegaConf.create(
        {
            "atlas_path": str(atlas_path),
            "out_dir": str(tmp_path / "output"),
            "output_name": "maps.png",
            "top_n": 20,
            "panel_rows": 5,
            "panel_columns": 4,
            "colormap": "viridis",
            "zero_color": "#ffffff",
            "central_longitude": 180.0,
            "coastline_resolution": "110m",
            "coastline_linewidth": 0.35,
            "gridline_linewidth": 0.20,
            "figure_width_mm": 80.0,
            "figure_height_mm": 100.0,
            "figure_dpi": 30,
            "overwrite": False,
            "logging_level": "INFO",
        }
    )

    output = spatial_maps_task(cfg)

    assert output == tmp_path / "output" / "maps.png"
    assert output.is_file()
    assert sorted(
        path.suffix for path in output.parent.iterdir()
    ) == [".png"]


def test_existing_png_requires_explicit_overwrite(tmp_path: Path) -> None:
    r'''A completed figure cannot be replaced accidentally.'''
    from evaluation.sae.plot_sae_spatial_maps import _output_path

    output = tmp_path / "maps.png"
    output.touch()

    with pytest.raises(FileExistsError, match="overwrite=true"):
        _output_path(tmp_path, "maps.png", overwrite=False)


def test_output_rejects_non_png_extension(tmp_path: Path) -> None:
    r'''The workflow cannot emit an unapproved figure format.'''
    from evaluation.sae.plot_sae_spatial_maps import _output_path

    with pytest.raises(ValueError, match="PNG"):
        _output_path(tmp_path, "maps.pdf", overwrite=False)
