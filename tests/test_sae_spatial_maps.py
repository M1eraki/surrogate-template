# -*- coding: utf-8 -*-
r'''Tests for SAE top-feature spatial activation maps.'''

# System modules
from pathlib import Path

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
        cfg = compose(config_name="sae_spatial_maps")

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
    from scripts.plot_sae_spatial_maps import _total_activation_scores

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
    from scripts.plot_sae_spatial_maps import (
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
    from scripts.plot_sae_spatial_maps import _top_feature_indices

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
    from scripts.plot_sae_spatial_maps import _total_activation_scores

    with pytest.raises(ValueError, match=message):
        _total_activation_scores(geo_mean, n_snapshots)
