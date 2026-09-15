# -*- coding: utf-8 -*-
r'''Tests for the SAE area-weighted temporal-spectrum workflow.'''

# System modules
from pathlib import Path

# External modules
from hydra import compose, initialize_config_dir
import numpy as np
import pytest

# Internal modules


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_spectrum_config_targets_only_main_sae() -> None:
    r'''The defaults use the main dictionary and one PNG figure.'''
    with initialize_config_dir(
            config_dir=str(PROJECT_ROOT / "configs"),
            version_base=None,
    ):
        cfg = compose(config_name="sae_spectrum")

    assert cfg.layer_index == 7
    assert cfg.sae_path.endswith("dict_m4096_k32/sae.pt")
    assert cfg.cache_path.endswith("layer7/train.npy")
    assert cfg.output_names.figure == "figure_sae_timescales.png"
    assert set(cfg.targets) == {
        "semidiurnal", "diurnal", "semiannual", "annual",
    }
    assert "unweighted" not in str(cfg).lower()
    assert not hasattr(cfg, "c1")
    assert not hasattr(cfg, "c2")


def test_area_weights_are_normalized_cosine_latitude() -> None:
    r'''Weights equal normalized cosine cell areas.'''
    from scripts.sae_temporal_spectrum import _area_weights

    actual = _area_weights(np.array([-60.0, 0.0, 60.0]))

    np.testing.assert_allclose(actual, [0.25, 0.5, 0.25])
    assert actual.sum() == pytest.approx(1.0)


def test_weighted_spatial_mean_matches_known_field() -> None:
    r'''Token activations reduce with supplied spatial weights.'''
    from scripts.sae_temporal_spectrum import _weighted_spatial_mean

    values = np.array(
        [[[1.0, 2.0], [3.0, 4.0], [5.0, 8.0]]]
    )

    actual = _weighted_spatial_mean(
        values, np.array([0.25, 0.5, 0.25])
    )

    np.testing.assert_allclose(actual, [[3.0, 4.5]])


@pytest.mark.parametrize(
    "times, message",
    [
        (np.array([0.0, 1.0, np.nan]), "finite"),
        (np.array([0.0, 1.0, 1.0]), "strictly increasing"),
        (np.array([0.0, 1.0, 3.0]), "gap"),
    ],
)
def test_cache_metadata_rejects_bad_times(
        times: np.ndarray,
        message: str,
) -> None:
    r'''Bad timestamp sequences fail before encoding.'''
    from scripts.sae_temporal_spectrum import _validate_cache_metadata

    with pytest.raises(ValueError, match=message):
        _validate_cache_metadata(
            (3, 2, 4), times, np.array([-30.0, 30.0]), 4
        )


def test_cache_metadata_rejects_width_mismatch() -> None:
    r'''Cache input width must agree with the trained SAE.'''
    from scripts.sae_temporal_spectrum import _validate_cache_metadata

    with pytest.raises(ValueError, match="n_input"):
        _validate_cache_metadata(
            (3, 2, 5),
            np.arange(3),
            np.array([-30.0, 30.0]),
            4,
        )
