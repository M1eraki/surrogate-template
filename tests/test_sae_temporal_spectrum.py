# -*- coding: utf-8 -*-
r'''Tests for the SAE area-weighted temporal-spectrum workflow.'''

# System modules
from pathlib import Path

# External modules
from hydra import compose, initialize_config_dir
import numpy as np
import pytest
import torch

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


class IdentityFeatureSAE(torch.nn.Module):
    r'''Tiny encoder exposing the production interface.'''

    def __init__(self) -> None:
        super().__init__()
        self.n_input = 2
        self.n_dict = 2

    def encode(
            self,
            values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r'''Return values unchanged.'''
        return values, values


def test_encode_writes_only_weighted_series(
        tmp_path: Path,
) -> None:
    r'''Streaming writes feature-by-time float32 output.'''
    from scripts.sae_temporal_spectrum import (
        _encode_area_weighted_series,
    )

    cache = np.array(
        [
            [[1.0, 2.0], [3.0, 6.0]],
            [[5.0, 4.0], [1.0, 8.0]],
        ],
        dtype=np.float16,
    )
    output = tmp_path / "area_weighted_series.npy"

    _encode_area_weighted_series(
        IdentityFeatureSAE(),
        cache,
        np.array([0.25, 0.75]),
        torch.device("cpu"),
        1,
        output,
    )

    actual = np.load(output)
    np.testing.assert_allclose(
        actual,
        np.array([[2.5, 2.0], [5.0, 7.0]]),
    )
    assert actual.dtype == np.float32
    assert not list(tmp_path.glob("*unweighted*"))
    assert not list(tmp_path.glob("*.tmp.npy"))


def test_existing_output_requires_overwrite(
        tmp_path: Path,
) -> None:
    r'''A completed artifact prevents accidental replacement.'''
    from scripts.sae_temporal_spectrum import (
        _output_paths,
        _refuse_existing_outputs,
    )

    paths = _output_paths(
        tmp_path,
        {
            "series": "area_weighted_series.npy",
            "scores": "feature_timescale_scores.csv",
            "summary": "spectrum_summary.npz",
            "figure": "figure_sae_timescales.png",
        },
    )
    paths["figure"].touch()

    with pytest.raises(FileExistsError, match="overwrite=true"):
        _refuse_existing_outputs(paths, overwrite=False)


def test_load_sae_rebuilds_checkpoint(tmp_path: Path) -> None:
    r'''Checkpoint loading restores dimensions and frozen eval mode.'''
    from MyModel.interpret import TopKSAE
    from scripts.sae_temporal_spectrum import _load_sae

    source = TopKSAE(
        n_input=2,
        n_dict=4,
        k=1,
        k_aux=2,
        aux_alpha=0.125,
    )
    path = tmp_path / "sae.pt"
    torch.save(
        {
            "state_dict": source.state_dict(),
            "n_input": 2,
            "n_dict": 4,
            "k": 1,
            "k_aux": 2,
            "aux_alpha": 0.125,
        },
        path,
    )

    loaded = _load_sae(path, torch.device("cpu"))

    assert loaded.n_input == 2
    assert loaded.n_dict == 4
    assert not loaded.training
    assert not any(parameter.requires_grad for parameter in loaded.parameters())
