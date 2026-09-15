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


def _cosine(period_days: float, n_samples: int) -> np.ndarray:
    r'''Return a six-hourly cosine with the requested period.'''
    days = np.arange(n_samples, dtype=np.float64) * 0.25
    return np.cos(2.0 * np.pi * days / period_days)


def test_four_synthetic_periods_are_recovered() -> None:
    r'''Dominant bins recover the four physical scales.'''
    from scripts.sae_temporal_spectrum import (
        _compute_normalized_spectra,
    )

    n_samples = 4 * 365 * 4
    expected = np.array([0.5, 1.0, 182.5, 365.0])
    series = np.stack(
        [_cosine(value, n_samples) for value in expected]
    )

    result = _compute_normalized_spectra(
        series,
        6.0,
        0.5,
        1000.0,
        features_per_batch=2,
    )
    peaks = result.period_days[
        np.argmax(result.normalized_power, axis=1)
    ]

    np.testing.assert_allclose(
        peaks[:2], expected[:2], atol=1e-12
    )
    np.testing.assert_allclose(
        peaks[2:], expected[2:], rtol=0.01
    )
    assert result.nyquist_period_days == pytest.approx(0.5)


def test_full_resolvable_spectrum_sums_to_one() -> None:
    r'''All positive-frequency power is normalized per feature.'''
    from scripts.sae_temporal_spectrum import (
        _compute_normalized_spectra,
    )

    result = _compute_normalized_spectra(
        np.stack([_cosine(1.0, 400), _cosine(25.0, 400)]),
        6.0,
        0.5,
        100.0,
        features_per_batch=1,
    )

    np.testing.assert_allclose(
        result.normalized_power.sum(axis=1),
        1.0,
        atol=1e-6,
    )


def test_constant_feature_is_excluded() -> None:
    r'''A constant feature receives no artificial spectrum.'''
    from scripts.sae_temporal_spectrum import (
        _compute_normalized_spectra,
    )

    result = _compute_normalized_spectra(
        np.stack([np.ones(400), _cosine(1.0, 400)]),
        6.0,
        0.5,
        100.0,
        features_per_batch=2,
    )

    np.testing.assert_array_equal(
        result.valid_feature, [False, True]
    )
    assert np.all(np.isnan(result.normalized_power[0]))


def test_annual_feature_selects_annual_target() -> None:
    r'''An annual signal ranks the annual named band first.'''
    from scripts.sae_temporal_spectrum import (
        _compute_normalized_spectra,
        _score_features,
    )

    n_samples = 4 * 365 * 4
    result = _compute_normalized_spectra(
        _cosine(365.0, n_samples)[None, :],
        6.0,
        0.5,
        1000.0,
        features_per_batch=1,
    )

    rows = _score_features(
        result,
        {
            "semidiurnal": 0.5,
            "diurnal": 1.0,
            "semiannual": 182.62125,
            "annual": 365.2425,
        },
        0.05,
        365.2425,
        20,
    )

    assert rows[0]["strongest_target"] == "annual"
    assert rows[0]["annual_peak_to_background"] > 1.0


def test_unresolvable_period_limit_raises() -> None:
    r'''The interval cannot extend beyond physical resolution.'''
    from scripts.sae_temporal_spectrum import (
        _validate_period_limits,
    )

    with pytest.raises(ValueError, match="resolvable"):
        _validate_period_limits(
            100,
            6.0,
            0.25,
            25.0,
            [0.5, 1.0],
        )


def test_nonfinite_series_is_rejected() -> None:
    r'''A non-finite activation series aborts spectral analysis.'''
    from scripts.sae_temporal_spectrum import (
        _compute_normalized_spectra,
    )

    series = np.ones((1, 100), dtype=np.float64)
    series[0, 4] = np.nan

    with pytest.raises(ValueError, match="finite"):
        _compute_normalized_spectra(
            series,
            6.0,
            0.5,
            25.0,
            features_per_batch=1,
        )
