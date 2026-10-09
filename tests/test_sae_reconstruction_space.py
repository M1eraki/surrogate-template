# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_sae_reconstruction.py scoring space.

Reconstruction must be scored in the space the SAE reconstructs (the
per-vector unit-norm space for strict online caches) and against the
spread about the mean, so that neither the raw activation norm nor an
uncentred mean inflates or deflates explained variance.
'''

# System modules
from pathlib import Path

# External modules
import numpy as np
import pytest
import torch

# Internal modules
import evaluation.sae.plot_sae_reconstruction as reconstruction
from MyModel.interpret import sample_normalisation


STRICT = "sample_centered_unit_norm_online"
DEVICE = torch.device("cpu")


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _PerfectStrictSAE(torch.nn.Module):
    r'''Strict SAE stub reconstructing its normalised input exactly.'''

    normalisation_mode = STRICT

    def forward(self, values: torch.Tensor) -> tuple:
        return sample_normalisation(values)[0], None, None


class _ConstantSAE(torch.nn.Module):
    r'''SAE stub that always outputs one vector, like a bare b_dec.'''

    normalisation_mode = "uncentered_rms"

    def __init__(self, vector: np.ndarray) -> None:
        super().__init__()
        self.vector = torch.as_tensor(vector, dtype=torch.float32)

    def forward(self, values: torch.Tensor) -> tuple:
        return self.vector.expand_as(values).clone(), None, None


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_raw_cache(scale: float = 50.0) -> np.ndarray:
    r'''Build a raw cache whose vectors have large norms.'''
    rng = np.random.default_rng(seed=19921225)
    values = rng.normal(size=(6, 4, 5)) * scale + 3.0
    return values.astype(np.float32)


def _make_uncentred_cache() -> np.ndarray:
    r'''Build a cache with a large mean on e0 and spread only on e1.'''
    rng = np.random.default_rng(seed=19921225)
    cache = np.zeros((40, 4, 3), dtype=np.float32)
    cache[..., 0] = 10.0
    cache[..., 1] = rng.normal(size=(40, 4))
    return cache


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestReconstructionSpaceFunctional:
    r'''End-to-end scoring on synthetic caches with known answers.'''

    def test_perfect_strict_sae_scores_one(self) -> None:
        r'''An exact strict reconstruction of a raw cache scores EV 1.'''
        cache = _make_raw_cache()
        token_mean = reconstruction._token_mean(cache, STRICT)

        result = reconstruction._evaluate_sae(
            _PerfectStrictSAE(), cache, token_mean, DEVICE, STRICT,
        )

        assert result["global_ev"] == pytest.approx(1.0, abs=1e-5)
        np.testing.assert_allclose(result["token_ev"], 1.0, atol=1e-5)
        np.testing.assert_allclose(result["sample_ev"], 1.0, atol=1e-5)

    def test_mean_only_sae_explains_no_variance(self) -> None:
        r'''Reproducing only the uncentred mean yields EV 0, not more.'''
        cache = _make_uncentred_cache()
        token_mean = reconstruction._token_mean(cache, "uncentered_rms")
        global_mean = token_mean.mean(axis=0)

        result = reconstruction._evaluate_sae(
            _ConstantSAE(global_mean),
            cache,
            token_mean,
            DEVICE,
            "uncentered_rms",
        )

        assert result["global_ev"] == pytest.approx(0.0, abs=1e-5)

    def test_centred_pca_finds_spread_not_mean(self) -> None:
        r'''One centred component captures the e1 spread, not the e0 mean.'''
        cache = _make_uncentred_cache()
        mode = "uncentered_rms"
        global_mean = reconstruction._token_mean(cache, mode).mean(axis=0)

        basis, pca_mean = reconstruction._fit_pca(cache, DEVICE, mode)
        score = reconstruction._evaluate_pca(
            basis[:, :1], pca_mean, cache, global_mean, DEVICE, mode,
        )

        assert score == pytest.approx(1.0, abs=1e-5)

    def test_full_strict_pca_scores_one(self) -> None:
        r'''A full basis in the strict unit-norm space scores EV 1.'''
        cache = _make_raw_cache()
        global_mean = reconstruction._token_mean(cache, STRICT).mean(axis=0)

        basis, pca_mean = reconstruction._fit_pca(cache, DEVICE, STRICT)
        score = reconstruction._evaluate_pca(
            basis, pca_mean, cache, global_mean, DEVICE, STRICT,
        )

        assert score == pytest.approx(1.0, abs=1e-5)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestReconstructionSpaceUnittest:
    r'''Isolated tests of the space helpers.'''

    def test_strict_values_are_normalised_per_vector(self) -> None:
        r'''Strict values become centred unit vectors.'''
        values = torch.from_numpy(_make_raw_cache())

        target = reconstruction._to_sae_space(values, STRICT)

        torch.testing.assert_close(
            target.norm(dim=-1),
            torch.ones(values.shape[:-1]),
            atol=1e-5, rtol=0.0,
        )
        torch.testing.assert_close(
            target.mean(dim=-1),
            torch.zeros(values.shape[:-1]),
            atol=1e-6, rtol=0.0,
        )

    def test_normalised_cache_values_are_unchanged(self) -> None:
        r'''Already normalised caches are scored as stored.'''
        values = torch.from_numpy(_make_uncentred_cache())

        target = reconstruction._to_sae_space(values, "uncentered_rms")

        torch.testing.assert_close(target, values)

    def test_token_mean_is_taken_in_sae_space(self) -> None:
        r'''The strict token mean averages normalised, not raw, vectors.'''
        cache = _make_raw_cache()
        expected = sample_normalisation(
            torch.from_numpy(cache)
        )[0].double().mean(dim=0).numpy()

        actual = reconstruction._token_mean(cache, STRICT)

        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    def test_cache_mode_reads_sibling_metadata(
            self,
            tmp_path: Path,
    ) -> None:
        r'''The mode comes from <split>_meta.npz beside <split>.npy.'''
        np.savez(
            tmp_path / "val_meta.npz",
            normalisation_mode=np.asarray(STRICT),
        )

        assert reconstruction._cache_mode(tmp_path / "val.npy") == STRICT


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestReconstructionSpaceErrors:
    r'''Missing metadata is refused.'''

    def test_cache_mode_requires_metadata(self, tmp_path: Path) -> None:
        r'''A cache without metadata cannot be scored.'''
        with pytest.raises(FileNotFoundError, match="val_meta.npz"):
            reconstruction._cache_mode(tmp_path / "val.npy")
