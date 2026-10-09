# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_sae_pareto.py scoring space.

FVE must be scored in the space the SAE reconstructs -- the per-vector
unit-norm space for strict online caches -- against the variance about
the mean, with the PCA reference in that same space.
'''

# System modules
from pathlib import Path

# External modules
import numpy as np
import pytest
import torch

# Internal modules
import evaluation.sae.plot_sae_pareto as pareto
from MyModel.interpret import sample_normalisation


STRICT = "sample_centered_unit_norm_online"
DEVICE = torch.device("cpu")
N_DICT = 6


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _PerfectStrictSAE(torch.nn.Module):
    r'''Strict SAE stub reconstructing its normalised input exactly.'''

    normalisation_mode = STRICT
    n_dict = N_DICT

    def forward(self, values: torch.Tensor) -> tuple:
        acts = torch.zeros(values.shape[0], N_DICT)
        acts[:, 0] = 1.0
        return sample_normalisation(values)[0], acts, None


class _ConstantSAE(torch.nn.Module):
    r'''SAE stub that always outputs one vector, like a bare b_dec.'''

    normalisation_mode = "uncentered_rms"
    n_dict = N_DICT

    def __init__(self, vector: np.ndarray) -> None:
        super().__init__()
        self.vector = torch.as_tensor(vector, dtype=torch.float32)

    def forward(self, values: torch.Tensor) -> tuple:
        acts = torch.zeros(values.shape[0], N_DICT)
        return self.vector.expand_as(values).clone(), acts, None


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_raw_cache() -> np.ndarray:
    r'''Build a raw cache whose vectors have large norms.'''
    rng = np.random.default_rng(seed=19921225)
    values = rng.normal(size=(6, 4, 5)) * 50.0 + 3.0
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

class TestParetoSpaceFunctional:
    r'''FVE on synthetic caches with known answers.'''

    def test_perfect_strict_sae_scores_one(self) -> None:
        r'''An exact strict reconstruction of a raw cache has FVE 1.'''
        cache = _make_raw_cache()
        _, variance, _ = pareto._cache_statistics(cache, STRICT)

        result = pareto._evaluate_dictionary(
            _PerfectStrictSAE(), cache, DEVICE, STRICT,
        )

        assert 1.0 - result["residual"] / variance == pytest.approx(
            1.0, abs=1e-5,
        )
        assert result["l0"] == pytest.approx(1.0)

    def test_mean_only_sae_explains_no_variance(self) -> None:
        r'''Reproducing the uncentred mean gives FVE 0, not the energy EV.'''
        cache = _make_uncentred_cache()
        mode = "uncentered_rms"
        mean, variance, _ = pareto._cache_statistics(cache, mode)

        result = pareto._evaluate_dictionary(
            _ConstantSAE(mean), cache, DEVICE, mode,
        )

        assert 1.0 - result["residual"] / variance == pytest.approx(
            0.0, abs=1e-5,
        )
        assert 1.0 - result["residual"] / result["energy"] > 0.9

    def test_full_strict_pca_has_no_residual(self) -> None:
        r'''A full PCA basis in the strict unit-norm space is exact.'''
        cache = _make_raw_cache()

        basis, mean = pareto._fit_pca(cache, DEVICE, STRICT)
        residual = pareto._evaluate_pca(
            basis, mean, cache, DEVICE, STRICT,
        )

        assert residual == pytest.approx(0.0, abs=1e-5)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestParetoSpaceUnittest:
    r'''Statistics helpers and checkpoint discovery.'''

    def test_strict_statistics_use_normalised_vectors(self) -> None:
        r'''Strict variance is taken over unit vectors, not raw ones.'''
        cache = _make_raw_cache()
        unit = sample_normalisation(
            torch.from_numpy(cache)
        )[0].double().reshape(-1, cache.shape[-1]).numpy()
        expected = float(((unit - unit.mean(axis=0)) ** 2).sum())

        mean, variance, n_vectors = pareto._cache_statistics(
            cache, STRICT,
        )

        np.testing.assert_allclose(mean, unit.mean(axis=0), atol=1e-6)
        assert variance == pytest.approx(expected, rel=1e-5)
        assert n_vectors == 24

    def test_default_statistics_keep_cached_values(self) -> None:
        r'''Normalised caches are scored as stored.'''
        cache = _make_uncentred_cache()
        flat = cache.astype(np.float64).reshape(-1, cache.shape[-1])
        expected = float(((flat - flat.mean(axis=0)) ** 2).sum())

        _, variance, _ = pareto._cache_statistics(cache)

        assert variance == pytest.approx(expected, rel=1e-6)

    def test_discovery_reads_best_checkpoints(
            self,
            tmp_path: Path,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''Only points with sae_best.pt are found; others are reported.'''
        best = tmp_path / "dict_m8_k2"
        final_only = tmp_path / "dict_m8_k4"
        best.mkdir()
        final_only.mkdir()
        (best / "sae_best.pt").touch()
        (final_only / "sae.pt").touch()

        found = pareto._discover_dictionaries(tmp_path)

        assert [(m, k) for m, k, _ in found] == [(8, 2)]
        assert "dict_m8_k4" in capsys.readouterr().out


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestParetoSpaceErrors:
    r'''Dictionaries from another normalisation mode are refused.'''

    def test_collect_rejects_mode_mismatch(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A strict SAE cannot be scored on a centred cache.'''
        monkeypatch.setattr(
            pareto, "_load_sae", lambda path: _PerfectStrictSAE(),
        )
        cache = _make_uncentred_cache()

        with pytest.raises(ValueError, match=STRICT):
            pareto._collect(
                [(8, 2, tmp_path)],
                cache,
                variance=1.0,
                n_vectors=cache.shape[0] * cache.shape[1],
                device=DEVICE,
                mode="centered_mean_norm",
            )
