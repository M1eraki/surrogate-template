# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_sae_random_feature_maps.py.

Covers the random feature draw and the reuse of saved time-mean
statistics.
'''

# System modules
import pathlib

# External modules
import numpy as np
import pytest

# Internal modules
from evaluation.sae import plot_sae_random_feature_maps as random_maps


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestRandomFeatureMapsUnittest:
    r'''Isolated tests for the draw and the statistics cache.'''

    def test_draw_is_reproducible_and_skips_dead_features(self) -> None:
        r'''The same seed gives the same draw, only from live features.'''
        rng = np.random.default_rng(seed=19921225)
        fire_rate = rng.random(200)
        fire_rate[::2] = 0.0

        first = random_maps.draw_random_features(fire_rate, 20, 3, 1e-4)
        second = random_maps.draw_random_features(fire_rate, 20, 3, 1e-4)
        other = random_maps.draw_random_features(fire_rate, 20, 4, 1e-4)

        np.testing.assert_array_equal(first, second)
        assert not np.array_equal(first, other)
        assert first.size == np.unique(first).size == 20
        assert np.all(first % 2 == 1)
        assert np.all(np.diff(first) > 0)

    def test_saved_statistics_are_loaded_without_recomputing(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''An existing file for the same SAE skips the forward passes.'''
        path = tmp_path / "stats.npz"
        np.savez(
            path,
            fire_rate=np.asarray([0.1, 0.2]),
            sae_path=np.asarray(str(random_maps.SAE_PATH)),
        )

        def _fail() -> None:
            raise AssertionError("statistics were recomputed")

        monkeypatch.setattr(
            random_maps.feature_maps, "_build_online_atlas", _fail,
        )

        stats = random_maps.load_or_compute_statistics(path, False)

        np.testing.assert_allclose(stats["fire_rate"], [0.1, 0.2])

    def test_missing_statistics_are_computed_and_saved(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Without a saved file the online reduction runs once.'''
        path = tmp_path / "nested" / "stats.npz"
        computed = {
            "fire_rate": np.asarray([0.5]),
            "sae_path": np.asarray(str(random_maps.SAE_PATH)),
        }
        monkeypatch.setattr(
            random_maps.feature_maps, "_build_online_atlas",
            lambda: computed,
        )

        stats = random_maps.load_or_compute_statistics(path, False)

        assert stats is computed
        assert path.exists()


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestRandomFeatureMapsErrors:
    r'''Error condition tests.'''

    def test_too_few_live_features_raises(self) -> None:
        r'''Asking for more features than qualify raises ValueError.'''
        with pytest.raises(ValueError, match="Only 1 features"):
            random_maps.draw_random_features(
                np.asarray([0.0, 0.5]), 2, 0, 1e-4,
            )

    def test_statistics_of_another_sae_raise(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A file computed for another checkpoint is not reused.'''
        path = tmp_path / "stats.npz"
        np.savez(path, sae_path=np.asarray("/other/sae.pt"))

        with pytest.raises(ValueError, match="RECOMPUTE=1"):
            random_maps.load_or_compute_statistics(path, False)
