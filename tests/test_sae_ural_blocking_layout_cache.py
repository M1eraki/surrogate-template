# -*- coding: utf-8 -*-
r'''Tests for the Ural blocking figure layout and cached activations.

The two-row figure is sized so each row is exactly one map tall, and the
cache activation source encodes stored snapshots for the C1 control
without a forecast model.
'''

# System modules
from pathlib import Path

# External modules
import numpy as np
import pytest
import torch

# Internal modules
import evaluation.sae.plot_sae_ural_blocking_daily_max_feature as ural
from MyModel.interpret import TopKSAE, initialise_sae


STRICT = "sample_centered_unit_norm_online"
URAL_EXTENT = (0.0, 140.0, 20.0, 90.0)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _strict_sae() -> TopKSAE:
    r'''Return a tiny strict SAE.'''
    sae = TopKSAE(
        n_input=4, n_dict=6, k=2, k_aux=3, encoder_bias=False,
        unit_norm_decoder=True, normalisation_mode=STRICT,
    )
    initialise_sae(sae, torch.Generator().manual_seed(19921225))
    return sae


def _create_cache(directory: Path, n_times: int = 3) -> Path:
    r'''Write a raw strict test cache with daily timestamps.'''
    rng = np.random.default_rng(seed=19921225)
    path = directory / "test.npy"
    np.save(
        path,
        (rng.normal(size=(n_times, 512, 4)) * 10 + 50).astype(np.float32),
    )
    np.savez(
        directory / "test_meta.npz",
        times=np.arange(n_times, dtype=np.float64) * 24.0,
        normalisation_mode=np.asarray(STRICT),
    )
    return path


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestUralLayoutCacheFunctional:
    r'''Layout without slack and cached encoding.'''

    @pytest.mark.parametrize("n_days", [3, 8, 14])
    def test_rows_are_exactly_one_map_tall(self, n_days: int) -> None:
        r'''Each row's cell height equals the extent-aspect map height.'''
        (width, height), adjust, _ = ural.figure_layout(
            n_days, URAL_EXTENT,
        )

        panel_width = (
            width * (adjust["right"] - adjust["left"])
            / (n_days + adjust["wspace"] * (n_days - 1))
        )
        map_height = panel_width * 70.0 / 140.0
        cell_height = (
            (adjust["top"] - adjust["bottom"]) * height
            / (2.0 + adjust["hspace"])
        )
        assert cell_height == pytest.approx(map_height)
        assert adjust["hspace"] * map_height == pytest.approx(
            ural.ROW_GAP_IN
        )

    def test_cached_encoding_matches_direct_encode(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Requested cache times are encoded exactly as the SAE does.'''
        sae = _strict_sae()
        cache, times, mode = ural.load_activation_cache(
            _create_cache(tmp_path), sae,
        )
        requested = times[[2, 0]]

        actual = ural.encode_cached_times(cache, times, requested, sae)

        expected, _ = sae.encode(
            torch.from_numpy(np.asarray(cache[[2, 0]])).reshape(-1, 4)
        )
        assert mode == STRICT
        assert actual.shape == (2, 512, 6)
        np.testing.assert_allclose(
            actual, expected.reshape(2, 512, 6).detach().numpy(),
            rtol=1e-6, atol=1e-6,
        )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestUralLayoutCacheUnittest:
    r'''Explicit heights, metadata paths and cached provenance.'''

    def test_explicit_height_is_respected(self) -> None:
        r'''A numeric FIGURE_HEIGHT overrides the derived height.'''
        (_, height), adjust, suptitle_y = ural.figure_layout(
            5, URAL_EXTENT, "9.5",
        )

        assert height == pytest.approx(9.5)
        assert adjust["top"] == pytest.approx(1 - ural.HEADER_IN / 9.5)
        assert suptitle_y == pytest.approx(1 - ural.SUPTITLE_TOP_IN / 9.5)

    def test_cache_metadata_sits_beside_cache(self) -> None:
        r'''test.npy is timed by test_meta.npz.'''
        assert ural.cache_metadata_path(Path("a/b/test.npy")) == Path(
            "a/b/test_meta.npz"
        )

    def test_configured_mode_accepts_token_centred_metadata(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''SAE_NORMALISATION_MODE lets non-strict caches be drawn.'''
        monkeypatch.setattr(
            ural, "SAE_NORMALISATION_MODE", "token_centered_mean_norm",
        )
        info = {
            "layer_index": ural.LAYER_INDEX,
            "normalisation_mode": "token_centered_mean_norm",
        }

        ural._validate_metadata(info, "forecast")

    def test_cache_source_skips_checkpoint_provenance(self) -> None:
        r'''A random-model cache records no checkpoint, which is fine.'''
        info = {
            "layer_index": ural.LAYER_INDEX,
            "ckpt_path": "None",
            "normalisation_mode": STRICT,
        }

        ural._validate_metadata(info, "cache")


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestUralLayoutCacheErrors:
    r'''Invalid sources, caches and requests are refused.'''

    def test_forecast_source_rejects_random_model_cache(self) -> None:
        r'''A cache without a checkpoint points to ACTIVATION_SOURCE=cache.'''
        info = {
            "layer_index": ural.LAYER_INDEX,
            "ckpt_path": "None",
            "normalisation_mode": STRICT,
        }

        with pytest.raises(ValueError, match="ACTIVATION_SOURCE=cache"):
            ural._validate_metadata(info, "forecast")

    def test_default_mode_rejects_token_centred_metadata(self) -> None:
        r'''Without the switch, a non-strict cache names the variable.'''
        info = {
            "layer_index": ural.LAYER_INDEX,
            "normalisation_mode": "token_centered_mean_norm",
        }

        with pytest.raises(ValueError, match="SAE_NORMALISATION_MODE"):
            ural._validate_metadata(info, "forecast")

    def test_unknown_activation_source_is_refused(self) -> None:
        r'''Only forecast and cache are valid sources.'''
        with pytest.raises(ValueError, match="forecast or cache"):
            ural.normalise_activation_source("atlas")

    def test_cache_requires_its_metadata(self, tmp_path: Path) -> None:
        r'''A cache without <split>_meta.npz cannot be timed.'''
        path = tmp_path / "test.npy"
        np.save(path, np.zeros((1, 512, 4), dtype=np.float32))

        with pytest.raises(FileNotFoundError, match="test_meta.npz"):
            ural.load_activation_cache(path, _strict_sae())

    def test_cache_width_must_match_sae(self, tmp_path: Path) -> None:
        r'''The cache feature width must equal the SAE input width.'''
        path = _create_cache(tmp_path)
        sae = TopKSAE(n_input=8, n_dict=6, k=2, k_aux=3)

        with pytest.raises(ValueError, match="512, 8"):
            ural.load_activation_cache(path, sae)

    def test_missing_requested_time_is_refused(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Every requested day must exist exactly in the cache.'''
        sae = _strict_sae()
        cache, times, _ = ural.load_activation_cache(
            _create_cache(tmp_path), sae,
        )
        absent = np.asarray(["2021-01-01T00"], dtype="datetime64[h]")

        with pytest.raises(KeyError, match="2021-01-01"):
            ural.encode_cached_times(cache, times, absent, sae)

    def test_layout_requires_days(self) -> None:
        r'''At least one daily panel is needed.'''
        with pytest.raises(ValueError, match="n_days"):
            ural.figure_layout(0, URAL_EXTENT)
