# -*- coding: utf-8 -*-
r'''Tests for MyModel/interpret/activation_data.py.

Covers token/grid bookkeeping, activation normalisation statistics and
the cached-activation dataset.
'''

# System modules
import pathlib

# External modules
import numpy as np
import pytest
import torch

# Internal modules
from MyModel.interpret.activation_data import (
    CachedActivationDataset,
    N_TOKENS,
    compute_activation_stats,
    decode_token_index,
    normalise_activations,
    token_coordinates,
)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _create_cache(
        path: pathlib.Path,
        n_snapshots: int = 3,
        n_tokens: int = 4,
        n_features: int = 8,
) -> str:
    r'''Write a deterministic float16 activation cache.'''
    array = np.zeros(
        (n_snapshots, n_tokens, n_features), dtype=np.float16
    )
    for snapshot in range(n_snapshots):
        for token in range(n_tokens):
            array[snapshot, token] = snapshot * 10 + token
    cache_path = str(path / "cache.npy")
    np.save(cache_path, array)
    return cache_path


def _make_samples(
        n_samples: int = 64,
        n_features: int = 8,
        seed: int = 19921225,
) -> torch.Tensor:
    r'''Return deterministic float32 activation samples.'''
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(
        n_samples,
        n_features,
        generator=generator,
        dtype=torch.float32,
    )


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestActivationDataFunctional:
    r'''End-to-end tests for the cached activation dataset.'''

    def test_dataset_flattens_snapshots_and_tokens(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Dataset length is snapshots times tokens.'''
        cache_path = _create_cache(tmp_path)

        dataset = CachedActivationDataset(cache_path)

        assert len(dataset) == 12

    def test_getitem_returns_expected_vector(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Flat index 6 addresses snapshot 1, token 2.'''
        cache_path = _create_cache(tmp_path)
        dataset = CachedActivationDataset(cache_path)

        vector = dataset[6]

        torch.testing.assert_close(
            vector, torch.full((8,), 12.0)
        )

    def test_dataset_loads_into_memory(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''in_memory reads the cache as a plain array.'''
        cache_path = _create_cache(tmp_path)

        dataset = CachedActivationDataset(
            cache_path, in_memory=True
        )

        assert not isinstance(dataset.array, np.memmap)
        assert dataset[0].shape == (8,)

    def test_dataset_memory_maps_by_default(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Without in_memory the cache is memory mapped.'''
        cache_path = _create_cache(tmp_path)

        dataset = CachedActivationDataset(cache_path)

        assert isinstance(dataset.array, np.memmap)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestActivationDataUnittest:
    r'''Isolated tests for token geometry and statistics.'''

    def test_decode_token_index_splits_lon_and_lat(self) -> None:
        r'''Latitude is the fastest varying token index.'''
        lon_index, lat_index = decode_token_index(
            np.array([0, 1, 16, 17])
        )

        np.testing.assert_array_equal(
            lon_index, np.array([0, 0, 1, 1])
        )
        np.testing.assert_array_equal(
            lat_index, np.array([0, 1, 0, 1])
        )

    def test_token_coordinates_cover_every_token(self) -> None:
        r'''Coordinates are returned for all tokens.'''
        lon, lat = token_coordinates()

        assert lon.shape == (N_TOKENS,)
        assert lat.shape == (N_TOKENS,)

    def test_token_latitude_increases_northward(self) -> None:
        r'''Latitude index zero sits south of index fifteen.'''
        _, lat = token_coordinates()

        assert lat[0] < lat[15]

    def test_token_coordinates_in_degrees(self) -> None:
        r'''Degree output spans the globe in longitude.'''
        lon, lat = token_coordinates(degrees=True)

        assert 0.0 < float(lon.min()) < 10.0
        assert 350.0 < float(lon.max()) < 360.0
        assert float(lat.max()) < 90.0

    def test_stats_centre_the_activations(self) -> None:
        r'''The returned mean centres the sample.'''
        samples = _make_samples()

        mean, _ = compute_activation_stats(samples)

        torch.testing.assert_close(
            (samples - mean).mean(dim=0),
            torch.zeros(8),
            atol=1e-6,
            rtol=1e-6,
        )

    def test_stats_scale_to_sqrt_n_features(self) -> None:
        r'''Normalised activations have mean norm sqrt(d).'''
        samples = _make_samples(n_samples=512)

        mean, scale = compute_activation_stats(samples)
        normed = normalise_activations(samples, mean, scale)

        assert float(normed.norm(dim=-1).mean()) == pytest.approx(
            8.0 ** 0.5, rel=1e-4
        )

    def test_normalise_returns_float32(self) -> None:
        r'''Normalisation casts activations to float32.'''
        samples = _make_samples().half()

        normed = normalise_activations(
            samples, torch.zeros(8), 1.0
        )

        assert normed.dtype == torch.float32

    def test_decode_index_handles_negative_index(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A negative index counts back from the end.'''
        cache_path = _create_cache(tmp_path)
        dataset = CachedActivationDataset(cache_path)

        snapshot, token = dataset.decode_index(-1)

        assert (snapshot, token) == (2, 3)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestActivationDataErrors:
    r'''Error condition tests for activation data handling.'''

    def test_negative_token_index_raises(self) -> None:
        r'''A negative token index raises ValueError.'''
        with pytest.raises(ValueError, match="Token indices"):
            decode_token_index(np.array([-1]))

    def test_too_large_token_index_raises(self) -> None:
        r'''A token index past the grid raises ValueError.'''
        with pytest.raises(ValueError, match="Token indices"):
            decode_token_index(np.array([N_TOKENS]))

    def test_stats_reject_non_matrix_input(self) -> None:
        r'''Statistics on a non-matrix sample raise ValueError.'''
        with pytest.raises(ValueError, match="n_samples"):
            compute_activation_stats(torch.zeros(2, 3, 4))

    def test_stats_reject_zero_spread(self) -> None:
        r'''Constant activations raise ValueError.'''
        with pytest.raises(ValueError, match="zero spread"):
            compute_activation_stats(torch.ones(16, 8))

    def test_dataset_rejects_wrong_rank_cache(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A two-dimensional cache raises ValueError.'''
        cache_path = str(tmp_path / "flat.npy")
        np.save(cache_path, np.zeros((4, 8), dtype=np.float16))

        with pytest.raises(ValueError, match="n_snapshots"):
            CachedActivationDataset(cache_path)

    def test_dataset_rejects_out_of_range_index(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''An index past the dataset raises IndexError.'''
        cache_path = _create_cache(tmp_path)
        dataset = CachedActivationDataset(cache_path)

        with pytest.raises(IndexError, match="out of range"):
            dataset[12]


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestActivationDataEdgeCases:
    r'''Boundary condition tests for activation data handling.'''

    def test_single_snapshot_cache(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A one-snapshot cache exposes its tokens.'''
        cache_path = _create_cache(tmp_path, n_snapshots=1)
        dataset = CachedActivationDataset(cache_path)

        assert len(dataset) == 4

    def test_first_and_last_token_indices_decode(self) -> None:
        r'''The first and last token indices are valid.'''
        lon_index, lat_index = decode_token_index(
            np.array([0, N_TOKENS - 1])
        )

        assert (lon_index[0], lat_index[0]) == (0, 0)
        assert (lon_index[1], lat_index[1]) == (31, 15)

    def test_stats_on_single_feature(self) -> None:
        r'''Statistics work for one-dimensional activations.'''
        samples = _make_samples(n_features=1)

        mean, scale = compute_activation_stats(samples)

        assert mean.shape == (1,)
        assert scale > 0.0


def test_normalise_supports_token_conditioned_mean() -> None:
    raw = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    mean = raw.mean(dim=0)

    actual = normalise_activations(raw, mean, 2.0)

    torch.testing.assert_close(actual, (raw - mean.unsqueeze(0)) * 2.0)
    torch.testing.assert_close(
        actual.mean(dim=0), torch.zeros_like(mean),
    )


def test_normalise_rejects_wrong_token_count() -> None:
    raw = torch.zeros(2, 3, 4)
    mean = torch.zeros(5, 4)

    with pytest.raises(ValueError, match="token-conditioned mean"):
        normalise_activations(raw, mean, 1.0)
