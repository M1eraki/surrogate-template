#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Cached activation datasets and token/grid bookkeeping for SAEs.

Two concerns live here.

**Normalisation.** The residual stream is never renormalised in place
by the transformer -- ``RMSNorm`` is applied to branch inputs only, and
the LayerScale gammas start at zero -- so its magnitude grows with
depth.  Statistics must therefore be estimated per probed layer and
applied before caching, never shared between layers.

**Token geometry.** ``Tokenizer`` rearranges the patch map with
``"b c w h -> b (w h) c"``, so the latitude index varies fastest:
token ``t`` sits at longitude patch ``t // 16`` and latitude patch
``t % 16``.  Because the grid is Eulerian and fixed, a token index is a
permanent geographic address; the activation of one feature across all
tokens is directly a map, and across time a movie.
'''

# System modules
import logging
from typing import Tuple

# External modules
import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset

# Internal modules
# The token-centre coordinates are baked into the spherical RoPE layer
# rather than recomputed here, so that the SAE analysis grid can never
# drift away from the geometry the network was trained with.
from MyModel.networks.transformer import _COLATS, _LONS
from MyModel.networks.transformer_conv_pixelshuffle import (
    TOKEN_GRID_H,
    TOKEN_GRID_W,
)


main_logger = logging.getLogger(__name__)


__all__ = [
    "CachedActivationDataset",
    "SnapshotActivationBatchStream",
    "compute_activation_stats",
    "decode_token_index",
    "normalise_activations",
    "sample_normalisation",
    "token_coordinates",
]


N_TOKENS = TOKEN_GRID_W * TOKEN_GRID_H


def decode_token_index(
        token_index: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    r'''
    Split flat token indices into longitude and latitude patches.

    Parameters
    ----------
    token_index : np.ndarray
        Flat token indices in ``[0, N_TOKENS)``.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Longitude patch indices in ``[0, TOKEN_GRID_W)`` and latitude
        patch indices in ``[0, TOKEN_GRID_H)``.

    Raises
    ------
    ValueError
        If any index falls outside the valid token range.

    Examples
    --------
    >>> import numpy as np
    >>> lon_idx, lat_idx = decode_token_index(np.array([0, 17]))
    >>> lon_idx.tolist(), lat_idx.tolist()
    ([0, 1], [0, 1])
    '''
    token_index = np.asarray(token_index)
    if np.any(token_index < 0) or np.any(token_index >= N_TOKENS):
        raise ValueError(
            f"Token indices must lie in [0, {N_TOKENS}), got range "
            f"[{token_index.min()}, {token_index.max()}]."
        )
    return token_index // TOKEN_GRID_H, token_index % TOKEN_GRID_H


def token_coordinates(
        degrees: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    r'''
    Return the centre coordinates of every token.

    Coordinates come from the spherical harmonics mesh used by the
    RoPE layer, so they are exactly the positions the network assumes.
    Note that the stored colatitudes are descending, meaning token
    latitude index ``0`` sits near the south pole.

    Parameters
    ----------
    degrees : bool, optional, default = False
        If True, return degrees; otherwise radians with latitude
        measured from the equator.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Longitude and latitude of each of the ``N_TOKENS`` tokens, in
        flat token order.

    Examples
    --------
    >>> lon, lat = token_coordinates(degrees=True)
    >>> lon.shape, lat.shape
    ((512,), (512,))
    >>> bool(lat[0] < lat[15])
    True
    '''
    token_index = np.arange(N_TOKENS)
    lon_index, lat_index = decode_token_index(token_index)
    lon = np.asarray(_LONS, dtype=np.float64)[lon_index]
    colat = np.asarray(_COLATS, dtype=np.float64)[lat_index]
    lat = 0.5 * np.pi - colat
    if degrees:
        return np.degrees(lon), np.degrees(lat)
    return lon, lat


def compute_activation_stats(
        samples: torch.Tensor,
) -> Tuple[torch.Tensor, float]:
    r'''
    Estimate the centring vector and global scale of activations.

    The scale is chosen so that centred activations satisfy
    ``E||z||_2 = sqrt(n_features)``, the convention used throughout the
    sparse-autoencoder literature.  A single global scale is used
    rather than per-feature standardisation, because per-feature
    whitening would distort the geometry the dictionary is meant to
    describe.

    Parameters
    ----------
    samples : torch.Tensor
        Activation sample shaped ``(n_samples, n_features)``.

    Returns
    -------
    Tuple[torch.Tensor, float]
        Centring vector shaped ``(n_features,)`` and the scalar scale.

    Raises
    ------
    ValueError
        If ``samples`` is not two-dimensional, or if the activations
        have no spread around their mean.

    Examples
    --------
    >>> import torch
    >>> mean, scale = compute_activation_stats(torch.randn(256, 16))
    >>> mean.shape
    torch.Size([16])
    '''
    if samples.ndim != 2:
        raise ValueError(
            "Expected samples shaped (n_samples, n_features), got "
            f"{tuple(samples.shape)}."
        )
    samples = samples.float()
    mean = samples.mean(dim=0)
    mean_norm = float((samples - mean).norm(dim=-1).mean())
    if mean_norm <= 0.0:
        raise ValueError(
            "Activations have zero spread around their mean; the "
            "normalisation scale is undefined."
        )
    scale = float(samples.shape[-1] ** 0.5 / mean_norm)
    return mean, scale


def sample_normalisation(
        activations: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r'''
    Centre each vector across features and give it unit L2 norm.

    Parameters
    ----------
    activations : torch.Tensor
        Raw activations with features on the last axis.

    Returns
    -------
    tuple of torch.Tensor
        Float32 normalized vectors, feature means, and clamped L2 norms.
        The latter two retain a singleton feature axis for inversion.

    Raises
    ------
    ValueError
        If there is no nonempty feature axis.

    Examples
    --------
    >>> x = torch.tensor([[1., 2., 3.]])
    >>> z, mean, norm = sample_normalisation(x)
    >>> bool(torch.allclose(z * norm + mean, x))
    True
    '''
    if activations.ndim == 0 or activations.shape[-1] == 0:
        raise ValueError("Expected a nonempty feature axis.")
    raw = activations.float()
    mean = raw.mean(dim=-1, keepdim=True)
    centered = raw - mean
    norm = centered.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return centered / norm, mean, norm


def normalise_activations(
        activations: torch.Tensor,
        mean: torch.Tensor,
        scale: float,
        mode: str = "centered_mean_norm",
) -> torch.Tensor:
    r'''
    Centre and rescale activations for autoencoder training.

    Parameters
    ----------
    activations : torch.Tensor
        Raw activations with ``n_features`` trailing dimensions.
    mean : torch.Tensor
        Global centring vector shaped ``(n_features,)`` or token-conditioned
        centring matrix shaped ``(n_tokens, n_features)``.
    scale : float
        Multiplicative scale applied after centring.
    mode : str, optional, default = "centered_mean_norm"
        sample_centered_unit_norm computes each vector's own statistics;
        mean and scale are then unused. Other modes use supplied statistics.

    Returns
    -------
    torch.Tensor
        Normalised activations, in float32.

    Examples
    --------
    >>> import torch
    >>> raw = torch.randn(8, 4)
    >>> out = normalise_activations(raw, raw.mean(dim=0), 2.0)
    >>> out.shape
    torch.Size([8, 4])
    '''
    if mode in {
        "sample_centered_unit_norm",
        "sample_centered_unit_norm_online",
    }:
        return sample_normalisation(activations)[0]
    activations = activations.float()
    mean = torch.as_tensor(mean, dtype=torch.float32)
    if mean.ndim not in (1, 2) or mean.shape[-1] != activations.shape[-1]:
        raise ValueError(
            "mean must have shape (n_features,) or "
            "(n_tokens, n_features); got "
            f"{tuple(mean.shape)} for activations {tuple(activations.shape)}."
        )
    if mean.ndim == 2 and (
        activations.ndim < 2
        or tuple(activations.shape[-2:]) != tuple(mean.shape)
    ):
        raise ValueError(
            "A token-conditioned mean must match the activation token "
            f"and feature axes; got mean {tuple(mean.shape)} and "
            f"activations {tuple(activations.shape)}."
        )
    return (activations - mean.to(activations)) * float(scale)


class CachedActivationDataset(Dataset):
    r'''
    Flat view over cached ``(snapshot, token)`` activation vectors.

    The cache is a ``.npy`` array shaped
    ``(n_snapshots, n_tokens, n_features)``.  Indexing this dataset
    addresses a *single token vector*, which is what makes a plain
    ``DataLoader(shuffle=True)`` a true global shuffle over the whole
    activation set: the 512 tokens of one snapshot are highly
    correlated, and feeding them as one batch would let a single
    weather regime dominate the gradient.

    Parameters
    ----------
    cache_path : str
        Path to the ``.npy`` activation cache.
    in_memory : bool, optional, default = False
        If True, read the whole cache into RAM.  Strongly preferred
        when memory allows, since training makes many passes and
        random access over a memory-mapped file on network storage is
        slow.

    Attributes
    ----------
    n_snapshots : int
        Number of cached snapshots.
    n_tokens : int
        Number of tokens per snapshot.
    n_features : int
        Width of the probed residual stream.

    Raises
    ------
    ValueError
        If the cached array is not three-dimensional.

    Examples
    --------
    >>> import numpy as np, tempfile, os
    >>> path = os.path.join(tempfile.mkdtemp(), "cache.npy")
    >>> np.save(path, np.zeros((3, 4, 8), dtype=np.float16))
    >>> dataset = CachedActivationDataset(path, in_memory=True)
    >>> len(dataset)
    12
    >>> dataset[0].shape
    torch.Size([8])
    '''

    def __init__(
            self,
            cache_path: str,
            in_memory: bool = False,
    ) -> None:
        array = np.load(
            cache_path,
            mmap_mode=None if in_memory else "r",
        )
        if array.ndim != 3:
            raise ValueError(
                "Expected a cache shaped (n_snapshots, n_tokens, "
                f"n_features), got {array.shape}."
            )
        self.cache_path = str(cache_path)
        self.in_memory = bool(in_memory)
        self.array = array
        self.n_snapshots = int(array.shape[0])
        self.n_tokens = int(array.shape[1])
        self.n_features = int(array.shape[2])

    def __len__(self) -> int:
        r'''
        Total number of cached token vectors.

        Returns
        -------
        int
            ``n_snapshots * n_tokens``.
        '''
        return self.n_snapshots * self.n_tokens

    def decode_index(self, index: int) -> Tuple[int, int]:
        r'''
        Split a flat sample index into snapshot and token indices.

        Parameters
        ----------
        index : int
            Flat sample index; negative values count from the end.

        Returns
        -------
        Tuple[int, int]
            Snapshot index and token index.

        Raises
        ------
        IndexError
            If the index is out of range.
        '''
        n_samples = len(self)
        if index < 0:
            index += n_samples
        if not 0 <= index < n_samples:
            raise IndexError(
                f"Index {index} is out of range for a dataset of "
                f"{n_samples} token vectors."
            )
        return divmod(index, self.n_tokens)

    def __getitem__(self, index: int) -> torch.Tensor:
        r'''
        Return one cached token vector.

        Parameters
        ----------
        index : int
            Flat sample index.

        Returns
        -------
        torch.Tensor
            Activation vector shaped ``(n_features,)`` in float32.
            The cache is stored in float16 to halve its size; the cast
            happens here because the autoencoder trains in float32.
        '''
        snapshot, token = self.decode_index(index)
        vector = np.array(
            self.array[snapshot, token], dtype=np.float32, copy=True,
        )
        return torch.from_numpy(vector)


class SnapshotActivationBatchStream(IterableDataset):
    r'''Yield batches that never cross snapshot boundaries.

    Snapshots are shuffled first, then token vectors are shuffled within
    each snapshot. The raw cache, float32 or float16, is memory mapped
    unless ``in_memory`` reads it into RAM once; forked loader workers
    then share that copy instead of each re-reading network storage.
    '''

    def __init__(
            self,
            cache_path: str,
            batch_size: int,
            shuffle: bool = True,
            seed: int = 0,
            in_memory: bool = False,
    ) -> None:
        super().__init__()
        if int(batch_size) <= 0:
            raise ValueError("batch_size must be positive.")
        array = np.load(cache_path, mmap_mode=None if in_memory else "r")
        if array.ndim != 3:
            raise ValueError(
                "Expected a cache shaped (snapshot, token, feature), "
                f"got {array.shape}."
            )
        self.cache_path = str(cache_path)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.in_memory = bool(in_memory)
        self._array = array if self.in_memory else None
        self.n_snapshots, self.n_tokens, self.n_features = map(
            int, array.shape
        )

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        worker_id = worker.id if worker is not None else 0
        worker_count = worker.num_workers if worker is not None else 1
        rng = np.random.default_rng(self.seed + 997 * worker_id)
        snapshots = np.arange(self.n_snapshots)[
            worker_id::worker_count
        ].copy()
        if self.shuffle:
            rng.shuffle(snapshots)
        array = (
            self._array
            if self._array is not None
            else np.load(self.cache_path, mmap_mode="r")
        )
        for snapshot in snapshots:
            tokens = np.arange(self.n_tokens)
            if self.shuffle:
                rng.shuffle(tokens)
            for start in range(0, self.n_tokens, self.batch_size):
                selected = tokens[start:start + self.batch_size]
                batch = np.array(
                    array[int(snapshot), selected],
                    dtype=np.float32,
                    copy=True,
                )
                yield torch.from_numpy(batch)
