#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Area-weighted temporal power spectra for learned SAE features.'''

# System modules
import logging
import os
from pathlib import Path
from typing import Mapping, Sequence

# External modules
import numpy as np

# Internal modules


main_logger = logging.getLogger(__name__)


def _area_weights(token_lat_degrees: np.ndarray) -> np.ndarray:
    r'''Calculate normalized cosine-latitude token weights.

    Parameters
    ----------
    token_lat_degrees : np.ndarray
        One finite latitude in degrees per model token.

    Returns
    -------
    np.ndarray
        Positive float64 weights that sum to one.

    Raises
    ------
    ValueError
        If latitudes are not a finite vector or yield invalid weights.
    '''
    latitude = np.asarray(token_lat_degrees, dtype=np.float64)
    if latitude.ndim != 1 or not np.all(np.isfinite(latitude)):
        raise ValueError("Token latitudes must be a finite vector.")
    raw = np.cos(np.deg2rad(latitude))
    if not np.all(raw > 0.0):
        raise ValueError(
            "All cosine-latitude weights must be positive."
        )
    weights = raw / raw.sum(dtype=np.float64)
    if not np.isclose(
            weights.sum(), 1.0, atol=1e-12, rtol=0.0,
    ):
        raise ValueError(
            "Normalized latitude weights do not sum to one."
        )
    return weights


def _weighted_spatial_mean(
        activations: np.ndarray,
        weights: np.ndarray,
) -> np.ndarray:
    r'''Reduce token activations using supplied spatial weights.

    Parameters
    ----------
    activations : np.ndarray
        Values shaped ``(snapshot, token, feature)``.
    weights : np.ndarray
        Normalized token weights shaped ``(token,)``.

    Returns
    -------
    np.ndarray
        Weighted values shaped ``(snapshot, feature)``.

    Raises
    ------
    ValueError
        If the input dimensions are incompatible.
    '''
    values = np.asarray(activations)
    weights = np.asarray(weights, dtype=np.float64)
    if values.ndim != 3 or weights.shape != (values.shape[1],):
        raise ValueError(
            "Activations and weights have incompatible shapes."
        )
    return np.einsum(
        "btf,t->bf", values, weights, dtype=np.float64
    )


def _validate_cache_metadata(
        cache_shape: Sequence[int],
        times: np.ndarray,
        token_lat: np.ndarray,
        n_input: int,
        gap_relative_tolerance: float = 0.05,
) -> None:
    r'''Validate cache dimensions, coordinates, and temporal ordering.

    Parameters
    ----------
    cache_shape : Sequence[int]
        Activation cache shape.
    times : np.ndarray
        Raw monotonic timestamp values in sample order.
    token_lat : np.ndarray
        Token-centre latitudes in degrees.
    n_input : int
        Input width recorded by the trained SAE.
    gap_relative_tolerance : float, optional
        Allowed relative departure from the median adjacent difference.

    Raises
    ------
    ValueError
        If shapes, coordinates, or timestamp ordering are invalid.
    '''
    if len(cache_shape) != 3:
        raise ValueError(
            "Cache must have snapshot, token, and input axes."
        )
    n_snapshots, n_tokens, width = map(int, cache_shape)
    if width != int(n_input):
        raise ValueError(
            f"Cache width {width} does not match SAE "
            f"n_input={n_input}."
        )
    if np.asarray(token_lat).shape != (n_tokens,):
        raise ValueError(
            "Token-coordinate count does not match cache tokens."
        )
    times = np.asarray(times, dtype=np.float64)
    if times.shape != (n_snapshots,):
        raise ValueError(
            "Timestamp count does not match cache snapshots."
        )
    if not np.all(np.isfinite(times)):
        raise ValueError("Timestamps must all be finite.")
    differences = np.diff(times)
    if not np.all(differences > 0.0):
        raise ValueError("Timestamps must be strictly increasing.")
    median_difference = float(np.median(differences))
    error = np.abs(differences - median_difference)
    if np.any(
            error
            > gap_relative_tolerance * median_difference
    ):
        raise ValueError(
            "Timestamp sequence contains a sampling gap."
        )
    _area_weights(token_lat)


def _output_paths(
        out_dir: Path,
        names: Mapping[str, str],
) -> dict[str, Path]:
    r'''Resolve and validate the four output artifact paths.

    Parameters
    ----------
    out_dir : pathlib.Path
        Directory containing all outputs.
    names : Mapping[str, str]
        Filenames keyed by artifact role.

    Returns
    -------
    dict[str, pathlib.Path]
        Resolved paths keyed by artifact role.

    Raises
    ------
    ValueError
        If roles differ from the fixed contract or figure is not PNG.
    '''
    required = {"series", "scores", "summary", "figure"}
    if set(names) != required:
        raise ValueError(
            f"Output names must be exactly {sorted(required)}."
        )
    paths = {
        key: Path(out_dir) / str(value)
        for key, value in names.items()
    }
    if paths["figure"].suffix.lower() != ".png":
        raise ValueError("The figure output must use a .png suffix.")
    return paths


def _refuse_existing_outputs(
        paths: Mapping[str, Path],
        overwrite: bool,
) -> None:
    r'''Prevent accidental replacement of completed artifacts.

    Parameters
    ----------
    paths : Mapping[str, pathlib.Path]
        Output paths to inspect.
    overwrite : bool
        Whether replacement is explicitly allowed.

    Raises
    ------
    FileExistsError
        If at least one artifact exists and overwrite is false.
    '''
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"Outputs already exist: {existing}; set overwrite=true."
        )


def _load_sae(path: Path, device: object) -> object:
    r'''Restore a trained TopK sparse autoencoder checkpoint.

    Parameters
    ----------
    path : pathlib.Path
        Checkpoint written by ``scripts/train_sae.py``.
    device : torch.device
        Device receiving the frozen encoder.

    Returns
    -------
    TopKSAE
        Restored model in evaluation mode.
    '''
    import torch

    from MyModel.interpret import TopKSAE

    payload = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )
    sae = TopKSAE(
        n_input=int(payload["n_input"]),
        n_dict=int(payload["n_dict"]),
        k=int(payload["k"]),
        k_aux=int(payload["k_aux"]),
        aux_alpha=float(payload["aux_alpha"]),
    )
    sae.load_state_dict(payload["state_dict"])
    sae.eval()
    sae.requires_grad_(False)
    return sae.to(device)


def _encode_area_weighted_series(
        sae: object,
        cache: np.ndarray,
        weights: np.ndarray,
        device: object,
        snapshots_per_batch: int,
        output_path: Path,
) -> None:
    r'''Stream cache snapshots into an atomic weighted feature series.

    Parameters
    ----------
    sae : TopKSAE
        Frozen feature encoder.
    cache : np.ndarray
        Cached activations shaped ``(snapshot, token, input)``.
    weights : np.ndarray
        Normalized token weights.
    device : torch.device
        Encoding device.
    snapshots_per_batch : int
        Number of complete snapshots encoded per iteration.
    output_path : pathlib.Path
        Final ``.npy`` destination.

    Raises
    ------
    ValueError
        If the batch size is invalid or encoded values are non-finite.
    '''
    import torch

    if snapshots_per_batch <= 0:
        raise ValueError("snapshots_per_batch must be positive.")
    n_snapshots, n_tokens, _ = cache.shape
    temporary = output_path.with_name(
        f".{output_path.name}.tmp.npy"
    )
    if temporary.exists():
        temporary.unlink()
    series = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=np.float32,
        shape=(sae.n_dict, n_snapshots),
    )
    token_weights = torch.as_tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )
    try:
        with torch.no_grad():
            for start in range(
                    0, n_snapshots, snapshots_per_batch,
            ):
                stop = min(
                    start + snapshots_per_batch, n_snapshots
                )
                chunk = np.asarray(
                    cache[start:stop], dtype=np.float32
                )
                batch = torch.from_numpy(chunk).to(device)
                acts, _ = sae.encode(
                    batch.reshape(-1, sae.n_input)
                )
                acts = acts.reshape(
                    stop - start, n_tokens, sae.n_dict
                )
                weighted = torch.einsum(
                    "btf,t->bf", acts, token_weights
                )
                values = weighted.T.float().cpu().numpy()
                if not np.all(np.isfinite(values)):
                    raise ValueError(
                        "Weighted series is non-finite."
                    )
                series[:, start:stop] = values
        series.flush()
    except BaseException:
        del series
        if temporary.exists():
            temporary.unlink()
        raise
    del series
    os.replace(temporary, output_path)
