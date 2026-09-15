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
from dataclasses import dataclass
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


@dataclass(frozen=True)
class SpectrumResult:
    r'''Retained normalized spectra and feature-validity bookkeeping.

    Attributes
    ----------
    frequency_cycles_per_day : np.ndarray
        Retained positive frequencies.
    period_days : np.ndarray
        Period corresponding to each retained frequency.
    normalized_power : np.ndarray
        Per-feature power normalized over all positive frequencies.
    valid_feature : np.ndarray
        Mask selecting features with non-zero temporal variance.
    nyquist_period_days : float
        Shortest resolvable period for the configured sampling interval.
    '''

    frequency_cycles_per_day: np.ndarray
    period_days: np.ndarray
    normalized_power: np.ndarray
    valid_feature: np.ndarray
    nyquist_period_days: float


def _validate_period_limits(
        n_samples: int,
        sample_interval_hours: float,
        period_min_days: float,
        period_max_days: float,
        target_periods: Sequence[float],
) -> None:
    r'''Validate the requested period interval against FFT resolution.

    Parameters
    ----------
    n_samples : int
        Number of evenly ordered temporal samples.
    sample_interval_hours : float
        Fixed physical sampling interval in hours.
    period_min_days : float
        Shortest retained period.
    period_max_days : float
        Longest retained period.
    target_periods : Sequence[float]
        Named physical periods that must lie inside the interval.

    Raises
    ------
    ValueError
        If the interval or any target is not resolvable.
    '''
    interval = float(sample_interval_hours) / 24.0
    target = np.asarray(target_periods, dtype=np.float64)
    valid = (
        n_samples >= 3
        and interval > 0.0
        and period_min_days >= 2.0 * interval
        and period_max_days <= n_samples * interval
        and period_min_days < period_max_days
        and np.all(np.isfinite(target))
        and np.all(target >= period_min_days)
        and np.all(target <= period_max_days)
    )
    if not valid:
        raise ValueError(
            "Configured periods are outside the resolvable range."
        )


def _compute_normalized_spectra(
        series: np.ndarray,
        sample_interval_hours: float,
        period_min_days: float,
        period_max_days: float,
        features_per_batch: int,
) -> SpectrumResult:
    r'''Calculate full-record Hann-windowed one-sided periodograms.

    Parameters
    ----------
    series : np.ndarray
        Area-weighted series shaped ``(feature, time)``.
    sample_interval_hours : float
        Fixed physical interval between adjacent samples.
    period_min_days : float
        Shortest retained period.
    period_max_days : float
        Longest retained period.
    features_per_batch : int
        Number of feature FFTs evaluated together.

    Returns
    -------
    SpectrumResult
        Retained spectra and excluded-feature mask.

    Raises
    ------
    ValueError
        If inputs are non-finite, malformed, or unresolvable.
    '''
    values = np.asarray(series)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError(
            "Feature series must be finite and two-dimensional."
        )
    if features_per_batch <= 0:
        raise ValueError("features_per_batch must be positive.")
    n_features, n_samples = values.shape
    _validate_period_limits(
        n_samples,
        sample_interval_hours,
        period_min_days,
        period_max_days,
        [],
    )
    interval = float(sample_interval_hours) / 24.0
    frequency = np.fft.rfftfreq(n_samples, d=interval)[1:]
    period = 1.0 / frequency
    retained = (
        (period >= period_min_days)
        & (period <= period_max_days)
    )
    output = np.full(
        (n_features, int(retained.sum())),
        np.nan,
        dtype=np.float32,
    )
    valid = np.zeros(n_features, dtype=bool)
    window = np.hanning(n_samples)
    for start in range(0, n_features, features_per_batch):
        stop = min(start + features_per_batch, n_features)
        chunk = np.asarray(values[start:stop], dtype=np.float64)
        chunk -= chunk.mean(axis=1, keepdims=True)
        nonzero = np.sum(chunk * chunk, axis=1) > 0.0
        if not np.any(nonzero):
            continue
        transformed = np.fft.rfft(
            chunk[nonzero] * window[None, :],
            axis=1,
        )[:, 1:]
        power = np.abs(transformed) ** 2
        if n_samples % 2 == 0:
            power[:, :-1] *= 2.0
        else:
            power *= 2.0
        total = power.sum(axis=1, keepdims=True)
        usable = (
            np.isfinite(total[:, 0])
            & (total[:, 0] > 0.0)
        )
        index = start + np.flatnonzero(nonzero)[usable]
        normalized = power[usable] / total[usable]
        output[index] = normalized[:, retained].astype(
            np.float32
        )
        valid[index] = True
    return SpectrumResult(
        frequency_cycles_per_day=frequency[retained],
        period_days=period[retained],
        normalized_power=output,
        valid_feature=valid,
        nyquist_period_days=2.0 * interval,
    )


def _target_indices(
        frequency: np.ndarray,
        period_days: float,
        half_width_cycles_per_year: float,
        days_per_year: float,
) -> np.ndarray:
    r'''Return FFT indices inside a fixed-width target-frequency band.

    Parameters
    ----------
    frequency : np.ndarray
        Retained frequencies in cycles per day.
    period_days : float
        Target period in days.
    half_width_cycles_per_year : float
        Common target half-width in cycles per year.
    days_per_year : float
        Conversion between annual and daily frequency.

    Returns
    -------
    np.ndarray
        Integer indices inside the clipped target band.
    '''
    center = 1.0 / float(period_days)
    half_width = (
        float(half_width_cycles_per_year) / float(days_per_year)
    )
    lower = max(0.0, center - half_width)
    upper = min(float(frequency.max()), center + half_width)
    return np.flatnonzero(
        (frequency >= lower) & (frequency <= upper)
    )


def _local_peak_ratio(
        frequency: np.ndarray,
        power: np.ndarray,
        band: np.ndarray,
        bins_per_side: int,
) -> float:
    r'''Compare target peak power with nearby median background.

    Parameters
    ----------
    frequency : np.ndarray
        Retained frequency axis.
    power : np.ndarray
        Normalized power for one feature.
    band : np.ndarray
        Indices belonging to the target band.
    bins_per_side : int
        Maximum background bins taken on each available side.

    Returns
    -------
    float
        Peak-to-background ratio, or NaN without valid background.
    '''
    order = np.argsort(frequency)
    positions = np.flatnonzero(np.isin(order, band))
    first = int(positions.min())
    last = int(positions.max())
    background_positions = np.concatenate(
        [
            np.arange(max(0, first - bins_per_side), first),
            np.arange(
                last + 1,
                min(len(order), last + 1 + bins_per_side),
            ),
        ]
    )
    background = power[order[background_positions]]
    background = background[
        np.isfinite(background) & (background > 0.0)
    ]
    if background.size == 0:
        return float("nan")
    return float(
        power[band].max() / np.median(background)
    )


def _score_features(
        result: SpectrumResult,
        targets: Mapping[str, float],
        half_width_cycles_per_year: float,
        days_per_year: float,
        background_bins_per_side: int,
) -> list[dict[str, object]]:
    r'''Calculate dominant-period and named-band scores per feature.

    Parameters
    ----------
    result : SpectrumResult
        Normalized retained feature spectra.
    targets : Mapping[str, float]
        Ordered names and target periods in days.
    half_width_cycles_per_year : float
        Common target frequency half-width.
    days_per_year : float
        Frequency-unit conversion constant.
    background_bins_per_side : int
        Nearby non-band bins used on each side.

    Returns
    -------
    list[dict[str, object]]
        One flat score record per feature.

    Raises
    ------
    ValueError
        If a target band contains no retained FFT bin.
    '''
    bands = {
        name: _target_indices(
            result.frequency_cycles_per_day,
            period,
            half_width_cycles_per_year,
            days_per_year,
        )
        for name, period in targets.items()
    }
    if any(indices.size == 0 for indices in bands.values()):
        raise ValueError(
            "At least one target band has no FFT bin."
        )
    rows = []
    for feature_index, is_valid in enumerate(
            result.valid_feature,
    ):
        row: dict[str, object] = {
            "feature_index": feature_index,
            "valid": bool(is_valid),
            "dominant_period_days": float("nan"),
            "dominant_normalized_power": float("nan"),
        }
        for name in targets:
            row[f"{name}_band_power"] = float("nan")
            row[f"{name}_peak_to_background"] = float("nan")
        row["strongest_target"] = ""
        if is_valid:
            power = result.normalized_power[feature_index]
            peak_index = int(np.argmax(power))
            row["dominant_period_days"] = float(
                result.period_days[peak_index]
            )
            row["dominant_normalized_power"] = float(
                power[peak_index]
            )
            band_power = {}
            for name, indices in bands.items():
                band_power[name] = float(power[indices].sum())
                row[f"{name}_band_power"] = band_power[name]
                ratio_name = f"{name}_peak_to_background"
                row[ratio_name] = _local_peak_ratio(
                    result.frequency_cycles_per_day,
                    power,
                    indices,
                    background_bins_per_side,
                )
            row["strongest_target"] = max(
                band_power,
                key=band_power.__getitem__,
            )
        rows.append(row)
    return rows
