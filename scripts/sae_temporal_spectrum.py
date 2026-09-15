#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Area-weighted temporal power spectra for learned SAE features.'''

# System modules
import csv
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

# External modules
import hydra
import numpy as np
from omegaconf import DictConfig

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


def _population_quantiles(
        result: SpectrumResult,
        frequencies_per_batch: int,
) -> dict[str, np.ndarray]:
    r'''Calculate exact feature-population quartiles in bounded chunks.

    Parameters
    ----------
    result : SpectrumResult
        Per-feature retained spectra.
    frequencies_per_batch : int
        Number of adjacent frequency bins reduced together.

    Returns
    -------
    dict[str, np.ndarray]
        Arrays named ``q25``, ``median``, and ``q75``.

    Raises
    ------
    ValueError
        If batch size is invalid or no valid feature remains.
    '''
    if frequencies_per_batch <= 0:
        raise ValueError(
            "frequencies_per_batch must be positive."
        )
    valid_power = result.normalized_power[result.valid_feature]
    if valid_power.shape[0] == 0:
        raise ValueError(
            "No temporally varying SAE features remain."
        )
    values = np.empty(
        (3, valid_power.shape[1]), dtype=np.float64
    )
    for start in range(
            0, valid_power.shape[1], frequencies_per_batch,
    ):
        stop = min(
            start + frequencies_per_batch,
            valid_power.shape[1],
        )
        values[:, start:stop] = np.quantile(
            np.asarray(
                valid_power[:, start:stop], dtype=np.float64
            ),
            [0.25, 0.5, 0.75],
            axis=0,
        )
    return {
        "q25": values[0],
        "median": values[1],
        "q75": values[2],
    }


def _validate_spectrum_outputs(
        result: SpectrumResult,
        quantiles: Mapping[str, np.ndarray],
) -> None:
    r'''Validate generated spectra and population curves.

    Parameters
    ----------
    result : SpectrumResult
        Generated feature spectra.
    quantiles : Mapping[str, np.ndarray]
        Population quartile arrays.

    Raises
    ------
    ValueError
        If shapes, values, or quantile ordering are invalid.
    '''
    expected = result.period_days.shape
    if result.frequency_cycles_per_day.shape != expected:
        raise ValueError(
            "Frequency and period axes have different shapes."
        )
    if (
        not np.all(np.isfinite(result.period_days))
        or np.any(result.period_days <= 0.0)
    ):
        raise ValueError("All retained periods must be finite and positive.")
    valid_power = result.normalized_power[result.valid_feature]
    if (
        not np.all(np.isfinite(valid_power))
        or np.any(valid_power < 0.0)
    ):
        raise ValueError(
            "Valid normalized spectra must be finite and nonnegative."
        )
    q25 = np.asarray(quantiles["q25"])
    median = np.asarray(quantiles["median"])
    q75 = np.asarray(quantiles["q75"])
    if (
        q25.shape != expected
        or median.shape != expected
        or q75.shape != expected
    ):
        raise ValueError(
            "Population curves do not match the period axis."
        )
    if not all(
            np.all(np.isfinite(item))
            for item in (q25, median, q75)
    ):
        raise ValueError("Population curves must be finite.")
    if np.any(q25 > median) or np.any(median > q75):
        raise ValueError("Population quantiles must be ordered.")


def _write_scores_csv(
        path: Path,
        rows: Sequence[Mapping[str, object]],
) -> None:
    r'''Atomically write one flat score row per SAE feature.

    Parameters
    ----------
    path : pathlib.Path
        Final CSV destination.
    rows : Sequence[Mapping[str, object]]
        Ordered score records.

    Raises
    ------
    ValueError
        If no feature score rows were supplied.
    '''
    if not rows:
        raise ValueError("Feature score rows cannot be empty.")
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open(
            "w", newline="", encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _write_summary_npz(
        path: Path,
        result: SpectrumResult,
        quantiles: Mapping[str, np.ndarray],
        targets: Mapping[str, float],
        metadata: Mapping[str, object],
        half_width_cycles_per_year: float,
) -> None:
    r'''Atomically save sorted population spectra and provenance.

    Parameters
    ----------
    path : pathlib.Path
        Final compressed-array destination.
    result : SpectrumResult
        Generated feature spectra.
    quantiles : Mapping[str, np.ndarray]
        Population quartiles.
    targets : Mapping[str, float]
        Target names and periods in days.
    metadata : Mapping[str, object]
        Source paths and sampling interval.
    half_width_cycles_per_year : float
        Common target-band frequency half-width.
    '''
    _validate_spectrum_outputs(result, quantiles)
    order = np.argsort(result.period_days)
    target_period = np.asarray(
        list(targets.values()), dtype=np.float64
    )
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        np.savez(
            handle,
            period_days=result.period_days[order],
            frequency_cycles_per_day=(
                result.frequency_cycles_per_day[order]
            ),
            power_q25=quantiles["q25"][order],
            power_median=quantiles["median"][order],
            power_q75=quantiles["q75"][order],
            target_names=np.asarray(list(targets)),
            target_period_days=target_period,
            target_frequency_cycles_per_day=(
                1.0 / target_period
            ),
            target_half_width_cycles_per_year=np.float64(
                half_width_cycles_per_year
            ),
            n_features=np.int64(len(result.valid_feature)),
            n_valid_features=np.int64(
                result.valid_feature.sum()
            ),
            excluded_feature_indices=np.flatnonzero(
                ~result.valid_feature
            ),
            sample_interval_hours=np.float64(
                metadata["sample_interval_hours"]
            ),
            nyquist_period_days=np.float64(
                result.nyquist_period_days
            ),
            source_cache_path=str(
                metadata["source_cache_path"]
            ),
            source_meta_path=str(metadata["source_meta_path"]),
            source_sae_path=str(metadata["source_sae_path"]),
            weight_definition="normalized_cos_latitude",
            time_axis_definition="sample_order_fixed_dt",
        )
    os.replace(temporary, path)


def _plot_population_spectrum(
        path: Path,
        result: SpectrumResult,
        quantiles: Mapping[str, np.ndarray],
        targets: Mapping[str, float],
        period_min_days: float,
        period_max_days: float,
        width_mm: float,
        height_mm: float,
        dpi: int,
) -> None:
    r'''Render the population spectrum as a single publication PNG.

    Parameters
    ----------
    path : pathlib.Path
        PNG destination.
    result : SpectrumResult
        Retained spectrum axes.
    quantiles : Mapping[str, np.ndarray]
        Median and interquartile power curves.
    targets : Mapping[str, float]
        Target names and periods in days.
    period_min_days : float
        Configured left boundary of the logarithmic period axis.
    period_max_days : float
        Configured right boundary of the logarithmic period axis.
    width_mm : float
        Figure width in millimetres.
    height_mm : float
        Figure height in millimetres.
    dpi : int
        Raster output resolution.

    Raises
    ------
    ValueError
        If the output is not PNG or the curves have no positive power.
    '''
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    if path.suffix.lower() != ".png":
        raise ValueError("The figure output must be PNG.")
    _validate_spectrum_outputs(result, quantiles)
    order = np.argsort(result.period_days)
    period = result.period_days[order]
    q25 = quantiles["q25"][order]
    median = quantiles["median"][order]
    q75 = quantiles["q75"][order]
    positive = np.concatenate(
        [q25[q25 > 0.0], median[median > 0.0]]
    )
    if positive.size == 0:
        raise ValueError(
            "Population spectrum has no positive power."
        )
    floor = float(positive.min()) * 0.5
    labels = {
        "semidiurnal": "12 h\nNyquist",
        "diurnal": "24 h",
        "semiannual": "6 months",
        "annual": "1 year",
    }
    style = {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Arial", "Helvetica", "DejaVu Sans", "sans-serif",
        ],
        "font.size": 7,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    }
    with mpl.rc_context(style):
        figure, axis = plt.subplots(
            figsize=(width_mm / 25.4, height_mm / 25.4)
        )
        axis.fill_between(
            period,
            np.maximum(q25, floor),
            np.maximum(q75, floor),
            color="#9ecae1",
            alpha=0.55,
            linewidth=0.0,
            label="25–75%",
        )
        axis.plot(
            period,
            np.maximum(median, floor),
            color="#08519c",
            linewidth=1.1,
            label="Median",
        )
        for name, target_period in targets.items():
            axis.axvline(
                target_period,
                color="#636363",
                linewidth=0.6,
                linestyle="--",
                alpha=0.65,
            )
            axis.text(
                target_period,
                0.98,
                labels[name],
                transform=axis.get_xaxis_transform(),
                ha="left",
                va="top",
                fontsize=5.5,
                rotation=90,
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(period_min_days, period_max_days)
        axis.set_xlabel("Period (days)")
        axis.set_ylabel("Normalized power")
        axis.legend(
            frameon=False, fontsize=6.0, loc="lower left"
        )
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(labelsize=6.0, width=0.6)
        figure.tight_layout(pad=0.4)
        temporary = path.with_name(
            f".{path.name}.tmp.png"
        )
        figure.savefig(
            temporary,
            dpi=int(dpi),
            format="png",
            facecolor="white",
            bbox_inches="tight",
        )
        plt.close(figure)
    os.replace(temporary, path)


def _validate_source_paths(
        cache_path: Path,
        meta_path: Path,
        sae_path: Path,
) -> None:
    r'''Require all source artifacts before starting expensive work.

    Parameters
    ----------
    cache_path : pathlib.Path
        Normalized activation cache.
    meta_path : pathlib.Path
        Cache metadata archive.
    sae_path : pathlib.Path
        Trained SAE checkpoint.

    Raises
    ------
    FileNotFoundError
        If any required source file is missing.
    '''
    for label, path in (
        ("cache", cache_path),
        ("metadata", meta_path),
        ("SAE checkpoint", sae_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")


def spectrum_task(cfg: DictConfig) -> None:
    r'''Run weighted encoding, spectral analysis, and PNG export.

    Parameters
    ----------
    cfg : DictConfig
        Composed Hydra configuration.
    '''
    import torch

    cache_path = Path(cfg.cache_path)
    meta_path = Path(cfg.meta_path)
    sae_path = Path(cfg.sae_path)
    out_dir = Path(cfg.out_dir)
    names = {
        key: str(value)
        for key, value in cfg.output_names.items()
    }
    paths = _output_paths(out_dir, names)
    _validate_source_paths(cache_path, meta_path, sae_path)
    _refuse_existing_outputs(paths, bool(cfg.overwrite))

    device = torch.device(
        cfg.device
        if cfg.get("device", None) is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    cache = np.load(cache_path, mmap_mode="r")
    with np.load(meta_path) as metadata:
        times = np.asarray(
            metadata["times"], dtype=np.float64
        )
        token_lat = np.asarray(
            metadata["token_lat"], dtype=np.float64
        )
    sae = _load_sae(sae_path, device)
    _validate_cache_metadata(
        cache.shape,
        times,
        token_lat,
        sae.n_input,
    )
    targets = {
        key: float(value)
        for key, value in cfg.targets.items()
    }
    _validate_period_limits(
        cache.shape[0],
        float(cfg.sample_interval_hours),
        float(cfg.period_min_days),
        float(cfg.period_max_days),
        list(targets.values()),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    main_logger.info(
        "Encoding %d snapshots on %s with cosine-latitude weights",
        cache.shape[0],
        device,
    )
    _encode_area_weighted_series(
        sae,
        cache,
        _area_weights(token_lat),
        device,
        int(cfg.snapshots_per_batch),
        paths["series"],
    )
    series = np.load(paths["series"], mmap_mode="r")
    result = _compute_normalized_spectra(
        series,
        float(cfg.sample_interval_hours),
        float(cfg.period_min_days),
        float(cfg.period_max_days),
        int(cfg.spectrum_features_per_batch),
    )
    scores = _score_features(
        result,
        targets,
        float(cfg.target_half_width_cycles_per_year),
        float(cfg.days_per_year),
        int(cfg.background_bins_per_side),
    )
    quantiles = _population_quantiles(
        result,
        int(cfg.quantile_frequencies_per_batch),
    )
    _validate_spectrum_outputs(result, quantiles)
    _write_scores_csv(paths["scores"], scores)
    _write_summary_npz(
        paths["summary"],
        result,
        quantiles,
        targets,
        {
            "sample_interval_hours": float(
                cfg.sample_interval_hours
            ),
            "source_cache_path": str(cache_path),
            "source_meta_path": str(meta_path),
            "source_sae_path": str(sae_path),
        },
        float(cfg.target_half_width_cycles_per_year),
    )
    _plot_population_spectrum(
        paths["figure"],
        result,
        quantiles,
        targets,
        float(cfg.period_min_days),
        float(cfg.period_max_days),
        float(cfg.figure_width_mm),
        float(cfg.figure_height_mm),
        int(cfg.figure_dpi),
    )
    main_logger.info(
        "Valid features: %d; excluded: %d",
        int(result.valid_feature.sum()),
        int((~result.valid_feature).sum()),
    )
    main_logger.info(
        "Frequency axis uses sample order and fixed dt=%.3f hours",
        float(cfg.sample_interval_hours),
    )
    for path in paths.values():
        main_logger.info("Wrote %s", path)


@hydra.main(
    version_base=None,
    config_path="../configs/",
    config_name="sae_spectrum",
)
def main_spectrum(cfg: DictConfig) -> None:
    r'''Run the configured area-weighted SAE spectrum workflow.

    Parameters
    ----------
    cfg : DictConfig
        Composed Hydra configuration.
    '''
    spectrum_task(cfg)


if __name__ == "__main__":
    main_spectrum()
