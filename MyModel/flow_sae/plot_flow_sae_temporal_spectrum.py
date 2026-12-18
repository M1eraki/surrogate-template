#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Temporal power spectra of the flow-SAE features, steps compared.

The flow counterpart of ``sae_temporal_spectrum``.  The strict flow
cache of ``flow_train_003`` stacks two Euler steps in blocks (rows
``[0, N)`` step 1, ``t = 0``; rows ``[N, 2N)`` step 25, ``t = 0.96``),
with the same dates in both, so it is no single time series.  One SAE
(``layer7_flow003_strict/dict_m8192_k128``) encodes both steps, but
each step feeds it different activations, so every feature has one
activation series per step, and every step gets its own spectra.

Per step, exactly as ``sae_temporal_spectrum`` does it, with its
functions: the step's block of the train cache (1979-2018) is encoded
and every feature reduced to its cos(latitude)-weighted mean over the
512 tokens, one value per six-hourly snapshot; each series is
de-meaned, Hann-windowed and Fourier transformed over the full record,
its one-sided power normalised to a total of one, and the population
of features summarised by the median and the 25-75% range of the
normalised power at every period.  Settings (sampling interval, period
range, targets, scores, figure size and resolution) are read from
``configs/sae/sae_spectrum.yaml``, the configuration of the
deterministic spectra.

All steps are drawn in one figure, on one log-log period axis: one
median line and one 25-75% band per step, with the marked periods of
the deterministic figure (24 h, 6 months, 1 year).  Every snapshot is
integrated from its own noise, so activation driven by the noise is
white in time and lifts the short periods of a step.

Outputs, in ``--output-dir`` (by default
``data/flow_sae/<cache>/<dict>/spectrum_train``): per step, ``step<n>/`` with
``area_weighted_series.npy`` (feature x time), its record
``series_provenance.json``, ``feature_timescale_scores.csv`` and
``spectrum_summary.npz`` as the deterministic script writes them; for
all steps ``figure_sae_timescales_steps01-25.png`` and
``timescale_summary_steps01-25.csv`` (per step: valid features, median
dominant period, median band power and share of features strongest in
every target band).  A series is reused while its record (cache, SAE,
step, samples) is unchanged, so a redraw does not encode again;
``--reencode`` forces it.

Examples
--------
Steps 1 and 25 of the train cache, 1979-2018::

    python -m MyModel.flow_sae.plot_flow_sae_temporal_spectrum

Step 25 only::

    python -m MyModel.flow_sae.plot_flow_sae_temporal_spectrum \
        --euler-steps 25
'''

# System modules
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__" and not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from MyModel.flow_sae import REPO_ROOT, dictionary_output_dir

# External modules
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

# Internal modules
from MyModel.flow_sae import group_flow_times_by_dominant_feature as gft
from MyModel.flow_sae import plot_flow_sae_feature_maps as pfm
from evaluation.sae import sae_temporal_spectrum as spectrum


__all__ = [
    "build_parser",
    "compute_step_spectrum",
    "encode_step_series",
    "load_spectrum_settings",
    "main",
    "plot_step_spectra",
    "step_summary_table",
]


CONFIG_PATH = REPO_ROOT / "configs" / "sae" / "sae_spectrum.yaml"
CACHE_PATH = gft.CACHE_DIR / "train.npy"
SAE_PATH = gft.SAE_PATH
OUTPUT_NAME = "spectrum_train"
FLOAT_SETTINGS = (
    "sample_interval_hours", "period_min_days", "period_max_days",
    "days_per_year", "target_half_width_cycles_per_year",
    "figure_width_mm", "figure_height_mm",
)
INT_SETTINGS = (
    "background_bins_per_side", "spectrum_features_per_batch",
    "quantile_frequencies_per_batch", "snapshots_per_batch",
    "figure_dpi",
)
SERIES_NAME = "area_weighted_series.npy"
PROVENANCE_NAME = "series_provenance.json"
SCORES_NAME = "feature_timescale_scores.csv"
SUMMARY_NAME = "spectrum_summary.npz"
# Colour-blind safe; step 1 vermillion, step 25 blue.
STEP_COLORS = ("#D55E00", "#0072B2", "#009E73", "#CC79A7")
BAND_ALPHA = 0.22
# Periods marked in the figure, as in the deterministic figure.
TARGET_LABELS = {
    "diurnal": "24 h",
    "semiannual": "6 months",
    "annual": "1 year",
}


def build_parser() -> argparse.ArgumentParser:
    r'''
    Command-line controls.

    Returns
    -------
    argparse.ArgumentParser
        Parser with paths, steps, settings file and run options.

    Examples
    --------
    >>> build_parser().parse_args([]).cache_path.name
    'train.npy'
    '''
    parser = argparse.ArgumentParser(
        description=(
            "Area-weighted temporal power spectra of the flow-SAE "
            "features, one per cached Euler step, in one figure."
        )
    )
    parser.add_argument("--cache-path", type=Path, default=CACHE_PATH)
    parser.add_argument("--sae-path", type=Path, default=SAE_PATH)
    parser.add_argument("--layer-index", type=int, default=gft.LAYER_INDEX)
    parser.add_argument(
        "--euler-steps", type=int, nargs="+", default=None,
        help="Euler steps counted from 1; default every cached step.",
    )
    parser.add_argument(
        "--spectrum-config", type=Path, default=CONFIG_PATH,
        help="Spectral and figure settings of the deterministic spectra.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help=f"Default: data/flow_sae/<cache>/<dict>/{OUTPUT_NAME}.",
    )
    parser.add_argument(
        "--snapshots-per-batch", type=int, default=None,
        help="Default: snapshots_per_batch of --spectrum-config.",
    )
    parser.add_argument(
        "--reencode", action="store_true",
        help="Encode again even if a step's series can be reused.",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--dpi", type=int, default=None,
        help="Default: figure_dpi of --spectrum-config.",
    )
    return parser


def load_spectrum_settings(path: Path) -> dict:
    r'''
    Read the spectral and figure settings of the deterministic spectra.

    Only plain values are read, so the file's interpolated paths are
    never resolved.

    Parameters
    ----------
    path : Path
        ``configs/sae/sae_spectrum.yaml`` or a file with its keys.

    Returns
    -------
    dict
        ``FLOAT_SETTINGS`` as floats, ``INT_SETTINGS`` as integers and
        ``targets``, target name to period in days.

    Raises
    ------
    FileNotFoundError
        If the file is missing.
    ValueError
        If a setting or the targets are missing.

    Examples
    --------
    >>> load_spectrum_settings(CONFIG_PATH)["sample_interval_hours"]
    6.0
    '''
    from omegaconf import OmegaConf

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing spectrum settings: {path}")
    config = OmegaConf.load(path)
    missing = [
        key for key in (*FLOAT_SETTINGS, *INT_SETTINGS, "targets")
        if key not in config
    ]
    if missing:
        raise ValueError(f"{path} lacks the settings {missing}.")
    settings = {key: float(config[key]) for key in FLOAT_SETTINGS}
    settings.update({key: int(config[key]) for key in INT_SETTINGS})
    settings["targets"] = {
        str(name): float(period)
        for name, period in config["targets"].items()
    }
    if not settings["targets"]:
        raise ValueError(f"{path} names no target period.")
    return settings


def _validate_args(args: argparse.Namespace) -> None:
    r'''
    Check the optional counts before anything is read.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Raises
    ------
    ValueError
        If ``--snapshots-per-batch`` or ``--dpi`` is given below 1.

    Examples
    --------
    >>> _validate_args(build_parser().parse_args([]))
    '''
    for name in ("snapshots_per_batch", "dpi"):
        value = getattr(args, name)
        if value is not None and int(value) < 1:
            raise ValueError(
                f"--{name.replace('_', '-')} must be at least 1, got "
                f"{value}."
            )


def _validate_sample_interval(stamps: np.ndarray, hours: float) -> None:
    r'''
    Require the cache's snapshot spacing to be the configured one.

    Parameters
    ----------
    stamps : np.ndarray
        ``datetime64[h]`` snapshot times.
    hours : float
        ``sample_interval_hours`` of the settings.

    Raises
    ------
    ValueError
        If the median spacing differs, which would mislabel every
        period.

    Examples
    --------
    >>> _validate_sample_interval(np.array(
    ...     ["2020-01-01T00", "2020-01-01T06"], dtype="datetime64[h]",
    ... ), 6.0)
    '''
    spacing = np.diff(np.asarray(stamps, dtype="datetime64[h]"))
    if spacing.size == 0:
        raise ValueError("A spectrum needs more than one snapshot.")
    median = float(np.median(spacing.astype(np.float64)))
    if not np.isclose(median, float(hours)):
        raise ValueError(
            f"The cache samples every {median:g} h, but the settings "
            f"assume a sampling interval of {float(hours):g} h."
        )


def _provenance(
        cache_path: Path,
        sae_path: Path,
        step: int,
        times: np.ndarray,
) -> dict:
    r'''
    Record what a step's series is computed from.

    Parameters
    ----------
    cache_path : Path
        Flow cache.
    sae_path : Path
        SAE checkpoint.
    step : int
        Euler step, from 1.
    times : np.ndarray
        Raw cached times of the step's rows.

    Returns
    -------
    dict
        Resolved paths and modification times of cache and SAE, the
        step, the number of samples and the first and last raw time.

    Examples
    --------
    >>> _provenance(cache, sae, 25, times)["euler_step"]
    ... # doctest: +SKIP
    25
    '''
    cache_path = Path(cache_path).resolve()
    sae_path = Path(sae_path).resolve()
    times = np.asarray(times, dtype=np.float64)
    return {
        "cache_path": str(cache_path),
        "cache_mtime_ns": int(cache_path.stat().st_mtime_ns),
        "sae_path": str(sae_path),
        "sae_mtime_ns": int(sae_path.stat().st_mtime_ns),
        "euler_step": int(step),
        "n_samples": int(times.size),
        "first_time": float(times[0]),
        "last_time": float(times[-1]),
    }


def _reusable_series(step_dir: Path, provenance: dict, n_dict: int) -> bool:
    r'''
    Tell whether a step's saved series matches its record.

    Parameters
    ----------
    step_dir : Path
        Directory of the step.
    provenance : dict
        Record of the current run, from ``_provenance``.
    n_dict : int
        Dictionary size of the SAE.

    Returns
    -------
    bool
        True if the series exists, its record equals ``provenance`` and
        it is shaped ``(n_dict, n_samples)``.

    Examples
    --------
    >>> _reusable_series(Path("missing"), {}, 8)
    False
    '''
    series_path = Path(step_dir) / SERIES_NAME
    record_path = Path(step_dir) / PROVENANCE_NAME
    if not (series_path.is_file() and record_path.is_file()):
        return False
    try:
        saved = json.loads(record_path.read_text())
    except json.JSONDecodeError:
        return False
    if saved != provenance:
        return False
    shape = np.load(series_path, mmap_mode="r").shape
    return shape == (int(n_dict), int(provenance["n_samples"]))


def encode_step_series(
        sae: object,
        rows: np.ndarray,
        token_lat: np.ndarray,
        device: object,
        snapshots_per_batch: int,
        step_dir: Path,
        provenance: dict,
        reencode: bool = False,
) -> Path:
    r'''
    Area-weighted series of every feature at one step, or the saved one.

    Encodes with ``sae_temporal_spectrum._encode_area_weighted_series``
    and writes the record only once the series is complete.

    Parameters
    ----------
    sae : TopKSAE
        Frozen encoder on ``device``.
    rows : np.ndarray
        The step's rows of the cache, ``(snapshot, token, input)``.
    token_lat : np.ndarray
        Token latitudes in degrees.
    device : torch.device
        Encoding device.
    snapshots_per_batch : int
        Snapshots encoded together.
    step_dir : Path
        Directory of the step.
    provenance : dict
        Record of the run, from ``_provenance``.
    reencode : bool, optional, default = False
        Encode even if the saved series matches.

    Returns
    -------
    Path
        The ``(feature, time)`` series.

    Examples
    --------
    >>> encode_step_series(sae, rows, lat, "cpu", 16, Path("step25"),
    ...                    record)  # doctest: +SKIP
    PosixPath('step25/area_weighted_series.npy')
    '''
    step_dir = Path(step_dir)
    step_dir.mkdir(parents=True, exist_ok=True)
    series_path = step_dir / SERIES_NAME
    if not reencode and _reusable_series(step_dir, provenance, sae.n_dict):
        print(f"Reusing {series_path}")
        return series_path
    record_path = step_dir / PROVENANCE_NAME
    # A stale record must not vouch for a series being rewritten.
    if record_path.exists():
        record_path.unlink()
    spectrum._encode_area_weighted_series(
        sae, rows, spectrum._area_weights(token_lat), device,
        int(snapshots_per_batch), series_path,
    )
    record_path.write_text(json.dumps(provenance, indent=2))
    print(f"Wrote {series_path}")
    return series_path


def compute_step_spectrum(series_path: Path, settings: dict) -> tuple:
    r'''
    Spectra, population quartiles and scores of one step's series.

    Parameters
    ----------
    series_path : Path
        ``(feature, time)`` series of the step.
    settings : dict
        Output of ``load_spectrum_settings``.

    Returns
    -------
    tuple
        ``SpectrumResult``, the quartiles ``q25``, ``median`` and
        ``q75``, and the score rows of every feature.

    Raises
    ------
    ValueError
        If the series cannot resolve the periods or no feature varies.

    Examples
    --------
    >>> result, quantiles, scores = compute_step_spectrum(
    ...     Path("step25/area_weighted_series.npy"), settings,
    ... )  # doctest: +SKIP
    '''
    series = np.load(series_path, mmap_mode="r")
    result = spectrum._compute_normalized_spectra(
        series, settings["sample_interval_hours"],
        settings["period_min_days"], settings["period_max_days"],
        settings["spectrum_features_per_batch"],
    )
    scores = spectrum._score_features(
        result, settings["targets"],
        settings["target_half_width_cycles_per_year"],
        settings["days_per_year"], settings["background_bins_per_side"],
    )
    quantiles = spectrum._population_quantiles(
        result, settings["quantile_frequencies_per_batch"],
    )
    spectrum._validate_spectrum_outputs(result, quantiles)
    return result, quantiles, scores


def step_summary_table(scores_by_step: dict, targets: dict) -> pd.DataFrame:
    r'''
    Compare the feature timescales of the steps.

    Parameters
    ----------
    scores_by_step : dict
        Score rows of ``_score_features`` by Euler step.
    targets : dict
        Target names and periods in days.

    Returns
    -------
    pd.DataFrame
        One row per step: ``euler_step``, ``n_features``,
        ``n_valid_features``, ``median_dominant_period_days`` and, per
        target, ``median_<target>_band_power`` and
        ``share_strongest_<target>`` over the valid features.

    Examples
    --------
    >>> rows = [{"valid": True, "dominant_period_days": 1.0,
    ...          "diurnal_band_power": 0.4, "strongest_target": "diurnal"}]
    >>> step_summary_table({25: rows}, {"diurnal": 1.0})[
    ...     "share_strongest_diurnal"].tolist()
    [1.0]
    '''
    summary = []
    for step, rows in scores_by_step.items():
        frame = pd.DataFrame(list(rows))
        valid = frame[frame["valid"].astype(bool)]
        row = {
            "euler_step": int(step),
            "n_features": int(len(frame)),
            "n_valid_features": int(len(valid)),
            "median_dominant_period_days": float(
                valid["dominant_period_days"].median()
            ),
        }
        for name in targets:
            row[f"median_{name}_band_power"] = float(
                valid[f"{name}_band_power"].median()
            )
            row[f"share_strongest_{name}"] = float(
                (valid["strongest_target"] == name).mean()
            ) if len(valid) else float("nan")
        summary.append(row)
    return pd.DataFrame(summary)


def plot_step_spectra(
        path: Path,
        spectra: list,
        settings: dict,
        dpi: int,
) -> Path:
    r'''
    Draw the population spectra of all steps on one period axis.

    The style, size and marked periods are those of the deterministic
    figure of ``sae_temporal_spectrum``; every step has its median line
    and its 25-75% band.

    Parameters
    ----------
    path : Path
        PNG destination.
    spectra : list
        One dict per step: ``step``, ``pseudo_time``, ``result``
        (``SpectrumResult``) and ``quantiles``.
    settings : dict
        Output of ``load_spectrum_settings``.
    dpi : int
        Raster resolution.

    Returns
    -------
    Path
        ``path``.

    Raises
    ------
    ValueError
        If there is no step, the steps have different period axes, the
        path is not a PNG or no curve has positive power.

    Examples
    --------
    >>> plot_step_spectra(Path("steps.png"), spectra, settings, 600)
    ... # doctest: +SKIP
    PosixPath('steps.png')
    '''
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    path = Path(path)
    if path.suffix.lower() != ".png":
        raise ValueError("The figure output must be PNG.")
    if not spectra:
        raise ValueError("No step to draw.")
    reference = np.sort(spectra[0]["result"].period_days)
    curves, positives = [], []
    for item in spectra:
        spectrum._validate_spectrum_outputs(
            item["result"], item["quantiles"],
        )
        order = np.argsort(item["result"].period_days)
        period = item["result"].period_days[order]
        if not np.array_equal(period, reference):
            raise ValueError("The steps have different period axes.")
        values = {
            key: np.asarray(item["quantiles"][key])[order]
            for key in ("q25", "median", "q75")
        }
        positives.extend(
            values[key][values[key] > 0.0] for key in ("q25", "median")
        )
        curves.append((item, period, values))
    positive = np.concatenate(positives)
    if positive.size == 0:
        raise ValueError("No step has positive power.")
    floor = float(positive.min()) * 0.5
    style = {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Arial", "Helvetica", "DejaVu Sans", "sans-serif",
        ],
        "font.size": spectrum.FIGURE_BASE_FONT_PT,
        "axes.linewidth": spectrum.FIGURE_AXES_LINEWIDTH,
        "legend.frameon": False,
    }
    with mpl.rc_context(style):
        figure, axis = plt.subplots(figsize=(
            settings["figure_width_mm"] / 25.4,
            settings["figure_height_mm"] / 25.4,
        ))
        handles, labels = [], []
        for index, (item, period, values) in enumerate(curves):
            color = STEP_COLORS[index % len(STEP_COLORS)]
            axis.fill_between(
                period, np.maximum(values["q25"], floor),
                np.maximum(values["q75"], floor), color=color,
                alpha=BAND_ALPHA, linewidth=0.0,
            )
            (line,) = axis.plot(
                period, np.maximum(values["median"], floor), color=color,
                linewidth=spectrum.FIGURE_CURVE_LINEWIDTH,
            )
            handles.append((
                Patch(facecolor=color, alpha=BAND_ALPHA, linewidth=0.0),
                line,
            ))
            labels.append(
                f"Step {int(item['step'])} "
                f"(t = {float(item['pseudo_time']):.2f})"
            )
        for name, target_period in settings["targets"].items():
            label = TARGET_LABELS.get(name)
            if label is None:
                continue
            axis.axvline(
                target_period, color="#636363",
                linewidth=spectrum.FIGURE_MARKER_LINEWIDTH,
                linestyle="--", alpha=0.65,
            )
            axis.text(
                target_period, 0.98, label,
                transform=axis.get_xaxis_transform(), ha="left",
                va="top", fontsize=spectrum.FIGURE_ANNOTATION_FONT_PT,
                rotation=90,
            )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(
            settings["period_min_days"], settings["period_max_days"],
        )
        axis.set_xlabel("Period (days)")
        axis.set_ylabel("Normalized power")
        axis.legend(
            handles, labels, title="Median and 25–75%",
            title_fontsize=spectrum.FIGURE_LEGEND_FONT_PT,
            fontsize=spectrum.FIGURE_LEGEND_FONT_PT, frameon=False,
            loc="upper left", bbox_to_anchor=spectrum.FIGURE_LEGEND_ANCHOR,
            borderaxespad=0.0,
        )
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.tick_params(
            labelsize=spectrum.FIGURE_TICK_FONT_PT,
            width=spectrum.FIGURE_MARKER_LINEWIDTH,
        )
        figure.tight_layout(pad=0.6)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp.png")
        figure.savefig(
            temporary, dpi=int(dpi), format="png", facecolor="white",
            bbox_inches="tight",
        )
        plt.close(figure)
    os.replace(temporary, path)
    print(f"Wrote {path}")
    return path


def main(argv: list[str] | None = None) -> None:
    r'''
    Encode or reuse every step's series, then compare their spectra.

    Parameters
    ----------
    argv : list[str] or None, optional
        Command-line arguments; None reads ``sys.argv``.

    Raises
    ------
    FileNotFoundError
        If the SAE checkpoint, the cache or the settings are missing.
    ValueError
        If an argument, the settings, the cache, its sampling or the
        SAE is unusable.

    Examples
    --------
    >>> main(["--euler-steps", "25"])  # doctest: +SKIP
    '''
    import torch

    args = build_parser().parse_args(argv)
    _validate_args(args)
    settings = load_spectrum_settings(args.spectrum_config)
    if not Path(args.sae_path).exists():
        raise FileNotFoundError(f"Missing SAE checkpoint: {args.sae_path}")
    cache_path = Path(args.cache_path)
    cache, meta, stamps = gft.load_flow_cache(cache_path, args.layer_index)
    _validate_sample_interval(stamps, settings["sample_interval_hours"])
    spectrum._validate_period_limits(
        int(stamps.size), settings["sample_interval_hours"],
        settings["period_min_days"], settings["period_max_days"],
        list(settings["targets"].values()),
    )
    steps = pfm._select_steps(
        meta, ",".join(str(step) for step in args.euler_steps or []),
    )
    device = torch.device(
        args.device if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    sae = pfm._load_checked_sae(
        args.sae_path, meta, cache, cache_path, device,
    )
    output_dir = Path(
        args.output_dir or dictionary_output_dir(args.sae_path) / OUTPUT_NAME
    )
    snapshots_per_batch = int(
        args.snapshots_per_batch or settings["snapshots_per_batch"]
    )
    n_snapshots = int(meta["n_dataset_snapshots"])
    times = np.asarray(meta["times"], dtype=np.float64)
    token_lat = np.asarray(meta["token_lat"], dtype=np.float64)
    meta_path = cache_path.with_name(f"{cache_path.stem}_meta.npz")
    print(
        f"Cache: {cache_path} ({stamps[0]} to {stamps[-1]}, "
        f"{stamps.size:,} snapshots per step)"
    )
    print(f"SAE: {args.sae_path} (n_dict={int(sae.n_dict)})")

    spectra, scores_by_step = [], {}
    for block, step, pseudo_time in steps:
        print(f"Euler step {step} (t = {pseudo_time:.2f})")
        rows = slice(block * n_snapshots, (block + 1) * n_snapshots)
        spectrum._validate_cache_metadata(
            cache[rows].shape, times[rows], token_lat, int(sae.n_input),
        )
        step_dir = output_dir / f"step{step:02d}"
        series_path = encode_step_series(
            sae, cache[rows], token_lat, device, snapshots_per_batch,
            step_dir,
            _provenance(cache_path, args.sae_path, step, times[rows]),
            args.reencode,
        )
        result, quantiles, scores = compute_step_spectrum(
            series_path, settings,
        )
        spectrum._write_scores_csv(step_dir / SCORES_NAME, scores)
        spectrum._write_summary_npz(
            step_dir / SUMMARY_NAME, result, quantiles,
            settings["targets"],
            {
                "sample_interval_hours": settings["sample_interval_hours"],
                "source_cache_path": str(cache_path),
                "source_meta_path": str(meta_path),
                "source_sae_path": str(args.sae_path),
            },
            settings["target_half_width_cycles_per_year"],
        )
        print(
            f"Valid features: {int(result.valid_feature.sum())} of "
            f"{result.valid_feature.size}"
        )
        spectra.append({
            "step": step, "pseudo_time": pseudo_time,
            "result": result, "quantiles": quantiles,
        })
        scores_by_step[step] = scores

    label = gft._steps_label([step for _, step, _ in steps])
    plot_step_spectra(
        output_dir / f"figure_sae_timescales_{label}.png", spectra,
        settings, int(args.dpi or settings["figure_dpi"]),
    )
    table = step_summary_table(scores_by_step, settings["targets"])
    table_path = output_dir / f"timescale_summary_{label}.csv"
    table.to_csv(table_path, index=False)
    print(f"Wrote {table_path}")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
