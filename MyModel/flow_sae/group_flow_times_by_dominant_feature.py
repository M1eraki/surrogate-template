#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Group the flow test times by their leading SAE features, per step.

The flow counterpart of ``group_times_by_dominant_feature``.  The flow
model ``flow_train_003`` integrates 25 Euler steps, and its strict SAE
(``layer7_flow003_strict/dict_m8192_k128``) was trained on block 7 at
step 1 (``t = 0``) and step 25 (``t = 0.96``).  By default the script
reads the all-step test cache
``data/flow_sae/layer7_flow003_strict/all_steps/test.npy`` (written by
``cache_flow_activations --config-name sae/sae_cache_flow_test_all``),
which stacks the 25 steps in blocks with the same times in each; the
two-step ``test.npy`` of the training cache is read the same way.  The
deterministic script cannot read either: it needs one strictly
increasing time axis.  This script takes the block of one step, selects
the period in it, and from there runs the functions of
``group_times_by_dominant_feature`` unchanged -- scores, positions,
groups, tables and figures -- once per step, each step on its own.

Period and settings are those of the deterministic figures of
``layer7_graphcast_strict/dict_m8192_k128``: calendar 2020 (the
deterministic script's defaults, the same 1,464 six-hourly initial
conditions of the same test store), features ordered by their 512-token
sum, positions 1 to 10, positions 1-3 in one figure, no figure title.
The ``(r<n>)`` of a group is the feature's total-activation rank at
that step over the period, i.e. its rank in ``plot_flow_sae_feature_maps``
for the same step.

Common ranks across initial times and Euler steps
    For multiple steps, <stem>_<steps>_common/ contains A_pairs.csv
    (all time-step pairs), B_trajectories.csv (one feature throughout,
    denominator all initial times), B_times.csv (blank when changed),
    C_strict.csv (same position on every pair), summary.csv and figures.
    step_rank_counts.csv and its PNG and PDF show the number of initial
    times per feature at each Euler step for positions 1 through 5.
    Positions 6 through 10 are written separately as step_rank_counts_6-10
    (CSV, PNG, PDF) when requested.
    These use individual ranks before averaging, independent of the
    tolerance for the older period-mean analysis below.

Features stable across the steps
    With two steps or more, the token sum of feature ``j`` at time
    ``t`` and step ``n``, :math:`S_j(t, n) = \sum_p z_{t,p,j}`, sets
    two conditions, whatever ``--peak-selection-mode``.  The feature
    is *active throughout* when :math:`S_j(t, n) > 0` at every time and
    every step, i.e. it fires at one token at least.  Its rank at step
    ``n`` is that of its mean :math:`\bar S_j(n) = \frac1T \sum_t
    S_j(t, n)` among all features, 1 being the largest: the ``(r<n>)``
    of the groups.  A feature active throughout is *stable* when its
    ranks over the steps differ by ``--rank-tolerance`` at most (0: the
    same rank at every step).

Outputs, in ``--output-dir`` (by default
``data/flow_sae/sae_dominant_feature_groups_<cache>_<dict>``, e.g.
``..._layer7_flow003_strict_dict_m8192_k128``), with ``<stem>`` =
``dominant_feature_groups_sum_20200101_20201231`` and ``<steps>`` the
selected steps (``steps01to25`` for all 25, ``steps01-25`` for steps 1
and 25):

* per step: ``<stem>_step<n>_times.csv``, ``_groups.csv`` and
  ``_summary.csv``; for the steps of ``--figure-steps`` (by default
  the first and the last selected step) also
  ``<stem>_step<n>_positions1-2-3.png`` and
  ``<stem>_step<n>_position<r>.png``, as the deterministic script
  writes them;
* ``<stem>_<steps>_comparison.csv``: per step and position, the share
  of times whose feature at that position is the same as at the last
  selected step, and both steps' number of groups and largest group;
* ``<stem>_<steps>_stable_features.csv``: one row per feature active
  throughout, with its rank and mean at every step, the spread of its
  ranks and whether it is stable;
* ``<stem>_<steps>_stable_features.png``: rank (left) and mean
  (right) of the stable features against the step, in colour, over the
  other features active throughout whose best rank is within
  ``--background-top``, in grey.

Climatology correlation
    For every step of ``--correlation-steps`` (by default the first and
    the last selected step), the feature of the largest group at each
    of ``--correlation-positions`` (1 and 2; the ``largest_feature`` of
    the step's summary, chosen by that step's own grouping) is
    correlated with the climatology as
    ``correlate_sae_features_with_climatology`` does it for the
    deterministic SAE: the per-token time-mean activation over the
    period, zeros included, against every climatological field
    (``climatology_time_mean.nc``) pooled to the 512 tokens, Pearson r
    over the tokens.  The time mean is accumulated in the same encoding
    pass as the grouping.  The token layout is checked against the
    token coordinates of the flow cache.  These steps share one figure,
    one column per step and position (steps 1 and 25, positions 1 and
    2: 2 rows x 4 columns), profiles of r by pressure level above bars
    of the surface variables:
    ``climatology_correlation_sum_20200101_20201231_steps01-25.png``,
    with the long table (``.csv``, every measure of
    ``correlation_table`` plus ``step``, ``position`` and
    ``group_fraction``) and the r table with one column per panel
    (``_wide.csv``).  Feature indices of the flow and deterministic
    SAEs are unrelated; only the profiles compare.

Examples
--------
All 25 steps over 2020: the tables of every step, the group figures and
the climatology correlation of steps 1 and 25, the comparison with
step 25 and the stable features::

    python -m MyModel.flow_sae.group_flow_times_by_dominant_feature

Ranks allowed to differ by 2, group figures of every 6th step::

    python -m MyModel.flow_sae.group_flow_times_by_dominant_feature \
        --rank-tolerance 2 --figure-steps 1 7 13 19 25

Steps 1 and 25 of the two-step training cache::

    python -m MyModel.flow_sae.group_flow_times_by_dominant_feature \
        --cache-path data/sae/layer7_flow003_strict/test.npy

Another dictionary, into its own default directory::

    python -m MyModel.flow_sae.group_flow_times_by_dominant_feature \
        --sae-path data/sae/layer7_flow003_strict/dict_m16384_k128/sae_best.pt

Step 25 only, ordered by spatial maxima, without the correlation::

    python -m MyModel.flow_sae.group_flow_times_by_dominant_feature \
        --euler-steps 25 --peak-selection-mode max \
        --correlation-positions
'''

# System modules
from __future__ import annotations

import argparse
from pathlib import Path

if __name__ == "__main__" and not __package__:  # pragma: no cover
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from MyModel.flow_sae import REPO_ROOT, RESULTS_DIR, group_output_dir

# External modules
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

# Internal modules
from evaluation.sae import correlate_sae_features_with_climatology as corr
from evaluation.sae import group_times_by_dominant_feature as groups
from evaluation.sae import plot_sae_feature_peak_variables as peaks
from MyModel.flow_sae import plot_flow_sae_feature_maps as pfm


__all__ = [
    "build_parser",
    "common_rank_tables",
    "compare_steps",
    "correlation_features",
    "group_step",
    "load_climatology_fields",
    "load_flow_cache",
    "main",
    "plot_stable_features",
    "render_step",
    "score_times_with_mean",
    "stable_feature_table",
    "step_correlation_table",
    "write_correlations",
]


CACHE_DIR = REPO_ROOT / "data/sae/layer7_flow003_strict"
# Two-step test cache of the training run: steps 1 and 25.
CACHE_PATH = CACHE_DIR / "test.npy"
# All 25 steps, written with sae/sae_cache_flow_test_all.
ALL_STEPS_CACHE_PATH = (
    RESULTS_DIR / "layer7_flow003_strict" / "all_steps" / "test.npy"
)
SAE_PATH = CACHE_DIR / "dict_m8192_k128/sae_best.pt"
LAYER_INDEX = 7
# Positions of the deterministic run, whose summary lists 1 to 10; the
# deterministic script's own default is 6.
DEFAULT_POSITIONS = 10
DEFAULT_CORRELATION_POSITIONS = (1, 2)
CORRELATION_MEASURE = "r"
CORRELATION_PREFIX = "climatology_correlation"
DEFAULT_RANK_TOLERANCE = 0
DEFAULT_BACKGROUND_TOP = 20
STABLE_SUFFIX = "stable_features"
# Okabe-Ito hues of the stable features, in rank order; markers change
# once the hues are used up.
STABLE_COLORS = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9",
    "#000000",
)
STABLE_MARKERS = ("o", "s", "D", "^")
BACKGROUND_COLOR = "#BBBBBB"
# Ranks above this are drawn on a logarithmic axis.
LOG_RANK_ABOVE = 30
STABLE_FIGSIZE = (16.0, 6.5)
STABLE_FONT_SIZE = 16


def build_parser() -> argparse.ArgumentParser:
    r'''
    Command-line controls.

    Period, scoring and figure defaults are read from the parser of
    ``group_times_by_dominant_feature``, and the climatology paths from
    that of ``correlate_sae_features_with_climatology``, so the scripts
    keep the same settings.

    Returns
    -------
    argparse.ArgumentParser
        Parser with paths, steps, period, scoring, correlation, stable
        feature and plotting options.

    Examples
    --------
    >>> build_parser().parse_args([]).positions
    10
    >>> build_parser().parse_args([]).correlation_positions
    [1, 2]
    '''
    reference = groups.build_parser()
    climatology = corr.build_parser()
    parser = argparse.ArgumentParser(
        description=(
            "Group the flow test times of every cached Euler step by the "
            "SAE feature at each position of their activation ranking, "
            "and find the features of the same rank at every step."
        )
    )
    parser.add_argument(
        "--cache-path", type=Path, default=ALL_STEPS_CACHE_PATH,
        help="Flow cache; default the all-step test cache (25 steps).",
    )
    parser.add_argument("--sae-path", type=Path, default=SAE_PATH)
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Default: data/flow_sae/sae_dominant_feature_groups_<sae>.",
    )
    parser.add_argument(
        "--euler-steps", type=int, nargs="+", default=None,
        help="Euler steps counted from 1; default every cached step.",
    )
    parser.add_argument("--layer-index", type=int, default=LAYER_INDEX)
    parser.add_argument(
        "--start-time", default=reference.get_default("start_time"),
    )
    parser.add_argument(
        "--end-time", default=reference.get_default("end_time"),
        help="Exclusive end of the period.",
    )
    parser.add_argument(
        "--peak-selection-mode", choices=("max", "sum"),
        default=reference.get_default("peak_selection_mode"),
        help="Score each feature by the max or sum over the 512 tokens.",
    )
    parser.add_argument(
        "--positions", type=int, default=DEFAULT_POSITIONS,
        help="Group by the 1st to this most active feature, separately.",
    )
    parser.add_argument(
        "--top-groups", type=int,
        default=reference.get_default("top_groups"),
        help="Largest groups drawn by name; the rest are pooled.",
    )
    parser.add_argument(
        "--combine-positions", type=int, nargs="*",
        default=list(reference.get_default("combine_positions")),
        help=(
            "Positions drawn together in one figure, one row each; give "
            "none to draw every position separately."
        ),
    )
    parser.add_argument(
        "--figure-steps", type=int, nargs="*", default=None,
        help=(
            "Steps whose group figures are drawn; the tables are written "
            "for every step. Default the first and the last selected "
            "step; give none to draw no group figure."
        ),
    )
    parser.add_argument(
        "--correlation-positions", type=int, nargs="*",
        default=list(DEFAULT_CORRELATION_POSITIONS),
        help=(
            "Positions whose largest-group feature is correlated with "
            "the climatology, per step; give none to skip."
        ),
    )
    parser.add_argument(
        "--correlation-steps", type=int, nargs="*", default=None,
        help=(
            "Steps correlated with the climatology. Default the first "
            "and the last selected step; give none to skip."
        ),
    )
    parser.add_argument(
        "--rank-tolerance", type=int, default=DEFAULT_RANK_TOLERANCE,
        help=(
            "Largest spread of a stable feature's rank over the steps; "
            "0 asks for the same rank at every step."
        ),
    )
    parser.add_argument(
        "--background-top", type=int, default=DEFAULT_BACKGROUND_TOP,
        help=(
            "Other features active throughout are drawn in grey when "
            "their best rank is at most this; 0 draws none."
        ),
    )
    parser.add_argument(
        "--clim-mean-path", type=Path,
        default=climatology.get_default("clim_mean_path"),
        help="Time-mean climatology; built from --clim-path when missing.",
    )
    parser.add_argument(
        "--clim-path", type=Path,
        default=climatology.get_default("clim_path"),
    )
    parser.add_argument(
        "--snapshots-per-batch", type=int,
        default=reference.get_default("snapshots_per_batch"),
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--dpi", type=int, default=reference.get_default("dpi"),
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    r'''
    Check the counts before the cache is read.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Raises
    ------
    ValueError
        If ``--positions``, ``--top-groups`` or
        ``--snapshots-per-batch`` is below 1, ``--rank-tolerance`` or
        ``--background-top`` below 0, or a correlation position is
        repeated or not among the grouped positions.

    Examples
    --------
    >>> _validate_args(build_parser().parse_args([]))
    '''
    for name in ("positions", "top_groups", "snapshots_per_batch"):
        value = int(getattr(args, name))
        if value < 1:
            raise ValueError(
                f"--{name.replace('_', '-')} must be at least 1, got "
                f"{value}."
            )
    for name in ("rank_tolerance", "background_top"):
        value = int(getattr(args, name))
        if value < 0:
            raise ValueError(
                f"--{name.replace('_', '-')} must be at least 0, got "
                f"{value}."
            )
    chosen = [int(position) for position in args.correlation_positions or []]
    outside = [
        position for position in chosen
        if not 1 <= position <= int(args.positions)
    ]
    if outside:
        raise ValueError(
            f"--correlation-positions must lie in [1, {int(args.positions)}]"
            f" (the grouped positions), got {outside}."
        )
    if len(set(chosen)) != len(chosen):
        raise ValueError(
            f"--correlation-positions must be distinct, got {chosen}."
        )


def _resolve_steps(
        requested: list | None,
        selected: list,
        cached: list,
        option: str,
) -> list:
    r'''
    Return the selected steps an option names.

    Parameters
    ----------
    requested : list or None
        Steps given to the option, counted from 1; None takes the first
        and the last selected step.
    selected : list
        Steps grouped, counted from 1.
    cached : list
        Steps the cache holds, counted from 1.
    option : str
        Option name, for the message.

    Returns
    -------
    list
        The requested steps that are selected, in increasing order;
        cached steps that are not selected are left out.

    Raises
    ------
    ValueError
        If a requested step is not cached.

    Examples
    --------
    >>> _resolve_steps(None, [3, 1, 2], [1, 2, 3], "--figure-steps")
    [1, 3]
    >>> _resolve_steps([2, 5], [1, 2], [1, 2, 5], "--figure-steps")
    [2]
    '''
    ordered = sorted(int(step) for step in selected)
    if requested is None:
        return sorted({ordered[0], ordered[-1]})
    asked = {int(step) for step in requested}
    missing = sorted(asked - {int(step) for step in cached})
    if missing:
        raise ValueError(
            f"{option} {missing} are not cached; the cache holds steps "
            f"{sorted(int(step) for step in cached)}."
        )
    return sorted(asked & set(ordered))


def load_flow_cache(cache_path: Path, layer_index: int) -> tuple:
    r'''
    Memory-map a strict flow cache and read its snapshot times.

    Parameters
    ----------
    cache_path : Path
        ``<split>.npy`` flow cache.
    layer_index : int
        Block the cache has to hold.

    Returns
    -------
    tuple
        The memory-mapped cache, its metadata and the ``datetime64[h]``
        time of every snapshot, shared by all cached steps.

    Raises
    ------
    FileNotFoundError
        If the cache or its metadata is missing.
    ValueError
        If it is not a strict flow cache of the block, or its rows,
        steps and times disagree.

    Examples
    --------
    >>> cache, meta, stamps = load_flow_cache(CACHE_PATH, 7)
    ... # doctest: +SKIP
    '''
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        raise FileNotFoundError(f"Missing cache: {cache_path}")
    meta = pfm._load_meta(cache_path)
    pfm._validate_flow_meta(meta, cache_path, int(layer_index))
    cache = np.load(cache_path, mmap_mode="r")
    pfm._validate_cache(cache, meta, cache_path)
    return cache, meta, pfm._snapshot_times(meta, int(cache.shape[0]))


def score_times_with_mean(
        sae: object,
        cache: np.ndarray,
        device: object,
        snapshots_per_batch: int,
        peak_selection_mode: str = "sum",
        n_top: int = DEFAULT_POSITIONS + 1,
) -> tuple:
    r'''
    ``score_times`` of the deterministic script, plus mean maps and use.

    One encoding pass gives what ``groups.score_times`` returns,
    computed the same way, the per-token time mean of every feature,
    zeros included, :math:`\bar A_j(p) = \frac1T \sum_t A_j(t, p)`, the
    ``mean`` that ``correlate_sae_features_with_climatology``
    correlates, and the number of times at which each feature's token
    sum :math:`S_j(t) = \sum_p A_j(t, p)` is positive.

    Parameters
    ----------
    sae : TopKSAE
        Frozen encoder on ``device``.
    cache : np.ndarray
        Activations shaped ``(snapshot, token, input)``.
    device : torch.device
        Encoding device.
    snapshots_per_batch : int
        Snapshots encoded together.
    peak_selection_mode : {"max", "sum"}, optional, default = "sum"
        Aggregation over the tokens.
    n_top : int, optional, default = DEFAULT_POSITIONS + 1
        Positions kept per time, at most the dictionary size.

    Returns
    -------
    tuple
        Scores and features shaped ``(snapshot, n_top)``, largest
        first, the total activation of every feature, the float64
        time-mean activation ``(token, feature)`` and the int64 number
        of times with a positive token sum, per feature.

    Raises
    ------
    ValueError
        If the mode, batch size or ``n_top`` is invalid, or the cache
        holds no snapshot.

    Examples
    --------
    >>> scores, features, totals, mean, active = score_times_with_mean(
    ...     sae, rows, "cpu", 8, n_top=11,
    ... )  # doctest: +SKIP
    >>> mean.shape  # doctest: +SKIP
    (512, 8192)
    '''
    import torch

    if peak_selection_mode not in ("max", "sum"):
        raise ValueError(
            f"peak_selection_mode must be 'max' or 'sum', got "
            f"{peak_selection_mode!r}."
        )
    if int(snapshots_per_batch) <= 0:
        raise ValueError("snapshots_per_batch must be positive.")
    n_dict = int(sae.n_dict)
    if not 1 <= int(n_top) <= n_dict:
        raise ValueError(f"n_top must lie in [1, {n_dict}], got {n_top}.")
    n_snapshots, n_tokens = (int(size) for size in cache.shape[:2])
    if n_snapshots == 0:
        raise ValueError("The cache holds no snapshot to encode.")
    batch = int(snapshots_per_batch)
    top_scores = np.empty((n_snapshots, int(n_top)), dtype=np.float64)
    top_features = np.empty((n_snapshots, int(n_top)), dtype=np.int64)
    totals = torch.zeros(n_dict, dtype=torch.float64, device=device)
    active = torch.zeros(n_dict, dtype=torch.int64, device=device)
    token_sums = torch.zeros(
        (n_tokens, n_dict), dtype=torch.float64, device=device,
    )
    with torch.no_grad():
        for start in range(0, n_snapshots, batch):
            stop = min(start + batch, n_snapshots)
            acts = peaks._encode(sae, cache[start:stop], device)
            token_sums += acts.double().sum(dim=0)
            sums = acts.sum(dim=1)
            totals += sums.double().sum(dim=0)
            active += (sums > 0).sum(dim=0)
            scores = sums if peak_selection_mode == "sum" else (
                acts.amax(dim=1)
            )
            values, indices = scores.topk(int(n_top), dim=1)
            top_scores[start:stop] = values.double().cpu().numpy()
            top_features[start:stop] = indices.cpu().numpy()
            if (start // batch) % 50 == 0:
                print(f"Encoded {stop} / {n_snapshots} snapshots")
    mean = (token_sums / n_snapshots).cpu().numpy()
    return (
        top_scores, top_features, totals.cpu().numpy(), mean,
        active.cpu().numpy().astype(np.int64),
    )


def group_step(
        sae: object,
        cache: np.ndarray,
        stamps: np.ndarray,
        device: object,
        positions: int,
        peak_selection_mode: str = "sum",
        snapshots_per_batch: int = 8,
) -> tuple:
    r'''
    Group the times of one step as the deterministic script does.

    Parameters
    ----------
    sae : TopKSAE
        Frozen encoder on ``device``.
    cache : np.ndarray
        Rows of one step over the period, ``(snapshot, token, input)``.
    stamps : np.ndarray
        Their times.
    device : torch.device
        Encoding device.
    positions : int
        Positions grouped by, from the dominant feature.
    peak_selection_mode : {"max", "sum"}, optional, default = "sum"
        Aggregation over the tokens.
    snapshots_per_batch : int, optional, default = 8
        Snapshots encoded together.

    Returns
    -------
    tuple
        The time table, the group table of every position and the
        summary table of ``group_times_by_dominant_feature``, the
        time-mean activation ``(token, feature)`` of the same pass, and
        the step's activity: ``mean_sum`` (mean token sum per feature),
        ``rank`` (its total-activation rank, 1 = largest), ``n_active``
        (times with a positive token sum) and ``n_times``.

    Raises
    ------
    ValueError
        If rows and times disagree.

    Examples
    --------
    >>> times, table, summary, mean, activity = group_step(
    ...     sae, rows, stamps, device, 10,
    ... )  # doctest: +SKIP
    '''
    if int(cache.shape[0]) != int(np.asarray(stamps).size):
        raise ValueError(
            f"{int(cache.shape[0])} rows but {np.asarray(stamps).size} "
            "times."
        )
    # One extra position gives the last one its next-score ratio.
    n_top = min(int(positions) + 1, int(sae.n_dict))
    top_scores, top_features, totals, mean, active = score_times_with_mean(
        sae, cache, device, int(snapshots_per_batch),
        peak_selection_mode, n_top,
    )
    times = groups.time_table(stamps, top_scores, top_features)
    ranks = groups.total_ranks(totals)
    kept = range(1, min(int(positions), n_top) + 1)
    table = pd.concat(
        [groups.group_table(times, ranks, position) for position in kept],
        ignore_index=True,
    )
    n_times = int(cache.shape[0])
    activity = {
        "mean_sum": np.asarray(totals, dtype=np.float64) / n_times,
        "rank": ranks,
        "n_active": active,
        "n_times": n_times,
    }
    return times, table, groups.summary_table(table), mean, activity


def render_step(
        table: pd.DataFrame,
        combine_positions: list,
        stem: str,
        output_dir: Path,
        top_groups: int = 15,
        dpi: int = 300,
) -> list:
    r'''
    Draw one step's figures as the deterministic script draws them.

    Parameters
    ----------
    table : pd.DataFrame
        Group table of every position.
    combine_positions : list
        Positions drawn together in one figure; the others get one
        figure each.
    stem : str
        File-name stem of the step.
    output_dir : Path
        Destination directory.
    top_groups : int, optional, default = 15
        Groups drawn by name per position.
    dpi : int, optional, default = 300
        Raster resolution.

    Returns
    -------
    list
        Paths of the figures written.

    Examples
    --------
    >>> render_step(table, [1, 2, 3], "stem", Path("out"))
    ... # doctest: +SKIP
    [PosixPath('out/stem_positions1-2-3.png'), ...]
    '''
    output_dir = Path(output_dir)
    kept = sorted(int(position) for position in table["position"].unique())
    combined = [
        int(position) for position in (combine_positions or [])
        if int(position) in kept
    ]
    written = []
    if combined:
        label = "-".join(str(position) for position in combined)
        path = output_dir / f"{stem}_positions{label}.png"
        figure = groups.plot_position_groups(
            table, combined, stem, path, top_groups, dpi,
        )
        plt.close(figure)
        written.append(path)
    for position in kept:
        if position in combined:
            continue
        path = output_dir / f"{stem}_position{position}.png"
        figure = groups.plot_groups(
            table[table["position"] == position], stem, path, top_groups,
            dpi, legend_title=f"{groups.ordinal(position)} feature",
        )
        plt.close(figure)
        written.append(path)
    return written


def compare_steps(
        times: dict,
        summaries: dict,
        reference: int | None = None,
) -> pd.DataFrame:
    r'''
    Compare the leading features of pairs of steps, per position.

    Parameters
    ----------
    times : dict
        Time table by Euler step, all over the same times.
    summaries : dict
        Summary table by Euler step.
    reference : int or None, optional, default = None
        Step every other step is compared with; None compares every
        pair of steps.

    Returns
    -------
    pd.DataFrame
        One row per pair of steps and position: ``step_a``, ``step_b``
        (``step_a < step_b``), ``position``, ``n_times``,
        ``same_feature_fraction`` (share of times whose feature at the
        position is the same at both steps) and, for ``a`` and ``b``,
        ``n_groups_*``, ``largest_feature_*`` and ``largest_fraction_*``.

    Raises
    ------
    ValueError
        If two steps cover different times, or ``reference`` was not
        grouped.

    Examples
    --------
    >>> stamps = np.array(["2020-01-01T00", "2020-01-01T06"],
    ...                   dtype="datetime64[h]")
    >>> early = groups.time_table(stamps, np.ones((2, 2)),
    ...                           np.array([[4, 1], [4, 2]]))
    >>> late = groups.time_table(stamps, np.ones((2, 2)),
    ...                          np.array([[4, 2], [3, 2]]))
    >>> tables = {1: early, 25: late}
    >>> summaries = {
    ...     step: groups.summary_table(groups.group_table(
    ...         table, np.arange(1, 6), 1,
    ...     )) for step, table in tables.items()
    ... }
    >>> compare_steps(tables, summaries)["same_feature_fraction"].tolist()
    [0.5]
    '''
    steps = sorted(times)
    if reference is None:
        pairs = [
            (step_a, step_b)
            for index, step_a in enumerate(steps)
            for step_b in steps[index + 1:]
        ]
    elif reference not in times:
        raise ValueError(
            f"Reference step {reference} was not grouped; grouped steps "
            f"are {steps}."
        )
    else:
        pairs = [
            tuple(sorted((step, reference)))
            for step in steps if step != reference
        ]
    rows = []
    for step_a, step_b in pairs:
        if not times[step_a]["time"].equals(times[step_b]["time"]):
            raise ValueError(
                f"Steps {step_a} and {step_b} cover different times."
            )
        shared = sorted(
            set(summaries[step_a]["position"])
            & set(summaries[step_b]["position"])
        )
        for position in shared:
            column = f"feature_{int(position)}"
            same = (
                times[step_a][column].to_numpy()
                == times[step_b][column].to_numpy()
            )
            row = {
                "step_a": int(step_a),
                "step_b": int(step_b),
                "position": int(position),
                "n_times": int(same.size),
                "same_feature_fraction": float(same.mean()),
            }
            for label, step in (("a", step_a), ("b", step_b)):
                summary = summaries[step].set_index("position")
                entry = summary.loc[position]
                row[f"n_groups_{label}"] = int(entry["n_groups"])
                row[f"largest_feature_{label}"] = int(
                    entry["largest_feature"]
                )
                row[f"largest_fraction_{label}"] = float(
                    entry["largest_fraction"]
                )
            rows.append(row)
    return pd.DataFrame(rows)


def stable_feature_table(
        activity: dict,
        tolerance: int = DEFAULT_RANK_TOLERANCE,
) -> pd.DataFrame:
    r'''
    The features active throughout, with their rank at every step.

    Parameters
    ----------
    activity : dict
        Activity of ``group_step`` by Euler step: ``mean_sum``,
        ``rank``, ``n_active`` and ``n_times``.
    tolerance : int, optional, default = DEFAULT_RANK_TOLERANCE
        Largest rank spread over the steps of a stable feature; 0 asks
        for the same rank at every step.

    Returns
    -------
    pd.DataFrame
        One row per feature whose token sum is positive at every time
        of every step, by increasing mean rank: ``feature``,
        ``rank_min``, ``rank_max``, ``rank_spread``, ``mean_rank``,
        ``stable``, then ``rank_step<nn>`` and ``mean_sum_step<nn>``
        for every step in increasing order.

    Raises
    ------
    ValueError
        If there is no step, the tolerance is negative, or the steps
        cover different numbers of times.

    Examples
    --------
    >>> activity = {
    ...     step: {"mean_sum": np.array(means), "rank": np.array(ranks),
    ...            "n_active": np.array([2, 2, 1]), "n_times": 2}
    ...     for step, means, ranks in (
    ...         (1, [3.0, 2.0, 1.0], [1, 2, 3]),
    ...         (25, [3.0, 1.0, 2.0], [1, 3, 2]),
    ...     )
    ... }
    >>> table = stable_feature_table(activity)
    >>> table["feature"].tolist(), table["stable"].tolist()
    ([0, 1], [True, False])
    '''
    if not activity:
        raise ValueError("No step to compare.")
    if int(tolerance) < 0:
        raise ValueError(f"tolerance must be at least 0, got {tolerance}.")
    steps = sorted(int(step) for step in activity)
    counts = sorted({int(activity[step]["n_times"]) for step in steps})
    if len(counts) != 1:
        raise ValueError(
            f"The steps cover different numbers of times: {counts}."
        )
    active = np.all(
        [
            np.asarray(activity[step]["n_active"]) == counts[0]
            for step in steps
        ],
        axis=0,
    )
    features = np.flatnonzero(active)
    ranks = np.stack([
        np.asarray(activity[step]["rank"], dtype=np.int64)[features]
        for step in steps
    ])
    means = np.stack([
        np.asarray(activity[step]["mean_sum"], dtype=np.float64)[features]
        for step in steps
    ])
    spread = ranks.max(axis=0) - ranks.min(axis=0)
    table = pd.DataFrame({
        "feature": features.astype(np.int64),
        "rank_min": ranks.min(axis=0),
        "rank_max": ranks.max(axis=0),
        "rank_spread": spread,
        "mean_rank": ranks.mean(axis=0),
        "stable": spread <= int(tolerance),
    })
    for row, step in enumerate(steps):
        table[f"rank_step{step:02d}"] = ranks[row]
    for row, step in enumerate(steps):
        table[f"mean_sum_step{step:02d}"] = means[row]
    return table.sort_values(["mean_rank", "feature"], ignore_index=True)


def _stable_label(feature: int, rank_min: int, rank_max: int) -> str:
    r'''
    Return the legend label of a stable feature.

    Parameters
    ----------
    feature : int
        Feature index.
    rank_min, rank_max : int
        Best and worst rank over the steps.

    Returns
    -------
    str
        ``#<feature> (rank <r>)``, or ``(rank <a>-<b>)`` when the ranks
        differ.

    Examples
    --------
    >>> _stable_label(4228, 1, 1), _stable_label(7, 3, 5)
    ('#4228 (rank 1)', '#7 (rank 3-5)')
    '''
    rank_min, rank_max = int(rank_min), int(rank_max)
    ranks = f"{rank_min}" if rank_min == rank_max else (
        f"{rank_min}-{rank_max}"
    )
    return f"#{int(feature)} (rank {ranks})"


def plot_stable_features(
        table: pd.DataFrame,
        steps: list,
        output_path: Path,
        background_top: int = DEFAULT_BACKGROUND_TOP,
        dpi: int = 300,
) -> plt.Figure:
    r'''
    Draw the rank and mean of the stable features against the step.

    Parameters
    ----------
    table : pd.DataFrame
        Output of ``stable_feature_table`` over ``steps``.
    steps : list
        Euler steps of the table, counted from 1.
    output_path : Path
        Figure path.
    background_top : int, optional, default = DEFAULT_BACKGROUND_TOP
        Features active throughout but not stable are drawn in grey
        when their best rank is at most this.
    dpi : int, optional, default = 300
        Raster resolution.

    Returns
    -------
    plt.Figure
        Rank (left, 1 at the top) and mean token sum (right, log) of
        the drawn features; the stable ones in colour and in the
        legend.

    Examples
    --------
    >>> figure = plot_stable_features(table, [1, 25], Path("s.png"))
    ... # doctest: +SKIP
    '''
    steps = sorted(int(step) for step in steps)
    x = np.asarray(steps, dtype=np.float64)
    columns = {
        "rank": [f"rank_step{step:02d}" for step in steps],
        "mean_sum": [f"mean_sum_step{step:02d}" for step in steps],
    }
    stable = table[table["stable"].astype(bool)]
    background = table[
        ~table["stable"].astype(bool)
        & (table["rank_min"] <= int(background_top))
    ]
    figure, axes = plt.subplots(
        1, 2, figsize=STABLE_FIGSIZE, constrained_layout=True,
    )
    panels = tuple(zip(axes, ("rank", "mean_sum")))
    for _, row in background.iterrows():
        for axis, key in panels:
            axis.plot(
                x, row[columns[key]].to_numpy(dtype=np.float64),
                color=BACKGROUND_COLOR, linewidth=1.2, zorder=1,
            )
    handles = []
    for index, (_, row) in enumerate(stable.iterrows()):
        style = {
            "color": STABLE_COLORS[index % len(STABLE_COLORS)],
            "marker": STABLE_MARKERS[
                index // len(STABLE_COLORS) % len(STABLE_MARKERS)
            ],
            "linewidth": 2.5,
            "markersize": 6,
            "zorder": 3,
            "label": _stable_label(
                row["feature"], row["rank_min"], row["rank_max"],
            ),
        }
        for axis, key in panels:
            (line,) = axis.plot(
                x, row[columns[key]].to_numpy(dtype=np.float64), **style,
            )
        handles.append(line)
    if not background.empty:
        handles.append(Line2D(
            [], [], color=BACKGROUND_COLOR, linewidth=1.2,
            label=(
                "Other features active throughout, best rank "
                f"<= {int(background_top)}"
            ),
        ))
    drawn = np.concatenate([
        stable["rank_max"].to_numpy(dtype=np.int64),
        background["rank_max"].to_numpy(dtype=np.int64),
    ])
    _format_stable_axes(axes, x, drawn, table.empty)
    axes[0].set_title(
        f"{len(stable)} stable of {len(table)} features active "
        "throughout",
        fontsize=STABLE_FONT_SIZE,
    )
    if handles:
        figure.legend(
            handles=handles, loc="upper center",
            bbox_to_anchor=(0.5, 0.0), ncol=min(len(handles), 3),
            frameon=False, fontsize=STABLE_FONT_SIZE - 2,
        )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=int(dpi), bbox_inches="tight")
    return figure


def _format_stable_axes(
        axes: np.ndarray,
        x: np.ndarray,
        drawn: np.ndarray,
        table_empty: bool,
) -> None:
    r'''
    Label, scale and limit the two panels of the stable features.

    Parameters
    ----------
    axes : np.ndarray
        Rank and mean axes.
    x : np.ndarray
        Steps drawn.
    drawn : np.ndarray
        Worst rank of every feature drawn, stable or background.
    table_empty : bool
        Whether no feature is active throughout, to word an empty
        figure.

    Examples
    --------
    >>> _format_stable_axes(axes, x, np.array([1, 3]), False)
    ... # doctest: +SKIP
    '''
    rank_axis, sum_axis = axes
    for axis in axes:
        axis.set_xlabel("Euler step", fontsize=STABLE_FONT_SIZE)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_xlim(float(x[0]) - 0.5, float(x[-1]) + 0.5)
        axis.tick_params(labelsize=STABLE_FONT_SIZE - 2)
        axis.grid(alpha=0.25)
    rank_axis.set_ylabel(
        "Rank of mean sum activation", fontsize=STABLE_FONT_SIZE,
    )
    sum_axis.set_ylabel("Mean sum activation", fontsize=STABLE_FONT_SIZE)
    if drawn.size == 0:
        message = (
            "No feature is active at every time and step" if table_empty
            else "No feature to draw"
        )
        for axis in axes:
            axis.text(
                0.5, 0.5, message, transform=axis.transAxes,
                ha="center", va="center", fontsize=STABLE_FONT_SIZE,
            )
    else:
        if int(drawn.max()) > LOG_RANK_ABOVE:
            rank_axis.set_yscale("log")
        else:
            rank_axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        sum_axis.set_yscale("log")
    rank_axis.invert_yaxis()


def _print_stable_features(table: pd.DataFrame, tolerance: int) -> None:
    r'''
    Print how many features are active throughout and the stable ones.

    Parameters
    ----------
    table : pd.DataFrame
        Output of ``stable_feature_table``.
    tolerance : int
        Rank tolerance it was built with.

    Examples
    --------
    >>> _print_stable_features(table, 0)  # doctest: +SKIP
    12 features are active at every time of every step; 1 keep the
    same rank at every step
      feature #4228  rank 1
    '''
    stable = table[table["stable"].astype(bool)]
    rule = (
        "the same rank" if int(tolerance) == 0
        else f"ranks within {int(tolerance)}"
    )
    print(
        f"{len(table)} features are active at every time of every step; "
        f"{len(stable)} keep {rule} at every step"
    )
    for row in stable.itertuples():
        label = _stable_label(row.feature, row.rank_min, row.rank_max)
        print(f"  {label}")


def _print_comparison(
        comparison: pd.DataFrame,
        n_positions: int = 3,
) -> None:
    r'''
    Print the agreement of every pair of steps at the first positions.

    Parameters
    ----------
    comparison : pd.DataFrame
        Output of ``compare_steps``.
    n_positions : int, optional, default = 3
        Positions printed per pair.

    Examples
    --------
    >>> _print_comparison(comparison)  # doctest: +SKIP
      steps 1 and 25, same feature at position 1: 100.0%, 2: 87.5%, ...
    '''
    for (step_a, step_b), rows in comparison.groupby(["step_a", "step_b"]):
        head = rows.sort_values("position").head(int(n_positions))
        shares = ", ".join(
            f"{int(row.position)}: {100 * row.same_feature_fraction:.1f}%"
            for row in head.itertuples()
        )
        print(
            f"  steps {int(step_a)} and {int(step_b)}, same feature at "
            f"position {shares}"
        )


def load_climatology_fields(
        mean_path: Path,
        clim_path: Path,
        token_lon: np.ndarray,
        token_lat: np.ndarray,
) -> list:
    r'''
    Every climatological field pooled to the tokens of the cache.

    The fields of ``correlate_sae_features_with_climatology``: the
    time-mean climatology (built from ``clim_path`` when ``mean_path``
    is missing), each surface field and pressure level averaged over
    the 2 x 2 patch of every token.

    Parameters
    ----------
    mean_path : Path
        Time-mean climatology NetCDF.
    clim_path : Path
        Climatology zarr it is built from.
    token_lon, token_lat : np.ndarray
        Token centres of the cache in degrees, ``(512,)``.

    Returns
    -------
    list
        Output of ``climatology_tokens``: one dict per field.

    Raises
    ------
    FileNotFoundError
        If neither climatology exists.
    ValueError
        If the pooled grid does not sit on the token centres.

    Examples
    --------
    >>> fields = load_climatology_fields(
    ...     corr.CLIM_MEAN_PATH, Path("clim.zarr"),
    ...     meta["token_lon"], meta["token_lat"],
    ... )  # doctest: +SKIP
    '''
    dataset = corr.load_climatology(Path(mean_path), Path(clim_path))
    corr._validate_patch_alignment(
        dataset["longitude"].values, dataset["latitude"].values,
        np.asarray(token_lon, dtype=np.float64),
        np.asarray(token_lat, dtype=np.float64),
    )
    return corr.climatology_tokens(dataset)


def correlation_features(summary: pd.DataFrame, positions: list) -> list:
    r'''
    The feature of the largest group at every chosen position.

    Parameters
    ----------
    summary : pd.DataFrame
        Summary table of one step, from ``groups.summary_table``.
    positions : list
        Positions, counted from 1.

    Returns
    -------
    list
        ``(position, feature, fraction)``, ``fraction`` being the share
        of times in that feature's group, in the order of
        ``positions``.

    Raises
    ------
    ValueError
        If a position is not in the summary.

    Examples
    --------
    >>> correlation_features(pd.DataFrame({
    ...     "position": [1, 2], "largest_feature": [7, 3],
    ...     "largest_fraction": [1.0, 0.5],
    ... }), [1, 2])
    [(1, 7, 1.0), (2, 3, 0.5)]
    '''
    indexed = summary.set_index("position")
    chosen = []
    for position in positions:
        if int(position) not in indexed.index:
            raise ValueError(
                f"Position {int(position)} was not grouped; grouped "
                f"positions are {sorted(indexed.index.tolist())}."
            )
        entry = indexed.loc[int(position)]
        chosen.append((
            int(position), int(entry["largest_feature"]),
            float(entry["largest_fraction"]),
        ))
    return chosen


def step_correlation_table(
        step: int,
        chosen: list,
        mean: np.ndarray,
        fields: list,
        token_lat: np.ndarray,
) -> pd.DataFrame:
    r'''
    Correlate one step's chosen features with the climatology.

    Parameters
    ----------
    step : int
        Euler step, counted from 1.
    chosen : list
        ``(position, feature, fraction)`` from ``correlation_features``.
    mean : np.ndarray
        Time-mean activation ``(token, feature)`` of the step.
    fields : list
        Output of ``load_climatology_fields``.
    token_lat : np.ndarray
        Token latitudes in degrees, for the area weights.

    Returns
    -------
    pd.DataFrame
        ``correlation_table`` of the features, labelled
        ``Step <step>, #<feature> (<ordinal>)``, with ``step``,
        ``position`` and ``group_fraction`` in front.

    Examples
    --------
    >>> table = step_correlation_table(
    ...     25, [(1, 7, 1.0)], mean, fields, token_lat,
    ... )  # doctest: +SKIP
    >>> table["label"].iloc[0]  # doctest: +SKIP
    'Step 25, #7 (1st)'
    '''
    features = [feature for _, feature, _ in chosen]
    labels = [
        f"Step {int(step)}, #{feature} ({groups.ordinal(position)})"
        for position, feature, _ in chosen
    ]
    table = corr.correlation_table(
        features, labels, np.asarray(mean)[:, features], fields,
        token_lat,
    )
    by_label = {
        label: (position, fraction)
        for label, (position, _, fraction) in zip(labels, chosen)
    }
    table.insert(0, "step", int(step))
    table.insert(
        1, "position",
        [by_label[label][0] for label in table["label"]],
    )
    table.insert(
        2, "group_fraction",
        [by_label[label][1] for label in table["label"]],
    )
    return table


def write_correlations(
        table: pd.DataFrame,
        base: Path,
        dpi: int = 300,
) -> list:
    r'''
    Write the correlation tables and the figure of all steps.

    The figure is ``plot_correlations`` of the deterministic script
    with Pearson r only: one column per step and position, in the
    order of ``table``, profiles above surface bars.

    Parameters
    ----------
    table : pd.DataFrame
        Rows of every step, from ``step_correlation_table``.
    base : Path
        Output path without suffix.
    dpi : int, optional, default = 300
        Raster resolution.

    Returns
    -------
    list
        Paths of the long CSV, the wide r CSV and the figure.

    Examples
    --------
    >>> write_correlations(table, Path("out/correlation"))
    ... # doctest: +SKIP
    [PosixPath('out/correlation.csv'), ...]
    '''
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    paths = [
        base.with_name(f"{base.name}.csv"),
        base.with_name(f"{base.name}_wide.csv"),
        base.with_name(f"{base.name}.png"),
    ]
    table.to_csv(paths[0], index=False)
    _wide_table(table, CORRELATION_MEASURE).to_csv(paths[1], index=False)
    print(f"Wrote {paths[0]}")
    figure = corr.plot_correlations(
        table, "", paths[2], CORRELATION_MEASURE, int(dpi),
    )
    plt.close(figure)
    return paths


def _wide_table(table: pd.DataFrame, column: str = "r") -> pd.DataFrame:
    r'''
    One row per field, one column per panel label.

    Built from the row order of ``correlation_table``, which lists the
    same fields in the same order for every feature, so surface fields
    keep their missing level instead of passing through a pivot.

    Parameters
    ----------
    table : pd.DataFrame
        Output of ``step_correlation_table``, one or more steps.
    column : str, optional, default = "r"
        Measure spread over the columns.

    Returns
    -------
    pd.DataFrame
        ``short``, ``level`` and one column per label, in table order.

    Raises
    ------
    ValueError
        If two labels list different fields.

    Examples
    --------
    >>> _wide_table(pd.DataFrame({
    ...     "label": ["#1", "#1", "#2", "#2"],
    ...     "short": ["Z", "T2m", "Z", "T2m"],
    ...     "level": pd.array([500, None, 500, None], dtype="Int64"),
    ...     "r": [0.5, 0.1, -0.2, 0.3],
    ... })).columns.tolist()
    ['short', 'level', '#1', '#2']
    '''
    labels = list(dict.fromkeys(table["label"]))
    keys = ["short", "level"]
    wide = table.loc[table["label"] == labels[0], keys].reset_index(
        drop=True,
    )
    for label in labels:
        rows = table[table["label"] == label].reset_index(drop=True)
        if not rows[keys].equals(wide[keys]):
            raise ValueError(
                f"{label!r} lists other fields than {labels[0]!r}."
            )
        wide[label] = rows[column].to_numpy()
    return wide


def _print_correlations(table: pd.DataFrame) -> None:
    r'''
    Print every panel's group share and strongest correlation.

    Parameters
    ----------
    table : pd.DataFrame
        Output of ``step_correlation_table``, one or more steps.

    Examples
    --------
    >>> _print_correlations(table)  # doctest: +SKIP
    Step 1, #7 (1st): 100.0% of the times, zonal anomalies carry ...
    Step 1, #7 (1st): strongest |r| with T850 (r = 0.912, ...)
    '''
    for label, rows in table.groupby("label", sort=False):
        first = rows.iloc[0]
        print(
            f"{label}: {100 * first['group_fraction']:.1f}% of the times, "
            f"zonal anomalies carry "
            f"{100 * first['feature_eddy_fraction']:.1f}% of the mean "
            "activation variance"
        )
        valid = rows.dropna(subset=[CORRELATION_MEASURE])
        if valid.empty:
            print(f"{label}: r undefined, the mean map is constant")
            continue
        best = valid.loc[valid[CORRELATION_MEASURE].abs().idxmax()]
        level = "" if pd.isna(best["level"]) else f"{int(best['level'])}"
        print(
            f"{label}: strongest |r| with {best['short']}{level} "
            f"(r = {best['r']:.3f}, area-weighted "
            f"{best['weighted_r']:.3f})"
        )


def _steps_label(steps: list) -> str:
    r'''
    Return the file-name label of one or more Euler steps.

    Parameters
    ----------
    steps : list
        Euler steps, counted from 1.

    Returns
    -------
    str
        ``step<nn>`` for one step, ``steps<aa>to<bb>`` for three or
        more consecutive steps, ``steps<nn>-<nn>...`` otherwise.

    Examples
    --------
    >>> _steps_label([25, 1]), _steps_label([25]), _steps_label([3, 1, 2])
    ('steps01-25', 'step25', 'steps01to03')
    '''
    ordered = sorted(int(step) for step in steps)
    if len(ordered) == 1:
        return f"step{ordered[0]:02d}"
    consecutive = ordered == list(range(ordered[0], ordered[-1] + 1))
    if len(ordered) > 2 and consecutive:
        return f"steps{ordered[0]:02d}to{ordered[-1]:02d}"
    return "steps" + "-".join(f"{step:02d}" for step in ordered)


def _period_stem(
        mode: str,
        stamps: np.ndarray,
        prefix: str = "dominant_feature_groups",
) -> str:
    r'''
    Return the file-name stem of a scoring mode and period.

    Parameters
    ----------
    mode : str
        Peak selection mode.
    stamps : np.ndarray
        Times of the period.
    prefix : str, optional, default = "dominant_feature_groups"
        Leading name, ``climatology_correlation`` for the correlation.

    Returns
    -------
    str
        ``<prefix>_<mode>_<first>_<last>``, as the deterministic scripts
        name their files.

    Examples
    --------
    >>> _period_stem("sum", np.array(
    ...     ["2020-01-01T00", "2020-12-31T18"], dtype="datetime64[h]",
    ... ))
    'dominant_feature_groups_sum_20200101_20201231'
    '''
    first = pd.Timestamp(np.asarray(stamps)[0])
    last = pd.Timestamp(np.asarray(stamps)[-1])
    return f"{prefix}_{mode}_{first:%Y%m%d}_{last:%Y%m%d}"


def _matches_reference_period(
        start: np.datetime64,
        end: np.datetime64,
) -> bool:
    r'''
    Tell whether a period is the deterministic script's default one.

    Parameters
    ----------
    start : np.datetime64
        First time of the period.
    end : np.datetime64
        Exclusive end.

    Returns
    -------
    bool
        True for the default ``--start-time`` and ``--end-time`` of
        ``group_times_by_dominant_feature``.

    Examples
    --------
    >>> _matches_reference_period(
    ...     np.datetime64("2020-01-01T00", "h"),
    ...     np.datetime64("2021-01-01T00", "h"),
    ... )
    True
    '''
    reference = groups.build_parser()
    return bool(
        np.datetime64(start, "h")
        == np.datetime64(reference.get_default("start_time"), "h")
        and np.datetime64(end, "h")
        == np.datetime64(reference.get_default("end_time"), "h")
    )


def _print_groups(table: pd.DataFrame) -> None:
    r'''
    Print the five largest groups of every position.

    Parameters
    ----------
    table : pd.DataFrame
        Group table of every position.

    Examples
    --------
    >>> _print_groups(table)  # doctest: +SKIP
    Position 1: 1 groups
      feature #7652   1464 times (100.0%), total rank 1, ...
    '''
    for position, rows in table.groupby("position"):
        print(f"Position {int(position)}: {len(rows)} groups")
        for row in rows.head(5).itertuples():
            print(
                f"  feature #{row.feature:<5} {row.n_times:>4} times "
                f"({100 * row.fraction:5.1f}%), total rank "
                f"{row.total_rank}, mean next/this "
                f"{row.mean_next_ratio:.3f}"
            )


def _write_stable_features(
        activity: dict,
        base: Path,
        tolerance: int,
        background_top: int,
        dpi: int,
) -> pd.DataFrame:
    r'''
    Write the table and figure of the features stable across the steps.

    Parameters
    ----------
    activity : dict
        Activity of ``group_step`` by Euler step.
    base : Path
        Output path without suffix.
    tolerance : int
        Largest rank spread of a stable feature.
    background_top : int
        Best rank up to which other features are drawn in grey.
    dpi : int
        Raster resolution.

    Returns
    -------
    pd.DataFrame
        Output of ``stable_feature_table``.

    Examples
    --------
    >>> _write_stable_features(activity, Path("out/s"), 0, 20, 300)
    ... # doctest: +SKIP
    '''
    base = Path(base)
    table = stable_feature_table(activity, tolerance)
    table.to_csv(base.with_name(f"{base.name}.csv"), index=False)
    figure = plot_stable_features(
        table, list(activity), base.with_name(f"{base.name}.png"),
        background_top, dpi,
    )
    plt.close(figure)
    print(f"Wrote {base.with_name(f'{base.name}.csv')} and .png")
    _print_stable_features(table, tolerance)
    return table


def common_rank_tables(times: dict, positions: int) -> dict:
    """Count per-snapshot ranks before any averaging across dates or steps.

    A counts (time, step) pairs. B counts dates/times with one feature
    throughout the trajectory, divided by ALL times. C requires every
    pair. Ties use the same topk assignments as the per-step tables.
    """
    frames = [times[s] for s in sorted(times)]
    stamps = pd.DatetimeIndex(frames[0]["time"])
    if stamps.empty or not stamps.is_unique or stamps.hasnans:
        raise ValueError("Expected distinct initial times")
    if any(not stamps.equals(pd.DatetimeIndex(frame["time"])) for frame in frames):
        raise ValueError("Euler steps must have identical ordered initial times")
    n, k = len(stamps), len(frames)
    months = stamps.month.to_numpy()
    rows_a, rows_b, summary = [], [], []
    trajectories = pd.DataFrame({"time": stamps})
    for pos in range(1, positions + 1):
        ids = np.stack([frame[f"feature_{pos}"].to_numpy() for frame in frames])
        same = (ids == ids[0]).all(axis=0)
        trajectories[f"feature_{pos}"] = pd.Series(ids[0], dtype="Int64").where(same)
        features, codes = np.unique(ids, return_inverse=True)
        codes = codes.reshape(ids.shape)
        for rows, selected, month, denominator in (
                (rows_a, codes.ravel(), np.tile(months, k), n*k),
                (rows_b, codes[0, same], months[same], n)):
            counts = np.zeros((len(features), 12), dtype=np.int64)
            np.add.at(counts, (selected, month-1), 1)
            totals = counts.sum(axis=1)
            for i in np.argsort(-totals, kind="stable"):
                if totals[i] == 0:
                    break
                rows.append(dict(position=pos, feature=features[i], count=totals[i],
                                 denominator=denominator, fraction=totals[i]/denominator,
                                 **{f"m{m:02d}": c for m, c in enumerate(counts[i], 1)}))
        strict = len(features) == 1
        summary.append(dict(position=pos, n_times=n, n_steps=k, n_pairs=n*k,
                            distinct_features=len(features), consistent_times=same.sum(),
                            changed_times=(~same).sum(), consistent_fraction=same.mean(),
                            strict=strict, strict_feature=features[0] if strict else pd.NA))
    a = pd.DataFrame(rows_a)
    b = pd.DataFrame(rows_b, columns=a.columns)
    return {"A_pairs": a, "B_trajectories": b, "C_strict": a[a["count"] == n*k],
            "summary": pd.DataFrame(summary), "B_times": trajectories}


def step_rank_counts(times: dict, positions: int = 5) -> pd.DataFrame:
    """Count initial times per feature at each step and rank, without pooling."""
    rows = []
    for step, frame in sorted(times.items()):
        for rank in range(1, positions + 1):
            counts = frame[f"feature_{rank}"].value_counts()
            if not len(frame) or counts.sum() != len(frame):
                raise ValueError(f"Incomplete ranks at step {step}, position {rank}")
            for feature, count in counts.items():
                rows.append((step, rank, int(feature), count, len(frame), count/len(frame)))
    return pd.DataFrame(rows, columns=["step", "position", "feature", "count",
                                       "n_times", "fraction"])


def plot_step_rank_counts(table: pd.DataFrame, output: Path, dpi: int, *,
                          stem: str = "step_rank_counts", prior: pd.DataFrame | None = None) -> None:
    """Draw one group per Euler step, with a fixed colour for each feature."""
    steps = sorted(table.step.unique())
    ranks = sorted(table.position.unique())
    features = table.groupby("feature")["count"].sum().sort_values(ascending=False)
    palette = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00",
               "#56B4E9", "#7851A9", "#839923", "#A54C62", "#40516D",
               "#47B8AA", "#AC7537", "#CA9ECF", "#957A68"]
    # Keep colours assigned in the first panel set, then extend the palette
    # without cycling when many features occur at the same rank.
    order = list(features.index)
    if prior is not None:
        first = prior.groupby("feature")["count"].sum().sort_values(ascending=False)
        order = list(first.index) + [f for f in order if f not in first.index]
    for i in range(len(order) - len(palette)):
        palette.append(matplotlib.colors.hsv_to_rgb(
            [(i * .61803399) % 1, (.76, .52, .9)[i % 3], (.68, .87)[i % 2]]))
    colors = dict(zip(order, palette))
    groups = table.groupby(["position", "step"])
    max_bars = groups.size().max()
    # Reserve one text line of horizontal space per vertical label.
    font = 6.5 if max_bars > 16 else 9
    width = max(10, len(steps)*max(1.05, .176*max_bars*font/9) + 1.5)
    fig, axes = plt.subplots(len(ranks), 1, figsize=(width, 4.6*len(ranks)),
                             sharex=True, squeeze=False, layout="constrained")
    n = int(table.n_times.max())
    if prior is not None:
        # Keep a common count scale across the five lower ranks.
        n = min(n, int(np.ceil(table["count"].max()/100))*100)
    for ax, rank in zip(axes[:, 0], ranks):
        for x, step in enumerate(steps):
            block = groups.get_group((rank, step)).sort_values("feature")
            size = len(block)
            spacing = .84 / size
            coords = x + (np.arange(size) - (size-1)/2)*spacing
            bars = ax.bar(coords, block["count"], width=spacing*(.78 if size == 1 else .91),
                          color=[colors[f] for f in block.feature], zorder=2)
            for bar, row in zip(bars, block.itertuples()):
                share = "100%" if row.count == row.n_times else f"{100*row.fraction:.2f}%"
                single = size == 1
                label = f"#{row.feature}\n{share}" if single else f"#{row.feature}  {share}"
                ax.annotate(label, (bar.get_x()+bar.get_width()/2, row.count),
                            xytext=(0, 3), textcoords="offset points", ha="center",
                            va="bottom", rotation=0 if single else 90,
                            fontsize=13 if single else font, color="#172535")
        ax.set_xlim(-.5, len(steps)-.5)
        ax.set_ylim(0, n*1.41)
        ax.set_yticks(np.unique(np.rint(np.linspace(0, n, 5)).astype(int)))
        ax.set_xticks(range(len(steps)), labels=steps)
        ax.tick_params(labelbottom=True, labelsize=13, length=0, pad=6)
        ax.set_ylabel(f"Rank {rank}\nInitial times", fontsize=15, labelpad=12)
        ax.grid(axis="y", color="#dce2e7", linewidth=.7)
        ax.vlines(np.arange(len(steps)-1)+.5, 0, 1.37*n, color="#e6eaef", lw=.65)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[-1, 0].set_xlabel("Euler step", fontsize=16)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"{stem}.{ext}", dpi=min(dpi, int(16000/width)))
    plt.close(fig)


def write_common_ranks(times, positions, output, combine, top_groups, dpi):
    """Write all groups and show the leading ones for each rank."""
    tables = common_rank_tables(times, positions)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    all_counts = step_rank_counts(times, min(positions, 10))
    counts = all_counts[all_counts.position <= 5]
    counts.to_csv(output / "step_rank_counts.csv", index=False)
    plot_step_rank_counts(counts, output, dpi)
    if positions >= 6:
        lower = all_counts[all_counts.position >= 6]
        stem = f"step_rank_counts_6-{min(positions, 10)}"
        lower.to_csv(output / f"{stem}.csv", index=False)
        plot_step_rank_counts(lower, output, dpi, stem=stem, prior=counts)
    info = tables["summary"].set_index("position")
    combined = [p for p in (combine or []) if p in info.index]
    panels = ([combined] if combined else []) + [[p] for p in info.index if p not in combined]
    for ranks in panels:
        fig, axes = plt.subplots(len(ranks), 2, figsize=(15, 4.3*len(ranks)),
                                 squeeze=False, layout="constrained")
        for (left, right), pos in zip(axes, ranks):
            row = info.loc[pos]
            label = f"#{row.strict_feature}" if row.strict else "none"
            left.set_title(f"Rank {pos}    A · All {row.n_pairs:,} time–step pairs", loc="left")
            right.set_title(f"B · All {row.n_times:,} initial times      C · Strict match   {label}",
                            loc="left")
            for ax, key, color in [(left, "A_pairs", "#0072B2"),
                                   (right, "B_trajectories", "#008566")]:
                table = tables[key]
                part = table[table.position == pos]
                shown = part.head(top_groups)
                labels = [f"#{int(f)}" for f in shown.feature]
                counts = shown["count"].tolist()
                colors = [color]*len(labels)
                if len(part) > len(shown):
                    labels.append("Other")
                    counts.append(part["count"].iloc[top_groups:].sum())
                    colors.append("#8b949e")
                if key == "B_trajectories" and row.changed_times:
                    labels.append("Changed")
                    counts.append(row.changed_times)
                    colors.append("#C67823")
                percentages = 100*np.asarray(counts)/sum(counts)
                bars = ax.barh(labels, percentages, color=colors, height=.65)
                ax.bar_label(bars, labels=[f"{c:,} ({v:.2f}%)" for c, v in zip(counts, percentages)],
                             padding=4, fontsize=9)
                ax.invert_yaxis()
                ax.set(xlim=(0, 136), xticks=range(0, 101, 20), xlabel="Share (%)")
                ax.grid(axis="x", alpha=.2)
                ax.set_axisbelow(True)
                ax.spines[["top", "right"]].set_visible(False)
        suffix = "-".join(map(str, ranks))
        fig.savefig(output / f"positions{suffix}.png", dpi=dpi)
        plt.close(fig)
    print(f"Common ranks in {output}")
    print(info.to_string())


def main(argv: list[str] | None = None) -> None:
    r'''
    Group the times of every selected step and write tables and figures.

    Parameters
    ----------
    argv : list[str] or None, optional
        Command-line arguments; None reads ``sys.argv``.

    Raises
    ------
    FileNotFoundError
        If the SAE checkpoint, the cache or, with correlation positions
        and steps, the climatology is missing.
    ValueError
        If an argument, the cache, the period, the SAE or the
        climatology grid is unusable, or a figure or correlation step
        is not cached.

    Examples
    --------
    >>> main(["--euler-steps", "25"])  # doctest: +SKIP
    '''
    import torch

    args = build_parser().parse_args(argv)
    _validate_args(args)
    if not Path(args.sae_path).exists():
        raise FileNotFoundError(f"Missing SAE checkpoint: {args.sae_path}")
    cache, meta, stamps = load_flow_cache(args.cache_path, args.layer_index)
    first, stop, start, end = pfm._resolve_period(
        stamps, args.start_time, args.end_time,
    )
    steps = pfm._select_steps(
        meta, ",".join(str(step) for step in args.euler_steps or []),
    )
    cached = [step for _, step, _ in pfm._select_steps(meta)]
    selected = sorted(step for _, step, _ in steps)
    figure_steps = _resolve_steps(
        args.figure_steps, selected, cached, "--figure-steps",
    )
    correlation_positions = list(args.correlation_positions or [])
    correlation_steps = _resolve_steps(
        args.correlation_steps, selected, cached, "--correlation-steps",
    ) if correlation_positions else []
    device = torch.device(
        args.device if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    sae = pfm._load_checked_sae(
        args.sae_path, meta, cache, Path(args.cache_path), device,
    )
    period = stamps[first:stop]
    n_snapshots = int(meta["n_dataset_snapshots"])
    output_dir = Path(
        args.output_dir or group_output_dir(args.sae_path)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Cache: {args.cache_path} ({period[0]} to {period[-1]})")
    print(f"SAE: {args.sae_path} (n_dict={int(sae.n_dict)})")
    print(f"Euler steps {selected}; group figures of steps {figure_steps}")
    if _matches_reference_period(start, end):
        print("Same period as the deterministic dominant-feature groups")
    else:
        print(
            "WARNING: the deterministic dominant-feature groups use "
            "another period; these are not directly comparable."
        )

    token_lat = np.asarray(meta["token_lat"], dtype=np.float64)
    fields = None
    if correlation_steps:
        # Before the encoding, so a missing or misaligned climatology
        # fails fast.
        fields = load_climatology_fields(
            args.clim_mean_path, args.clim_path, meta["token_lon"],
            token_lat,
        )
        print(
            f"Climatology: {len(fields)} fields for positions "
            f"{correlation_positions} of steps {correlation_steps}"
        )

    stem = _period_stem(args.peak_selection_mode, period)
    times, summaries, activity, correlations = {}, {}, {}, []
    for block, step, pseudo_time in steps:
        print(
            f"Euler step {step} (t = {pseudo_time:.2f}): "
            f"{period.size:,} snapshots"
        )
        offset = block * n_snapshots
        step_times, table, summary, mean, activity[step] = group_step(
            sae, cache[offset + first:offset + stop], period, device,
            args.positions, args.peak_selection_mode,
            args.snapshots_per_batch,
        )
        if step in correlation_steps:
            correlations.append(step_correlation_table(
                step, correlation_features(summary, correlation_positions),
                mean, fields, token_lat,
            ))
        del mean
        step_stem = f"{stem}_step{step:02d}"
        step_times.to_csv(output_dir / f"{step_stem}_times.csv", index=False)
        table.to_csv(output_dir / f"{step_stem}_groups.csv", index=False)
        summary.to_csv(
            output_dir / f"{step_stem}_summary.csv", index=False,
        )
        print(f"Wrote {output_dir / f'{step_stem}_groups.csv'}")
        if step in figure_steps:
            render_step(
                table, args.combine_positions, step_stem, output_dir,
                args.top_groups, args.dpi,
            )
            _print_groups(table)
        times[step], summaries[step] = step_times, summary

    steps_label = _steps_label(list(times))
    if correlations:
        correlation_stem = _period_stem(
            args.peak_selection_mode, period, CORRELATION_PREFIX,
        )
        combined = pd.concat(correlations, ignore_index=True)
        write_correlations(
            combined,
            output_dir / (
                f"{correlation_stem}_{_steps_label(correlation_steps)}"
            ),
            args.dpi,
        )
        _print_correlations(combined)

    if len(times) > 1:
        path = output_dir / f"{stem}_{steps_label}_comparison.csv"
        comparison = compare_steps(times, summaries, reference=selected[-1])
        comparison.to_csv(path, index=False)
        print(f"Wrote {path}")
        _print_comparison(comparison)
        write_common_ranks(
            times, min(args.positions, int(sae.n_dict)),
            output_dir / f"{stem}_{steps_label}_common",
            args.combine_positions, args.top_groups, args.dpi,
        )
        _write_stable_features(
            activity, output_dir / f"{stem}_{steps_label}_{STABLE_SUFFIX}",
            args.rank_tolerance, args.background_top, args.dpi,
        )


if __name__ == "__main__":  # pragma: no cover
    main()
