#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Strongest flow-SAE features at each Euler step of blocking cases.

For every blocking case of the onset swap that has a matched
non-blocking case (``feature_swap_onset_european_blocking`` with
``--lifecycle-dir``), the forecasts of ``flow_train_003`` started at 00
UTC of both case days are followed through their 25 Euler steps; at
every step the SAE features are ranked by their total activation and
the strongest ones are drawn against the step.

Cases
    The lead-L onset cases and matched controls of a
    ``build_blocking_lifecycle_dataset`` run on the test years
    (``--lifecycle-dir``, by default the 2020-2021 run of the swap),
    chosen by the functions of the swap script, so the initial times
    are exactly those of its runs: Day -L of every event with an
    available pre-onset phase (blocking) and the lead-L matched
    controls (non-blocking).  With lead 1 these are 8 blocking and 5
    non-blocking initial times; 5 events have both.

Activations
    The all-step test cache (``--cache``, 2020-2021, the 25 Euler steps
    stacked in blocks) holds block 7 of every initial time at every
    step, so no model is run.  The 25 rows of a case are encoded by the
    SAE (``--sae``); the total activation of feature ``f`` at step
    ``s`` is its activation summed over all 512 tokens (``global``) or
    over the tokens of ``--token-region`` (``region``, by default the
    TM sector of the swap).

Figure, one per matched event and token set
    Two columns: the blocking case (Day -L) on the left, its first
    matched control on the right.  Row ``r`` holds the ``r``-th
    strongest feature of every step (``--n-ranks`` rows, default 5):
    one bar per Euler step, 1-25, as high as its total activation, with
    its feature number written below the step.  A feature keeps one
    colour in every panel of the figure, so the steps it holds and the
    rank it moves to are seen at a glance; colours are given in order
    of first appearance, strongest rank first, and repeat only beyond
    the ``PALETTE`` (60 colours).  The two panels of a row share the
    activation axis.  Blocking cases without a control, and controls
    without a blocking case, are not drawn.

Outputs, in ``data/flow_sae/<cache>/<dict>/feature_evolution/
blocking_lead<L>[_fixed_noise_seed<n>]/`` (or ``--output``):

* ``case_feature_by_step.npz``: case x step x feature sums and counts
  of both token sets, the cases and the provenance; the next run with
  the same inputs reuses it unless ``--refresh``;
* ``cases.csv``: initial time, group, event, row and column of every
  case;
* ``case_feature_by_step.csv``: every active case, step and feature;
* ``top<N>_features_<global|region>.csv``: the ``N`` strongest
  features of every case and step, with their total activation;
* ``top<N>_features_<event>_<global|region>.png``: the figure of each
  matched event.

Examples
--------
Day -1 cases of the onset swap, five strongest features per step::

    python -m MyModel.flow_sae.plot_flow_sae_blocking_feature_evolution

The three strongest only::

    python -m MyModel.flow_sae.plot_flow_sae_blocking_feature_evolution \
        --n-ranks 3
'''

# System modules
from __future__ import annotations

import argparse
from pathlib import Path

if __name__ == "__main__" and not __package__:  # pragma: no cover
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from MyModel.flow_sae import REPO_ROOT, RESULTS_DIR, dictionary_output_dir

# External modules
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
from matplotlib.figure import Figure

# Internal modules
from evaluation.sae import feature_swap_onset_european_blocking as onset
from evaluation.sae import (
    plot_european_blocking_z500_composites as composites,
)
from MyModel.flow_sae import plot_flow_sae_feature_maps as maps


__all__ = [
    "build_parser",
    "case_indices",
    "collect",
    "encode_case",
    "feature_colours",
    "main",
    "matched_pairs",
    "plot_pair",
    "select_cases",
    "top_feature_table",
    "top_features",
    "write_tables",
]


LAYER_INDEX = 7
N_STEPS = 25
CACHE_PATH = (
    RESULTS_DIR / f"layer{LAYER_INDEX}_flow003_strict" / "all_steps"
    / "test.npy"
)
SAE_PATH = maps.CACHE_DIR / "dict_m8192_k128" / "sae_best.pt"
# The lifecycle run of the onset swap: TM events of 5 days or more in
# the 2020-2021 test store.
LIFECYCLE_DIR = (
    REPO_ROOT / "evaluation" / "european_blocking_lifecycle_forecast"
    / "train_20200101_20211231_event5d"
)
DEFAULT_LEAD = onset.DEFAULT_LEAD
# Forecasts start at 00 UTC of the case day, as in the swap.
INIT_HOUR = 0
BLOCKING = "blocking"
NON_BLOCKING = "non_blocking"
GROUP_COLOURS = {BLOCKING: "#B2182B", NON_BLOCKING: "#2166AC"}
TOKEN_SETS = ("global", "region")
DEFAULT_N_RANKS = 5
DEFAULT_BATCH_SIZE = 5
DEFAULT_DPI = 300
# Feature of a rank beyond the active features of a step.
NO_FEATURE = -1
# Bar colours, one per feature: the ten dark tab20 hues, their ten
# light partners, then tab20b and tab20c.
PALETTE = tuple(
    tuple(colour)
    for colours in (
        matplotlib.colormaps["tab20"].colors[0::2],
        matplotlib.colormaps["tab20"].colors[1::2],
        matplotlib.colormaps["tab20b"].colors,
        matplotlib.colormaps["tab20c"].colors,
    )
    for colour in colours
)
NO_FEATURE_COLOUR = "0.8"
BAR_WIDTH = 0.8
FIGURE_WIDTH_IN = 16.0
ROW_HEIGHT_IN = 2.6
MARGIN_HEIGHT_IN = 1.4
TITLE_FONT_SIZE = 15
COLUMN_TITLE_FONT_SIZE = 13
LABEL_FONT_SIZE = 12
TICK_FONT_SIZE = 8
FEATURE_FONT_SIZE = 7
# The feature numbers start this far below the axis, under the step
# labels, and read upwards.
FEATURE_OFFSET_PT = 14.0
FEATURE_COLOUR = "0.2"
RESULT_FILE = "case_feature_by_step.npz"


# ------------------------------------------------------------------
# Command line
# ------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    r'''
    Command-line controls.

    Returns
    -------
    argparse.ArgumentParser
        Parser with input, figure and run options.

    Examples
    --------
    >>> args = build_parser().parse_args([])
    >>> args.lead, args.n_ranks
    (1, 5)
    '''
    parser = argparse.ArgumentParser(
        description=(
            "Strongest flow-SAE features at each Euler step, blocking "
            "case beside its matched non-blocking case."
        )
    )
    data = parser.add_argument_group("inputs")
    data.add_argument(
        "--cache", type=Path, default=CACHE_PATH,
        help="Flow cache holding all 25 Euler steps.",
    )
    data.add_argument("--sae", type=Path, default=SAE_PATH)
    data.add_argument(
        "--lifecycle-dir", type=Path, default=LIFECYCLE_DIR,
        help="build_blocking_lifecycle_dataset run of the onset swap.",
    )
    data.add_argument(
        "--lead", type=int, default=DEFAULT_LEAD,
        help="Onset lead L: forecasts from Day -L (default 1).",
    )
    data.add_argument(
        "--min-event-length", type=int, default=1,
        help="Shortest blocking event kept, in days, as the swap.",
    )
    data.add_argument(
        "--token-region", type=float, nargs=4,
        default=list(composites.DEFAULT_TOKEN_REGION),
        metavar=("LON_MIN", "LON_MAX", "LAT_MIN", "LAT_MAX"),
        help="Tokens of the region sums (default: the TM sector).",
    )

    figure = parser.add_argument_group("figure")
    figure.add_argument(
        "--n-ranks", type=int, default=DEFAULT_N_RANKS,
        help="Strongest features drawn per step, one row each.",
    )
    figure.add_argument("--dpi", type=int, default=DEFAULT_DPI)

    run = parser.add_argument_group("run")
    run.add_argument("--output", type=Path, default=None)
    run.add_argument(
        "--refresh", action="store_true",
        help="Encode again even when saved sums match the inputs.",
    )
    run.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
        help="Cache rows (snapshots) encoded together.",
    )
    run.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    r'''
    Reject settings before any file is read.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line.

    Raises
    ------
    ValueError
        If the lead lies outside the pre-onset days, or fewer than one
        rank, a batch below one row or a dpi below 1 is asked for.

    Examples
    --------
    >>> _validate_args(build_parser().parse_args([]))
    '''
    last_lead = onset.lifecycle.PRE_ONSET_DAYS
    checks = (
        (1 <= int(args.lead) <= last_lead,
         f"--lead must lie in 1-{last_lead}, got {args.lead}."),
        (int(args.n_ranks) >= 1,
         f"--n-ranks must be at least 1, got {args.n_ranks}."),
        (int(args.batch_size) >= 1,
         f"--batch-size must be at least 1, got {args.batch_size}."),
        (int(args.dpi) >= 1,
         f"--dpi must be at least 1, got {args.dpi}."),
    )
    for valid, message in checks:
        if not valid:
            raise ValueError(message)


# ------------------------------------------------------------------
# Cases
# ------------------------------------------------------------------

def select_cases(
        lifecycle_dir: Path,
        lead: int = DEFAULT_LEAD,
        min_event_length: int = 1,
) -> pd.DataFrame:
    r'''
    Blocking cases and matched controls of a lifecycle run, laid out.

    The swap script's ``lifecycle_onset_inits`` and
    ``lifecycle_control_inits`` choose the days, so they are the
    initial times of its runs.  Each event is one column, in the order
    of its case date; blocking cases take row 0 and a control of rank
    ``r`` row ``r``.

    Parameters
    ----------
    lifecycle_dir : Path
        Output directory of ``build_blocking_lifecycle_dataset``.
    lead : int, optional, default = 1
        Onset lead L: Day -L and its matched controls.
    min_event_length : int, optional, default = 1
        Shortest blocking event kept, in days.

    Returns
    -------
    pd.DataFrame
        One row per case, sorted by row and column: ``group``,
        ``event_id``, ``case_date`` (Day -L of the event),
        ``init_date``, ``control_rank`` (0 for blocking), ``column``,
        ``row`` and ``init_time`` (``INIT_HOUR`` of the initial day).

    Raises
    ------
    ValueError
        If the run has neither a blocking case nor a control of the
        lead, or the lead lies outside the pre-onset days.
    FileNotFoundError
        If a table of the run is missing.

    Examples
    --------
    >>> cases = select_cases(LIFECYCLE_DIR)  # doctest: +SKIP
    >>> cases["group"].value_counts().to_dict()  # doctest: +SKIP
    {'blocking': 8, 'non_blocking': 5}
    '''
    directory = Path(lifecycle_dir)
    catalog = onset._load_lifecycle_catalog(directory)
    events = onset.lifecycle_onset_inits(catalog, lead, min_event_length)
    kept = events["kept"].to_numpy(dtype=bool)
    starts = pd.DatetimeIndex(events["init_date"])[kept]
    blocking = pd.DataFrame({
        "group": BLOCKING,
        "event_id": catalog["event_id"].astype(str).to_numpy()[kept],
        "case_date": starts,
        "init_date": starts,
        "control_rank": 0,
    })
    controls = onset.lifecycle_control_inits(
        onset._load_lifecycle_controls(directory), lead,
    )
    matched = pd.DataFrame({
        "group": NON_BLOCKING,
        "event_id": controls["event_id"].astype(str).to_numpy(),
        "case_date": pd.DatetimeIndex(controls["case_date"]),
        "init_date": pd.DatetimeIndex(controls["init_date"]),
        "control_rank": controls["control_rank"].to_numpy(dtype=np.int64),
    })
    parts = [part for part in (blocking, matched) if len(part)]
    if not parts:
        raise ValueError(
            f"{directory} has no lead-{int(lead)} blocking case and no "
            "matched control."
        )
    cases = pd.concat(parts, ignore_index=True)
    first = cases.groupby("event_id")["case_date"].min()
    first = first.sort_values(kind="stable")
    columns = {event: number for number, event in enumerate(first.index)}
    cases["column"] = cases["event_id"].map(columns).astype(np.int64)
    cases["row"] = cases["control_rank"].astype(np.int64)
    cases["init_time"] = cases["init_date"] + pd.Timedelta(hours=INIT_HOUR)
    return cases.sort_values(["row", "column"]).reset_index(drop=True)


def matched_pairs(cases: object) -> list[tuple[int, int]]:
    r'''
    Blocking cases with a matched control, and their first control.

    Parameters
    ----------
    cases : object
        Output of ``select_cases`` or of ``collect``: anything holding
        ``group``, ``event_id`` and ``control_rank`` by case.

    Returns
    -------
    list[tuple[int, int]]
        Index of the blocking case and of its rank-1 control, in the
        order of the cases.

    Raises
    ------
    ValueError
        If no blocking case has a matched control.

    Examples
    --------
    >>> matched_pairs({
    ...     "group": np.array(["blocking", "blocking", "non_blocking"]),
    ...     "event_id": np.array(["E1", "E2", "E2"]),
    ...     "control_rank": np.array([0, 0, 1]),
    ... })
    [(1, 2)]
    '''
    groups = np.asarray(cases["group"]).astype(str)
    events = np.asarray(cases["event_id"]).astype(str)
    ranks = np.asarray(cases["control_rank"], dtype=np.int64)
    pairs = []
    for case in np.flatnonzero(groups == BLOCKING):
        match = np.flatnonzero(
            (groups == NON_BLOCKING) & (events == events[case])
            & (ranks == 1)
        )
        if match.size:
            pairs.append((int(case), int(match[0])))
    if not pairs:
        raise ValueError(
            "No blocking case has a matched non-blocking case."
        )
    return pairs


def _init_times(cases: pd.DataFrame) -> np.ndarray:
    r'''
    Return the initial times of the cases as ``datetime64[h]``.

    Parameters
    ----------
    cases : pd.DataFrame
        Output of ``select_cases``.

    Returns
    -------
    np.ndarray
        Initial time of every case.

    Examples
    --------
    >>> _init_times(pd.DataFrame({
    ...     "init_time": pd.to_datetime(["2020-01-17"])}))
    array(['2020-01-17T00'], dtype='datetime64[h]')
    '''
    times = pd.DatetimeIndex(cases["init_time"]).values
    return times.astype("datetime64[h]")


def case_indices(
        stamps: np.ndarray,
        targets: np.ndarray,
        cache_path: Path,
) -> np.ndarray:
    r'''
    Find the cached snapshot of every initial time.

    Parameters
    ----------
    stamps : np.ndarray
        ``datetime64[h]`` snapshot times of the cache, increasing.
    targets : np.ndarray
        ``datetime64[h]`` initial times wanted.
    cache_path : Path
        Cache path, for the message.

    Returns
    -------
    np.ndarray
        Snapshot index of every target.

    Raises
    ------
    ValueError
        If a target is not a cached snapshot.

    Examples
    --------
    >>> stamps = np.arange(np.datetime64("2020-01-01T00"),
    ...                    np.datetime64("2020-01-02T00"),
    ...                    np.timedelta64(6, "h"))
    >>> case_indices(stamps, stamps[[2]], Path("test.npy")).tolist()
    [2]
    '''
    stamps = np.asarray(stamps, dtype="datetime64[h]")
    targets = np.asarray(targets, dtype="datetime64[h]")
    position = np.searchsorted(stamps, targets)
    found = position < stamps.size
    found[found] = stamps[position[found]] == targets[found]
    if not found.all():
        missing = ", ".join(str(time) for time in targets[~found])
        raise ValueError(
            f"Initial times {missing} are not cached in {cache_path}; it "
            f"holds {stamps[0]} to {stamps[-1]}."
        )
    return position


# ------------------------------------------------------------------
# Encoding
# ------------------------------------------------------------------

@torch.inference_mode()
def encode_case(
        sae: torch.nn.Module,
        rows: np.ndarray,
        masks: dict[str, np.ndarray],
        device: torch.device,
        batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, np.ndarray]:
    r'''
    Sum and count the activations of every feature over token sets.

    Parameters
    ----------
    sae : torch.nn.Module
        SAE with ``n_dict`` and ``encode``, which returns the codes
        first.
    rows : np.ndarray
        Cache rows, ``(row, token, input)``: here the 25 Euler steps of
        one initial time.
    masks : dict[str, np.ndarray]
        Boolean ``(token,)`` mask of every token set.
    device : torch.device
        Encoding device.
    batch_size : int, optional, default = 5
        Rows encoded together.

    Returns
    -------
    dict[str, np.ndarray]
        ``sum_<set>`` (float32) and ``count_<set>`` (int16, tokens with
        a positive code) of every set, both ``(row, feature)``.

    Raises
    ------
    ValueError
        If a code is negative or not finite: TopK codes never are.

    Examples
    --------
    >>> totals = encode_case(sae, rows, {"global": mask}, device)
    ... # doctest: +SKIP
    >>> totals["sum_global"].shape  # doctest: +SKIP
    (25, 8192)
    '''
    n_rows, n_tokens = rows.shape[:2]
    n_dict = int(sae.n_dict)
    tokens = {
        label: torch.as_tensor(np.flatnonzero(mask), device=device)
        for label, mask in masks.items()
    }
    totals = {}
    for label in tokens:
        totals[f"sum_{label}"] = np.zeros((n_rows, n_dict), np.float32)
        totals[f"count_{label}"] = np.zeros((n_rows, n_dict), np.int16)
    for start in range(0, n_rows, int(batch_size)):
        stop = min(start + int(batch_size), n_rows)
        batch = torch.tensor(
            np.asarray(rows[start:stop]), dtype=torch.float32,
            device=device,
        )
        codes, _ = sae.encode(batch.flatten(0, 1))
        codes = codes.reshape(stop - start, n_tokens, n_dict)
        if not bool(torch.isfinite(codes).all()) or bool((codes < 0).any()):
            raise ValueError(
                "SAE activations must be finite and non-negative."
            )
        for label, index in tokens.items():
            part = codes.index_select(1, index)
            totals[f"sum_{label}"][start:stop] = (
                part.sum(dim=1, dtype=torch.float64).cpu().numpy()
            )
            totals[f"count_{label}"][start:stop] = (
                (part > 0).sum(dim=1).cpu().numpy()
            )
    return totals


def _validate_steps(meta: dict, cache_path: Path) -> list:
    r'''
    Require every Euler step of a 25-step integration in the cache.

    Parameters
    ----------
    meta : dict
        Metadata of the cache.
    cache_path : Path
        Cache path, for the message.

    Returns
    -------
    list
        ``(block, step, pseudo_time)`` of steps 1-25.

    Raises
    ------
    ValueError
        If the integration or the cached steps differ.

    Examples
    --------
    >>> steps = _validate_steps(meta, Path("test.npy"))  # doctest: +SKIP
    >>> [step for _, step, _ in steps][-1]  # doctest: +SKIP
    25
    '''
    steps = maps._select_steps(meta)
    cached = [step for _, step, _ in steps]
    if (int(meta["integration_steps"]) != N_STEPS
            or cached != list(range(1, N_STEPS + 1))):
        raise ValueError(
            f"{cache_path} must hold all {N_STEPS} Euler steps of a "
            f"{N_STEPS}-step integration; it holds steps {cached}."
        )
    return steps


def _provenance(
        args: argparse.Namespace,
        meta: dict,
        cases: pd.DataFrame,
        targets: np.ndarray,
) -> dict:
    r'''
    Inputs that decide the sums, compared before saved ones are reused.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line.
    meta : dict
        Metadata of the cache.
    cases : pd.DataFrame
        Output of ``select_cases``.
    targets : np.ndarray
        Initial times of the cases.

    Returns
    -------
    dict
        Paths and modification times of the cache, its metadata and the
        SAE, the lead, token region, noise and the case layout.

    Examples
    --------
    >>> info = _provenance(args, meta, cases, targets)  # doctest: +SKIP
    '''
    cache_path, sae_path = Path(args.cache), Path(args.sae)
    meta_path = cache_path.with_name(f"{cache_path.stem}_meta.npz")
    return {
        "cache_path": str(cache_path.resolve()),
        "cache_mtime_ns": np.int64(cache_path.stat().st_mtime_ns),
        "meta_mtime_ns": np.int64(meta_path.stat().st_mtime_ns),
        "sae_path": str(sae_path.resolve()),
        "sae_mtime_ns": np.int64(sae_path.stat().st_mtime_ns),
        "flow_checkpoint": str(meta.get("ckpt_path", "")),
        "fixed_noise": np.bool_(bool(meta.get("fixed_noise", False))),
        "noise_seed": np.int64(meta.get("noise_seed", -1)),
        "lead": np.int64(args.lead),
        "token_region": np.asarray(args.token_region, dtype=np.float64),
        "init_time": targets,
        "group": cases["group"].to_numpy(dtype=str),
        "event_id": cases["event_id"].to_numpy(dtype=str),
        "control_rank": cases["control_rank"].to_numpy(dtype=np.int64),
        "row": cases["row"].to_numpy(dtype=np.int64),
        "column": cases["column"].to_numpy(dtype=np.int64),
    }


def _load_saved(path: Path, info: dict) -> dict | None:
    r'''
    Return saved sums whose provenance matches ``info``, else None.

    Parameters
    ----------
    path : Path
        ``case_feature_by_step.npz``.
    info : dict
        Output of ``_provenance``.

    Returns
    -------
    dict or None
        Saved arrays by key, or None when absent or out of date.

    Examples
    --------
    >>> _load_saved(Path("missing.npz"), {}) is None
    True
    '''
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as saved:
        if all(key in saved.files and np.array_equal(saved[key], value)
               for key, value in info.items()):
            return {key: saved[key] for key in saved.files}
    return None


def collect(
        args: argparse.Namespace,
        cases: pd.DataFrame,
) -> tuple[Path, dict]:
    r'''
    Encode the 25 Euler steps of every case, or reuse saved sums.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command line.
    cases : pd.DataFrame
        Output of ``select_cases``.

    Returns
    -------
    tuple[Path, dict]
        Output directory, and the provenance with ``k``, ``n_dict``,
        ``euler_step``, ``pseudo_time``, the token counts of both sets
        and the ``sum_<set>`` and ``count_<set>`` arrays, ``(case,
        step, feature)``.

    Raises
    ------
    ValueError
        If the cache is no strict flow cache of block 7 with all 25
        steps, an initial time is not cached, the token region holds no
        token or the SAE does not encode the cache.

    Examples
    --------
    >>> out, data = collect(args, cases)  # doctest: +SKIP
    >>> data["sum_global"].shape  # doctest: +SKIP
    (13, 25, 8192)
    '''
    cache_path = Path(args.cache)
    cache = np.load(cache_path, mmap_mode="r")
    meta = maps._load_meta(cache_path)
    maps._validate_flow_meta(meta, cache_path, LAYER_INDEX)
    maps._validate_cache(cache, meta, cache_path)
    steps = _validate_steps(meta, cache_path)
    stamps = maps._snapshot_times(meta, len(cache))
    targets = _init_times(cases)
    index = case_indices(stamps, targets, cache_path)
    region = composites.token_region_mask(
        meta["token_lon"], meta["token_lat"], tuple(args.token_region),
    )
    masks = {"global": np.ones(region.shape, dtype=bool), "region": region}
    info = _provenance(args, meta, cases, targets)
    label = f"blocking_lead{int(args.lead)}"
    if bool(info["fixed_noise"]):
        label += f"_fixed_noise_seed{int(info['noise_seed'])}"
    out = (
        Path(args.output) if args.output
        else dictionary_output_dir(args.sae) / "feature_evolution" / label
    )
    path = out / RESULT_FILE
    saved = None if args.refresh else _load_saved(path, info)
    if saved is not None:
        print(f"Reusing {path}")
        return out, saved

    device = torch.device(args.device)
    sae = maps._load_checked_sae(
        Path(args.sae), meta, cache, cache_path, device,
    )
    print(f"{out}: {len(cases)} cases, m={int(sae.n_dict)}, "
          f"k={int(sae.k)}, {device}", flush=True)
    n_snapshots = len(stamps)
    results = []
    for number, snapshot in enumerate(index):
        rows = cache[[block * n_snapshots + int(snapshot)
                      for block, _, _ in steps]]
        results.append(
            encode_case(sae, rows, masks, device, args.batch_size)
        )
        print(f"{cases['group'].iloc[number]} {targets[number]}: "
              f"{N_STEPS} steps encoded ({number + 1}/{len(cases)})",
              flush=True)
    data = dict(
        info,
        k=np.int64(sae.k),
        n_dict=np.int64(sae.n_dict),
        euler_step=np.array([step for _, step, _ in steps]),
        pseudo_time=np.array([time for _, _, time in steps]),
        n_tokens_global=np.int64(masks["global"].sum()),
        n_tokens_region=np.int64(masks["region"].sum()),
    )
    for key in results[0]:
        data[key] = np.stack([result[key] for result in results])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return out, data


# ------------------------------------------------------------------
# Strongest features
# ------------------------------------------------------------------

def _check_token_set(token_set: str) -> None:
    r'''
    Require a token set whose sums are collected.

    Parameters
    ----------
    token_set : str
        Name of the set.

    Raises
    ------
    ValueError
        If it is not one of ``TOKEN_SETS``.

    Examples
    --------
    >>> _check_token_set("region")
    '''
    if token_set not in TOKEN_SETS:
        raise ValueError(
            f"Unknown token set {token_set!r}; choose one of "
            f"{', '.join(TOKEN_SETS)}."
        )


def top_features(
        sums: np.ndarray,
        n_ranks: int = DEFAULT_N_RANKS,
) -> tuple[np.ndarray, np.ndarray]:
    r'''
    Strongest features of every step, by total activation.

    Parameters
    ----------
    sums : np.ndarray
        Total activations ``(..., step, feature)``.
    n_ranks : int, optional, default = 5
        Features kept per step.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Feature numbers and their totals, ``(..., step, rank)``, rank 0
        the strongest; equal totals keep the lower number first.  A
        rank beyond the active features of a step holds
        ``NO_FEATURE`` and 0.

    Raises
    ------
    ValueError
        If ``n_ranks`` is below 1 or above the number of features.

    Examples
    --------
    >>> features, values = top_features(np.array([[1.0, 3.0, 0.0]]), 3)
    >>> features.tolist(), values.tolist()
    ([[1, 0, -1]], [[3.0, 1.0, 0.0]])
    '''
    sums = np.asarray(sums, dtype=np.float64)
    n_features = int(sums.shape[-1])
    if not 1 <= int(n_ranks) <= n_features:
        raise ValueError(
            f"n_ranks must lie in 1-{n_features}, got {n_ranks}."
        )
    order = np.argsort(-sums, axis=-1, kind="stable")[..., :int(n_ranks)]
    values = np.take_along_axis(sums, order, axis=-1)
    return np.where(values > 0, order, NO_FEATURE), values


def _time_labels(data: dict) -> np.ndarray:
    r'''
    Return the initial times of the cases as text.

    Parameters
    ----------
    data : dict
        Output of ``collect``.

    Returns
    -------
    np.ndarray
        ``YYYY-MM-DD HH:MM`` of every case.

    Examples
    --------
    >>> _time_labels({"init_time": np.array(
    ...     ["2020-01-17T00"], dtype="datetime64[h]")}).tolist()
    ['2020-01-17 00:00']
    '''
    times = np.asarray(data["init_time"]).astype("datetime64[s]")
    return np.asarray(pd.DatetimeIndex(times).strftime("%Y-%m-%d %H:%M"))


def top_feature_table(
        data: dict,
        token_set: str = "global",
        n_ranks: int = DEFAULT_N_RANKS,
) -> pd.DataFrame:
    r'''
    The strongest features of every case and step, as a table.

    Parameters
    ----------
    data : dict
        Output of ``collect``.
    token_set : {"global", "region"}, optional, default = "global"
        Token set whose sums are ranked.
    n_ranks : int, optional, default = 5
        Features kept per step.

    Returns
    -------
    pd.DataFrame
        ``init_time``, ``group``, ``event_id``, ``euler_step``,
        ``rank`` (from 1), ``feature`` and ``total_activation``, by
        case, step and rank.

    Raises
    ------
    ValueError
        If the token set is unknown, or as ``top_features``.

    Examples
    --------
    >>> table = top_feature_table(data, "region", 3)  # doctest: +SKIP
    '''
    _check_token_set(token_set)
    features, values = top_features(data[f"sum_{token_set}"], n_ranks)
    case, step, rank = np.indices(features.shape).reshape(3, -1)
    return pd.DataFrame({
        "init_time": _time_labels(data)[case],
        "group": np.asarray(data["group"])[case],
        "event_id": np.asarray(data["event_id"])[case],
        "euler_step": np.asarray(data["euler_step"])[step],
        "rank": rank + 1,
        "feature": features.ravel(),
        "total_activation": values.ravel(),
    })


# ------------------------------------------------------------------
# Figure and tables
# ------------------------------------------------------------------

def _timestamp(value: object) -> pd.Timestamp:
    r'''
    Return a ``datetime64`` value of any unit as a timestamp.

    Parameters
    ----------
    value : object
        Time, e.g. ``datetime64[h]``.

    Returns
    -------
    pd.Timestamp
        The same time.

    Examples
    --------
    >>> _timestamp(np.datetime64("2020-01-17T00", "h"))
    Timestamp('2020-01-17 00:00:00')
    '''
    return pd.Timestamp(np.datetime64(value, "s"))


def _region_text(data: dict, token_set: str) -> str:
    r'''
    Describe the tokens of a set.

    Parameters
    ----------
    data : dict
        Output of ``collect``.
    token_set : {"global", "region"}
        Token set drawn.

    Returns
    -------
    str
        Region and number of tokens.

    Examples
    --------
    >>> _region_text({"n_tokens_global": 512}, "global")
    'all 512 tokens'
    '''
    if token_set == "global":
        return f"all {int(data['n_tokens_global'])} tokens"
    lon_min, lon_max, lat_min, lat_max = (
        float(value) for value in data["token_region"]
    )
    return (
        f"TM sector {lon_min:g}–{lon_max:g}°E, {lat_min:g}–{lat_max:g}°N "
        f"({int(data['n_tokens_region'])} tokens)"
    )


def _column_title(data: dict, case: int) -> str:
    r'''
    Title of a case's column.

    Parameters
    ----------
    data : dict
        Output of ``collect``.
    case : int
        Case index.

    Returns
    -------
    str
        Group and initial time of the case.

    Examples
    --------
    >>> _column_title(data, 0)  # doctest: +SKIP
    'Blocking, Day −1: 2020-01-17 00 UTC'
    '''
    when = f"{_timestamp(data['init_time'][case]):%Y-%m-%d %H} UTC"
    if str(data["group"][case]) == BLOCKING:
        return f"Blocking, Day −{int(data['lead'])}: {when}"
    return f"Matched non-blocking: {when}"


def _pair_title(
        data: dict,
        blocking: int,
        token_set: str,
        n_ranks: int,
) -> str:
    r'''
    Title of one event's figure.

    Parameters
    ----------
    data : dict
        Output of ``collect``.
    blocking : int
        Index of the blocking case.
    token_set : {"global", "region"}
        Token set drawn.
    n_ranks : int
        Features drawn per step.

    Returns
    -------
    str
        Two-line title, naming a fixed initial noise.

    Examples
    --------
    >>> _pair_title(data, 0, "global", 5)  # doctest: +SKIP
    '''
    title = (
        f"{data['event_id'][blocking]} · {int(n_ranks)} strongest "
        f"flow-SAE features at each Euler step (layer {LAYER_INDEX}, "
        f"m={int(data['n_dict'])}, k={int(data['k'])})\n"
        f"Total activation over {_region_text(data, token_set)}"
    )
    if bool(data["fixed_noise"]):
        title += f" · fixed initial noise, seed {int(data['noise_seed'])}"
    return title


def _label_features(
        ax: object,
        steps: np.ndarray,
        features: np.ndarray,
) -> None:
    r'''
    Write the feature number of every step below the axis.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Panel of one rank.
    steps : np.ndarray
        Euler steps.
    features : np.ndarray
        Feature of the rank at each step, ``NO_FEATURE`` for none.

    Returns
    -------
    None

    Examples
    --------
    >>> _label_features(ax, np.arange(1, 26), features)  # doctest: +SKIP
    '''
    for step, feature in zip(steps, features):
        ax.annotate(
            "–" if int(feature) == NO_FEATURE else str(int(feature)),
            xy=(float(step), 0.0), xycoords=("data", "axes fraction"),
            xytext=(0.0, -FEATURE_OFFSET_PT), textcoords="offset points",
            rotation=90, ha="center", va="top",
            fontsize=FEATURE_FONT_SIZE, color=FEATURE_COLOUR,
            annotation_clip=False, clip_on=False,
        )


def feature_colours(features: np.ndarray) -> dict[int, tuple]:
    r'''
    Colour of every feature drawn, in order of first appearance.

    Parameters
    ----------
    features : np.ndarray
        Features in the order they should claim colours, any shape
        (read flattened); ``NO_FEATURE`` is skipped.

    Returns
    -------
    dict[int, tuple]
        RGB colour of ``PALETTE`` by feature; beyond its length the
        colours repeat, with a warning.

    Examples
    --------
    >>> colours = feature_colours(np.array([7, 3, 7, -1]))
    >>> list(colours), colours[7] == PALETTE[0]
    ([7, 3], True)
    '''
    order = [
        int(feature) for feature in pd.unique(np.asarray(features).ravel())
        if int(feature) != NO_FEATURE
    ]
    if len(order) > len(PALETTE):
        print(f"Warning: {len(order)} features share {len(PALETTE)} "
              "colours; some colours repeat.")
    return {
        feature: PALETTE[number % len(PALETTE)]
        for number, feature in enumerate(order)
    }


def plot_pair(
        data: dict,
        blocking: int,
        control: int,
        token_set: str = "global",
        n_ranks: int = DEFAULT_N_RANKS,
) -> Figure:
    r'''
    Strongest features by step, blocking case beside its control.

    Parameters
    ----------
    data : dict
        Output of ``collect``.
    blocking : int
        Index of the blocking case, drawn on the left.
    control : int
        Index of its matched control, drawn on the right.
    token_set : {"global", "region"}, optional, default = "global"
        Token set whose sums are ranked.
    n_ranks : int, optional, default = 5
        Rows, from the strongest feature down.

    Returns
    -------
    Figure
        ``n_ranks`` x 2 panels of bars, one colour per feature over
        the whole figure (``feature_colours``, strongest rank first,
        then blocking before control, then step); the panels of a row
        share their activation axis.

    Raises
    ------
    ValueError
        If the token set is unknown, or as ``top_features``.

    Examples
    --------
    >>> figure = plot_pair(data, 1, 9, "region")  # doctest: +SKIP
    '''
    _check_token_set(token_set)
    n_ranks = int(n_ranks)
    steps = np.asarray(data["euler_step"])
    sums = np.asarray(data[f"sum_{token_set}"], dtype=np.float64)
    cases = (blocking, control)
    ranked = [top_features(sums[case], n_ranks) for case in cases]
    colours = feature_colours(
        np.stack([features for features, _ in ranked]).transpose(2, 0, 1)
    )
    figure = Figure(
        figsize=(FIGURE_WIDTH_IN,
                 ROW_HEIGHT_IN * n_ranks + MARGIN_HEIGHT_IN),
        layout="constrained",
    )
    axes = figure.subplots(n_ranks, 2, squeeze=False, sharey="row")
    for column, (case, (features, values)) in enumerate(
            zip(cases, ranked)):
        axes[0, column].set_title(
            _column_title(data, case),
            color=GROUP_COLOURS[str(data["group"][case])],
            fontsize=COLUMN_TITLE_FONT_SIZE,
        )
        for rank in range(n_ranks):
            ax = axes[rank, column]
            ax.bar(
                steps, values[:, rank], width=BAR_WIDTH,
                color=[
                    colours.get(int(feature), NO_FEATURE_COLOUR)
                    for feature in features[:, rank]
                ],
                edgecolor="none",
            )
            _label_features(ax, steps, features[:, rank])
            ax.set_xticks(steps)
            ax.set_xlim(steps[0] - 0.6, steps[-1] + 0.6)
            ax.tick_params(labelsize=TICK_FONT_SIZE)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    for rank in range(n_ranks):
        axes[rank, 0].set_ylabel(
            f"Rank {rank + 1}\ntotal activation", fontsize=LABEL_FONT_SIZE,
        )
    figure.supxlabel(
        "Euler step, with the feature number below each step",
        fontsize=LABEL_FONT_SIZE,
    )
    figure.suptitle(
        _pair_title(data, blocking, token_set, n_ranks),
        fontsize=TITLE_FONT_SIZE,
    )
    return figure


def write_tables(out: Path, data: dict) -> None:
    r'''
    Write the cases and every active case, step and feature.

    Parameters
    ----------
    out : Path
        Output directory, existing.
    data : dict
        Output of ``collect``.

    Returns
    -------
    None

    Examples
    --------
    >>> write_tables(Path("out"), data)  # doctest: +SKIP
    '''
    labels = _time_labels(data)
    pd.DataFrame({
        "init_time": labels,
        "group": data["group"],
        "event_id": data["event_id"],
        "control_rank": data["control_rank"],
        "row": data["row"],
        "column": data["column"],
    }).to_csv(out / "cases.csv", index=False)
    case, step, feature = np.nonzero(np.asarray(data["sum_global"]) > 0)
    table = pd.DataFrame({
        "init_time": labels[case],
        "group": np.asarray(data["group"])[case],
        "event_id": np.asarray(data["event_id"])[case],
        "euler_step": np.asarray(data["euler_step"])[step],
        "pseudo_time": np.round(np.asarray(data["pseudo_time"])[step], 6),
        "feature": feature,
    })
    for token_set in TOKEN_SETS:
        for kind in ("sum", "count"):
            name = f"{kind}_{token_set}"
            table[name] = np.asarray(data[name])[case, step, feature]
    table.to_csv(out / "case_feature_by_step.csv", index=False)


def main(argv: list[str] | None = None) -> Path:
    r'''
    Select the cases, encode their steps and draw the matched events.

    Parameters
    ----------
    argv : list[str] or None, optional, default = None
        Command line; None reads ``sys.argv``.

    Returns
    -------
    Path
        Directory holding the outputs.

    Raises
    ------
    ValueError
        If a setting is invalid, no blocking case has a matched
        control, or as ``select_cases`` and ``collect``.

    Examples
    --------
    >>> main(["--n-ranks", "3"])  # doctest: +SKIP
    '''
    args = build_parser().parse_args(argv)
    _validate_args(args)
    cases = select_cases(args.lifecycle_dir, args.lead, args.min_event_length)
    # Checked before encoding; the saved cases keep this order.
    pairs = matched_pairs(cases)
    out, data = collect(args, cases)
    write_tables(out, data)
    stem = f"top{int(args.n_ranks)}_features"
    for token_set in TOKEN_SETS:
        top_feature_table(data, token_set, args.n_ranks).to_csv(
            out / f"{stem}_{token_set}.csv", index=False,
        )
        for blocking, control in pairs:
            figure = plot_pair(
                data, blocking, control, token_set, args.n_ranks,
            )
            event = str(data["event_id"][blocking])
            path = out / f"{stem}_{event}_{token_set}.png"
            figure.savefig(path, dpi=args.dpi)
            print(f"Wrote {path}")
    print(f"{len(pairs)} blocking events with a matched control in {out}")
    return out


if __name__ == "__main__":  # pragma: no cover
    main()
