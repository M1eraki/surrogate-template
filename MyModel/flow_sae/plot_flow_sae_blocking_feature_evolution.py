#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Euler-step evolution of flow-SAE features in blocking cases.

For every blocking and non-blocking case of the onset swap
(``feature_swap_onset_european_blocking`` with ``--lifecycle-dir``),
the forecast of ``flow_train_003`` started at 00 UTC of the case day is
followed through its 25 Euler steps, and the total activation of every
SAE feature is drawn against the step, one panel per case.

Cases
    The lead-L onset cases and matched controls of a
    ``build_blocking_lifecycle_dataset`` run on the test years
    (``--lifecycle-dir``, by default the 2020-2021 run of the swap),
    chosen by the functions of the swap script, so the initial times
    are exactly those of its runs: Day -L of every event with an
    available pre-onset phase (blocking) and the lead-L matched
    controls (non-blocking).  With lead 1 these are 8 blocking and 5
    non-blocking initial times.

Activations
    The all-step test cache (``--cache``, 2020-2021, the 25 Euler steps
    stacked in blocks) holds block 7 of every initial time at every
    step, so no model is run.  The 25 rows of a case are encoded by the
    SAE (``--sae``); per step and feature the activation is summed over
    all 512 tokens (``global``) and over the tokens of
    ``--token-region`` (``region``, by default the TM sector of the
    swap), and the tokens where the feature fires are counted.

Figure, one per token set
    The blocking cases fill the top row in time order; each matched
    control sits below its event (one row per control rank), and a slot
    without a case stays empty.  Rows are features, columns Euler steps
    1-25.  Every panel shows the same features in the same order: those
    active in some case at some step (or the ``--top-features`` largest
    by mean total), sorted by the activation centroid of the mean over
    the cases, early steps first.  The colour is the activation over
    the feature's peak in the panel (``--normalise panel``, the shape
    of its evolution) or over all cases (``shared``, comparable between
    cases), in ``--levels`` discrete bins drawn without interpolation:
    0 is white and any positive value takes a colour, so the step where
    a feature switches on stands out.

Outputs, in ``data/flow_sae/<cache>/<dict>/feature_evolution/
blocking_lead<L>[_fixed_noise_seed<n>]/`` (or ``--output``):

* ``case_feature_by_step.npz``: case x step x feature sums and counts
  of both token sets, the cases and the provenance; the next run with
  the same inputs reuses it unless ``--refresh``;
* ``cases.csv``: initial time, group, event, row and column of every
  case;
* ``case_feature_by_step.csv``: every active case, step and feature;
* ``blocking_feature_evolution_<global|region>.png`` and
  ``feature_order_<global|region>.csv`` (rank, feature, centroid and
  mean total of every drawn feature), suffixed ``_shared`` and
  ``_top<N>`` with those options.

Examples
--------
Day -1 cases of the onset swap, dictionary m8192 k128::

    python -m MyModel.flow_sae.plot_flow_sae_blocking_feature_evolution

Intensities comparable between cases, the 300 strongest features::

    python -m MyModel.flow_sae.plot_flow_sae_blocking_feature_evolution \
        --normalise shared --top-features 300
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
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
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
    "feature_order",
    "level_colormap",
    "main",
    "normalise",
    "plot_cases",
    "select_cases",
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
NORMALISATIONS = ("panel", "shared")
NORMALISATION_LABELS = {
    "panel": "Activation / feature peak in the panel",
    "shared": "Activation / feature peak over all cases",
}
DEFAULT_LEVELS = 8
DEFAULT_BATCH_SIZE = 5
DEFAULT_DPI = 300
# [0, ZERO_EDGE) is the white bin, so any positive activation, however
# small against the peak, takes a colour.
ZERO_EDGE = 1.0e-9
# Sampled from the yellow on: the first bin stands out from the white
# zero, and the bins step through yellow, orange and red.
CMAP_NAME = "YlOrRd"
CMAP_RANGE = (0.25, 1.0)
STEP_TICKS = (1, 5, 10, 15, 20, 25)
PANEL_WIDTH_IN = 2.3
PANEL_HEIGHT_IN = 5.5
MARGIN_WIDTH_IN = 1.8
MARGIN_HEIGHT_IN = 1.6
TITLE_FONT_SIZE = 16
PANEL_TITLE_FONT_SIZE = 11
LABEL_FONT_SIZE = 13
TICK_FONT_SIZE = 9
EMPTY_COLOUR = "0.45"
RESULT_FILE = "case_feature_by_step.npz"
FIGURE_STEM = "blocking_feature_evolution"


# ------------------------------------------------------------------
# Command line
# ------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    r'''
    Command-line controls.

    Returns
    -------
    argparse.ArgumentParser
        Parser with input, case, figure and run options.

    Examples
    --------
    >>> args = build_parser().parse_args([])
    >>> args.lead, args.normalise, args.levels, args.top_features
    (1, 'panel', 8, 0)
    '''
    parser = argparse.ArgumentParser(
        description=(
            "Total activation of every flow-SAE feature at each Euler "
            "step, one panel per blocking and non-blocking case."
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
        "--normalise", choices=NORMALISATIONS, default="panel",
        help=("panel (default): each feature over its peak in the "
              "panel; shared: over its peak in all cases."),
    )
    figure.add_argument(
        "--levels", type=int, default=DEFAULT_LEVELS,
        help="Coloured bins of the scale, besides the white zero.",
    )
    figure.add_argument(
        "--top-features", type=int, default=0,
        help="Draw only the N features of largest mean total; 0: all.",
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
        If the lead lies outside the pre-onset days, fewer than two
        levels, a batch below one row, a negative number of features
        or a dpi below 1 is asked for.

    Examples
    --------
    >>> _validate_args(build_parser().parse_args([]))
    '''
    last_lead = onset.lifecycle.PRE_ONSET_DAYS
    checks = (
        (1 <= int(args.lead) <= last_lead,
         f"--lead must lie in 1-{last_lead}, got {args.lead}."),
        (int(args.levels) >= 2,
         f"--levels must be at least 2, got {args.levels}."),
        (int(args.batch_size) >= 1,
         f"--batch-size must be at least 1, got {args.batch_size}."),
        (int(args.top_features) >= 0,
         f"--top-features must be at least 0, got {args.top_features}."),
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
        If a code is negative or not finite: the white zero of the
        colour scale needs non-negative activations.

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
# Feature order and colours
# ------------------------------------------------------------------

def feature_order(
        sums: np.ndarray,
        steps: np.ndarray,
        top: int = 0,
) -> pd.DataFrame:
    r'''
    Features drawn, ordered by the activation centroid over the steps.

    The centroid is that of the mean over the cases, so every panel
    shares one order; ties keep the feature order.

    Parameters
    ----------
    sums : np.ndarray
        Activation sums ``(case, step, feature)``.
    steps : np.ndarray
        Euler step of every step column.
    top : int, optional, default = 0
        Keep the ``top`` features of largest mean total; 0 keeps every
        active feature.

    Returns
    -------
    pd.DataFrame
        ``rank`` (from 1), ``feature``, ``centroid_step`` and
        ``mean_total`` (case mean summed over the steps).

    Raises
    ------
    ValueError
        If no feature is active in any case and step.

    Examples
    --------
    >>> sums = np.zeros((1, 3, 3))
    >>> sums[0, 2, 0], sums[0, 0, 2] = 1.0, 2.0
    >>> feature_order(sums, np.arange(1, 4))["feature"].tolist()
    [2, 0]
    '''
    mean = np.asarray(sums, dtype=np.float64).mean(axis=0)
    total = mean.sum(axis=0)
    active = np.flatnonzero(total > 0)
    if not active.size:
        raise ValueError("No feature is active in any case and step.")
    if 0 < int(top) < active.size:
        strongest = np.argsort(-total[active], kind="stable")[:int(top)]
        active = np.sort(active[strongest])
    steps = np.asarray(steps, dtype=np.float64)
    centroid = steps @ mean[:, active] / total[active]
    order = np.lexsort((active, centroid))
    return pd.DataFrame({
        "rank": np.arange(1, order.size + 1),
        "feature": active[order],
        "centroid_step": centroid[order],
        "mean_total": total[active][order],
    })


def normalise(
        sums: np.ndarray,
        features: np.ndarray,
        mode: str = "panel",
) -> np.ndarray:
    r'''
    Scale the drawn features by their peak, per panel or over all.

    Parameters
    ----------
    sums : np.ndarray
        Activation sums ``(case, step, feature)``.
    features : np.ndarray
        Features drawn, in the order of the rows.
    mode : {"panel", "shared"}, optional, default = "panel"
        Peak of the feature in each case, or over all cases.

    Returns
    -------
    np.ndarray
        Fractions of the peak in [0, 1], ``(case, feature, step)``; a
        feature silent in a case (``panel``) or everywhere is 0.

    Raises
    ------
    ValueError
        If the mode is unknown.

    Examples
    --------
    >>> sums = np.array([[[1.0], [2.0]], [[4.0], [0.0]]])
    >>> normalise(sums, np.array([0]))[:, 0].tolist()
    [[0.5, 1.0], [1.0, 0.0]]
    >>> normalise(sums, np.array([0]), "shared")[:, 0].tolist()
    [[0.25, 0.5], [1.0, 0.0]]
    '''
    if mode not in NORMALISATIONS:
        raise ValueError(
            f"Unknown normalisation {mode!r}; choose one of "
            f"{', '.join(NORMALISATIONS)}."
        )
    values = np.asarray(sums, dtype=np.float64)[:, :, np.asarray(features)]
    values = values.transpose(0, 2, 1)
    axis = 2 if mode == "panel" else (0, 2)
    peak = values.max(axis=axis, keepdims=True)
    return np.divide(
        values, peak, out=np.zeros_like(values), where=peak > 0,
    )


def level_colormap(
        levels: int = DEFAULT_LEVELS,
) -> tuple[ListedColormap, BoundaryNorm, np.ndarray]:
    r'''
    Stepped colour scale with a white zero.

    Parameters
    ----------
    levels : int, optional, default = 8
        Coloured bins of equal width over (0, 1].

    Returns
    -------
    tuple[ListedColormap, BoundaryNorm, np.ndarray]
        White and ``levels`` colours of ``CMAP_NAME`` over
        ``CMAP_RANGE``; the norm of the bins ``[0, ZERO_EDGE)``,
        ``[ZERO_EDGE, 1 / levels)``, ... up to 1; and those bounds.

    Examples
    --------
    >>> cmap, norm, bounds = level_colormap(4)
    >>> int(norm(0.0)), int(norm(1.0e-6)), int(norm(1.0))
    (0, 1, 4)
    '''
    shades = matplotlib.colormaps[CMAP_NAME](
        np.linspace(*CMAP_RANGE, int(levels))
    )
    cmap = ListedColormap(np.vstack([[1.0, 1.0, 1.0, 1.0], shades]))
    bounds = np.concatenate([
        [0.0, ZERO_EDGE], np.arange(1, int(levels) + 1) / int(levels),
    ])
    norm = BoundaryNorm(bounds, cmap.N, clip=True)
    return cmap, norm, bounds


def _level_labels(bounds: np.ndarray) -> list[str]:
    r'''
    Label the bounds of the colour bar.

    Parameters
    ----------
    bounds : np.ndarray
        Bounds of ``level_colormap``.

    Returns
    -------
    list[str]
        ``0``, ``>0`` for the white edge, then every bound.

    Examples
    --------
    >>> _level_labels(level_colormap(2)[2])
    ['0', '>0', '0.5', '1']
    '''
    return ["0", ">0"] + [f"{value:g}" for value in bounds[2:]]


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


def _panel_title(
        group: str,
        event_id: str,
        init_time: object,
        lead: int,
) -> str:
    r'''
    Title of one case's panel.

    Parameters
    ----------
    group : str
        ``blocking`` or ``non_blocking``.
    event_id : str
        Event of the case, or the event it is matched to.
    init_time : object
        Initial time.
    lead : int
        Onset lead L.

    Returns
    -------
    str
        Two-line title.

    Examples
    --------
    >>> _panel_title("blocking", "E20200118",
    ...              np.datetime64("2020-01-17T00", "h"), 1)
    'Blocking E20200118\nDay −1: 2020-01-17 00 UTC'
    '''
    when = f"{_timestamp(init_time):%Y-%m-%d %H} UTC"
    if group == BLOCKING:
        return f"Blocking {event_id}\nDay −{int(lead)}: {when}"
    return f"Non-blocking {when}\nmatched to {event_id}"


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
    'All 512 tokens'
    '''
    if token_set == "global":
        return f"All {int(data['n_tokens_global'])} tokens"
    lon_min, lon_max, lat_min, lat_max = (
        float(value) for value in data["token_region"]
    )
    return (
        f"TM sector {lon_min:g}–{lon_max:g}°E, {lat_min:g}–{lat_max:g}°N "
        f"({int(data['n_tokens_region'])} tokens)"
    )


def _figure_title(data: dict, token_set: str, n_features: int) -> str:
    r'''
    Title of one token set's figure.

    Parameters
    ----------
    data : dict
        Output of ``collect``.
    token_set : {"global", "region"}
        Token set drawn.
    n_features : int
        Features drawn.

    Returns
    -------
    str
        Two-line title, naming a fixed initial noise.

    Examples
    --------
    >>> _figure_title(data, "global", 3000)  # doctest: +SKIP
    '''
    title = (
        f"Flow SAE · layer {LAYER_INDEX} · m={int(data['n_dict'])}, "
        f"k={int(data['k'])} · total activation by Euler step, "
        f"forecasts from {INIT_HOUR:02d} UTC\n"
        f"{_region_text(data, token_set)} · {int(n_features)} features"
    )
    if bool(data["fixed_noise"]):
        title += f" · fixed initial noise, seed {int(data['noise_seed'])}"
    return title


def plot_cases(
        data: dict,
        token_set: str = "global",
        mode: str = "panel",
        levels: int = DEFAULT_LEVELS,
        top: int = 0,
) -> tuple[Figure, pd.DataFrame]:
    r'''
    One panel of features by Euler step per case.

    Parameters
    ----------
    data : dict
        Output of ``collect``.
    token_set : {"global", "region"}, optional, default = "global"
        Token set whose sums are drawn.
    mode : {"panel", "shared"}, optional, default = "panel"
        Normalisation of ``normalise``.
    levels : int, optional, default = 8
        Coloured bins of ``level_colormap``.
    top : int, optional, default = 0
        Features of ``feature_order``; 0 draws every active one.

    Returns
    -------
    tuple[Figure, pd.DataFrame]
        The figure, and the order of its feature rows.

    Raises
    ------
    ValueError
        If the token set or normalisation is unknown, or no feature is
        active.

    Examples
    --------
    >>> figure, order = plot_cases(data, "region")  # doctest: +SKIP
    '''
    if token_set not in TOKEN_SETS:
        raise ValueError(
            f"Unknown token set {token_set!r}; choose one of "
            f"{', '.join(TOKEN_SETS)}."
        )
    steps = np.asarray(data["euler_step"])
    sums = np.asarray(data[f"sum_{token_set}"], dtype=np.float64)
    order = feature_order(sums, steps, top)
    values = normalise(sums, order["feature"].to_numpy(), mode)
    rows = np.asarray(data["row"], dtype=np.int64)
    columns = np.asarray(data["column"], dtype=np.int64)
    n_rows, n_columns = int(rows.max()) + 1, int(columns.max()) + 1
    cmap, norm, bounds = level_colormap(levels)
    figure = Figure(
        figsize=(PANEL_WIDTH_IN * n_columns + MARGIN_WIDTH_IN,
                 PANEL_HEIGHT_IN * n_rows + MARGIN_HEIGHT_IN),
        layout="constrained",
    )
    axes = figure.subplots(n_rows, n_columns, squeeze=False, sharey=True)
    slots = {
        (int(row), int(column)): case
        for case, (row, column) in enumerate(zip(rows, columns))
    }
    extent = (steps[0] - 0.5, steps[-1] + 0.5, len(order) + 0.5, 0.5)
    for (row, column), ax in np.ndenumerate(axes):
        case = slots.get((row, column))
        if case is None:
            ax.set_axis_off()
            ax.text(
                0.5, 0.5,
                "No blocking case" if row == 0
                else "No matched\nnon-blocking case",
                ha="center", va="center", transform=ax.transAxes,
                color=EMPTY_COLOUR, fontsize=PANEL_TITLE_FONT_SIZE,
            )
            continue
        # No interpolation: the bins stay sharp at the switch-on step.
        ax.imshow(
            values[case], extent=extent, aspect="auto", cmap=cmap,
            norm=norm, interpolation="nearest",
        )
        group = str(data["group"][case])
        ax.set_title(
            _panel_title(group, str(data["event_id"][case]),
                         data["init_time"][case], int(data["lead"])),
            color=GROUP_COLOURS[group], fontsize=PANEL_TITLE_FONT_SIZE,
        )
        ax.set_xticks(STEP_TICKS)
        ax.tick_params(labelsize=TICK_FONT_SIZE)
    bar = figure.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=0.6,
        spacing="uniform", pad=0.015,
    )
    bar.set_ticks(bounds, labels=_level_labels(bounds))
    bar.set_label(NORMALISATION_LABELS[mode], fontsize=LABEL_FONT_SIZE)
    figure.supxlabel("Euler step", fontsize=LABEL_FONT_SIZE)
    figure.supylabel(
        "Feature, ordered by activation centroid (early to late steps)",
        fontsize=LABEL_FONT_SIZE,
    )
    figure.suptitle(
        _figure_title(data, token_set, len(order)),
        fontsize=TITLE_FONT_SIZE,
    )
    return figure, order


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
    times = np.asarray(data["init_time"]).astype("datetime64[s]")
    labels = np.asarray(pd.DatetimeIndex(times).strftime("%Y-%m-%d %H:%M"))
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
    Select the cases, encode their steps and draw both token sets.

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
        If a setting is invalid, or as ``select_cases``, ``collect``
        and ``plot_cases``.

    Examples
    --------
    >>> main(["--normalise", "shared"])  # doctest: +SKIP
    '''
    args = build_parser().parse_args(argv)
    _validate_args(args)
    cases = select_cases(args.lifecycle_dir, args.lead, args.min_event_length)
    out, data = collect(args, cases)
    write_tables(out, data)
    suffix = "" if args.normalise == "panel" else f"_{args.normalise}"
    if args.top_features:
        suffix += f"_top{int(args.top_features)}"
    for token_set in TOKEN_SETS:
        figure, order = plot_cases(
            data, token_set, args.normalise, args.levels, args.top_features,
        )
        path = out / f"{FIGURE_STEM}_{token_set}{suffix}.png"
        figure.savefig(path, dpi=args.dpi)
        order.to_csv(
            out / f"feature_order_{token_set}{suffix}.csv", index=False,
        )
        print(f"Wrote {path}")
    groups = pd.Series(np.asarray(data["group"])).value_counts()
    print(f"{int(groups.get(BLOCKING, 0))} blocking and "
          f"{int(groups.get(NON_BLOCKING, 0))} non-blocking cases in {out}")
    return out


if __name__ == "__main__":  # pragma: no cover
    main()
