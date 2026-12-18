#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Rank-conditioned maps and month/hour occurrence for the flow SAE.

The flow counterpart of ``plot_sae_position_maps_month_hour``.  For one
Euler step of ``flow_train_003`` (default step 25, ``t = 0.96``) the
step's block of the strict flow test cache is encoded with its SAE
(``layer7_flow003_strict/dict_m8192_k128``), and the features of every
time are ordered by their 512-token sum, as in
``group_flow_times_by_dominant_feature``.  For ``--position`` (default
3) every feature ``j`` found there gets the composite of
``plot_sae_position_feature_composites`` over the times ``T_j`` at
which it holds that position,

.. math::

    \bar A_j(p) = \frac{1}{|T_j|} \sum_{t \in T_j} A_j(t, p),

zeros included, and the month-by-hour table of those times.  The
``--max-features`` (2) largest groups are drawn by
``plot_maps_month_hour`` itself, so the figure reads exactly like the
deterministic one: mean activation maps on one shared scale above the
counts per month and hour, shaded by the share of that slot's times.
At step 25 and position 3 these are #4691 and #7159; ``--features``
draws chosen features instead.  No figure title, as in the
deterministic figure; the step is in the file names.

The period defaults to calendar 2020, the 1,464 initial conditions of
the deterministic figures.  It has to hold every month at every hour,
which the month-by-hour table needs.  When
``group_flow_times_by_dominant_feature`` has written the groups of the
same step, period and score, the group sizes at the position are
checked against them.

Outputs, in ``--output-dir`` (by default
``data/flow_sae/sae_dominant_feature_groups_layer7_flow003_strict_``
``dict_m8192_k128``), with ``<stem>`` =
``position3_composites_sum_20200101_20201231_step25``:
``<stem>_groups.csv`` (every group at the position, per season and
hour), ``<stem>_month_hour.csv``, the figure
``<stem>_maps_month_hour.png`` and its data
``<stem>_maps_month_hour.npz``, which ``--plot-data`` redraws without
encoding.

Examples
--------
Position 3 at step 25 over 2020, its two largest groups::

    python -m MyModel.flow_sae.plot_flow_sae_position_maps_month_hour

Redraw from the saved data::

    python -m MyModel.flow_sae.plot_flow_sae_position_maps_month_hour \
        --plot-data FILE.npz
'''

# System modules
from __future__ import annotations

import argparse
from pathlib import Path

if __name__ == "__main__" and not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from MyModel.flow_sae import group_output_dir

# External modules
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Internal modules
from MyModel.flow_sae import group_flow_times_by_dominant_feature as gft
from evaluation.sae import group_times_by_dominant_feature as groups
from MyModel.flow_sae import plot_flow_sae_feature_maps as pfm
from evaluation.sae import plot_sae_leading_feature_coverage as leading
from evaluation.sae import plot_sae_position_feature_composites as composites
from evaluation.sae import plot_sae_position_maps_month_hour as mh


__all__ = [
    "build_parser",
    "check_group_counts",
    "compute_plot_data",
    "load_plot_data",
    "main",
    "render",
    "select_features",
]


DEFAULT_EULER_STEP = 25
DEFAULT_POSITION = 3
DEFAULT_MAX_FEATURES = 2
PLOT_DATA_KEYS = (
    "features", "counts", "mean_maps", "lon_edges", "lat_edges",
    "month_hour", "stem", "position",
)


def build_parser() -> argparse.ArgumentParser:
    r'''
    Command-line controls.

    Period and scoring defaults are read from the parser of
    ``plot_sae_position_feature_composites``, so the flow and
    deterministic figures keep the same settings.

    Returns
    -------
    argparse.ArgumentParser
        Parser with paths, step, period, position and plotting options.

    Examples
    --------
    >>> args = build_parser().parse_args([])
    >>> args.euler_step, args.position, args.max_features
    (25, 3, 2)
    '''
    reference = composites.build_parser()
    parser = argparse.ArgumentParser(
        description=(
            "Mean activation of the features at one position of the "
            "flow SAE's ranking, over the times they hold it, above "
            "their month-by-hour occurrence, for one Euler step."
        )
    )
    parser.add_argument("--cache-path", type=Path, default=gft.CACHE_PATH)
    parser.add_argument("--sae-path", type=Path, default=gft.SAE_PATH)
    parser.add_argument("--layer-index", type=int, default=gft.LAYER_INDEX)
    parser.add_argument(
        "--euler-step", type=int, default=DEFAULT_EULER_STEP,
        help="Euler step counted from 1, one of the cached steps.",
    )
    parser.add_argument(
        "--start-time", default=reference.get_default("start_time"),
    )
    parser.add_argument(
        "--end-time", default=reference.get_default("end_time"),
        help="Exclusive end of the period.",
    )
    parser.add_argument(
        "--position", type=int, default=DEFAULT_POSITION,
        help="Position of the ranking (1 = most active feature).",
    )
    parser.add_argument(
        "--peak-selection-mode", choices=("max", "sum"),
        default=reference.get_default("peak_selection_mode"),
        help="Score ordering the features of every time.",
    )
    parser.add_argument(
        "--max-features", type=int, default=DEFAULT_MAX_FEATURES,
        help="Largest groups drawn; the others are only tabulated.",
    )
    parser.add_argument(
        "--features", type=int, nargs="+", default=None,
        help="Draw these features instead of the largest groups.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Default: data/flow_sae/sae_dominant_feature_groups_<sae>.",
    )
    parser.add_argument(
        "--output-path", type=Path, default=None,
        help="Figure path; default <output-dir>/<stem>_maps_month_hour.png.",
    )
    parser.add_argument(
        "--plot-data", type=Path, default=None,
        help="Redraw from a saved .npz instead of encoding the cache.",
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
    Check the counts and features before the cache is read.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Raises
    ------
    ValueError
        If ``--position``, ``--max-features`` or
        ``--snapshots-per-batch`` is below 1, or ``--features`` repeats
        a feature.

    Examples
    --------
    >>> _validate_args(build_parser().parse_args([]))
    '''
    for name in ("position", "max_features", "snapshots_per_batch"):
        value = int(getattr(args, name))
        if value < 1:
            raise ValueError(
                f"--{name.replace('_', '-')} must be at least 1, got "
                f"{value}."
            )
    chosen = [int(feature) for feature in args.features or []]
    if len(set(chosen)) != len(chosen):
        raise ValueError(f"--features must be distinct, got {chosen}.")


def _validate_month_hour_grid(stamps: np.ndarray) -> None:
    r'''
    Require every month of the period at every hour of the period.

    Parameters
    ----------
    stamps : np.ndarray
        Times of the period.

    Raises
    ------
    ValueError
        If a month lacks an hour of day, which leaves a cell of the
        month-by-hour table empty.

    Examples
    --------
    >>> _validate_month_hour_grid(np.array(
    ...     ["2020-01-01T00", "2020-01-01T06"], dtype="datetime64[h]",
    ... ))
    '''
    index = pd.DatetimeIndex(np.asarray(stamps))
    present = set(zip(index.month, index.hour))
    missing = [
        (int(month), int(hour))
        for month in sorted(set(index.month))
        for hour in sorted(set(index.hour))
        if (month, hour) not in present
    ]
    if missing:
        raise ValueError(
            f"The period lacks {len(missing)} (month, hour) slots, e.g. "
            f"{missing[:3]}; the month-by-hour table needs every month "
            "and hour."
        )


def select_features(
        table: pd.DataFrame,
        max_features: int,
        features: list | None = None,
) -> list:
    r'''
    Features drawn: the largest groups, or the chosen ones.

    Parameters
    ----------
    table : pd.DataFrame
        Groups at the position, largest first (``group_table`` of
        ``plot_sae_position_feature_composites``).
    max_features : int
        Largest groups drawn when ``features`` is None.
    features : list or None, optional, default = None
        Chosen features, in drawing order.

    Returns
    -------
    list
        Feature indices.

    Raises
    ------
    ValueError
        If a chosen feature never holds the position.

    Examples
    --------
    >>> table = pd.DataFrame({"feature": [7, 3, 9], "n_times": [5, 3, 1]})
    >>> select_features(table, 2), select_features(table, 2, [9])
    ([7, 3], [9])
    '''
    held = [int(feature) for feature in table["feature"]]
    if features:
        missing = [int(f) for f in features if int(f) not in held]
        if missing:
            raise ValueError(
                f"Features {missing} never hold the position; its groups "
                f"are {held}."
            )
        return [int(feature) for feature in features]
    return held[:int(max_features)]


def check_group_counts(
        table: pd.DataFrame,
        groups_path: Path,
        position: int,
) -> bool:
    r'''
    Compare the group sizes with those of the dominant-feature groups.

    Parameters
    ----------
    table : pd.DataFrame
        Groups at the position, with ``feature`` and ``n_times``.
    groups_path : Path
        ``*_step<n>_groups.csv`` of
        ``group_flow_times_by_dominant_feature`` for the same step,
        period and score.
    position : int
        Position compared.

    Returns
    -------
    bool
        True if compared, False if the file or the position is absent.

    Raises
    ------
    ValueError
        If the group sizes differ.

    Examples
    --------
    >>> check_group_counts(table, Path("missing.csv"), 3)
    ... # doctest: +SKIP
    False
    '''
    groups_path = Path(groups_path)
    if not groups_path.is_file():
        print(f"No {groups_path.name}; group sizes not cross-checked")
        return False
    written = pd.read_csv(groups_path)
    rows = written[written["position"] == int(position)]
    if rows.empty:
        print(f"{groups_path.name} has no position {int(position)}")
        return False
    expected = {
        int(feature): int(count)
        for feature, count in zip(rows["feature"], rows["n_times"])
    }
    found = {
        int(feature): int(count)
        for feature, count in zip(table["feature"], table["n_times"])
    }
    if expected != found:
        raise ValueError(
            f"Group sizes at position {int(position)} do not match "
            f"{groups_path}: {found} here, {expected} there."
        )
    print(f"Group sizes match {groups_path.name}")
    return True


def _stem(
        position: int,
        mode: str,
        stamps: np.ndarray,
        step: int,
) -> str:
    r'''
    Return the file-name stem of a position, score, period and step.

    Parameters
    ----------
    position : int
        Ranking position.
    mode : str
        Peak selection mode.
    stamps : np.ndarray
        Times of the period.
    step : int
        Euler step, from 1.

    Returns
    -------
    str
        ``position<p>_composites_<mode>_<first>_<last>_step<n>``, the
        deterministic stem with the step appended.

    Examples
    --------
    >>> _stem(3, "sum", np.array(
    ...     ["2020-01-01T00", "2020-12-31T18"], dtype="datetime64[h]",
    ... ), 25)
    'position3_composites_sum_20200101_20201231_step25'
    '''
    first = pd.Timestamp(np.asarray(stamps)[0])
    last = pd.Timestamp(np.asarray(stamps)[-1])
    return (
        f"position{int(position)}_composites_{mode}_{first:%Y%m%d}_"
        f"{last:%Y%m%d}_step{int(step):02d}"
    )


def compute_plot_data(
        args: argparse.Namespace,
        output_dir: Path,
) -> dict:
    r'''
    Encode one step, composite the position and write its tables.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    output_dir : Path
        Directory of the tables.

    Returns
    -------
    dict
        Plot data: ``features``, ``counts``, ``mean_maps`` ``(feature,
        32, 16)``, ``lon_edges``, ``lat_edges``, ``month_hour``
        (records), ``stem``, ``position``, ``euler_step``,
        ``pseudo_time``, ``cache_path`` and ``sae_path``.

    Raises
    ------
    FileNotFoundError
        If the cache is missing.
    ValueError
        If the cache, step, period or SAE is unusable, a chosen
        feature never holds the position, or the group sizes differ
        from those of ``group_flow_times_by_dominant_feature``.

    Examples
    --------
    >>> data = compute_plot_data(args, Path("out"))  # doctest: +SKIP
    '''
    import torch

    cache, meta, stamps = gft.load_flow_cache(
        args.cache_path, args.layer_index,
    )
    first, stop, _, _ = pfm._resolve_period(
        stamps, args.start_time, args.end_time,
    )
    period = stamps[first:stop]
    _validate_month_hour_grid(period)
    [(block, step, pseudo_time)] = pfm._select_steps(
        meta, str(int(args.euler_step)),
    )
    device = torch.device(
        args.device if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    sae = pfm._load_checked_sae(
        args.sae_path, meta, cache, Path(args.cache_path), device,
    )
    offset = block * int(meta["n_dataset_snapshots"])
    print(f"Cache: {args.cache_path} ({period[0]} to {period[-1]})")
    print(
        f"SAE: {args.sae_path} (n_dict={int(sae.n_dict)}), Euler step "
        f"{step} (t = {pseudo_time:.2f}), {period.size:,} snapshots"
    )

    seasons = leading.season_index(period)
    stats = composites.accumulate_position_composites(
        sae, cache[offset + first:offset + stop], device,
        int(args.snapshots_per_batch), int(args.position), seasons,
        args.peak_selection_mode,
    )
    table = composites.group_table(stats["feature"], period, seasons)
    ordinal = groups.ordinal(int(args.position))
    print(f"{ordinal} position: {len(table)} features")
    print(table.to_string(index=False))
    check_group_counts(
        table,
        output_dir / (
            f"{gft._period_stem(args.peak_selection_mode, period)}_"
            f"step{step:02d}_groups.csv"
        ),
        int(args.position),
    )
    features = select_features(table, args.max_features, args.features)
    print(f"Drawn: {', '.join(f'#{feature}' for feature in features)}")
    counts = np.array(
        [int(np.sum(stats["feature"] == feature)) for feature in features],
        dtype=np.int64,
    )
    month_hour = composites.month_hour_table(
        stats["feature"], period, features,
    )

    stem = _stem(args.position, args.peak_selection_mode, period, step)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / f"{stem}_groups.csv", index=False)
    month_hour.to_csv(output_dir / f"{stem}_month_hour.csv", index=False)
    print(f"Wrote {output_dir / f'{stem}_groups.csv'}")
    lon_edges, lat_edges = leading.patch_edges()
    return {
        "features": np.asarray(features, dtype=np.int64),
        "counts": counts,
        "mean_maps": composites.composite_maps(
            stats["sum"][features], counts,
        ),
        "lon_edges": lon_edges,
        "lat_edges": lat_edges,
        "month_hour": month_hour.to_records(index=False),
        "stem": np.asarray(stem),
        "position": np.int64(args.position),
        "euler_step": np.int64(step),
        "pseudo_time": np.float64(pseudo_time),
        "cache_path": np.asarray(str(Path(args.cache_path).resolve())),
        "sae_path": np.asarray(str(Path(args.sae_path).resolve())),
    }


def load_plot_data(path: Path) -> dict:
    r'''
    Read the plot data saved by an earlier run.

    Parameters
    ----------
    path : Path
        ``*_maps_month_hour.npz``.

    Returns
    -------
    dict
        Its arrays.

    Raises
    ------
    FileNotFoundError
        If the file is missing.
    ValueError
        If an entry needed for the figure is missing.

    Examples
    --------
    >>> data = load_plot_data(Path("x_maps_month_hour.npz"))
    ... # doctest: +SKIP
    '''
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing plot data: {path}")
    with np.load(path, allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}
    missing = [key for key in PLOT_DATA_KEYS if key not in data]
    if missing:
        raise ValueError(f"{path} lacks {missing}.")
    return data


def render(data: dict, output_path: Path, dpi: int = 300) -> Path:
    r'''
    Draw the figure with ``plot_maps_month_hour``.

    Parameters
    ----------
    data : dict
        Output of ``compute_plot_data`` or ``load_plot_data``.
    output_path : Path
        PNG destination.
    dpi : int, optional, default = 300
        Raster resolution.

    Returns
    -------
    Path
        ``output_path``.

    Examples
    --------
    >>> render(data, Path("out.png"))  # doctest: +SKIP
    PosixPath('out.png')
    '''
    figure = mh.plot_maps_month_hour(
        [int(feature) for feature in data["features"]], data["counts"],
        data["mean_maps"], pd.DataFrame.from_records(data["month_hour"]),
        data["lon_edges"], data["lat_edges"], Path(output_path), int(dpi),
        rank=int(data["position"]),
    )
    plt.close(figure)
    return Path(output_path)


def main(argv: list[str] | None = None) -> None:
    r'''
    Encode, composite and draw, or redraw from saved plot data.

    Parameters
    ----------
    argv : list[str] or None, optional
        Command-line arguments; None reads ``sys.argv``.

    Raises
    ------
    FileNotFoundError
        If the SAE checkpoint, the cache or the plot data is missing.
    ValueError
        If an argument, the cache, the period, the SAE or a feature is
        unusable.

    Examples
    --------
    >>> main(["--euler-step", "25"])  # doctest: +SKIP
    '''
    args = build_parser().parse_args(argv)
    _validate_args(args)
    output_dir = Path(
        args.output_dir or group_output_dir(args.sae_path)
    )
    if args.plot_data is not None:
        data = load_plot_data(args.plot_data)
    else:
        if not Path(args.sae_path).exists():
            raise FileNotFoundError(
                f"Missing SAE checkpoint: {args.sae_path}"
            )
        data = compute_plot_data(args, output_dir)
    output = Path(
        args.output_path
        or output_dir / f"{str(data['stem'])}_maps_month_hour.png"
    )
    render(data, output, args.dpi)
    if args.plot_data is None:
        np.savez_compressed(output.with_suffix(".npz"), **data)
        print(f"Wrote {output.with_suffix('.npz')}")


if __name__ == "__main__":
    main()
