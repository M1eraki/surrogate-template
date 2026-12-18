#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Geographic maps of the leading flow-SAE features, one set per step.

The flow model ``flow_train_003`` integrates 25 explicit Euler steps,
and its strict SAE (``layer7_flow003_strict/dict_m8192_k128``) was
trained on block 7 at two of them: step 1 (``t = 0``, pure-noise input)
and step 25 (``t = 0.96``).  The test cache holds exactly those two
steps, stacked in blocks (rows ``[0, N)`` and ``[N, 2N)``), so no model
is run here.  The rows of each step are encoded with the SAE
separately and reduced as ``plot_sae_feature_maps`` reduces them in
``MODE=online``; the reductions are saved as one atlas per step, and
each step is drawn by that script, so figures and tables read exactly
like the deterministic ones.

Each step ranks its own leading ``N_FEATURES`` (32).  The CSV of a step
gains one column, ``rank_at_step_<m>``: the rank of the same feature at
the other step ``m``, under the same score.  It shows directly whether
the leading features of ``t = 0`` and ``t = 0.96`` are the same ones.

Settings
    Ranking, field and interpolation follow the 2020 test example of
    ``plot_sae_feature_maps``: ``RANK_BY=total`` (sum over snapshots
    and tokens), ``FIELD=geo_mean``, ``UPSAMPLE=1``,
    ``UPSAMPLE_METHOD=bilinear``; 32 maps in 4 columns, as in the
    deterministic top-32 figure.  The title goes through that script's
    ``FIGURE_TITLE``, e.g. ``Flow matching, Euler step 25
    (t = 0.96), test 2020`` (``MODEL_LABEL`` names the model).

Period
    By default the test period of the deterministic maps, i.e.
    ``plot_sae_feature_maps``'s ``ONLINE_START_TIME`` and
    ``ONLINE_END_TIME`` (2020-01-01 to 2021-01-01).  Both models read
    the same test store and stamp a snapshot by its initial condition,
    so this is the same 1,464 six-hourly initial conditions as
    ``sae_feature_maps_m8192_k128_test2020_graphcast_strict_top32``,
    and the total scores are sums over equally many snapshots.
    ``START_TIME`` and ``END_TIME`` select another half-open period,
    which has to be a complete six-hour grid; both set empty select
    the whole cache (2020-2021, 2,923 snapshots), and a period other
    than the deterministic one is announced as not comparable.

Outputs, per step ``n`` (two digits, ``OUTPUT_DIR`` defaults to ``data/flow_sae``)
    ``OUTPUT_DIR/<OUTPUT_PREFIX>_m8192_k128_test<period>_step<n>``
    ``.png``, ``_zonal_anomaly.png`` and ``.csv``; the atlas
    ``OUTPUT_DIR/<cache>/<dict>/atlas_<checkpoint>_test<period>_step<n>/atlas.npz``.
    An evaluation cache outside the training cache adds its directory
    name below ``<dict>``, so noise variants keep separate atlases.
    The next run reuses a matching atlas (``RECOMPUTE=1`` rebuilds it).

Examples
--------
Both cached steps over 2020, the period of the deterministic maps::

    python -m MyModel.flow_sae.plot_flow_sae_feature_maps

Step 25 over the whole test cache, 2020-2021::

    START_TIME= END_TIME= EULER_STEPS=25 \
        python -m MyModel.flow_sae.plot_flow_sae_feature_maps
'''

# System modules
from __future__ import annotations

import contextlib
import csv
import os
from collections.abc import Iterator
from pathlib import Path

if __name__ == "__main__" and not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from MyModel.flow_sae import REPO_ROOT, RESULTS_DIR, dictionary_output_dir

# External modules
import numpy as np
import torch

# Internal modules
from evaluation.sae import plot_sae_feature_maps as fm
from evaluation.sae.feature_atlas import (
    _decode_cache_times,
    _load_sae,
    _period_bounds,
    _validate_sae_cache_mode,
)


__all__ = [
    "add_other_step_ranks",
    "compute_step_atlas",
    "feature_ranks",
    "main",
    "render_step",
    "save_atlas",
]


LAYER_INDEX = int(os.environ.get("LAYER_INDEX", "7"))
CACHE_DIR = Path(
    os.environ.get(
        "CACHE_DIR",
        str(REPO_ROOT / f"data/sae/layer{LAYER_INDEX}_flow003_strict"),
    )
)
DICT_NAME = os.environ.get("DICT_NAME", "dict_m8192_k128")
# sae_best.pt has the lowest validation loss; sae.pt is the last step.
SAE_CHECKPOINT = os.environ.get("SAE_CHECKPOINT", "sae_best.pt")
SAE_PATH = Path(
    os.environ.get(
        "SAE_PATH", str(CACHE_DIR / DICT_NAME / SAE_CHECKPOINT),
    )
)
EVAL_CACHE = Path(
    os.environ.get("EVAL_CACHE", str(CACHE_DIR / "test.npy"))
)
# Half-open [START_TIME, END_TIME), by default the 2020 test period of
# the deterministic maps. Set empty: the first cached time and six hours
# after the last, i.e. the whole cache.
DEFAULT_START_TIME = fm.ONLINE_START_TIME
DEFAULT_END_TIME = fm.ONLINE_END_TIME
START_TIME = os.environ.get("START_TIME", DEFAULT_START_TIME).strip()
END_TIME = os.environ.get("END_TIME", DEFAULT_END_TIME).strip()
# Comma-separated Euler steps counted from 1; empty: every cached step.
EULER_STEPS = os.environ.get("EULER_STEPS", "").strip()
# Model named in the titles; set empty for the directory of the cached
# checkpoint, e.g. flow_train_003.
MODEL_LABEL = os.environ.get("MODEL_LABEL", "Flow matching").strip()
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", str(RESULTS_DIR)))
OUTPUT_PREFIX = os.environ.get("OUTPUT_PREFIX", "sae_feature_maps_flow003")
N_FEATURES = int(os.environ.get("N_FEATURES", "32"))
N_COLUMNS = int(os.environ.get("N_COLUMNS", "4"))
RANK_BY = os.environ.get("RANK_BY", "total").strip()
FIELD = os.environ.get("FIELD", "geo_mean").strip()
UPSAMPLE = os.environ.get("UPSAMPLE", "1") != "0"
UPSAMPLE_METHOD = (
    os.environ.get("UPSAMPLE_METHOD", "bilinear").strip().lower()
)
# 16 snapshots are 8,192 vectors, about 0.8 GB of latents at m = 8192.
SNAPSHOTS_PER_BATCH = int(os.environ.get("SNAPSHOTS_PER_BATCH", "16"))
RECOMPUTE = os.environ.get("RECOMPUTE", "0") != "0"
# Empty selects cuda when available.
DEVICE = os.environ.get("DEVICE", "").strip()
# Batches between progress lines.
LOG_EVERY = int(os.environ.get("LOG_EVERY", "50"))

ONLINE_MODE = "sample_centered_unit_norm_online"
N_TOKENS = 512
SIX_HOURS = np.timedelta64(6, "h")
RANKINGS = ("total", "contribution", "fire_rate", "mean_act", "max_act")
FIELDS = ("geo_mean", "geo_rate")
UPSAMPLE_METHODS = ("nearest", "bilinear")


# ------------------------------------------------------------------
# Settings, metadata and period
# ------------------------------------------------------------------

def _validate_settings() -> None:
    r'''
    Check the settings before any activation is encoded.

    Raises
    ------
    ValueError
        If a count is below 1, or the ranking, field or interpolation
        is not one that ``plot_sae_feature_maps`` draws.

    Examples
    --------
    >>> _validate_settings()
    '''
    counts = {
        "N_FEATURES": N_FEATURES,
        "N_COLUMNS": N_COLUMNS,
        "SNAPSHOTS_PER_BATCH": SNAPSHOTS_PER_BATCH,
        "LOG_EVERY": LOG_EVERY,
    }
    for name, value in counts.items():
        if int(value) < 1:
            raise ValueError(f"{name} must be at least 1, got {value}.")
    choices = {
        "RANK_BY": (RANK_BY, RANKINGS),
        "FIELD": (FIELD, FIELDS),
        "UPSAMPLE_METHOD": (UPSAMPLE_METHOD, UPSAMPLE_METHODS),
    }
    for name, (value, allowed) in choices.items():
        if value not in allowed:
            raise ValueError(
                f"Unknown {name}={value!r}; choose one of "
                f"{', '.join(allowed)}."
            )


def _load_meta(cache_path: Path) -> dict:
    r'''
    Read the metadata stored beside a cache.

    Parameters
    ----------
    cache_path : Path
        ``<split>.npy`` cache; its metadata is ``<split>_meta.npz``.

    Returns
    -------
    dict
        Metadata arrays by key.

    Raises
    ------
    FileNotFoundError
        If the metadata file does not exist.

    Examples
    --------
    >>> meta = _load_meta(Path("data/sae/x/test.npy"))  # doctest: +SKIP
    '''
    path = Path(cache_path)
    meta_path = path.with_name(f"{path.stem}_meta.npz")
    if not meta_path.exists():
        raise FileNotFoundError(f"Cache metadata not found: {meta_path}")
    with np.load(meta_path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _validate_flow_meta(
        meta: dict,
        cache_path: Path,
        layer_index: int,
) -> None:
    r'''
    Require the metadata of a strict flow cache of the probed block.

    Parameters
    ----------
    meta : dict
        Metadata arrays.
    cache_path : Path
        Cache path, for the messages.
    layer_index : int
        Block the maps are meant to describe.

    Raises
    ------
    ValueError
        If the cache was not written by ``cache_flow_activations`` in
        the strict online mode, or comes from another block.

    Examples
    --------
    >>> _validate_flow_meta({}, Path("test.npy"), 7)  # doctest: +SKIP
    Traceback (most recent call last):
    ValueError: ...
    '''
    kind = str(meta["model_kind"]) if "model_kind" in meta else ""
    if kind != "flow":
        raise ValueError(
            f"{cache_path} is not a flow cache (model_kind={kind!r}); "
            "write it with MyModel.interpret.cache_flow_activations."
        )
    mode = str(meta.get("normalisation_mode", ""))
    if mode != ONLINE_MODE:
        raise ValueError(
            f"{cache_path} uses {mode!r}; the flow SAE encodes the "
            f"strict {ONLINE_MODE} space only."
        )
    if "layer_index" in meta and int(meta["layer_index"]) != layer_index:
        raise ValueError(
            f"{cache_path} holds block {int(meta['layer_index'])}, but "
            f"LAYER_INDEX={int(layer_index)}."
        )


def _validate_cache(cache: np.ndarray, meta: dict, cache_path: Path) -> None:
    r'''
    Require a cache of token maps that its metadata can place.

    Parameters
    ----------
    cache : np.ndarray
        Memory-mapped cache, ``(rows, tokens, features)``.
    meta : dict
        Its metadata.
    cache_path : Path
        Cache path, for the messages.

    Raises
    ------
    ValueError
        If the cache is not three-dimensional, or its tokens are not
        the 512 the maps and the recorded coordinates describe.

    Examples
    --------
    >>> _validate_cache(np.zeros((2, 512, 8)), meta, Path("t.npy"))
    ... # doctest: +SKIP
    '''
    if cache.ndim != 3:
        raise ValueError(
            f"{cache_path} must have shape (rows, tokens, features), got "
            f"{tuple(cache.shape)}."
        )
    n_coordinates = int(np.asarray(meta["token_lon"]).size)
    if int(cache.shape[1]) != N_TOKENS or n_coordinates != N_TOKENS:
        raise ValueError(
            f"Feature maps need {N_TOKENS} tokens; {cache_path} has "
            f"{int(cache.shape[1])} and its metadata {n_coordinates} "
            "coordinates."
        )


def _snapshot_times(meta: dict, n_rows: int) -> np.ndarray:
    r'''
    Return the timestamps of the cached snapshots, shared by all steps.

    Parameters
    ----------
    meta : dict
        Metadata of a flow cache, whose ``times`` repeat once per
        cached step.
    n_rows : int
        Rows of the cache.

    Returns
    -------
    np.ndarray
        ``datetime64[h]`` time of every snapshot, strictly increasing.

    Raises
    ------
    ValueError
        If rows, steps and snapshots disagree, or a step's block holds
        other snapshots than the first block.

    Examples
    --------
    >>> _snapshot_times(meta, 5846)[:2]  # doctest: +SKIP
    array(['2020-01-01T00', '2020-01-01T06'], dtype='datetime64[h]')
    '''
    n_blocks = int(np.asarray(meta["cached_euler_steps"]).size)
    n_snapshots = int(meta["n_dataset_snapshots"])
    if n_blocks < 1 or n_snapshots < 1:
        raise ValueError("The cache records no cached step or snapshot.")
    if int(n_rows) != n_blocks * n_snapshots:
        raise ValueError(
            f"The cache has {int(n_rows)} rows; its metadata records "
            f"{n_blocks} steps of {n_snapshots} snapshots."
        )
    times = np.asarray(meta["times"])
    if times.shape != (int(n_rows),):
        raise ValueError(
            f"The metadata holds {times.size} times for {int(n_rows)} rows."
        )
    first = times[:n_snapshots]
    for block in range(1, n_blocks):
        rows = times[block * n_snapshots:(block + 1) * n_snapshots]
        if not np.array_equal(rows, first):
            raise ValueError(
                f"Block {block} of the cache holds other snapshots than "
                "block 0."
            )
    return _decode_cache_times(first)


def _resolve_period(
        stamps: np.ndarray,
        start_time: str = "",
        end_time: str = "",
) -> tuple:
    r'''
    Select the snapshots of a half-open period.

    Parameters
    ----------
    stamps : np.ndarray
        ``datetime64[h]`` snapshot times, strictly increasing.
    start_time : str, optional, default = ""
        First time; empty takes the first snapshot.
    end_time : str, optional, default = ""
        Exclusive end; empty takes six hours after the last snapshot.

    Returns
    -------
    tuple
        First and stop index of the selected snapshots, and the
        ``datetime64[h]`` start and end of the period.

    Raises
    ------
    ValueError
        If the period is empty or reversed, or its snapshots are not
        the complete six-hour grid of the period.

    Examples
    --------
    >>> stamps = np.arange(
    ...     np.datetime64("2020-01-01T00"), np.datetime64("2020-01-02T00"),
    ...     np.timedelta64(6, "h"),
    ... )
    >>> _resolve_period(stamps)[:2]
    (0, 4)
    '''
    start = (
        np.datetime64(start_time, "h") if start_time
        else np.datetime64(stamps[0], "h")
    )
    end = (
        np.datetime64(end_time, "h") if end_time
        else np.datetime64(stamps[-1], "h") + SIX_HOURS
    )
    if end <= start:
        raise ValueError(
            f"END_TIME must follow START_TIME, got [{start}, {end})."
        )
    first, stop = _period_bounds(stamps, str(start), str(end))
    fm._require_complete_time_grid(stamps[first:stop], str(start), str(end))
    return first, stop, start, end


def _matches_deterministic_period(
        start: np.datetime64,
        end: np.datetime64,
) -> bool:
    r'''
    Tell whether a period is that of the deterministic online maps.

    Parameters
    ----------
    start : np.datetime64
        First time of the period.
    end : np.datetime64
        Exclusive end.

    Returns
    -------
    bool
        True for ``[fm.ONLINE_START_TIME, fm.ONLINE_END_TIME)``.

    Examples
    --------
    >>> _matches_deterministic_period(
    ...     np.datetime64("2020-01-01T00", "h"),
    ...     np.datetime64("2021-01-01T00", "h"),
    ... )
    True
    '''
    return bool(
        np.datetime64(start, "h")
        == np.datetime64(fm.ONLINE_START_TIME, "h")
        and np.datetime64(end, "h")
        == np.datetime64(fm.ONLINE_END_TIME, "h")
    )


def _starts_year(value: np.datetime64) -> bool:
    r'''
    Tell whether a time is 1 January, 00 UTC.

    Parameters
    ----------
    value : np.datetime64
        Time to test.

    Returns
    -------
    bool
        True at the start of a year.

    Examples
    --------
    >>> _starts_year(np.datetime64("2021-01-01T00", "h"))
    True
    '''
    return bool(value == value.astype("datetime64[Y]"))


def _period_labels(start: np.datetime64, end: np.datetime64) -> tuple:
    r'''
    Name a half-open period for file names and titles.

    A period of whole years is named by its years; any other by its
    first and last six-hourly time.

    Parameters
    ----------
    start : np.datetime64
        First time of the period.
    end : np.datetime64
        Exclusive end.

    Returns
    -------
    tuple
        File-name label and title label.

    Examples
    --------
    >>> _period_labels(
    ...     np.datetime64("2020-01-01T00", "h"),
    ...     np.datetime64("2022-01-01T00", "h"),
    ... )
    ('2020-2021', '2020–2021')
    '''
    last = end - SIX_HOURS
    if _starts_year(start) and _starts_year(end):
        first_year = str(start.astype("datetime64[Y]"))
        last_year = str(last.astype("datetime64[Y]"))
        if first_year == last_year:
            return first_year, first_year
        return f"{first_year}-{last_year}", f"{first_year}–{last_year}"
    compact = [str(value).replace("-", "") for value in (start, last)]
    return "-".join(compact), f"{start} to {last}"


def _select_steps(meta: dict, spec: str = "") -> list:
    r'''
    Return the cached Euler steps to draw.

    Parameters
    ----------
    meta : dict
        Metadata with ``cached_euler_steps`` (from 0) and
        ``cached_pseudo_times``.
    spec : str, optional, default = ""
        Comma-separated steps counted from 1; empty selects every
        cached step.

    Returns
    -------
    list
        ``(block, step, pseudo_time)`` per selected step, in the order
        requested, without repeats.

    Raises
    ------
    ValueError
        If ``spec`` is not a list of integers, selects nothing, or
        names a step that is not cached.

    Examples
    --------
    >>> meta = {
    ...     "cached_euler_steps": np.array([0, 24]),
    ...     "cached_pseudo_times": np.array([0.0, 0.96]),
    ... }
    >>> _select_steps(meta, "25")
    [(1, 25, 0.96)]
    '''
    cached = [int(step) + 1 for step in np.asarray(
        meta["cached_euler_steps"]
    )]
    times = np.asarray(meta["cached_pseudo_times"], dtype=np.float64)
    if spec:
        try:
            requested = [
                int(item) for item in spec.split(",") if item.strip()
            ]
        except ValueError as error:
            raise ValueError(
                f"EULER_STEPS must list integers, got {spec!r}."
            ) from error
        if not requested:
            raise ValueError(f"EULER_STEPS={spec!r} selects no step.")
    else:
        requested = cached
    missing = [step for step in requested if step not in cached]
    if missing:
        raise ValueError(
            f"Euler steps {missing} are not cached; the cache holds "
            f"steps {cached}."
        )
    selected = []
    for step in dict.fromkeys(requested):
        block = cached.index(step)
        selected.append((block, step, float(times[block])))
    return selected


def _model_label(meta: dict, label: str = "") -> str:
    r'''
    Name the probed model in the figure titles.

    Parameters
    ----------
    meta : dict
        Metadata with the cached ``ckpt_path``.
    label : str, optional, default = ""
        Explicit name; empty takes the checkpoint's directory.

    Returns
    -------
    str
        Model name.

    Examples
    --------
    >>> _model_label({"ckpt_path": "data/models/flow_train_003/best.ckpt"})
    'flow_train_003'
    '''
    if label:
        return label
    name = Path(str(meta.get("ckpt_path", ""))).parent.name
    return name or "flow model"


def _figure_title(
        model: str,
        step: int,
        pseudo_time: float,
        split: str,
        period: str,
) -> str:
    r'''
    Return the title of one step's figure.

    Parameters
    ----------
    model : str
        Model name.
    step : int
        Euler step, from 1.
    pseudo_time : float
        Flow time of the step's network call.
    split : str
        Data split.
    period : str
        Title label of the period.

    Returns
    -------
    str
        Figure title.

    Examples
    --------
    >>> _figure_title("flow_train_003", 25, 0.96, "test", "2020")
    'flow_train_003, Euler step 25 (t = 0.96), test 2020'
    '''
    return (
        f"{model}, Euler step {int(step)} (t = {float(pseudo_time):.2f}), "
        f"{split} {period}"
    )


def _output_path(period: str, split: str, step: int) -> Path:
    r'''
    Return the figure path of one step.

    Parameters
    ----------
    period : str
        File-name label of the period.
    split : str
        Data split.
    step : int
        Euler step, from 1.

    Returns
    -------
    Path
        ``OUTPUT_DIR/<OUTPUT_PREFIX>_<dict>_<split><period>_step<n>.png``.

    Examples
    --------
    >>> _output_path("2020", "test", 25).name  # doctest: +SKIP
    'sae_feature_maps_flow003_m8192_k128_test2020_step25.png'
    '''
    tag = DICT_NAME.removeprefix("dict_")
    return OUTPUT_DIR / (
        f"{OUTPUT_PREFIX}_{tag}_{split}{period}_step{int(step):02d}.png"
    )


def _atlas_path(period: str, split: str, step: int) -> Path:
    r'''
    Return the atlas path of one step, under the output directory.

    Parameters
    ----------
    period : str
        File-name label of the period.
    split : str
        Data split.
    step : int
        Euler step, from 1.

    Returns
    -------
    Path
        ``OUTPUT_DIR/<cache>/<dict>/atlas_<checkpoint>_<split><period>_step<n>/atlas.npz``.

    Examples
    --------
    >>> _atlas_path("2020", "test", 1).parent.name  # doctest: +SKIP
    'atlas_sae_best_test2020_step01'
    '''
    name = f"atlas_{SAE_PATH.stem}_{split}{period}_step{int(step):02d}"
    root = dictionary_output_dir(SAE_PATH, OUTPUT_DIR)
    if EVAL_CACHE.parent.resolve() != SAE_PATH.parent.parent.resolve():
        root = root / EVAL_CACHE.parent.name
    return root / name / "atlas.npz"


# ------------------------------------------------------------------
# Atlas
# ------------------------------------------------------------------

def _load_checked_sae(
        sae_path: Path,
        meta: dict,
        cache: np.ndarray,
        cache_path: Path,
        device: torch.device,
) -> torch.nn.Module:
    r'''
    Load the SAE and require it to encode the cache's space.

    Parameters
    ----------
    sae_path : Path
        SAE checkpoint.
    meta : dict
        Metadata of the cache.
    cache : np.ndarray
        The cache, for its width.
    cache_path : Path
        Cache path, for the messages.
    device : torch.device
        Device of the encoder.

    Returns
    -------
    torch.nn.Module
        The SAE in eval mode on ``device``.

    Raises
    ------
    ValueError
        If its normalisation mode or input width differs from the
        cache's.

    Examples
    --------
    >>> sae = _load_checked_sae(path, meta, cache, cache_path, device)
    ... # doctest: +SKIP
    '''
    sae = _load_sae(str(sae_path), device).eval()
    meta_path = cache_path.with_name(f"{cache_path.stem}_meta.npz")
    _validate_sae_cache_mode(sae, str(meta["normalisation_mode"]), meta_path)
    if int(sae.n_input) != int(cache.shape[-1]):
        raise ValueError(
            f"The SAE reads {int(sae.n_input)} features; {cache_path} "
            f"holds {int(cache.shape[-1])}."
        )
    return sae


def _encode_rows(
        sae: torch.nn.Module,
        cache: np.ndarray,
        first: int,
        stop: int,
        device: torch.device,
        snapshots_per_batch: int = 16,
        log_every: int = 50,
) -> tuple:
    r'''
    Encode consecutive cache rows and reduce their latents.

    Parameters
    ----------
    sae : torch.nn.Module
        Strict online SAE, which normalises raw rows itself.
    cache : np.ndarray
        Cache, ``(rows, tokens, features)``.
    first : int
        First row.
    stop : int
        Row after the last.
    device : torch.device
        Device of the encoder.
    snapshots_per_batch : int, optional, default = 16
        Rows encoded together.
    log_every : int, optional, default = 50
        Batches between progress lines.

    Returns
    -------
    tuple
        The running sums of ``plot_sae_feature_maps`` and the number of
        snapshots encoded.

    Examples
    --------
    >>> totals, n_seen = _encode_rows(sae, cache, 0, 16, device)
    ... # doctest: +SKIP
    '''
    totals = fm._new_online_totals(int(sae.n_dict), int(cache.shape[1]))
    n_seen = 0
    starts = range(int(first), int(stop), int(snapshots_per_batch))
    with torch.inference_mode():
        for number, row in enumerate(starts, start=1):
            last = min(row + int(snapshots_per_batch), int(stop))
            chunk = np.array(cache[row:last], dtype=np.float32)
            values = torch.from_numpy(chunk).to(device)
            n_batch, n_tokens, width = map(int, values.shape)
            codes, _ = sae.encode(values.reshape(-1, width))
            n_seen += fm._update_online_totals(
                totals, codes.reshape(n_batch, n_tokens, -1),
            )
            if number % int(log_every) == 0:
                print(
                    f"  encoded {n_seen:,} / {int(stop) - int(first):,} "
                    "snapshots"
                )
    return totals, n_seen


def compute_step_atlas(
        sae: torch.nn.Module,
        cache: np.ndarray,
        meta: dict,
        block: int,
        first: int,
        stop: int,
        device: torch.device,
        sae_path: Path,
        snapshots_per_batch: int = 16,
        log_every: int = 50,
) -> dict:
    r'''
    Reduce one cached step to the atlas of ``plot_sae_feature_maps``.

    Parameters
    ----------
    sae : torch.nn.Module
        Strict online SAE.
    cache : np.ndarray
        Flow cache with the cached steps stacked in blocks.
    meta : dict
        Its metadata.
    block : int
        Block of the step.
    first : int
        First snapshot of the period, within the block.
    stop : int
        Snapshot after the last.
    device : torch.device
        Device of the encoder.
    sae_path : Path
        SAE checkpoint, recorded in the atlas.
    snapshots_per_batch : int, optional, default = 16
        Rows encoded together.
    log_every : int, optional, default = 50
        Batches between progress lines.

    Returns
    -------
    dict
        ``fire_rate``, ``mean_act``, ``max_act``, ``geo_mean``,
        ``geo_rate``, the token coordinates, ``n_dict``,
        ``n_snapshots`` and ``sae_path``.

    Examples
    --------
    >>> atlas = compute_step_atlas(
    ...     sae, cache, meta, 1, 0, 1464, device, sae_path,
    ... )  # doctest: +SKIP
    '''
    offset = int(block) * int(meta["n_dataset_snapshots"])
    totals, n_seen = _encode_rows(
        sae, cache, offset + int(first), offset + int(stop), device,
        snapshots_per_batch, log_every,
    )
    return fm._finalize_online_atlas(
        totals,
        n_snapshots=n_seen,
        token_lon=np.asarray(meta["token_lon"]),
        token_lat=np.asarray(meta["token_lat"]),
        sae_path=sae_path,
    )


def _provenance(
        sae_path: Path,
        cache_path: Path,
        step: int,
        start: np.datetime64,
        end: np.datetime64,
        n_snapshots: int,
) -> dict:
    r'''
    Return the atlas entries that tie it to its data and dictionary.

    Parameters
    ----------
    sae_path : Path
        SAE checkpoint.
    cache_path : Path
        Activation cache.
    step : int
        Euler step, from 1.
    start : np.datetime64
        First time of the period.
    end : np.datetime64
        Exclusive end.
    n_snapshots : int
        Snapshots of the period.

    Returns
    -------
    dict
        Arrays for the atlas; a saved atlas whose entries differ is
        rebuilt.

    Examples
    --------
    >>> _provenance(sae, cache, 25, start, end, 2923)["euler_step"]
    ... # doctest: +SKIP
    25
    '''
    sae_path = Path(sae_path)
    cache_path = Path(cache_path)
    return {
        "sae_path": np.asarray(str(sae_path.resolve())),
        "sae_mtime_ns": np.int64(sae_path.stat().st_mtime_ns),
        "cache_path": np.asarray(str(cache_path.resolve())),
        "cache_mtime_ns": np.int64(cache_path.stat().st_mtime_ns),
        "euler_step": np.int64(step),
        "period_start": np.asarray(str(start)),
        "period_end": np.asarray(str(end)),
        "n_snapshots": np.int64(n_snapshots),
    }


def _reusable_atlas(path: Path, provenance: dict) -> dict | None:
    r'''
    Return a saved atlas when it records the same provenance.

    Parameters
    ----------
    path : Path
        ``atlas.npz``.
    provenance : dict
        Entries the atlas must hold.

    Returns
    -------
    dict or None
        The atlas, or None when it is missing or differs.

    Examples
    --------
    >>> _reusable_atlas(Path("missing/atlas.npz"), {}) is None
    True
    '''
    if not Path(path).exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        atlas = {key: data[key] for key in data.files}
    for key, value in provenance.items():
        if key not in atlas or not np.array_equal(
                np.asarray(atlas[key]), np.asarray(value),
        ):
            return None
    return atlas


def save_atlas(atlas: dict, path: Path) -> Path:
    r'''
    Write an atlas, replacing any older one only once it is complete.

    Parameters
    ----------
    atlas : dict
        Atlas arrays.
    path : Path
        ``atlas.npz`` destination.

    Returns
    -------
    Path
        ``path``.

    Examples
    --------
    >>> save_atlas(atlas, Path("atlas/atlas.npz"))  # doctest: +SKIP
    PosixPath('atlas/atlas.npz')
    '''
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.stem}.partial.npz")
    np.savez(partial, **atlas)
    os.replace(partial, path)
    return path


# ------------------------------------------------------------------
# Ranking, figures and tables
# ------------------------------------------------------------------

@contextlib.contextmanager
def _patched(module: object, values: dict) -> Iterator[None]:
    r'''
    Set module attributes for the duration of a block.

    Parameters
    ----------
    module : object
        Module whose attributes are set.
    values : dict
        New values by attribute name.

    Yields
    ------
    None
        Control, with the attributes set; they are restored on exit,
        on errors as well.

    Raises
    ------
    AttributeError
        If the module lacks one of the attributes.

    Examples
    --------
    >>> with _patched(fm, {"N_FEATURES": 4}):
    ...     fm.N_FEATURES
    4
    '''
    saved = {name: getattr(module, name) for name in values}
    try:
        for name, value in values.items():
            setattr(module, name, value)
        yield
    finally:
        for name, value in saved.items():
            setattr(module, name, value)


def _map_settings() -> dict:
    r'''
    Return the ``plot_sae_feature_maps`` settings of these figures.

    Returns
    -------
    dict
        Values by attribute name of that script.

    Examples
    --------
    >>> _map_settings()["RANK_BY"]
    'total'
    '''
    return {
        "N_FEATURES": N_FEATURES,
        "N_COLUMNS": N_COLUMNS,
        "RANK_BY": RANK_BY,
        "FIELD": FIELD,
        "UPSAMPLE": UPSAMPLE,
        "UPSAMPLE_METHOD": UPSAMPLE_METHOD,
    }


def feature_ranks(atlas: dict, rank_by: str = "total") -> np.ndarray:
    r'''
    Rank every feature as ``plot_sae_feature_maps`` orders the maps.

    Parameters
    ----------
    atlas : dict
        Atlas arrays.
    rank_by : str, optional, default = "total"
        Score of that script's ``RANK_BY``.

    Returns
    -------
    np.ndarray
        Rank of each feature, 1 for the leading one.

    Examples
    --------
    >>> ranks = feature_ranks(atlas)  # doctest: +SKIP
    >>> int(ranks.min())
    1
    '''
    with _patched(fm, {"RANK_BY": rank_by}):
        _, lat, _, _ = fm._grid_axes(atlas)
        scores = fm._rank_scores(atlas, fm._area_weights(lat))
    order = np.argsort(scores)[::-1]
    ranks = np.empty(order.size, dtype=np.int64)
    ranks[order] = np.arange(1, order.size + 1)
    return ranks


def render_step(atlas_path: Path, output_path: Path, title: str) -> Path:
    r'''
    Draw one step's maps and table with ``plot_sae_feature_maps``.

    Parameters
    ----------
    atlas_path : Path
        ``atlas.npz`` of the step.
    output_path : Path
        PNG of the maps; the zonal-anomaly PNG and the CSV take its
        stem.
    title : str
        Figure title.

    Returns
    -------
    Path
        The CSV written.

    Examples
    --------
    >>> render_step(atlas, Path("maps.png"), "title")  # doctest: +SKIP
    PosixPath('maps.csv')
    '''
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output_path.with_suffix(".csv")
    values = {
        **_map_settings(),
        "MODE": "atlas",
        "ATLAS": Path(atlas_path).parent,
        "OUTPUT_PATH": output_path,
        "SUMMARY_PATH": summary_path,
        "ZONAL_OUTPUT_PATH": output_path.with_name(
            f"{output_path.stem}_zonal_anomaly{output_path.suffix}"
        ),
        "FIGURE_TITLE": title,
    }
    try:
        with _patched(fm, values):
            fm.main()
    finally:
        fm.plt.close("all")
    return summary_path


def add_other_step_ranks(summary_path: Path, other_ranks: dict) -> list:
    r'''
    Append each feature's rank at the other steps to a step's table.

    Parameters
    ----------
    summary_path : Path
        CSV of ``plot_sae_feature_maps``, with a ``feature`` column.
    other_ranks : dict
        Rank arrays by Euler step; one column ``rank_at_step_<step>``
        is added per entry.

    Returns
    -------
    list
        Features of the table, in rank order.

    Examples
    --------
    >>> add_other_step_ranks(Path("step01.csv"), {25: ranks})
    ... # doctest: +SKIP
    [7652, 3270]
    '''
    with open(summary_path, newline="") as handle:
        rows = list(csv.reader(handle))
    header, body = rows[0], rows[1:]
    column = header.index("feature")
    for step, ranks in other_ranks.items():
        header.append(f"rank_at_step_{int(step)}")
        for row in body:
            row.append(str(int(ranks[int(row[column])])))
    with open(summary_path, "w", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows([header, *body])
    return [int(row[column]) for row in body]


def _shared_leading(leading: dict) -> dict:
    r'''
    Count the leading features that two steps share.

    Parameters
    ----------
    leading : dict
        Leading features by Euler step.

    Returns
    -------
    dict
        Number of shared features by pair of steps.

    Examples
    --------
    >>> _shared_leading({1: [3, 4, 5], 25: [5, 3, 9]})
    {(1, 25): 2}
    '''
    steps = sorted(leading)
    shared = {}
    for position, first in enumerate(steps):
        for second in steps[position + 1:]:
            shared[(first, second)] = len(
                set(leading[first]) & set(leading[second])
            )
    return shared


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def _build_atlases(
        meta: dict,
        cache: np.ndarray,
        steps: list,
        period: tuple,
        split: str,
        label: str,
        device: torch.device,
) -> dict:
    r'''
    Load or compute the atlas of every selected step.

    Parameters
    ----------
    meta : dict
        Metadata of the cache.
    cache : np.ndarray
        Flow cache.
    steps : list
        ``(block, step, pseudo_time)`` per step.
    period : tuple
        First and stop snapshot, start and end time of the period.
    split : str
        Data split.
    label : str
        File-name label of the period.
    device : torch.device
        Device of the encoder.

    Returns
    -------
    dict
        ``(atlas_path, atlas, pseudo_time)`` by Euler step.

    Examples
    --------
    >>> atlases = _build_atlases(meta, cache, steps, period, "test",
    ...                          "2020", device)  # doctest: +SKIP
    '''
    first, stop, start, end = period
    sae = None
    atlases = {}
    for block, step, pseudo_time in steps:
        path = _atlas_path(label, split, step)
        provenance = _provenance(
            SAE_PATH, EVAL_CACHE, step, start, end, stop - first,
        )
        atlas = None if RECOMPUTE else _reusable_atlas(path, provenance)
        if atlas is None:
            if sae is None:
                sae = _load_checked_sae(
                    SAE_PATH, meta, cache, EVAL_CACHE, device,
                )
            print(f"Encoding Euler step {step} (t = {pseudo_time:.2f})")
            atlas = compute_step_atlas(
                sae, cache, meta, block, first, stop, device, SAE_PATH,
                SNAPSHOTS_PER_BATCH, LOG_EVERY,
            )
            atlas.update(provenance)
            atlas["k"] = np.int64(sae.k)
            atlas["pseudo_time"] = np.float64(pseudo_time)
            save_atlas(atlas, path)
            print(f"Wrote {path}")
        else:
            print(f"Reusing {path}")
        atlases[step] = (path, atlas, pseudo_time)
    return atlases


def main() -> None:
    r'''
    Draw the leading flow-SAE features of every selected Euler step.

    Raises
    ------
    FileNotFoundError
        If the SAE checkpoint or the cache is missing.
    ValueError
        If a setting, the cache or the SAE is unusable.

    Examples
    --------
    >>> main()  # doctest: +SKIP
    '''
    _validate_settings()
    for path, label in ((SAE_PATH, "SAE checkpoint"), (EVAL_CACHE, "cache")):
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing {label}: {path}")
    meta = _load_meta(EVAL_CACHE)
    _validate_flow_meta(meta, EVAL_CACHE, LAYER_INDEX)
    cache = np.load(EVAL_CACHE, mmap_mode="r")
    _validate_cache(cache, meta, EVAL_CACHE)
    stamps = _snapshot_times(meta, int(cache.shape[0]))
    period = _resolve_period(stamps, START_TIME, END_TIME)
    first, stop, start, end = period
    steps = _select_steps(meta, EULER_STEPS)
    file_label, title_label = _period_labels(start, end)
    split = str(meta["split"]) if "split" in meta else EVAL_CACHE.stem
    model = _model_label(meta, MODEL_LABEL)
    device = torch.device(
        DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Cache: {EVAL_CACHE}")
    print(f"SAE: {SAE_PATH}")
    print(
        f"Period: [{start}, {end}), {stop - first:,} snapshots per step "
        f"({stamps[first]} to {stamps[stop - 1]}); steps "
        f"{[step for _, step, _ in steps]}; device {device}"
    )
    if _matches_deterministic_period(start, end):
        print(
            "Same test period as the deterministic online maps "
            f"([{fm.ONLINE_START_TIME}, {fm.ONLINE_END_TIME}))"
        )
    else:
        print(
            "WARNING: the deterministic online maps cover "
            f"[{fm.ONLINE_START_TIME}, {fm.ONLINE_END_TIME}); these "
            "maps are not directly comparable with them."
        )

    atlases = _build_atlases(
        meta, cache, steps, period, split, file_label, device,
    )
    ranks = {
        step: feature_ranks(atlas, RANK_BY)
        for step, (_, atlas, _) in atlases.items()
    }
    leading = {}
    for step, (path, _, pseudo_time) in atlases.items():
        title = _figure_title(model, step, pseudo_time, split, title_label)
        summary = render_step(
            path, _output_path(file_label, split, step), title,
        )
        others = {other: ranks[other] for other in ranks if other != step}
        leading[step] = add_other_step_ranks(summary, others)
        print(f"Wrote {summary} with ranks at steps {sorted(others)}")
    for (first_step, second_step), count in _shared_leading(
            leading
    ).items():
        print(
            f"Steps {first_step} and {second_step} share {count} of their "
            f"leading {len(leading[first_step])} features"
        )


if __name__ == "__main__":
    main()
