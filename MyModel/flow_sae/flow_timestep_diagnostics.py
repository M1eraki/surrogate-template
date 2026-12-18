#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Step 0 of the flow SAE: how do activations change with pseudo-time?

Before a sparse autoencoder is trained on the flow model
``flow_train_003``, this diagnostic measures how much of the variance
of its block activations is explained by the pseudo-time ``t`` of the
Euler integration, and how much by the geographic token, the weather
state and the initial noise.  It decides between the SAE variants:

* S0: one TopK SAE on the per-vector normalised activations
  ``x = (h - mean(h)) / ||h - mean(h)||``, all ``t`` together;
* S1: the same with a fixed, ``t``-dependent centre ``nu_t``;
* S2: S1 plus a learned per-channel scaling ``a(e(t))``.

Sampling
    ``--n-snapshots`` (1000) snapshots are drawn without replacement
    from the ``--split`` (train) split with ``--sample-seed``
    (19921225).  Every snapshot is integrated ``--n-seeds`` (4) times
    from different initial noise, drawn from one generator seeded with
    ``--noise-seed``; position ``p`` of the sorted draw falls in half
    ``p % 2``.  ``--n-seeds 1`` integrates every snapshot once: the
    statistics along ``t`` and between snapshots remain, everything
    that needs two seeds of one snapshot (noise against weather, the
    signal/noise channel split, the S2 and small-``t`` noise rules) is
    NaN or undecided.

Collections
    A2 (always): the Euler trajectory of the forecast module, 25 steps
    at ``t = 0, 0.04, ..., 0.96`` with ``noise_variance`` 1
    (``euler_trajectory``, identical to ``_sample_residual``).  The
    block ``--layer-index`` (7) is read at every network call.
    A1 (unless ``--no-a1``): the training interpolant
    ``(1 - t) noise + t r`` with the same noise and the true normalised
    residual ``r`` of the snapshot, one extra network call per step.

Statistics, per collection and step ``k`` (``TimestepMoments``)
    ``nu_k`` (mean of ``x``); the exact variance split
    ``total = between + mean_k(token + weather + noise)``, noise and
    weather corrected for the finite ``--n-seeds``; the channel-scale
    dispersion ``D_k`` of the channel variances, of their signal part
    (token + weather) and of their noise part (spread over seeds),
    each with its split-half floor; split-half sampling of ``nu_k``;
    the raw norm and mean removed by the normalisation; the cosine
    matrices of ``nu_k`` and of ``nu_k - nu_bar``; the map of
    ``mean_k ||nu_kj - nu_bar_j||^2`` over tokens.

Along the trajectory (A2, ``TrajectoryGram``)
    The mean inner products of the same (snapshot, seed, token) vector
    at every pair of steps give the part of the total variance that is
    movement of one token along its own trajectory
    (``traj_t_share``) and the anomaly correlation of one token at two
    steps, centred by the step mean or by the step-and-token mean.  The
    vectors of a batch are kept on the device for all its steps:
    ``--batch-snapshots`` 8 holds about 1.6 GB.

Same seed across t, same t across seeds (A2)
    Mean squared distances of unit vectors, all in the same units:
    ``||x_t - x_t'||^2`` of the same (snapshot, seed, token) at two
    steps (``traj_distance``); at one step, between two seeds of the
    same snapshot and token, ``2 noise_corrected`` (``seed_distance``);
    and between two snapshots, ``2 (weather + noise)``
    (``snapshot_distance``), for scale.  The correlations of the same
    pairs, anomalies taken from the step mean, follow from the same
    statistics (``pair_correlations``): ``traj_step_corr``,
    ``1 - noise_corrected / within`` and ``token / within``.  The same
    statistics of the raw activations ``h``, before any normalisation,
    are kept under ``a2_raw_*`` (norm changes included); their
    trajectories double the device memory held per batch, to about
    3.2 GB.

A1 against A2
    For a perfect model and exact integration both collections have
    the same distribution at every ``t``; their samples differ only in
    their pairing (A1 ends at the true residual, A2 at a sample of its
    own).  Comparable are therefore the step means
    (``||nu_k^A1 - nu_k^A2||`` against its split-half floor and the
    shift ``||nu_k - nu_bar||``), the within-step variance and its
    token part; the weather/noise split is not, since the A1 seeds of a
    snapshot share one residual.  The paired anomaly correlation is
    reported but falls with ``t`` even for a perfect model.

Verdict (``verdict.json``, from A2)
    Between-``t`` share below 2 %: S0 suffices; 2-10 %: train S0 and S1
    and compare; above 10 %: S1 is required, S0 as a control.  S2 is
    indicated when the signal part of the channel-scale dispersion is
    significant (median ``D_k / floor_k`` above 3) and large (above
    0.1 at some step, i.e. relative channel scales about 10 % away
    from their mean over ``t``).  A noise share above 50 % of the
    within-step variance for ``t <= 0.2`` flags noise-dominated
    features at small ``t``.  With one seed these two rules are
    ``null``.  ``trajectory_t_share`` and the mean distances of the
    previous paragraph are reported.

Outputs, in ``--output-dir/<run>_<ema|raw>_layer<L>_<split>_n<N>_r<R>/``
    ``timestep_stats.npz`` (every statistic, keys ``a2_*`` and
    ``a1_*``), ``summary_by_t.csv``, ``summary_by_approach.csv``,
    ``verdict.json``, ``run_parameters.json`` and the figures
    ``nu_norm_by_t.png``, ``variance_decomposition.png``,
    ``nu_cosine_matrix.png``, ``channel_scale_dispersion.png``,
    ``raw_norm_by_t.png``, ``t_signal_map.png``,
    ``trajectory_t_variation.png``, ``seed_vs_t_difference.png`` and
    (with A1) ``a1_vs_a2.png``.
    ``--replot-dir`` redraws the figures from the npz without the
    model; runs of an older version must be rerun.

Examples
--------
The default run, EMA weights of ``flow_train_003``, block 7::

    python -m MyModel.flow_sae.flow_timestep_diagnostics

A quick smoke test on a few snapshots, trajectories only::

    python -m MyModel.flow_sae.flow_timestep_diagnostics \
        --n-snapshots 16 --no-a1

One trajectory per snapshot, along-t statistics only::

    python -m MyModel.flow_sae.flow_timestep_diagnostics \
        --n-snapshots 100 --n-seeds 1

Redraw the figures of a finished run::

    python -m MyModel.flow_sae.flow_timestep_diagnostics \
        --replot-dir data/flow_sae/sae_flow_timestep_diagnostics/<run>
'''

# System modules
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

if __name__ == "__main__" and not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from MyModel.flow_sae import REPO_ROOT, RESULTS_DIR

# External modules
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Internal modules
from MyModel.interpret.activation_data import token_coordinates
from MyModel.interpret.flow_trajectory import (
    TimestepMoments,
    TrajectoryGram,
    euler_time_grid,
    euler_trajectory,
    flow_condition_and_residual,
    interpolant_state,
    trajectory_statistics,
)
from MyModel.interpret.hooks import ActivationRecorder


DEFAULT_TRAINING_RUN_DIR = REPO_ROOT / "data" / "models" / "flow_train_003"
DEFAULT_OUTPUT_DIR = RESULTS_DIR / "sae_flow_timestep_diagnostics"
STATS_FILE = "timestep_stats.npz"
# Raised whenever the statistics in the npz change meaning or keys.
STATS_VERSION = 4
# Statistics of the raw (unnormalised) A2 activations.
RAW = "a2_raw"
APPROACHES = ("a2", "a1")
APPROACH_LABELS = {"a2": "A2 Euler trajectory", "a1": "A1 interpolant"}
APPROACH_COLORS = {"a2": "#2a78d6", "a1": "#eb6834"}
# Parts of the decomposition, as stacked in the figures; weather and
# noise are drawn as one part when a run has a single seed.
PART_LABELS = {
    "between": "between t",
    "token": "token",
    "weather": "weather",
    "noise": "noise",
    "weather_noise": "weather + noise",
}
PART_COLORS = {
    "between": "#7b5ea7",
    "token": "#2a78d6",
    "weather": "#3ba272",
    "noise": "#eb6834",
    "weather_noise": "#6c8f3d",
}
# Per-step statistic stacked for each part (A2), bottom to top.
PART_STEP_KEYS = {
    "token": "token",
    "weather": "weather_corrected",
    "noise": "noise_corrected",
    "weather_noise": "weather_noise",
    "between": "shift_sq",
}
# Channel-scale dispersions: of all variance, of its signal part
# (token + weather) and of its noise part.
DISPERSION_LABELS = {
    "channel": "all variance",
    "signal": "signal (token + weather)",
    "noise": "noise (spread over seeds)",
}
DISPERSION_COLORS = {
    "channel": "#52514e",
    "signal": "#3ba272",
    "noise": "#eb6834",
}
# Columns comparing A1 with A2, one value per step.
COMPARISON_COLUMNS = (
    "pair_cosine", "pair_anomaly_corr",
    "a1_a2_nu_distance", "a1_a2_nu_floor",
)
# Between-t share of the total variance: below the first value S0 is
# enough, up to the second S0 and S1 are compared, above it S1 is
# required.
S1_THRESHOLDS = (0.02, 0.10)
# S2 needs a significant (median D_k / floor_k) and large (max D_k)
# dispersion of the signal channel scales.
S2_RATIO_THRESHOLD = 3.0
S2_MIN_DISPERSION = 0.1
# Pseudo-times counted as "small t" and the noise share flagged there.
SMALL_T_MAX = 0.2
NOISE_SHARE_FLAG = 0.5
N_TOKEN_LON = 32
N_TOKEN_LAT = 16
INK = "#52514e"
BASE_FONT_SIZE = 15
PLOT_DPI = 200
# seed_vs_t_difference.png: a 2 x 4 figure read at full page width,
# with its own, larger fonts and lines.
PAIR_FIGSIZE = (32.0, 15.0)
PAIR_RC = {
    "font.size": 22,
    "axes.titlesize": 23,
    "axes.labelsize": 22,
    "xtick.labelsize": 19,
    "ytick.labelsize": 19,
    "legend.fontsize": 22,
    "figure.titlesize": 28,
    "lines.linewidth": 4.0,
    "lines.markersize": 9,
}
# Curves of seed_vs_t_difference.png in Okabe-Ito colours (Wong, Nat.
# Methods 8, 441, 2011), distinguishable with colour-vision
# deficiencies; markers and dashes set them apart in grey scale too.
PAIR_STYLES = {
    "first": {"color": "#D55E00", "linestyle": "-", "marker": "o"},
    "last": {"color": "#0072B2", "linestyle": "-", "marker": "s"},
    "seed": {"color": "#009E73", "linestyle": "-", "marker": "^"},
    "snapshot": {"color": "#000000", "linestyle": "--", "marker": None},
}

plt.rcParams.update({
    "font.size": BASE_FONT_SIZE,
    "axes.labelsize": BASE_FONT_SIZE,
    "axes.titlesize": BASE_FONT_SIZE + 1,
    "xtick.labelsize": BASE_FONT_SIZE - 2,
    "ytick.labelsize": BASE_FONT_SIZE - 2,
    "legend.fontsize": BASE_FONT_SIZE - 2,
})


# ------------------------------------------------------------------
# Command line
# ------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    r'''
    Build the command-line parser.

    Returns
    -------
    argparse.ArgumentParser
        Parser whose defaults reproduce the planned step-0 run.
    '''
    parser = argparse.ArgumentParser(
        description=(
            "Per-timestep activation statistics of the flow model, to "
            "choose between the SAE variants S0, S1 and S2."
        )
    )
    model = parser.add_argument_group("model")
    model.add_argument(
        "--training-run-dir", type=Path, default=DEFAULT_TRAINING_RUN_DIR,
        help="Training run with hydra/config.yaml and the checkpoint.",
    )
    model.add_argument(
        "--ckpt-name", default="best.ckpt",
        help="Checkpoint file inside the training run.",
    )
    model.add_argument(
        "--no-ema", dest="load_ema", action="store_false",
        help="Use the raw weights instead of the EMA weights.",
    )
    model.add_argument("--layer-index", type=int, default=7)
    model.add_argument("--integration-steps", type=int, default=25)
    model.add_argument("--noise-variance", type=float, default=1.0)
    model.add_argument(
        "--device", default=None,
        help="Torch device; cuda when available by default.",
    )

    sampling = parser.add_argument_group("sampling")
    sampling.add_argument(
        "--split", choices=("train", "val"), default="train",
    )
    sampling.add_argument("--n-snapshots", type=int, default=1000)
    sampling.add_argument(
        "--n-seeds", type=int, default=4,
        help="Noise draws per snapshot; 1 skips the noise statistics.",
    )
    sampling.add_argument("--sample-seed", type=int, default=19921225)
    sampling.add_argument("--noise-seed", type=int, default=1)
    sampling.add_argument(
        "--batch-snapshots", type=int, default=8,
        help="Snapshots per batch; the batch holds n_seeds times more.",
    )
    sampling.add_argument("--num-workers", type=int, default=4)
    sampling.add_argument(
        "--no-a1", dest="with_a1", action="store_false",
        help="Skip the paired training-interpolant collection A1.",
    )

    output = parser.add_argument_group("output")
    output.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
    )
    output.add_argument(
        "--replot-dir", type=Path, default=None,
        help="Redraw the figures of a finished run, no model needed.",
    )
    output.add_argument("--log-every", type=int, default=10)
    return parser


def run_name(args: argparse.Namespace) -> str:
    r'''
    Return the output directory name of a run.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Returns
    -------
    str
        ``<run>_<ema|raw>_layer<L>_<split>_n<N>_r<R>``.

    Examples
    --------
    >>> run_name(build_parser().parse_args([]))
    'flow_train_003_ema_layer7_train_n1000_r4'
    '''
    weights = "ema" if args.load_ema else "raw"
    return (
        f"{Path(args.training_run_dir).name}_{weights}_"
        f"layer{args.layer_index}_{args.split}_"
        f"n{args.n_snapshots}_r{args.n_seeds}"
    )


# ------------------------------------------------------------------
# Model, data and sampling
# ------------------------------------------------------------------

def select_snapshots(
        n_available: int,
        n_snapshots: int,
        seed: int,
) -> np.ndarray:
    r'''
    Draw distinct dataset indices, sorted for sequential reads.

    Parameters
    ----------
    n_available : int
        Size of the dataset.
    n_snapshots : int
        Number of snapshots to draw.
    seed : int
        Seed of the draw.

    Returns
    -------
    np.ndarray
        Sorted int64 indices.

    Raises
    ------
    ValueError
        If ``n_snapshots`` is not in ``[1, n_available]``.

    Examples
    --------
    >>> select_snapshots(10, 3, seed=0).shape
    (3,)
    '''
    if not 1 <= int(n_snapshots) <= int(n_available):
        raise ValueError(
            f"n_snapshots must lie in [1, {n_available}], got "
            f"{n_snapshots}."
        )
    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(int(n_available), size=int(n_snapshots),
                        replace=False)
    return np.sort(chosen).astype(np.int64)


def load_flow_module(args: argparse.Namespace) -> tuple:
    r'''
    Load the flow forecast module and the dataset split.

    The configuration is resolved from the training run exactly as the
    SAE activation cache resolves it, and the checkpoint is loaded with
    the cache's ``_load_module``, so the weights (EMA or raw) are those
    a flow SAE cache would use.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.

    Returns
    -------
    tuple
        Frozen module in eval mode, dataset of the split and the
        resolved configuration.

    Raises
    ------
    FileNotFoundError
        If the training run or its checkpoint does not exist.
    '''
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    from MyModel.forecast_config import resolve_forecast_config
    from MyModel.interpret.cache_activations import _load_module

    run_dir = Path(args.training_run_dir)
    ckpt_path = run_dir / args.ckpt_name
    if not run_dir.exists():
        raise FileNotFoundError(f"Training run not found: {run_dir}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    cfg = OmegaConf.create({
        "training_run_dir": str(run_dir),
        "ckpt_path": str(ckpt_path),
        "load_ema": bool(args.load_ema),
        "batch_size": int(args.batch_snapshots),
        "num_workers": int(args.num_workers),
        "forecast_module": {
            "integration_steps": int(args.integration_steps),
            "noise_variance": float(args.noise_variance),
        },
    })
    cfg = resolve_forecast_config(cfg)
    module = _load_module(cfg)
    data_module = instantiate(cfg.data)
    data_module.setup("fit")
    dataset = (
        data_module._train_dataset
        if args.split == "train"
        else data_module._val_dataset
    )
    return module, dataset, cfg


def _make_step_observer(
        network: torch.nn.Module,
        recorder: ActivationRecorder,
        moments: dict,
        grams: dict,
        tensors: dict,
        halves: torch.Tensor,
        pair_sum: np.ndarray,
        calls: list,
) -> object:
    r'''
    Return the Euler callback that accumulates one batch.

    The A2 activations are those recorded by the trajectory's own
    network call, accumulated normalised (``a2``) and raw (``a2_raw``);
    with A1 the callback then runs the paired interpolant call at the
    same pseudo-time.

    Parameters
    ----------
    network : torch.nn.Module
        Velocity network.
    recorder : ActivationRecorder
        Recorder on the probed block, already entered.
    moments : dict
        ``TimestepMoments`` per collection name (``a2``, ``a2_raw`` and
        optionally ``a1``).
    grams : dict
        ``TrajectoryGram`` of ``a2`` and ``a2_raw``.
    tensors : dict
        ``cond_norm``, ``residual_norm`` and ``noise`` of the batch.
    halves : torch.Tensor
        Half of every snapshot of the batch.
    pair_sum : np.ndarray
        Per-step sums of the A1-A2 inner products, updated in place.
    calls : list
        Receives the step index of every call.

    Returns
    -------
    callable
        ``step_callback`` for :func:`euler_trajectory`.
    '''

    def _on_step(
            step: int,
            pseudo_time: torch.Tensor,
            state: torch.Tensor,
    ) -> None:
        calls.append(step)
        hidden = recorder.activations
        x_a2 = moments["a2"].update(step, hidden, halves)
        grams["a2"].update(step, x_a2)
        grams[RAW].update(step, moments[RAW].update(step, hidden, halves))
        if "a1" not in moments:
            return
        recorder.clear()
        interpolant = interpolant_state(
            tensors["noise"], tensors["residual_norm"], pseudo_time,
        )
        network(
            torch.cat((interpolant, tensors["cond_norm"]), dim=1),
            pseudo_time=pseudo_time,
        )
        x_a1 = moments["a1"].update(step, recorder.activations, halves)
        pair_sum[step] += float((x_a1 * x_a2).sum(dim=-1).double().sum())

    return _on_step


def compare_a1_a2(
        a1: dict,
        a2: dict,
        pair_mean: np.ndarray,
) -> dict:
    r'''
    Compare the step statistics of the two collections.

    Parameters
    ----------
    a1, a2 : dict
        ``TimestepMoments.summary`` of A1 and A2 (same snapshots,
        seeds and halves).
    pair_mean : np.ndarray
        Per-step mean inner product of paired A1/A2 vectors.

    Returns
    -------
    dict
        ``pair_cosine`` (``pair_mean``); ``pair_anomaly_corr``, the
        correlation of the paired anomalies ``x - nu_k``;
        ``a1_a2_nu_distance``, ``||nu_k^A1 - nu_k^A2||``; and
        ``a1_a2_nu_floor``, its split-half sampling floor (half the
        distance between the two halves' differences).

    Examples
    --------
    >>> compare_a1_a2(a1, a2, pair_mean)["a1_a2_nu_distance"]
    ... # doctest: +SKIP
    '''
    half_difference = a1["half_nu"] - a2["half_nu"]
    covariance = pair_mean - (a1["nu"] * a2["nu"]).sum(axis=1)
    return {
        "pair_cosine": pair_mean,
        "pair_anomaly_corr": covariance / np.sqrt(
            np.maximum(a1["within"] * a2["within"], 1e-30)
        ),
        "a1_a2_nu_distance": np.linalg.norm(a1["nu"] - a2["nu"], axis=1),
        "a1_a2_nu_floor": 0.5 * np.linalg.norm(
            half_difference[:, 0] - half_difference[:, 1], axis=1,
        ),
    }


def run_diagnostics(
        module: torch.nn.Module,
        dataset: object,
        indices: np.ndarray,
        layer_index: int = 7,
        n_seeds: int = 4,
        batch_snapshots: int = 8,
        noise_seed: int = 1,
        with_a1: bool = True,
        num_workers: int = 0,
        log_every: int = 10,
) -> dict:
    r'''
    Integrate every snapshot and accumulate the per-step statistics.

    Parameters
    ----------
    module : torch.nn.Module
        Flow forecast module (``network``, ``state_key``,
        ``integration_steps``, ``noise_std`` and the normalisation
        used by :func:`flow_condition_and_residual`), on its device.
    dataset : torch.utils.data.Dataset
        Samples with two time steps under ``module.state_key`` and,
        optionally, ``time``.
    indices : np.ndarray
        Dataset indices of the snapshots, in processing order.
    layer_index : int, optional, default = 7
        Probed block.
    n_seeds : int, optional, default = 4
        Noise draws per snapshot.
    batch_snapshots : int, optional, default = 8
        Snapshots per batch.
    noise_seed : int, optional, default = 1
        Seed of the noise generator.
    with_a1 : bool, optional, default = True
        Also run the paired training interpolant.
    num_workers : int, optional, default = 0
        Data loader workers.
    log_every : int, optional, default = 10
        Batches between progress lines.

    Returns
    -------
    dict
        ``t_grid``, ``n_seeds``, ``sample_indices``, ``sample_halves``,
        ``sample_times``; every ``TimestepMoments.summary`` entry
        prefixed ``a2_`` (and ``a1_``), and for the raw A2 activations
        ``a2_raw_``; the ``trajectory_statistics`` of A2
        (``a2_traj_*``, ``a2_raw_traj_*``); with A1 the entries of
        :func:`compare_a1_a2`.

    Raises
    ------
    RuntimeError
        If a trajectory does not call the network once per step.
    '''
    from torch.utils.data import DataLoader, Subset

    network = module.network
    device = next(network.parameters()).device
    n_steps = int(module.integration_steps)
    indices = np.asarray(indices, dtype=np.int64)
    halves = np.arange(indices.size, dtype=np.int64) % 2
    names = APPROACHES if with_a1 else APPROACHES[:1]
    moments = {name: TimestepMoments(n_steps, n_seeds) for name in names}
    moments[RAW] = TimestepMoments(n_steps, n_seeds, normalise=False)
    grams = {name: TrajectoryGram(n_steps) for name in ("a2", RAW)}
    pair_sum = np.zeros(n_steps, dtype=np.float64)
    sample_times = np.full(indices.size, np.nan, dtype=np.float64)
    loader = DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=int(batch_snapshots),
        shuffle=False,
        num_workers=int(num_workers),
    )
    recorder = ActivationRecorder(network, layer_index=layer_index)
    generator = torch.Generator().manual_seed(int(noise_seed))
    cursor = 0
    start = time.time()
    with torch.inference_mode(), recorder:
        for number, batch in enumerate(loader, start=1):
            truth = batch[module.state_key].to(
                device=device, dtype=torch.float32,
            )
            cond_norm, residual_norm = flow_condition_and_residual(
                module, truth,
            )
            size = int(cond_norm.shape[0])
            cond_norm = cond_norm.repeat_interleave(n_seeds, dim=0)
            noise = torch.randn(
                cond_norm.shape, generator=generator,
            ).to(cond_norm) * module.noise_std
            tensors = {
                "cond_norm": cond_norm,
                "residual_norm": residual_norm.repeat_interleave(
                    n_seeds, dim=0,
                ),
                "noise": noise,
            }
            calls = []
            observer = _make_step_observer(
                network, recorder, moments, grams, tensors,
                torch.as_tensor(halves[cursor:cursor + size]),
                pair_sum, calls,
            )
            euler_trajectory(
                network, cond_norm, noise, n_steps, step_callback=observer,
            )
            if calls != list(range(n_steps)):
                raise RuntimeError(
                    f"Expected one network call per step 0..{n_steps - 1}"
                    f", got steps {calls}."
                )
            if "time" in batch:
                sample_times[cursor:cursor + size] = (
                    batch["time"][:, -2].double().cpu().numpy()
                )
            cursor += size
            if number % int(log_every) == 0:
                print(
                    f"{cursor} / {indices.size} snapshots, "
                    f"{time.time() - start:.0f} s"
                )

    summaries = {name: acc.summary() for name, acc in moments.items()}
    for name, gram in grams.items():
        summaries[name].update(
            trajectory_statistics(gram.summary(), summaries[name])
        )
    stats = {
        "t_grid": euler_time_grid(n_steps).double().numpy(),
        "n_seeds": np.int64(n_seeds),
        "sample_indices": indices,
        "sample_halves": halves,
        "sample_times": sample_times,
    }
    for name, summary in summaries.items():
        for key, value in summary.items():
            stats[f"{name}_{key}"] = np.asarray(value)
    if with_a1:
        n_vectors = (
            stats["a2_n_snapshots"] * n_seeds * moments["a2"].n_tokens
        )
        stats.update(compare_a1_a2(
            summaries["a1"], summaries["a2"], pair_sum / n_vectors,
        ))
    return stats


# ------------------------------------------------------------------
# Summaries
# ------------------------------------------------------------------

def _approaches(stats: dict) -> list:
    r'''Collections present in ``stats``, A2 first.'''
    return [name for name in APPROACHES if f"{name}_nu" in stats]


def _finite_median(values: np.ndarray) -> float:
    r'''Median of the finite values, NaN when there is none.'''
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else float("nan")


def _seed_count(stats: dict) -> int:
    r'''Noise draws per snapshot of a run (2 when not recorded).'''
    return int(stats.get("n_seeds", 2))


def _variance_parts(stats: dict) -> list:
    r'''Decomposition parts drawable for the run's number of seeds.'''
    if _seed_count(stats) > 1:
        return ["between", "token", "weather", "noise"]
    return ["between", "token", "weather_noise"]


def _mean_off_diagonal(matrix: np.ndarray) -> float:
    r'''
    Mean of a (step, step) matrix over pairs of different steps.

    Parameters
    ----------
    matrix : np.ndarray
        ``(K, K)`` distances or correlations.

    Returns
    -------
    float
        Mean over the ``K (K - 1)`` off-diagonal entries; 0 for one
        step.

    Examples
    --------
    >>> _mean_off_diagonal(np.array([[1.0, 0.5], [0.5, 1.0]]))
    0.5
    '''
    n_steps = matrix.shape[0]
    off_diagonal = matrix.sum() - np.trace(matrix)
    return float(off_diagonal / max(n_steps * (n_steps - 1), 1))


def pair_correlations(stats: dict, prefix: str) -> dict:
    r'''
    Correlations of the vector pairs of ``seed_vs_t_difference.png``.

    Anomalies are taken from the step mean ``nu_t`` (per channel), so
    each value is the Pearson correlation of the two vectors of a
    pair, pooled over pairs and channels.  For a pair at one step with
    squared distance ``d`` it is ``1 - d / (2 within_t)``: the distance
    relative to the step's variance.

    Parameters
    ----------
    stats : dict
        Statistics of the run.
    prefix : str
        ``a2`` (normalised ``x``), ``a2_raw`` (raw ``h``) or ``a1``.

    Returns
    -------
    dict
        ``traj`` ``(K, K)``, the same (snapshot, seed, token) at two
        steps (``traj_step_corr``, None when not collected); ``seed``
        ``(K,)``, two seeds of one snapshot and token,
        ``1 - noise_corrected / within`` (NaN with one seed);
        ``snapshot`` ``(K,)``, two snapshots at one token,
        ``token / within``.

    Examples
    --------
    >>> pair_correlations(stats, "a2")["seed"]  # doctest: +SKIP
    array([0.76, ...])
    '''
    within = stats[f"{prefix}_within"]
    with np.errstate(divide="ignore", invalid="ignore"):
        seed = 1.0 - stats[f"{prefix}_noise_corrected"] / within
        snapshot = stats[f"{prefix}_token"] / within
    return {
        "traj": stats.get(f"{prefix}_traj_step_corr"),
        "seed": seed,
        "snapshot": snapshot,
    }


def assess(stats: dict) -> dict:
    r'''
    Apply the agreed decision rules to the A2 statistics.

    Parameters
    ----------
    stats : dict
        Output of :func:`run_diagnostics` or the saved npz.

    Returns
    -------
    dict
        Between-t share and the S1 decision; the median ratio
        ``D_k / floor_k`` and the largest ``D_k`` of the signal channel
        scales and whether S2 is indicated; the median ratio of all
        variance for reference; the mean noise share of the within-step
        variance for ``t <= SMALL_T_MAX`` and whether it is flagged
        (both rules ``None`` with one seed); the along-trajectory
        share; the mean squared distances and the correlations
        (:func:`pair_correlations`) of one vector between two steps
        (same seed), between two seeds and between two snapshots (same
        step), of ``x`` and, prefixed ``raw_``, of the raw activations;
        the number of seeds and the thresholds used.

    Examples
    --------
    >>> assess(stats)["s1_decision"]  # doctest: +SKIP
    'train S0 and S1 and compare'
    '''
    share = float(stats["a2_between_share"])
    low, high = S1_THRESHOLDS
    if share < low:
        decision = "S0 suffices"
    elif share <= high:
        decision = "train S0 and S1 and compare"
    else:
        decision = "S1 required, S0 as a control"
    with np.errstate(divide="ignore", invalid="ignore"):
        signal_ratio = (
            stats["a2_signal_dispersion"] / stats["a2_signal_floor"]
        )
        total_ratio = (
            stats["a2_channel_dispersion"] / stats["a2_channel_floor"]
        )
        small = stats["t_grid"] <= SMALL_T_MAX
        noise_share = float(np.mean(
            stats["a2_noise_corrected"][small] / stats["a2_within"][small]
        ))
        signal_max = float(np.max(stats["a2_signal_dispersion"]))
    signal_median = _finite_median(signal_ratio)
    several_seeds = _seed_count(stats) > 1
    pairs = {}
    for prefix, key in (("a2", ""), (RAW, "raw_")):
        correlation = pair_correlations(stats, prefix)
        pairs.update({
            f"{key}same_seed_across_t_distance": _mean_off_diagonal(
                stats[f"{prefix}_traj_distance"]
            ),
            f"{key}same_t_across_seed_distance": float(
                np.mean(2.0 * stats[f"{prefix}_noise_corrected"])
            ),
            f"{key}same_t_across_snapshot_distance": float(
                np.mean(2.0 * stats[f"{prefix}_weather_noise"])
            ),
            f"{key}same_seed_across_t_corr": _mean_off_diagonal(
                correlation["traj"]
            ),
            f"{key}same_t_across_seed_corr": float(
                np.mean(correlation["seed"])
            ),
            f"{key}same_t_across_snapshot_corr": float(
                np.mean(correlation["snapshot"])
            ),
        })
    return {
        "n_seeds": _seed_count(stats),
        "between_share": share,
        "s1_decision": decision,
        "signal_dispersion_ratio_median": signal_median,
        "signal_dispersion_max": signal_max,
        "s2_indicated": (
            bool(
                signal_median > S2_RATIO_THRESHOLD
                and signal_max > S2_MIN_DISPERSION
            )
            if several_seeds else None
        ),
        "total_dispersion_ratio_median": _finite_median(total_ratio),
        "small_t_noise_share": noise_share,
        "small_t_noise_flag": (
            bool(noise_share > NOISE_SHARE_FLAG) if several_seeds else None
        ),
        "trajectory_t_share": float(stats["a2_traj_t_share"]),
        **pairs,
        "thresholds": {
            "s1_between_share": list(S1_THRESHOLDS),
            "s2_dispersion_ratio": S2_RATIO_THRESHOLD,
            "s2_min_dispersion": S2_MIN_DISPERSION,
            "small_t_max": SMALL_T_MAX,
            "small_t_noise_share": NOISE_SHARE_FLAG,
        },
    }


def _raw_pair_columns(stats: dict, name: str) -> dict:
    r'''
    Per-step distances and correlations of the raw activations.

    Parameters
    ----------
    stats : dict
        Statistics of the run.
    name : str
        Collection; only ``a2`` has raw statistics.

    Returns
    -------
    dict
        ``seed_distance_raw``, ``snapshot_distance_raw``,
        ``traj_distance_first_raw``, ``traj_distance_last_raw``,
        ``seed_corr_raw``, ``snapshot_corr_raw``,
        ``traj_step_corr_first_raw`` and ``traj_step_corr_last_raw``,
        arrays for A2 and NaN otherwise.
    '''
    columns = (
        "seed_distance_raw", "snapshot_distance_raw",
        "traj_distance_first_raw", "traj_distance_last_raw",
        "seed_corr_raw", "snapshot_corr_raw",
        "traj_step_corr_first_raw", "traj_step_corr_last_raw",
    )
    if name != "a2":
        return {column: np.nan for column in columns}
    distance = stats[f"{RAW}_traj_distance"]
    correlation = pair_correlations(stats, RAW)
    return dict(zip(columns, (
        2.0 * stats[f"{RAW}_noise_corrected"],
        2.0 * stats[f"{RAW}_weather_noise"],
        distance[:, 0],
        distance[:, -1],
        correlation["seed"],
        correlation["snapshot"],
        correlation["traj"][:, 0],
        correlation["traj"][:, -1],
    )))


def summary_by_t(stats: dict) -> pd.DataFrame:
    r'''
    Tabulate the per-step statistics, one row per collection and step.

    Parameters
    ----------
    stats : dict
        Output of :func:`run_diagnostics` or the saved npz.

    Returns
    -------
    pd.DataFrame
        Step means, the within-step parts (absolute and as shares of
        ``within``, corrected), the three channel dispersions with
        their floors, sampling of ``nu``, the raw statistics, the
        distances between seeds and between snapshots at the step, the
        along-trajectory deviation, distances to the first, last and
        next step and token-centred correlations with the first and
        last step (A2), the pair correlations of
        :func:`pair_correlations` (``seed_corr``, ``snapshot_corr``,
        ``traj_step_corr_first``, ``traj_step_corr_last``), the same
        distances and correlations of the raw activations (``*_raw``,
        A2), and the A1/A2 comparison columns (NaN when A1 did not
        run).
    '''
    columns = (
        "n_snapshots", "nu_norm", "shift_sq", "within", "token",
        "weather", "noise", "weather_corrected", "noise_corrected",
        "weather_noise",
        "channel_dispersion", "channel_floor", "signal_dispersion",
        "signal_floor", "noise_dispersion", "noise_floor", "nu_sampling",
        "raw_norm_mean", "raw_norm_std", "raw_mean_mean", "raw_mean_std",
    )
    frames = []
    for name in _approaches(stats):
        frame = pd.DataFrame({
            "approach": name,
            "step": np.arange(stats["t_grid"].size),
            "t": stats["t_grid"],
        })
        for column in columns:
            frame[column] = stats[f"{name}_{column}"]
        within = frame["within"]
        frame["token_frac"] = frame["token"] / within
        frame["weather_frac"] = frame["weather_corrected"] / within
        frame["noise_frac"] = frame["noise_corrected"] / within
        frame["seed_distance"] = 2.0 * frame["noise_corrected"]
        frame["snapshot_distance"] = 2.0 * frame["weather_noise"]
        frame["traj_deviation"] = stats.get(
            f"{name}_traj_deviation", np.nan,
        )
        distance = stats.get(f"{name}_traj_distance")
        if distance is None:
            for column in ("first", "last", "next"):
                frame[f"traj_distance_{column}"] = np.nan
        else:
            frame["traj_distance_first"] = distance[:, 0]
            frame["traj_distance_last"] = distance[:, -1]
            frame["traj_distance_next"] = np.append(
                np.diag(distance, k=1), np.nan,
            )
        correlation = stats.get(f"{name}_traj_token_corr")
        frame["traj_corr_first"] = (
            correlation[:, 0] if correlation is not None else np.nan
        )
        frame["traj_corr_last"] = (
            correlation[:, -1] if correlation is not None else np.nan
        )
        pairs = pair_correlations(stats, name)
        frame["seed_corr"] = pairs["seed"]
        frame["snapshot_corr"] = pairs["snapshot"]
        trajectory = pairs["traj"]
        frame["traj_step_corr_first"] = (
            trajectory[:, 0] if trajectory is not None else np.nan
        )
        frame["traj_step_corr_last"] = (
            trajectory[:, -1] if trajectory is not None else np.nan
        )
        frame = frame.assign(**_raw_pair_columns(stats, name))
        for column in COMPARISON_COLUMNS:
            frame[column] = stats.get(column, np.nan)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summary_by_approach(stats: dict) -> pd.DataFrame:
    r'''
    Tabulate the whole-run decomposition, one row per collection.

    Parameters
    ----------
    stats : dict
        Output of :func:`run_diagnostics` or the saved npz.

    Returns
    -------
    pd.DataFrame
        ``total``, ``between`` and the four shares; ``nu_sampling_ratio``
        (RMS split-half sampling of ``nu_k`` over the RMS between-t
        shift, small means enough snapshots); the median
        ``D_k / floor_k`` of all variance and of its signal part and the
        largest signal ``D_k``; ``traj_t_share`` (A2); the mean pair
        distances and correlations of one vector across steps (A2),
        across seeds and across snapshots.
    '''
    rows = []
    for name in _approaches(stats):
        between = float(stats[f"{name}_between"])
        sampling = float(np.sqrt(np.mean(
            np.square(stats[f"{name}_nu_sampling"])
        )))
        with np.errstate(divide="ignore", invalid="ignore"):
            total_ratio = (
                stats[f"{name}_channel_dispersion"]
                / stats[f"{name}_channel_floor"]
            )
            signal_ratio = (
                stats[f"{name}_signal_dispersion"]
                / stats[f"{name}_signal_floor"]
            )
        row = {
            "approach": name,
            "total": float(stats[f"{name}_total"]),
            "between": between,
        }
        for part in PART_LABELS:
            row[f"{part}_share"] = float(stats[f"{name}_{part}_share"])
        row["nu_sampling_ratio"] = sampling / max(np.sqrt(between), 1e-30)
        row["dispersion_ratio_median"] = _finite_median(total_ratio)
        row["signal_dispersion_ratio_median"] = _finite_median(signal_ratio)
        row["signal_dispersion_max"] = float(
            np.max(stats[f"{name}_signal_dispersion"])
        )
        row["traj_t_share"] = float(
            stats.get(f"{name}_traj_t_share", np.nan)
        )
        distance = stats.get(f"{name}_traj_distance")
        row["same_seed_across_t_distance"] = (
            _mean_off_diagonal(distance)
            if distance is not None else np.nan
        )
        row["same_t_across_seed_distance"] = float(
            np.mean(2.0 * stats[f"{name}_noise_corrected"])
        )
        row["same_t_across_snapshot_distance"] = float(
            np.mean(2.0 * stats[f"{name}_weather_noise"])
        )
        pairs = pair_correlations(stats, name)
        row["same_seed_across_t_corr"] = (
            _mean_off_diagonal(pairs["traj"])
            if pairs["traj"] is not None else np.nan
        )
        row["same_t_across_seed_corr"] = float(np.mean(pairs["seed"]))
        row["same_t_across_snapshot_corr"] = float(
            np.mean(pairs["snapshot"])
        )
        rows.append(row)
    return pd.DataFrame(rows)


def write_outputs(
        stats: dict,
        out_dir: Path,
        parameters: dict,
) -> dict:
    r'''
    Write the npz, the two summary tables and the JSON files.

    The token means are stored as float32; everything else keeps its
    precision.  The npz records ``stats_version``.

    Parameters
    ----------
    stats : dict
        Output of :func:`run_diagnostics`.
    out_dir : Path
        Run directory, created if needed.
    parameters : dict
        Run settings, written to ``run_parameters.json``.

    Returns
    -------
    dict
        The verdict of :func:`assess`.
    '''
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stored = {
        key: (
            value.astype(np.float32)
            if key.endswith("_nu_token") else value
        )
        for key, value in stats.items()
    }
    stored["stats_version"] = np.int64(STATS_VERSION)
    np.savez(out_dir / STATS_FILE, **stored)
    summary_by_t(stats).to_csv(out_dir / "summary_by_t.csv", index=False)
    summary_by_approach(stats).to_csv(
        out_dir / "summary_by_approach.csv", index=False,
    )
    verdict = assess(stats)
    (out_dir / "verdict.json").write_text(json.dumps(verdict, indent=2))
    (out_dir / "run_parameters.json").write_text(
        json.dumps(parameters, indent=2, default=str)
    )
    return verdict


def load_stats(run_dir: Path) -> dict:
    r'''
    Load the statistics of a finished run.

    Parameters
    ----------
    run_dir : Path
        Run directory holding ``timestep_stats.npz``.

    Returns
    -------
    dict
        Arrays by key.

    Raises
    ------
    FileNotFoundError
        If the npz does not exist.
    ValueError
        If the npz was written by an older version of this script.
    '''
    path = Path(run_dir) / STATS_FILE
    if not path.exists():
        raise FileNotFoundError(f"Statistics not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        stats = {key: data[key] for key in data.files}
    version = int(stats.get("stats_version", 1))
    if version < STATS_VERSION:
        raise ValueError(
            f"{path} holds statistics of version {version}, this "
            f"script needs {STATS_VERSION}; rerun the diagnostic."
        )
    return stats


# ------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------

def _save(figure: plt.Figure, path: Path) -> Path:
    r'''Save and close a figure.'''
    figure.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(figure)
    return path


def _style(axis: plt.Axes, xlabel: str, ylabel: str) -> None:
    r'''Label an axis and lighten its frame.'''
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.3, linewidth=0.6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def _step_extent(t_grid: np.ndarray) -> tuple:
    r'''imshow extent of a (step, step) matrix, t down and t' across.'''
    return (t_grid[0], t_grid[-1], t_grid[-1], t_grid[0])


def plot_nu_norm(stats: dict, path: Path) -> Path:
    r'''
    Draw ``||nu_k||`` and ``||nu_k - nu_bar||`` against t.

    The split-half sampling ``||nu1_k - nu2_k|| / 2`` of A2 is the
    floor below which a shift cannot be told from sampling.

    Parameters
    ----------
    stats : dict
        Statistics of the run.
    path : Path
        Output figure.

    Returns
    -------
    Path
        ``path``.
    '''
    t_grid = stats["t_grid"]
    figure, axis = plt.subplots(figsize=(9.0, 5.5))
    for name in _approaches(stats):
        color = APPROACH_COLORS[name]
        label = APPROACH_LABELS[name]
        axis.plot(t_grid, stats[f"{name}_nu_norm"], "-o", color=color,
                  markersize=4, label=f"{label}: ||nu_t||")
        axis.plot(t_grid, np.sqrt(stats[f"{name}_shift_sq"]), "--",
                  color=color, label=f"{label}: ||nu_t - nu_bar||")
    axis.plot(t_grid, stats["a2_nu_sampling"], ":", color=INK,
              label="A2 split-half sampling")
    _style(axis, "pseudo-time t", "norm (unit-norm x space)")
    axis.set_ylim(bottom=0.0)
    axis.legend(frameon=False)
    return _save(figure, path)


def plot_variance(stats: dict, path: Path) -> Path:
    r'''
    Draw the variance decomposition, overall and per step.

    Left: shares of the total variance per collection.  Right, A2:
    per step the token, weather and noise parts (corrected; one
    weather + noise part with a single seed) and, on top, the squared
    shift ``||nu_k - nu_bar||^2`` whose mean is the between-t part.
    Negative corrected parts are drawn as 0.

    Parameters
    ----------
    stats : dict
        Statistics of the run.
    path : Path
        Output figure.

    Returns
    -------
    Path
        ``path``.
    '''
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(16.0, 5.8), gridspec_kw={"width_ratios": [1, 2.4]},
    )
    names = _approaches(stats)
    parts = _variance_parts(stats)
    for row, name in enumerate(names):
        offset = 0.0
        for part in parts:
            share = max(float(stats[f"{name}_{part}_share"]), 0.0)
            left.barh(row, share, left=offset, color=PART_COLORS[part],
                      label=PART_LABELS[part] if row == 0 else None)
            if share >= 0.04:
                left.text(offset + share / 2, row, f"{share:.0%}",
                          ha="center", va="center", color="white",
                          fontsize=BASE_FONT_SIZE - 3)
            offset += share
    left.set_yticks(range(len(names)))
    left.set_yticklabels([APPROACH_LABELS[name] for name in names])
    left.invert_yaxis()
    left.set_xlim(0.0, 1.0)
    _style(left, "share of total variance", "")
    left.legend(frameon=False, loc="upper center",
                bbox_to_anchor=(0.5, -0.18), ncol=2)

    t_grid = stats["t_grid"]
    width = 0.8 * (t_grid[1] - t_grid[0]) if t_grid.size > 1 else 0.03
    bottom = np.zeros_like(t_grid)
    stacked = [part for part in parts if part != "between"] + ["between"]
    for part in stacked:
        values = np.clip(stats[f"a2_{PART_STEP_KEYS[part]}"], 0.0, None)
        right.bar(t_grid, values, width=width, bottom=bottom,
                  color=PART_COLORS[part], label=PART_LABELS[part])
        bottom = bottom + values
    _style(right, "pseudo-time t", "variance (A2)")
    right.set_title("A2 per step: within-step parts + ||nu_t - nu_bar||^2")
    right.legend(frameon=False, ncol=4, loc="upper center",
                 bbox_to_anchor=(0.5, -0.15))
    return _save(figure, path)


def plot_cosine(stats: dict, path: Path) -> Path:
    r'''
    Draw the cosine matrices of ``nu_k`` and ``nu_k - nu_bar`` (A2).

    Parameters
    ----------
    stats : dict
        Statistics of the run.
    path : Path
        Output figure.

    Returns
    -------
    Path
        ``path``.
    '''
    figure, axes = plt.subplots(1, 2, figsize=(14.0, 6.0))
    titles = {
        "a2_nu_cosine": "cos(nu_t, nu_t')",
        "a2_shift_cosine": "cos(nu_t - nu_bar, nu_t' - nu_bar)",
    }
    for axis, (key, title) in zip(axes, titles.items()):
        image = axis.imshow(stats[key], cmap="RdBu_r", vmin=-1.0,
                            vmax=1.0, extent=_step_extent(stats["t_grid"]))
        axis.set_title(title)
        axis.set_xlabel("pseudo-time t'")
        axis.set_ylabel("pseudo-time t")
        figure.colorbar(image, ax=axis, shrink=0.85)
    return _save(figure, path)


def plot_channel_dispersion(stats: dict, path: Path) -> Path:
    r'''
    Draw the channel-scale dispersions ``D_k`` and floors against t.

    A2: of all variance, of its signal part and of its noise part,
    each with its split-half floor (dotted); A1: of all variance
    (dashed).  A V shape of all variance that the signal part does not
    share comes from the fading noise channels, not from a rescaling of
    the signal.  With a single seed only all variance is drawn.

    Parameters
    ----------
    stats : dict
        Statistics of the run.
    path : Path
        Output figure.

    Returns
    -------
    Path
        ``path``.
    '''
    t_grid = stats["t_grid"]
    figure, axis = plt.subplots(figsize=(10.0, 5.8))
    for part, label in DISPERSION_LABELS.items():
        dispersion = stats[f"a2_{part}_dispersion"]
        if np.all(np.isnan(dispersion)):
            continue
        color = DISPERSION_COLORS[part]
        axis.plot(t_grid, dispersion, "-o", color=color, markersize=4,
                  label=f"A2 {label}")
        axis.plot(t_grid, stats[f"a2_{part}_floor"], ":", color=color)
    if "a1_channel_dispersion" in stats:
        axis.plot(t_grid, stats["a1_channel_dispersion"], "--",
                  color=APPROACH_COLORS["a1"], label="A1 all variance")
    axis.plot([], [], ":", color=INK, label="split-half floors")
    _style(axis, "pseudo-time t", "D_t: spread of relative log sd")
    axis.set_ylim(bottom=0.0)
    axis.legend(frameon=False)
    return _save(figure, path)


def plot_raw_norm(stats: dict, path: Path) -> Path:
    r'''
    Draw the raw centred norm and feature mean against t.

    These are what the per-vector normalisation removes before the SAE.

    Parameters
    ----------
    stats : dict
        Statistics of the run.
    path : Path
        Output figure.

    Returns
    -------
    Path
        ``path``.
    '''
    t_grid = stats["t_grid"]
    figure, axes = plt.subplots(1, 2, figsize=(15.0, 5.5))
    quantities = {
        "raw_norm": "||h - mean(h)|| (raw)",
        "raw_mean": "mean(h) over features (raw)",
    }
    for axis, (key, ylabel) in zip(axes, quantities.items()):
        for name in _approaches(stats):
            color = APPROACH_COLORS[name]
            mean = stats[f"{name}_{key}_mean"]
            spread = stats[f"{name}_{key}_std"]
            axis.plot(t_grid, mean, "-o", color=color, markersize=4,
                      label=APPROACH_LABELS[name])
            axis.fill_between(t_grid, mean - spread, mean + spread,
                              color=color, alpha=0.2, linewidth=0)
        _style(axis, "pseudo-time t", ylabel)
        axis.legend(frameon=False)
    return _save(figure, path)


def plot_t_signal_map(stats: dict, path: Path) -> Path | None:
    r'''
    Map ``mean_k ||nu_kj - mean_k nu_kj||^2`` over the tokens (A2).

    It shows where the t-dependent token means move most.  Latitude
    runs south to north, longitude 0-360 E, at the token centres.

    Parameters
    ----------
    stats : dict
        Statistics of the run.
    path : Path
        Output figure.

    Returns
    -------
    Path or None
        ``path``, or None when the run does not have the model's
        512 tokens.
    '''
    signal = np.asarray(stats["a2_token_signal"])
    if signal.size != N_TOKEN_LON * N_TOKEN_LAT:
        print(f"Skipping {path.name}: {signal.size} tokens, not 512.")
        return None
    token_lon, token_lat = token_coordinates(degrees=True)
    lon = token_lon.reshape(N_TOKEN_LON, N_TOKEN_LAT)[:, 0]
    lat = token_lat.reshape(N_TOKEN_LON, N_TOKEN_LAT)[0, :]
    values = signal.reshape(N_TOKEN_LON, N_TOKEN_LAT).T
    figure, axis = plt.subplots(figsize=(12.0, 6.0))
    mesh = axis.pcolormesh(lon, lat, values, shading="nearest",
                           cmap="viridis")
    figure.colorbar(mesh, ax=axis, shrink=0.85,
                    label="mean_t ||nu_tj - mean_t nu_tj||^2")
    axis.set_xlabel("longitude (deg E)")
    axis.set_ylabel("latitude (deg N)")
    axis.set_title("A2: t-dependence of the token mean")
    return _save(figure, path)


def plot_trajectory(stats: dict, path: Path) -> Path:
    r'''
    Draw how one token's activation moves along its trajectory (A2).

    Left: anomaly correlation of the same (snapshot, seed, token) at
    steps ``t`` and ``t'``, anomalies taken from the step-and-token
    mean, so the fixed geography does not count.  Right: its rows for
    the first and the last step, and the same with the step mean only
    (dashed).  The title gives the share of the total variance that is
    movement along ``t`` within a trajectory.

    Parameters
    ----------
    stats : dict
        Statistics of the run.
    path : Path
        Output figure.

    Returns
    -------
    Path
        ``path``.
    '''
    t_grid = stats["t_grid"]
    token_corr = stats["a2_traj_token_corr"]
    step_corr = stats["a2_traj_step_corr"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(15.0, 6.0))
    image = left.imshow(token_corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0,
                        extent=_step_extent(t_grid))
    figure.colorbar(image, ax=left, shrink=0.85)
    left.set_title("same token, anomaly correlation")
    left.set_xlabel("pseudo-time t'")
    left.set_ylabel("pseudo-time t")
    right.plot(t_grid, token_corr[:, -1], "-o", color="#2a78d6",
               markersize=4, label=f"with t = {t_grid[-1]:.2f}")
    right.plot(t_grid, token_corr[:, 0], "-o", color="#eb6834",
               markersize=4, label=f"with t = {t_grid[0]:.2f}")
    right.plot(t_grid, step_corr[:, -1], "--", color="#2a78d6",
               label=f"with t = {t_grid[-1]:.2f}, step mean only")
    right.plot(t_grid, step_corr[:, 0], "--", color="#eb6834",
               label=f"with t = {t_grid[0]:.2f}, step mean only")
    _style(right, "pseudo-time t", "anomaly correlation")
    right.set_ylim(top=1.02)
    right.legend(frameon=False)
    share = float(stats["a2_traj_t_share"])
    figure.suptitle(
        f"A2: movement of one token along t = {share:.1%} of the total "
        "variance"
    )
    return _save(figure, path)


def _draw_pair_curves(
        axis: plt.Axes,
        t_grid: np.ndarray,
        curves: dict,
        ylabel: str,
        title: str,
) -> None:
    r'''
    Draw the four pair curves of one panel, without a legend.

    The figure draws one legend shared by its curve panels.

    Parameters
    ----------
    axis : plt.Axes
        Target axis.
    t_grid : np.ndarray
        Pseudo-times.
    curves : dict
        ``traj`` ``(K, K)`` matrix of the same vector at two steps,
        ``seed`` and ``snapshot`` ``(K,)`` values at one step; ``seed``
        is not drawn when it is all NaN (a single seed).
    ylabel : str
        Label of the value axis.
    title : str
        Panel title.
    '''
    trajectory = curves["traj"]
    axis.plot(t_grid, trajectory[:, 0], **PAIR_STYLES["first"],
              label=f"same seed: t vs {t_grid[0]:.2f}")
    axis.plot(t_grid, trajectory[:, -1], **PAIR_STYLES["last"],
              label=f"same seed: t vs {t_grid[-1]:.2f}")
    if np.any(np.isfinite(curves["seed"])):
        axis.plot(t_grid, curves["seed"], **PAIR_STYLES["seed"],
                  label="same t: different seeds")
    axis.plot(t_grid, curves["snapshot"], **PAIR_STYLES["snapshot"],
              label="same t: different snapshots")
    _style(axis, "pseudo-time t", ylabel)
    axis.set_title(title)


def _draw_pair_row(
        figure: plt.Figure,
        axes: tuple,
        stats: dict,
        prefix: str,
        symbol: str,
        title: str,
) -> None:
    r'''
    Draw one row of the step/seed/snapshot figure.

    Parameters
    ----------
    figure : plt.Figure
        Figure holding the axes, for the colour bars.
    axes : tuple
        Distance matrix, distance curves, correlation matrix and
        correlation curves axes.
    stats : dict
        Statistics of the run.
    prefix : str
        ``a2`` for the normalised ``x``, ``a2_raw`` for the raw ``h``.
    symbol : str
        Vector symbol in the axis labels, ``x`` or ``h``.
    title : str
        Name of the row, e.g. ``x (normalised)``.
    '''
    distance_matrix, distance_curves, corr_matrix, corr_curves = axes
    t_grid = stats["t_grid"]
    extent = _step_extent(t_grid)
    distance = stats[f"{prefix}_traj_distance"]
    unit = rf"mean $\|{symbol} - {symbol}'\|^2$"
    image = distance_matrix.imshow(distance, cmap="viridis", vmin=0.0,
                                   extent=extent)
    figure.colorbar(image, ax=distance_matrix, shrink=0.85, label=unit)
    distance_matrix.set_title(f"{title}: distance (t vs t')")
    _draw_pair_curves(
        distance_curves, t_grid,
        {
            "traj": distance,
            "seed": 2.0 * stats[f"{prefix}_noise_corrected"],
            "snapshot": 2.0 * stats[f"{prefix}_weather_noise"],
        },
        unit, f"{title}: distance",
    )
    distance_curves.set_ylim(bottom=0.0)

    correlation = pair_correlations(stats, prefix)
    image = corr_matrix.imshow(correlation["traj"], cmap="viridis",
                               vmax=1.0, extent=extent)
    figure.colorbar(image, ax=corr_matrix, shrink=0.85,
                    label="correlation")
    corr_matrix.set_title(f"{title}: correlation (t vs t')")
    _draw_pair_curves(
        corr_curves, t_grid, correlation,
        "correlation (step mean removed)", f"{title}: correlation",
    )
    corr_curves.set_ylim(top=1.02)
    for matrix in (distance_matrix, corr_matrix):
        matrix.set_xlabel("pseudo-time t'")
        matrix.set_ylabel("pseudo-time t")


def plot_seed_vs_t(stats: dict, path: Path) -> Path:
    r'''
    Compare how far activations move along t and across seeds (A2).

    Top row: the normalised unit vectors ``x`` the SAE sees; bottom
    row: the raw activations ``h``, norm changes included.  First two
    columns: mean squared pair distances; last two: the correlations
    of the same pairs, anomalies taken from the step mean
    (:func:`pair_correlations`).  Matrices: the same (snapshot, seed,
    token) at steps ``t`` and ``t'``.  Curves: the same vector at ``t``
    against the first and the last step (same seed); two seeds of the
    same snapshot and token at the same ``t`` (``2 noise_corrected``,
    not drawn with a single seed); two snapshots at the same token and
    ``t`` (``2 (weather + noise)``) for scale.  One legend below the
    panels serves the four curve panels; fonts and lines follow
    ``PAIR_RC``.

    Parameters
    ----------
    stats : dict
        Statistics of the run.
    path : Path
        Output figure.

    Returns
    -------
    Path
        ``path``.
    '''
    rows = (
        ("a2", "x", "x (normalised)"),
        (RAW, "h", "h (raw)"),
    )
    with plt.rc_context(PAIR_RC):
        figure, axes = plt.subplots(
            2, 4, figsize=PAIR_FIGSIZE, constrained_layout=True,
        )
        for row, (prefix, symbol, title) in zip(axes, rows):
            _draw_pair_row(figure, row, stats, prefix, symbol, title)
        handles, labels = axes[0][1].get_legend_handles_labels()
        # Anchored below the figure; the tight bounding box of _save
        # takes it in.
        figure.legend(
            handles, labels, loc="upper center",
            bbox_to_anchor=(0.5, 0.0), ncol=len(handles), frameon=False,
        )
        figure.suptitle(
            "Activation differences along t (same seed) and across "
            "seeds (same t)"
        )
        return _save(figure, path)


def plot_a1_vs_a2(stats: dict, path: Path) -> Path | None:
    r'''
    Compare the A1 and A2 collections on comparable quantities.

    Left: ``||nu_t^A1 - nu_t^A2||`` with its split-half floor and the
    A2 shift ``||nu_t - nu_bar||`` for scale.  Middle: within-step
    variance and its token part.  Right: paired anomaly correlation,
    which falls with t even for a perfect model.

    Parameters
    ----------
    stats : dict
        Statistics of the run.
    path : Path
        Output figure.

    Returns
    -------
    Path or None
        ``path``, or None when A1 did not run.
    '''
    if "pair_anomaly_corr" not in stats:
        return None
    t_grid = stats["t_grid"]
    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(21.0, 5.8))
    left.plot(t_grid, stats["a1_a2_nu_distance"], "-o", color=INK,
              markersize=4, label="||nu_t A1 - nu_t A2||")
    left.plot(t_grid, stats["a1_a2_nu_floor"], ":", color=INK,
              label="split-half floor")
    left.plot(t_grid, np.sqrt(stats["a2_shift_sq"]), "--",
              color=APPROACH_COLORS["a2"], label="A2 ||nu_t - nu_bar||")
    _style(left, "pseudo-time t", "norm")
    left.set_title("step means")
    left.set_ylim(bottom=0.0)
    left.legend(frameon=False)
    for name in APPROACHES:
        color = APPROACH_COLORS[name]
        middle.plot(t_grid, stats[f"{name}_within"], "-o", color=color,
                    markersize=4, label=f"{APPROACH_LABELS[name]}: within")
        middle.plot(t_grid, stats[f"{name}_token"], "--", color=color,
                    label=f"{APPROACH_LABELS[name]}: token part")
    _style(middle, "pseudo-time t", "variance")
    middle.set_title("within-step variance")
    middle.set_ylim(bottom=0.0)
    middle.legend(frameon=False)
    right.plot(t_grid, stats["pair_anomaly_corr"], "-o", color=INK,
               markersize=4)
    _style(right, "pseudo-time t", "correlation of x - nu_t")
    right.set_title("paired vectors (falls even if perfect)")
    right.set_ylim(top=1.02)
    return _save(figure, path)


def plot_all(stats: dict, out_dir: Path) -> list:
    r'''
    Draw every figure of a run.

    Parameters
    ----------
    stats : dict
        Statistics of the run.
    out_dir : Path
        Run directory.

    Returns
    -------
    list
        Paths of the figures drawn.
    '''
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plotters = {
        "nu_norm_by_t.png": plot_nu_norm,
        "variance_decomposition.png": plot_variance,
        "nu_cosine_matrix.png": plot_cosine,
        "channel_scale_dispersion.png": plot_channel_dispersion,
        "raw_norm_by_t.png": plot_raw_norm,
        "t_signal_map.png": plot_t_signal_map,
        "trajectory_t_variation.png": plot_trajectory,
        "seed_vs_t_difference.png": plot_seed_vs_t,
        "a1_vs_a2.png": plot_a1_vs_a2,
    }
    paths = [plot(stats, out_dir / name) for name, plot in plotters.items()]
    return [path for path in paths if path is not None]


def _rule_text(value: bool | None, yes: str, no: str) -> str:
    r'''Describe a decision rule that needs two seeds or more.'''
    if value is None:
        return "undecided, needs --n-seeds >= 2"
    return yes if value else no


def _print_verdict(verdict: dict) -> None:
    r'''Print the decision lines of a verdict.'''
    print(
        f"between-t share {verdict['between_share']:.2%}: "
        f"{verdict['s1_decision']}"
    )
    print(
        "signal channel scales: median D_t / floor "
        f"{verdict['signal_dispersion_ratio_median']:.2f}, max D_t "
        f"{verdict['signal_dispersion_max']:.3f}: S2 "
        + _rule_text(verdict["s2_indicated"], "indicated", "not indicated")
    )
    print(
        f"noise share of within-t variance for t <= {SMALL_T_MAX}: "
        f"{verdict['small_t_noise_share']:.2%}, "
        + _rule_text(
            verdict["small_t_noise_flag"], "flagged", "not flagged",
        )
    )
    print(
        "movement of one token along t: "
        f"{verdict['trajectory_t_share']:.2%} of the total variance"
    )
    for prefix, label, digits in (("", "x", 4), ("raw_", "h", 1)):
        print(
            f"mean ||{label} - {label}'||^2: same seed across t "
            f"{verdict[prefix + 'same_seed_across_t_distance']:.{digits}f}"
            ", same t across seeds "
            f"{verdict[prefix + 'same_t_across_seed_distance']:.{digits}f}"
            ", same t across snapshots "
            f"{verdict[prefix + 'same_t_across_snapshot_distance']:.{digits}f}"
        )
        print(
            f"mean correlation of {label}: same seed across t "
            f"{verdict[prefix + 'same_seed_across_t_corr']:.3f}"
            ", same t across seeds "
            f"{verdict[prefix + 'same_t_across_seed_corr']:.3f}"
            ", same t across snapshots "
            f"{verdict[prefix + 'same_t_across_snapshot_corr']:.3f}"
        )


def main(argv: list | None = None) -> None:
    r'''
    Run the diagnostic, or redraw a finished run.

    Parameters
    ----------
    argv : list, optional, default = None
        Command-line arguments; ``sys.argv`` when None.
    '''
    args = build_parser().parse_args(argv)
    if args.replot_dir is not None:
        stats = load_stats(args.replot_dir)
        for path in plot_all(stats, args.replot_dir):
            print(f"Wrote {path}")
        _print_verdict(assess(stats))
        return

    device = torch.device(
        args.device
        if args.device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    module, dataset, cfg = load_flow_module(args)
    module = module.to(device)
    indices = select_snapshots(
        len(dataset), args.n_snapshots, args.sample_seed,
    )
    print(
        f"{indices.size} of {len(dataset)} {args.split} snapshots x "
        f"{args.n_seeds} seeds, {module.integration_steps} steps, "
        f"block {args.layer_index}, on {device}"
    )
    start = time.time()
    stats = run_diagnostics(
        module, dataset, indices,
        layer_index=args.layer_index,
        n_seeds=args.n_seeds,
        batch_snapshots=args.batch_snapshots,
        noise_seed=args.noise_seed,
        with_a1=args.with_a1,
        num_workers=args.num_workers,
        log_every=args.log_every,
    )
    elapsed = time.time() - start
    out_dir = Path(args.output_dir) / run_name(args)
    parameters = {
        **vars(args),
        "ckpt_path": str(cfg.ckpt_path),
        "inference_module": str(cfg.inference_module._target_),
        "integration_steps": int(module.integration_steps),
        "noise_std": float(module.noise_std),
        "n_available": len(dataset),
        "device": str(device),
        "runtime_seconds": elapsed,
        "stats_version": STATS_VERSION,
    }
    verdict = write_outputs(stats, out_dir, parameters)
    for path in plot_all(stats, out_dir):
        print(f"Wrote {path}")
    print(f"Finished in {elapsed / 60.0:.1f} min, results in {out_dir}")
    _print_verdict(verdict)


if __name__ == "__main__":
    main()
