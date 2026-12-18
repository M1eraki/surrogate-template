#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Reconstruction fidelity of the flow SAE along the Euler trajectory.

The flow model ``flow_train_003`` forecasts by integrating its velocity
network over 25 explicit Euler steps, so block 7 is called once per
step, at ``t = 0, 0.04, ..., 0.96``.  Its sparse autoencoder
(``layer7_flow003_strict/dict_m8192_k128``) was trained on two of those
calls only: step 1 (``t = 0``, pure-noise input) and step 25
(``t = 0.96``).  This script measures how well the dictionary describes
the block at every step, the 23 it never saw included, and draws

    x = Euler step n = 1, ..., 25,    y = test FVE,

with the matched PCA reference beside it.  Step ``n`` is network call
``n - 1`` of ``euler_trajectory``, at pseudo-time ``t = (n - 1) / 25``.

Activations
    EVAL_CACHE remains the reference for the trained steps, timestamps
    and sampler. Build the separate float32 all-step test cache once::

        python -m MyModel.interpret.cache_flow_activations \
            --config-name sae/sae_cache_flow_test_all device=cuda

    By default, read data/flow_sae/<cache>/all_steps/test.npy in step
    order, one batch at a time. ALL_STEPS_CACHE can name a different
    .npy file, or be "off" to force live integration. Only auto mode
    falls back to live integration when the cache is absent. A partial
    or incompatible cache is rejected. Both paths check the first batch
    against EVAL_CACHE for timestamp-seeded data. For fixed noise pass
    ALL_STEPS_CACHE explicitly and keep the original EVAL_CACHE for the
    time/grid checks only. Training steps come from TRAIN_CACHE. Use a
    separate OUTPUT_PATH to keep the original figure and statistics.

FVE, per step ``n``
    ``1 - sum ||x - x_hat||^2 / sum ||x - x_bar_n||^2`` over all token
    vectors of the step.  ``x`` is the per-vector normalised activation
    the SAE reconstructs, as in ``plot_sae_pareto``, and ``x_bar_n`` the
    mean of step ``n`` itself, so every point is the FVE of that step's
    own test distribution.

PCA reference
    One PCA is fitted on ``PCA_SNAPSHOTS`` (400, read by
    ``plot_sae_pareto``) rows spread over the training cache -- about
    half at step 1 and half at step 25, the data the SAE was trained
    on -- and truncated to ``k`` components, the number of latents the
    SAE keeps per vector.  It is centred on its training mean and
    scored with the same per-step denominator as the SAE.

Outputs (``OUTPUT_PATH``, by default
``data/flow_sae/sae_flow003_step_fve_l7.png``)
    The figure; ``.csv`` with one row per step (step, Euler index,
    ``t``, whether the SAE was trained on it, vectors, variance, FVE,
    ``ev_energy``, reconstruction loss, L0, PCA FVE); ``.npz`` with the
    running sums.  ``PLOT_ONLY=1`` redraws figure and table from the npz
    without the model.

Other dictionaries (``COMPARE_STATS``)
    A comma-separated list of npz files of finished runs, each drawn as
    one more SAE curve; the table stays this run's own.  A run is drawn
    only if it was scored on the same evaluation cache, snapshots, noise
    seed and trained steps.  Each dictionary size keeps its hue of
    ``plot_sae_pareto``, and the PCA reference is drawn once per ``k``.

Configuration is by environment variable, as in ``plot_sae_pareto``.

Examples
--------
The full test set::

    python -m MyModel.flow_sae.plot_sae_flow_step_fve

A quick run on every 8th test snapshot::

    EVAL_STRIDE=8 python -m MyModel.flow_sae.plot_sae_flow_step_fve

Redraw the figure of a finished run::

    PLOT_ONLY=1 python -m MyModel.flow_sae.plot_sae_flow_step_fve

Score a second dictionary into files of its own, then draw it beside
the first::

    DICT_NAME=dict_m16384_k128 \
        OUTPUT_PATH=data/flow_sae/sae_flow003_step_fve_l7_m16384_k128.png \
        python -m MyModel.flow_sae.plot_sae_flow_step_fve
    PLOT_ONLY=1 \
        COMPARE_STATS=data/flow_sae/sae_flow003_step_fve_l7_m16384_k128.npz \
        python -m MyModel.flow_sae.plot_sae_flow_step_fve
'''

# System modules
from __future__ import annotations

import os
import time
from pathlib import Path

if __name__ == "__main__" and not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from MyModel.flow_sae import REPO_ROOT, RESULTS_DIR

# External modules
import matplotlib
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Internal modules
from evaluation.sae import plot_sae_pareto as pareto
from evaluation.sae.feature_atlas import (
    _cache_mode,
    _to_sae_space,
    _validate_sae_cache_mode,
)
from MyModel.forecast_config import resolve_forecast_config
from MyModel.interpret import ActivationRecorder, load_sae_checkpoint
from MyModel.interpret.cache_activations import (
    _build_test_dataset,
    _load_module,
)
from MyModel.interpret.cache_flow_activations import (
    FIXED_NOISE_RULE,
    _flow_activations,
    _validate_flow_module,
)
from MyModel.interpret.flow_trajectory import euler_time_grid


__all__ = [
    "StepTotals",
    "evaluate_steps",
    "load_flow_setup",
    "load_stats",
    "main",
    "plot_step_fve",
    "render",
    "save_stats",
    "step_metrics",
    "write_summary",
]


LAYER_INDEX = os.environ.get("LAYER_INDEX", "7")
CACHE_DIR = Path(
    os.environ.get(
        "CACHE_DIR",
        str(REPO_ROOT / f"data/sae/layer{LAYER_INDEX}_flow003_strict"),
    )
)
DICT_NAME = os.environ.get("DICT_NAME", "dict_m8192_k128")
# sae_best.pt has the lowest validation loss; sae.pt is the last step.
SAE_CHECKPOINT = os.environ.get("SAE_CHECKPOINT", "sae_best.pt")
EVAL_CACHE = Path(
    os.environ.get("EVAL_CACHE", str(CACHE_DIR / "test.npy"))
)
EVAL_LABEL = os.environ.get(
    "EVAL_LABEL",
    "Test" if EVAL_CACHE.stem.lower().startswith("test") else "Validation",
)
TRAIN_CACHE = Path(
    os.environ.get("TRAIN_CACHE", str(CACHE_DIR / "train.npy"))
)
# Training run of the probed model. Empty: the directory of the
# checkpoint recorded in the evaluation cache's metadata.
TRAINING_RUN_DIR = os.environ.get("TRAINING_RUN_DIR", "")
OUTPUT_PATH = Path(
    os.environ.get(
        "OUTPUT_PATH",
        str(RESULTS_DIR / f"sae_flow003_step_fve_l{LAYER_INDEX}.png"),
    )
)
SUMMARY_PATH = OUTPUT_PATH.with_suffix(".csv")
STATS_PATH = OUTPUT_PATH.with_suffix(".npz")
# Snapshots per batch, as in the cache; 25 steps of 16 snapshots hold
# about 0.8 GB of activations on the device.
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", "8"))
ALL_STEPS_CACHE = os.environ.get("ALL_STEPS_CACHE", "auto").strip()
# Every EVAL_STRIDE-th test snapshot; 1 is the whole test period.
EVAL_STRIDE = int(os.environ.get("EVAL_STRIDE", "1"))
WITH_PCA = os.environ.get("WITH_PCA", "1") != "0"
PLOT_ONLY = os.environ.get("PLOT_ONLY", "0") != "0"
# Empty selects cuda when available.
DEVICE = os.environ.get("DEVICE", "")
# Batches between progress lines.
LOG_EVERY = int(os.environ.get("LOG_EVERY", "20"))
# npz files of finished runs drawn beside this one, comma separated.
COMPARE_STATS = tuple(
    value.strip()
    for value in os.environ.get("COMPARE_STATS", "").split(",")
    if value.strip()
)

ONLINE_MODE = "sample_centered_unit_norm_online"
# Raised whenever the keys or meaning of the npz change.
STATS_VERSION = 1
# Largest relative error ||h - h_cache|| / ||h_cache|| of the first
# batch at a cached step. The same code on the same device repeats the
# cache to rounding; a different noise or model is off by order one.
CHECK_TOLERANCE = 1.0e-3
# Records a compared run must share with this one to be drawn beside it.
COMPARE_KEYS = (
    "eval_cache", "noise_seed", "eval_indices", "trained_steps", "t_grid",
)

# Okabe-Ito, as in plot_sae_pareto: a dictionary size of its sweep keeps
# its hue there (m = 8192 is #D55E00); other sizes, or a size drawn
# twice, take the first free hue below.
FALLBACK_COLORS = (
    "#0072B2", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#000000",
)
SAE_MARKERS = ("o", "s", "D", "^", "P", "X")
COLOR_PCA = pareto.COLOR_PCA
# Line style and marker of the PCA reference, one per distinct k.
PCA_STYLES = (("--", "v"), (":", "<"), ("-.", ">"))
# Legend entries kept on one row below the axes; more take two rows.
LEGEND_ROW = 3
COLOR_TRAINED = "#BBBBBB"
TRAINED_ALPHA = 0.45
BASE_FONT_SIZE = 30
LINE_WIDTH = 5.2
MARKER_POINTS = 11.0
GRID_ALPHA = 0.25
FIGSIZE = (16.0, 10.0)
PLOT_DPI = 400

plt.rcParams.update(
    {
        "font.size": BASE_FONT_SIZE,
        "axes.labelsize": BASE_FONT_SIZE,
        "xtick.labelsize": BASE_FONT_SIZE - 2,
        "ytick.labelsize": BASE_FONT_SIZE - 2,
        "legend.fontsize": BASE_FONT_SIZE - 2,
    }
)


# ------------------------------------------------------------------
# Model, data and checks
# ------------------------------------------------------------------

def _meta_path(cache_path: Path) -> Path:
    return cache_path.with_name(f"{cache_path.stem}_meta.npz")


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
    meta_path = _meta_path(Path(cache_path))
    if not meta_path.exists():
        raise FileNotFoundError(f"Cache metadata not found: {meta_path}")
    with np.load(meta_path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _validate_flow_meta(meta: dict, cache_path: Path) -> None:
    r'''
    Require the metadata of a strict flow cache.

    Parameters
    ----------
    meta : dict
        Metadata arrays.
    cache_path : Path
        Cache path, for the messages.

    Raises
    ------
    ValueError
        If the cache was not written by ``cache_flow_activations``.

    Examples
    --------
    >>> _validate_flow_meta({}, Path("test.npy"))  # doctest: +SKIP
    Traceback (most recent call last):
    ValueError: ...
    '''
    kind = str(meta["model_kind"]) if "model_kind" in meta else ""
    if kind != "flow":
        raise ValueError(
            f"{cache_path} is not a flow cache (model_kind={kind!r}); "
            "write it with MyModel.interpret.cache_flow_activations."
        )
    mode = str(meta["normalisation_mode"])
    if mode != ONLINE_MODE:
        raise ValueError(
            f"{cache_path} uses {mode!r}; this script scores the strict "
            f"{ONLINE_MODE} space only."
        )


def _anchor(path_like: str) -> Path:
    r'''
    Return a path, relative ones taken from the repository root.

    Parameters
    ----------
    path_like : str
        Absolute or repository-relative path.

    Returns
    -------
    Path
        Absolute path.

    Examples
    --------
    >>> _anchor("/tmp/x")
    PosixPath('/tmp/x')
    '''
    path = Path(str(path_like))
    return path if path.is_absolute() else REPO_ROOT / path


def _validate_sampler(module: torch.nn.Module, meta: dict) -> None:
    r'''
    Require the sampler of the cache.

    Parameters
    ----------
    module : torch.nn.Module
        Loaded flow forecast module.
    meta : dict
        Metadata of the evaluation cache.

    Raises
    ------
    ValueError
        If the number of Euler steps or the noise variance differs.

    Examples
    --------
    >>> _validate_sampler(module, meta)  # doctest: +SKIP
    '''
    steps = int(module.integration_steps)
    variance = float(module.noise_std) ** 2
    if steps != int(meta["integration_steps"]) or not np.isclose(
            variance, float(meta["noise_variance"]), rtol=1e-6,
    ):
        raise ValueError(
            f"The module integrates {steps} steps from noise variance "
            f"{variance:.6g}; the cache used "
            f"{int(meta['integration_steps'])} and "
            f"{float(meta['noise_variance']):.6g}."
        )


def load_flow_setup(
        meta: dict,
        training_run_dir: str = "",
        batch_size: int = 16,
        num_workers: int = 0,
) -> tuple:
    r'''
    Load the cached flow model and the test dataset.

    The configuration is resolved from the training run as the cache
    resolved it, with the checkpoint, EMA flag and sampler recorded in
    the cache metadata, and the weights are loaded by the cache's own
    ``_load_module``.

    Parameters
    ----------
    meta : dict
        Metadata of the evaluation cache.
    training_run_dir : str, optional, default = ""
        Training run; empty takes the directory of the recorded
        checkpoint.
    batch_size : int, optional, default = 16
        Batch size recorded in the configuration.
    num_workers : int, optional, default = 0
        Loader workers recorded in the configuration.

    Returns
    -------
    tuple
        Frozen flow module in eval mode and the test dataset.

    Raises
    ------
    ValueError
        If the resolved checkpoint or sampler differs from the cache's.
    TypeError
        If the resolved module is not a flow module.

    Examples
    --------
    >>> module, dataset = load_flow_setup(meta)  # doctest: +SKIP
    '''
    ckpt_path = _anchor(str(meta["ckpt_path"]))
    run_dir = (
        _anchor(training_run_dir) if training_run_dir else ckpt_path.parent
    )
    cfg = OmegaConf.create({
        "training_run_dir": str(run_dir),
        "ckpt_path": str(ckpt_path),
        "load_ema": bool(meta["load_ema"]),
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "forecast_module": {
            "integration_steps": int(meta["integration_steps"]),
            "noise_variance": float(meta["noise_variance"]),
        },
    })
    cfg = resolve_forecast_config(cfg)
    resolved = _anchor(str(cfg.ckpt_path))
    if resolved.resolve() != ckpt_path.resolve():
        raise ValueError(
            f"The training run resolves to {resolved}, but the cache was "
            f"written with {ckpt_path}; set TRAINING_RUN_DIR to its run."
        )
    module = _load_module(cfg)
    _validate_flow_module(module)
    _validate_sampler(module, meta)
    data_module = instantiate(cfg.data)
    data_module.setup("fit")
    return module, _build_test_dataset(data_module)


def _validate_dataset(dataset: object, meta: dict) -> None:
    r'''
    Require the dataset the evaluation cache was written from.

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        Test dataset.
    meta : dict
        Metadata of the evaluation cache.

    Raises
    ------
    ValueError
        If the number of snapshots differs.

    Examples
    --------
    >>> _validate_dataset(dataset, meta)  # doctest: +SKIP
    '''
    n_cached = int(meta["n_dataset_snapshots"])
    if len(dataset) != n_cached:
        raise ValueError(
            f"The test dataset has {len(dataset)} snapshots, the cache "
            f"{n_cached}; it was cached from another store or truncated "
            "with n_max_snapshots."
        )


def _eval_indices(n_snapshots: int, stride: int) -> np.ndarray:
    r'''
    Return the evaluated dataset indices.

    Parameters
    ----------
    n_snapshots : int
        Size of the dataset.
    stride : int
        Every ``stride``-th snapshot is evaluated, from the first.

    Returns
    -------
    np.ndarray
        Int64 indices.

    Raises
    ------
    ValueError
        If ``stride`` is below 1 or the dataset is empty.

    Examples
    --------
    >>> _eval_indices(5, 2)
    array([0, 2, 4])
    '''
    if int(stride) < 1:
        raise ValueError(f"EVAL_STRIDE must be at least 1, got {stride}.")
    if int(n_snapshots) < 1:
        raise ValueError("The test dataset is empty.")
    return np.arange(0, int(n_snapshots), int(stride), dtype=np.int64)


def _check_against_cache(
        activations: list | dict,
        indices: np.ndarray,
        times: np.ndarray,
        cache: np.ndarray,
        meta: dict,
        tolerance: float = CHECK_TOLERANCE,
) -> list:
    r'''
    Compare recomputed activations with the cached steps.

    Parameters
    ----------
    activations : list or dict keyed by Euler index
        Block outputs of one batch, one ``(batch, tokens, features)``
        tensor per Euler step.
    indices : np.ndarray
        Dataset indices of the batch.
    times : np.ndarray
        Timestamps of the batch's initial conditions.
    cache : np.ndarray
        Evaluation cache with the cached steps stacked in blocks.
    meta : dict
        Its metadata.
    tolerance : float, optional
        Largest accepted relative error.

    Returns
    -------
    list
        Relative error ``||h - h_cache|| / ||h_cache||`` per cached
        step, in block order.

    Raises
    ------
    RuntimeError
        If the timestamps differ, or an error exceeds ``tolerance``.

    Examples
    --------
    >>> _check_against_cache(acts, idx, times, cache, meta)
    ... # doctest: +SKIP
    [2.1e-07, 3.4e-07]
    '''
    n_rows = int(meta["n_dataset_snapshots"])
    expected_times = np.asarray(meta["times"])[:n_rows][indices]
    if not np.array_equal(np.asarray(times), expected_times):
        raise RuntimeError(
            "The batch timestamps differ from the cached ones: the test "
            "store is not the one the cache was written from."
        )
    errors = []
    for block, step in enumerate(np.asarray(meta["cached_euler_steps"])):
        rows = block * n_rows + np.asarray(indices)
        expected = torch.from_numpy(
            np.asarray(cache[rows], dtype=np.float32)
        )
        actual = activations[int(step)][:len(indices)].float().cpu()
        error = float(
            (actual - expected).norm()
            / expected.norm().clamp_min(1e-30)
        )
        if not error <= tolerance:
            raise RuntimeError(
                f"Euler step {int(step) + 1} differs from the cache by "
                f"{error:.3g} (relative), above {tolerance:g}: the model,"
                " the noise or the data are not those of the cache."
            )
        errors.append(error)
    return errors


# ------------------------------------------------------------------
# Statistics
# ------------------------------------------------------------------

class StepTotals:
    r'''
    Running sums of the reconstruction statistics per Euler step.

    All sums are float64 tensors on the device of the activations, so
    a batch adds to them without leaving the device.

    Parameters
    ----------
    n_steps : int
        Number of Euler steps.
    n_features : int
        Width of the activations.
    device : torch.device
        Device of the sums.
    with_pca : bool, optional, default = True
        Whether a PCA reference is scored.

    Attributes
    ----------
    n_vectors : torch.Tensor
        Token vectors seen per step, ``(n_steps,)``.
    residual : torch.Tensor
        ``sum ||x - x_hat||^2`` of the SAE per step.
    energy : torch.Tensor
        ``sum ||x||^2`` per step.
    active : torch.Tensor
        Non-zero latents summed over vectors, per step.
    pca_residual : torch.Tensor
        Residual of the truncated PCA per step.
    feature_sum : torch.Tensor
        ``sum x`` per step, ``(n_steps, n_features)``.

    Examples
    --------
    >>> totals = StepTotals(25, 1024, torch.device("cpu"))
    >>> totals.residual.shape
    torch.Size([25])
    '''

    def __init__(
            self,
            n_steps: int,
            n_features: int,
            device: torch.device,
            with_pca: bool = True,
    ) -> None:
        def _zeros(*shape: int) -> torch.Tensor:
            r'''Return float64 zeros on the device.'''
            return torch.zeros(shape, dtype=torch.float64, device=device)

        self.with_pca = bool(with_pca)
        self.n_vectors = _zeros(n_steps)
        self.residual = _zeros(n_steps)
        self.energy = _zeros(n_steps)
        self.active = _zeros(n_steps)
        self.pca_residual = _zeros(n_steps)
        self.feature_sum = _zeros(n_steps, n_features)

    def update(
            self,
            step: int,
            raw: torch.Tensor,
            sae: torch.nn.Module,
            basis: torch.Tensor = None,
            pca_mean: torch.Tensor = None,
    ) -> None:
        r'''
        Add the raw activations of one step.

        Parameters
        ----------
        step : int
            Euler index, from 0.
        raw : torch.Tensor
            Raw activations ``(..., n_features)``.
        sae : torch.nn.Module
            Strict online SAE, which normalises raw input itself.
        basis : torch.Tensor, optional
            PCA basis ``(n_features, k)``; required when ``with_pca``.
        pca_mean : torch.Tensor, optional
            PCA centre ``(n_features,)``.

        Examples
        --------
        >>> totals.update(0, acts, sae, basis, mean)  # doctest: +SKIP
        '''
        flat = raw.reshape(-1, raw.shape[-1]).float()
        recon, codes, _ = sae(flat)
        target = _to_sae_space(flat, ONLINE_MODE)
        self.n_vectors[step] += float(flat.shape[0])
        self.residual[step] += (target - recon).pow(2).sum(
            dtype=torch.float64,
        )
        self.energy[step] += target.pow(2).sum(dtype=torch.float64)
        self.active[step] += (codes != 0).sum(dtype=torch.float64)
        self.feature_sum[step] += target.sum(dim=0, dtype=torch.float64)
        if self.with_pca:
            centred = target - pca_mean
            projected = (centred @ basis) @ basis.T
            self.pca_residual[step] += (centred - projected).pow(2).sum(
                dtype=torch.float64,
            )

    def to_arrays(self) -> dict:
        r'''
        Return the sums as NumPy arrays.

        Returns
        -------
        dict
            ``n_vectors``, ``residual``, ``energy``, ``active``,
            ``pca_residual`` (NaN without PCA) and ``feature_sum``.

        Examples
        --------
        >>> sorted(totals.to_arrays())[:2]  # doctest: +SKIP
        ['active', 'energy']
        '''
        names = (
            "n_vectors", "residual", "energy", "active", "pca_residual",
            "feature_sum",
        )
        arrays = {name: getattr(self, name).cpu().numpy() for name in names}
        if not self.with_pca:
            arrays["pca_residual"] = np.full_like(arrays["residual"], np.nan)
        return arrays


def _all_steps_path() -> Path | None:
    """Find a complete cache, without mistaking a preallocated file for one."""
    if ALL_STEPS_CACHE == "off":
        return None
    if ALL_STEPS_CACHE == "auto":
        path = RESULTS_DIR / EVAL_CACHE.parent.name / "all_steps" / EVAL_CACHE.name
        if not path.exists() and not _meta_path(path).exists():
            return None
    else:
        path = _anchor(ALL_STEPS_CACHE)
    if not path.is_file() or not _meta_path(path).is_file():
        raise FileNotFoundError(
            f"Missing or incomplete all-step cache: {path}. Wait for the "
            "writer to finish or set ALL_STEPS_CACHE=off for live integration."
        )
    return path


def _open_all_steps(
        path: Path, reference: dict, original: np.ndarray,
) -> np.ndarray:
    """Check the trajectory, ordering and dimensions against the two-step run."""
    meta = _load_meta(path)
    _validate_flow_meta(meta, path)
    for key in ("split", "layer_index", "load_ema", "noise_seed", "noise_rule",
                "noise_variance", "integration_steps", "n_dataset_snapshots",
                "token_lon", "token_lat"):
        if key not in meta or not np.array_equal(meta[key], reference[key]):
            raise ValueError(f"{path}: {key} differs from {EVAL_CACHE}")
    checkpoint = _anchor(meta["ckpt_path"]).resolve()
    if checkpoint != _anchor(reference["ckpt_path"]).resolve():
        raise ValueError(f"{path}: checkpoint differs from {EVAL_CACHE}")
    if TRAINING_RUN_DIR and _anchor(TRAINING_RUN_DIR).resolve() != checkpoint.parent:
        raise ValueError(f"{path}: checkpoint differs from TRAINING_RUN_DIR")
    n = int(meta["n_dataset_snapshots"])
    steps = np.arange(int(meta["integration_steps"]))
    grid = euler_time_grid(steps.size, dtype=torch.float64).numpy()
    expected = {
        "cache_values": "raw",
        "cached_euler_steps": steps,
        "cached_pseudo_times": grid,
        "euler_step": np.repeat(steps, n),
        "pseudo_time": np.repeat(grid, n),
        "dataset_index": np.tile(np.arange(n), steps.size),
        "times": np.tile(reference["times"][:n], steps.size),
        "n_snapshots": n * steps.size,
    }
    for key, value in expected.items():
        if key not in meta or not np.array_equal(meta[key], value):
            raise ValueError(f"{path}: invalid {key} for the full trajectory")
    cache = np.load(path, mmap_mode="r")
    shape = (n * steps.size, *original.shape[1:])
    if cache.shape != shape or cache.dtype != np.dtype(str(meta["cache_dtype"])):
        raise ValueError(f"{path}: unexpected cache shape or dtype: "
                         f"{cache.shape}, {cache.dtype}")
    return cache


@torch.inference_mode()
def _evaluate_cached(
        path: Path,
        meta: dict,
        indices: np.ndarray,
        sae: torch.nn.Module,
        device: torch.device,
        basis: torch.Tensor | None,
        pca_mean: torch.Tensor | None,
) -> dict:
    """Stream consecutive batches within each step, skipping the Flow model."""
    original = np.load(EVAL_CACHE, mmap_mode="r")
    cache = _open_all_steps(path, meta, original)
    n = int(meta["n_dataset_snapshots"])
    n_steps = int(meta["integration_steps"])
    print(f"Reading {path}: {indices.size} of {n} snapshots x {n_steps} "
          f"Euler steps, block {int(meta['layer_index'])}, "
          f"noise_seed {int(meta['noise_seed'])}")
    if bool(meta.get("fixed_noise", False)):
        errors = []
        print("Fixed noise: trajectory metadata checked. No independent fixed-noise endpoints.")
    else:
        first = indices[:BATCH_SIZE]
        endpoints = {
            int(step): torch.from_numpy(cache[int(step) * n + first])
            for step in meta["cached_euler_steps"]
        }
        errors = _check_against_cache(
            endpoints, first, meta["times"][first], original, meta,
        )
        print("Cache check passed, relative errors "
              + ", ".join(f"{error:.2e}" for error in errors))
    totals = StepTotals(
        n_steps, int(sae.n_input), device, with_pca=basis is not None,
    )
    start = time.time()
    for step in range(n_steps):
        block = cache[step * n:(step + 1) * n]
        for offset in range(0, indices.size, BATCH_SIZE):
            # Advanced indexing copies only this batch from the read-only mmap.
            rows = block[indices[offset:offset + BATCH_SIZE]]
            raw = torch.from_numpy(rows).to(device)
            totals.update(step, raw, sae, basis, pca_mean)
        print(f"Scored step {step + 1}/{n_steps}, {time.time() - start:.0f} s")
    stats = totals.to_arrays()
    stats["t_grid"] = euler_time_grid(n_steps, dtype=torch.float64).numpy()
    stats["n_snapshots"] = np.int64(indices.size)
    stats["check_errors"] = np.asarray(errors, dtype=np.float64)
    return stats


def evaluate_steps(
        module: torch.nn.Module,
        loader: object,
        indices: np.ndarray,
        sae: torch.nn.Module,
        device: torch.device,
        noise_seed: int,
        layer_index: int,
        basis: torch.Tensor = None,
        pca_mean: torch.Tensor = None,
        check: dict = None,
        log_every: int = 20,
) -> dict:
    r'''
    Integrate every snapshot and score the SAE at every Euler step.

    Parameters
    ----------
    module : torch.nn.Module
        Flow forecast module on ``device``.
    loader : torch.utils.data.DataLoader
        Unshuffled loader over the evaluated snapshots.
    indices : np.ndarray
        Dataset indices of the loader's snapshots, in order.
    sae : torch.nn.Module
        Strict online SAE on ``device``.
    device : torch.device
        Device of the module and the SAE.
    noise_seed : int
        Run-wide noise seed of the cache.
    layer_index : int
        Probed block.
    basis : torch.Tensor, optional
        Truncated PCA basis ``(n_features, k)``; None skips PCA.
    pca_mean : torch.Tensor, optional
        PCA centre.
    check : dict, optional
        ``cache`` and ``meta`` of the evaluation cache; the first batch
        is compared with them.
    log_every : int, optional, default = 20
        Batches between progress lines.

    Returns
    -------
    dict
        The arrays of :meth:`StepTotals.to_arrays`, ``t_grid``,
        ``n_snapshots`` and ``check_errors``.

    Raises
    ------
    ValueError
        If the loader is empty.
    RuntimeError
        If the first batch differs from the cache.

    Examples
    --------
    >>> stats = evaluate_steps(
    ...     module, loader, indices, sae, device, 1, 7,
    ... )  # doctest: +SKIP
    '''
    n_steps = int(module.integration_steps)
    steps = tuple(range(n_steps))
    recorder = ActivationRecorder(
        module.network, layer_index=int(layer_index), keep_on_cpu=False,
    )
    errors = []
    cursor = 0
    start = time.time()
    with torch.inference_mode(), recorder:
        # Created in inference mode, so the in-place sums below act on
        # inference tensors only.
        totals = StepTotals(
            n_steps, int(sae.n_input), device, with_pca=basis is not None,
        )
        for number, batch in enumerate(loader, start=1):
            activations, times = _flow_activations(
                module, batch, recorder, device, steps, noise_seed,
            )
            size = int(times.shape[0])
            if check is not None and number == 1:
                errors = _check_against_cache(
                    activations, indices[:size], times.numpy(),
                    check["cache"], check["meta"],
                )
                print(
                    "Cache check passed, relative errors "
                    + ", ".join(f"{error:.2e}" for error in errors)
                )
            for step, raw in enumerate(activations):
                totals.update(step, raw, sae, basis, pca_mean)
            cursor += size
            if number % int(log_every) == 0:
                elapsed = time.time() - start
                remaining = elapsed / cursor * (len(indices) - cursor)
                print(
                    f"{cursor} / {len(indices)} snapshots, "
                    f"{elapsed:.0f} s, about {remaining:.0f} s left"
                )
    if cursor == 0:
        raise ValueError("No snapshot was evaluated.")
    stats = totals.to_arrays()
    stats["t_grid"] = euler_time_grid(n_steps, dtype=torch.float64).numpy()
    stats["n_snapshots"] = np.int64(cursor)
    stats["check_errors"] = np.asarray(errors, dtype=np.float64)
    return stats


def step_metrics(stats: dict) -> dict:
    r'''
    Turn the running sums into per-step metrics.

    Parameters
    ----------
    stats : dict
        Output of :func:`evaluate_steps` with ``trained_steps``, or the
        saved npz.

    Returns
    -------
    dict
        Arrays over steps: ``step`` (from 1), ``euler_index`` (from 0),
        ``t``, ``trained``, ``n_vectors``, ``variance`` (about the
        step's own mean), ``fve``, ``ev_energy``, ``recon_loss``,
        ``l0`` and ``pca_fve`` (NaN without PCA).

    Examples
    --------
    >>> step_metrics(stats)["fve"].shape  # doctest: +SKIP
    (25,)
    '''
    n_vectors = np.asarray(stats["n_vectors"], dtype=np.float64)
    residual = np.asarray(stats["residual"], dtype=np.float64)
    energy = np.asarray(stats["energy"], dtype=np.float64)
    mean = np.asarray(stats["feature_sum"]) / n_vectors[:, None]
    variance = energy - n_vectors * np.sum(mean ** 2, axis=1)
    denominator = np.maximum(variance, 1e-8)
    euler_index = np.arange(residual.size)
    return {
        "step": euler_index + 1,
        "euler_index": euler_index,
        "t": np.asarray(stats["t_grid"], dtype=np.float64),
        "trained": np.isin(euler_index, stats["trained_steps"]),
        "n_vectors": n_vectors,
        "variance": variance,
        "fve": 1.0 - residual / denominator,
        "ev_energy": 1.0 - residual / np.maximum(energy, 1e-8),
        "recon_loss": residual / n_vectors,
        "l0": np.asarray(stats["active"], dtype=np.float64) / n_vectors,
        "pca_fve": (
            1.0 - np.asarray(stats["pca_residual"], dtype=np.float64)
            / denominator
        ),
    }


def save_stats(path: Path, stats: dict) -> Path:
    r'''
    Write the running sums and run settings.

    Parameters
    ----------
    path : Path
        Destination npz.
    stats : dict
        Arrays to store.

    Returns
    -------
    Path
        ``path``.

    Examples
    --------
    >>> save_stats(Path("step_fve.npz"), stats)  # doctest: +SKIP
    '''
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, stats_version=np.int64(STATS_VERSION), **stats)
    return path


def load_stats(path: Path) -> dict:
    r'''
    Read the running sums of a finished run.

    Parameters
    ----------
    path : Path
        npz written by :func:`save_stats`.

    Returns
    -------
    dict
        Arrays by key.

    Raises
    ------
    FileNotFoundError
        If the npz does not exist.
    ValueError
        If it was written by another version of this script.

    Examples
    --------
    >>> stats = load_stats(Path("step_fve.npz"))  # doctest: +SKIP
    '''
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Statistics not found: {path}; run without PLOT_ONLY first."
        )
    with np.load(path, allow_pickle=False) as data:
        stats = {key: data[key] for key in data.files}
    version = int(stats.get("stats_version", 0))
    if version != STATS_VERSION:
        raise ValueError(
            f"{path} holds statistics of version {version}, this script "
            f"reads version {STATS_VERSION}; rerun without PLOT_ONLY."
        )
    return stats


def _load_compare_stats(paths: tuple, own_path: Path) -> list:
    r'''
    Read the statistics of the runs drawn beside this one.

    Parameters
    ----------
    paths : tuple
        npz files of finished runs; relative paths are taken from the
        repository root.
    own_path : Path
        npz of this run, which must not be among them.

    Returns
    -------
    list
        Statistics of each run, in the order given.

    Raises
    ------
    FileNotFoundError
        If a file does not exist.
    ValueError
        If a file is this run's own npz, or of another version.

    Examples
    --------
    >>> _load_compare_stats((), Path("step_fve.npz"))
    []
    '''
    others = []
    for value in paths:
        path = _anchor(value)
        if not path.exists():
            raise FileNotFoundError(
                f"COMPARE_STATS file not found: {path}; score that "
                "dictionary first, with OUTPUT_PATH of its own."
            )
        if path.resolve() == Path(own_path).resolve():
            raise ValueError(
                f"COMPARE_STATS repeats this run's own statistics {path}."
            )
        others.append(load_stats(path))
    return others


def _validate_comparable(stats: dict, other: dict) -> None:
    r'''
    Require a compared run scored like this one.

    Parameters
    ----------
    stats : dict
        Statistics of this run.
    other : dict
        Statistics of a compared run.

    Raises
    ------
    ValueError
        If a record of ``COMPARE_KEYS`` is missing or differs: the run
        saw other snapshots, noise or trained steps.

    Examples
    --------
    >>> _validate_comparable(stats, other)  # doctest: +SKIP
    '''
    name = str(other.get("sae_path", "a compared run"))
    for key in COMPARE_KEYS:
        if key not in stats or key not in other:
            raise ValueError(
                f"Cannot compare with {name}: {key!r} was not recorded."
            )
        if not np.array_equal(np.asarray(stats[key]), np.asarray(other[key])):
            raise ValueError(
                f"{name} was scored with another {key}; its curve is not "
                "comparable with this run."
            )


# ------------------------------------------------------------------
# Outputs
# ------------------------------------------------------------------

def write_summary(path: Path, metrics: dict) -> Path:
    r'''
    Write one row per Euler step.

    Parameters
    ----------
    path : Path
        Destination CSV.
    metrics : dict
        Output of :func:`step_metrics`.

    Returns
    -------
    Path
        ``path``.

    Examples
    --------
    >>> write_summary(Path("step_fve.csv"), metrics)  # doctest: +SKIP
    '''
    columns = (
        "step", "euler_index", "t", "trained", "n_vectors", "variance",
        "fve", "ev_energy", "recon_loss", "l0", "pca_fve",
    )
    formats = {
        "step": "{:d}", "euler_index": "{:d}", "t": "{:.4f}",
        "n_vectors": "{:.0f}", "variance": "{:.6e}", "fve": "{:.6f}",
        "ev_energy": "{:.6f}", "recon_loss": "{:.6f}", "l0": "{:.4f}",
        "pca_fve": "{:.6f}",
    }
    lines = [",".join(columns)]
    for row in range(len(metrics["step"])):
        values = []
        for name in columns:
            value = metrics[name][row]
            if name == "trained":
                values.append(str(int(bool(value))))
            elif name == "pca_fve" and not np.isfinite(value):
                values.append("")
            else:
                values.append(formats[name].format(value))
        lines.append(",".join(values))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def _step_ticks(n_steps: int) -> list:
    r'''
    Return the labelled Euler steps: the first, multiples of 5, last.

    Parameters
    ----------
    n_steps : int
        Number of Euler steps.

    Returns
    -------
    list
        Sorted steps, counted from 1.

    Examples
    --------
    >>> _step_ticks(25)
    [1, 5, 10, 15, 20, 25]
    >>> _step_ticks(3)
    [1, 3]
    '''
    ticks = {1, int(n_steps)} | set(range(5, int(n_steps) + 1, 5))
    return sorted(ticks)


def _sae_styles(n_dicts: list) -> list:
    r'''
    Return a colour and a marker per SAE series.

    A dictionary size of the ``plot_sae_pareto`` sweep keeps its hue
    there, so the figures compare directly.  Any other size, or a size
    already drawn, takes the first free hue of ``FALLBACK_COLORS``.

    Parameters
    ----------
    n_dicts : list
        Dictionary size of each series, in drawing order.

    Returns
    -------
    list
        ``(colour, marker)`` per series.

    Examples
    --------
    >>> _sae_styles([8192, 16384])
    [('#D55E00', 'o'), ('#56B4E9', 's')]
    '''
    sizes = tuple(int(size) for size in pareto.SWEEP_SIZES)
    used, styles = [], []
    for number, n_dict in enumerate(n_dicts):
        color = (
            pareto.SWEEP_COLORS[sizes.index(int(n_dict))]
            if int(n_dict) in sizes
            else None
        )
        if color is None or color in used:
            free = [hue for hue in FALLBACK_COLORS if hue not in used]
            color = (
                free[0] if free
                else FALLBACK_COLORS[number % len(FALLBACK_COLORS)]
            )
        used.append(color)
        styles.append((color, SAE_MARKERS[number % len(SAE_MARKERS)]))
    return styles


def plot_step_fve(
        axis: plt.Axes,
        metrics: dict,
        k: int,
        n_dict: int,
        others: tuple = (),
) -> list:
    r'''
    Draw the SAE and PCA FVE against the Euler step.

    The steps the SAE was trained on are shaded, so the curve reads at
    once as fit (shaded) and generalisation (between).  The top axis
    gives the pseudo-time of each labelled step.  Compared dictionaries
    add one SAE curve each; the PCA reference is drawn once per ``k``.

    Parameters
    ----------
    axis : plt.Axes
        Axes to draw on.
    metrics : dict
        Output of :func:`step_metrics`.
    k : int
        Latents kept per vector, also the PCA truncation.
    n_dict : int
        Dictionary size.
    others : tuple, optional, default = ()
        ``(metrics, k, n_dict)`` of each compared dictionary.

    Returns
    -------
    list
        Legend handles: the SAE curves, the PCA curves drawn, trained
        steps.

    Raises
    ------
    ValueError
        If a compared dictionary has another number of steps.

    Examples
    --------
    >>> figure, axis = plt.subplots()
    >>> handles = plot_step_fve(axis, metrics, 128, 8192)
    ... # doctest: +SKIP
    '''
    steps = np.asarray(metrics["step"])
    n_steps = int(steps.size)
    series = [(metrics, int(k), int(n_dict))] + [
        (values, int(k_other), int(n_other))
        for values, k_other, n_other in others
    ]
    for values, _, n_other in series:
        if np.asarray(values["fve"]).size != n_steps:
            raise ValueError(
                f"The dictionary m = {n_other} has "
                f"{np.asarray(values['fve']).size} steps, the first "
                f"{n_steps}."
            )
    for position in steps[np.asarray(metrics["trained"], dtype=bool)]:
        axis.axvspan(
            position - 0.5, position + 0.5, color=COLOR_TRAINED,
            alpha=TRAINED_ALPHA, linewidth=0, zorder=0,
        )
    handles = []
    styles = _sae_styles([n_other for _, _, n_other in series])
    for (values, k_other, n_other), (color, marker) in zip(series, styles):
        (sae_line,) = axis.plot(
            steps, values["fve"], color=color, linewidth=LINE_WIDTH,
            marker=marker, markersize=MARKER_POINTS, zorder=3,
            label=f"SAE, m = {n_other}, k = {k_other}",
        )
        handles.append(sae_line)
    drawn = []
    for values, k_other, _ in series:
        pca = np.asarray(values["pca_fve"], dtype=np.float64)
        if k_other in drawn or not np.any(np.isfinite(pca)):
            continue
        linestyle, marker = PCA_STYLES[len(drawn) % len(PCA_STYLES)]
        (pca_line,) = axis.plot(
            steps, pca, color=COLOR_PCA, linewidth=LINE_WIDTH,
            linestyle=linestyle, marker=marker,
            markersize=MARKER_POINTS, zorder=2,
            label=f"PCA, {k_other} components",
        )
        handles.append(pca_line)
        drawn.append(k_other)
    handles.append(
        Patch(
            facecolor=COLOR_TRAINED, alpha=TRAINED_ALPHA,
            label="SAE training steps",
        )
    )

    ticks = _step_ticks(n_steps)
    axis.set_xlim(0.5, n_steps + 0.5)
    axis.set_xticks(ticks)
    axis.set_xlabel("Euler step")
    axis.set_ylabel(f"{EVAL_LABEL} FVE")
    axis.grid(alpha=GRID_ALPHA)

    def _to_time(step: np.ndarray) -> np.ndarray:
        r'''Pseudo-time of an Euler step.'''
        return (np.asarray(step, dtype=np.float64) - 1.0) / n_steps

    def _to_step(pseudo_time: np.ndarray) -> np.ndarray:
        r'''Euler step of a pseudo-time.'''
        return np.asarray(pseudo_time, dtype=np.float64) * n_steps + 1.0

    top = axis.secondary_xaxis("top", functions=(_to_time, _to_step))
    times = _to_time(np.asarray(ticks))
    # SecondaryAxis.set_ticks, unlike xaxis.set_ticks, survives the
    # scale reset of the secondary axis.
    top.set_ticks(times)
    top.set_xticklabels([f"{value:.2f}" for value in times])
    top.set_xlabel("Pseudo-time t")
    return handles


def render(
        stats: dict,
        output_path: Path,
        summary_path: Path,
        others: list = (),
) -> dict:
    r'''
    Write the figure and the table of a run.

    Parameters
    ----------
    stats : dict
        Running sums with ``trained_steps``, ``k`` and ``n_dict``.
    output_path : Path
        Destination figure.
    summary_path : Path
        Destination CSV, of this run only.
    others : list, optional, default = ()
        Statistics of compared runs, each drawn as one more SAE curve.

    Returns
    -------
    dict
        The metrics of :func:`step_metrics`.

    Raises
    ------
    ValueError
        If a compared run was scored otherwise; nothing is written.

    Examples
    --------
    >>> render(stats, Path("fve.png"), Path("fve.csv"))  # doctest: +SKIP
    '''
    metrics = step_metrics(stats)
    compared = []
    for other in others:
        _validate_comparable(stats, other)
        compared.append(
            (step_metrics(other), int(other["k"]), int(other["n_dict"]))
        )
    write_summary(summary_path, metrics)
    print(f"Wrote {summary_path}")
    figure, axis = plt.subplots(figsize=FIGSIZE)
    handles = plot_step_fve(
        axis, metrics, int(stats["k"]), int(stats["n_dict"]), compared,
    )
    figure.tight_layout(pad=1.2)
    n_columns = (
        len(handles)
        if len(handles) <= LEGEND_ROW
        else int(np.ceil(len(handles) / 2))
    )
    # Below the axes, where it cannot cover a curve whatever the data;
    # the tight bounding box at save time takes it in.
    figure.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0),
        ncol=n_columns, frameon=False, handlelength=2.4,
        columnspacing=1.8,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        str(output_path), dpi=PLOT_DPI, bbox_inches="tight",
        pad_inches=0.15,
    )
    plt.close(figure)
    print(f"Wrote {output_path}")
    for row in range(len(metrics["step"])):
        extra = "".join(
            f" | m = {n_other}: FVE {values['fve'][row]:.4f}"
            for values, _, n_other in compared
        )
        print(
            f"  step {metrics['step'][row]:2d} "
            f"(t = {metrics['t'][row]:.2f}): "
            f"FVE {metrics['fve'][row]:.4f} | "
            f"PCA {metrics['pca_fve'][row]:.4f} | "
            f"L0 {metrics['l0'][row]:.2f}" + extra
        )
    return metrics


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

def _fit_reference(
        k: int,
        mode: str,
        device: torch.device,
) -> tuple:
    r'''
    Fit the PCA reference on the training cache.

    Parameters
    ----------
    k : int
        Number of components kept.
    mode : str
        Normalisation mode of the evaluation cache.
    device : torch.device
        Device of the eigendecomposition.

    Returns
    -------
    tuple
        Basis ``(n_features, k)`` and centre ``(n_features,)``.

    Raises
    ------
    ValueError
        If the training cache uses another normalisation mode.

    Examples
    --------
    >>> basis, mean = _fit_reference(128, ONLINE_MODE, device)
    ... # doctest: +SKIP
    '''
    train_mode = _cache_mode(TRAIN_CACHE)
    if train_mode != mode:
        raise ValueError(
            f"{TRAIN_CACHE} uses {train_mode!r} but {EVAL_CACHE} uses "
            f"{mode!r}; PCA and the SAE must share one space."
        )
    train_cache = np.load(str(TRAIN_CACHE), mmap_mode="r")
    basis, mean = pareto._fit_pca(train_cache, device, mode)
    return basis[:, :int(k)].contiguous(), mean


def main() -> None:
    r'''
    Score the flow SAE at every Euler step and draw the figure.

    Examples
    --------
    >>> main()  # doctest: +SKIP
    '''
    # Read before any model or data, so a wrong path fails at once.
    others = _load_compare_stats(COMPARE_STATS, STATS_PATH)
    if PLOT_ONLY:
        render(load_stats(STATS_PATH), OUTPUT_PATH, SUMMARY_PATH, others)
        return

    full_path = _all_steps_path()
    if BATCH_SIZE < 1:
        raise ValueError("BATCH_SIZE must be at least 1.")
    device = torch.device(
        DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device: {device}")
    meta = _load_meta(EVAL_CACHE)
    _validate_flow_meta(meta, EVAL_CACHE)
    eval_path = EVAL_CACHE
    trained_steps = meta["cached_euler_steps"]
    if full_path is not None and ALL_STEPS_CACHE != "auto":
        full_meta = _load_meta(full_path)
        if bool(full_meta.get("fixed_noise", False)):
            if str(full_meta["noise_rule"]) != FIXED_NOISE_RULE:
                raise ValueError("Unexpected fixed noise_rule")
            training = _load_meta(TRAIN_CACHE)
            _validate_flow_meta(training, TRAIN_CACHE)
            for key in ("layer_index", "integration_steps", "normalisation_mode"):
                if not np.array_equal(training[key], meta[key]):
                    raise ValueError(f"{key} differs between training and evaluation")
            trained_steps = training["cached_euler_steps"]
            # Keep the original timestamps, checkpoint and geometry as references.
            meta = dict(meta, fixed_noise=True, noise_seed=full_meta["noise_seed"],
                        noise_rule=full_meta["noise_rule"])
            eval_path = full_path
    if bool(meta.get("fixed_noise", False)) and full_path is None:
        raise ValueError("Fixed noise requires an explicit ALL_STEPS_CACHE")
    mode = str(meta["normalisation_mode"])
    sae_path = CACHE_DIR / DICT_NAME / SAE_CHECKPOINT
    sae = load_sae_checkpoint(str(sae_path), map_location="cpu").to(device)
    _validate_sae_cache_mode(sae, mode, EVAL_CACHE)
    print(f"SAE {sae_path}: m = {sae.n_dict}, k = {sae.k}")

    basis, pca_mean = None, None
    if WITH_PCA:
        basis, pca_mean = _fit_reference(int(sae.k), mode, device)
        print(f"PCA fitted on {TRAIN_CACHE}, {int(sae.k)} components")

    if full_path is not None:
        indices = _eval_indices(int(meta["n_dataset_snapshots"]), EVAL_STRIDE)
        stats = _evaluate_cached(
            full_path, meta, indices, sae, device, basis, pca_mean,
        )
        stats["all_steps_cache"] = np.asarray(str(full_path))
    else:
        print("Using live Flow integration.")
        module, dataset = load_flow_setup(
            meta, TRAINING_RUN_DIR, BATCH_SIZE, NUM_WORKERS,
        )
        module = module.to(device)
        _validate_dataset(dataset, meta)
        indices = _eval_indices(len(dataset), EVAL_STRIDE)
        loader = DataLoader(
            Subset(dataset, indices.tolist()),
            batch_size=BATCH_SIZE,
            shuffle=False,
            drop_last=False,
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available(),
        )
        print(
            f"{EVAL_LABEL}: {indices.size} of {len(dataset)} snapshots x "
            f"{int(module.integration_steps)} Euler steps, block "
            f"{int(meta['layer_index'])}, noise_seed {int(meta['noise_seed'])}"
        )
        stats = evaluate_steps(
            module, loader, indices, sae, device,
            noise_seed=int(meta["noise_seed"]),
            layer_index=int(meta["layer_index"]),
            basis=basis, pca_mean=pca_mean,
            check={
                "cache": np.load(str(EVAL_CACHE), mmap_mode="r"),
                "meta": meta,
            },
            log_every=LOG_EVERY,
        )
    stats.update({
        "trained_steps": np.asarray(trained_steps),
        "eval_indices": indices,
        "eval_stride": np.int64(EVAL_STRIDE),
        "k": np.int64(sae.k),
        "n_dict": np.int64(sae.n_dict),
        "pca_components": np.int64(sae.k if WITH_PCA else 0),
        "pca_snapshots": np.int64(pareto.PCA_SNAPSHOTS),
        "noise_seed": np.int64(meta["noise_seed"]),
        "sae_path": np.asarray(str(sae_path)),
        "eval_cache": np.asarray(str(eval_path)),
        "fixed_noise": np.asarray(bool(meta.get("fixed_noise", False))),
        "noise_rule": np.asarray(meta.get("noise_rule", "")),
        "train_cache": np.asarray(str(TRAIN_CACHE)),
    })
    save_stats(STATS_PATH, stats)
    print(f"Wrote {STATS_PATH}")
    render(stats, OUTPUT_PATH, SUMMARY_PATH, others)


if __name__ == "__main__":
    main()
