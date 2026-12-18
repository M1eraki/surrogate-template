#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Stage 1 of the flow SAE workflow: cache Euler-step activations.

The flow model (``flow_train_003``) forecasts by integrating its
velocity network with ``integration_steps`` (25) explicit Euler steps
from Gaussian noise at ``t = 0``
(:py:meth:`SameArchFlowForecastModule._sample_residual`), so every
block is called once per step, at ``t = 0, 1/25, ..., 24/25``.  This
script runs that integration for every snapshot of a split and caches
the raw residual stream of block ``layer_index`` (7) at the network
calls listed in ``euler_steps``: by default ``[0, 24]``, the first call
(on pure noise) and the last (at ``t = 0.96``).  ``t = 1`` is the
sampled residual itself; no network call happens there.

Noise
    Every snapshot is integrated once. With fixed_noise=true all times
    share one Gaussian draw seeded by noise_seed alone. Otherwise each
    snapshot draws from
    its own generator, seeded from ``noise_seed`` and the timestamp of
    its initial condition (:func:`snapshot_noise_seed`).  The noise of
    a snapshot therefore does not depend on the batch size, the loader
    or the split, and any cached trajectory can be regenerated from the
    cached ``times`` with :func:`snapshot_noise`.

Layout
    ``<split>.npy`` is shaped ``(n_euler_steps * N, tokens, features)``
    with the cached steps stacked in blocks: rows ``[0, N)`` hold step
    ``euler_steps[0]``, rows ``[N, 2N)`` step ``euler_steps[1]``, and
    row ``b * N + i`` is dataset index ``i``.  The strict SAE trainer
    treats every row as one snapshot; its batches never cross a row, so
    they never mix two steps.  ``<split>_meta.npz`` has the keys of the
    strict deterministic cache, with ``n_snapshots`` and ``times``
    counted per row, plus ``euler_step``, ``pseudo_time`` and
    ``dataset_index`` per row and the run's ``cached_euler_steps``,
    ``cached_pseudo_times``, ``integration_steps``,
    ``n_dataset_snapshots``, ``noise_seed``, ``noise_variance`` and
    ``noise_rule``.

Normalisation
    Only ``sample_centered_unit_norm_online`` is supported, the mode of
    ``layer7_graphcast_strict``: raw activations are cached (float16 for
    train and val, float32 for test, see ``cache_dtype``) and the SAE
    normalises every vector online, so no dataset statistics are
    estimated and every split is treated alike.

The network runs in float32 under :func:`torch.inference_mode`, as the
deterministic cache does.  An existing cache of a split is overwritten
in place; its metadata is deleted first and written last, so an
interrupted split is never mistaken for a complete one.

Examples
--------
Cache train, val and test of ``flow_train_003`` at block 7::

    python -m MyModel.interpret.cache_flow_activations

A smoke test on a few validation snapshots::

    python -m MyModel.interpret.cache_flow_activations split=val \
        n_max_snapshots=32 out_dir=data/sae/smoke_flow003
'''

# System modules
import logging
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# External modules
import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, open_dict

# Internal modules
from MyModel.forecast_config import resolve_forecast_config
from MyModel.interpret.activation_data import token_coordinates
from MyModel.interpret.cache_activations import (
    _FLOAT16_MAX,
    _SAMPLE_CENTERED_UNIT_NORM_ONLINE,
    _build_loader,
    _cache_dtype,
    _load_module,
    _normalisation_mode,
    _resolve_splits,
    _test_store_path,
    _validate_output_directory_mode,
)
from MyModel.interpret.flow_trajectory import (
    euler_time_grid,
    euler_trajectory,
    flow_condition_and_residual,
)
from MyModel.interpret.hooks import (
    ActivationRecorder,
    resolve_transformer_blocks,
)


main_logger = logging.getLogger(__name__)


__all__ = [
    "NOISE_RULE",
    "flow_cache_task",
    "main_flow_cache",
    "resolve_euler_steps",
    "snapshot_noise",
    "snapshot_noise_seed",
]


# Recorded in the metadata, so that a trajectory can be regenerated
# from the cached timestamps alone.
NOISE_RULE = (
    "noise_std * torch.randn(shape) from torch.Generator seeded with "
    "snapshot_noise_seed(noise_seed, time)"
)


FIXED_NOISE_RULE = (
    "One shared noise_std * torch.randn(shape) from a CPU generator "
    "seeded with noise_seed alone, identical at every initial time"
)


def snapshot_noise_seed(noise_seed: int, time_value: float) -> int:
    r'''
    Return the generator seed of one snapshot's initial noise.

    ``noise_seed`` and the bit pattern of the float64 timestamp are
    mixed by :class:`numpy.random.SeedSequence`, so distinct timestamps
    get unrelated seeds whatever the time units, and the noise of a
    snapshot depends on these two values only.

    Parameters
    ----------
    noise_seed : int
        Run-wide seed, non-negative.
    time_value : float
        Timestamp of the snapshot's initial condition, as cached in
        ``times``.

    Returns
    -------
    int
        Seed in ``[0, 2**63)`` for :meth:`torch.Generator.manual_seed`.

    Raises
    ------
    ValueError
        If ``noise_seed`` is negative or ``time_value`` is not finite.

    Examples
    --------
    >>> snapshot_noise_seed(1, 6.0) == snapshot_noise_seed(1, 6.0)
    True
    >>> snapshot_noise_seed(1, 6.0) == snapshot_noise_seed(1, 12.0)
    False
    '''
    value = float(time_value)
    if int(noise_seed) < 0 or not np.isfinite(value):
        raise ValueError(
            "Expected a non-negative noise_seed and a finite time, got "
            f"noise_seed={noise_seed}, time={time_value}."
        )
    bits = int(np.array([value], dtype=np.float64).view(np.uint64)[0])
    sequence = np.random.SeedSequence([int(noise_seed), bits])
    state = sequence.generate_state(1, dtype=np.uint64)
    return int(state[0]) >> 1


def snapshot_noise(
        times: object,
        shape: Sequence[int],
        noise_seed: int,
        noise_std: float = 1.0,
        fixed_noise: bool = False,
) -> torch.Tensor:
    r'''
    Draw initial noise independently by timestamp or share a single field.

    By default row ``i`` is ``noise_std * torch.randn(shape)`` drawn from a CPU
    generator seeded with :func:`snapshot_noise_seed` of ``times[i]``,
    so a snapshot gets the same noise in any batch, order or split.

    Parameters
    ----------
    times : array-like
        Timestamps of the initial conditions, ``(batch,)``.
    shape : Sequence[int]
        Shape of one snapshot's noise, ``(channels, x, y)``.
    noise_seed : int
        Run-wide seed.
    noise_std : float, optional, default = 1.0
        Standard deviation of the noise, ``sqrt(noise_variance)``.
    fixed_noise : bool
        Recreate the same field in every batch independently of time.

    Returns
    -------
    torch.Tensor
        Float32 CPU noise shaped ``(batch, *shape)``.

    Raises
    ------
    ValueError
        If a timestamp is not finite or ``noise_seed`` is negative.

    Examples
    --------
    >>> snapshot_noise([0.0, 6.0], (3, 4, 2), noise_seed=1).shape
    torch.Size([2, 3, 4, 2])
    '''
    values = torch.as_tensor(times, dtype=torch.float64).reshape(-1)
    shape = tuple(int(size) for size in shape)
    if fixed_noise:
        if int(noise_seed) < 0 or not torch.isfinite(values).all():
            raise ValueError("Expected finite timestamps and a non-negative seed")
        generator = torch.Generator(device="cpu").manual_seed(int(noise_seed))
        field = torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu")
        return (field * float(noise_std)).expand(values.numel(), *shape)
    noise = torch.empty((values.numel(), *shape), dtype=torch.float32)
    for row, value in enumerate(values.tolist()):
        generator = torch.Generator().manual_seed(
            snapshot_noise_seed(noise_seed, value)
        )
        noise[row] = torch.randn(shape, generator=generator)
    return noise * float(noise_std)


def resolve_euler_steps(
        steps: Sequence[int],
        n_steps: int,
) -> Tuple[int, ...]:
    r'''
    Return the Euler step indices to cache, counted from step 0.

    Negative indices count from the end, as in Python, so ``[0, -1]``
    selects the first and the last network call.

    Parameters
    ----------
    steps : Sequence[int]
        Requested step indices in ``[-n_steps, n_steps)``.
    n_steps : int
        Number of Euler steps of the integration.

    Returns
    -------
    Tuple[int, ...]
        Indices in ``[0, n_steps)``, strictly increasing.

    Raises
    ------
    ValueError
        If an index is out of range, or the resolved indices are empty
        or not strictly increasing.

    Examples
    --------
    >>> resolve_euler_steps([0, -1], 25)
    (0, 24)
    '''
    n_steps = int(n_steps)
    resolved = []
    for step in steps:
        step = int(step)
        if not -n_steps <= step < n_steps:
            raise ValueError(
                f"Euler step {step} is outside [-{n_steps}, {n_steps})."
            )
        resolved.append(step % n_steps)
    if not resolved or any(
            later <= earlier
            for earlier, later in zip(resolved, resolved[1:])
    ):
        raise ValueError(
            "euler_steps must be non-empty and strictly increasing, got "
            f"{list(steps)} -> {resolved}."
        )
    return tuple(resolved)


def _validate_flow_module(module: object) -> None:
    r'''
    Require the sampler attributes of a flow forecast module.

    Parameters
    ----------
    module : object
        Loaded inference module.

    Raises
    ------
    TypeError
        If ``module`` lacks ``integration_steps`` or ``noise_std``, as a
        deterministic forecast module does.

    Examples
    --------
    >>> _validate_flow_module(torch.nn.Module())  # doctest: +SKIP
    Traceback (most recent call last):
    TypeError: ...
    '''
    if not (
            hasattr(module, "integration_steps")
            and hasattr(module, "noise_std")
    ):
        raise TypeError(
            f"{type(module).__name__} is not a flow-matching module "
            "(no integration_steps/noise_std); point training_run_dir "
            "at a flow training run."
        )


def _flow_activations(
        module: torch.nn.Module,
        batch: dict,
        recorder: ActivationRecorder,
        device: torch.device,
        euler_steps: Sequence[int],
        noise_seed: int,
        fixed_noise: bool = False,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    r'''
    Integrate one batch and return the activations of the cached steps.

    The condition is built as the training module builds it
    (:func:`flow_condition_and_residual`), the noise by
    :func:`snapshot_noise`, and the integration is
    :func:`euler_trajectory`, identical to the forecast sampler.

    Parameters
    ----------
    module : torch.nn.Module
        Flow forecast module on ``device``.
    batch : dict
        Loader batch with ``module.state_key`` shaped
        ``(batch, time, var, level, x, y)`` and ``time``.
    recorder : ActivationRecorder
        Recorder on the probed block, already entered.
    device : torch.device
        Device of the module.
    euler_steps : Sequence[int]
        Resolved step indices to keep, increasing.
    noise_seed : int
        Run-wide noise seed.
    fixed_noise : bool
        Share the initial noise field across all timestamps.

    Returns
    -------
    Tuple[List[torch.Tensor], torch.Tensor]
        Block outputs ``(batch, tokens, features)``, one per entry of
        ``euler_steps``, and the float64 CPU timestamps of the initial
        conditions.

    Raises
    ------
    RuntimeError
        If the probed block was not called at a cached step.
    ValueError
        If the batch holds fewer than two time steps or a timestamp is
        not finite.

    Examples
    --------
    >>> acts, times = _flow_activations(
    ...     module, batch, recorder, device, (0, 24), noise_seed=1,
    ... )  # doctest: +SKIP
    '''
    truth = batch[module.state_key].to(device=device, dtype=torch.float32)
    cond_norm, _ = flow_condition_and_residual(module, truth)
    # The condition is the second-to-last state, so its time is the
    # last entry of the input window, as in the deterministic cache.
    times = batch["time"][:, :-1][:, -1].double().cpu()
    noise = snapshot_noise(
        times, tuple(cond_norm.shape[1:]), noise_seed, module.noise_std,
        fixed_noise=fixed_noise,
    ).to(cond_norm)
    wanted = set(euler_steps)
    captured: Dict[int, torch.Tensor] = {}

    def _on_step(
            step: int,
            pseudo_time: torch.Tensor,
            state: torch.Tensor,
    ) -> None:
        r'''Keep the block output of the call at a cached step.'''
        if step in wanted:
            captured[step] = recorder.activations

    recorder.clear()
    euler_trajectory(
        module.network, cond_norm, noise, int(module.integration_steps),
        step_callback=_on_step,
    )
    return [captured[step] for step in euler_steps], times


def _validate_raw_values(
        values: np.ndarray,
        first_index: int,
        cache_dtype: np.dtype,
) -> float:
    r'''
    Check raw activations before they are stored and return their peak.

    Parameters
    ----------
    values : np.ndarray
        Float32 activations of consecutive snapshots.
    first_index : int
        Dataset index of the first snapshot, for the messages.
    cache_dtype : np.dtype
        Storage dtype of the split.

    Returns
    -------
    float
        Largest absolute value.

    Raises
    ------
    ValueError
        If a value is not finite, or exceeds the float16 range when the
        split is stored as float16.

    Examples
    --------
    >>> _validate_raw_values(
    ...     np.array([1.0, -3.0]), 0, np.dtype(np.float16),
    ... )
    3.0
    '''
    last_index = first_index + int(values.shape[0]) - 1
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"Snapshots {first_index}-{last_index} contain non-finite "
            "activations."
        )
    peak = float(np.abs(values).max())
    if cache_dtype == np.float16 and peak > _FLOAT16_MAX:
        raise ValueError(
            f"Snapshots {first_index}-{last_index} reach "
            f"|activation|={peak:.6g}, beyond float16's "
            f"{_FLOAT16_MAX:g}; cache this split as float32."
        )
    return peak


def _write_flow_cache(
        cfg: DictConfig,
        module: torch.nn.Module,
        loader: object,
        recorder: ActivationRecorder,
        device: torch.device,
        euler_steps: Sequence[int],
        out_path: str,
) -> dict:
    r'''
    Integrate every snapshot of a loader and write the block cache.

    Parameters
    ----------
    cfg : DictConfig
        Configuration providing ``split``, ``noise_seed`` and optionally
        ``n_max_snapshots``, ``cache_dtype`` and ``log_every``.
    module : torch.nn.Module
        Flow forecast module on ``device``.
    loader : torch.utils.data.DataLoader
        Unshuffled loader over the split.
    recorder : ActivationRecorder
        Recorder on the probed block, not yet entered.
    device : torch.device
        Device of the module.
    euler_steps : Sequence[int]
        Resolved step indices, stacked in this order.
    out_path : str
        Destination ``.npy`` path.

    Returns
    -------
    dict
        ``n_cached`` snapshots per step, their ``times``, the
        ``max_abs`` raw activation and ``n_features``.

    Raises
    ------
    ValueError
        If nothing is cached or the activations cannot be stored.

    Examples
    --------
    >>> summary = _write_flow_cache(
    ...     cfg, module, loader, recorder, device, (0, 24), "val.npy",
    ... )  # doctest: +SKIP
    '''
    n_target = len(loader.dataset)
    if cfg.get("n_max_snapshots", None) is not None:
        n_target = min(n_target, int(cfg.n_max_snapshots))
    n_blocks = len(euler_steps)
    cache_dtype = np.dtype(_cache_dtype(cfg, str(cfg.split)))
    noise_seed = int(cfg.noise_seed)
    log_every = int(cfg.get("log_every", 50))
    cache = None
    times = np.zeros(n_target, dtype=np.float64)
    max_abs = 0.0
    cursor = 0
    start = time.time()
    with torch.inference_mode(), recorder:
        for number, batch in enumerate(loader, start=1):
            if cursor >= n_target:
                break
            activations, batch_times = _flow_activations(
                module, batch, recorder, device, euler_steps, noise_seed,
                fixed_noise=cfg.get("fixed_noise", False),
            )
            size = min(int(batch_times.shape[0]), n_target - cursor)
            if cache is None:
                cache = np.lib.format.open_memmap(
                    out_path,
                    mode="w+",
                    dtype=cache_dtype,
                    shape=(n_blocks * n_target, *activations[0].shape[1:]),
                )
            for block, acts in enumerate(activations):
                values = acts[:size].float().cpu().numpy()
                peak = _validate_raw_values(values, cursor, cache_dtype)
                max_abs = max(max_abs, peak)
                row = block * n_target + cursor
                cache[row:row + size] = values.astype(cache_dtype)
            times[cursor:cursor + size] = batch_times[:size].numpy()
            cursor += size
            if number % log_every == 0:
                main_logger.info(
                    "Cached %d / %d %s snapshots x %d Euler steps, %.0f s",
                    cursor, n_target, cfg.split, n_blocks,
                    time.time() - start,
                )
    if cache is None:
        raise ValueError("Cannot write an empty activation cache.")
    cache.flush()
    main_logger.info("Wrote %s as %s", out_path, cache_dtype.name)
    return {
        "n_cached": cursor,
        "times": times[:cursor],
        "max_abs": max_abs,
        "n_features": int(cache.shape[-1]),
    }


def _flow_metadata(
        cfg: DictConfig,
        module: torch.nn.Module,
        split: str,
        euler_steps: Sequence[int],
        summary: dict,
) -> dict:
    r'''
    Return the metadata arrays of one split's flow cache.

    Parameters
    ----------
    cfg : DictConfig
        Configuration providing ``layer_index``, ``noise_seed``,
        ``ckpt_path``, ``load_ema`` and ``cache_dtype``.
    module : torch.nn.Module
        Flow forecast module (``integration_steps``, ``noise_std``).
    split : str
        Cached split.
    euler_steps : Sequence[int]
        Resolved step indices, in block order.
    summary : dict
        Output of :func:`_write_flow_cache`.

    Returns
    -------
    dict
        Arrays for :func:`numpy.savez`: the strict-cache keys (zero
        ``mean``, unit ``scale``, ``normalisation_mode``,
        ``cache_values`` ``raw``, ``cache_dtype``, ``n_snapshots`` and
        ``times`` per row, ...) and the flow keys described in the
        module docstring.

    Examples
    --------
    >>> meta = _flow_metadata(
    ...     cfg, module, "val", (0, 24), summary,
    ... )  # doctest: +SKIP
    '''
    n_cached = int(summary["n_cached"])
    steps = np.asarray(euler_steps, dtype=np.int64)
    n_steps = int(module.integration_steps)
    grid = euler_time_grid(n_steps, dtype=torch.float64).numpy()
    token_lon, token_lat = token_coordinates(degrees=True)
    return {
        "mean": np.zeros(int(summary["n_features"]), dtype=np.float32),
        "scale": np.float64(1.0),
        "layer_index": np.int64(cfg.layer_index),
        "n_snapshots": np.int64(steps.size * n_cached),
        "token_lon": token_lon,
        "token_lat": token_lat,
        "times": np.tile(summary["times"], steps.size),
        "split": split,
        "ckpt_path": str(cfg.get("ckpt_path", "")),
        "load_ema": bool(cfg.get("load_ema", False)),
        "normalisation_mode": np.asarray(_SAMPLE_CENTERED_UNIT_NORM_ONLINE),
        "cache_values": np.asarray("raw"),
        "cache_dtype": np.asarray(_cache_dtype(cfg, split)),
        "cache_max_abs": np.float64(summary["max_abs"]),
        "model_kind": np.asarray("flow"),
        "euler_step": np.repeat(steps, n_cached),
        "pseudo_time": np.repeat(grid[steps], n_cached),
        "dataset_index": np.tile(
            np.arange(n_cached, dtype=np.int64), steps.size,
        ),
        "cached_euler_steps": steps,
        "cached_pseudo_times": grid[steps],
        "integration_steps": np.int64(n_steps),
        "n_dataset_snapshots": np.int64(n_cached),
        "noise_seed": np.int64(cfg.noise_seed),
        "noise_variance": np.float64(float(module.noise_std) ** 2),
        "fixed_noise": bool(cfg.get("fixed_noise", False)),
        "noise_rule": np.asarray(
            FIXED_NOISE_RULE if cfg.get("fixed_noise", False) else NOISE_RULE
        ),
    }


def _cache_flow_split(
        cfg: DictConfig,
        split: str,
        data_module: object,
        module: torch.nn.Module,
        recorder: ActivationRecorder,
        device: torch.device,
        out_dir: Path,
        euler_steps: Sequence[int],
) -> int:
    r'''
    Cache one split in place and write its metadata.

    Parameters
    ----------
    cfg : DictConfig
        Resolved configuration; its ``split`` is set to ``split``.
    split : str
        ``"train"``, ``"val"`` or ``"test"``.
    data_module : object
        Datamodule prepared with ``setup("fit")``.
    module : torch.nn.Module
        Frozen flow forecast module.
    recorder : ActivationRecorder
        Recorder on the probed block.
    device : torch.device
        Device of the module.
    out_dir : Path
        Directory of the caches.
    euler_steps : Sequence[int]
        Resolved step indices.

    Returns
    -------
    int
        Number of cached snapshots per step.

    Examples
    --------
    >>> _cache_flow_split(
    ...     cfg, "val", data_module, module, recorder, device,
    ...     Path("data/sae/layer7_flow003_strict"), (0, 24),
    ... )  # doctest: +SKIP
    1459
    '''
    with open_dict(cfg):
        cfg.split = split
    loader = _build_loader(cfg, data_module, split)
    out_path = out_dir / f"{split}.npy"
    meta_path = out_dir / f"{split}_meta.npz"
    if meta_path.exists():
        main_logger.warning("Overwriting the %s cache in %s", split, out_dir)
        meta_path.unlink()
    summary = _write_flow_cache(
        cfg, module, loader, recorder, device, euler_steps, str(out_path),
    )
    np.savez(
        meta_path,
        **_flow_metadata(cfg, module, split, euler_steps, summary),
    )
    main_logger.info(
        "Cached %d %s snapshots at Euler steps %s and wrote metadata",
        summary["n_cached"], split, list(euler_steps),
    )
    return int(summary["n_cached"])


def flow_cache_task(cfg: DictConfig) -> None:
    r'''
    Run the full flow activation-caching workflow.

    Parameters
    ----------
    cfg : DictConfig
        Script configuration composed by Hydra.

    Raises
    ------
    ValueError
        If the normalisation mode is not
        ``sample_centered_unit_norm_online``, a split or step is
        invalid, or a split yields no snapshot.
    TypeError
        If the resolved inference module is not a flow module.
    FileNotFoundError
        If the test split is requested but its store does not exist.

    Examples
    --------
    >>> flow_cache_task(cfg)  # doctest: +SKIP
    '''
    mode = _normalisation_mode(cfg)
    if mode != _SAMPLE_CENTERED_UNIT_NORM_ONLINE:
        raise ValueError(
            "The flow cache stores raw activations for "
            f"{_SAMPLE_CENTERED_UNIT_NORM_ONLINE} only, got {mode!r}."
        )
    # data, pipelines, network and inference module come from the
    # probed training run, so the cache matches its architecture.
    cfg = resolve_forecast_config(cfg)
    device = torch.device(
        cfg.device
        if cfg.get("device", None) is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    main_logger.info(f"Instantiating datamodule <{cfg.data._target_}>")
    data_module = instantiate(cfg.data)
    data_module.setup("fit")
    splits = _resolve_splits(cfg)
    # Fail before the model loads, not after hours of earlier splits.
    if "test" in splits:
        _test_store_path(data_module)
    for split in splits:
        _cache_dtype(cfg, split)

    module = _load_module(cfg).to(device)
    _validate_flow_module(module)
    euler_steps = resolve_euler_steps(
        cfg.euler_steps, module.integration_steps,
    )
    recorder = ActivationRecorder(
        module.network, layer_index=cfg.layer_index, keep_on_cpu=False,
    )
    grid = euler_time_grid(int(module.integration_steps))
    main_logger.info(
        "Probing block %d of %d at Euler steps %s of %d (t = %s), "
        "noise_std %.4g, noise_seed %d",
        recorder.layer_index,
        len(resolve_transformer_blocks(module.network)),
        list(euler_steps),
        int(module.integration_steps),
        [round(float(grid[step]), 4) for step in euler_steps],
        float(module.noise_std),
        int(cfg.noise_seed),
    )

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _validate_output_directory_mode(out_dir, mode)
    main_logger.info("Caching splits %s into %s", splits, out_dir)
    for split in splits:
        _cache_flow_split(
            cfg, split, data_module, module, recorder, device, out_dir,
            euler_steps,
        )


@hydra.main(
    version_base=None,
    config_path="../../configs/",
    config_name="sae/sae_cache_flow_strict",
)
def main_flow_cache(cfg: DictConfig) -> None:
    r'''
    Hydra entry point for flow activation caching.

    Parameters
    ----------
    cfg : DictConfig
        Configuration composed by Hydra.

    Examples
    --------
    >>> main_flow_cache()  # doctest: +SKIP
    '''
    flow_cache_task(cfg)


if __name__ == "__main__":  # pragma: no cover
    main_flow_cache()
