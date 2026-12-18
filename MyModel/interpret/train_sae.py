#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Stage 2 of the SAE workflow: train a dictionary from the cache.

Because every sample is one token vector rather than one snapshot, a
plain shuffling loader already gives a true global shuffle over the
whole activation set.  That matters: the 512 tokens of a single
snapshot share a weather regime, and feeding them as one batch would
let that regime dominate the gradient.

The opt-in strict GraphCast mode is different: it shuffles snapshots, then
tokens within each snapshot, and yields batches that never cross a snapshot
boundary. Raw vectors, cached as float32 or float16, are normalized inside
the SAE in float32. ``precision=bf16-mixed`` (the strict preset) runs each
training step under bfloat16 autocast; validation stays float32.

Two control runs reuse this same script and the same cache, and both
are prerequisites for taking any feature interpretation seriously:

* **C1, random model.** Re-run stage 1 with ``ckpt_path=null`` and
  train on the resulting cache.  If features look equally
  interpretable, they describe the structure of the data rather than
  anything the model learned.
* **C2, frozen random dictionary.** Set ``freeze_decoder=true`` here.
  A "fake" SAE that only trains its encoder is a surprisingly strong
  baseline; a real dictionary that cannot beat it is not evidence.

With roughly 3e7 cached token vectors, several epochs are unavoidable,
so the gap between train and validation explained variance is the
quantity to watch -- dictionaries do overfit.

Metrics go to the same wandb project as ``scripts/train.py`` via the
shared ``logger`` config group, plus a local ``history.json``.  Pass
``use_logger=false`` to keep the local record only.

Examples
--------
Train the main dictionary::

    python -m MyModel.interpret.train_sae

Run the frozen-dictionary control::

    python -m MyModel.interpret.train_sae freeze_decoder=true \
        out_dir=data/sae/layer08/control_c2
'''

# System modules
import logging

# External modules
import hydra
from omegaconf import DictConfig

# Internal modules


main_logger = logging.getLogger(__name__)


_NORMALISATION_MODES = (
    "centered_mean_norm",
    "token_centered_mean_norm",
    "uncentered_rms",
    "sample_centered_unit_norm",
    "sample_centered_unit_norm_online",
)


_STRICT_MODE = "sample_centered_unit_norm_online"
_STRICT_CACHE_DTYPES = ("float32", "float16")
_PRECISIONS = ("32-true", "bf16-mixed")


def _autocast_context(precision: str, device: object) -> object:
    r'''
    Return the autocast context for one training step.

    ``bf16-mixed`` runs matrix products in bfloat16 while parameters,
    gradients and Adam state stay float32, so no gradient scaler is
    needed.  Validation never enters this context and stays float32.

    Parameters
    ----------
    precision : str
        ``"32-true"`` or ``"bf16-mixed"``.
    device : torch.device
        Device the step runs on.

    Returns
    -------
    contextlib.AbstractContextManager
        Autocast for ``bf16-mixed``, otherwise a no-op context.

    Raises
    ------
    ValueError
        If ``precision`` is not supported.
    '''
    import contextlib

    import torch

    if precision not in _PRECISIONS:
        raise ValueError(
            f"precision must be one of {_PRECISIONS}, got {precision!r}."
        )
    if precision == "32-true":
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def _validate_cache_mean_shape(
        mean: object,
        normalisation_mode: str,
        n_tokens: int,
        n_features: int,
) -> None:
    r"""Validate the cache mean against its declared normalisation mode."""
    import torch

    mode = str(normalisation_mode)
    if mode not in _NORMALISATION_MODES:
        raise ValueError(
            f"Unknown cache normalisation mode {mode!r}; expected one of "
            f"{_NORMALISATION_MODES}."
        )
    expected = (
        (int(n_tokens), int(n_features))
        if mode == "token_centered_mean_norm"
        else (int(n_features),)
    )
    actual = tuple(torch.as_tensor(mean).shape)
    if actual != expected:
        raise ValueError(
            f"{mode} requires cache mean shape {expected}, got {actual}."
        )


def _build_loader(
        cfg: DictConfig,
        cache_path: str,
        shuffle: bool,
) -> object:
    r'''
    Build a loader over a cached activation file.

    Parameters
    ----------
    cfg : DictConfig
        Script configuration providing ``batch_size``,
        ``num_workers`` and ``in_memory``.
    cache_path : str
        Path to the ``.npy`` activation cache.
    shuffle : bool
        Whether to shuffle samples.  True for training, where the
        shuffle spans every token of every snapshot.

    Returns
    -------
    torch.utils.data.DataLoader
        Loader yielding batches shaped ``(batch_size, n_features)``.
    '''
    from torch.utils.data import DataLoader

    from MyModel.interpret import (
        CachedActivationDataset,
        SnapshotActivationBatchStream,
    )

    if str(cfg.get("normalisation_mode", "")) == _STRICT_MODE:
        dataset = SnapshotActivationBatchStream(
            cache_path,
            batch_size=int(cfg.batch_size),
            shuffle=shuffle,
            seed=int(cfg.get("seed", 0) or 0),
            in_memory=bool(cfg.get("in_memory", False)),
        )
        main_logger.info(
            "Loaded strict stream %s: %d snapshots x %d tokens, dim %d",
            cache_path,
            dataset.n_snapshots,
            dataset.n_tokens,
            dataset.n_features,
        )
        return DataLoader(
            dataset,
            batch_size=None,
            num_workers=int(cfg.num_workers),
        )

    dataset = CachedActivationDataset(
        cache_path,
        in_memory=cfg.get("in_memory", False),
    )
    main_logger.info(
        "Loaded %s: %d snapshots x %d tokens = %d vectors of dim %d",
        cache_path,
        dataset.n_snapshots,
        dataset.n_tokens,
        len(dataset),
        dataset.n_features,
    )
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        num_workers=cfg.num_workers,
    )


def _build_val_loader(
        cfg: DictConfig,
        cache_path: str,
) -> object:
    r'''
    Build a loader over a fixed, representative validation subset.

    Evaluation consumes only ``val_batches`` batches.  Reading them
    sequentially would measure the metric on the first few hundred
    snapshots -- one narrow seasonal window -- which is a poor proxy
    for the validation period and distorts the train/val gap that
    drives the overfitting decision.  A seeded random subset spanning
    the whole cache fixes that while staying identical across
    evaluations, so successive gap values are comparable.

    The subset is small, so it is read through the memory map rather
    than held in RAM: the training cache already claims most of it.

    Parameters
    ----------
    cfg : DictConfig
        Script configuration providing ``batch_size``,
        ``val_batches``, ``num_workers`` and ``seed``.
    cache_path : str
        Path to the ``.npy`` validation cache.

    Returns
    -------
    torch.utils.data.DataLoader
        Loader over the fixed validation subset.
    '''
    import numpy as np
    from torch.utils.data import DataLoader, Subset

    from MyModel.interpret import CachedActivationDataset

    dataset = CachedActivationDataset(cache_path, in_memory=False)
    n_eval = min(
        int(cfg.val_batches) * int(cfg.batch_size),
        len(dataset),
    )
    rng = np.random.default_rng(int(cfg.get("seed", 0) or 0))
    indices = rng.choice(len(dataset), size=n_eval, replace=False)
    # Sorting costs nothing and keeps the memory-mapped reads roughly
    # in file order.
    indices.sort()
    main_logger.info(
        "Validation subset: %d of %d vectors from %s",
        n_eval,
        len(dataset),
        cache_path,
    )
    return DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=cfg.num_workers,
    )


def _build_logger(cfg: DictConfig) -> object:
    r'''
    Instantiate the experiment logger, if one is configured.

    Reuses the same ``logger`` config group as ``scripts/train.py`` so
    that dictionary runs land in the same wandb project as the model
    runs they analyse.  ``WandbLogger.log_metrics`` works outside a
    Lightning ``Trainer``, so the plain training loop below can drive
    it directly.

    Logging is switched off with ``use_logger=false`` rather than by
    deleting the config group: ``logger`` is a Hydra group, so
    ``logger=null`` is rejected during defaults resolution, and
    ``~logger`` still leaves the tag block defined in the config body
    behind.  A plain boolean avoids both traps.

    Parameters
    ----------
    cfg : DictConfig
        Script configuration, optionally holding a ``logger`` group
        and a ``use_logger`` switch.

    Returns
    -------
    object or None
        Instantiated logger, or None when logging is disabled.
    '''
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    if not cfg.get("use_logger", True):
        main_logger.info("use_logger=false; using history.json only")
        return None
    # A logger block without _target_ cannot be instantiated; treat it
    # as "no logger" instead of failing later on the first log call.
    if OmegaConf.select(cfg, "logger._target_") is None:
        main_logger.info("No logger target; using history.json only")
        return None
    try:
        return instantiate(cfg.logger)
    except Exception:
        # Mirrors scripts/train.py: fall back to offline mode when
        # the cluster has no outbound network access.
        main_logger.warning("Logger init failed; falling back offline")
        return instantiate(
            cfg.logger,
            mode="offline",
            offline=True,
            log_model=False,
        )


def _infinite_batches(loader: object) -> object:
    r'''
    Yield batches forever, restarting the loader at each epoch.

    Parameters
    ----------
    loader : torch.utils.data.DataLoader
        Loader to cycle over.

    Yields
    ------
    torch.Tensor
        Successive batches of activation vectors.
    '''
    while True:
        for batch in loader:
            yield batch


def _build_scheduler(
        optimiser: object,
        cfg: DictConfig,
) -> object:
    r'''
    Build a linear warmup followed by cosine decay to ``min_lr``.

    The learning rate rises linearly from ``start_lr`` (default
    ``lr / warmup_steps``) to
    ``lr`` over the first ``warmup_steps`` steps, then follows half a
    cosine from ``lr`` down to ``min_lr`` at the last step.

    Parameters
    ----------
    optimiser : torch.optim.Optimizer
        Optimiser whose learning rate is scheduled.
    cfg : DictConfig
        Script configuration providing ``lr``, ``min_lr``,
        ``warmup_steps`` and ``total_steps``.

    Returns
    -------
    torch.optim.lr_scheduler.LambdaLR
        Scheduler multiplying the base rate ``lr``.

    Raises
    ------
    ValueError
        If the start or minimum rate falls outside [0, lr], or the
        requested warmup has too few steps for two distinct rates.
    '''
    import math

    import torch

    warmup = max(1, int(cfg.warmup_steps))
    total = max(warmup + 1, int(cfg.total_steps))
    base_lr = float(cfg.lr)
    min_lr = float(cfg.get("min_lr", 0.0))
    if not 0.0 <= min_lr <= base_lr:
        raise ValueError(
            f"min_lr={min_lr} must lie in [0, lr={base_lr}]."
        )
    start = cfg.get("start_lr", None)
    if start is not None:
        start = float(start)
        if not 0.0 <= start <= base_lr:
            raise ValueError(f"start_lr={start} must lie in [0, lr={base_lr}].")
        if warmup < 2 and start != base_lr:
            raise ValueError("A distinct start_lr requires warmup_steps >= 2.")
    # LambdaLR scales the base rate, so the floor is expressed as a
    # fraction of it. The sweep overrides lr per dictionary size, and
    # an absolute min_lr keeps the same floor for every grid point.
    floor = min_lr / base_lr if base_lr > 0.0 else 0.0

    def _lr_lambda(step: int) -> float:
        r'''
        Compute the learning-rate multiplier for one step.

        Parameters
        ----------
        step : int
            Current optimisation step.

        Returns
        -------
        float
            Multiplier applied to the base learning rate.
        '''
        if step < warmup:
            if start is not None and warmup > 1 and base_lr > 0:
                fraction = step / (warmup - 1)
                return (1.0 - fraction) * (start / base_lr) + fraction
            return float(step + 1) / float(warmup)
        # The last step (total - 1) lands exactly on min_lr.
        span = max(1, total - 1 - warmup)
        progress = float(step - warmup) / float(span)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return floor + (1.0 - floor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(
        optimiser, lr_lambda=_lr_lambda
    )


def _evaluate(
        sae: object,
        loader: object,
        device: object,
        max_batches: int,
) -> dict:
    r'''
    Measure reconstruction quality on held-out activations.

    Parameters
    ----------
    sae : TopKSAE
        Dictionary being evaluated.
    loader : torch.utils.data.DataLoader
        Loader over the validation cache.
    device : torch.device
        Device on which evaluation runs.
    max_batches : int
        Maximum number of batches to consume.

    Returns
    -------
    dict
        Mean ``recon_loss`` and ``explained_var`` over the batches.
    '''
    import torch

    from MyModel.interpret import estimate_sae_loss

    was_training = sae.training
    sae.eval()
    totals = {"recon_loss": 0.0, "explained_var": 0.0}
    n_batches = 0
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if index >= max_batches:
                break
            batch = batch.to(device)
            # A very large dead-step threshold keeps the auxiliary
            # term inactive during evaluation.
            _, metrics = estimate_sae_loss(
                sae,
                batch,
                step=0,
                dead_after_steps=2 ** 30,
                update_activity=False,
            )
            totals["recon_loss"] += metrics["recon_loss"]
            totals["explained_var"] += metrics["explained_var"]
            n_batches += 1
    if was_training:
        sae.train()
    if n_batches == 0:
        return {"recon_loss": float("nan"),
                "explained_var": float("nan")}
    return {
        key: value / n_batches for key, value in totals.items()
    }


def _validate_strict_cache_contract(
        cache_path: object,
        meta_path: object,
) -> None:
    r"""Require raw arrays whose dtype matches their strict metadata.

    The cache may be float32 or float16; the array on disk must be the
    dtype its metadata declares, which also catches a split whose array
    was being rewritten when a caching run stopped.
    """
    from pathlib import Path

    import numpy as np

    metadata_path = Path(str(meta_path))
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Strict GraphCast cache metadata not found: {metadata_path}."
        )
    with np.load(metadata_path, allow_pickle=False) as metadata:
        required = {
            "normalisation_mode": _STRICT_MODE,
            "cache_values": "raw",
        }
        for key in ("cache_dtype", *required):
            if key not in metadata.files:
                raise ValueError(
                    f"Strict GraphCast metadata {metadata_path} is "
                    f"missing {key!r}."
                )
        declared = str(metadata["cache_dtype"].item())
        for key, expected in required.items():
            actual = str(metadata[key].item())
            if actual != expected:
                raise ValueError(
                    f"Strict GraphCast metadata {key} must be "
                    f"{expected!r}, got {actual!r}."
                )
    if declared not in _STRICT_CACHE_DTYPES:
        raise ValueError(
            f"Strict GraphCast metadata cache_dtype must be one of "
            f"{_STRICT_CACHE_DTYPES}, got {declared!r}."
        )
    array = np.load(str(cache_path), mmap_mode="r")
    if array.dtype != np.dtype(declared):
        raise ValueError(
            f"Strict GraphCast cache {cache_path} is {array.dtype}, but "
            f"its metadata declares {declared}."
        )


def _checkpoint_payload(
        sae: object,
        cfg: DictConfig,
        freeze_decoder: bool,
        cache_meta_path: object,
        normalisation_mode: str,
        checkpoint_kind: str,
        training_step: int,
        best_step: object,
        best_val_recon_loss: object,
        precision: str = "32-true",
        cache_dtype: str = "",
) -> dict:
    r"""Build the self-describing SAE checkpoint payload."""
    return {
        "precision": str(precision),
        "cache_dtype": str(cache_dtype),
        "state_dict": sae.state_dict(),
        "n_input": sae.n_input,
        "n_dict": sae.n_dict,
        "k": sae.k,
        "k_aux": sae.k_aux,
        "aux_alpha": sae.aux_alpha,
        "freeze_decoder": bool(freeze_decoder),
        "cache_path": str(cfg.cache_path),
        "cache_meta_path": str(cache_meta_path),
        "normalisation_mode": str(normalisation_mode),
        "encoder_bias": sae.encoder_bias,
        "unit_norm_decoder": sae.unit_norm_decoder,
        "dead_after_samples": sae.dead_after_samples,
        "checkpoint_kind": str(checkpoint_kind),
        "training_step": int(training_step),
        "best_step": (
            None if best_step is None else int(best_step)
        ),
        "best_val_recon_loss": (
            None
            if best_val_recon_loss is None
            else float(best_val_recon_loss)
        ),
    }


def train_task(cfg: DictConfig) -> None:
    r'''
    Train one sparse autoencoder from a cached activation file.

    Parameters
    ----------
    cfg : DictConfig
        Script configuration composed by Hydra.
    '''
    import json
    from pathlib import Path

    import lightning.pytorch as pl
    import numpy as np
    import torch

    from MyModel.interpret import (
        TopKSAE,
        estimate_sae_loss,
        initialise_sae,
        remove_parallel_gradient,
        renormalise_decoder,
    )

    if cfg.get("seed", None) is not None:
        pl.seed_everything(cfg.seed, workers=True)

    device = torch.device(
        cfg.device
        if cfg.get("device", None) is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    precision = str(cfg.get("precision", "32-true"))
    # Rejects an unknown precision before any cache is read.
    _autocast_context(precision, device)

    cache_meta_path = Path(str(cfg.cache_meta_path))
    if not cache_meta_path.exists():
        raise FileNotFoundError(
            f"Training-cache metadata not found: {cache_meta_path}. "
            "SAE training requires the mean, scale and normalisation "
            "mode belonging to its cache."
        )
    with np.load(cache_meta_path, allow_pickle=False) as metadata:
        cache_mean = torch.as_tensor(
            metadata["mean"], dtype=torch.float32,
        )
        cache_scale = float(metadata["scale"])
        normalisation_mode = (
            str(metadata["normalisation_mode"].item())
            if "normalisation_mode" in metadata.files
            else "centered_mean_norm"
        )
        cache_dtype = (
            str(metadata["cache_dtype"].item())
            if "cache_dtype" in metadata.files
            else ""
        )
    expected_mode = cfg.get("normalisation_mode", normalisation_mode)
    if expected_mode != normalisation_mode:
        raise ValueError(
            f"Requested {expected_mode!r}, but cache uses "
            f"{normalisation_mode!r}. Select a matching cache."
        )
    if normalisation_mode in {
        "sample_centered_unit_norm",
        _STRICT_MODE,
    }:
        if not torch.equal(cache_mean, torch.zeros_like(cache_mean)):
            raise ValueError("Sample-normalized cache needs zero mean marker.")
        if cache_scale != 1.0:
            raise ValueError(
                "Sample-normalized cache needs unit scale marker."
            )
        if normalisation_mode == _STRICT_MODE:
            _validate_strict_cache_contract(
                cfg.cache_path, cache_meta_path,
            )
        if cfg.get("val_cache_path", None) is not None:
            val_path = Path(str(cfg.val_cache_path))
            val_meta = val_path.with_name(f"{val_path.stem}_meta.npz")
            with np.load(val_meta, allow_pickle=False) as metadata:
                if str(metadata["normalisation_mode"].item()) != expected_mode:
                    raise ValueError("Validation normalization must match.")
            if normalisation_mode == _STRICT_MODE:
                _validate_strict_cache_contract(val_path, val_meta)
    main_logger.info(
        "Training-cache normalisation: %s from %s",
        normalisation_mode,
        cache_meta_path,
    )
    main_logger.info(
        "Cache dtype %s, training precision %s",
        cache_dtype or "unrecorded",
        precision,
    )

    train_loader = _build_loader(cfg, cfg.cache_path, shuffle=True)
    val_loader = None
    if cfg.get("val_cache_path", None) is not None:
        val_loader = _build_val_loader(cfg, cfg.val_cache_path)

    # Catch a width mismatch here rather than as an opaque matmul
    # error thousands of steps in. Network widths differ between runs
    # (det_train_001 is 1024 wide, det_train_003 is 1152), and the
    # cache is the authority on what was actually probed.
    cache_width = train_loader.dataset.n_features
    if int(cfg.sae.n_input) != cache_width:
        raise ValueError(
            f"sae.n_input={cfg.sae.n_input} does not match the "
            f"cached residual stream width {cache_width}. Set "
            f"sae.n_input={cache_width}."
        )
    _validate_cache_mean_shape(
        cache_mean,
        normalisation_mode=normalisation_mode,
        n_tokens=train_loader.dataset.n_tokens,
        n_features=cache_width,
    )

    sae = TopKSAE(
        n_input=cfg.sae.n_input,
        n_dict=cfg.sae.n_dict,
        k=cfg.sae.k,
        k_aux=cfg.sae.k_aux,
        aux_alpha=cfg.sae.aux_alpha,
        encoder_bias=cfg.sae.get("encoder_bias", True),
        unit_norm_decoder=cfg.sae.get("unit_norm_decoder", False),
        dead_after_samples=cfg.sae.get("dead_after_samples", None),
        normalisation_mode=normalisation_mode,
    )
    generator = None
    if cfg.get("seed", None) is not None:
        generator = torch.Generator().manual_seed(int(cfg.seed))
    initialise_sae(sae, generator=generator)
    # Legacy batches are already normalised; strict batches are raw and
    # normalised inside forward(). The buffers keep every checkpoint
    # self-describing for later analysis and substitution.
    sae.set_normalisation(cache_mean, cache_scale)

    freeze_decoder = bool(cfg.get("freeze_decoder", False))
    if freeze_decoder:
        # C2 control: the dictionary stays at its random
        # initialisation and only the encoder learns to use it.
        sae.w_dec.requires_grad_(False)
        main_logger.warning(
            "freeze_decoder=true: running the C2 frozen random "
            "dictionary control, not a normal dictionary."
        )
    sae = sae.to(device)
    sae.train()

    betas = tuple(float(value) for value in cfg.betas)
    optimiser = torch.optim.Adam(
        [p for p in sae.parameters() if p.requires_grad],
        lr=float(cfg.lr),
        betas=betas,
        eps=float(cfg.eps),
        weight_decay=float(cfg.weight_decay),
    )
    scheduler = _build_scheduler(optimiser, cfg)
    grad_clip = cfg.get("grad_clip", None)

    run_logger = _build_logger(cfg)
    if run_logger is not None:
        run_logger.log_hyperparams(
            {
                "layer_index": cfg.get("layer_index", None),
                "n_input": sae.n_input,
                "n_dict": sae.n_dict,
                "expansion": sae.n_dict / sae.n_input,
                "k": sae.k,
                "k_aux": sae.k_aux,
                "aux_alpha": sae.aux_alpha,
                "freeze_decoder": freeze_decoder,
                "batch_size": int(cfg.batch_size),
                "lr": float(cfg.lr),
                "start_lr": float(optimiser.param_groups[0]["lr"]),
                "betas": list(betas),
                "eps": float(cfg.eps),
                "weight_decay": float(cfg.weight_decay),
                "grad_clip": grad_clip,
                "total_steps": int(cfg.total_steps),
                "warmup_steps": int(cfg.warmup_steps),
                "lr_schedule": "linear_warmup_cosine",
                "min_lr": float(cfg.get("min_lr", 0.0)),
                "dead_after_steps": int(cfg.dead_after_steps),
                "dead_after_samples": sae.dead_after_samples,
                "encoder_bias": sae.encoder_bias,
                "unit_norm_decoder": sae.unit_norm_decoder,
                "cache_path": str(cfg.cache_path),
                "cache_meta_path": str(cache_meta_path),
                "normalisation_mode": normalisation_mode,
                "cache_dtype": cache_dtype,
                "precision": precision,
            }
        )

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_val_recon_loss = None
    best_step = None
    batches = _infinite_batches(train_loader)
    last_step = int(cfg.total_steps) - 1
    for step in range(int(cfg.total_steps)):
        # The rate this step actually uses. Reading it after
        # scheduler.step() would report the next step's rate instead.
        learning_rate = float(optimiser.param_groups[0]["lr"])
        # float16 caches arrive as float32 batches from the loaders.
        batch = next(batches).to(device, non_blocking=True)
        # Only the forward pass and loss run under autocast; backward,
        # clipping, the Adam step and decoder renormalisation act on
        # the float32 parameters.
        with _autocast_context(precision, device):
            loss, metrics = estimate_sae_loss(
                sae,
                batch,
                step=step,
                dead_after_steps=int(cfg.dead_after_steps),
            )

        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        if not freeze_decoder:
            # The radial part of the decoder gradient is undone by
            # the reprojection below, so removing it first keeps
            # Adam's moment estimates meaningful.
            remove_parallel_gradient(sae)
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(
                sae.parameters(), float(grad_clip)
            )
        optimiser.step()
        if not freeze_decoder:
            renormalise_decoder(sae)
        scheduler.step()

        # The final step is always logged, so the end of the schedule
        # (min_lr) is visible in the record.
        if step % int(cfg.log_every) == 0 or step == last_step:
            main_logger.info(
                "step %6d | loss %.4f | ev %.4f | L0 %.1f | "
                "dead %.3f | lr %.2e",
                step,
                float(loss.detach()),
                metrics["explained_var"],
                metrics["l0"],
                metrics["dead_frac"],
                learning_rate,
            )
            history.append(
                {"step": step, "lr": learning_rate, **metrics}
            )
            if run_logger is not None:
                run_logger.log_metrics(
                    {
                        "train/loss": float(loss.detach()),
                        "train/recon_loss": metrics["recon_loss"],
                        "train/explained_var":
                            metrics["explained_var"],
                        "train/dead_frac": metrics["dead_frac"],
                        "train/l0": metrics["l0"],
                        "train/lr": learning_rate,
                    },
                    step=step,
                )

        if (
            val_loader is not None
            and step > 0
            and step % int(cfg.val_every) == 0
        ):
            val_metrics = _evaluate(
                sae, val_loader, device, int(cfg.val_batches)
            )
            # The gap is the quantity to watch: with only ~3e7 cached
            # vectors the run makes many passes, and dictionaries do
            # overfit.
            gap = (
                metrics["explained_var"]
                - val_metrics["explained_var"]
            )
            main_logger.info(
                "step %6d | VAL ev %.4f | train-val gap %.4f",
                step,
                val_metrics["explained_var"],
                gap,
            )
            val_recon_loss = float(val_metrics["recon_loss"])
            improved = (
                np.isfinite(val_recon_loss)
                and (
                    best_val_recon_loss is None
                    or val_recon_loss < best_val_recon_loss
                )
            )
            if improved:
                best_val_recon_loss = val_recon_loss
                best_step = step
                torch.save(
                    _checkpoint_payload(
                        sae=sae,
                        cfg=cfg,
                        freeze_decoder=freeze_decoder,
                        cache_meta_path=cache_meta_path,
                        normalisation_mode=normalisation_mode,
                        checkpoint_kind="best_val_recon_loss",
                        training_step=step,
                        best_step=best_step,
                        best_val_recon_loss=best_val_recon_loss,
                        precision=precision,
                        cache_dtype=cache_dtype,
                    ),
                    out_dir / "sae_best.pt",
                )
                main_logger.info(
                    "Saved new best dictionary at step %d: "
                    "val recon_loss %.6f",
                    step,
                    best_val_recon_loss,
                )
            history.append(
                {
                    "step": step,
                    "val_recon_loss": val_recon_loss,
                    "val_explained_var":
                        val_metrics["explained_var"],
                    "best_val_recon_loss": best_val_recon_loss,
                    "is_best": improved,
                }
            )
            if run_logger is not None:
                logged_val_metrics = {
                    "val/recon_loss": val_recon_loss,
                    "val/explained_var":
                        val_metrics["explained_var"],
                    "val/train_val_gap": gap,
                }
                if best_val_recon_loss is not None:
                    logged_val_metrics["val/best_recon_loss"] = (
                        best_val_recon_loss
                    )
                run_logger.log_metrics(
                    logged_val_metrics,
                    step=step,
                )

    torch.save(
        _checkpoint_payload(
            sae=sae,
            cfg=cfg,
            freeze_decoder=freeze_decoder,
            cache_meta_path=cache_meta_path,
            normalisation_mode=normalisation_mode,
            checkpoint_kind="final",
            training_step=last_step,
            best_step=best_step,
            best_val_recon_loss=best_val_recon_loss,
            precision=precision,
            cache_dtype=cache_dtype,
        ),
        out_dir / "sae.pt",
    )
    with open(out_dir / "history.json", "w") as handle:
        json.dump(history, handle, indent=2)
    main_logger.info("Saved dictionary to %s", out_dir / "sae.pt")

    if run_logger is not None:
        run_logger.finalize("success")


@hydra.main(
    version_base=None,
    config_path="../../configs/",
    config_name="sae/sae_train",
)
def main_train_sae(cfg: DictConfig) -> None:
    r'''
    Hydra entry point for sparse-autoencoder training.

    Parameters
    ----------
    cfg : DictConfig
        Configuration composed by Hydra.
    '''
    train_task(cfg)


if __name__ == "__main__":
    main_train_sae()
