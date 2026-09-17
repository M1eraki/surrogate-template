#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Stage 1 of the SAE workflow: cache residual-stream activations.

This script runs a *frozen* trained model over the dataset and writes
the residual stream of one transformer block to disk.  Nothing about
the model changes: the sparse autoencoder is a side-channel decoder,
so there is no risk of the analysis altering the object of analysis.

Two passes are made over the data.

1. A short pass over ``stats_batches`` batches estimates the centring
   vector and the global scale of the probed layer.  Statistics are
   per layer by necessity: the residual stream is never renormalised
   in place by the network, so its magnitude grows with depth.
2. The full pass writes *already normalised* activations as float16.
   Normalising first is what makes float16 safe; caching raw
   activations at that precision would risk overflow in the deeper
   blocks.

Alongside the array, a metadata file records the normalisation
constants, the token centre coordinates and the timestamp of every
cached snapshot.  The timestamps matter: seasonal and latitudinal
collinearity has to be controlled when the features are later scored
against physical labels, and that is impossible to reconstruct after
the fact without re-running this script.

Examples
--------
Cache the training split at block 8 of 16::

    python -m MyModel.interpret.cache_activations layer_index=7 split=train
'''

# System modules
import logging
from pathlib import Path

# External modules
import hydra
from omegaconf import DictConfig

# Internal modules


main_logger = logging.getLogger(__name__)


def _build_loader(
        cfg: DictConfig,
        data_module: object,
        split: str,
) -> object:
    r'''
    Build a deterministic loader over one dataset split.

    Shuffling is deliberately disabled so that position ``i`` in the
    cache corresponds to dataset index ``i``.  That correspondence is
    what lets the cached timestamps be matched back to snapshots.

    Parameters
    ----------
    cfg : DictConfig
        Script configuration providing ``batch_size`` and
        ``num_workers``.
    data_module : object
        Data module already prepared with ``setup("fit")``.
    split : str
        Either ``"train"`` or ``"val"``.

    Returns
    -------
    torch.utils.data.DataLoader
        Loader yielding batches in dataset order.

    Raises
    ------
    ValueError
        If ``split`` is not a recognised split name.
    '''
    import torch
    from torch.utils.data import DataLoader

    if split not in ("train", "val"):
        raise ValueError(
            f"split must be 'train' or 'val', got {split!r}."
        )
    # The datamodule keeps its datasets private; reading them directly
    # avoids rebuilding the zarr path resolution logic here.
    dataset = (
        data_module._train_dataset
        if split == "train"
        else data_module._val_dataset
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader


def _load_module(cfg: DictConfig) -> object:
    r'''
    Instantiate the inference module and load trained weights.

    Parameters
    ----------
    cfg : DictConfig
        Script configuration providing ``inference_module``,
        ``ckpt_path`` and ``load_ema``.

    Returns
    -------
    torch.nn.Module
        Forecast module in eval mode with weights loaded.
    '''
    import torch
    from hydra.utils import instantiate

    # Reuse the project's checkpoint key handling rather than
    # duplicating the EMA remapping and compiled-prefix stripping.
    from flow_core.inference.checkpoint import (
        _prepare_checkpoint_state_dict,
    )

    main_logger.info(
        f"Instantiating <{cfg.inference_module._target_}>"
    )
    module = instantiate(cfg.inference_module)

    if cfg.get("ckpt_path", None) is not None:
        main_logger.info(f"Loading checkpoint {cfg.ckpt_path}")
        checkpoint = torch.load(
            cfg.ckpt_path,
            map_location="cpu",
            weights_only=False,
        )
        state_dict = _prepare_checkpoint_state_dict(
            checkpoint=checkpoint,
            inference_module=module,
            load_ema=cfg.get("load_ema", False),
        )
        result = module.load_state_dict(state_dict, strict=False)
        if result.missing_keys:
            main_logger.warning(
                "Missing keys: %s", result.missing_keys
            )
    else:
        main_logger.warning(
            "No ckpt_path given: probing an untrained network. This "
            "is the C1 random-model control, not a normal run."
        )

    module.eval()
    module.requires_grad_(False)
    return module


def _forward_activations(
        module: object,
        batch: dict,
        recorder: object,
        device: object,
) -> object:
    r'''
    Run one forward pass and return the probed activations.

    The input construction mirrors
    :py:meth:`SingleStateResidualTrainingModule.estimate_loss`
    exactly.  Any divergence here would make the autoencoder model a
    distribution the network never actually sees.

    Parameters
    ----------
    module : torch.nn.Module
        Forecast module holding the network and pre-pipeline.
    batch : dict
        Batch produced by the data loader.
    recorder : ActivationRecorder
        Recorder attached to the probed block.
    device : torch.device
        Device on which the forward pass runs.

    Returns
    -------
    torch.Tensor
        Activations shaped ``(batch, n_tokens, n_features)``.

    Raises
    ------
    ValueError
        If the batch carries fewer than two time steps.
    '''
    state = batch[module.state_key].to(device)
    if state.ndim < 3 or state.shape[1] < 2:
        raise ValueError(
            "Caching needs at least two time steps per sample; set "
            f"data.n_steps>=2, got shape {tuple(state.shape)}."
        )
    input_tensor = module.pre_pipeline[module.pipeline_key](
        state[:, :-1]
    )
    with recorder:
        module.network(input_tensor)
    return recorder.activations


def _estimate_stats(
        cfg: DictConfig,
        module: object,
        loader: object,
        recorder: object,
        device: object,
) -> tuple:
    r'''
    Estimate normalisation constants from a subset of batches.

    Parameters
    ----------
    cfg : DictConfig
        Script configuration providing ``stats_batches``.
    module : torch.nn.Module
        Forecast module used for the forward passes.
    loader : torch.utils.data.DataLoader
        Deterministic loader over the split.
    recorder : ActivationRecorder
        Recorder attached to the probed block.
    device : torch.device
        Device on which the forward passes run.

    Returns
    -------
    tuple
        Centring vector and scalar scale.
    '''
    import torch

    from MyModel.interpret import compute_activation_stats

    chunks = []
    for index, batch in enumerate(loader):
        if index >= cfg.stats_batches:
            break
        acts = _forward_activations(
            module, batch, recorder, device
        )
        chunks.append(
            acts.reshape(-1, acts.shape[-1]).float().cpu()
        )
    samples = torch.cat(chunks, dim=0)
    mean, scale = compute_activation_stats(samples)
    main_logger.info(
        "Estimated stats on %d vectors: |mean|=%.4f, scale=%.4f",
        samples.shape[0],
        float(mean.norm()),
        scale,
    )
    return mean, scale


def _resolve_stats(
        cfg: DictConfig,
        module: object,
        loader: object,
        recorder: object,
        device: object,
        out_dir: object,
) -> tuple:
    r'''
    Obtain normalisation constants, reusing the train cache's.

    Only the training split defines the normalised space.  Every
    other cache -- validation, and later the rollout caches -- must be
    mapped into that same space, because estimating statistics per
    cache would silently absorb exactly the distribution shift those
    caches exist to measure.

    Parameters
    ----------
    cfg : DictConfig
        Script configuration providing ``split`` and ``stats_from``.
    module : torch.nn.Module
        Forecast module used for the forward passes.
    loader : torch.utils.data.DataLoader
        Deterministic loader over the split.
    recorder : ActivationRecorder
        Recorder attached to the probed block.
    device : torch.device
        Device on which the forward passes run.
    out_dir : pathlib.Path
        Directory holding the caches for this layer.

    Returns
    -------
    tuple
        Centring vector and scalar scale.

    Raises
    ------
    FileNotFoundError
        If an explicit ``stats_from`` file does not exist.
    '''
    import numpy as np
    import torch

    stats_from = cfg.get("stats_from", "auto")

    if stats_from == "auto":
        # The training split defines the space; anything else adopts
        # it when the train metadata is already there.
        if str(cfg.split) == "train":
            stats_path = None
        else:
            candidate = out_dir / "train_meta.npz"
            stats_path = candidate if candidate.exists() else None
            if stats_path is None:
                main_logger.warning(
                    "split=%s but no train_meta.npz in %s; "
                    "estimating separate statistics. Any train/val "
                    "distribution shift will be normalised away.",
                    cfg.split,
                    out_dir,
                )
    elif stats_from in (None, ""):
        stats_path = None
    else:
        stats_path = Path(str(stats_from))
        if not stats_path.exists():
            raise FileNotFoundError(
                f"stats_from file not found: {stats_path}"
            )

    if stats_path is not None:
        metadata = np.load(stats_path)
        mean = torch.as_tensor(
            metadata["mean"], dtype=torch.float32
        )
        scale = float(metadata["scale"])
        main_logger.info(
            "Reusing stats from %s: |mean|=%.4f, scale=%.4f",
            stats_path,
            float(mean.norm()),
            scale,
        )
        return mean, scale

    return _estimate_stats(cfg, module, loader, recorder, device)


def _cache_activations(
        cfg: DictConfig,
        module: object,
        loader: object,
        recorder: object,
        device: object,
        mean: object,
        scale: float,
        out_path: str,
) -> tuple:
    r'''
    Write normalised activations and their timestamps to disk.

    Parameters
    ----------
    cfg : DictConfig
        Script configuration providing ``n_max_snapshots``.
    module : torch.nn.Module
        Forecast module used for the forward passes.
    loader : torch.utils.data.DataLoader
        Deterministic loader over the split.
    recorder : ActivationRecorder
        Recorder attached to the probed block.
    device : torch.device
        Device on which the forward passes run.
    mean : torch.Tensor
        Centring vector for the probed layer.
    scale : float
        Normalisation scale for the probed layer.
    out_path : str
        Destination ``.npy`` path for the activation cache.

    Returns
    -------
    tuple
        Number of cached snapshots and the array of cached
        timestamps.
    '''
    import numpy as np

    from MyModel.interpret import normalise_activations

    n_available = len(loader.dataset)
    n_target = n_available
    if cfg.get("n_max_snapshots", None) is not None:
        n_target = min(n_target, int(cfg.n_max_snapshots))

    cache = None
    times = np.zeros(n_target, dtype=np.float64)
    cursor = 0
    n_logged = 0
    for batch in loader:
        if cursor >= n_target:
            break
        acts = _forward_activations(
            module, batch, recorder, device
        )
        normed = normalise_activations(acts, mean.to(acts), scale)

        if cache is None:
            cache = np.lib.format.open_memmap(
                out_path,
                mode="w+",
                dtype=np.float16,
                shape=(
                    n_target,
                    normed.shape[1],
                    normed.shape[2],
                ),
            )

        size = min(normed.shape[0], n_target - cursor)
        cache[cursor:cursor + size] = (
            normed[:size].half().cpu().numpy()
        )
        # The input window is state[:, :-1], so its timestamp is the
        # last entry of the time axis restricted to that window.
        batch_times = batch["time"][:, :-1][:, -1]
        times[cursor:cursor + size] = (
            batch_times[:size].double().cpu().numpy()
        )
        cursor += size
        n_logged += 1
        if n_logged % 50 == 0:
            main_logger.info(
                "Cached %d / %d snapshots", cursor, n_target
            )

    cache.flush()
    main_logger.info("Wrote %s", out_path)
    return cursor, times[:cursor]


def cache_task(cfg: DictConfig) -> None:
    r'''
    Run the full activation-caching workflow.

    Parameters
    ----------
    cfg : DictConfig
        Script configuration composed by Hydra.
    '''
    # Imports live inside the task so that Hydra's --help and config
    # composition stay fast on shared clusters.
    import lightning.pytorch as pl
    import numpy as np
    import torch
    from hydra.utils import instantiate

    from MyModel.forecast.training_config import (
        resolve_forecast_config,
    )
    from MyModel.interpret import (
        ActivationRecorder,
        resolve_transformer_blocks,
        token_coordinates,
    )

    # Pull data / pipelines / network / inference_module straight from
    # the probed training run, so the SAE is never built against a
    # retyped architecture.
    cfg = resolve_forecast_config(cfg)
    if cfg.get("random_model", False):
        # C1 control: keep the resolved config, drop the weights.
        cfg.ckpt_path = None

    if cfg.get("seed", None) is not None:
        pl.seed_everything(cfg.seed, workers=True)
    torch.set_grad_enabled(False)

    device = torch.device(
        cfg.device
        if cfg.get("device", None) is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    main_logger.info(f"Instantiating datamodule <{cfg.data._target_}>")
    data_module = instantiate(cfg.data)
    data_module.setup("fit")
    loader = _build_loader(cfg, data_module, cfg.split)

    module = _load_module(cfg).to(device)
    recorder = ActivationRecorder(
        module.network,
        layer_index=cfg.layer_index,
        keep_on_cpu=False,
    )
    # The residual stream width printed here is what sae.n_input must
    # be set to in configs/sae/sae_train.yaml.
    main_logger.info(
        "Probing block %d of %d, residual stream width %s",
        recorder.layer_index,
        len(resolve_transformer_blocks(module.network)),
        cfg.network.get("n_features", "unknown"),
    )

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mean, scale = _resolve_stats(
        cfg, module, loader, recorder, device, out_dir
    )

    out_path = out_dir / f"{cfg.split}.npy"
    n_cached, times = _cache_activations(
        cfg, module, loader, recorder, device, mean, scale,
        str(out_path),
    )

    token_lon, token_lat = token_coordinates(degrees=True)
    np.savez(
        out_dir / f"{cfg.split}_meta.npz",
        mean=mean.cpu().numpy(),
        scale=np.float64(scale),
        layer_index=np.int64(cfg.layer_index),
        n_snapshots=np.int64(n_cached),
        token_lon=token_lon,
        token_lat=token_lat,
        times=times,
        split=str(cfg.split),
        ckpt_path=str(cfg.get("ckpt_path", "")),
        load_ema=bool(cfg.get("load_ema", False)),
    )
    main_logger.info(
        "Cached %d snapshots and wrote metadata", n_cached
    )


@hydra.main(
    version_base=None,
    config_path="../../configs/",
    config_name="sae/sae_cache",
)
def main_cache(cfg: DictConfig) -> None:
    r'''
    Hydra entry point for activation caching.

    Parameters
    ----------
    cfg : DictConfig
        Configuration composed by Hydra.
    '''
    cache_task(cfg)


if __name__ == "__main__":
    main_cache()
