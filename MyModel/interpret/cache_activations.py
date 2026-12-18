#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Stage 1 of the SAE workflow: cache residual-stream activations.

This script runs a *frozen* trained model over the dataset and writes
the residual stream of one transformer block to disk.  Nothing about
the model changes: the sparse autoencoder is a side-channel decoder,
so there is no risk of the analysis altering the object of analysis.

With the default ``centered_mean_norm`` normalisation, the training
split is traversed three times.

1. A full pass over every training snapshot estimates the centring
   vector of the probed layer.
2. A second full pass estimates the global scale around that fixed
   centre. Statistics are per layer by necessity: the residual stream
   is never renormalised in place by the network, so its magnitude
   grows with depth.
3. The final pass writes *already normalised* activations as float16.
   Normalising first is what makes float16 safe; caching raw
   activations at that precision would risk overflow in the deeper
   blocks.

The optional ``token_centered_mean_norm`` mode subtracts a separate
``(token, feature)`` training mean before applying the centred scalar rule.
The optional ``uncentered_rms`` mode leaves the activation origin unchanged
and chooses one scalar so that
``E[||activation||_2^2] = n_features``.  It needs one statistics pass
and one cache-writing pass.  The default remains the centred mode so
existing commands, caches and dictionaries keep their prior meaning.

The strict sample_centered_unit_norm_online mode instead writes raw
activations, as float32 or float16 per split (``cache_dtype``). Its SAE
applies per-vector normalization online, so this cache is isolated from
every normalized float16 cache.

One run caches every split listed in ``splits`` (an explicit ``split``
caches that one only), with the model loaded once. Existing caches are
overwritten in place; a split's metadata is removed before its array is
rewritten, so an interrupted split cannot be mistaken for a complete one.

Validation and test caches skip the statistics passes and must reuse
training metadata, so every split occupies the same activation space.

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


_CENTERED_MEAN_NORM = "centered_mean_norm"
_TOKEN_CENTERED_MEAN_NORM = "token_centered_mean_norm"
_UNCENTERED_RMS = "uncentered_rms"
_SAMPLE_CENTERED_UNIT_NORM = "sample_centered_unit_norm"
_SAMPLE_CENTERED_UNIT_NORM_ONLINE = "sample_centered_unit_norm_online"
_NORMALISATION_MODES = (
    _CENTERED_MEAN_NORM,
    _TOKEN_CENTERED_MEAN_NORM,
    _UNCENTERED_RMS,
    _SAMPLE_CENTERED_UNIT_NORM,
    _SAMPLE_CENTERED_UNIT_NORM_ONLINE,
)
_SPLITS = ("train", "val", "test")
_RAW_CACHE_DTYPES = ("float32", "float16")
# Largest finite float16 value; raw activations beyond it would become inf.
_FLOAT16_MAX = 65504.0


def _normalisation_mode(cfg: DictConfig) -> str:
    r'''Return and validate the requested activation normalisation.'''
    mode = str(cfg.get(
        "normalisation_mode", _CENTERED_MEAN_NORM,
    ))
    if mode not in _NORMALISATION_MODES:
        raise ValueError(
            f"normalisation_mode must be one of "
            f"{_NORMALISATION_MODES}, got {mode!r}."
        )
    return mode


def _cache_dtype(cfg: DictConfig, split: str) -> str:
    r'''
    Return the storage dtype of one split's cache.

    Normalised modes always store float16: their unit-scale vectors are
    safe at that precision.  Strict online caches store raw activations,
    as float32 by default or as configured per split, e.g.
    ``{train: float16, val: float16, test: float32}``.

    Parameters
    ----------
    cfg : DictConfig
        Configuration optionally holding ``cache_dtype``, either one
        dtype name or a mapping from split to dtype name.
    split : str
        Split being cached.

    Returns
    -------
    str
        ``"float32"`` or ``"float16"``.

    Raises
    ------
    ValueError
        If a dtype is requested that the mode cannot store.
    '''
    mode = _normalisation_mode(cfg)
    requested = cfg.get("cache_dtype", None)
    if isinstance(requested, (dict, DictConfig)):
        requested = requested.get(split, None)
    if mode != _SAMPLE_CENTERED_UNIT_NORM_ONLINE:
        if requested not in (None, "float16"):
            raise ValueError(
                f"{mode} caches normalised vectors as float16; "
                f"cache_dtype={requested!r} applies only to "
                f"{_SAMPLE_CENTERED_UNIT_NORM_ONLINE}."
            )
        return "float16"
    requested = "float32" if requested is None else str(requested)
    if requested not in _RAW_CACHE_DTYPES:
        raise ValueError(
            f"cache_dtype for split={split} must be one of "
            f"{_RAW_CACHE_DTYPES}, got {requested!r}."
        )
    return requested


def _resolve_splits(cfg: DictConfig) -> list:
    r'''
    Return the splits one run caches, in a valid processing order.

    An explicit ``split`` caches that split only; otherwise every entry
    of ``splits`` is cached.  Modes with dataset statistics process the
    training split first, because the others reuse its metadata.

    Parameters
    ----------
    cfg : DictConfig
        Configuration providing ``split`` and/or ``splits``.

    Returns
    -------
    list
        Split names.

    Raises
    ------
    ValueError
        If no split is given, or a split is unknown or repeated.
    '''
    if cfg.get("split", None) is not None:
        splits = [str(cfg.split)]
    else:
        splits = [str(name) for name in (cfg.get("splits", None) or [])]
    if not splits:
        raise ValueError("Set split=<name> or splits=[train, val, test].")
    unknown = [name for name in splits if name not in _SPLITS]
    if unknown:
        raise ValueError(
            f"Unknown split(s) {unknown}; expected entries of {_SPLITS}."
        )
    if len(set(splits)) != len(splits):
        raise ValueError(f"splits contains duplicates: {splits}.")
    if _normalisation_mode(cfg) not in {
        _SAMPLE_CENTERED_UNIT_NORM,
        _SAMPLE_CENTERED_UNIT_NORM_ONLINE,
    }:
        splits.sort(key=lambda name: name != "train")
    return splits


def _validate_output_directory_mode(
        out_dir: object,
        requested_mode: str,
) -> None:
    r'''Refuse to mix caches from different normalisation modes.'''
    import numpy as np

    directory = Path(out_dir)
    for meta_path in sorted(directory.glob("*_meta.npz")):
        with np.load(meta_path, allow_pickle=False) as metadata:
            stored_mode = (
                str(metadata["normalisation_mode"].item())
                if "normalisation_mode" in metadata.files
                else _CENTERED_MEAN_NORM
            )
        if stored_mode != requested_mode:
            raise ValueError(
                f"Output directory {directory} already contains "
                f"{meta_path.name} with normalisation mode "
                f"{stored_mode!r}, but this run requests "
                f"{requested_mode!r}. Use a separate out_dir so "
                "existing caches and trained SAEs remain unchanged."
            )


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
        ``"train"``, ``"val"`` or ``"test"``.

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

    if split not in ("train", "val", "test"):
        raise ValueError(
            f"split must be 'train', 'val' or 'test', got {split!r}."
        )
    if split == "test":
        dataset = _build_test_dataset(data_module)
    else:
        # The datamodule keeps its datasets private; reading them
        # directly avoids rebuilding the zarr path resolution here.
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


def _test_store_path(data_module: object) -> str:
    r'''
    Locate the test store the datamodule configures.

    Parameters
    ----------
    data_module : MyModelTrainDataModule
        Datamodule instantiated from the run's data configuration.

    Returns
    -------
    str
        Existing path of the test store.

    Raises
    ------
    ValueError
        If no test path is configured.
    FileNotFoundError
        If the configured test store does not exist.
    '''
    path = getattr(data_module, "test_path", None)
    if not path:
        # Falls back to <data_path>/test.zarr, the convention the
        # datamodule uses for any split without an explicit path.
        path = data_module._resolve_split_path("test")
    if not path:
        raise ValueError(
            "No test split is configured; set data.test_path in the "
            "data config to cache the test period."
        )
    if not Path(str(path)).exists():
        raise FileNotFoundError(f"Test store not found: {path}")
    return str(path)


def _build_test_dataset(data_module: object) -> object:
    r'''
    Build the test dataset the datamodule configures but never creates.

    ``MyModelTrainDataModule.setup`` handles the ``fit`` and
    ``validate`` stages only, so ``test_path`` is stored and never
    turned into a dataset.  Rather than adding a stage to a class the
    training runs depend on, the dataset is constructed here with the
    datamodule's own settings, exactly as ``setup`` does for the other
    two splits: the variables, auxiliary fields and step geometry come
    from the same configuration, so a test cache differs from a
    training cache only in which years it covers.

    Parameters
    ----------
    data_module : MyModelTrainDataModule
        Datamodule instantiated from the run's data configuration.

    Returns
    -------
    TrainDataset
        Dataset over the test split.

    Raises
    ------
    ValueError
        If no test path is configured.
    FileNotFoundError
        If the configured test store does not exist.
    '''
    path = _test_store_path(data_module)
    main_logger.info("Test split from %s", path)
    return data_module.dataset_class(
        path,
        state_variables=data_module.state_variables,
        forcing_variables=data_module.forcing_variables,
        auxiliary_path=data_module.auxiliary_path,
        auxiliary_variables=data_module.auxiliary_variables,
        n_steps=data_module.n_steps,
        n_step_size=data_module.n_step_size,
    )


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
        module: object,
        loader: object,
        recorder: object,
        device: object,
        normalisation_mode: str = _CENTERED_MEAN_NORM,
) -> tuple:
    r'''
    Estimate normalisation constants from the complete loader.

    ``centered_mean_norm`` first estimates the feature mean, then
    chooses a scalar satisfying
    ``E||scale * (activation - mean)||_2 = sqrt(n_features)``.
    ``token_centered_mean_norm`` estimates one feature mean per token
    position over snapshots, then applies the centred scalar rule over all
    snapshot-token vectors. ``uncentered_rms`` uses a zero mean and one pass
    to choose a scalar satisfying
    ``E||scale * activation||_2^2 = n_features``.

    Parameters
    ----------
    module : torch.nn.Module
        Forecast module used for the forward passes.
    loader : torch.utils.data.DataLoader
        Deterministic loader over the training split.
    recorder : ActivationRecorder
        Recorder attached to the probed block.
    device : torch.device
        Device on which the forward passes run.
    normalisation_mode : str, optional
        ``centered_mean_norm``, ``token_centered_mean_norm`` or
        ``uncentered_rms``.

    Returns
    -------
    tuple
        Centring vector and scalar scale.

    Raises
    ------
    ValueError
        If the mode is unknown, the loader is empty, activation widths
        change between batches, the centred passes see different
        vector counts, or the requested scale is undefined.
    '''
    import math

    import torch

    if normalisation_mode not in _NORMALISATION_MODES:
        raise ValueError(
            f"normalisation_mode must be one of "
            f"{_NORMALISATION_MODES}, got {normalisation_mode!r}."
        )

    if normalisation_mode in {
        _SAMPLE_CENTERED_UNIT_NORM,
        _SAMPLE_CENTERED_UNIT_NORM_ONLINE,
    }:
        # Only discover the feature width; no dataset statistics are needed.
        for batch in loader:
            acts = _forward_activations(module, batch, recorder, device)
            return torch.zeros(acts.shape[-1], dtype=torch.float32), 1.0
        raise ValueError("Cannot cache activations from an empty loader.")

    if normalisation_mode == _UNCENTERED_RMS:
        squared_norm_sum = 0.0
        n_vectors = 0
        n_features = None
        for index, batch in enumerate(loader, start=1):
            acts = _forward_activations(
                module, batch, recorder, device
            )
            flat = acts.reshape(-1, acts.shape[-1]).float()
            width = int(flat.shape[-1])
            if n_features is None:
                n_features = width
            elif width != n_features:
                raise ValueError(
                    "Activation width changed during the RMS pass: "
                    f"expected {n_features}, got {width}."
                )
            squared_norm_sum += float(
                flat.double().square().sum().cpu()
            )
            n_vectors += int(flat.shape[0])
            if index % 50 == 0:
                main_logger.info(
                    "RMS pass processed %d activation vectors",
                    n_vectors,
                )

        if n_features is None or n_vectors == 0:
            raise ValueError(
                "Cannot estimate activation statistics from an empty "
                "loader."
            )
        mean_squared_norm = squared_norm_sum / float(n_vectors)
        if mean_squared_norm <= 0.0:
            raise ValueError(
                "Activations have zero RMS; the normalisation scale "
                "is undefined."
            )
        rms = math.sqrt(mean_squared_norm / float(n_features))
        scale = 1.0 / rms
        mean = torch.zeros(n_features, dtype=torch.float32)
        main_logger.info(
            "Estimated uncentered RMS stats on all %d training "
            "vectors: rms=%.6f, scale=%.6f",
            n_vectors,
            rms,
            scale,
        )
        return mean, scale

    if normalisation_mode == _TOKEN_CENTERED_MEAN_NORM:
        activation_sum = None
        n_snapshots = 0
        n_tokens = None
        n_features = None
        for index, batch in enumerate(loader, start=1):
            acts = _forward_activations(
                module, batch, recorder, device
            ).float()
            if acts.ndim != 3:
                raise ValueError(
                    "Token-centred statistics require activations shaped "
                    f"(snapshot, token, feature), got {tuple(acts.shape)}."
                )
            shape = (int(acts.shape[1]), int(acts.shape[2]))
            if activation_sum is None:
                n_tokens, n_features = shape
                activation_sum = torch.zeros(
                    shape, dtype=torch.float64,
                )
            elif shape != (n_tokens, n_features):
                raise ValueError(
                    "Activation token/feature shape changed during the "
                    f"token-mean pass: expected {(n_tokens, n_features)}, "
                    f"got {shape}."
                )
            activation_sum.add_(
                acts.double().sum(dim=0).cpu()
            )
            n_snapshots += int(acts.shape[0])
            if index % 50 == 0:
                main_logger.info(
                    "Token-mean pass processed %d snapshots",
                    n_snapshots,
                )

        if activation_sum is None or n_snapshots == 0:
            raise ValueError(
                "Cannot estimate activation statistics from an empty "
                "loader."
            )
        mean = (activation_sum / float(n_snapshots)).float()

        norm_sum = 0.0
        n_scale_vectors = 0
        for index, batch in enumerate(loader, start=1):
            acts = _forward_activations(
                module, batch, recorder, device
            ).float()
            shape = tuple(int(value) for value in acts.shape[1:])
            if acts.ndim != 3 or shape != (n_tokens, n_features):
                raise ValueError(
                    "Activation token/feature shape changed during the "
                    f"token-scale pass: expected {(n_tokens, n_features)}, "
                    f"got {shape}."
                )
            centred_norm = (
                acts - mean.to(device=acts.device)
            ).norm(dim=-1)
            norm_sum += float(
                centred_norm.double().sum().cpu()
            )
            n_scale_vectors += int(acts.shape[0] * acts.shape[1])
            if index % 50 == 0:
                main_logger.info(
                    "Token-scale pass processed %d activation vectors",
                    n_scale_vectors,
                )

        expected_vectors = n_snapshots * int(n_tokens)
        if n_scale_vectors != expected_vectors:
            raise ValueError(
                "The token statistics passes saw different activation "
                f"counts: mean pass {expected_vectors}, scale pass "
                f"{n_scale_vectors}."
            )
        mean_norm = norm_sum / float(n_scale_vectors)
        if mean_norm <= 0.0:
            raise ValueError(
                "Activations have zero spread around their token means; "
                "the normalisation scale is undefined."
            )
        scale = math.sqrt(int(n_features)) / mean_norm
        main_logger.info(
            "Estimated token-centred stats on all %d training snapshots "
            "and %d tokens: mean shape=%s, |mean|=%.4f, scale=%.4f",
            n_snapshots,
            n_tokens,
            tuple(mean.shape),
            float(mean.norm()),
            scale,
        )
        return mean, scale

    activation_sum = None
    n_vectors = 0
    n_features = None
    for index, batch in enumerate(loader, start=1):
        acts = _forward_activations(
            module, batch, recorder, device
        )
        flat = acts.reshape(-1, acts.shape[-1]).float()
        width = int(flat.shape[-1])
        if n_features is None:
            n_features = width
            activation_sum = torch.zeros(
                width, dtype=torch.float64,
            )
        elif width != n_features:
            raise ValueError(
                "Activation width changed during the mean pass: "
                f"expected {n_features}, got {width}."
            )
        activation_sum.add_(
            flat.double().sum(dim=0).cpu()
        )
        n_vectors += int(flat.shape[0])
        if index % 50 == 0:
            main_logger.info(
                "Mean pass processed %d activation vectors",
                n_vectors,
            )

    if activation_sum is None or n_vectors == 0:
        raise ValueError(
            "Cannot estimate activation statistics from an empty "
            "loader."
        )
    mean = (activation_sum / float(n_vectors)).float()

    norm_sum = 0.0
    n_scale_vectors = 0
    for index, batch in enumerate(loader, start=1):
        acts = _forward_activations(
            module, batch, recorder, device
        )
        flat = acts.reshape(-1, acts.shape[-1]).float()
        width = int(flat.shape[-1])
        if width != n_features:
            raise ValueError(
                "Activation width changed during the scale pass: "
                f"expected {n_features}, got {width}."
            )
        centred_norm = (
            flat - mean.to(device=flat.device)
        ).norm(dim=-1)
        norm_sum += float(
            centred_norm.double().sum().cpu()
        )
        n_scale_vectors += int(flat.shape[0])
        if index % 50 == 0:
            main_logger.info(
                "Scale pass processed %d activation vectors",
                n_scale_vectors,
            )

    if n_scale_vectors != n_vectors:
        raise ValueError(
            "The statistics passes saw different activation counts: "
            f"mean pass {n_vectors}, scale pass {n_scale_vectors}."
        )
    mean_norm = norm_sum / float(n_scale_vectors)
    if mean_norm <= 0.0:
        raise ValueError(
            "Activations have zero spread around their mean; the "
            "normalisation scale is undefined."
        )
    scale = math.sqrt(n_features) / mean_norm
    main_logger.info(
        "Estimated stats on all %d training vectors: "
        "|mean|=%.4f, scale=%.4f",
        n_vectors,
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

    Only the training split defines the normalised space. Every other
    cache must be mapped into that same space, because estimating
    statistics per cache would absorb the distribution shift those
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
        If required training metadata or an explicit ``stats_from``
        file does not exist.
    ValueError
        If statistics reuse is disabled for a non-training split.
    '''
    import numpy as np
    import torch

    requested_mode = _normalisation_mode(cfg)
    if requested_mode in {
        _SAMPLE_CENTERED_UNIT_NORM,
        _SAMPLE_CENTERED_UNIT_NORM_ONLINE,
    }:
        if cfg.get("stats_from", "auto") not in (None, "", "auto"):
            raise ValueError(
                "Sample normalization does not use external statistics."
            )
        return _estimate_stats(
            module, loader, recorder, device,
            normalisation_mode=requested_mode,
        )

    stats_from = cfg.get("stats_from", "auto")
    split = str(cfg.split)
    requested_mode = _normalisation_mode(cfg)

    if stats_from == "auto":
        if split == "train":
            stats_path = None
        else:
            candidate = out_dir / "train_meta.npz"
            if not candidate.exists():
                raise FileNotFoundError(
                    f"split={split} must reuse training activation "
                    f"statistics, but {candidate} does not exist. "
                    "Cache split=train first or set stats_from to "
                    "its train_meta.npz."
                )
            stats_path = candidate
    elif stats_from in (None, ""):
        if split != "train":
            raise ValueError(
                f"split={split} must reuse training activation "
                "statistics; stats_from cannot be null."
            )
        stats_path = None
    else:
        stats_path = Path(str(stats_from))
        if not stats_path.exists():
            raise FileNotFoundError(
                f"stats_from file not found: {stats_path}"
            )

    if stats_path is not None:
        metadata = np.load(stats_path)
        stored_mode = (
            str(metadata["normalisation_mode"].item())
            if "normalisation_mode" in metadata.files
            else _CENTERED_MEAN_NORM
        )
        if stored_mode != requested_mode:
            raise ValueError(
                f"Requested normalisation mode {requested_mode!r}, "
                f"but {stats_path} was built with {stored_mode!r}. "
                "Use matching training metadata and cache settings."
            )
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

    return _estimate_stats(
        module,
        loader,
        recorder,
        device,
        normalisation_mode=requested_mode,
    )


def _cache_activations(
        cfg: DictConfig,
        module: object,
        loader: object,
        recorder: object,
        device: object,
        mean: object,
        scale: float,
        out_path: str,
        stats: dict = None,
) -> tuple:
    r'''
    Write normalised activations and their timestamps to disk.

    Strict online caches hold raw activations in the split's
    ``cache_dtype``; a float16 split refuses any value float16 cannot
    represent rather than storing infinities.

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
    stats : dict, optional
        Filled with ``max_abs``, the largest absolute raw activation
        written, for strict online caches.

    Returns
    -------
    tuple
        Number of cached snapshots and the array of cached
        timestamps.

    Raises
    ------
    ValueError
        If a strict cache meets non-finite activations, or a float16
        strict cache meets values beyond the float16 range.
    '''
    import numpy as np

    from MyModel.interpret import (
        normalise_activations, sample_normalisation,
    )

    n_available = len(loader.dataset)
    n_target = n_available
    if cfg.get("n_max_snapshots", None) is not None:
        n_target = min(n_target, int(cfg.n_max_snapshots))

    cache = None
    sample_mean_cache = None
    sample_norm_cache = None
    mode = _normalisation_mode(cfg)
    sample_mode = mode == _SAMPLE_CENTERED_UNIT_NORM
    online_mode = mode == _SAMPLE_CENTERED_UNIT_NORM_ONLINE
    cache_dtype = np.dtype(
        _cache_dtype(cfg, str(cfg.get("split", None) or "train"))
    )
    max_abs = 0.0
    times = np.zeros(n_target, dtype=np.float64)
    cursor = 0
    n_logged = 0
    for batch in loader:
        if cursor >= n_target:
            break
        acts = _forward_activations(
            module, batch, recorder, device
        )
        if online_mode:
            stored = acts.float()
        elif sample_mode:
            stored, sample_mean, sample_norm = sample_normalisation(acts)
        else:
            stored = normalise_activations(acts, mean.to(acts), scale)

        if cache is None:
            cache = np.lib.format.open_memmap(
                out_path,
                mode="w+",
                dtype=cache_dtype,
                shape=(
                    n_target,
                    stored.shape[1],
                    stored.shape[2],
                ),
            )

            if sample_mode:
                base = Path(out_path)
                shape = (n_target, stored.shape[1], 1)
                sample_mean_cache = np.lib.format.open_memmap(
                    base.with_name(f"{base.stem}_sample_mean.npy"),
                    mode="w+", dtype=np.float32, shape=shape,
                )
                sample_norm_cache = np.lib.format.open_memmap(
                    base.with_name(f"{base.stem}_sample_norm.npy"),
                    mode="w+", dtype=np.float32, shape=shape,
                )

        size = min(stored.shape[0], n_target - cursor)
        if sample_mode:
            sample_mean_cache[cursor:cursor + size] = (
                sample_mean[:size].cpu().numpy()
            )
            sample_norm_cache[cursor:cursor + size] = (
                sample_norm[:size].cpu().numpy()
            )
        if online_mode:
            values = stored[:size].float().cpu().numpy()
            if not np.all(np.isfinite(values)):
                raise ValueError(
                    f"Snapshots {cursor}-{cursor + size - 1} contain "
                    "non-finite activations."
                )
            peak = float(np.abs(values).max())
            if cache_dtype == np.float16 and peak > _FLOAT16_MAX:
                raise ValueError(
                    f"Snapshots {cursor}-{cursor + size - 1} reach "
                    f"|activation|={peak:.6g}, beyond float16's "
                    f"{_FLOAT16_MAX:g}; cache this split as float32."
                )
            max_abs = max(max_abs, peak)
            cache[cursor:cursor + size] = values.astype(cache_dtype)
        else:
            cache[cursor:cursor + size] = (
                stored[:size].half().cpu().numpy()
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

    if cache is None:
        raise ValueError("Cannot write an empty activation cache.")
    cache.flush()
    if sample_mode:
        sample_mean_cache.flush()
        sample_norm_cache.flush()
    if stats is not None:
        stats["max_abs"] = max_abs
    main_logger.info("Wrote %s as %s", out_path, cache_dtype.name)
    return cursor, times[:cursor]


def _cache_split(
        cfg: DictConfig,
        split: str,
        data_module: object,
        module: object,
        recorder: object,
        device: object,
        out_dir: Path,
) -> int:
    r'''
    Cache one split in place and write its metadata.

    The split's metadata is deleted before its array is rewritten and
    written again only once the array is complete, so an interrupted
    run leaves a split without metadata, which training refuses.

    Parameters
    ----------
    cfg : DictConfig
        Resolved configuration; its ``split`` is set to ``split``.
    split : str
        Split to cache.
    data_module : object
        Datamodule prepared with ``setup("fit")``.
    module : torch.nn.Module
        Frozen forecast module.
    recorder : ActivationRecorder
        Recorder attached to the probed block.
    device : torch.device
        Device on which the forward passes run.
    out_dir : pathlib.Path
        Directory holding the caches.

    Returns
    -------
    int
        Number of cached snapshots.
    '''
    import numpy as np
    from omegaconf import open_dict

    from MyModel.interpret import token_coordinates

    with open_dict(cfg):
        cfg.split = split
    mode = _normalisation_mode(cfg)
    loader = _build_loader(cfg, data_module, split)
    mean, scale = _resolve_stats(
        cfg, module, loader, recorder, device, out_dir
    )

    out_path = out_dir / f"{split}.npy"
    meta_path = out_dir / f"{split}_meta.npz"
    if meta_path.exists():
        main_logger.warning("Overwriting the %s cache in %s", split, out_dir)
        meta_path.unlink()
    stats = {}
    n_cached, times = _cache_activations(
        cfg, module, loader, recorder, device, mean, scale,
        str(out_path), stats=stats,
    )

    online = mode == _SAMPLE_CENTERED_UNIT_NORM_ONLINE
    extra = {}
    if mode == _SAMPLE_CENTERED_UNIT_NORM:
        extra = {
            "sample_mean_path": f"{split}_sample_mean.npy",
            "sample_norm_path": f"{split}_sample_norm.npy",
        }
    if online:
        extra = {"cache_max_abs": np.float64(stats["max_abs"])}
    token_lon, token_lat = token_coordinates(degrees=True)
    np.savez(
        meta_path,
        mean=mean.cpu().numpy(),
        scale=np.float64(scale),
        layer_index=np.int64(cfg.layer_index),
        n_snapshots=np.int64(n_cached),
        token_lon=token_lon,
        token_lat=token_lat,
        times=times,
        split=split,
        ckpt_path=str(cfg.get("ckpt_path", "")),
        load_ema=bool(cfg.get("load_ema", False)),
        normalisation_mode=np.asarray(mode),
        cache_values=np.asarray("raw" if online else "normalised"),
        cache_dtype=np.asarray(_cache_dtype(cfg, split)),
        **extra,
    )
    main_logger.info(
        "Cached %d %s snapshots and wrote metadata", n_cached, split,
    )
    return n_cached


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
    import torch
    from hydra.utils import instantiate

    from MyModel.forecast.training_config import (
        resolve_forecast_config,
    )
    from MyModel.interpret import (
        ActivationRecorder,
        resolve_transformer_blocks,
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
    splits = _resolve_splits(cfg)
    # Fail before the model loads, not after hours of earlier splits.
    if "test" in splits:
        _test_store_path(data_module)
    for split in splits:
        _cache_dtype(cfg, split)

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
    _validate_output_directory_mode(
        out_dir, _normalisation_mode(cfg),
    )
    if sorted(out_dir.glob("dict_*")):
        main_logger.warning(
            "%s holds trained dictionaries; caches they were trained on "
            "will be replaced.", out_dir,
        )

    main_logger.info("Caching splits %s into %s", splits, out_dir)
    for split in splits:
        _cache_split(
            cfg, split, data_module, module, recorder, device, out_dir,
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
