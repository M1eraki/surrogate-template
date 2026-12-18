#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Mechanistic-interpretability tooling for the surrogate models.

The package provides the three pieces needed to run sparse-autoencoder
analysis on a trained transformer: a forward hook that captures the
residual stream (:mod:`~MyModel.interpret.hooks`), a cached-activation
dataset with its normalisation and token/grid bookkeeping
(:mod:`~MyModel.interpret.activation_data`), and the TopK sparse
autoencoder itself (:mod:`~MyModel.interpret.sae`).

The workflow is deliberately two-stage:
``MyModel.interpret.cache_activations`` writes a normalised activation
cache once, and ``MyModel.interpret.train_sae`` trains dictionaries from
that cache.  The cache is reused across the hyper-parameter sweep and
across the random-model and random-dictionary control runs, so paying
its storage cost once is far cheaper than recomputing the forward pass
each time.
'''

# System modules

# External modules

# Internal modules
from .activation_data import (
    CachedActivationDataset,
    SnapshotActivationBatchStream,
    compute_activation_stats,
    decode_token_index,
    normalise_activations,
    sample_normalisation,
    token_coordinates,
)
from .hooks import ActivationRecorder, resolve_transformer_blocks
from .sae import (
    TopKSAE,
    estimate_sae_loss,
    initialise_sae,
    remove_parallel_gradient,
    renormalise_decoder,
)
from .substitution import (
    SAESubstitution,
    load_normalisation,
    load_sae_checkpoint,
)


__all__ = [
    "ActivationRecorder",
    "CachedActivationDataset",
    "SnapshotActivationBatchStream",
    "SAESubstitution",
    "TopKSAE",
    "compute_activation_stats",
    "decode_token_index",
    "estimate_sae_loss",
    "initialise_sae",
    "load_normalisation",
    "load_sae_checkpoint",
    "normalise_activations",
    "sample_normalisation",
    "remove_parallel_gradient",
    "renormalise_decoder",
    "resolve_transformer_blocks",
    "token_coordinates",
]
