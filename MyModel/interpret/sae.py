#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''TopK sparse autoencoder for transformer residual-stream analysis.

A sparse autoencoder (SAE) decomposes a dense activation vector into a
sparse combination of atoms drawn from an overcomplete dictionary.  The
dictionary atoms are the candidate "features" the model uses
internally, which is what makes the decomposition interpretable.

The TopK variant (Gao et al., 2024, arXiv:2406.04093) replaces the
classic L1 penalty by a hard constraint that keeps only the ``k``
largest activations.  Two properties matter here:

* ``L0`` is at most ``k``: TopK keeps at most that many positive
  activations per vector, without tuning a sparsity penalty.
* There is no activation shrinkage, which the L1 penalty introduces by
  pushing down the magnitude of the features it keeps as well as the
  ones it removes.

Dead latents -- atoms that stop firing entirely -- are revived with the
AuxK auxiliary loss rather than by periodic resampling.
'''

# System modules
import logging
from typing import Dict, Optional, Tuple

# External modules
import torch

# Internal modules
from .activation_data import sample_normalisation


main_logger = logging.getLogger(__name__)


_SAMPLE_MODES = {
    "sample_centered_unit_norm",
    "sample_centered_unit_norm_online",
}
_ONLINE_SAMPLE_MODE = "sample_centered_unit_norm_online"


__all__ = [
    "TopKSAE",
    "estimate_sae_loss",
    "initialise_sae",
    "remove_parallel_gradient",
    "renormalise_decoder",
]


def _topk_activation(
        pre_acts: torch.Tensor,
        k: int,
) -> torch.Tensor:
    r'''
    Keep the ``k`` largest positive pre-activations per row.

    Parameters
    ----------
    pre_acts : torch.Tensor
        Pre-activations shaped ``(n_samples, n_dict)``.
    k : int
        Number of latents to keep per sample.

    Returns
    -------
    torch.Tensor
        Sparse activations with the same shape as ``pre_acts`` and at
        most ``k`` non-zero entries per row.
    '''
    values, indices = pre_acts.topk(k, dim=-1)
    # ReLU after the selection: a latent among the k largest can still
    # be negative, and a negative feature magnitude is not meaningful.
    values = torch.relu(values)
    acts = torch.zeros_like(pre_acts)
    return acts.scatter_(-1, indices, values)


class TopKSAE(torch.nn.Module):
    r'''
    TopK sparse autoencoder over residual-stream activations.

    The encoder lifts a ``n_input``-dimensional activation into an
    overcomplete ``n_dict``-dimensional sparse code; the decoder maps
    it back.  Decoder rows are constrained to unit L2 norm so that a
    feature's activation magnitude, not its atom norm, carries the
    strength of the concept.

    Legacy modes accept already normalized activations. Strict online
    GraphCast mode accepts raw activations in both forward and encode,
    applying per-vector centering and unit L2 normalization internally.

    Parameters
    ----------
    n_input : int, optional, default = 1024
        Width of the probed residual stream.
    n_dict : int, optional, default = 4096
        Number of dictionary atoms.  The ratio to ``n_input`` is the
        expansion factor; 4x is a reasonable starting point when the
        activation dataset is small.
    k : int, optional, default = 32
        Maximum number of positive latents kept per sample.
    k_aux : int, optional, default = 512
        Number of dead latents used by the AuxK revival term.
    aux_alpha : float, optional, default = 0.03125
        Weight of the AuxK term, ``1 / 32`` as in Gao et al. (2024).
    encoder_bias : bool, optional, default = True
        Learn an independent encoder bias; False in GraphCast mode.
    unit_norm_decoder : bool, optional, default = False
        Normalize dictionary rows in the main decoder forward pass.
    dead_after_samples : int or None, optional, default = None
        Consecutive missed samples defining a dead feature. None keeps
        legacy step-based bookkeeping and the legacy state-dict schema.
    normalisation_mode : str, optional, default = "centered_mean_norm"
        Raw-input normalization used by normalise and denormalise.

    Attributes
    ----------
    w_enc : torch.nn.Parameter
        Encoder weights shaped ``(n_dict, n_input)``.
    w_dec : torch.nn.Parameter
        Decoder weights shaped ``(n_dict, n_input)``.  Each *row* is a
        dictionary atom and is kept at unit L2 norm.
    b_enc : torch.nn.Parameter
        Encoder bias shaped ``(n_dict,)``.
    b_dec : torch.nn.Parameter
        Decoder bias shaped ``(n_input,)``, also subtracted before
        encoding.
    act_mean : torch.Tensor
        Buffer holding either a global centring vector shaped
        ``(n_input,)`` or a token-conditioned matrix shaped
        ``(n_tokens, n_input)``.
    act_scale : torch.Tensor
        Scalar buffer holding the normalisation scale.
    last_fired : torch.Tensor
        Buffer holding, per atom, the last optimisation step at which
        it fired.  Used to detect dead latents.

    Raises
    ------
    ValueError
        If any size argument is non-positive or if ``k`` exceeds
        ``n_dict``.

    Examples
    --------
    >>> import torch
    >>> sae = TopKSAE(n_input=8, n_dict=16, k=2)
    >>> initialise_sae(sae)
    >>> recon, acts, _ = sae(torch.randn(4, 8))
    >>> recon.shape
    torch.Size([4, 8])
    >>> int((acts != 0).sum(dim=-1).max())
    2
    '''

    def __init__(
            self,
            n_input: int = 1024,
            n_dict: int = 4096,
            k: int = 32,
            k_aux: int = 512,
            aux_alpha: float = 0.03125,
            encoder_bias: bool = True,
            unit_norm_decoder: bool = False,
            dead_after_samples: Optional[int] = None,
            normalisation_mode: str = "centered_mean_norm",
    ) -> None:
        super().__init__()
        self._validate_sizes(n_input, n_dict, k, k_aux)
        self.n_input = int(n_input)
        self.n_dict = int(n_dict)
        self.k = int(k)
        self.k_aux = int(k_aux)
        self.aux_alpha = float(aux_alpha)
        self.encoder_bias = bool(encoder_bias)
        self.unit_norm_decoder = bool(unit_norm_decoder)
        if dead_after_samples is not None and dead_after_samples <= 0:
            raise ValueError("dead_after_samples must be positive.")
        self.dead_after_samples = (
            None if dead_after_samples is None else int(dead_after_samples)
        )
        self.normalisation_mode = str(normalisation_mode)

        self.w_enc = torch.nn.Parameter(
            torch.zeros(self.n_dict, self.n_input)
        )
        self.w_dec = torch.nn.Parameter(
            torch.zeros(self.n_dict, self.n_input)
        )
        if self.encoder_bias:
            self.b_enc = torch.nn.Parameter(torch.zeros(self.n_dict))
        else:
            self.register_parameter("b_enc", None)
        self.b_dec = torch.nn.Parameter(torch.zeros(self.n_input))

        self.register_buffer(
            "act_mean", torch.zeros(self.n_input)
        )
        self.register_buffer(
            "act_scale", torch.ones(())
        )
        self.register_buffer(
            "last_fired",
            torch.zeros(self.n_dict, dtype=torch.long),
        )

        if self.dead_after_samples is not None:
            self.register_buffer(
                "miss_counts", torch.zeros(self.n_dict, dtype=torch.long),
            )

    def _load_from_state_dict(
            self,
            state_dict: dict,
            prefix: str,
            local_metadata: dict,
            strict: bool,
            missing_keys: list,
            unexpected_keys: list,
            error_msgs: list,
    ) -> None:
        r"""Resize the normalisation buffer before loading token means."""
        mean_key = prefix + "act_mean"
        stored_mean = state_dict.get(mean_key)
        if stored_mean is not None and tuple(stored_mean.shape) != tuple(
                self.act_mean.shape
        ):
            self.set_normalisation(stored_mean, float(self.act_scale))
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @staticmethod
    def _validate_sizes(
            n_input: int,
            n_dict: int,
            k: int,
            k_aux: int,
    ) -> None:
        r'''
        Validate the autoencoder size arguments.

        Parameters
        ----------
        n_input : int
            Width of the probed residual stream.
        n_dict : int
            Number of dictionary atoms.
        k : int
            Number of latents kept per sample.
        k_aux : int
            Number of dead latents used by the AuxK term.

        Raises
        ------
        ValueError
            If any argument is non-positive, or if ``k`` or ``k_aux``
            exceeds ``n_dict``.
        '''
        sizes = {
            "n_input": n_input,
            "n_dict": n_dict,
            "k": k,
            "k_aux": k_aux,
        }
        for name, value in sizes.items():
            if int(value) <= 0:
                raise ValueError(
                    f"{name} must be positive, got {value}."
                )
        if int(k) > int(n_dict):
            raise ValueError(
                f"k={k} cannot exceed n_dict={n_dict}."
            )
        if int(k_aux) > int(n_dict):
            raise ValueError(
                f"k_aux={k_aux} cannot exceed n_dict={n_dict}."
            )

    def set_normalisation(
            self,
            mean: torch.Tensor,
            scale: float,
    ) -> None:
        r'''
        Store the activation centring vector and scale.

        Parameters
        ----------
        mean : torch.Tensor
            Global centring vector shaped ``(n_input,)`` or token-conditioned
            matrix shaped ``(n_tokens, n_input)``.
        scale : float
            Multiplicative scale applied after centring.

        Raises
        ------
        ValueError
            If ``mean`` is neither ``(n_input,)`` nor
            ``(n_tokens, n_input)``.
        '''
        mean = torch.as_tensor(mean, dtype=torch.float32)
        valid_vector = mean.shape == (self.n_input,)
        valid_token_mean = (
            mean.ndim == 2
            and mean.shape[0] > 0
            and mean.shape[1] == self.n_input
        )
        if not (valid_vector or valid_token_mean):
            raise ValueError(
                f"mean must have shape ({self.n_input},) or "
                f"(n_tokens, {self.n_input}), got {tuple(mean.shape)}."
            )
        self.act_mean = mean.detach().clone().to(self.act_mean.device)
        self.act_scale.fill_(float(scale))

    def _mean_for(self, in_tensor: torch.Tensor) -> torch.Tensor:
        r"""Return a shape-compatible global or token-conditioned mean."""
        if in_tensor.shape[-1] != self.n_input:
            raise ValueError(
                f"Activation width {in_tensor.shape[-1]} does not match "
                f"n_input={self.n_input}."
            )
        mean = self.act_mean.to(in_tensor)
        if mean.ndim == 2 and (
            in_tensor.ndim < 2
            or tuple(in_tensor.shape[-2:]) != tuple(mean.shape)
        ):
            raise ValueError(
                "A token-conditioned mean must match the input token and "
                f"feature axes; got mean {tuple(mean.shape)} and input "
                f"{tuple(in_tensor.shape)}."
            )
        return mean

    def normalise(
            self,
            in_tensor: torch.Tensor,
    ) -> torch.Tensor:
        r'''
        Map raw activations into the normalised SAE space.

        Parameters
        ----------
        in_tensor : torch.Tensor
            Raw activations with ``n_input`` trailing features.

        Returns
        -------
        torch.Tensor
            Centred and rescaled activations.
        '''
        if self.normalisation_mode in _SAMPLE_MODES:
            return sample_normalisation(in_tensor)[0]
        mean = self._mean_for(in_tensor)
        return (in_tensor - mean) * self.act_scale.to(in_tensor)

    def denormalise(
            self,
            in_tensor: torch.Tensor,
            reference: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r'''
        Map normalised activations back to the raw space.

        Parameters
        ----------
        in_tensor : torch.Tensor
            Normalised activations with ``n_input`` trailing features.
        reference : torch.Tensor or None
            Original raw input, required for per-sample inversion.

        Returns
        -------
        torch.Tensor
            Activations in the original residual-stream space.
        '''
        if self.normalisation_mode in _SAMPLE_MODES:
            if reference is None or reference.shape != in_tensor.shape:
                raise ValueError(
                    "Sample normalization needs a same-shaped raw reference."
                )
            _, mean, norm = sample_normalisation(reference)
            return in_tensor * norm + mean
        mean = self._mean_for(in_tensor)
        return in_tensor / self.act_scale.to(in_tensor) + mean

    def encode(
            self,
            in_tensor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r'''
        Encode activations into sparse feature activations. Strict online
        mode applies per-vector normalization before the linear map.

        Parameters
        ----------
        in_tensor : torch.Tensor
            Normalised activations shaped ``(n_samples, n_input)``.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            Sparse activations and the dense pre-activations, both
            shaped ``(n_samples, n_dict)``.  The pre-activations are
            needed by the AuxK term.
        '''
        encoder_input = (
            self.normalise(in_tensor)
            if self.normalisation_mode == _ONLINE_SAMPLE_MODE
            else in_tensor
        )
        centred = encoder_input - self.b_dec
        # Under bf16 autocast the matmul output carries ~3 significant
        # digits; selecting TopK on it would reorder near-tied latents,
        # so the selection always runs in float32.
        pre_acts = (centred @ self.w_enc.T).float()
        if self.b_enc is not None:
            pre_acts = pre_acts + self.b_enc
        if self.normalisation_mode == _ONLINE_SAMPLE_MODE:
            dense_acts = torch.relu(pre_acts)
            values, indices = dense_acts.topk(self.k, dim=-1)
            acts = torch.zeros_like(dense_acts)
            acts.scatter_(-1, indices, values)
            return acts, dense_acts
        acts = _topk_activation(pre_acts, self.k)
        return acts, pre_acts

    def decode(
            self,
            acts: torch.Tensor,
    ) -> torch.Tensor:
        r'''
        Decode sparse feature activations back to activations.

        Parameters
        ----------
        acts : torch.Tensor
            Sparse activations shaped ``(n_samples, n_dict)``.

        Returns
        -------
        torch.Tensor
            Reconstruction shaped ``(n_samples, n_input)``.
        '''
        weights = self.w_dec
        if self.unit_norm_decoder:
            norms = weights.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            weights = weights / norms
        return acts @ weights + self.b_dec

    def forward(
            self,
            in_tensor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r'''
        Encode, sparsify and decode a batch of activations.

        Parameters
        ----------
        in_tensor : torch.Tensor
            Normalised activations shaped ``(n_samples, n_input)``.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            Reconstruction, sparse activations and dense
            pre-activations.

        Raises
        ------
        ValueError
            If ``in_tensor`` is not two-dimensional or has the wrong
            number of features.
        '''
        if in_tensor.ndim != 2:
            raise ValueError(
                "Expected activations shaped (n_samples, n_input), "
                f"got {tuple(in_tensor.shape)}."
            )
        if in_tensor.shape[-1] != self.n_input:
            raise ValueError(
                f"Expected {self.n_input} features, got "
                f"{in_tensor.shape[-1]}."
            )
        acts, pre_acts = self.encode(in_tensor)
        recon = self.decode(acts)
        return recon, acts, pre_acts

    @torch.no_grad()
    def update_firing(
            self,
            acts: torch.Tensor,
            step: int,
    ) -> torch.Tensor:
        r'''
        Record firing using the selected step or missed-sample clock.

        Parameters
        ----------
        acts : torch.Tensor
            Sparse activations shaped ``(n_samples, n_dict)``.
        step : int
            Current optimisation step.

        Returns
        -------
        torch.Tensor
            Boolean mask of atoms that fired in this batch.
        '''
        fired = (acts != 0).any(dim=0)
        if self.dead_after_samples is None:
            self.last_fired[fired] = int(step)
        else:
            self.miss_counts[fired] = 0
            self.miss_counts[~fired] += int(acts.shape[0])
        return fired

    def dead_mask(
            self,
            step: int,
            dead_after_steps: int,
    ) -> torch.Tensor:
        r'''
        Return the mask of atoms considered dead.

        Legacy mode uses strictly more than ``dead_after_steps`` steps.
        Sample mode uses at least ``dead_after_samples`` missed vectors.

        Parameters
        ----------
        step : int
            Current optimisation step.
        dead_after_steps : int
            Number of steps without firing after which an atom counts
            as dead.

        Returns
        -------
        torch.Tensor
            Boolean mask shaped ``(n_dict,)``.
        '''
        if self.dead_after_samples is not None:
            return self.miss_counts >= self.dead_after_samples
        age = int(step) - self.last_fired
        return age > int(dead_after_steps)


def initialise_sae(
        sae: TopKSAE,
        generator: Optional[torch.Generator] = None,
) -> None:
    r'''
    Initialise autoencoder parameters in place.

    The decoder is drawn at random and projected onto the unit sphere;
    the encoder is initialised as the decoder transpose, which is the
    standard tied initialisation.  Biases start at zero, which is the
    right centre when the cached activations are already normalised.

    Parameters
    ----------
    sae : TopKSAE
        Autoencoder to initialise.
    generator : torch.Generator, optional, default = None
        Optional random generator, for reproducible initialisation.

    Examples
    --------
    >>> import torch
    >>> sae = TopKSAE(n_input=8, n_dict=16, k=2)
    >>> initialise_sae(sae)
    >>> bool(
    ...     torch.allclose(
    ...         sae.w_dec.norm(dim=-1),
    ...         torch.ones(16),
    ...         atol=1e-6,
    ...     )
    ... )
    True
    '''
    with torch.no_grad():
        weights = torch.randn(
            sae.n_dict,
            sae.n_input,
            generator=generator,
        )
        sae.w_dec.copy_(weights)
        renormalise_decoder(sae)
        sae.w_enc.copy_(sae.w_dec)
        if sae.b_enc is not None:
            sae.b_enc.zero_()
        sae.b_dec.zero_()


@torch.no_grad()
def renormalise_decoder(sae: TopKSAE) -> None:
    r'''
    Project decoder atoms back onto the unit sphere.

    Call this after every optimiser step.  Without it the decoder can
    trade atom norm against activation magnitude, which makes feature
    activations incomparable across atoms.

    Parameters
    ----------
    sae : TopKSAE
        Autoencoder whose decoder is renormalised in place.
    '''
    norms = sae.w_dec.norm(dim=-1, keepdim=True)
    sae.w_dec.div_(norms.clamp_min(1e-8))


@torch.no_grad()
def remove_parallel_gradient(sae: TopKSAE) -> None:
    r'''
    Strip the gradient component parallel to each decoder atom.

    Because the decoder is reprojected onto the unit sphere after each
    step, the radial part of the gradient does no work but still
    perturbs Adam's second-moment estimates.  Removing it before the
    step keeps the optimiser statistics meaningful.

    Parameters
    ----------
    sae : TopKSAE
        Autoencoder whose decoder gradient is modified in place.  A
        missing gradient is a no-op.
    '''
    if sae.w_dec.grad is None:
        return
    parallel = (sae.w_dec.grad * sae.w_dec).sum(dim=-1, keepdim=True)
    sae.w_dec.grad.sub_(parallel * sae.w_dec)


def estimate_sae_loss(
        sae: TopKSAE,
        in_tensor: torch.Tensor,
        step: int = 0,
        dead_after_steps: int = 1220,
        update_activity: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    r'''
    Estimate the TopK reconstruction loss with the AuxK term.

    The objective has no L1 term: TopK limits ``L0`` to at most ``sae.k``.  The
    auxiliary term asks the currently dead atoms to reconstruct the
    residual left by the live ones, which pulls them back into use.

    Parameters
    ----------
    sae : TopKSAE
        Autoencoder being trained.
    in_tensor : torch.Tensor
        Normalised activations shaped ``(n_samples, n_input)``.
    step : int, optional, default = 0
        Current optimisation step, used for dead-latent bookkeeping.
    dead_after_steps : int, optional, default = 1220
        Steps without firing after which an atom counts as dead.  At
        a batch size of 8192 this is roughly ten million tokens.
        Ignored when the model uses sample-based bookkeeping.
    update_activity : bool, optional, default = True
        Update firing counters and enable AuxK. False evaluates only
        reconstruction metrics without changing training state; dead_frac
        is reported as zero in that evaluation mode.

    Returns
    -------
    Tuple[torch.Tensor, Dict[str, float]]
        The scalar loss and a dictionary of monitoring metrics:
        ``recon_loss``, ``explained_var``, ``dead_frac`` and ``l0``.

    Examples
    --------
    >>> import torch
    >>> sae = TopKSAE(n_input=8, n_dict=16, k=2)
    >>> initialise_sae(sae)
    >>> loss, metrics = estimate_sae_loss(
    ...     sae, torch.randn(32, 8), step=0
    ... )
    >>> metrics["l0"]
    2.0
    '''
    target = (
        sae.normalise(in_tensor)
        if sae.normalisation_mode == _ONLINE_SAMPLE_MODE
        else in_tensor
    )
    recon, acts, pre_acts = sae(in_tensor)
    residual = target - recon
    recon_loss = residual.pow(2).sum(dim=-1).mean()

    # Legacy loss updates the step clock before selecting dead features.
    # Sample-based runs use the entry mask, as in GraphCast's forward pass.
    if update_activity and sae.dead_after_samples is None:
        sae.update_firing(acts, step=step)
    dead = (
        sae.dead_mask(step=step, dead_after_steps=dead_after_steps)
        if update_activity else torch.zeros(
            sae.n_dict, dtype=torch.bool, device=in_tensor.device,
        )
    )
    n_dead = int(dead.sum())

    loss = recon_loss
    if n_dead > 0:
        k_aux = min(sae.k_aux, n_dead)
        # Only dead atoms compete for the auxiliary reconstruction.
        masked = pre_acts.masked_fill(~dead, -torch.inf)
        aux_acts = _topk_activation(masked, k_aux)
        # No decoder bias here: the term models the residual, which
        # is already centred by the main reconstruction.
        aux_recon = aux_acts @ sae.w_dec
        aux_loss = (
            (residual.detach() - aux_recon)
            .pow(2).sum(dim=-1).mean()
        )
        loss = loss + sae.aux_alpha * aux_loss

    if update_activity and sae.dead_after_samples is not None:
        sae.update_firing(acts, step=step)

    total_var = target.var(dim=0, unbiased=False).sum()
    metrics = {
        "recon_loss": float(recon_loss.detach()),
        "explained_var": float(
            1.0 - recon_loss.detach() / total_var.clamp_min(1e-8)
        ),
        "dead_frac": n_dead / sae.n_dict,
        "l0": float((acts != 0).sum(dim=-1).float().mean()),
    }
    return loss, metrics
