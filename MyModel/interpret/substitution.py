#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Substitute a transformer block's output by its SAE reconstruction.

Offline explained variance measures how well a dictionary reproduces
cached activations; it says nothing about whether the rest of the
network still works when fed the reconstruction.  This module closes
that gap by splicing the autoencoder into the live forward pass:

.. math::

    \hat{h}^{(l)} = D_{\mathrm{SAE}}\big(E_{\mathrm{SAE}}(h^{(l)})\big)

replaces :math:`h^{(l)}` before the later blocks consume it.

The substitution is a forward hook on ``blocks[layer_index]``, so it
fires on *every* forward call.  In an autoregressive rollout each step
calls the network once, hence each step passes through the bottleneck
-- not only the first -- without any change to the forecast loop.

The autoencoder works in the normalised space the activation cache was
written in, so the hook maps activations in and out of that space with
the centring vector and scale stored in the cache metadata.  Current
dictionary checkpoints also carry these constants for self-description;
the metadata remains authoritative because it additionally identifies
the source model, layer and cache split.

Five modes separate five questions:

* ``reconstruct`` feeds the reconstruction forward -- what the model
  does when its layer is replaced;
* ``observe`` reconstructs and records, but feeds the original
  activations forward -- how well the dictionary describes the states
  the *unmodified* model visits during its own rollout;
* ``matched_noise`` feeds forward the original activations plus a
  random perturbation whose norm equals the reconstruction error, token
  by token -- whether the model degrades because of *what* the
  dictionary gets wrong or merely because of *how much*;
* ``identity`` does nothing but count calls -- the plumbing check.
* ``zero`` feeds an all-zero residual stream to the next block -- the
  full-layer ablation used to put SAE forecast displacement on a
  meaningful intervention scale.
* ``modify`` scales one feature by ``1 + gamma`` and keeps the
  reconstruction error -- the feature intervention of MacMillan and
  Ouellette (2025, Sec. 3.1, Eqs. 6-9):

  .. math::

      h_{\mathrm{mod}} = D(\tilde\alpha) + \big(h - D(\alpha)\big),
      \qquad \tilde\alpha_f = \max\big((1 + \gamma)\,\alpha_f, 0\big).

  The floor keeps the activation non-negative, as a TopK code is, so
  any ``gamma < -1`` removes the feature like ``gamma = -1``.  Because the decoder and the inverse normalisation are affine, this
  reduces to ``h + (alpha~_f - alpha_f) * d_f`` mapped to raw scale, so
  ``gamma = 0`` reproduces the original forward bit for bit and
  tokens on which the feature is silent are never touched.

The in-situ reconstruction error is recorded in total and, when the
number of forward calls per forecast is given, per autoregressive
step.  Comparing ``observe`` with ``reconstruct`` step by step tells
drift that the model produces on its own from drift that the
substitution feeds back into itself.
'''

# System modules
import logging
import math
from typing import Optional, Tuple

# External modules
import numpy as np
import torch

# Internal modules
from .activation_data import sample_normalisation
from .hooks import resolve_transformer_blocks
from .sae import TopKSAE


main_logger = logging.getLogger(__name__)


__all__ = [
    "SAESubstitution",
    "load_normalisation",
    "load_sae_checkpoint",
]


_MODES = (
    "reconstruct", "observe", "matched_noise", "identity", "zero",
    "modify",
)
_SAMPLE_MODES = (
    "sample_centered_unit_norm",
    "sample_centered_unit_norm_online",
)


def load_sae_checkpoint(
        path: str,
        map_location: str = "cpu",
) -> TopKSAE:
    r'''
    Rebuild a trained autoencoder from a ``sae.pt`` checkpoint.

    Parameters
    ----------
    path : str
        Checkpoint written by ``MyModel.interpret.train_sae``.
    map_location : str, optional, default = "cpu"
        Device the tensors are loaded onto.

    Returns
    -------
    TopKSAE
        Autoencoder in eval mode with gradients disabled.

    Raises
    ------
    KeyError
        If the checkpoint lacks a required field.

    Examples
    --------
    >>> sae = load_sae_checkpoint("data/sae/layer7/dict/sae.pt")
    ... # doctest: +SKIP
    '''
    payload = torch.load(
        path, map_location=map_location, weights_only=False
    )
    required = ("state_dict", "n_input", "n_dict", "k")
    missing = [key for key in required if key not in payload]
    if missing:
        raise KeyError(
            f"Checkpoint {path} is missing fields {missing}."
        )
    sae = TopKSAE(
        n_input=int(payload["n_input"]),
        n_dict=int(payload["n_dict"]),
        k=int(payload["k"]),
        k_aux=int(payload.get("k_aux", 1)),
        aux_alpha=float(payload.get("aux_alpha", 0.03125)),
        encoder_bias=bool(payload.get("encoder_bias", True)),
        unit_norm_decoder=bool(payload.get("unit_norm_decoder", False)),
        dead_after_samples=payload.get("dead_after_samples", None),
        normalisation_mode=str(payload.get(
            "normalisation_mode", "centered_mean_norm",
        )),
    )
    sae.load_state_dict(payload["state_dict"])
    # Checkpoints written before normalisation modes were recorded use
    # the original centred convention.
    sae.normalisation_mode = str(payload.get(
        "normalisation_mode", "centered_mean_norm",
    ))
    sae.cache_path = str(payload.get("cache_path", ""))
    sae.eval()
    sae.requires_grad_(False)
    return sae


def load_normalisation(
        meta_path: str,
) -> Tuple[torch.Tensor, float, dict]:
    r'''
    Read the activation normalisation stored beside a cache.

    Parameters
    ----------
    meta_path : str
        ``*_meta.npz`` written by ``MyModel.interpret.cache_activations``.
        The training split's metadata is the one that defines the
        normalised space.

    Returns
    -------
    Tuple[torch.Tensor, float, dict]
        Global centring vector or token-conditioned centring matrix,
        scale, and the remaining scalar metadata
        (``layer_index``, ``ckpt_path``, ``load_ema`` when present)
        for consistency checks.

    Raises
    ------
    KeyError
        If ``mean`` or ``scale`` is missing.

    Examples
    --------
    >>> mean, scale, info = load_normalisation(
    ...     "data/sae/layer7/train_meta.npz"
    ... )  # doctest: +SKIP
    '''
    metadata = np.load(meta_path, allow_pickle=False)
    for key in ("mean", "scale"):
        if key not in metadata.files:
            raise KeyError(
                f"{meta_path} has no '{key}'; it is not an activation "
                "cache metadata file."
            )
    mean = torch.as_tensor(metadata["mean"], dtype=torch.float32)
    scale = float(metadata["scale"])
    info = {}
    for key in (
        "layer_index",
        "ckpt_path",
        "load_ema",
        "split",
        "normalisation_mode",
    ):
        if key in metadata.files:
            value = metadata[key]
            info[key] = value.item() if value.ndim == 0 else value
    return mean, scale, info


class SAESubstitution:
    r'''
    Replace, or shadow, one block's output by its reconstruction.

    Used as a context manager: entering registers the hook, leaving
    removes it, so the network is untouched outside the ``with``
    block, including when the forward pass raises.

    Parameters
    ----------
    network : torch.nn.Module
        Network, or wrapper around one, holding transformer blocks.
    sae : TopKSAE
        Trained dictionary, already on the network's device.
    mean : torch.Tensor
        Centring vector of the normalised activation space, shaped
        ``(n_input,)``, or token-conditioned mean shaped
        ``(n_tokens, n_input)``.
    scale : float
        Scale of the normalised activation space.
    layer_index : int, optional, default = 7
        Block whose output is replaced or shadowed.
    mode : str, optional, default = "reconstruct"
        ``"reconstruct"`` substitutes the reconstruction.
        ``"observe"`` records the reconstruction error but passes the
        original output on.  ``"matched_noise"`` passes on the
        original output plus random noise with the reconstruction
        error's per-token norm.  ``"identity"`` passes the output on
        without reconstructing; a run in this mode must reproduce the
        original forecast exactly.  ``"zero"`` replaces the complete
        block output by zeros without running the SAE.  ``"modify"``
        scales feature ``feature_index`` by ``1 + gamma`` and keeps
        the reconstruction error.
    steps_per_forecast : int, optional, default = None
        Forward calls per forecast.  When given, call ``i`` is
        attributed to autoregressive step ``i % steps_per_forecast``,
        which holds because each batch of initial states is rolled
        out to the full lead time before the next one starts.  When
        omitted, only totals are recorded.
    noise_seed : int, optional, default = 0
        Seed of the matched-noise generator.
    feature_index : int or None, optional, default = None
        Dictionary feature scaled in ``"modify"`` mode; required there.
    gamma : float, optional, default = 0.0
        Relative change of the feature in ``"modify"`` mode: negative
        values inhibit it, positive values amplify it, ``-1`` removes
        it.  A modified activation that would turn negative
        (``gamma < -1``) is set to zero.

    Attributes
    ----------
    layer_index : int
        Index of the substituted block.
    block : torch.nn.Module
        The substituted block.
    mode : str
        Active substitution mode.
    n_calls : int
        Number of forward calls intercepted so far.
    steps_per_forecast : int or None
        Forward calls per forecast, if step statistics are recorded.

    Raises
    ------
    ValueError
        If ``mode`` is unknown, ``scale`` is not positive, ``mean``
        does not match the dictionary width, ``steps_per_forecast``
        is not positive, or ``"modify"`` lacks a valid
        ``feature_index`` or a finite ``gamma``.
    IndexError
        If ``layer_index`` is out of range.

    Notes
    -----
    ``noise_seed`` seeds the matched-noise generator, so a
    matched-noise run is reproducible for a given batching.

    Examples
    --------
    >>> with SAESubstitution(net, sae, mean, scale, 7):
    ...     prediction = net(inputs)  # doctest: +SKIP
    '''

    def __init__(
            self,
            network: torch.nn.Module,
            sae: TopKSAE,
            mean: torch.Tensor,
            scale: float,
            layer_index: int = 7,
            mode: str = "reconstruct",
            steps_per_forecast: Optional[int] = None,
            noise_seed: int = 0,
            feature_index: Optional[int] = None,
            gamma: float = 0.0,
    ) -> None:
        self._validate_arguments(
            sae, mean, scale, mode, steps_per_forecast,
        )
        if mode == "modify":
            self._validate_modification(sae, feature_index, gamma)
        blocks = resolve_transformer_blocks(network)
        n_blocks = len(blocks)
        if not -n_blocks <= int(layer_index) < n_blocks:
            raise IndexError(
                f"layer_index={layer_index} is out of range for a "
                f"network with {n_blocks} blocks."
            )
        self.layer_index = int(layer_index)
        self.block = blocks[self.layer_index]
        self.sae = sae
        self.mean = torch.as_tensor(mean, dtype=torch.float32)
        self.scale = float(scale)
        self.mode = mode
        self.n_calls = 0
        self.steps_per_forecast = (
            None if steps_per_forecast is None
            else int(steps_per_forecast)
        )
        n_slots = self.steps_per_forecast or 1
        self._residual = np.zeros(n_slots, dtype=np.float64)
        self._signal = np.zeros(n_slots, dtype=np.float64)
        self._vectors = np.zeros(n_slots, dtype=np.int64)
        self._modified = np.zeros(n_slots, dtype=np.int64)
        self._current_slot = 0
        self.feature_index = (
            None if feature_index is None else int(feature_index)
        )
        self.gamma = float(gamma)
        self.noise_seed = int(noise_seed)
        self._generator: Optional[torch.Generator] = None
        self._handle: Optional[
            torch.utils.hooks.RemovableHandle
        ] = None

    @staticmethod
    def _validate_arguments(
            sae: TopKSAE,
            mean: torch.Tensor,
            scale: float,
            mode: str,
            steps_per_forecast: Optional[int],
    ) -> None:
        r'''
        Check the substitution arguments before touching the network.

        Parameters
        ----------
        sae : TopKSAE
            Trained dictionary.
        mean : torch.Tensor
            Centring vector.
        scale : float
            Normalisation scale.
        mode : str
            Substitution mode.
        steps_per_forecast : int or None
            Forward calls per forecast.

        Raises
        ------
        ValueError
            If any argument is inconsistent.
        '''
        if mode not in _MODES:
            raise ValueError(
                f"mode must be one of {_MODES}, got {mode!r}."
            )
        if not float(scale) > 0.0:
            raise ValueError(f"scale must be positive, got {scale}.")
        shape = tuple(torch.as_tensor(mean).shape)
        valid_vector = shape == (sae.n_input,)
        valid_token_mean = (
            len(shape) == 2
            and shape[0] > 0
            and shape[1] == sae.n_input
        )
        if not (valid_vector or valid_token_mean):
            raise ValueError(
                f"mean has shape {shape}; expected ({sae.n_input},) or "
                f"(n_tokens, {sae.n_input}) to match the dictionary."
            )
        if steps_per_forecast is not None and int(
            steps_per_forecast
        ) <= 0:
            raise ValueError(
                "steps_per_forecast must be positive, got "
                f"{steps_per_forecast}."
            )

    @staticmethod
    def _validate_modification(
            sae: TopKSAE,
            feature_index: Optional[int],
            gamma: float,
    ) -> None:
        r'''
        Check the feature and strength of a modification run.

        Parameters
        ----------
        sae : TopKSAE
            Trained dictionary.
        feature_index : int or None
            Feature to scale.
        gamma : float
            Relative change of the feature.

        Raises
        ------
        ValueError
            If the feature is missing or outside the dictionary, or
            if ``gamma`` is not finite.
        '''
        if feature_index is None or not (
            0 <= int(feature_index) < sae.n_dict
        ):
            raise ValueError(
                f"mode='modify' needs feature_index in [0, {sae.n_dict}),"
                f" got {feature_index}."
            )
        if not math.isfinite(float(gamma)):
            raise ValueError(f"gamma must be finite, got {gamma}.")

    def _encode(
            self,
            hidden: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        r'''
        Encode a residual stream and record its reconstruction error.

        The reconstruction error is added to the statistics of the
        current step slot.

        Parameters
        ----------
        hidden : torch.Tensor
            Block output shaped ``(..., n_input)``.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]
            The output in float32, the normalised reconstruction and
            the sparse activations (both flattened to
            ``(n_tokens, ...)``), and whether the dictionary uses
            per-vector normalisation.

        Raises
        ------
        ValueError
            If the trailing dimension does not match the dictionary.
        '''
        if hidden.shape[-1] != self.sae.n_input:
            raise ValueError(
                f"Block {self.layer_index} emits width "
                f"{hidden.shape[-1]} but the dictionary expects "
                f"{self.sae.n_input}."
            )
        hidden_float = hidden.float()
        mean = self.mean.to(hidden_float.device)
        if mean.ndim == 2 and (
            hidden_float.ndim < 2
            or tuple(hidden_float.shape[-2:]) != tuple(mean.shape)
        ):
            raise ValueError(
                "A token-conditioned mean must match the hidden token and "
                f"feature axes; got mean {tuple(mean.shape)} and hidden "
                f"{tuple(hidden_float.shape)}."
            )
        # Keep the token axis intact while subtracting a position-dependent
        # mean. Only normalised vectors are flattened for the shared SAE.
        online_sample_mode = (
            self.sae.normalisation_mode
            == "sample_centered_unit_norm_online"
        )
        sample_mode = self.sae.normalisation_mode in _SAMPLE_MODES
        if sample_mode:
            normalised_full = self.sae.normalise(hidden_float)
        else:
            normalised_full = (hidden_float - mean) * self.scale
        normalised = normalised_full.reshape(-1, hidden.shape[-1])
        sae_input = (
            hidden_float.reshape(-1, hidden.shape[-1])
            if online_sample_mode else normalised
        )
        recon, acts, _ = self.sae(sae_input)

        slot = self._current_slot
        self._residual[slot] += float(
            (normalised - recon).pow(2).sum()
        )
        self._signal[slot] += float(normalised.pow(2).sum())
        self._vectors[slot] += int(normalised.shape[0])
        return hidden_float, recon, acts, sample_mode

    def reconstruct(self, hidden: torch.Tensor) -> torch.Tensor:
        r'''
        Map a residual stream through the autoencoder and back.

        The reconstruction error is added to the statistics of the
        current step slot.

        Parameters
        ----------
        hidden : torch.Tensor
            Block output shaped ``(..., n_input)``.

        Returns
        -------
        torch.Tensor
            Reconstruction with the input's shape and dtype.

        Raises
        ------
        ValueError
            If the trailing dimension does not match the dictionary.
        '''
        hidden_float, recon, _, sample_mode = self._encode(hidden)
        recon_full = recon.reshape(hidden.shape)
        if sample_mode:
            restored = self.sae.denormalise(recon_full, reference=hidden_float)
        else:
            mean = self.mean.to(hidden_float.device)
            restored = recon_full / self.scale + mean
        return restored.to(hidden.dtype)

    def _decoder_atom(self) -> torch.Tensor:
        r'''
        Return the modified feature's atom exactly as ``decode`` uses it.

        Returns
        -------
        torch.Tensor
            Decoder row of ``feature_index``, shaped ``(n_input,)``.
        '''
        atom = self.sae.w_dec[self.feature_index]
        if self.sae.unit_norm_decoder:
            atom = atom / atom.norm().clamp_min(1e-8)
        return atom

    def _feature_change(self, feature_acts: torch.Tensor) -> torch.Tensor:
        r'''
        Change of the modified feature's activation, floored at zero.

        The change is ``gamma * alpha_f``, except where the modified
        activation ``(1 + gamma) * alpha_f`` would be negative
        (``gamma < -1``): there it is ``-alpha_f``, so the activation
        is set to zero instead of reversing the atom.  For
        ``gamma >= -1`` the result is ``gamma * alpha_f`` bit for bit.

        Parameters
        ----------
        feature_acts : torch.Tensor
            Non-negative activations of the feature, ``(n_tokens,)``.

        Returns
        -------
        torch.Tensor
            ``max(gamma * alpha_f, -alpha_f)``, same shape.

        Examples
        --------
        >>> substitution.gamma = -3.0  # doctest: +SKIP
        >>> substitution._feature_change(torch.tensor([2.0]))
        ... # doctest: +SKIP
        tensor([-2.])
        '''
        return torch.maximum(self.gamma * feature_acts, -feature_acts)

    def modify(self, hidden: torch.Tensor) -> torch.Tensor:
        r'''
        Scale one feature by ``1 + gamma`` and keep the SAE error.

        Implements :math:`h + D(\tilde\alpha) - D(\alpha)` in raw
        space.  The decoder difference is the rank-one term
        ``gamma * alpha_f * d_f``, with the modified activation floored
        at zero (see ``_feature_change``); the inverse normalisation
        multiplies
        it by each token's centred norm (per-vector modes) or divides
        it by the global scale.  The term is added to the untouched
        input, so ``gamma = 0`` returns ``hidden`` bit for bit.

        Parameters
        ----------
        hidden : torch.Tensor
            Block output shaped ``(..., n_input)``.

        Returns
        -------
        torch.Tensor
            Modified activations with the input's shape and dtype.

        Raises
        ------
        ValueError
            If the trailing dimension does not match the dictionary.
        '''
        hidden_float, _, acts, sample_mode = self._encode(hidden)
        feature_acts = acts[:, self.feature_index]
        self._modified[self._current_slot] += int(
            (feature_acts > 0).sum()
        )
        atom = self._decoder_atom().to(feature_acts)
        change = self._feature_change(feature_acts)
        delta = change[:, None] * atom[None, :]
        delta = delta.reshape(hidden.shape)
        if sample_mode:
            _, _, norm = sample_normalisation(hidden_float)
            delta = delta * norm
        else:
            delta = delta / self.scale
        return hidden + delta.to(hidden.dtype)

    def matched_noise(
            self,
            hidden: torch.Tensor,
            reconstruction: torch.Tensor,
    ) -> torch.Tensor:
        r'''
        Perturb activations randomly by the reconstruction error's norm.

        Each token gets an isotropic random direction scaled to
        exactly ``||hidden - reconstruction||`` for that token.  The
        perturbation therefore has the dictionary's magnitude, spatial
        distribution and timing, and differs only in direction.

        Parameters
        ----------
        hidden : torch.Tensor
            Original block output shaped ``(..., n_input)``.
        reconstruction : torch.Tensor
            Reconstruction with the same shape.

        Returns
        -------
        torch.Tensor
            Perturbed activations with the input's shape and dtype.
        '''
        flat = hidden.reshape(-1, hidden.shape[-1]).float()
        error = reconstruction.reshape(flat.shape).float() - flat
        norms = error.norm(dim=-1, keepdim=True)
        if (
            self._generator is None
            or self._generator.device != flat.device
        ):
            self._generator = torch.Generator(device=flat.device)
            self._generator.manual_seed(self.noise_seed)
        noise = torch.randn(
            flat.shape, generator=self._generator,
            device=flat.device, dtype=flat.dtype,
        )
        noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(
            1e-12
        )
        perturbed = flat + noise * norms
        return perturbed.reshape(hidden.shape).to(hidden.dtype)

    def _hook(
            self,
            module: torch.nn.Module,
            inputs: tuple,
            output: torch.Tensor,
    ) -> torch.Tensor:
        r'''
        Forward hook returning the block output the mode prescribes.

        Parameters
        ----------
        module : torch.nn.Module
            The hooked block. Unused.
        inputs : tuple
            Positional inputs to the block. Unused.
        output : torch.Tensor
            Residual stream leaving the block.

        Returns
        -------
        torch.Tensor
            The output passed on to the next block.
        '''
        if self.steps_per_forecast is not None:
            self._current_slot = self.n_calls % self.steps_per_forecast
        self.n_calls += 1
        if self.mode == "identity":
            return output
        if self.mode == "zero":
            return torch.zeros_like(output)
        if self.mode == "modify":
            return self.modify(output)
        reconstruction = self.reconstruct(output)
        if self.mode == "observe":
            return output
        if self.mode == "matched_noise":
            return self.matched_noise(output, reconstruction)
        return reconstruction

    def __enter__(self) -> "SAESubstitution":
        r'''
        Register the substitution hook.

        Returns
        -------
        SAESubstitution
            This substitution.
        '''
        self._handle = self.block.register_forward_hook(self._hook)
        main_logger.info(
            "SAE substitution active on block %d (mode=%s)",
            self.layer_index, self.mode,
        )
        return self

    def __exit__(self, *exc_info: object) -> None:
        r'''
        Remove the substitution hook.

        Parameters
        ----------
        *exc_info : object
            Exception information. Ignored, so exceptions propagate.
        '''
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    @property
    def explained_variance(self) -> float:
        r'''
        In-situ explained variance over all intercepted calls.

        Returns
        -------
        float
            ``1 - residual energy / signal energy`` in the normalised
            space, or NaN when nothing has been reconstructed yet
            (including in identity mode).
        '''
        signal = float(self._signal.sum())
        if signal <= 0.0:
            return float("nan")
        return 1.0 - float(self._residual.sum()) / signal

    def step_statistics(self) -> Optional[dict]:
        r'''
        Reconstruction statistics per autoregressive step.

        Returns
        -------
        dict or None
            ``step``, ``explained_variance``, ``mean_signal_energy``
            (mean squared norm of a normalised token vector),
            ``n_vectors`` and ``n_modified_tokens`` (tokens on which
            the modified feature fired), each an array over steps;
            entries are NaN for steps with nothing reconstructed.
            None when step statistics were not requested.
        '''
        if self.steps_per_forecast is None:
            return None
        explained = np.full(self._signal.shape, np.nan)
        energy = np.full(self._signal.shape, np.nan)
        filled = self._signal > 0.0
        explained[filled] = (
            1.0 - self._residual[filled] / self._signal[filled]
        )
        counted = self._vectors > 0
        energy[counted] = self._signal[counted] / self._vectors[counted]
        return {
            "step": np.arange(self._signal.size),
            "explained_variance": explained,
            "mean_signal_energy": energy,
            "n_vectors": self._vectors.copy(),
            "n_modified_tokens": self._modified.copy(),
        }
