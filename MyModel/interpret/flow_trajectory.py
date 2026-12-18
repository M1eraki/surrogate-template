#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
#
#    Copyright (C) 2026  Chaopeng Ji

r'''Flow-matching trajectories and per-timestep activation statistics.

The same-arch flow model is sampled by explicit Euler integration from
noise at ``t = 0`` to the normalised residual at ``t = 1``
(:py:meth:`SameArchFlowForecastModule._sample_residual`).  A sparse
autoencoder trained on its residual stream sees activations from every
pseudo-time of that grid, so this module provides

* :func:`euler_trajectory`, the same integration with the initial
  noise supplied by the caller and a callback after every network
  call, so activations can be read along a sampling trajectory
  (collection A2);
* :func:`interpolant_state`, the training interpolant
  ``(1 - t) * noise + t * residual`` (collection A1);
* :func:`flow_condition_and_residual`, the normalised condition and
  residual of a dataset sample, built as the training module builds
  them;
* :class:`TimestepMoments`, streaming statistics of the per-vector
  normalised activations ``x = (h - mean(h)) / ||h - mean(h)||`` per
  pseudo-time step, enough to split their variance exactly into a
  between-step part and, within each step, token, weather and noise
  parts, overall and per channel;
* :class:`TrajectoryGram` and :func:`trajectory_statistics`, the mean
  inner products of the same vector (snapshot, seed, token) at every
  pair of steps, which measure how much one token's activation moves
  along its own trajectory.
'''

# System modules
import logging
from typing import Callable, Dict, List, Optional, Tuple

# External modules
import numpy as np
import torch

# Internal modules
from MyModel.interpret.activation_data import sample_normalisation


main_logger = logging.getLogger(__name__)


__all__ = [
    "TimestepMoments",
    "TrajectoryGram",
    "euler_time_grid",
    "euler_trajectory",
    "flow_condition_and_residual",
    "interpolant_state",
    "trajectory_statistics",
]


# Floor of variances and norms before logarithms and divisions.
_TINY = 1e-30

StepCallback = Callable[[int, torch.Tensor, torch.Tensor], None]


def euler_time_grid(
        n_steps: int,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    r'''
    Return the pseudo-times of an explicit Euler flow integration.

    The grid is ``0, 1/n, ..., (n - 1)/n``, exactly the grid of
    :py:meth:`SameArchFlowForecastModule._sample_residual`.

    Parameters
    ----------
    n_steps : int
        Number of Euler steps.
    device : torch.device, optional, default = None
        Device of the returned grid.
    dtype : torch.dtype, optional, default = torch.float32
        Dtype of the returned grid.

    Returns
    -------
    torch.Tensor
        Pseudo-times shaped ``(n_steps,)``.

    Raises
    ------
    ValueError
        If ``n_steps`` is not positive.

    Examples
    --------
    >>> euler_time_grid(4).tolist()
    [0.0, 0.25, 0.5, 0.75]
    '''
    if int(n_steps) <= 0:
        raise ValueError(f"n_steps must be positive, got {n_steps}.")
    return torch.linspace(
        0.0, 1.0, steps=int(n_steps) + 1, device=device, dtype=dtype,
    )[:-1]


def euler_trajectory(
        network: torch.nn.Module,
        cond_norm: torch.Tensor,
        noise: torch.Tensor,
        n_steps: int,
        step_callback: Optional[StepCallback] = None,
) -> torch.Tensor:
    r'''
    Integrate the flow from given noise, as the forecast module does.

    The operations are those of
    :py:meth:`SameArchFlowForecastModule._sample_residual` in the same
    order, so with ``noise = randn_like(cond_norm) * noise_std`` drawn
    from the same generator state the result is identical bit for bit.
    Supplying the noise lets several trajectories share or differ in it
    on purpose.

    Parameters
    ----------
    network : torch.nn.Module
        Velocity network called as ``network(x, pseudo_time=t)`` with
        ``x = cat(state, cond_norm)`` on the channel axis.
    cond_norm : torch.Tensor
        Normalised condition shaped ``(batch, channels, ...)``.
    noise : torch.Tensor
        Initial state at ``t = 0``, shaped like ``cond_norm``.
    n_steps : int
        Number of Euler steps.
    step_callback : callable, optional, default = None
        Called as ``step_callback(step, pseudo_time, state)`` right
        after the network call of every step, with the step index, the
        ``(batch, 1)`` pseudo-time and the state fed to the network.
        Activations recorded by a forward hook during that call are
        therefore still the current ones.

    Returns
    -------
    torch.Tensor
        State at ``t = 1``, the sampled normalised residual.

    Raises
    ------
    ValueError
        If ``noise`` and ``cond_norm`` differ in shape or ``n_steps``
        is not positive.

    Examples
    --------
    >>> noise = torch.randn_like(cond_norm)  # doctest: +SKIP
    >>> residual = euler_trajectory(
    ...     module.network, cond_norm, noise, 25,
    ... )  # doctest: +SKIP
    '''
    if noise.shape != cond_norm.shape:
        raise ValueError(
            f"noise has shape {tuple(noise.shape)}, expected the "
            f"condition's {tuple(cond_norm.shape)}."
        )
    time_grid = euler_time_grid(
        n_steps, device=cond_norm.device, dtype=cond_norm.dtype,
    )
    delta_t = 1.0 / float(n_steps)
    dynamics = noise
    for step, t_value in enumerate(time_grid):
        pseudo_time = torch.full(
            (dynamics.size(0), 1),
            float(t_value),
            device=dynamics.device,
            dtype=dynamics.dtype,
        )
        model_input = torch.cat((dynamics, cond_norm), dim=1)
        velocity = network(model_input, pseudo_time=pseudo_time)
        if step_callback is not None:
            step_callback(step, pseudo_time, dynamics)
        dynamics = dynamics + delta_t * velocity
    return dynamics


def interpolant_state(
        noise: torch.Tensor,
        target: torch.Tensor,
        pseudo_time: torch.Tensor,
) -> torch.Tensor:
    r'''
    Return the training interpolant ``(1 - t) * noise + t * target``.

    It is computed with ``torch.lerp`` as in
    :py:meth:`SameArchFlowTrainModule._build_training_tensors`.

    Parameters
    ----------
    noise : torch.Tensor
        State at ``t = 0``, shaped ``(batch, ...)``.
    target : torch.Tensor
        State at ``t = 1``, shaped like ``noise``.
    pseudo_time : torch.Tensor
        One pseudo-time per sample, ``(batch,)`` or ``(batch, 1)``.

    Returns
    -------
    torch.Tensor
        Interpolated state shaped like ``noise``.

    Raises
    ------
    ValueError
        If ``noise`` and ``target`` differ in shape or ``pseudo_time``
        does not hold one value per sample.

    Examples
    --------
    >>> state = interpolant_state(
    ...     torch.zeros(2, 3), torch.ones(2, 3), torch.tensor([0.0, 0.5]),
    ... )
    >>> state[:, 0].tolist()
    [0.0, 0.5]
    '''
    if noise.shape != target.shape:
        raise ValueError(
            f"noise has shape {tuple(noise.shape)}, target "
            f"{tuple(target.shape)}."
        )
    if pseudo_time.numel() != noise.shape[0]:
        raise ValueError(
            f"Expected {noise.shape[0]} pseudo-times, got "
            f"{pseudo_time.numel()}."
        )
    weight = pseudo_time.reshape(-1, *([1] * (noise.ndim - 1))).to(noise)
    return torch.lerp(noise, target, weight)


def flow_condition_and_residual(
        module: object,
        truth: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r'''
    Return the normalised condition and residual of dataset samples.

    The current state is ``truth[:, -2]`` and the next one
    ``truth[:, -1]``, as in
    :py:meth:`SameArchFlowTrainModule._build_training_tensors`; the
    condition goes through ``module._normalize_input`` and the residual
    through ``(r - res_mean) / (res_std + epsilon)``, the training
    module's ``_normalize_residual``.

    Parameters
    ----------
    module : object
        Flow forecast module providing ``level_var_indices``,
        ``surface_var_indices``, ``level_count``,
        ``surface_level_index``, ``res_mean``, ``res_std``, ``epsilon``
        and ``_normalize_input``.
    truth : torch.Tensor
        Samples shaped ``(batch, time, var, level, x, y)`` with at least
        two time steps, on the module's device.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        Normalised condition and normalised residual, each shaped
        ``(batch, channels, x, y)``.

    Raises
    ------
    ValueError
        If ``truth`` is not six-dimensional with two time steps or more.

    Examples
    --------
    >>> cond_norm, residual_norm = flow_condition_and_residual(
    ...     module, batch["truth"],
    ... )  # doctest: +SKIP
    '''
    # Imported here: loading the modules package pulls in the training
    # stack, which the statistics alone do not need.
    from MyModel.modules.same_arch_flow_utils import (
        broadcast_channel_stats,
        flatten_truth_to_channels,
    )

    if truth.ndim != 6 or truth.shape[1] < 2:
        raise ValueError(
            "Expected truth shaped (batch, time, var, level, x, y) with "
            f"two time steps or more, got {tuple(truth.shape)}."
        )
    current, following = [
        flatten_truth_to_channels(
            truth=truth[:, index],
            level_var_indices=module.level_var_indices,
            surface_var_indices=module.surface_var_indices,
            level_count=module.level_count,
            surface_level_index=module.surface_level_index,
        )
        for index in (-2, -1)
    ]
    cond_norm = module._normalize_input(current)
    residual = following - current
    res_mean = broadcast_channel_stats(module.res_mean, residual)
    res_std = broadcast_channel_stats(module.res_std, residual)
    residual_norm = (residual - res_mean) / (res_std + module.epsilon)
    return cond_norm, residual_norm


def _relative_log_scale(variance: np.ndarray) -> np.ndarray:
    r'''
    Return log standard deviations relative to their feature mean.

    Parameters
    ----------
    variance : np.ndarray
        Variances with features on the last axis.

    Returns
    -------
    np.ndarray
        ``log(sigma_i) - mean_i log(sigma_i)``, same shape; NaN where
        the input is NaN.

    Examples
    --------
    >>> _relative_log_scale(np.array([1.0, np.e ** 2])).tolist()
    [-0.5, 0.5]
    '''
    log_scale = 0.5 * np.log(np.clip(variance, _TINY, None))
    return log_scale - log_scale.mean(axis=-1, keepdims=True)


def _dispersion_and_floor(
        variance: np.ndarray,
        half_variance: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    r'''
    Return the channel-scale dispersion per step and its sampling floor.

    With ``r_ki`` the log standard deviation of channel ``i`` at step
    ``k`` relative to its channel mean, the dispersion is
    ``std_i(r_ki - mean_k r_ki)``: how far the relative channel scales
    of a step lie from their average over steps.  The floor is
    ``std_i(r1_ki - r2_ki) / 2`` from the two halves of the snapshots,
    the sampling spread of the full-sample ``r_ki``.

    Parameters
    ----------
    variance : np.ndarray
        Channel variances ``(steps, channels)``.
    half_variance : np.ndarray
        Channel variances of the halves ``(steps, 2, channels)``.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Dispersion and floor, each ``(steps,)``.

    Examples
    --------
    >>> variance = np.ones((2, 3))
    >>> _dispersion_and_floor(variance, np.ones((2, 2, 3)))[0].tolist()
    [0.0, 0.0]
    '''
    log_scale = _relative_log_scale(variance)
    dispersion = (log_scale - log_scale.mean(axis=0)).std(axis=1)
    half_log_scale = _relative_log_scale(half_variance)
    floor = 0.5 * (
        half_log_scale[:, 0] - half_log_scale[:, 1]
    ).std(axis=1)
    return dispersion, floor


def _seed_factor(n_seeds: int) -> float:
    r'''
    Return ``R / (R - 1)``, the unbiasing factor of a spread over seeds.

    Parameters
    ----------
    n_seeds : int
        Seeds per snapshot ``R``.

    Returns
    -------
    float
        ``R / (R - 1)``, or NaN for a single seed, whose spread is
        undefined.

    Examples
    --------
    >>> _seed_factor(4)
    1.3333333333333333
    '''
    if int(n_seeds) < 2:
        return float("nan")
    return float(n_seeds) / (float(n_seeds) - 1.0)


def _split_channel_variance(
        second: np.ndarray,
        seed_second: np.ndarray,
        mean: np.ndarray,
        seed_factor: float,
) -> Tuple[np.ndarray, np.ndarray]:
    r'''
    Split channel variances into a signal and a noise part.

    With ``E[x_i^2]`` (``second``), ``E[xbar_i^2]`` of the seed means
    (``seed_second``) and ``E[x_i]`` (``mean``), the unbiased spread
    over seeds is ``noise_i = (E[x_i^2] - E[xbar_i^2]) R / (R - 1)``
    and the signal is the variance of the seed means without the
    noise left in them, ``signal_i = Var(xbar_i) - noise_i / R``, so
    ``signal_i + noise_i`` is the channel variance.

    Parameters
    ----------
    second : np.ndarray
        Second moments of ``x`` per channel.
    seed_second : np.ndarray
        Second moments of the seed means per channel, same shape.
    mean : np.ndarray
        Means per channel, same shape.
    seed_factor : float
        ``R / (R - 1)`` from :func:`_seed_factor`; NaN for one seed,
        which makes both parts NaN.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Signal and noise variances, shaped like ``second``.

    Examples
    --------
    >>> _split_channel_variance(
    ...     np.array([2.0]), np.array([1.5]), np.array([1.0]), 2.0,
    ... )
    (array([0.]), array([1.]))
    '''
    spread = second - seed_second
    noise = spread * seed_factor
    signal = seed_second - np.square(mean) - spread * (seed_factor - 1.0)
    return signal, noise


def _cosine_matrix(vectors: np.ndarray) -> np.ndarray:
    r'''
    Return the pairwise cosine similarity of row vectors.

    Parameters
    ----------
    vectors : np.ndarray
        Rows shaped ``(n, d)``.

    Returns
    -------
    np.ndarray
        ``(n, n)`` cosines; 0 where a row is zero.

    Examples
    --------
    >>> _cosine_matrix(np.array([[1.0, 0.0], [1.0, 1.0]]))[0, 1].round(4)
    0.7071
    '''
    norms = np.linalg.norm(vectors, axis=1)
    return (vectors @ vectors.T) / np.maximum(
        np.outer(norms, norms), _TINY,
    )


class TimestepMoments:
    r'''
    Stream per-timestep statistics of per-vector normalised activations.

    Every activation vector ``h`` of the probed block is normalised as
    the strict SAE does online, ``x = (h - mean(h)) / ||h - mean(h)||``
    (:func:`sample_normalisation`).  Batches hold ``n_seeds`` noise
    draws of every snapshot next to each other: row ``s * n_seeds + r``
    is snapshot ``s``, seed ``r``.  Sums are kept in float64, so that
    for every step ``k``, with ``nu_kj`` the mean of token ``j``,
    ``nu_k`` the mean over tokens and ``xbar_sj`` the mean over seeds,

    .. math::

        E||x - \nu_k||^2 &= \underbrace{\overline{||\nu_{kj} -
        \nu_k||^2}}_{\text{token}} + \underbrace{\overline{||\bar
        x_{sj} - \nu_{kj}||^2}}_{\text{weather}} +
        \underbrace{\overline{||x - \bar x_{sj}||^2}}_{\text{noise}}, \\
        \text{total} &= \text{mean}_k\, E||x - \nu_k||^2
        + \underbrace{\text{mean}_k ||\nu_k - \bar\nu||^2}_{
        \text{between}},

    hold exactly, ``nu_bar`` being the mean of the ``nu_k``.  The noise
    part uses the biased variance over the seeds and the weather part
    keeps ``1 / n_seeds`` of it; ``noise_corrected`` and
    ``weather_corrected`` move that share, keeping their sum.  The same
    split is made per channel (``channel_signal_variance``, token plus
    weather, and ``channel_noise_variance``).  With a single seed noise
    cannot be told from weather: ``noise`` is 0, the corrected parts,
    their shares and the channel split are NaN, and ``weather_noise``
    (their sum, ``within - token``) remains.

    With ``normalise=False`` the same statistics are taken of the raw
    activations ``h`` instead of ``x``; the identities above hold for
    any vectors, unit or not.  The ``raw_*`` statistics are those of
    ``h`` in both modes.

    Snapshots are also split into two halves (``halves``), whose
    separate means and channel variances give sampling floors for the
    step means and the channel-scale dispersions.

    Parameters
    ----------
    n_steps : int
        Number of pseudo-time steps.
    n_seeds : int
        Noise draws per snapshot, at least 1; at least 2 to tell noise
        from weather.
    normalise : bool, optional, default = True
        If True, the statistics are of the per-vector normalised ``x``
        the SAE sees; if False, of the raw activations ``h``.

    Attributes
    ----------
    n_steps : int
        Number of pseudo-time steps.
    n_seeds : int
        Noise draws per snapshot.
    normalise : bool
        Whether the statistics are of ``x`` (True) or ``h`` (False).
    n_tokens : int or None
        Tokens per snapshot, set by the first update.
    n_features : int or None
        Activation width, set by the first update.

    Raises
    ------
    ValueError
        If ``n_steps`` or ``n_seeds`` is not positive.

    Examples
    --------
    >>> moments = TimestepMoments(n_steps=25, n_seeds=4)
    >>> _ = moments.update(0, hidden, halves)  # doctest: +SKIP
    >>> summary = moments.summary()  # doctest: +SKIP
    '''

    def __init__(
            self,
            n_steps: int,
            n_seeds: int,
            normalise: bool = True,
    ) -> None:
        if int(n_steps) <= 0:
            raise ValueError(f"n_steps must be positive, got {n_steps}.")
        if int(n_seeds) < 1:
            raise ValueError(f"n_seeds must be positive, got {n_seeds}.")
        self.n_steps = int(n_steps)
        self.n_seeds = int(n_seeds)
        self.normalise = bool(normalise)
        self.n_tokens: Optional[int] = None
        self.n_features: Optional[int] = None
        self._token_sum: Optional[torch.Tensor] = None
        self._channel_sq_sum: Optional[torch.Tensor] = None
        self._seed_channel_sq_sum: Optional[torch.Tensor] = None
        self._half_sum: Optional[torch.Tensor] = None
        self._half_sq_sum: Optional[torch.Tensor] = None
        self._half_seed_sq_sum: Optional[torch.Tensor] = None
        self._raw_sums: Optional[torch.Tensor] = None
        self._count = np.zeros(self.n_steps, dtype=np.int64)
        self._half_count = np.zeros((self.n_steps, 2), dtype=np.int64)

    def _allocate(
            self,
            n_tokens: int,
            n_features: int,
            device: torch.device,
    ) -> None:
        r'''
        Allocate the float64 accumulators on the activations' device.

        Parameters
        ----------
        n_tokens : int
            Tokens per snapshot.
        n_features : int
            Activation width.
        device : torch.device
            Device of the activations.
        '''
        n_steps = self.n_steps
        options = {"dtype": torch.float64, "device": device}
        self._token_sum = torch.zeros(
            n_steps, n_tokens, n_features, **options,
        )
        self._channel_sq_sum = torch.zeros(n_steps, n_features, **options)
        self._seed_channel_sq_sum = torch.zeros(
            n_steps, n_features, **options,
        )
        self._half_sum = torch.zeros(n_steps, 2, n_features, **options)
        self._half_sq_sum = torch.zeros(n_steps, 2, n_features, **options)
        self._half_seed_sq_sum = torch.zeros(
            n_steps, 2, n_features, **options,
        )
        # Sums of the raw centred norm, its square, the raw feature
        # mean and its square.
        self._raw_sums = torch.zeros(4, n_steps, **options)
        self.n_tokens = int(n_tokens)
        self.n_features = int(n_features)

    def _validate_update(
            self,
            step: int,
            hidden: torch.Tensor,
            halves: object,
    ) -> Tuple[int, torch.Tensor]:
        r'''
        Check one update and return its snapshot count and halves.

        Parameters
        ----------
        step : int
            Pseudo-time step index.
        hidden : torch.Tensor
            Raw activations ``(n_snapshots * n_seeds, tokens, features)``.
        halves : array-like
            Half (0 or 1) of every snapshot of the batch.

        Returns
        -------
        Tuple[int, torch.Tensor]
            Number of snapshots and the halves as a long tensor on the
            activations' device.

        Raises
        ------
        IndexError
            If ``step`` is outside ``[0, n_steps)``.
        ValueError
            If the activations are not three-dimensional, their batch
            is not a multiple of ``n_seeds``, their token or feature
            count changed, or ``halves`` has the wrong length or a
            value other than 0 and 1.
        '''
        if not 0 <= int(step) < self.n_steps:
            raise IndexError(
                f"step={step} is outside [0, {self.n_steps})."
            )
        if hidden.ndim != 3:
            raise ValueError(
                "Expected activations shaped (batch, token, feature), "
                f"got {tuple(hidden.shape)}."
            )
        if hidden.shape[0] % self.n_seeds != 0:
            raise ValueError(
                f"Batch of {hidden.shape[0]} is not a multiple of "
                f"n_seeds={self.n_seeds}."
            )
        shape = (int(hidden.shape[1]), int(hidden.shape[2]))
        if self.n_tokens is not None and shape != (
                self.n_tokens, self.n_features,
        ):
            raise ValueError(
                f"Activations have (token, feature) shape {shape}, "
                f"expected {(self.n_tokens, self.n_features)}."
            )
        n_snapshots = int(hidden.shape[0]) // self.n_seeds
        halves = torch.as_tensor(
            halves, dtype=torch.long, device=hidden.device,
        ).reshape(-1)
        if halves.numel() != n_snapshots:
            raise ValueError(
                f"Expected {n_snapshots} halves, got {halves.numel()}."
            )
        if bool(((halves < 0) | (halves > 1)).any()):
            raise ValueError("halves must hold 0 or 1 only.")
        return n_snapshots, halves

    def update(
            self,
            step: int,
            hidden: torch.Tensor,
            halves: object,
    ) -> torch.Tensor:
        r'''
        Add the activations of one network call at one step.

        Parameters
        ----------
        step : int
            Pseudo-time step index in ``[0, n_steps)``.
        hidden : torch.Tensor
            Raw block output ``(n_snapshots * n_seeds, tokens,
            features)``, the seeds of a snapshot in adjacent rows.
        halves : array-like
            Half (0 or 1) of every snapshot, ``(n_snapshots,)``.

        Returns
        -------
        torch.Tensor
            The vectors the statistics were taken of, float32, shaped
            like ``hidden``: the normalised ``x``, or a copy of the raw
            activations when ``normalise`` is False.

        Raises
        ------
        IndexError
            If ``step`` is out of range.
        ValueError
            If the activations or halves are inconsistent, see
            :meth:`_validate_update`.

        Examples
        --------
        >>> moments = TimestepMoments(n_steps=1, n_seeds=2)
        >>> x = moments.update(0, torch.randn(4, 3, 5), [0, 1])
        >>> x.shape
        torch.Size([4, 3, 5])
        '''
        n_snapshots, halves = self._validate_update(step, hidden, halves)
        if self._token_sum is None:
            self._allocate(
                int(hidden.shape[1]), int(hidden.shape[2]), hidden.device,
            )
        normalised, raw_mean, raw_norm = sample_normalisation(hidden)
        # A copy, so vectors kept by the caller (TrajectoryGram) never
        # alias a buffer the network may reuse.
        x = normalised if self.normalise else hidden.float().clone()
        grouped = x.double().reshape(
            n_snapshots, self.n_seeds, self.n_tokens, self.n_features,
        )
        squares = grouped.square()
        seed_squares = grouped.mean(dim=1).square()
        k = int(step)
        self._token_sum[k] += grouped.sum(dim=(0, 1))
        self._channel_sq_sum[k] += squares.sum(dim=(0, 1, 2))
        self._seed_channel_sq_sum[k] += seed_squares.sum(dim=(0, 1))
        self._half_sum[k].index_add_(0, halves, grouped.sum(dim=(1, 2)))
        self._half_sq_sum[k].index_add_(0, halves, squares.sum(dim=(1, 2)))
        self._half_seed_sq_sum[k].index_add_(
            0, halves, seed_squares.sum(dim=1),
        )
        raw_norm = raw_norm.double()
        raw_mean = raw_mean.double()
        self._raw_sums[:, k] += torch.stack((
            raw_norm.sum(),
            raw_norm.square().sum(),
            raw_mean.sum(),
            raw_mean.square().sum(),
        ))
        self._count[k] += n_snapshots
        self._half_count[k] += np.bincount(
            halves.cpu().numpy(), minlength=2,
        )
        return x

    def summary(self) -> Dict[str, np.ndarray]:
        r'''
        Return the step means and the variance decomposition.

        Returns
        -------
        Dict[str, np.ndarray]
            Float64 arrays (``K`` steps, ``J`` tokens, ``D`` features):

            * ``n_snapshots`` ``(K,)``, ``half_snapshots`` ``(K, 2)``;
            * ``nu`` ``(K, D)``, ``nu_token`` ``(K, J, D)``, ``nu_bar``
              ``(D,)``, ``half_nu`` ``(K, 2, D)``, ``nu_norm`` and
              ``shift_sq`` (``||nu_k - nu_bar||^2``) ``(K,)``;
            * ``nu_cosine`` and ``shift_cosine`` ``(K, K)``, cosines of
              the ``nu_k`` and of the ``nu_k - nu_bar``;
            * ``squared_norm``, ``within``, ``token``, ``weather``,
              ``noise``, ``weather_corrected``, ``noise_corrected``
              and ``weather_noise`` (``weather + noise``) ``(K,)``;
            * scalars ``total``, ``between`` and the shares of
              ``total``: ``between_share``, ``token_share``,
              ``weather_share``, ``noise_share`` (corrected parts, so
              the four add up to 1) and ``weather_noise_share``
              (``between``, ``token`` and it add up to 1 for any
              number of seeds);
            * ``channel_variance``, ``channel_signal_variance`` and
              ``channel_noise_variance`` ``(K, D)``;
            * ``channel_dispersion``, ``signal_dispersion`` and
              ``noise_dispersion`` ``(K,)`` with their split-half
              floors ``channel_floor``, ``signal_floor`` and
              ``noise_floor`` (see :func:`_dispersion_and_floor`);
            * ``nu_sampling`` ``(K,)``, ``||nu1_k - nu2_k|| / 2``;
            * ``raw_norm_mean``, ``raw_norm_std``, ``raw_mean_mean``,
              ``raw_mean_std`` ``(K,)``, the raw centred norm and
              feature mean removed by the normalisation;
            * ``token_signal`` ``(J,)``, ``mean_k ||nu_kj -
              mean_k nu_kj||^2``.

            Half statistics are NaN when a half holds no snapshot.

        Raises
        ------
        ValueError
            If nothing was accumulated or a step has no snapshot.

        Examples
        --------
        >>> moments.summary()["between_share"]  # doctest: +SKIP
        0.031
        '''
        if self._token_sum is None:
            raise ValueError("No activations were accumulated.")
        if np.any(self._count == 0):
            raise ValueError(
                "Every step needs at least one snapshot, got counts "
                f"{self._count.tolist()}."
            )
        n_seeds = float(self.n_seeds)
        n_tokens = float(self.n_tokens)
        counts = self._count.astype(np.float64)
        n_vectors = counts * n_seeds * n_tokens

        nu_token = (
            self._token_sum.cpu().numpy()
            / (counts * n_seeds)[:, None, None]
        )
        nu = nu_token.mean(axis=1)
        nu_bar = nu.mean(axis=0)
        second = self._channel_sq_sum.cpu().numpy() / n_vectors[:, None]
        seed_second = (
            self._seed_channel_sq_sum.cpu().numpy()
            / (counts * n_tokens)[:, None]
        )
        squared_norm = second.sum(axis=1)
        seed_mean_sq = seed_second.sum(axis=1)
        nu_sq = np.square(nu).sum(axis=1)
        token_mean_sq = np.square(nu_token).sum(axis=2).mean(axis=1)
        within = squared_norm - nu_sq
        token = token_mean_sq - nu_sq
        weather = seed_mean_sq - token_mean_sq
        noise = squared_norm - seed_mean_sq
        seed_factor = _seed_factor(self.n_seeds)
        noise_corrected = noise * seed_factor
        weather_corrected = weather + noise - noise_corrected
        shift = nu - nu_bar
        shift_sq = np.square(shift).sum(axis=1)
        between = np.float64(shift_sq.mean())
        total = np.float64(squared_norm.mean() - np.square(nu_bar).sum())

        channel_variance = second - np.square(nu)
        channel_signal, channel_noise = _split_channel_variance(
            second, seed_second, nu, seed_factor,
        )
        half_counts = self._half_count.astype(np.float64)
        half_vectors = (half_counts * n_seeds * n_tokens)[..., None]
        half_seed_means = (half_counts * n_tokens)[..., None]
        with np.errstate(divide="ignore", invalid="ignore"):
            half_nu = self._half_sum.cpu().numpy() / half_vectors
            half_second = self._half_sq_sum.cpu().numpy() / half_vectors
            half_seed_second = (
                self._half_seed_sq_sum.cpu().numpy() / half_seed_means
            )
            shares = np.array([
                between,
                token.mean(),
                weather_corrected.mean(),
                noise_corrected.mean(),
                (weather + noise).mean(),
            ]) / total
        half_signal, half_noise = _split_channel_variance(
            half_second, half_seed_second, half_nu, seed_factor,
        )
        dispersion, floor = _dispersion_and_floor(
            channel_variance, half_second - np.square(half_nu),
        )
        signal_dispersion, signal_floor = _dispersion_and_floor(
            channel_signal, half_signal,
        )
        noise_dispersion, noise_floor = _dispersion_and_floor(
            channel_noise, half_noise,
        )
        nu_sampling = 0.5 * np.linalg.norm(
            half_nu[:, 0] - half_nu[:, 1], axis=1,
        )

        raw = self._raw_sums.cpu().numpy() / n_vectors
        token_signal = np.square(
            nu_token - nu_token.mean(axis=0)
        ).sum(axis=2).mean(axis=0)
        return {
            "n_snapshots": self._count.copy(),
            "half_snapshots": self._half_count.copy(),
            "nu": nu,
            "nu_token": nu_token,
            "nu_bar": nu_bar,
            "half_nu": half_nu,
            "nu_norm": np.sqrt(nu_sq),
            "shift_sq": shift_sq,
            "nu_cosine": _cosine_matrix(nu),
            "shift_cosine": _cosine_matrix(shift),
            "squared_norm": squared_norm,
            "within": within,
            "token": token,
            "weather": weather,
            "noise": noise,
            "weather_corrected": weather_corrected,
            "noise_corrected": noise_corrected,
            "weather_noise": weather + noise,
            "total": total,
            "between": between,
            "between_share": shares[0],
            "token_share": shares[1],
            "weather_share": shares[2],
            "noise_share": shares[3],
            "weather_noise_share": shares[4],
            "channel_variance": channel_variance,
            "channel_signal_variance": channel_signal,
            "channel_noise_variance": channel_noise,
            "channel_dispersion": dispersion,
            "channel_floor": floor,
            "signal_dispersion": signal_dispersion,
            "signal_floor": signal_floor,
            "noise_dispersion": noise_dispersion,
            "noise_floor": noise_floor,
            "nu_sampling": nu_sampling,
            "raw_norm_mean": raw[0],
            "raw_norm_std": np.sqrt(
                np.clip(raw[1] - np.square(raw[0]), 0.0, None)
            ),
            "raw_mean_mean": raw[2],
            "raw_mean_std": np.sqrt(
                np.clip(raw[3] - np.square(raw[2]), 0.0, None)
            ),
            "token_signal": token_signal,
        }


class TrajectoryGram:
    r'''
    Accumulate the mean inner products of vectors along trajectories.

    For a batch of trajectories the normalised vectors ``x_k`` of every
    step ``k`` arrive in order ``0 ... n_steps - 1``, each row being
    the same (snapshot, seed, token) at every step.  The class keeps
    the vectors of the current batch until its last step and adds

    .. math::

        G_{km} = \overline{\langle x_k, x_m \rangle}

    over all vectors of all completed batches.  From ``G`` and the step
    means, :func:`trajectory_statistics` derives how far one vector
    moves along its own trajectory.  The vectors of one batch are held
    for all its steps, i.e. ``n_steps`` times the size of one ``x``.

    Parameters
    ----------
    n_steps : int
        Number of pseudo-time steps per trajectory.

    Attributes
    ----------
    n_steps : int
        Number of pseudo-time steps per trajectory.

    Raises
    ------
    ValueError
        If ``n_steps`` is not positive.

    Examples
    --------
    >>> gram = TrajectoryGram(n_steps=2)
    >>> gram.update(0, torch.tensor([[1.0, 0.0]]))
    >>> gram.update(1, torch.tensor([[0.0, 1.0]]))
    >>> gram.summary().tolist()
    [[1.0, 0.0], [0.0, 1.0]]
    '''

    def __init__(self, n_steps: int) -> None:
        if int(n_steps) <= 0:
            raise ValueError(f"n_steps must be positive, got {n_steps}.")
        self.n_steps = int(n_steps)
        self._gram = np.zeros((self.n_steps, self.n_steps))
        self._n_vectors = 0
        self._stored: List[torch.Tensor] = []

    def update(self, step: int, x: torch.Tensor) -> None:
        r'''
        Add the vectors of the current batch at the next step.

        Parameters
        ----------
        step : int
            Step index; must follow the previous one of the batch,
            starting at 0.
        x : torch.Tensor
            Vectors with features on the last axis, the same rows at
            every step of the batch.

        Raises
        ------
        ValueError
            If the step is not the next one of the current batch or the
            vectors changed shape within the batch.
        '''
        k = int(step)
        if k != len(self._stored):
            raise ValueError(
                f"Expected step {len(self._stored)} of the current "
                f"trajectories, got {step}."
            )
        if self._stored and x.shape != self._stored[0].shape:
            raise ValueError(
                f"Vectors changed shape within the trajectories: "
                f"{tuple(x.shape)} after {tuple(self._stored[0].shape)}."
            )
        # Products of float32 values are exact in float64, so the Gram
        # matrix agrees with the float64 moments to rounding.
        x64 = x.double()
        values = torch.stack([
            (x64 * other.double()).sum(dim=-1).sum()
            for other in [*self._stored, x]
        ]).cpu().numpy()
        self._gram[k, :k + 1] += values
        self._gram[:k, k] += values[:-1]
        if k == self.n_steps - 1:
            self._n_vectors += x.numel() // x.shape[-1]
            self._stored = []
        else:
            self._stored.append(x)

    def summary(self) -> np.ndarray:
        r'''
        Return the mean inner products ``G`` over completed batches.

        Returns
        -------
        np.ndarray
            ``(n_steps, n_steps)`` symmetric matrix.

        Raises
        ------
        ValueError
            If a batch is incomplete or no batch was completed.
        '''
        if self._stored:
            raise ValueError(
                f"The current trajectories stopped after "
                f"{len(self._stored)} of {self.n_steps} steps."
            )
        if self._n_vectors == 0:
            raise ValueError("No complete trajectories were accumulated.")
        return self._gram / float(self._n_vectors)


def trajectory_statistics(
        gram: np.ndarray,
        summary: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    r'''
    Derive along-trajectory statistics from ``G`` and the step means.

    With ``xtilde`` the mean of one vector over the steps of its own
    trajectory, the total variance splits as

    .. math::

        \text{total} = \underbrace{\overline{\text{mean}_k ||x_k -
        \tilde x||^2}}_{\text{along } t} + \overline{||\tilde x -
        \bar\nu||^2},

    and the anomaly correlations of the same vector at two steps are

    .. math::

        \rho_{km} = \frac{\overline{\langle x_k - c_k, x_m - c_m
        \rangle}}{\sqrt{\overline{||x_k - c_k||^2}\,
        \overline{||x_m - c_m||^2}}}

    with the centre ``c_k = nu_k`` (step mean) or ``c_k = nu_kj``
    (step and token mean, removing the fixed geography).

    Parameters
    ----------
    gram : np.ndarray
        ``(K, K)`` output of :meth:`TrajectoryGram.summary`.
    summary : Dict[str, np.ndarray]
        :meth:`TimestepMoments.summary` of the same vectors.

    Returns
    -------
    Dict[str, np.ndarray]
        ``traj_gram`` ``(K, K)``; ``traj_distance`` ``(K, K)``, the mean
        squared distance ``||x_k - x_m||^2`` of the same vector at two
        steps; ``traj_deviation`` ``(K,)``, the mean
        ``||x_k - xtilde||^2``; ``traj_t_variance`` and
        ``traj_t_share`` (of ``total``), the along-t part;
        ``traj_step_corr`` and ``traj_token_corr`` ``(K, K)``, the
        anomaly correlations with the two centres.

    Raises
    ------
    ValueError
        If ``gram`` does not match the number of steps.

    Examples
    --------
    >>> stats = trajectory_statistics(gram.summary(), moments.summary())
    ... # doctest: +SKIP
    '''
    nu = summary["nu"]
    nu_token = summary["nu_token"]
    if gram.shape != (nu.shape[0], nu.shape[0]):
        raise ValueError(
            f"gram has shape {gram.shape}, expected "
            f"{(nu.shape[0], nu.shape[0])}."
        )
    mean_all = gram.mean()
    diagonal = np.diag(gram)
    deviation = diagonal - 2.0 * gram.mean(axis=1) + mean_all
    t_variance = np.float64(deviation.mean())
    step_cov = gram - nu @ nu.T
    token_cov = gram - np.einsum(
        "kjd,mjd->km", nu_token, nu_token,
    ) / nu_token.shape[1]
    step_var = summary["within"]
    token_var = summary["within"] - summary["token"]
    return {
        "traj_gram": gram,
        "traj_distance": (
            diagonal[:, None] + diagonal[None, :] - 2.0 * gram
        ),
        "traj_deviation": deviation,
        "traj_t_variance": t_variance,
        "traj_t_share": t_variance / summary["total"],
        "traj_step_corr": step_cov / np.sqrt(
            np.maximum(np.outer(step_var, step_var), _TINY)
        ),
        "traj_token_corr": token_cov / np.sqrt(
            np.maximum(np.outer(token_var, token_var), _TINY)
        ),
    }
