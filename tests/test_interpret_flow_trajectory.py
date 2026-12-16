# -*- coding: utf-8 -*-
r'''Tests for MyModel/interpret/flow_trajectory.py.

Covers the Euler grid and trajectory (bit-for-bit against the forecast
module's sampler, step callback, observe-only hooks), the training
interpolant and condition/residual construction (against the training
module), the per-timestep moments (exact variance decomposition and
per-channel signal/noise split against brute force, halves, raw
statistics, validation errors, empty halves) and the along-trajectory
Gram matrix and statistics (against brute force, total-variance
identity, errors).
'''

# System modules
from types import SimpleNamespace

# External modules
import numpy as np
import pytest
import torch

# Internal modules
from MyModel.interpret.activation_data import sample_normalisation
from MyModel.interpret.flow_trajectory import (
    TimestepMoments,
    TrajectoryGram,
    _cosine_matrix,
    _relative_log_scale,
    _seed_factor,
    euler_time_grid,
    euler_trajectory,
    flow_condition_and_residual,
    interpolant_state,
    trajectory_statistics,
)
from MyModel.interpret.hooks import ActivationRecorder
from MyModel.modules.same_arch_flow_forecast_module import (
    SameArchFlowForecastModule,
)
from MyModel.modules.same_arch_flow_train_module import (
    SameArchFlowTrainModule,
)
from MyModel.modules.same_arch_flow_utils import sample_uniform_time


SEED = 19921225
N_CHANNELS = 3
OPTIONS = {"rtol": 1e-9, "atol": 1e-12}


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _TinyBlock(torch.nn.Module):
    r'''Residual block gated by the time embedding, as the real ones.'''

    def __init__(self, n_features: int, n_embedding: int) -> None:
        super().__init__()
        self.gate = torch.nn.Linear(n_embedding, n_features)
        self.mix = torch.nn.Linear(n_features, n_features)

    def forward(
            self,
            in_tensor: torch.Tensor,
            embedding: torch.Tensor,
    ) -> torch.Tensor:
        gate = self.gate(embedding).unsqueeze(1)
        return in_tensor + torch.tanh(self.mix(in_tensor) * gate)


class _TinyFlowNetwork(torch.nn.Module):
    r'''Velocity network with 2 x 2 patch tokens and time-gated blocks.'''

    def __init__(
            self,
            n_channels: int = N_CHANNELS,
            n_features: int = 6,
            n_blocks: int = 2,
            n_embedding: int = 4,
    ) -> None:
        super().__init__()
        self.embed = torch.nn.Linear(1, n_embedding)
        self.tokenizer = torch.nn.Conv2d(
            2 * n_channels, n_features, kernel_size=2, stride=2,
        )
        self.blocks = torch.nn.ModuleList(
            [_TinyBlock(n_features, n_embedding) for _ in range(n_blocks)]
        )
        self.head = torch.nn.ConvTranspose2d(
            n_features, n_channels, kernel_size=2, stride=2,
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: torch.Tensor,
    ) -> torch.Tensor:
        embedding = torch.sin(self.embed(pseudo_time))
        tokens = self.tokenizer(in_tensor)
        batch, width, n_w, n_h = tokens.shape
        hidden = tokens.flatten(2).transpose(1, 2)
        for block in self.blocks:
            hidden = block(hidden, embedding)
        grid = hidden.transpose(1, 2).reshape(batch, width, n_w, n_h)
        return self.head(grid)


class _FlowModuleStub:
    r'''Normalisation state of a flow module for 3 channels.'''

    def __init__(self) -> None:
        self.level_var_indices = (0,)
        self.surface_var_indices = (1,)
        self.level_count = 2
        self.surface_level_index = 0
        self.epsilon = 1e-8
        self.in_mean = torch.tensor([0.1, -0.2, 0.3])
        self.in_std = torch.tensor([1.5, 0.5, 2.0])
        self.res_mean = torch.tensor([0.05, 0.0, -0.1])
        self.res_std = torch.tensor([0.3, 0.7, 1.2])

    def _normalize_input(self, tensor: torch.Tensor) -> torch.Tensor:
        return SameArchFlowTrainModule._normalize_input(self, tensor)

    def _normalize_residual(self, tensor: torch.Tensor) -> torch.Tensor:
        return SameArchFlowTrainModule._normalize_residual(self, tensor)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _build_network() -> torch.nn.Module:
    r'''Return a seeded tiny velocity network in eval mode.'''
    torch.manual_seed(SEED)
    return _TinyFlowNetwork().eval()


def _make_condition(batch: int = 2) -> torch.Tensor:
    r'''Return a seeded normalised condition on a 4 x 4 grid.'''
    generator = torch.Generator().manual_seed(SEED)
    return torch.randn(batch, N_CHANNELS, 4, 4, generator=generator)


def _make_truth(batch: int = 2) -> torch.Tensor:
    r'''Return seeded samples shaped (batch, 2, var, level, x, y).'''
    generator = torch.Generator().manual_seed(SEED + 1)
    return torch.randn(batch, 2, 2, 2, 4, 4, generator=generator)


def _make_hidden(
        n_steps: int,
        n_batches: int,
        n_snapshots: int,
        n_seeds: int,
        n_tokens: int = 4,
        n_features: int = 5,
) -> np.ndarray:
    r'''Raw activations (step, batch, snapshot * seed, token, feature).

    Every step gets its own offset and every token its own pattern, so
    all parts of the decomposition are non-zero.
    '''
    rng = np.random.default_rng(seed=SEED)
    shape = (n_steps, n_batches, n_snapshots * n_seeds, n_tokens, n_features)
    hidden = rng.normal(size=shape)
    hidden += 2.0 * rng.normal(size=(n_steps, 1, 1, 1, n_features))
    hidden += rng.normal(size=(1, 1, 1, n_tokens, n_features))
    return hidden.astype(np.float32)


def _feed(
        moments: TimestepMoments,
        hidden: np.ndarray,
        halves: list,
        gram: TrajectoryGram = None,
) -> None:
    r'''Update moments (and Gram) batch by batch, steps in order.'''
    for batch in range(hidden.shape[1]):
        for step in range(hidden.shape[0]):
            x = moments.update(
                step, torch.from_numpy(hidden[step, batch]), halves[batch],
            )
            if gram is not None:
                gram.update(step, x)


def _normalised(hidden: np.ndarray, n_seeds: int) -> tuple:
    r'''Brute-force x (step, snapshot, seed, token, feature) and raw stats.

    Every (step, batch) slice is normalised on its own, exactly as it
    is fed, so the float32 values are identical.
    '''
    n_steps, n_batches, n_rows, n_tokens, n_features = hidden.shape
    parts = [
        [
            [
                value.double().numpy()
                for value in sample_normalisation(
                    torch.from_numpy(hidden[step, batch])
                )
            ]
            for batch in range(n_batches)
        ]
        for step in range(n_steps)
    ]
    x, mean, norm = (
        np.array([[part[index] for part in row] for row in parts])
        for index in range(3)
    )
    x = x.reshape(
        n_steps, n_batches * n_rows // n_seeds, n_seeds,
        n_tokens, n_features,
    )
    norm = norm.reshape(n_steps, -1)
    mean = mean.reshape(n_steps, -1)
    return x, mean, norm


def _squared_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    r'''Squared Euclidean distance over the last axis.'''
    return np.square(a - b).sum(axis=-1)


def _mean_inner(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    r'''(K, K) mean inner products of (K, S, R, J, D) vectors.'''
    n_vectors = np.prod(a.shape[1:-1])
    return np.einsum("ksrjd,msrjd->km", a, b) / n_vectors


def _correlation(anomaly: np.ndarray) -> np.ndarray:
    r'''(K, K) anomaly correlations of (K, S, R, J, D) anomalies.'''
    covariance = _mean_inner(anomaly, anomaly)
    scale = np.sqrt(np.diag(covariance))
    return covariance / np.outer(scale, scale)


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestFlowTrajectoryFunctional:
    r'''End-to-end tests against the project's flow modules.'''

    def test_euler_trajectory_matches_forecast_sampler(self) -> None:
        r'''Same generator state gives the forecast sampler's residual.'''
        network = _build_network()
        cond_norm = _make_condition()
        stub = SimpleNamespace(
            integration_steps=5, noise_std=0.7, network=network,
        )

        with torch.no_grad():
            torch.manual_seed(SEED)
            expected = SameArchFlowForecastModule._sample_residual(
                stub, cond_norm,
            )
            torch.manual_seed(SEED)
            noise = torch.randn_like(cond_norm) * 0.7
            actual = euler_trajectory(network, cond_norm, noise, 5)

        assert torch.equal(actual, expected)

    def test_condition_and_interpolant_match_training(self) -> None:
        r'''Condition, interpolant and target equal the training ones.'''
        module = _FlowModuleStub()
        truth = _make_truth()

        torch.manual_seed(SEED)
        flow_input, target, pseudo_time = (
            SameArchFlowTrainModule._build_training_tensors(module, truth)
        )
        cond_norm, residual_norm = flow_condition_and_residual(
            module, truth,
        )
        torch.manual_seed(SEED)
        noise = torch.randn_like(residual_norm)
        own_time = sample_uniform_time(residual_norm).view(-1, 1)
        state = interpolant_state(noise, residual_norm, own_time)

        torch.testing.assert_close(own_time, pseudo_time, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.cat((state, cond_norm), dim=1), flow_input,
            rtol=0, atol=0,
        )
        torch.testing.assert_close(
            residual_norm - noise, target, rtol=0, atol=0,
        )

    def test_recorded_activations_follow_the_trajectory(self) -> None:
        r'''Activations read in the callback are those of the fed state.'''
        network = _build_network()
        cond_norm = _make_condition()
        noise = torch.randn_like(cond_norm)
        recorder = ActivationRecorder(network, layer_index=1)
        seen = []

        def _on_step(
                step: int,
                pseudo_time: torch.Tensor,
                state: torch.Tensor,
        ) -> None:
            seen.append(
                (pseudo_time.clone(), state.clone(),
                 recorder.activations.clone())
            )

        with torch.no_grad():
            with recorder:
                hooked = euler_trajectory(
                    network, cond_norm, noise, 3, step_callback=_on_step,
                )
            plain = euler_trajectory(network, cond_norm, noise, 3)
            check = ActivationRecorder(network, layer_index=1)
            for pseudo_time, state, activations in seen:
                with check:
                    network(
                        torch.cat((state, cond_norm), dim=1),
                        pseudo_time=pseudo_time,
                    )
                torch.testing.assert_close(check.activations, activations)

        assert torch.equal(hooked, plain)
        assert len(seen) == 3

    def test_moments_decomposition_matches_brute_force(self) -> None:
        r'''Every summary statistic equals its direct definition.'''
        n_seeds = 3
        hidden = _make_hidden(
            n_steps=3, n_batches=2, n_snapshots=2, n_seeds=n_seeds,
        )
        moments = TimestepMoments(n_steps=3, n_seeds=n_seeds)

        _feed(moments, hidden, [[0, 1], [0, 1]])
        summary = moments.summary()

        x, raw_mean, raw_norm = _normalised(hidden, n_seeds)
        nu_token = x.mean(axis=(1, 2))
        nu = x.mean(axis=(1, 2, 3))
        nu_bar = x.mean(axis=(0, 1, 2, 3))
        seed_mean = x.mean(axis=2)
        within = _squared_distance(
            x, nu[:, None, None, None],
        ).mean(axis=(1, 2, 3))
        token = _squared_distance(nu_token, nu[:, None]).mean(axis=1)
        weather = _squared_distance(
            seed_mean, nu_token[:, None],
        ).mean(axis=(1, 2))
        noise = _squared_distance(
            x, seed_mean[:, :, None],
        ).mean(axis=(1, 2, 3))
        total = _squared_distance(x, nu_bar).mean()
        between = _squared_distance(nu, nu_bar).mean()
        np.testing.assert_allclose(summary["nu_token"], nu_token, **OPTIONS)
        np.testing.assert_allclose(summary["nu"], nu, **OPTIONS)
        np.testing.assert_allclose(summary["within"], within, **OPTIONS)
        np.testing.assert_allclose(summary["token"], token, **OPTIONS)
        np.testing.assert_allclose(summary["weather"], weather, **OPTIONS)
        np.testing.assert_allclose(summary["noise"], noise, **OPTIONS)
        np.testing.assert_allclose(summary["total"], total, **OPTIONS)
        np.testing.assert_allclose(summary["between"], between, **OPTIONS)
        np.testing.assert_allclose(
            summary["channel_variance"], x.var(axis=(1, 2, 3)), **OPTIONS,
        )
        np.testing.assert_allclose(
            summary["raw_norm_mean"], raw_norm.mean(axis=1), **OPTIONS,
        )
        np.testing.assert_allclose(
            summary["raw_norm_std"], raw_norm.std(axis=1), rtol=1e-6,
        )
        np.testing.assert_allclose(
            summary["raw_mean_mean"], raw_mean.mean(axis=1), **OPTIONS,
        )
        np.testing.assert_allclose(
            summary["raw_mean_std"], raw_mean.std(axis=1), rtol=1e-6,
        )
        np.testing.assert_allclose(
            summary["token_signal"],
            _squared_distance(nu_token, nu_token.mean(axis=0)).mean(axis=0),
            **OPTIONS,
        )

    def test_channel_signal_noise_split_matches_brute_force(self) -> None:
        r'''Channel noise is the seed spread, signal the rest of it.'''
        n_seeds = 3
        hidden = _make_hidden(
            n_steps=2, n_batches=2, n_snapshots=3, n_seeds=n_seeds,
        )
        moments = TimestepMoments(n_steps=2, n_seeds=n_seeds)

        _feed(moments, hidden, [[0, 1, 0], [1, 0, 1]])
        summary = moments.summary()

        x, _, _ = _normalised(hidden, n_seeds)
        noise = x.var(axis=2, ddof=1).mean(axis=(1, 2))
        signal = x.mean(axis=2).var(axis=(1, 2)) - noise / n_seeds
        np.testing.assert_allclose(
            summary["channel_noise_variance"], noise, **OPTIONS,
        )
        np.testing.assert_allclose(
            summary["channel_signal_variance"], signal, **OPTIONS,
        )
        np.testing.assert_allclose(
            summary["channel_signal_variance"]
            + summary["channel_noise_variance"],
            summary["channel_variance"], **OPTIONS,
        )
        for name in ("signal", "noise"):
            assert np.all(np.isfinite(summary[f"{name}_dispersion"]))
            assert np.all(np.isfinite(summary[f"{name}_floor"]))

    def test_raw_moments_match_brute_force(self) -> None:
        r'''normalise=False takes the statistics of the raw activations.'''
        n_seeds = 2
        hidden = _make_hidden(
            n_steps=2, n_batches=2, n_snapshots=2, n_seeds=n_seeds,
        )
        moments = TimestepMoments(
            n_steps=2, n_seeds=n_seeds, normalise=False,
        )
        normalised = TimestepMoments(n_steps=2, n_seeds=n_seeds)
        gram = TrajectoryGram(n_steps=2)

        _feed(moments, hidden, [[0, 1], [0, 1]], gram=gram)
        _feed(normalised, hidden, [[0, 1], [0, 1]])
        summary = moments.summary()
        result = trajectory_statistics(gram.summary(), summary)

        h = hidden.astype(np.float64).reshape(2, 4, n_seeds, 4, 5)
        nu = h.mean(axis=(1, 2, 3))
        within = _squared_distance(
            h, nu[:, None, None, None],
        ).mean(axis=(1, 2, 3))
        noise = h.var(axis=2, ddof=1).sum(axis=-1).mean(axis=(1, 2))
        np.testing.assert_allclose(summary["nu"], nu, **OPTIONS)
        np.testing.assert_allclose(summary["within"], within, **OPTIONS)
        np.testing.assert_allclose(
            summary["noise_corrected"], noise, **OPTIONS,
        )
        np.testing.assert_allclose(
            result["traj_distance"],
            _squared_distance(h[:, None], h[None, :]).mean(axis=(2, 3, 4)),
            **OPTIONS,
        )
        np.testing.assert_allclose(
            summary["raw_norm_mean"],
            normalised.summary()["raw_norm_mean"], **OPTIONS,
        )
        assert moments.normalise is False

    def test_moments_parts_add_up(self) -> None:
        r'''Within-step parts sum to within; shares sum to one.'''
        hidden = _make_hidden(
            n_steps=4, n_batches=1, n_snapshots=3, n_seeds=2,
        )
        moments = TimestepMoments(n_steps=4, n_seeds=2)

        _feed(moments, hidden, [[0, 1, 0]])
        summary = moments.summary()

        np.testing.assert_allclose(
            summary["token"] + summary["weather"] + summary["noise"],
            summary["within"], rtol=1e-10,
        )
        np.testing.assert_allclose(
            summary["weather_corrected"] + summary["noise_corrected"],
            summary["weather"] + summary["noise"], rtol=1e-10,
        )
        np.testing.assert_allclose(
            summary["noise_corrected"], 2.0 * summary["noise"],
        )
        np.testing.assert_allclose(
            summary["within"].mean() + summary["between"],
            summary["total"], rtol=1e-10,
        )
        shares = [
            summary[name] for name in (
                "between_share", "token_share",
                "weather_share", "noise_share",
            )
        ]
        assert sum(shares) == pytest.approx(1.0, rel=1e-10)
        assert (
            summary["between_share"] + summary["token_share"]
            + summary["weather_noise_share"]
        ) == pytest.approx(1.0, rel=1e-10)

    def test_trajectory_statistics_match_brute_force(self) -> None:
        r'''Gram, along-t variance and anomaly correlations are exact.'''
        n_seeds = 2
        hidden = _make_hidden(
            n_steps=4, n_batches=2, n_snapshots=2, n_seeds=n_seeds,
        )
        moments = TimestepMoments(n_steps=4, n_seeds=n_seeds)
        gram = TrajectoryGram(n_steps=4)

        _feed(moments, hidden, [[0, 1], [0, 1]], gram=gram)
        summary = moments.summary()
        result = trajectory_statistics(gram.summary(), summary)

        x, _, _ = _normalised(hidden, n_seeds)
        own_mean = x.mean(axis=0)
        deviation = _squared_distance(x, own_mean).mean(axis=(1, 2, 3))
        step_anomaly = x - summary["nu"][:, None, None, None]
        token_anomaly = x - summary["nu_token"][:, None, None]
        np.testing.assert_allclose(
            result["traj_gram"], _mean_inner(x, x), **OPTIONS,
        )
        np.testing.assert_allclose(
            result["traj_distance"],
            _squared_distance(x[:, None], x[None, :]).mean(axis=(2, 3, 4)),
            **OPTIONS,
        )
        np.testing.assert_allclose(
            result["traj_deviation"], deviation, **OPTIONS,
        )
        np.testing.assert_allclose(
            result["traj_t_variance"], deviation.mean(), **OPTIONS,
        )
        np.testing.assert_allclose(
            result["traj_step_corr"], _correlation(step_anomaly),
            **OPTIONS,
        )
        np.testing.assert_allclose(
            result["traj_token_corr"], _correlation(token_anomaly),
            **OPTIONS,
        )
        spread = _squared_distance(own_mean, summary["nu_bar"]).mean()
        assert result["traj_t_variance"] + spread == pytest.approx(
            float(summary["total"]), rel=1e-9,
        )
        assert result["traj_t_share"] == pytest.approx(
            float(result["traj_t_variance"] / summary["total"]),
        )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestFlowTrajectoryUnittest:
    r'''Isolated tests of the grid, callback, halves and helpers.'''

    def test_euler_time_grid_is_left_riemann_grid(self) -> None:
        r'''The grid holds k / n for k = 0 ... n - 1.'''
        grid = euler_time_grid(4, dtype=torch.float64)

        torch.testing.assert_close(
            grid, torch.tensor([0.0, 0.25, 0.5, 0.75], dtype=torch.float64),
        )

    def test_callback_sees_every_step_and_state(self) -> None:
        r'''The callback gets steps, pseudo-times and fed states.'''
        network = _build_network()
        cond_norm = _make_condition()
        noise = torch.randn_like(cond_norm)
        calls = []

        def _on_step(
                step: int,
                pseudo_time: torch.Tensor,
                state: torch.Tensor,
        ) -> None:
            calls.append((step, pseudo_time.clone(), state.clone()))

        with torch.no_grad():
            result = euler_trajectory(
                network, cond_norm, noise, 4, step_callback=_on_step,
            )
            for step, pseudo_time, state in calls[:-1]:
                velocity = network(
                    torch.cat((state, cond_norm), dim=1),
                    pseudo_time=pseudo_time,
                )
                torch.testing.assert_close(
                    calls[step + 1][2], state + 0.25 * velocity,
                )

        assert [call[0] for call in calls] == [0, 1, 2, 3]
        torch.testing.assert_close(
            torch.stack([call[1][:, 0] for call in calls]),
            torch.tensor([0.0, 0.25, 0.5, 0.75])[:, None].expand(4, 2),
        )
        assert torch.equal(calls[0][2], noise)
        assert result.shape == cond_norm.shape

    def test_interpolant_state_ends(self) -> None:
        r'''t = 0 gives the noise, t = 1 the target.'''
        noise = torch.zeros(2, 3, 2)
        target = torch.ones(2, 3, 2)

        state = interpolant_state(noise, target, torch.tensor([[0.0], [1.0]]))

        torch.testing.assert_close(state[0], noise[0])
        torch.testing.assert_close(state[1], target[1])

    def test_update_returns_normalised_vectors(self) -> None:
        r'''update returns sample_normalisation of the activations.'''
        hidden = torch.from_numpy(_make_hidden(1, 1, 2, 2)[0, 0])
        moments = TimestepMoments(n_steps=1, n_seeds=2)

        x = moments.update(0, hidden, [0, 1])

        torch.testing.assert_close(x, sample_normalisation(hidden)[0])
        assert (moments.n_tokens, moments.n_features) == (4, 5)

    def test_raw_update_returns_a_copy_of_the_activations(self) -> None:
        r'''Without normalisation update returns a copy of the input.'''
        hidden = torch.from_numpy(_make_hidden(1, 1, 2, 2)[0, 0])
        moments = TimestepMoments(n_steps=1, n_seeds=2, normalise=False)

        h = moments.update(0, hidden, [0, 1])

        torch.testing.assert_close(h, hidden, rtol=0, atol=0)
        assert h.data_ptr() != hidden.data_ptr()

    def test_halves_give_sampling_statistics(self) -> None:
        r'''Half counts, half means and floors follow the half split.'''
        n_seeds = 2
        hidden = _make_hidden(
            n_steps=2, n_batches=2, n_snapshots=2, n_seeds=n_seeds,
        )
        moments = TimestepMoments(n_steps=2, n_seeds=n_seeds)

        _feed(moments, hidden, [[0, 0], [1, 1]])
        summary = moments.summary()

        x, _, _ = _normalised(hidden, n_seeds)
        first = x[:, :2].mean(axis=(1, 2, 3))
        second = x[:, 2:].mean(axis=(1, 2, 3))
        np.testing.assert_array_equal(
            summary["half_snapshots"], [[2, 2], [2, 2]],
        )
        np.testing.assert_array_equal(summary["n_snapshots"], [4, 4])
        np.testing.assert_allclose(
            summary["half_nu"][:, 0], first, rtol=1e-9,
        )
        np.testing.assert_allclose(
            summary["nu_sampling"],
            0.5 * np.linalg.norm(first - second, axis=1), rtol=1e-9,
        )
        floor = 0.5 * (
            _relative_log_scale(x[:, :2].var(axis=(1, 2, 3)))
            - _relative_log_scale(x[:, 2:].var(axis=(1, 2, 3)))
        ).std(axis=1)
        np.testing.assert_allclose(
            summary["channel_floor"], floor, rtol=1e-9,
        )
        assert np.all(np.isfinite(summary["channel_dispersion"]))

    def test_trajectory_gram_of_known_vectors(self) -> None:
        r'''The Gram matrix averages inner products over batches.'''
        gram = TrajectoryGram(n_steps=2)

        gram.update(0, torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        gram.update(1, torch.tensor([[0.0, 1.0], [0.0, 1.0]]))
        gram.update(0, torch.tensor([[1.0, 0.0]]))
        gram.update(1, torch.tensor([[1.0, 0.0]]))

        np.testing.assert_allclose(
            gram.summary(), [[1.0, 2.0 / 3.0], [2.0 / 3.0, 1.0]],
        )

    def test_seed_factor_unbiases_and_needs_two_seeds(self) -> None:
        r'''R / (R - 1) for two seeds or more, NaN for one.'''
        assert _seed_factor(4) == pytest.approx(4.0 / 3.0)
        assert np.isnan(_seed_factor(1))

    def test_cosine_matrix_is_unit_on_diagonal(self) -> None:
        r'''Cosines of non-zero rows are 1 on the diagonal.'''
        vectors = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 3.0]])

        cosine = _cosine_matrix(vectors)

        np.testing.assert_allclose(np.diag(cosine), 1.0)
        assert cosine[0, 1] == pytest.approx(0.0)
        assert cosine[0, 2] == pytest.approx(2.0 ** -0.5)

    def test_relative_log_scale_has_zero_channel_mean(self) -> None:
        r'''Relative log scales average to zero over channels.'''
        variance = np.array([[1.0, 4.0, 16.0], [2.0, 2.0, 2.0]])

        log_scale = _relative_log_scale(variance)

        np.testing.assert_allclose(log_scale.mean(axis=1), 0.0, atol=1e-12)
        np.testing.assert_allclose(log_scale[1], 0.0, atol=1e-12)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestFlowTrajectoryErrors:
    r'''Error condition tests for the trajectory and statistics.'''

    def test_time_grid_rejects_non_positive_steps(self) -> None:
        r'''A grid needs at least one step.'''
        with pytest.raises(ValueError, match="positive"):
            euler_time_grid(0)

    def test_trajectory_rejects_mismatched_noise(self) -> None:
        r'''Noise must have the condition's shape.'''
        cond_norm = _make_condition()

        with pytest.raises(ValueError, match="noise has shape"):
            euler_trajectory(
                _build_network(), cond_norm, cond_norm[:1], 3,
            )

    def test_interpolant_rejects_mismatched_target(self) -> None:
        r'''Noise and target must share a shape.'''
        with pytest.raises(ValueError, match="target"):
            interpolant_state(
                torch.zeros(2, 3), torch.zeros(2, 4), torch.zeros(2),
            )

    def test_interpolant_rejects_wrong_time_count(self) -> None:
        r'''One pseudo-time is needed per sample.'''
        with pytest.raises(ValueError, match="pseudo-times"):
            interpolant_state(
                torch.zeros(2, 3), torch.zeros(2, 3), torch.zeros(3),
            )

    def test_condition_rejects_single_time_step(self) -> None:
        r'''The residual needs two time steps.'''
        truth = _make_truth()[:, :1]

        with pytest.raises(ValueError, match="two time steps"):
            flow_condition_and_residual(_FlowModuleStub(), truth)

    def test_moments_reject_bad_settings(self) -> None:
        r'''Steps and seeds must be positive.'''
        with pytest.raises(ValueError, match="n_steps"):
            TimestepMoments(n_steps=0, n_seeds=2)
        with pytest.raises(ValueError, match="n_seeds"):
            TimestepMoments(n_steps=2, n_seeds=0)

    def test_update_rejects_step_out_of_range(self) -> None:
        r'''Steps outside the grid raise IndexError.'''
        moments = TimestepMoments(n_steps=2, n_seeds=2)

        with pytest.raises(IndexError, match="outside"):
            moments.update(2, torch.zeros(2, 3, 4), [0])

    def test_update_rejects_bad_activations(self) -> None:
        r'''Activations must be 3-D with a batch of whole snapshots.'''
        moments = TimestepMoments(n_steps=2, n_seeds=2)

        with pytest.raises(ValueError, match="batch, token, feature"):
            moments.update(0, torch.zeros(2, 3), [0])
        with pytest.raises(ValueError, match="multiple"):
            moments.update(0, torch.zeros(3, 3, 4), [0])

    def test_update_rejects_bad_halves(self) -> None:
        r'''Halves need one 0 or 1 per snapshot.'''
        moments = TimestepMoments(n_steps=2, n_seeds=2)

        with pytest.raises(ValueError, match="halves"):
            moments.update(0, torch.randn(4, 3, 4), [0])
        with pytest.raises(ValueError, match="0 or 1"):
            moments.update(0, torch.randn(4, 3, 4), [0, 2])

    def test_update_rejects_changed_shape(self) -> None:
        r'''Token and feature counts are fixed by the first update.'''
        moments = TimestepMoments(n_steps=2, n_seeds=2)
        moments.update(0, torch.randn(2, 3, 4), [0])

        with pytest.raises(ValueError, match="expected"):
            moments.update(1, torch.randn(2, 3, 5), [0])

    def test_summary_rejects_empty_moments(self) -> None:
        r'''A summary needs accumulated activations.'''
        with pytest.raises(ValueError, match="No activations"):
            TimestepMoments(n_steps=2, n_seeds=2).summary()

    def test_summary_rejects_missing_step(self) -> None:
        r'''Every step must have been updated.'''
        moments = TimestepMoments(n_steps=2, n_seeds=2)
        moments.update(0, torch.randn(2, 3, 4), [0])

        with pytest.raises(ValueError, match="at least one snapshot"):
            moments.summary()

    def test_gram_rejects_bad_settings_and_order(self) -> None:
        r'''Steps must be positive and arrive in order.'''
        with pytest.raises(ValueError, match="n_steps"):
            TrajectoryGram(n_steps=0)
        gram = TrajectoryGram(n_steps=3)

        with pytest.raises(ValueError, match="Expected step 0"):
            gram.update(1, torch.ones(2, 3))

    def test_gram_rejects_changed_shape(self) -> None:
        r'''The vectors of one batch keep their shape.'''
        gram = TrajectoryGram(n_steps=3)
        gram.update(0, torch.ones(2, 3))

        with pytest.raises(ValueError, match="changed shape"):
            gram.update(1, torch.ones(4, 3))

    def test_gram_summary_rejects_incomplete_trajectories(self) -> None:
        r'''A summary needs completed batches only.'''
        gram = TrajectoryGram(n_steps=2)

        with pytest.raises(ValueError, match="No complete"):
            gram.summary()
        gram.update(0, torch.ones(2, 3))
        with pytest.raises(ValueError, match="stopped after 1 of 2"):
            gram.summary()

    def test_trajectory_statistics_rejects_mismatched_gram(self) -> None:
        r'''The Gram matrix must have one row per step.'''
        summary = {"nu": np.zeros((3, 2)), "nu_token": np.zeros((3, 1, 2))}

        with pytest.raises(ValueError, match="gram has shape"):
            trajectory_statistics(np.zeros((2, 2)), summary)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestFlowTrajectoryEdgeCases:
    r'''Boundary condition tests for the moments and Gram matrix.'''

    def test_empty_half_gives_nan_floors(self) -> None:
        r'''With one half empty the sampling statistics are NaN.'''
        hidden = _make_hidden(
            n_steps=2, n_batches=1, n_snapshots=2, n_seeds=2,
        )
        moments = TimestepMoments(n_steps=2, n_seeds=2)

        _feed(moments, hidden, [[0, 0]])
        summary = moments.summary()

        for name in ("channel", "signal", "noise"):
            assert np.all(np.isnan(summary[f"{name}_floor"]))
        assert np.all(np.isnan(summary["nu_sampling"]))
        assert np.all(np.isfinite(summary["within"]))

    def test_single_step_has_no_between_part(self) -> None:
        r'''With one step the between-step part vanishes.'''
        hidden = _make_hidden(
            n_steps=1, n_batches=1, n_snapshots=2, n_seeds=2,
        )
        moments = TimestepMoments(n_steps=1, n_seeds=2)

        _feed(moments, hidden, [[0, 1]])
        summary = moments.summary()

        assert summary["between"] == pytest.approx(0.0, abs=1e-15)
        assert summary["between_share"] == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(summary["shift_sq"], 0.0, atol=1e-15)

    def test_single_seed_keeps_token_between_and_along_t(self) -> None:
        r'''One seed: noise split is NaN, other statistics are exact.'''
        hidden = _make_hidden(
            n_steps=3, n_batches=2, n_snapshots=3, n_seeds=1,
        )
        moments = TimestepMoments(n_steps=3, n_seeds=1)
        gram = TrajectoryGram(n_steps=3)

        _feed(moments, hidden, [[0, 1, 0], [1, 0, 1]], gram=gram)
        summary = moments.summary()
        result = trajectory_statistics(gram.summary(), summary)

        x, _, _ = _normalised(hidden, 1)
        nu_token = x.mean(axis=(1, 2))
        nu = x.mean(axis=(1, 2, 3))
        token = _squared_distance(nu_token, nu[:, None]).mean(axis=1)
        between = _squared_distance(nu, x.mean(axis=(0, 1, 2, 3))).mean()
        np.testing.assert_allclose(summary["token"], token, **OPTIONS)
        np.testing.assert_allclose(summary["between"], between, **OPTIONS)
        np.testing.assert_allclose(summary["noise"], 0.0, atol=1e-12)
        np.testing.assert_allclose(
            summary["weather_noise"], summary["within"] - summary["token"],
            rtol=1e-10,
        )
        for name in (
                "noise_corrected", "weather_corrected", "noise_share",
                "weather_share", "channel_noise_variance",
                "channel_signal_variance", "signal_dispersion",
                "noise_dispersion",
        ):
            assert np.all(np.isnan(summary[name]))
        assert (
            summary["between_share"] + summary["token_share"]
            + summary["weather_noise_share"]
        ) == pytest.approx(1.0, rel=1e-10)
        assert np.all(np.isfinite(summary["channel_dispersion"]))
        np.testing.assert_allclose(
            result["traj_gram"], _mean_inner(x, x), **OPTIONS,
        )
        assert 0.0 < float(result["traj_t_share"]) < 1.0

    def test_single_step_gram_has_no_along_t_part(self) -> None:
        r'''A one-step trajectory does not move along t.'''
        hidden = _make_hidden(
            n_steps=1, n_batches=2, n_snapshots=2, n_seeds=2,
        )
        moments = TimestepMoments(n_steps=1, n_seeds=2)
        gram = TrajectoryGram(n_steps=1)

        _feed(moments, hidden, [[0, 1], [0, 1]], gram=gram)
        result = trajectory_statistics(gram.summary(), moments.summary())

        np.testing.assert_allclose(result["traj_gram"], [[1.0]], rtol=1e-6)
        assert result["traj_t_variance"] == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(
            result["traj_token_corr"], [[1.0]], rtol=1e-9,
        )
