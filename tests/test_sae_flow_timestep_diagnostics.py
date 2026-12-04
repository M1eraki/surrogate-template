# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/flow_timestep_diagnostics.py.

Runs the step-0 diagnostic end to end on a tiny time-gated velocity
network with the model's 512 tokens and synthetic snapshots: paired
A1/A2 collection, reproducibility, outputs, figures and replot; plus
the snapshot draw, decision rules and summary tables.
'''

# System modules
import json

# External modules
import numpy as np
import pytest
import torch

# Internal modules
from evaluation.sae import flow_timestep_diagnostics as diag
from MyModel.modules.same_arch_flow_utils import broadcast_channel_stats


SEED = 19921225
N_CHANNELS = 3
N_STEPS = 3
N_SNAPSHOTS = 5
N_SEEDS = 2


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _TinyBlock(torch.nn.Module):
    r'''Residual block gated by the time embedding.'''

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
    r'''Velocity network on 2 x 2 patches: 512 tokens on 64 x 32.'''

    def __init__(self, n_features: int = 8, n_embedding: int = 4) -> None:
        super().__init__()
        self.embed = torch.nn.Linear(1, n_embedding)
        self.tokenizer = torch.nn.Conv2d(
            2 * N_CHANNELS, n_features, kernel_size=2, stride=2,
        )
        self.blocks = torch.nn.ModuleList(
            [_TinyBlock(n_features, n_embedding) for _ in range(2)]
        )
        self.head = torch.nn.ConvTranspose2d(
            n_features, N_CHANNELS, kernel_size=2, stride=2,
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: torch.Tensor,
    ) -> torch.Tensor:
        embedding = torch.sin(4.0 * self.embed(pseudo_time))
        tokens = self.tokenizer(in_tensor)
        batch, width, n_w, n_h = tokens.shape
        hidden = tokens.flatten(2).transpose(1, 2)
        for block in self.blocks:
            hidden = block(hidden, embedding)
        grid = hidden.transpose(1, 2).reshape(batch, width, n_w, n_h)
        return self.head(grid)


class _FlowModuleStub(torch.nn.Module):
    r'''Flow forecast module surface used by the diagnostic.'''

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(SEED)
        self.network = _TinyFlowNetwork().eval()
        self.state_key = "truth"
        self.level_var_indices = (0,)
        self.surface_var_indices = (1,)
        self.level_count = 2
        self.surface_level_index = 0
        self.integration_steps = N_STEPS
        self.noise_std = 1.0
        self.epsilon = 1e-8
        self.register_buffer("in_mean", torch.tensor([0.1, -0.2, 0.3]))
        self.register_buffer("in_std", torch.tensor([1.5, 0.5, 2.0]))
        self.register_buffer("res_mean", torch.tensor([0.05, 0.0, -0.1]))
        self.register_buffer("res_std", torch.tensor([0.3, 0.7, 1.2]))

    def _normalize_input(self, tensor: torch.Tensor) -> torch.Tensor:
        mean = broadcast_channel_stats(self.in_mean, tensor)
        std = broadcast_channel_stats(self.in_std, tensor)
        return (tensor - mean) / (std + self.epsilon)


class _SnapshotDataset(torch.utils.data.Dataset):
    r'''Synthetic two-step samples on the model's 64 x 32 grid.'''

    def __init__(self, n_snapshots: int = N_SNAPSHOTS) -> None:
        generator = torch.Generator().manual_seed(SEED)
        self.truth = torch.randn(
            n_snapshots, 2, 2, 2, 64, 32, generator=generator,
        )

    def __len__(self) -> int:
        return int(self.truth.shape[0])

    def __getitem__(self, index: int) -> dict:
        return {
            "truth": self.truth[index],
            "time": torch.tensor(
                [float(index), float(index) + 1.0], dtype=torch.float64,
            ),
        }


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _run(with_a1: bool = True, noise_seed: int = 3) -> dict:
    r'''Run the diagnostic on the stub module and dataset.'''
    return diag.run_diagnostics(
        _FlowModuleStub(),
        _SnapshotDataset(),
        np.arange(N_SNAPSHOTS),
        layer_index=1,
        n_seeds=N_SEEDS,
        batch_snapshots=2,
        noise_seed=noise_seed,
        with_a1=with_a1,
        num_workers=0,
        log_every=1,
    )


def _make_decision_stats(
        between_share: float,
        dispersion: float = 1.0,
        noise: float = 0.1,
) -> dict:
    r'''Minimal A2 statistics for the decision rules (t = 0, .5).'''
    return {
        "t_grid": np.array([0.0, 0.5]),
        "a2_between_share": np.float64(between_share),
        "a2_channel_dispersion": np.array([dispersion, dispersion]),
        "a2_channel_floor": np.array([1.0, 1.0]),
        "a2_noise_corrected": np.array([noise, 0.0]),
        "a2_within": np.array([1.0, 1.0]),
    }


@pytest.fixture(scope="module")
def stats() -> dict:
    r'''
    Statistics of one A1 + A2 run, shared by the tests.

    Returns
    -------
    dict
        Output of ``run_diagnostics``.
    '''
    return _run()


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestFlowTimestepDiagnosticsFunctional:
    r'''End-to-end tests of the diagnostic on a tiny model.'''

    def test_run_covers_every_snapshot_and_step(self, stats: dict) -> None:
        r'''Every step holds all snapshots of both collections.'''
        for name in ("a2", "a1"):
            np.testing.assert_array_equal(
                stats[f"{name}_n_snapshots"], [N_SNAPSHOTS] * N_STEPS,
            )
            assert stats[f"{name}_nu_token"].shape == (N_STEPS, 512, 8)
        np.testing.assert_allclose(
            stats["t_grid"], [0.0, 1.0 / 3.0, 2.0 / 3.0], rtol=1e-6,
        )
        np.testing.assert_array_equal(
            stats["sample_times"], np.arange(N_SNAPSHOTS, dtype=float),
        )
        np.testing.assert_array_equal(
            stats["a2_half_snapshots"], [[3, 2]] * N_STEPS,
        )

    def test_a1_equals_a2_at_t_zero(self, stats: dict) -> None:
        r'''At t = 0 both collections feed the same noise.'''
        assert stats["pair_cosine"][0] == pytest.approx(1.0, abs=1e-5)
        assert stats["a1_a2_nu_cosine"][0] == pytest.approx(1.0, abs=1e-6)
        np.testing.assert_allclose(
            stats["a1_within"][0], stats["a2_within"][0], rtol=1e-6,
        )
        assert stats["pair_cosine"][-1] < 1.0

    def test_shares_add_up(self, stats: dict) -> None:
        r'''The four variance shares of each collection sum to one.'''
        for name in ("a2", "a1"):
            total = sum(
                float(stats[f"{name}_{part}_share"])
                for part in diag.PART_LABELS
            )
            assert total == pytest.approx(1.0, rel=1e-9)

    def test_run_is_reproducible(self, stats: dict) -> None:
        r'''The same noise seed repeats the run; another one does not.'''
        repeated = _run(with_a1=False)
        other = _run(with_a1=False, noise_seed=4)

        np.testing.assert_allclose(repeated["a2_nu"], stats["a2_nu"])
        assert not np.allclose(other["a2_nu"], stats["a2_nu"])

    def test_outputs_and_replot(
            self,
            stats: dict,
            tmp_path: object,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Files, figures and a replot come from one run.'''
        monkeypatch.setattr(diag, "PLOT_DPI", 30)
        run_dir = tmp_path / "run"

        verdict = diag.write_outputs(stats, run_dir, {"note": "test"})
        paths = diag.plot_all(stats, run_dir)
        diag.main(["--replot-dir", str(run_dir)])

        for name in (
                diag.STATS_FILE, "summary_by_t.csv",
                "summary_by_approach.csv", "verdict.json",
                "run_parameters.json",
        ):
            assert (run_dir / name).exists()
        assert len(paths) == 7
        assert all(path.exists() for path in paths)
        saved = json.loads((run_dir / "verdict.json").read_text())
        assert saved["s1_decision"] == verdict["s1_decision"]
        loaded = diag.load_stats(run_dir)
        assert loaded["a2_nu_token"].dtype == np.float32
        np.testing.assert_allclose(loaded["a2_nu"], stats["a2_nu"])

    def test_trajectory_only_run_skips_a1(
            self,
            tmp_path: object,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Without A1 there are no A1 keys and no A1 figure.'''
        monkeypatch.setattr(diag, "PLOT_DPI", 30)

        result = _run(with_a1=False)
        paths = diag.plot_all(result, tmp_path)

        assert "a1_nu" not in result
        assert "pair_cosine" not in result
        assert len(paths) == 6
        assert len(diag.summary_by_t(result)) == N_STEPS


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestFlowTimestepDiagnosticsUnittest:
    r'''Isolated tests of sampling, decisions and tables.'''

    def test_select_snapshots_sorted_distinct_reproducible(self) -> None:
        r'''The draw is sorted, distinct and fixed by its seed.'''
        first = diag.select_snapshots(100, 20, seed=SEED)
        second = diag.select_snapshots(100, 20, seed=SEED)

        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first, np.unique(first))
        assert first.size == 20

    def test_run_name_describes_settings(self) -> None:
        r'''The default run name holds weights, layer, split, N and R.'''
        args = diag.build_parser().parse_args(["--no-ema"])

        assert diag.run_name(args) == (
            "flow_train_003_raw_layer7_train_n1000_r4"
        )

    @pytest.mark.parametrize(
        ("share", "decision"),
        [
            (0.01, "S0 suffices"),
            (0.05, "train S0 and S1 and compare"),
            (0.20, "S1 required, S0 as a control"),
        ],
    )
    def test_assess_applies_between_share_thresholds(
            self,
            share: float,
            decision: str,
    ) -> None:
        r'''The between-t share selects S0, S0 + S1 or S1.'''
        verdict = diag.assess(_make_decision_stats(share))

        assert verdict["s1_decision"] == decision
        assert verdict["between_share"] == pytest.approx(share)

    def test_assess_flags_s2_and_small_t_noise(self) -> None:
        r'''Large dispersion ratios and small-t noise are flagged.'''
        flagged = diag.assess(
            _make_decision_stats(0.05, dispersion=4.0, noise=0.6)
        )
        quiet = diag.assess(_make_decision_stats(0.05))

        assert flagged["s2_indicated"]
        assert flagged["small_t_noise_flag"]
        assert flagged["small_t_noise_share"] == pytest.approx(0.6)
        assert not quiet["s2_indicated"]
        assert not quiet["small_t_noise_flag"]

    def test_summary_by_t_fractions_add_up(self, stats: dict) -> None:
        r'''Token, weather and noise fractions of within sum to one.'''
        table = diag.summary_by_t(stats)

        assert len(table) == 2 * N_STEPS
        np.testing.assert_allclose(
            table[["token_frac", "weather_frac", "noise_frac"]].sum(axis=1),
            1.0, rtol=1e-9,
        )

    def test_summary_by_approach_rows(self, stats: dict) -> None:
        r'''One row per collection with the whole-run shares.'''
        table = diag.summary_by_approach(stats)

        assert table["approach"].tolist() == ["a2", "a1"]
        assert table.loc[0, "between"] == pytest.approx(
            float(stats["a2_between"])
        )


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestFlowTimestepDiagnosticsErrors:
    r'''Error condition tests for the diagnostic.'''

    def test_select_snapshots_rejects_too_many(self) -> None:
        r'''More snapshots than available raise ValueError.'''
        with pytest.raises(ValueError, match="n_snapshots"):
            diag.select_snapshots(10, 11, seed=SEED)

    def test_load_stats_rejects_missing_run(self, tmp_path: object) -> None:
        r'''Replotting a directory without statistics fails clearly.'''
        with pytest.raises(FileNotFoundError, match="Statistics"):
            diag.load_stats(tmp_path)

    def test_load_flow_module_rejects_missing_run(
            self,
            tmp_path: object,
    ) -> None:
        r'''A missing training run raises FileNotFoundError.'''
        args = diag.build_parser().parse_args(
            ["--training-run-dir", str(tmp_path / "missing")]
        )

        with pytest.raises(FileNotFoundError, match="Training run"):
            diag.load_flow_module(args)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestFlowTimestepDiagnosticsEdgeCases:
    r'''Boundary condition tests for the figures.'''

    def test_t_signal_map_skips_other_token_counts(
            self,
            tmp_path: object,
    ) -> None:
        r'''The map needs the model's 512 tokens.'''
        path = diag.plot_t_signal_map(
            {"a2_token_signal": np.zeros(8)}, tmp_path / "map.png",
        )

        assert path is None
