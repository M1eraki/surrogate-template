# -*- coding: utf-8 -*-
r'''Tests for MyModel/flow_sae/flow_timestep_diagnostics.py.

Runs the step-0 diagnostic end to end on a tiny time-gated velocity
network with the model's 512 tokens and synthetic snapshots: paired
A1/A2 collection and their comparison, along-trajectory statistics,
reproducibility, outputs, figures, replot and version check; plus the
snapshot draw, decision rules and summary tables.
'''

# System modules
import json

# External modules
import numpy as np
import pytest
import torch

# Internal modules
from MyModel.flow_sae import flow_timestep_diagnostics as diag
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

def _run(
        with_a1: bool = True,
        noise_seed: int = 3,
        n_seeds: int = N_SEEDS,
) -> dict:
    r'''Run the diagnostic on the stub module and dataset.'''
    return diag.run_diagnostics(
        _FlowModuleStub(),
        _SnapshotDataset(),
        np.arange(N_SNAPSHOTS),
        layer_index=1,
        n_seeds=n_seeds,
        batch_snapshots=2,
        noise_seed=noise_seed,
        with_a1=with_a1,
        num_workers=0,
        log_every=1,
    )


def _make_decision_stats(
        between_share: float,
        signal_dispersion: float = 0.05,
        signal_floor: float = 0.01,
        noise: float = 0.1,
        n_seeds: int = 4,
) -> dict:
    r'''Minimal A2 statistics for the decision rules (t = 0, .5).'''
    return {
        "t_grid": np.array([0.0, 0.5]),
        "n_seeds": np.int64(n_seeds),
        "a2_between_share": np.float64(between_share),
        "a2_signal_dispersion": np.array([signal_dispersion] * 2),
        "a2_signal_floor": np.array([signal_floor] * 2),
        "a2_channel_dispersion": np.array([0.2, 0.2]),
        "a2_channel_floor": np.array([0.01, 0.01]),
        "a2_noise_corrected": np.array([noise, 0.0]),
        "a2_weather_noise": np.array([0.5, 0.3]),
        "a2_within": np.array([1.0, 1.0]),
        "a2_traj_t_share": np.float64(0.3),
        "a2_traj_distance": np.array([[0.0, 0.2], [0.2, 0.0]]),
        "a2_traj_step_corr": np.array([[1.0, 0.6], [0.6, 1.0]]),
        "a2_token": np.array([0.4, 0.4]),
        "a2_raw_traj_distance": np.array([[0.0, 20.0], [20.0, 0.0]]),
        "a2_raw_traj_step_corr": np.array([[1.0, 0.7], [0.7, 1.0]]),
        "a2_raw_noise_corrected": np.array([10.0, 0.0]),
        "a2_raw_weather_noise": np.array([50.0, 30.0]),
        "a2_raw_within": np.array([100.0, 100.0]),
        "a2_raw_token": np.array([40.0, 40.0]),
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
        assert stats["pair_anomaly_corr"][0] == pytest.approx(
            1.0, abs=1e-5,
        )
        assert stats["a1_a2_nu_distance"][0] == pytest.approx(
            0.0, abs=1e-12,
        )
        np.testing.assert_allclose(
            stats["a1_within"][0], stats["a2_within"][0], rtol=1e-12,
        )
        assert stats["pair_anomaly_corr"][-1] < 1.0
        assert stats["a1_a2_nu_distance"][-1] > 0.0

    def test_trajectory_statistics_are_consistent(
            self,
            stats: dict,
    ) -> None:
        r'''Along-t share lies in (0, 1); correlations are 1 on t = t'.'''
        assert 0.0 < float(stats["a2_traj_t_share"]) < 1.0
        assert stats["a2_traj_gram"].shape == (N_STEPS, N_STEPS)
        for name in ("a2_traj_token_corr", "a2_traj_step_corr"):
            np.testing.assert_allclose(
                np.diag(stats[name]), 1.0, rtol=1e-9,
            )
        assert "a1_traj_gram" not in stats
        assert stats["a2_raw_traj_gram"].shape == (N_STEPS, N_STEPS)
        np.testing.assert_array_equal(
            stats["a2_raw_n_snapshots"], [N_SNAPSHOTS] * N_STEPS,
        )

    def test_shares_add_up(self, stats: dict) -> None:
        r'''Shares of either split of each collection sum to one.'''
        for name in ("a2", "a1"):
            total = sum(
                float(stats[f"{name}_{part}_share"])
                for part in diag._variance_parts(stats)
            )
            combined = sum(
                float(stats[f"{name}_{part}_share"])
                for part in ("between", "token", "weather_noise")
            )
            assert total == pytest.approx(1.0, rel=1e-9)
            assert combined == pytest.approx(1.0, rel=1e-9)

    def test_run_is_reproducible(self, stats: dict) -> None:
        r'''The same noise seed repeats the run; another one does not.'''
        repeated = _run(with_a1=False)
        other = _run(with_a1=False, noise_seed=4)

        np.testing.assert_allclose(repeated["a2_nu"], stats["a2_nu"])
        np.testing.assert_allclose(
            repeated["a2_traj_gram"], stats["a2_traj_gram"],
        )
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
        assert len(paths) == 9
        assert all(path.exists() for path in paths)
        saved = json.loads((run_dir / "verdict.json").read_text())
        assert saved["s1_decision"] == verdict["s1_decision"]
        loaded = diag.load_stats(run_dir)
        assert int(loaded["stats_version"]) == diag.STATS_VERSION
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
        assert "pair_anomaly_corr" not in result
        assert len(paths) == 8
        table = diag.summary_by_t(result)
        assert len(table) == N_STEPS
        assert table["pair_anomaly_corr"].isna().all()

    def test_single_seed_run_reports_along_t_only(
            self,
            tmp_path: object,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''One seed: noise statistics NaN, rules undecided, rest kept.'''
        monkeypatch.setattr(diag, "PLOT_DPI", 30)
        run_dir = tmp_path / "single"

        result = _run(n_seeds=1)
        verdict = diag.write_outputs(result, run_dir, {"note": "test"})
        paths = diag.plot_all(result, run_dir)
        diag.main(["--replot-dir", str(run_dir)])

        assert int(result["n_seeds"]) == 1
        assert np.all(np.isnan(result["a2_noise_corrected"]))
        assert np.all(np.isnan(result["a2_signal_dispersion"]))
        np.testing.assert_array_equal(
            result["a2_n_snapshots"], [N_SNAPSHOTS] * N_STEPS,
        )
        assert verdict["s2_indicated"] is None
        assert verdict["small_t_noise_flag"] is None
        assert np.isnan(verdict["same_t_across_seed_distance"])
        assert np.isnan(verdict["raw_same_t_across_seed_distance"])
        assert np.isnan(verdict["same_t_across_seed_corr"])
        assert np.isfinite(verdict["same_t_across_snapshot_corr"])
        assert verdict["raw_same_seed_across_t_distance"] > 0.0
        assert verdict["same_seed_across_t_distance"] > 0.0
        assert verdict["same_t_across_snapshot_distance"] > 0.0
        saved = json.loads((run_dir / "verdict.json").read_text())
        assert saved["s2_indicated"] is None
        assert len(paths) == 9
        shares = diag.summary_by_approach(result).loc[0]
        assert (
            shares["between_share"] + shares["token_share"]
            + shares["weather_noise_share"]
        ) == pytest.approx(1.0, rel=1e-9)

    def test_distances_compare_steps_seeds_and_snapshots(
            self,
            stats: dict,
    ) -> None:
        r'''Step, seed and snapshot distances share one definition.'''
        verdict = diag.assess(stats)
        table = diag.summary_by_t(stats)
        a2_rows = table[table["approach"] == "a2"]

        distance = stats["a2_traj_distance"]
        np.testing.assert_allclose(np.diag(distance), 0.0, atol=1e-12)
        np.testing.assert_allclose(
            a2_rows["seed_distance"], 2.0 * stats["a2_noise_corrected"],
        )
        np.testing.assert_allclose(
            a2_rows["traj_distance_next"].to_numpy()[:-1],
            np.diag(distance, k=1),
        )
        assert np.isnan(a2_rows["traj_distance_next"].to_numpy()[-1])
        assert verdict["same_seed_across_t_distance"] == pytest.approx(
            distance.sum() / (N_STEPS * (N_STEPS - 1)),
        )
        assert verdict["same_t_across_seed_distance"] == pytest.approx(
            float(np.mean(2.0 * stats["a2_noise_corrected"])),
        )
        assert verdict["same_t_across_snapshot_distance"] == pytest.approx(
            float(np.mean(2.0 * stats["a2_weather_noise"])),
        )
        raw = stats["a2_raw_traj_distance"]
        np.testing.assert_allclose(np.diag(raw), 0.0, atol=1e-9)
        np.testing.assert_allclose(
            a2_rows["seed_distance_raw"],
            2.0 * stats["a2_raw_noise_corrected"],
        )
        np.testing.assert_allclose(
            a2_rows["traj_distance_last_raw"], raw[:, -1],
        )
        assert table.loc[
            table["approach"] == "a1", "seed_distance_raw"
        ].isna().all()
        assert verdict["raw_same_seed_across_t_distance"] == pytest.approx(
            raw.sum() / (N_STEPS * (N_STEPS - 1)),
        )
        assert verdict["raw_same_t_across_seed_distance"] > 0.0

    def test_pair_correlations_rescale_the_distances(
            self,
            stats: dict,
    ) -> None:
        r'''Pair correlations are 1 - distance / (2 within) of the step.'''
        verdict = diag.assess(stats)
        table = diag.summary_by_t(stats)
        a2_rows = table[table["approach"] == "a2"]

        for suffix, prefix in (("", "a2"), ("_raw", "a2_raw")):
            within = stats[f"{prefix}_within"]
            for pair in ("seed", "snapshot"):
                np.testing.assert_allclose(
                    a2_rows[f"{pair}_corr{suffix}"],
                    1.0 - a2_rows[f"{pair}_distance{suffix}"] / (2 * within),
                    rtol=1e-9,
                )
            np.testing.assert_allclose(
                a2_rows[f"traj_step_corr_first{suffix}"],
                stats[f"{prefix}_traj_step_corr"][:, 0],
            )
        assert verdict["same_t_across_seed_corr"] == pytest.approx(
            float(np.mean(a2_rows["seed_corr"])),
        )
        assert verdict["raw_same_t_across_snapshot_corr"] == pytest.approx(
            float(np.mean(a2_rows["snapshot_corr_raw"])),
        )
        assert table.loc[
            table["approach"] == "a1", "traj_step_corr_first"
        ].isna().all()
        assert np.isfinite(
            table.loc[table["approach"] == "a1", "seed_corr"]
        ).all()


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
        assert verdict["trajectory_t_share"] == pytest.approx(0.3)

    @pytest.mark.parametrize(
        ("dispersion", "floor", "indicated"),
        [
            (0.2, 0.01, True),
            (0.05, 0.01, False),
            (0.2, 0.1, False),
        ],
    )
    def test_assess_needs_significant_and_large_signal_dispersion(
            self,
            dispersion: float,
            floor: float,
            indicated: bool,
    ) -> None:
        r'''S2 needs a signal dispersion both significant and large.'''
        verdict = diag.assess(
            _make_decision_stats(0.05, dispersion, floor)
        )

        assert verdict["s2_indicated"] is indicated
        assert verdict["signal_dispersion_max"] == pytest.approx(
            dispersion,
        )
        assert verdict["total_dispersion_ratio_median"] == pytest.approx(
            20.0,
        )

    def test_assess_flags_small_t_noise(self) -> None:
        r'''A large noise share at small t is flagged.'''
        flagged = diag.assess(_make_decision_stats(0.05, noise=0.6))
        quiet = diag.assess(_make_decision_stats(0.05))

        assert flagged["small_t_noise_flag"]
        assert flagged["small_t_noise_share"] == pytest.approx(0.6)
        assert not quiet["small_t_noise_flag"]
        assert quiet["same_seed_across_t_distance"] == pytest.approx(0.2)
        assert quiet["same_t_across_seed_distance"] == pytest.approx(0.1)
        assert quiet["same_t_across_snapshot_distance"] == pytest.approx(
            0.8,
        )
        assert quiet["raw_same_seed_across_t_distance"] == pytest.approx(
            20.0,
        )
        assert quiet["raw_same_t_across_seed_distance"] == pytest.approx(
            10.0,
        )
        assert quiet[
            "raw_same_t_across_snapshot_distance"
        ] == pytest.approx(80.0)
        expected = {
            "same_seed_across_t_corr": 0.6,
            "same_t_across_seed_corr": 0.95,
            "same_t_across_snapshot_corr": 0.4,
            "raw_same_seed_across_t_corr": 0.7,
            "raw_same_t_across_seed_corr": 0.95,
            "raw_same_t_across_snapshot_corr": 0.4,
        }
        for key, value in expected.items():
            assert quiet[key] == pytest.approx(value), key

    def test_assess_leaves_seed_rules_undecided_for_one_seed(self) -> None:
        r'''With one seed the S2 and noise rules are None.'''
        verdict = diag.assess(
            _make_decision_stats(0.05, 0.2, 0.01, noise=0.6, n_seeds=1)
        )

        assert verdict["s2_indicated"] is None
        assert verdict["small_t_noise_flag"] is None
        assert verdict["n_seeds"] == 1
        assert verdict["s1_decision"] == "train S0 and S1 and compare"

    def test_summary_by_t_fractions_add_up(self, stats: dict) -> None:
        r'''Token, weather and noise fractions of within sum to one.'''
        table = diag.summary_by_t(stats)

        assert len(table) == 2 * N_STEPS
        np.testing.assert_allclose(
            table[["token_frac", "weather_frac", "noise_frac"]].sum(axis=1),
            1.0, rtol=1e-9,
        )
        a2_rows = table[table["approach"] == "a2"]
        np.testing.assert_allclose(
            a2_rows["traj_corr_last"], stats["a2_traj_token_corr"][:, -1],
        )
        assert table.loc[table["approach"] == "a1", "traj_deviation"] \
            .isna().all()

    def test_summary_by_approach_rows(self, stats: dict) -> None:
        r'''One row per collection with the whole-run shares.'''
        table = diag.summary_by_approach(stats)

        assert table["approach"].tolist() == ["a2", "a1"]
        assert table.loc[0, "between"] == pytest.approx(
            float(stats["a2_between"])
        )
        assert table.loc[0, "traj_t_share"] == pytest.approx(
            float(stats["a2_traj_t_share"])
        )
        assert np.isnan(table.loc[1, "traj_t_share"])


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

    def test_load_stats_rejects_older_version(
            self,
            tmp_path: object,
    ) -> None:
        r'''Statistics without the current version must be rerun.'''
        np.savez(tmp_path / diag.STATS_FILE, t_grid=np.zeros(2))

        with pytest.raises(ValueError, match="rerun"):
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
