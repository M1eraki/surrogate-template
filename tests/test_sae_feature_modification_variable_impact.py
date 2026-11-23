# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/feature_modification_variable_impact.py.

Covers the channel layout, the per-channel normalisation, the
latitude-weighted RMSE, the level averaging and the grouped bar figure.
'''

# System modules
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch

# Internal modules
from evaluation.sae import feature_modification_variable_impact as impact
from MyModel.interpret.sae import TopKSAE, initialise_sae
from MyModel.interpret.substitution import SAESubstitution


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _TwoBlocks(torch.nn.Module):
    r'''Two linear "blocks" over (batch, token, 8) activations.'''

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(19921225)
        self.blocks = torch.nn.ModuleList(
            [torch.nn.Linear(8, 8) for _ in range(2)]
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            values = block(values)
        return values


class _AddOneStub(torch.nn.Module):
    r'''Forecast module adding 1 to the packed state at every step.'''

    state_key = "truth"

    def forward(self, truth: torch.Tensor) -> tuple[torch.Tensor]:
        return (truth + 1.0,)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _run(network: torch.nn.Module, values: torch.Tensor,
         substitution: object = None) -> torch.Tensor:
    r'''Network output, with an optional substitution active.'''
    with torch.no_grad():
        if substitution is None:
            return network(values)
        with substitution:
            return network(values)

def _var_names() -> list[str]:
    r'''The ten state variables in dataset order.'''
    return list(impact.SHORT_NAMES)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestImpactUnittest:
    r'''Isolated tests for layout, normalisation and averaging.'''

    def test_to_channels_follows_the_model_layout(self) -> None:
        r'''Six variables x levels first, then four surface slots.'''
        state = torch.zeros((1, 10, 3, 2, 2))
        for var in range(10):
            state[:, var] = var + 10.0 * torch.arange(3.0)[:, None, None]

        channels = impact.to_channels(state)

        assert channels.shape == (1, 6 * 3 + 4, 2, 2)
        np.testing.assert_allclose(channels[0, :4, 0, 0], [0, 10, 20, 1])
        np.testing.assert_allclose(channels[0, 18:, 0, 0], [6, 7, 8, 9])

    def test_channel_std_averages_spatial_stats(self) -> None:
        r'''A (channel, lon, lat) std is reduced to one per channel.'''
        stats = {"in_std": np.full((16, 4, 2), 3.0)}

        assert impact.channel_std(stats, "in_std", 2).tolist() == [3.0] * 16

    def test_normalised_rmse_divides_by_std_and_weights(self) -> None:
        r'''A uniform difference d gives d / std whatever the weights.'''
        difference = torch.full((2, 3, 4, 2), 6.0)
        std = torch.tensor([1.0, 2.0, 3.0])
        weights = torch.tensor([0.5, 1.5])

        rmse = impact.normalised_rmse(difference, std, weights)

        torch.testing.assert_close(
            rmse, torch.tensor([[6.0, 3.0, 2.0]] * 2),
        )

    def test_variable_table_pools_levels_before_square_root(self) -> None:
        r'''Level variables use one pooled three-dimensional RMSE.'''
        rmse = np.zeros((1, 6 * 2 + 4))
        rmse[0, :2] = [1.0, 3.0]
        rmse[0, -1] = 7.0

        means, levels = impact.variable_table(
            rmse, ["0.1"], _var_names(), np.array([500, 850]),
        )

        assert means.loc[means["label"] == "Z", "normalised_rmse"] .item() == np.sqrt(5.0)
        assert means.loc[means["label"] == "T2m", "normalised_rmse"].item() \
            == 7.0
        assert len(means) == 10
        assert len(levels) == 6 * 2 + 4

    def test_lead_steps_counts_six_hour_calls(self) -> None:
        r'''Seven days are 28 steps; one step is a quarter day.'''
        assert impact.lead_steps(7) == 28
        assert impact.lead_steps(0.25) == 1

    def test_rollout_feeds_every_output_back(self) -> None:
        r'''Three steps of +1 give 3 at the final lead.'''
        from types import SimpleNamespace

        model = SimpleNamespace(module=_AddOneStub())
        state = torch.zeros((2, 1, 10, 3, 4, 2))

        final = impact.rollout(model, state, 3)

        assert final.shape == (2, 10, 3, 4, 2)
        torch.testing.assert_close(final, torch.full_like(final, 3.0))

    def test_rollout_leads_keeps_requested_steps_in_channels(self) -> None:
        r'''One rollout keeps steps 1 and 3 in the channel layout.'''
        from types import SimpleNamespace

        model = SimpleNamespace(module=_AddOneStub())
        state = torch.zeros((2, 1, 10, 3, 4, 2))

        kept = impact.rollout_leads(model, state, [3, 1])

        assert sorted(kept) == [1, 3]
        assert kept[3].shape == (2, 6 * 3 + 4, 4, 2)
        torch.testing.assert_close(kept[1], torch.ones_like(kept[1]))
        torch.testing.assert_close(kept[3], torch.full_like(kept[3], 3.0))

    def test_parser_accepts_several_leads(self) -> None:
        r'''--lead-days takes a list; the default is one 6 h step.'''
        parser = impact.build_parser()

        assert parser.parse_args([]).lead_days == [0.25]
        assert parser.parse_args(
            ["--lead-days", "1", "3", "5", "7"],
        ).lead_days == [1.0, 3.0, 5.0, 7.0]

    def test_reconstruct_modification_is_reconstruction_plus_delta(
            self,
    ) -> None:
        r'''gamma = 0 is reconstruct mode; gamma adds modify's delta.'''
        network = _TwoBlocks()
        sae = TopKSAE(n_input=8, n_dict=16, k=2, k_aux=4)
        initialise_sae(sae)
        sae.eval()
        values = torch.randn(2, 4, 8, generator=torch.Generator()
                             .manual_seed(19921225))
        with torch.no_grad():
            acts, _ = sae.encode(network.blocks[0](values).reshape(-1, 8))
        feature = int(acts.sum(dim=0).argmax())
        common = (network, sae, torch.zeros(8), 1.0, 0)

        def _substitution(cls: type, mode: str, gamma: float) -> object:
            return cls(*common, mode=mode, feature_index=feature,
                       gamma=gamma)

        plain = _run(network, values)
        reconstruct = _run(network, values, SAESubstitution(
            *common, mode="reconstruct",
        ))
        zero = _run(network, values, _substitution(
            impact.ReconstructModification, "modify", 0.0,
        ))
        modified = _run(network, values, _substitution(
            impact.ReconstructModification, "modify", 0.5,
        ))
        added = _run(network, values, _substitution(
            SAESubstitution, "modify", 0.5,
        ))

        torch.testing.assert_close(zero, reconstruct)
        torch.testing.assert_close(
            modified - reconstruct, added - plain, atol=1e-5, rtol=1e-5,
        )

    def test_default_std_is_the_increment_std(self) -> None:
        r'''The parser normalises by res_std unless told otherwise.'''
        parser = impact.build_parser()

        assert parser.parse_args([]).std_key == "res_std"
        assert parser.parse_args(
            ["--std-key", "in_std"],
        ).std_key == "in_std"

    def test_latitude_weights_have_mean_one(self) -> None:
        r'''Weights from the stats file are rescaled to mean one.'''
        weights = impact.latitude_weights(
            {"lat_weights": np.array([1.0, 3.0])}, np.array([10.0, 20.0]),
        )

        np.testing.assert_allclose(weights, [0.5, 1.5])


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestImpactFunctional:
    r'''Figure-level tests.'''

    def test_plot_groups_by_gamma_and_stars_the_largest(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Two gammas x ten variables, one star per group on Z.'''
        rows = []
        for gamma in (-0.5, 0.5):
            for slot, label in enumerate(impact.SHORT_NAMES.values()):
                rows.append({
                    "gamma": gamma, "variable": label, "label": label,
                    "normalised_rmse": 1.0 if label == "Z" else 0.1 * slot,
                })

        figure = impact.plot_variable_impact(
            pd.DataFrame(rows), "test", tmp_path / "impact.png", dpi=60,
        )

        axis = figure.axes[0]
        assert len(axis.patches) == 20
        assert [tick.get_text() for tick in axis.get_xticklabels()] == [
            "γ = -0.5", "γ = 0.5",
        ]
        stars = [line for line in axis.lines if line.get_marker() == "*"]
        assert len(stars) == 2
        assert len(axis.get_legend().get_texts()) == 10
        assert (tmp_path / "impact.png").exists()
        plt.close(figure)

    def test_lead_panels_draw_two_by_two_with_one_legend(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Four leads give a 2 x 2 grid of bar panels, one legend.'''
        rows = []
        for days in (1.0, 3.0, 5.0, 7.0):
            for gamma in (-0.5, 0.5):
                for slot, label in enumerate(impact.SHORT_NAMES.values()):
                    rows.append({
                        "gamma": gamma, "variable": label, "label": label,
                        "normalised_rmse": days * (1.0 + 0.1 * slot),
                        "lead_days": days,
                    })

        figure = impact.plot_lead_panels(
            pd.DataFrame(rows), "test", tmp_path / "leads.png", dpi=60,
        )

        assert len(figure.axes) == 4
        assert [axis.get_title() for axis in figure.axes] == [
            "Lead 1 d (4 steps)", "Lead 3 d (12 steps)",
            "Lead 5 d (20 steps)", "Lead 7 d (28 steps)",
        ]
        assert all(len(axis.patches) == 20 for axis in figure.axes)
        assert figure.axes[0].get_ylabel() != ""
        assert figure.axes[1].get_ylabel() == ""
        assert figure.axes[0].get_xlabel() == ""
        assert figure.axes[3].get_xlabel() == "Feature modification"
        assert len(figure.legends) == 1
        assert len(figure.legends[0].get_texts()) == 10
        assert (tmp_path / "leads.png").exists()
        plt.close(figure)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestImpactErrors:
    r'''Error condition tests.'''

    def test_channel_std_rejects_wrong_channel_count(self) -> None:
        r'''A std of the wrong length raises ValueError.'''
        with pytest.raises(ValueError, match="expected"):
            impact.channel_std({"in_std": np.ones(10)}, "in_std", 13)

    def test_lead_steps_rejects_partial_steps(self) -> None:
        r'''A lead that is not a whole number of 6 h steps raises.'''
        with pytest.raises(ValueError, match="whole number"):
            impact.lead_steps(0.1)

    def test_reconstruct_baseline_needs_reconstruct_substitution(
            self,
    ) -> None:
        r'''modify against an error-free baseline is refused early.'''
        with pytest.raises(ValueError, match="--substitution reconstruct"):
            impact.main(["--baseline", "reconstruct"])

    def test_channel_std_rejects_missing_key(self) -> None:
        r'''A missing key raises KeyError.'''
        with pytest.raises(KeyError, match="res_std"):
            impact.channel_std({}, "res_std", 13)
