# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/feature_swap_maintenance_european_blocking.py.

Covers the 1 + gamma scaling with silent features set to gamma and
zeroing or 1 - gamma weakening (no negative activation), the red and
blue feature sets and
their roles, the sweep settings and the blocking-matrix titles, the
blocking persistence and its summary, the per-field diagnostics, a
sweep with synthetic forecasts and its redrawing from the run files.
'''

# System modules
import argparse
import json
import pathlib
from typing import Optional

# External modules
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

# Internal modules
from evaluation.sae import feature_swap_maintenance_european_blocking as swap
from MyModel.interpret import TopKSAE, initialise_sae


LATITUDE = np.linspace(-87.1875, 87.1875, 32)
LONGITUDE = np.arange(64) * 5.625
# Daily-mean Z500 above this is a blocking day for the fake diagnostics.
BLOCKED_ABOVE = 5500.0


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_substitution_parts() -> dict:
    r'''One-block identity network, small SAE and a hidden state.'''
    torch.manual_seed(19921225)
    network = torch.nn.Module()
    network.blocks = torch.nn.ModuleList([torch.nn.Identity()])
    sae = TopKSAE(n_input=4, n_dict=6, k=3, k_aux=6)
    initialise_sae(sae)
    sae.eval()
    return {"network": network, "sae": sae, "mean": torch.zeros(4),
            "scale": 2.0, "hidden": torch.randn(1, 5, 4)}


def _make_daily(
        init: pd.Timestamp,
        value: float,
        n_leads: int = 4,
) -> xr.DataArray:
    r'''Uniform daily Z500 of ``n_leads`` lead days on the model grid.'''
    return xr.DataArray(
        np.full((n_leads, LATITUDE.size, LONGITUDE.size), value),
        dims=("time", "latitude", "longitude"),
        coords={"time": pd.date_range(init, periods=n_leads),
                "latitude": LATITUDE, "longitude": LONGITUDE},
    )


def _fake_diagnostics(
        field: xr.DataArray,
        climatology: object,
        args: object,
) -> xr.Dataset:
    r'''Blocking where the field mean exceeds ``BLOCKED_ABOVE``.'''
    mean = field.mean(("latitude", "longitude")).values
    blocked = mean > BLOCKED_ABOVE
    return xr.Dataset(
        {
            "european_blocking_day": ("time", blocked),
            "max_contiguous_blocked_cells": ("time", 3 * blocked.astype(int)),
            "blocking_intensity_gpm": ("time", mean - BLOCKED_ABOVE),
            "blocking_intensity_center_lon": ("time",
                                              np.full(mean.size, 20.0)),
            "blocking_intensity_center_lat": ("time",
                                              np.full(mean.size, 60.0)),
        },
        coords={"time": field["time"].values},
    )


def _run_fake_sweep(
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    r'''A swap and a zero run from two blocking days, written to disk.'''
    monkeypatch.setattr(swap.blocking, "compute_daily_diagnostics",
                        _fake_diagnostics)
    monkeypatch.setattr(swap.blocking, "calculate_z500_anomaly",
                        lambda field, clim: field - BLOCKED_ABOVE)
    args = swap.build_parser().parse_args([
        "--init-group", "blocking", "--gammas", "1",
        "--variants", "swap", "zero", "--max-lead-days", "3",
        "--dpi", "30",
    ])
    inits = list(pd.to_datetime(["2020-02-01", "2020-03-01"]))
    baseline = {
        init: {"analysis": _make_daily(init, 5600.0),
               "original": _make_daily(init, 5600.0)}
        for init in inits
    }

    def forecast(
            init: pd.Timestamp,
            amplify: list[int],
            zero: Optional[list[int]],
            gamma: float,
    ) -> tuple[xr.DataArray, dict]:
        r'''Blocking ends when amplified, stays when only zeroed.'''
        value = 5400.0 if gamma > 0 else 5600.0
        return _make_daily(init, value), {"n_forced_token_steps": 1}

    swap.run_sweep(
        args, swap.swap_roles({"red": [1, 2], "blue": [3]}, "blocking"),
        inits, baseline, forecast, None, np.ones(512, dtype=bool),
        tmp_path,
    )


def _make_persistence_table() -> pd.DataFrame:
    r'''Lead diagnostics: original blocks leads 0-3, swap leads 0-1.'''
    rows = []
    for source, blocked in (("original", {0, 1, 2, 3}),
                            ("swap,gamma=1", {0, 1})):
        for lead in range(4):
            rows.append({
                "init_date": pd.Timestamp("2020-02-01"), "source": source,
                "lead_days": lead,
                "european_blocking_day": lead in blocked,
            })
    return pd.DataFrame(rows)


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestFeatureSwapFunctional:
    r'''A sweep with synthetic forecasts and diagnostics.'''

    def test_run_sweep_measures_lost_persistence(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A swap that ends blocking shortens persistence, loses events.'''
        monkeypatch.setattr(swap.blocking, "compute_daily_diagnostics",
                            _fake_diagnostics)
        monkeypatch.setattr(swap.blocking, "calculate_z500_anomaly",
                            lambda field, clim: field - BLOCKED_ABOVE)
        titles = {}
        draw_matrix = swap.fmod.plot_blocking_matrix

        def _record_matrix(*parts: object, **options: object) -> object:
            r'''Keep the panel titles, then draw as usual.'''
            titles.update(options.get("titles") or {})
            return draw_matrix(*parts, **options)

        monkeypatch.setattr(swap.fmod, "plot_blocking_matrix",
                            _record_matrix)
        args = swap.build_parser().parse_args([
            "--init-group", "blocking", "--gammas", "1",
            "--variants", "swap", "zero", "--max-lead-days", "3",
            "--dpi", "30",
        ])
        inits = list(pd.to_datetime(["2020-02-01", "2020-03-01"]))
        baseline = {
            init: {"analysis": _make_daily(init, 5600.0),
                   "original": _make_daily(init, 5600.0)}
            for init in inits
        }
        roles = swap.swap_roles({"red": [1, 2], "blue": [3]}, "blocking")

        def forecast(
                init: pd.Timestamp,
                amplify: list[int],
                zero: Optional[list[int]],
                gamma: float,
        ) -> tuple[xr.DataArray, dict]:
            r'''Blocking ends when amplified, stays when only zeroed.'''
            value = 5400.0 if gamma > 0 else 5600.0
            return _make_daily(init, value), {"n_forced_token_steps": 1}

        summary = swap.run_sweep(
            args, roles, inits, baseline, forecast, None,
            np.ones(512, dtype=bool), tmp_path,
        ).set_index("source")

        assert summary.loc["swap,gamma=1", "mean_persistence_change"] == -3.0
        assert summary.loc["swap,gamma=1", "n_shorter"] == 2
        assert summary.loc["swap,gamma=1", "n_lost_events"] == 2
        assert summary.loc["zero", "mean_persistence_change"] == 0.0
        assert summary["amplified_features"].iloc[0] == "3"
        assert titles == {"analysis": "ERA5", "original": "Original",
                          "swap,gamma=1": "Swap, γ = 1",
                          "zero": "Zero only"}
        for name in ("lead_diagnostics.csv", "persistence_summary.csv",
                     "transition_summary.csv", "modified_tokens.csv",
                     "daily_z500.nc", "blocking_matrix.png",
                     "blocking_intensity_leads.png",
                     "z500_difference_maps.png"):
            assert (tmp_path / name).is_file()
        for init in ("2020-02-01", "2020-03-01"):
            for name in swap.z500_maps.FIGURE_NAMES.values():
                assert (tmp_path / "init_maps" / init / name).is_file()
        roles_table = pd.read_csv(tmp_path / "feature_sets.csv")
        assert roles_table.groupby("role")["colour"].first().to_dict() == {
            "amplified": "blue", "zeroed": "red",
        }
        parameters = json.loads(
            (tmp_path / "run_parameters.json").read_text(),
        )
        assert parameters["zeroed"]["features"] == [1, 2]

    def test_main_replot_dir_redraws_from_files(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--replot-dir redraws a finished run without any forecast.'''
        _run_fake_sweep(tmp_path, monkeypatch)
        figures = ("blocking_matrix.png", "blocking_intensity_leads.png",
                   "z500_difference_maps.png")
        for name in figures:
            (tmp_path / name).unlink()
        monkeypatch.setattr(swap.blocking, "load_climatology",
                            lambda args, hours=None: None)
        drawn = {}
        draw_maps = swap.fmod.plot_difference_maps

        def _record_maps(*parts: object, **options: object) -> object:
            r'''Keep the anomaly and the title, then draw as usual.'''
            drawn["anomaly"], drawn["title"] = parts[0], parts[3]
            return draw_maps(*parts, **options)

        monkeypatch.setattr(swap.fmod, "plot_difference_maps",
                            _record_maps)

        result = swap.main(["--replot-dir", str(tmp_path), "--dpi", "30"])

        assert result.empty
        for name in figures:
            assert (tmp_path / name).is_file()
        assert drawn["anomaly"].dims == (
            "init", "lead", "latitude", "longitude",
        )
        np.testing.assert_allclose(drawn["anomaly"].values, 100.0)
        assert drawn["title"].startswith("Maintenance features, 2 ")


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestFeatureSwapUnittest:
    r'''Scaling, feature roles, settings and persistence.'''

    def test_scaling_amplifies_firing_forces_silent_zeroes_opposite(
            self,
    ) -> None:
        r'''Firing x (1 + gamma), silent set to gamma, opposite set to 0.'''
        parts = _make_substitution_parts()
        mask = np.array([True, False, True, False, False])
        region = torch.as_tensor(mask)
        hidden = parts["hidden"]
        with torch.no_grad():
            _, _, acts, _ = swap.RegionalFeatureScaling(
                parts["network"], parts["sae"], parts["mean"],
                parts["scale"], [0], mask, layer_index=0,
            )._encode(hidden)
        # A feature silent on a region token, so that it is forced there.
        feature = int(torch.nonzero((acts[region] == 0).any(dim=0))[0])
        opposite = 5 if feature != 5 else 4
        alpha, beta = acts[:, feature], acts[:, opposite]
        target = torch.where(alpha > 0, 1.5 * alpha,
                             torch.full_like(alpha, 0.5))
        raised = torch.where(region, target - alpha, torch.zeros_like(alpha))
        removed = torch.where(region, -beta, torch.zeros_like(beta))
        atoms = parts["sae"].w_dec
        expected = hidden + (
            (raised[:, None] * atoms[feature]
             + removed[:, None] * atoms[opposite]) / parts["scale"]
        ).reshape(hidden.shape)
        scaling = swap.RegionalFeatureScaling(
            parts["network"], parts["sae"], parts["mean"], parts["scale"],
            [feature], mask, gamma=0.5, zero_indices=[opposite],
            layer_index=0,
        )

        with torch.no_grad():
            output = scaling.modify(hidden)

        torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-5)
        assert bool((alpha + raised >= 0).all())
        assert scaling.increase == 0.5
        assert scaling.value == 0.5
        assert scaling.weaken == "zero"
        assert scaling.zero_fraction == 1.0
        summary = scaling.forcing_summary()
        assert summary["share_originally_active"] < 1.0
        assert summary["n_zeroed_token_steps"] == 2

    def test_scaling_weaken_scale_keeps_one_minus_gamma(self) -> None:
        r'''weaken="scale" leaves (1 - gamma) of the opposite features.'''
        parts = _make_substitution_parts()
        mask = np.array([True, False, True, False, False])
        region = torch.as_tensor(mask)
        hidden = parts["hidden"]
        with torch.no_grad():
            _, _, acts, _ = swap.RegionalFeatureScaling(
                parts["network"], parts["sae"], parts["mean"],
                parts["scale"], [0], mask, layer_index=0,
            )._encode(hidden)
        # The opposite feature fires most in the region, so it is cut.
        opposite = int(acts[region].sum(dim=0).argmax())
        feature = 0 if opposite != 0 else 1
        alpha, beta = acts[:, feature], acts[:, opposite]
        target = torch.where(alpha > 0, 1.5 * alpha,
                             torch.full_like(alpha, 0.5))
        raised = torch.where(region, target - alpha, torch.zeros_like(alpha))
        removed = torch.where(region, -0.5 * beta, torch.zeros_like(beta))
        atoms = parts["sae"].w_dec
        expected = hidden + (
            (raised[:, None] * atoms[feature]
             + removed[:, None] * atoms[opposite]) / parts["scale"]
        ).reshape(hidden.shape)
        scaling = swap.RegionalFeatureScaling(
            parts["network"], parts["sae"], parts["mean"], parts["scale"],
            [feature], mask, gamma=0.5, zero_indices=[opposite],
            layer_index=0, weaken="scale",
        )

        with torch.no_grad():
            output = scaling.modify(hidden)

        torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-5)
        assert float(beta[region].sum()) > 0.0
        assert scaling.zero_fraction == 0.5
        assert scaling.forcing_summary()["mean_zeroed_activation"] == (
            pytest.approx(0.5 * float(beta[region].mean()))
        )

    @pytest.mark.parametrize(
        "options, match",
        [({"weaken": "half"}, "weaken"),
         ({"weaken": "scale", "gamma": 1.5}, "must be <= 1")],
    )
    def test_scaling_rejects_bad_weakening(
            self,
            options: dict,
            match: str,
    ) -> None:
        r'''Unknown weakenings and 1 - gamma below zero are refused.'''
        parts = _make_substitution_parts()
        settings = {"gamma": 0.5, **options}

        with pytest.raises(ValueError, match=match):
            swap.RegionalFeatureScaling(
                parts["network"], parts["sae"], parts["mean"],
                parts["scale"], [0], np.ones(5, dtype=bool),
                zero_indices=[1], layer_index=0, **settings,
            )

    @pytest.mark.parametrize("fraction", [-0.1, 1.5, float("nan")])
    def test_forcing_rejects_zero_fraction_outside_unit_interval(
            self,
            fraction: float,
    ) -> None:
        r'''The share removed from the zeroed features lies in [0, 1].'''
        parts = _make_substitution_parts()

        with pytest.raises(ValueError, match="zero_fraction"):
            swap.fmod.RegionalFeatureForcing(
                parts["network"], parts["sae"], parts["mean"],
                parts["scale"], [0], 0.1, np.ones(5, dtype=bool),
                mode="hybrid", layer_index=0, zero_indices=[1],
                zero_fraction=fraction,
            )

    def test_weakening_options_keep_default_calls(self) -> None:
        r'''zero adds no keyword, scale passes it, others are refused.'''
        assert swap.weakening_options() == {}
        assert swap.weakening_options("scale") == {"weaken": "scale"}
        with pytest.raises(ValueError, match="weaken"):
            swap.weakening_options("half")

    def test_scaling_active_steps_modify_the_first_calls_only(self) -> None:
        r'''Calls past active_steps pass on untouched, every forecast.'''
        parts = _make_substitution_parts()
        mask = np.ones(5, dtype=bool)
        hidden = parts["hidden"]
        block = parts["network"].blocks[0]
        scaling = swap.RegionalFeatureScaling(
            parts["network"], parts["sae"], parts["mean"], parts["scale"],
            [0, 1, 2, 3, 4, 5], mask, gamma=0.5, layer_index=0,
            steps_per_forecast=3, active_steps=1,
        )

        with torch.no_grad(), scaling:
            outputs = [block(hidden) for _ in range(4)]

        assert not torch.equal(outputs[0], hidden)
        assert torch.equal(outputs[1], hidden)
        assert torch.equal(outputs[2], hidden)
        torch.testing.assert_close(outputs[3], outputs[0])
        assert scaling.active_steps == 1
        assert scaling.forcing_summary()["n_forced_token_steps"] == 2 * 5 * 6

    def test_scaling_without_active_steps_modifies_every_call(self) -> None:
        r'''The default keeps the whole-forecast intervention.'''
        parts = _make_substitution_parts()
        block = parts["network"].blocks[0]
        scaling = swap.RegionalFeatureScaling(
            parts["network"], parts["sae"], parts["mean"], parts["scale"],
            [0, 1, 2, 3, 4, 5], np.ones(5, dtype=bool), gamma=0.5,
            layer_index=0, steps_per_forecast=3,
        )

        with torch.no_grad(), scaling:
            outputs = [block(parts["hidden"]) for _ in range(3)]

        assert scaling.active_steps is None
        for output in outputs:
            assert not torch.equal(output, parts["hidden"])

    @pytest.mark.parametrize(
        "steps_per_forecast, active_steps",
        [(None, 1), (3, 0)],
    )
    def test_scaling_rejects_bad_active_steps(
            self,
            steps_per_forecast: Optional[int],
            active_steps: int,
    ) -> None:
        r'''active_steps needs the step count and must be positive.'''
        parts = _make_substitution_parts()

        with pytest.raises(ValueError, match="active_steps"):
            swap.RegionalFeatureScaling(
                parts["network"], parts["sae"], parts["mean"],
                parts["scale"], [0], np.ones(5, dtype=bool), gamma=0.5,
                layer_index=0, steps_per_forecast=steps_per_forecast,
                active_steps=active_steps,
            )

    def test_maintenance_feature_sets_follow_the_figure(self) -> None:
        r'''Candidates by rank: positive red, negative blue.'''
        statistics = pd.DataFrame({
            "set": "maintenance", "subset": "discovery",
            "feature": [0, 1, 2, 3], "tested": True,
            "effect_size": [2.0, 1.0, -1.5, -0.5],
            "mean_diff": [0.4, 0.1, -0.3, -0.1],
            "diff_ci_lo": [0.2, 0.0, -0.5, -0.2],
            "diff_ci_hi": [0.6, 0.2, -0.1, 0.0],
            "q_value": [0.01] * 4,
        })
        candidates = pd.DataFrame({
            "set": ["maintenance", "maintenance", "lead1"],
            "feature": [0, 2, 1], "direction": ["positive", "negative",
                                                "positive"],
            "rank": [1, 1, 1],
        })

        sets = swap.maintenance_feature_sets(statistics, candidates, 5)

        assert sets == {"red": [0], "blue": [2]}

    @pytest.mark.parametrize(
        "group, amplified, zeroed",
        [("blocking", ("blue", [3]), ("red", [1, 2])),
         ("non_blocking", ("red", [1, 2]), ("blue", [3]))],
    )
    def test_swap_roles_follow_the_starting_group(
            self,
            group: str,
            amplified: tuple,
            zeroed: tuple,
    ) -> None:
        r'''Blocking days amplify blue; non-blocking days amplify red.'''
        roles = swap.swap_roles({"red": [1, 2], "blue": [3]}, group)

        assert roles["amplify"] == amplified
        assert roles["zero"] == zeroed

    def test_sweep_settings_variants(self) -> None:
        r'''swap and amplify per gamma; zero once with gamma 0.'''
        settings = swap.sweep_settings([0.5, 2.0],
                                       ["swap", "amplify", "zero"])

        assert settings == [
            ("swap,gamma=0.5", 0.5, True), ("swap,gamma=2", 2.0, True),
            ("amplify,gamma=0.5", 0.5, False),
            ("amplify,gamma=2", 2.0, False), ("zero", 0.0, True),
        ]

    @pytest.mark.parametrize(
        "variants, expected",
        [
            (["swap"], ["γ = 0.5", "γ = 2"]),
            (["swap", "zero"], ["Swap, γ = 0.5", "Swap, γ = 2",
                                "Zero only"]),
        ],
    )
    def test_map_row_labels(
            self,
            variants: list[str],
            expected: list[str],
    ) -> None:
        r'''One variant is named by gamma, several by variant and gamma.'''
        settings = swap.sweep_settings([0.5, 2.0], variants)

        labels = swap.map_row_labels(settings)

        assert list(labels.values()) == expected

    def test_matrix_titles_show_gamma_only(self) -> None:
        r'''Every matrix panel is titled by its gamma, zero by gamma=0.'''
        settings = swap.sweep_settings([0.5, 2.0], ["swap", "zero"])

        assert swap.matrix_titles(settings) == {
            "swap,gamma=0.5": "gamma=0.5", "swap,gamma=2": "gamma=2",
            "zero": "gamma=0",
        }

    def test_scaling_takes_one_gamma_per_feature(self) -> None:
        r'''Each feature x (1 + its gamma) firing, its gamma when silent.'''
        parts = _make_substitution_parts()
        mask = np.array([True, False, True, False, False])
        region = torch.as_tensor(mask)[:, None]
        hidden = parts["hidden"]
        # Every feature: with k = 3 of 6, some are silent on every token.
        features = list(range(6))
        gammas = np.linspace(0.25, 1.5, 6)
        with torch.no_grad():
            _, _, acts, _ = swap.RegionalFeatureScaling(
                parts["network"], parts["sae"], parts["mean"],
                parts["scale"], [0], mask, layer_index=0,
            )._encode(hidden)
        alpha = acts[:, features]
        factor = torch.as_tensor(gammas, dtype=alpha.dtype)
        target = torch.where(alpha > 0, alpha * (1.0 + factor),
                             factor.expand_as(alpha))
        raised = torch.where(region, target - alpha, torch.zeros_like(alpha))
        expected = hidden + (
            (raised @ parts["sae"].w_dec[features]) / parts["scale"]
        ).reshape(hidden.shape)
        scaling = swap.RegionalFeatureScaling(
            parts["network"], parts["sae"], parts["mean"], parts["scale"],
            features, mask, gamma=gammas, layer_index=0,
        )

        with torch.no_grad():
            output = scaling.modify(hidden)

        torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-5)
        assert bool((alpha[region.expand_as(alpha)] == 0).any())
        np.testing.assert_allclose(scaling.increase, gammas)
        np.testing.assert_allclose(scaling.value, gammas)
        assert scaling.zero_fraction == 1.0

    def test_scaling_weaken_scale_takes_one_zero_gamma_per_feature(
            self,
    ) -> None:
        r'''With zero_gamma each weakened feature keeps 1 - its gamma.'''
        parts = _make_substitution_parts()
        mask = np.ones(5, dtype=bool)
        hidden = parts["hidden"]
        with torch.no_grad():
            _, _, acts, _ = swap.RegionalFeatureScaling(
                parts["network"], parts["sae"], parts["mean"],
                parts["scale"], [0], mask, layer_index=0,
            )._encode(hidden)
        amplified, weakened = [0, 1, 2], [3, 4, 5]
        cuts = np.array([0.25, 0.5, 0.75])
        alpha, beta = acts[:, amplified], acts[:, weakened]
        target = torch.where(alpha > 0, 1.5 * alpha,
                             torch.full_like(alpha, 0.5))
        kept = beta * torch.as_tensor(cuts, dtype=beta.dtype)
        atoms = parts["sae"].w_dec
        expected = hidden + (
            ((target - alpha) @ atoms[amplified] - kept @ atoms[weakened])
            / parts["scale"]
        ).reshape(hidden.shape)
        scaling = swap.RegionalFeatureScaling(
            parts["network"], parts["sae"], parts["mean"], parts["scale"],
            amplified, mask, gamma=[0.5, 0.5, 0.5], zero_indices=weakened,
            layer_index=0, weaken="scale", zero_gamma=cuts,
        )

        with torch.no_grad():
            output = scaling.modify(hidden)

        torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(scaling.zero_fraction, cuts)
        assert scaling.forcing_summary()["mean_zeroed_activation"] == (
            pytest.approx(float(kept.sum()) / kept.numel())
        )

    def test_scaling_per_feature_without_weakened_features(self) -> None:
        r'''Per-feature gammas need no zero_gamma when nothing weakens.'''
        parts = _make_substitution_parts()

        scaling = swap.RegionalFeatureScaling(
            parts["network"], parts["sae"], parts["mean"], parts["scale"],
            [0, 1], np.ones(5, dtype=bool), gamma=[0.5, 0.2],
            layer_index=0, weaken="scale",
        )

        assert scaling.zero_fraction == 1.0
        np.testing.assert_allclose(scaling.boost, [0.5, 0.2])

    @pytest.mark.parametrize(
        "options, match",
        [({"gamma": [0.5, 0.5, 0.5]}, "3 values for 2 features"),
         ({"gamma": [0.5, -0.1]}, "finite and >= 0"),
         ({"gamma": [0.5, 0.5], "weaken": "scale"}, "need zero_gamma"),
         ({"gamma": [0.5, 0.5], "weaken": "scale", "zero_gamma": [1.5]},
          "must be <= 1"),
         ({"gamma": [0.5, 0.5], "weaken": "scale",
           "zero_gamma": [0.2, 0.3]}, "2 values for 1 features")],
    )
    def test_scaling_rejects_bad_per_feature_gammas(
            self,
            options: dict,
            match: str,
    ) -> None:
        r'''Per-feature gammas fit the features and stay in range.'''
        parts = _make_substitution_parts()

        with pytest.raises(ValueError, match=match):
            swap.RegionalFeatureScaling(
                parts["network"], parts["sae"], parts["mean"],
                parts["scale"], [0, 1], np.ones(5, dtype=bool),
                zero_indices=[2], layer_index=0, **options,
            )

    def test_forcing_needs_hybrid_for_per_feature_values(self) -> None:
        r'''Per-feature targets are refused outside the hybrid mode.'''
        parts = _make_substitution_parts()

        with pytest.raises(ValueError, match="needs mode 'hybrid'"):
            swap.fmod.RegionalFeatureForcing(
                parts["network"], parts["sae"], parts["mean"],
                parts["scale"], [0, 1], [0.1, 0.2], np.ones(5, dtype=bool),
                mode="set", layer_index=0,
            )

    def test_silent_activation_per_feature(self) -> None:
        r'''Silent features take their own gamma, 0, or the set value.'''
        gammas = np.array([0.0, 0.2, 0.4])

        np.testing.assert_allclose(swap.silent_activation(gammas),
                                   [0.0, 0.2, 0.4])
        np.testing.assert_allclose(swap.silent_activation(gammas, "zero"),
                                   0.0)
        np.testing.assert_allclose(
            swap.silent_activation(gammas, silent_value=0.5),
            [0.0, 0.5, 0.5])

    def test_map_row_labels_name_random_draws(self) -> None:
        r'''A draw is named by its number and its mean gamma.'''
        settings = [("swap,random=1", 0.05, True),
                    ("swap,random=2", 0.0731, True)]

        labels = swap.map_row_labels(settings)

        assert labels == {"swap,random=1": "Random 1, mean γ = 0.05",
                          "swap,random=2": "Random 2, mean γ = 0.0731"}
        assert swap.map_row_labels(
            settings[:1] + [("zero", 0.0, True)])["swap,random=1"] == (
            "Swap, random 1, mean γ = 0.05")
        assert swap.source_titles(settings)["swap,random=1"] == (
            "Random 1, mean γ = 0.05")

    def test_run_hook_options_refuse_random_runs(self) -> None:
        r'''A run of per-feature gammas cannot be rolled out from one.'''
        with pytest.raises(ValueError, match="random_gammas.csv"):
            swap.run_hook_options(argparse.Namespace(
                random_gammas=[0.01, 0.1]))

    def test_blocking_persistence_and_summary(self) -> None:
        r'''Blocking days in a row from lead 1 and their change.'''
        persistence = swap.blocking_persistence(_make_persistence_table())

        summary = swap.summarise_persistence(persistence).set_index(
            "source",
        )

        assert persistence.set_index("source")[
            "persistence_days"
        ].to_dict() == {"original": 3, "swap,gamma=1": 1}
        assert summary.loc["swap,gamma=1", "mean_persistence_change"] == -2.0
        assert summary.loc["swap,gamma=1", "n_blocked_at_last_lead"] == 0
        assert summary.loc["original", "n_blocked_at_last_lead"] == 1

    def test_diagnose_field_marks_nonfinite_days(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A blown-up lead day gets a placeholder and a record.'''
        monkeypatch.setattr(swap.blocking, "compute_daily_diagnostics",
                            _fake_diagnostics)
        init = pd.Timestamp("2020-02-01")
        field = _make_daily(init, 5600.0)
        field[2] = np.nan

        rows, record = swap.diagnose_field(field, init, "swap", None, None)

        assert len(rows) == 4
        assert record["first_nonfinite_lead"] == 2
        assert [row["finite"] for row in rows].count(False) == 1

    def test_run_tag_and_defaults(self) -> None:
        r'''The tag names the group, colours and scope.'''
        args = swap.build_parser().parse_args(["--init-group", "blocking"])
        roles = swap.swap_roles({"red": [1, 2], "blue": [3]}, "blocking")

        assert swap._run_tag(args, roles) == (
            "from-blocking_amplify-blue1_zero-red2_region"
        )
        assert swap._run_tag(args, roles, {"subsets": ("discovery",)}) == (
            "from-blocking_amplify-blue1_zero-red2_region_nosplit"
        )
        assert swap._run_tag(
            args, roles, {"subsets": ("discovery", "validation")},
        ) == "from-blocking_amplify-blue1_zero-red2_region"
        assert args.gammas == [1.0]
        assert args.variants == ["swap"]
        assert args.n_top == 10
        assert args.init_maps


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestFeatureSwapErrors:
    r'''Invalid settings and inputs are refused.'''

    def test_scaling_rejects_negative_gamma(self) -> None:
        r'''A negative gamma would weaken, so it is refused.'''
        parts = _make_substitution_parts()

        with pytest.raises(ValueError, match="gamma"):
            swap.RegionalFeatureScaling(
                parts["network"], parts["sae"], parts["mean"],
                parts["scale"], [2], np.ones(5, dtype=bool), gamma=-0.5,
                layer_index=0,
            )

    @pytest.mark.parametrize(
        "changes, match",
        [
            ({"gammas": [-1.0]}, "gammas"),
            ({"gammas": [1.0, 1.0]}, "gammas"),
            ({"variants": ["swap", "swap"]}, "variants"),
            ({"n_top": 0}, "n-top"),
            ({"max_inits": 0}, "max-inits"),
            ({"token_region": [60.0, 0.0, 35.0, 85.0]}, "token-region"),
        ],
    )
    def test_validate_args(self, changes: dict, match: str) -> None:
        r'''Gammas, variants, counts and the region are checked.'''
        args = swap.build_parser().parse_args([])
        for name, value in changes.items():
            setattr(args, name, value)

        with pytest.raises(ValueError, match=match):
            swap._validate_args(args)

    def test_maintenance_feature_sets_need_both_colours(self) -> None:
        r'''A colour without features is refused.'''
        statistics = pd.DataFrame({
            "set": "maintenance", "subset": "discovery", "feature": [0],
            "tested": True, "effect_size": [1.0], "mean_diff": [0.1],
            "diff_ci_lo": [0.0], "diff_ci_hi": [0.2], "q_value": [0.01],
        })
        none = pd.DataFrame(columns=["set", "direction", "rank", "feature"])

        with pytest.raises(ValueError, match="blue"):
            swap.maintenance_feature_sets(statistics, none, 1)

    def test_summarise_persistence_needs_reference(self) -> None:
        r'''The reference source must be present.'''
        persistence = swap.blocking_persistence(_make_persistence_table())

        with pytest.raises(KeyError, match="Reference"):
            swap.summarise_persistence(persistence, "unhooked")

    def test_replot_run_requires_run_files(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A directory without the run files is refused.'''
        with pytest.raises(FileNotFoundError, match="run_parameters"):
            swap.replot_run(tmp_path)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestFeatureSwapEdgeCases:
    r'''Boundary values of the intervention.'''

    def test_scaling_with_gamma_zero_changes_nothing(self) -> None:
        r'''gamma = 0 neither scales nor forces: the output is the input.'''
        parts = _make_substitution_parts()
        scaling = swap.RegionalFeatureScaling(
            parts["network"], parts["sae"], parts["mean"], parts["scale"],
            [0, 1, 2], np.ones(5, dtype=bool), gamma=0.0, layer_index=0,
        )

        with torch.no_grad():
            output = scaling.modify(parts["hidden"])

        torch.testing.assert_close(output, parts["hidden"])
