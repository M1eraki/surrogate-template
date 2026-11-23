# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/feature_modification_european_blocking.py.

Covers the selection of initial times and features, the rollout
length, the per-lead rows, the blocking summaries against the original
forecast, the unhooked forecast path and the figures.
'''

# System modules
import argparse
import json
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from matplotlib.collections import QuadMesh

# Internal modules
from evaluation.sae import feature_modification_european_blocking as fmod
from MyModel.interpret import SAESubstitution, TopKSAE, initialise_sae


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_table() -> pd.DataFrame:
    r'''Lead diagnostics of two initial times and three sources.

    The original forecast blocks at lead 3 of the first initial time
    only; gamma=0.05 adds leads 1 and 2 there, forming a 3-day event,
    and lead 4 of the second initial time.
    '''
    rows = []
    blocked = {
        ("2020-01-01", "original"): {3},
        ("2020-01-01", "gamma=0.05"): {1, 2, 3},
        ("2020-01-09", "original"): set(),
        ("2020-01-09", "gamma=0.05"): {4},
        ("2020-01-01", "analysis"): {0, 1},
        ("2020-01-09", "analysis"): set(),
    }
    for (init, source), leads in blocked.items():
        for lead in range(6):
            rows.append({
                "init_date": pd.Timestamp(init),
                "source": source,
                "lead_days": lead,
                "valid_date": pd.Timestamp(init) + pd.Timedelta(days=lead),
                "european_blocking_day": lead in leads,
                "max_contiguous_blocked_cells": 2 * (lead in leads),
                "blocking_intensity_gpm": 100.0 + 50.0 * (lead in leads)
                + (10.0 if source == "gamma=0.05" else 0.0),
            })
    return pd.DataFrame(rows)


def _make_matrix_table(n_inits: int) -> pd.DataFrame:
    r'''Lead diagnostics of ``n_inits`` initial times, eight leads.'''
    inits = pd.date_range("2020-01-01", periods=n_inits, freq="7D")
    return pd.DataFrame([
        {"init_date": init, "source": source, "lead_days": lead,
         "european_blocking_day": lead % 2 == 1,
         "blocking_intensity_gpm": 100.0 + lead}
        for init in inits
        for source in ("analysis", "original", "gamma=0.05")
        for lead in range(8)
    ])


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


def _make_candidates() -> pd.DataFrame:
    r'''Three blocking-preferring and one non-blocking candidate.'''
    return pd.DataFrame({
        "feature": [5877, 5302, 5014, 1852], "rank": [1, 2, 3, 1],
        "preference": ["blocking"] * 3 + ["non_blocking"],
    })


def _make_fields() -> tuple[xr.DataArray, dict[str, xr.DataArray]]:
    r'''Anomaly and one difference on the 64 x 32 grid, 2 inits.'''
    rng = np.random.default_rng(seed=19921225)
    coords = {
        "init": pd.to_datetime(["2020-01-01", "2020-01-09"]),
        "lead": np.arange(4),
        "latitude": np.linspace(-87.1875, 87.1875, 32),
        "longitude": np.arange(64) * 5.625,
    }
    dims = ("init", "lead", "latitude", "longitude")
    anomaly = xr.DataArray(
        rng.normal(size=(2, 4, 32, 64)).astype(np.float32) * 50.0,
        dims=dims, coords=coords,
    )
    difference = xr.DataArray(
        rng.normal(size=(2, 4, 32, 64)).astype(np.float32),
        dims=dims, coords=coords,
    )
    return anomaly, {"gamma=0.05": difference}


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestFeatureModificationFunctional:
    r'''Figures from synthetic diagnostics and fields.'''

    def test_blocking_figures_written(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Blocking matrix and intensity figures are saved.'''
        table = _make_table()
        sources = ["analysis", "original", "gamma=0.05"]

        first = fmod.plot_blocking_matrix(
            table, sources, "title", tmp_path / "m.png", dpi=30,
        )
        second = fmod.plot_intensity_leads(
            table, sources, "title", tmp_path / "b.png", 120.0, dpi=30,
        )

        assert (tmp_path / "m.png").exists()
        assert (tmp_path / "b.png").exists()
        plt.close(first)
        plt.close(second)

    def test_blocking_matrix_panel_titles_without_title(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Baseline and key on row 1, runs below, dates on column 1.'''
        sources = ["analysis", "original", "gamma=0.05"]

        figure = fmod.plot_blocking_matrix(
            _make_table(), sources, None, tmp_path / "m.png", dpi=30,
            titles={"gamma=0.05": "gamma=0.1"},
        )

        analysis, original, key, modified = figure.axes
        assert [axis.get_title() for axis in figure.axes] == [
            "analysis", "original", "", "gamma=0.1",
        ]
        assert figure.texts == []
        assert not key.axison
        assert "TM European blocking day" in [
            text.get_text() for text in key.texts
        ]
        assert len(analysis.get_yticklabels()) == 2
        assert len(modified.get_yticklabels()) == 2
        assert len(original.get_yticks()) == 0
        assert analysis.get_position().y0 > modified.get_position().y1
        plt.close(figure)

    def test_blocking_matrix_few_inits_stretch_and_share_label(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Few inits: taller panels, one centred label, key apart.'''
        figure = fmod.plot_blocking_matrix(
            _make_matrix_table(3), ["analysis", "original", "gamma=0.05"],
            None, tmp_path / "m.png", dpi=30,
        )

        analysis, _, key, modified = figure.axes
        figure.canvas.draw()
        label = analysis.yaxis.label.get_window_extent()
        top = analysis.get_window_extent()
        low = modified.get_window_extent()
        dates = [text.get_window_extent()
                 for text in analysis.get_yticklabels()]
        entries = sorted(
            (text.get_window_extent() for text in key.texts
             if text.get_text() != "123"),
            key=lambda box: box.y0,
        )
        assert analysis.get_position().height * figure.get_figheight() == (
            pytest.approx(fmod.MATRIX_MIN_HEIGHT_IN)
        )
        assert analysis.get_ylabel() == fmod.MATRIX_Y_LABEL
        assert modified.get_ylabel() == ""
        assert 0.5 * (label.y0 + label.y1) == pytest.approx(
            0.5 * (low.y0 + top.y1), abs=1.0,
        )
        assert 0.0 <= label.x0 and label.x1 < min(box.x0 for box in dates)
        assert all(lower.y1 < upper.y0
                   for lower, upper in zip(entries, entries[1:]))
        plt.close(figure)

    def test_blocking_matrix_many_inits_keep_row_labels(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Many inits: cells keep their height, every row its label.'''
        figure = fmod.plot_blocking_matrix(
            _make_matrix_table(12), ["analysis", "original", "gamma=0.05"],
            None, tmp_path / "m.png", dpi=30,
        )

        analysis, _, _, modified = figure.axes
        assert analysis.get_position().height * figure.get_figheight() == (
            pytest.approx(12 * fmod.MATRIX_CELL_HEIGHT_IN)
        )
        assert modified.get_ylabel() == fmod.MATRIX_Y_LABEL
        plt.close(figure)

    def test_replot_blocking_matrix_from_files(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The matrix of a finished sweep is redrawn from its files.'''
        table = _make_table().replace("gamma=0.05", "gamma=1,force=0.1")
        table.to_csv(tmp_path / "lead_diagnostics.csv", index=False)
        (tmp_path / "run_parameters.json").write_text(json.dumps({
            "settings": [{"source": "gamma=1,force=0.1",
                          "force_value": 0.1, "gamma": 1.0}],
            "arguments": {"intervention": "force", "force_mode": "hybrid"},
        }))

        figure = fmod.replot_blocking_matrix(tmp_path, dpi=30)

        assert [axis.get_title() for axis in figure.axes] == [
            "analysis", "original", "", "gamma=0.1",
        ]
        assert (tmp_path / "blocking_matrix.png").exists()
        plt.close(figure)

    def test_difference_maps_written(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Anomaly and difference maps are saved.'''
        anomaly, differences = _make_fields()

        figure = fmod.plot_difference_maps(
            anomaly, differences, [1, 3], "title", tmp_path / "d.png",
            (0.0, 60.0, 35.0, 85.0), dpi=30,
        )

        assert (tmp_path / "d.png").exists()
        plt.close(figure)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestFeatureModificationUnittest:
    r'''Isolated tests of selection, rows and summaries.'''

    def test_non_blocking_run_starts(self) -> None:
        r'''Runs end at other groups and calendar gaps.'''
        days = pd.DataFrame({
            "time": pd.to_datetime([
                "2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04",
                "2020-01-06", "2020-01-07", "2020-01-08",
            ]).strftime("%Y-%m-%d"),
            "group": ["non_blocking", "non_blocking", "blocking",
                      "non_blocking", "non_blocking", "non_blocking",
                      "excluded"],
        })

        runs = fmod.non_blocking_run_starts(days)
        long_runs = fmod.non_blocking_run_starts(days, min_run_days=2)

        assert runs["run_start"].dt.strftime("%m-%d").tolist() == [
            "01-01", "01-04", "01-06",
        ]
        assert runs["run_length"].tolist() == [2, 1, 2]
        assert long_runs["run_start"].dt.strftime("%m-%d").tolist() == [
            "01-01", "01-06",
        ]

    def test_select_features_by_rank(self) -> None:
        r'''Ranks pick blocking-preferring candidates in order.'''
        candidates = pd.DataFrame({
            "feature": [5877, 5302, 1852], "rank": [1, 2, 1],
            "preference": ["blocking", "blocking", "non_blocking"],
        })

        assert fmod.select_features(candidates, [1]) == [5877]
        assert fmod.select_features(candidates, [2, 1]) == [5302, 5877]

    @pytest.mark.parametrize(
        "lead, hours, sampling, steps",
        [(7, 6, "daily-mean", 31), (7, 6, "instant", 28),
         (2, 12, "daily-mean", 5)],
    )
    def test_rollout_steps(
            self,
            lead: int,
            hours: int,
            sampling: str,
            steps: int,
    ) -> None:
        r'''Step counts match forecast_z500.'''
        assert fmod.rollout_steps(lead, hours, sampling) == steps

    def test_lead_rows(self) -> None:
        r'''One row per lead with the diagnostics of that day.'''
        diagnostics = xr.Dataset(
            {
                "european_blocking_day": ("time", [False, True]),
                "max_contiguous_blocked_cells": ("time", [0, 3]),
                "blocking_intensity_gpm": ("time", [50.0, 150.0]),
                "blocking_intensity_center_lon": ("time", [20.0, 30.0]),
                "blocking_intensity_center_lat": ("time", [60.0, 65.0]),
            },
            coords={"time": pd.date_range("2020-03-01", periods=2)},
        )

        rows = fmod.lead_rows(diagnostics, pd.Timestamp("2020-03-01"),
                              "gamma=0.01")

        assert [row["lead_days"] for row in rows] == [0, 1]
        assert rows[1]["european_blocking_day"] is True
        assert rows[1]["blocking_intensity_gpm"] == pytest.approx(150.0)
        assert rows[0]["source"] == "gamma=0.01"

    def test_init_summary_ignores_lead_zero(self) -> None:
        r'''Lead 0 is not counted; runs and first leads are found.'''
        summary = fmod.init_summary(_make_table(), min_event_days=3)
        rows = summary.set_index(["init_date", "source"])

        analysis = rows.loc[(pd.Timestamp("2020-01-01"), "analysis")]
        modified = rows.loc[(pd.Timestamp("2020-01-01"), "gamma=0.05")]
        assert analysis["n_blocking_days"] == 1
        assert modified["longest_run"] == 3
        assert bool(modified["event_formed"]) is True
        assert modified["first_blocking_lead"] == 1.0
        assert np.isnan(rows.loc[(pd.Timestamp("2020-01-09"), "original"),
                                 "first_blocking_lead"])

    def test_summarise_transitions_against_original(self) -> None:
        r'''Turned days, new events and BI change against original.'''
        summary = fmod.summarise_transitions(
            _make_table(), min_event_days=3,
        ).set_index("source")

        modified = summary.loc["gamma=0.05"]
        assert modified["n_blocking_days"] == 4
        assert modified["n_turned_blocking"] == 3
        assert modified["n_turned_non_blocking"] == 0
        assert modified["n_inits_turned_blocking"] == 2
        assert modified["n_new_events"] == 1
        assert modified["n_lost_events"] == 0
        assert summary.loc["original", "n_lost_events"] == 0
        assert modified["n_inits_with_event"] == 1
        assert summary.loc["original", "n_turned_blocking"] == 0
        assert modified["mean_bi_change"] == pytest.approx(
            (10.0 * 10 + 50.0 * 3) / 10,
        )

    def test_lead_rows_keep_leads_of_a_subset(self) -> None:
        r'''Leads follow the valid dates when days are skipped.'''
        diagnostics = xr.Dataset(
            {
                "european_blocking_day": ("time", [True]),
                "max_contiguous_blocked_cells": ("time", [2]),
                "blocking_intensity_gpm": ("time", [130.0]),
                "blocking_intensity_center_lon": ("time", [20.0]),
                "blocking_intensity_center_lat": ("time", [60.0]),
            },
            coords={"time": pd.to_datetime(["2020-03-04"])},
        )

        rows = fmod.lead_rows(diagnostics, pd.Timestamp("2020-03-01"),
                              "gamma=0.5")

        assert rows[0]["lead_days"] == 3
        assert rows[0]["finite"] is True

    def test_nonfinite_rows_are_placeholders(self) -> None:
        r'''Non-finite days are no blocking day and have no BI.'''
        rows = fmod.nonfinite_rows(
            pd.to_datetime(["2020-03-05", "2020-03-06"]),
            pd.Timestamp("2020-03-01"), "gamma=0.5",
        )

        assert [row["lead_days"] for row in rows] == [4, 5]
        assert not any(row["european_blocking_day"] for row in rows)
        assert all(np.isnan(row["blocking_intensity_gpm"]) for row in rows)

    def test_summarise_transitions_skips_nonfinite_days(self) -> None:
        r'''Blown-up days are counted apart, not as lost blocking.'''
        table = _make_table().assign(finite=True)
        lost = ((table["source"] == "gamma=0.05")
                & (table["init_date"] == pd.Timestamp("2020-01-01"))
                & (table["lead_days"] == 3))
        table.loc[lost, ["finite", "european_blocking_day"]] = [False,
                                                                False]
        table.loc[lost, "blocking_intensity_gpm"] = np.nan

        summary = fmod.summarise_transitions(
            table, min_event_days=3,
        ).set_index("source")

        modified = summary.loc["gamma=0.05"]
        assert modified["n_nonfinite_lead_days"] == 1
        assert modified["n_turned_non_blocking"] == 0
        assert modified["n_turned_blocking"] == 3
        assert summary.loc["original", "n_nonfinite_lead_days"] == 0

    def test_modified_forecast_without_dictionary(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''The unhooked path returns the daily field and no tokens.'''
        daily = xr.DataArray(np.ones((2, 2, 2)),
                             dims=("time", "latitude", "longitude"))
        monkeypatch.setattr(fmod.blocking, "forecast_z500",
                            lambda *args, **kwargs: "hourly")
        monkeypatch.setattr(fmod.blocking, "sample_lead_days",
                            lambda data, *args: daily)
        args = fmod.build_parser().parse_args([])

        result, info = fmod.modified_forecast(
            None, None, "truth", pd.Timestamp("2020-01-01"), args, "gpm",
        )

        assert result is daily
        assert info == {}

    @pytest.mark.parametrize(
        "mode", ["hybrid", "suppress", "negative", "set", "floor", "add"],
    )
    def test_regional_forcing_changes_region_tokens_only(
            self,
            mode: str,
    ) -> None:
        r'''Region tokens get the target activation, others nothing.'''
        parts = _make_substitution_parts()
        mask = np.array([True, False, True, False, False])
        forcing = fmod.RegionalFeatureForcing(
            parts["network"], parts["sae"], parts["mean"], parts["scale"],
            [2], 0.05, mask, mode=mode, layer_index=0, gamma=0.3,
        )
        hidden = parts["hidden"]

        with torch.no_grad():
            _, _, acts, _ = forcing._encode(hidden)
            alpha = acts[:, 2]
            output = forcing.modify(hidden)
            target = {
                "hybrid": torch.where(alpha > 0, alpha * 1.3,
                                      torch.full_like(alpha, 0.05)),
                "suppress": alpha * 0.7,
                "negative": torch.where(alpha > 0, alpha * 0.7,
                                        torch.full_like(alpha, -0.05)),
                "set": torch.full_like(alpha, 0.05),
                "floor": alpha.clamp_min(0.05),
                "add": alpha + 0.05,
            }[mode]
            change = torch.where(torch.as_tensor(mask), target - alpha,
                                 torch.zeros_like(alpha))
            atom = parts["sae"].w_dec[2]
            expected = hidden + (
                change[:, None] * atom[None, :] / parts["scale"]
            ).reshape(hidden.shape)

        torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(output[0, [1, 3, 4]],
                                   hidden[0, [1, 3, 4]])
        summary = forcing.forcing_summary()
        assert summary["n_forced_token_steps"] == 2
        assert summary["mean_original_activation"] == pytest.approx(
            float(alpha[[0, 2]].mean()), abs=1e-6,
        )

    def test_intervention_settings(self) -> None:
        r'''Hybrid crosses gammas and values; set and scale do not.'''
        args = fmod.build_parser().parse_args(["--gammas", "0.3", "0.5"])
        forced = fmod.build_parser().parse_args(["--force-mode", "set"])
        scale = fmod.build_parser().parse_args(
            ["--intervention", "scale", "--gammas", "0.1"],
        )

        hybrid = fmod.intervention_settings(args)

        assert len(hybrid) == 6
        assert hybrid[0] == ("gamma=0.3,force=0.05", 0.05, 0.3)
        assert hybrid[-1] == ("gamma=0.5,force=0.15", 0.15, 0.5)
        assert fmod.intervention_settings(forced) == [
            ("force=0.05", 0.05, 0.0), ("force=0.1", 0.1, 0.0),
            ("force=0.15", 0.15, 0.0),
        ]
        assert fmod.intervention_settings(scale) == [
            ("gamma=0.1", None, 0.1),
        ]
        suppress = fmod.build_parser().parse_args(
            ["--force-mode", "suppress", "--gammas", "0.5", "1"],
        )
        assert fmod.intervention_settings(suppress) == [
            ("suppress=0.5", 0.0, 0.5), ("suppress=1", 0.0, 1.0),
        ]
        negative = fmod.build_parser().parse_args(
            ["--force-mode", "negative"],
        )
        assert fmod.intervention_settings(negative) == [
            ("suppress=1,force=-0.05", 0.05, 1.0),
            ("suppress=1,force=-0.1", 0.1, 1.0),
            ("suppress=1,force=-0.15", 0.15, 1.0),
        ]

    def test_negative_mode_zeroes_firing_and_negates_silent(self) -> None:
        r'''gamma = 1: firing tokens go to 0, silent ones to -value.'''
        parts = _make_substitution_parts()
        mask = np.ones(5, dtype=bool)
        forcing = fmod.RegionalFeatureForcing(
            parts["network"], parts["sae"], parts["mean"], parts["scale"],
            [2], 0.1, mask, mode="negative", layer_index=0, gamma=1.0,
        )
        hidden = parts["hidden"]

        with torch.no_grad():
            _, _, acts, _ = forcing._encode(hidden)
            alpha = acts[:, 2]
            output = forcing.modify(hidden)
            target = torch.where(alpha > 0, torch.zeros_like(alpha),
                                 torch.full_like(alpha, -0.1))
            atom = parts["sae"].w_dec[2]
            expected = hidden + (
                (target - alpha)[:, None] * atom[None, :] / parts["scale"]
            ).reshape(hidden.shape)

        assert bool((alpha > 0).any()) and bool((alpha == 0).any())
        torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-5)

    def test_suppress_gamma_above_one_reverses_firing_tokens(self) -> None:
        r'''gamma = 2 turns a firing activation alpha into -alpha.'''
        parts = _make_substitution_parts()
        mask = np.ones(5, dtype=bool)
        forcing = fmod.RegionalFeatureForcing(
            parts["network"], parts["sae"], parts["mean"], parts["scale"],
            [2], 0.0, mask, mode="suppress", layer_index=0, gamma=2.0,
        )
        hidden = parts["hidden"]

        with torch.no_grad():
            _, _, acts, _ = forcing._encode(hidden)
            alpha = acts[:, 2]
            output = forcing.modify(hidden)
            atom = parts["sae"].w_dec[2]
            expected = hidden + (
                (-2.0 * alpha)[:, None] * atom[None, :] / parts["scale"]
            ).reshape(hidden.shape)

        assert bool((alpha > 0).any())
        torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-5)

    def test_suppress_with_gamma_one_removes_region_activity(
            self,
    ) -> None:
        r'''gamma = 1 sets the region's activations to 0.'''
        parts = _make_substitution_parts()
        mask = np.ones(5, dtype=bool)
        forcing = fmod.RegionalFeatureForcing(
            parts["network"], parts["sae"], parts["mean"], parts["scale"],
            [0, 1, 2, 3, 4, 5], 0.0, mask, mode="suppress", layer_index=0,
            gamma=1.0,
        )

        with torch.no_grad():
            output = forcing.modify(parts["hidden"])
            _, _, acts, _ = forcing._encode(parts["hidden"])
            _, _, after, _ = forcing._encode(output)

        assert float(acts.abs().sum()) > 0.0
        assert not torch.equal(output, parts["hidden"])
        assert after.shape == acts.shape

    def test_regional_forcing_zeroes_opposite_features(self) -> None:
        r'''Zeroed features lose their region activation in one call.'''
        parts = _make_substitution_parts()
        mask = np.array([True, False, True, False, False])
        forcing = fmod.RegionalFeatureForcing(
            parts["network"], parts["sae"], parts["mean"], parts["scale"],
            [2], 0.05, mask, mode="hybrid", layer_index=0, gamma=0.3,
            zero_indices=[4],
        )
        hidden = parts["hidden"]
        region = torch.as_tensor(mask)

        with torch.no_grad():
            _, _, acts, _ = forcing._encode(hidden)
            alpha, beta = acts[:, 2], acts[:, 4]
            output = forcing.modify(hidden)
            target = torch.where(alpha > 0, alpha * 1.3,
                                 torch.full_like(alpha, 0.05))
            forced = torch.where(region, target - alpha,
                                 torch.zeros_like(alpha))
            zeroed = torch.where(region, -beta, torch.zeros_like(beta))
            atoms = parts["sae"].w_dec
            expected = hidden + (
                (forced[:, None] * atoms[2] + zeroed[:, None] * atoms[4])
                / parts["scale"]
            ).reshape(hidden.shape)

        torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(output[0, [1, 3, 4]],
                                   hidden[0, [1, 3, 4]])
        summary = forcing.forcing_summary()
        assert summary["n_zeroed_token_steps"] == 2
        assert summary["mean_zeroed_activation"] == pytest.approx(
            float(beta[[0, 2]].mean()), abs=1e-6,
        )
        assert forcing.zero_indices == [4]

    def test_regional_forcing_without_zeroing_keeps_summary(self) -> None:
        r'''Without zeroed features the summary lists no zero counts.'''
        parts = _make_substitution_parts()
        forcing = fmod.RegionalFeatureForcing(
            parts["network"], parts["sae"], parts["mean"], parts["scale"],
            [2], 0.05, np.ones(5, dtype=bool), layer_index=0,
        )

        with torch.no_grad():
            forcing.modify(parts["hidden"])

        assert "n_zeroed_token_steps" not in forcing.forcing_summary()
        assert forcing.zero_indices == []

    def test_opposite_candidates_take_other_preference(self) -> None:
        r'''The other preference's top N are zeroed; 0 takes none.'''
        candidates = _make_candidates()

        from_non_blocking = fmod.opposite_candidates(
            candidates, 1, "blocking",
        )
        from_blocking = fmod.opposite_candidates(
            candidates, 2, "non_blocking",
        )

        assert from_non_blocking == [1852]
        assert from_blocking == [5877, 5302]
        assert fmod.opposite_candidates(None, 0) == []

    def test_parser_zeroes_nothing_by_default(self) -> None:
        r'''--zero-opposite-top is 0 unless given.'''
        default = fmod.build_parser().parse_args([])
        swap = fmod.build_parser().parse_args(["--zero-opposite-top", "5"])

        assert default.zero_opposite_top == 0
        assert swap.zero_opposite_top == 5

    def test_blocking_inits(self) -> None:
        r'''First days of events, or every blocking day.'''
        days = pd.DataFrame({
            "time": pd.date_range("2020-01-01", periods=7).strftime(
                "%Y-%m-%d",
            ),
            "group": ["non_blocking", "blocking", "blocking", "excluded",
                      "blocking", "blocking", "non_blocking"],
            "blocking_event_id": [0, 1, 1, 0, 2, 2, 0],
        })

        starts = fmod.blocking_inits(days)
        every = fmod.blocking_inits(days, every_day=True)

        assert [f"{day:%d}" for day in starts] == ["02", "05"]
        assert [f"{day:%d}" for day in every] == ["02", "03", "05", "06"]

    @pytest.mark.parametrize(
        "require, min_days, kept",
        [("none", 1, [True, True, True]),
         ("analysis", 1, [True, True, False]),
         ("original", 2, [True, False, False]),
         ("both", 1, [True, False, False])],
    )
    def test_filter_blocked(
            self,
            require: str,
            min_days: int,
            kept: list,
    ) -> None:
        r'''Initial times need enough blocking days where required.'''
        counts = pd.DataFrame({
            "init_date": pd.date_range("2020-01-01", periods=3),
            "analysis_blocking_days": [4, 1, 0],
            "original_blocking_days": [3, 0, 1],
        })

        selection = fmod.filter_blocked(counts, require, min_days)

        assert selection["kept"].tolist() == kept

    def test_multi_feature_changes_add_up(self) -> None:
        r'''Scaling features together sums their single changes.'''
        parts = _make_substitution_parts()
        common = (parts["network"], parts["sae"], parts["mean"],
                  parts["scale"])
        hidden = parts["hidden"]

        together = fmod.MultiFeatureSubstitution(
            *common, list(range(6)), gamma=0.3, layer_index=0,
        ).modify(hidden)
        separate = sum(
            SAESubstitution(
                *common, layer_index=0, mode="modify", feature_index=f,
                gamma=0.3,
            ).modify(hidden) - hidden
            for f in range(6)
        )

        torch.testing.assert_close(together - hidden, separate,
                                   atol=1e-6, rtol=1e-5)
        assert not torch.equal(together, hidden)

    def test_multi_feature_single_matches_base(self) -> None:
        r'''One feature reproduces the single-feature modification.'''
        parts = _make_substitution_parts()
        common = (parts["network"], parts["sae"], parts["mean"],
                  parts["scale"])
        hidden = parts["hidden"]

        multi = fmod.MultiFeatureSubstitution(
            *common, [2], gamma=0.5, layer_index=0,
        ).modify(hidden)
        base = SAESubstitution(
            *common, layer_index=0, mode="modify", feature_index=2,
            gamma=0.5,
        ).modify(hidden)

        torch.testing.assert_close(multi, base, atol=1e-7, rtol=1e-6)

    def test_multi_feature_gamma_zero_is_identity(self) -> None:
        r'''gamma = 0 returns the block output bit for bit.'''
        parts = _make_substitution_parts()
        substitution = fmod.MultiFeatureSubstitution(
            parts["network"], parts["sae"], parts["mean"], parts["scale"],
            [0, 3, 5], gamma=0.0, layer_index=0, steps_per_forecast=1,
        )

        output = substitution.modify(parts["hidden"])

        assert torch.equal(output, parts["hidden"])
        assert substitution.feature_indices == [0, 3, 5]

    def test_intervention_groups_singles_and_tops(self) -> None:
        r'''Single features and top-N sets are named and ordered.'''
        groups = fmod.intervention_groups(
            _make_candidates(), [2], combine_top=[3],
        )
        only_top = fmod.intervention_groups(
            _make_candidates(), [], combine_top=[2],
        )
        explicit = fmod.intervention_groups(None, [1], features=[7, 9])

        assert groups == [("feature_5302", [5302]),
                          ("top3", [5877, 5302, 5014])]
        assert only_top == [("top2", [5877, 5302])]
        assert explicit == [("feature_7", [7]), ("feature_9", [9])]

    @pytest.mark.parametrize(
        "require, kept",
        [("none", [True, True, True, True]),
         ("analysis", [True, True, False, False]),
         ("original", [True, False, True, False]),
         ("both", [True, False, False, False])],
    )
    def test_filter_unblocked(self, require: str, kept: list) -> None:
        r'''Only initial times free of blocking where required stay.'''
        counts = pd.DataFrame({
            "init_date": pd.date_range("2020-01-01", periods=4),
            "analysis_blocking_days": [0, 0, 2, 1],
            "original_blocking_days": [0, 3, 0, 1],
        })

        selection = fmod.filter_unblocked(counts, require)

        assert selection["kept"].tolist() == kept

    def test_intervention_groups_non_blocking_preference(self) -> None:
        r'''Blue candidates are taken by rank and named apart.'''
        candidates = pd.DataFrame({
            "feature": [5877, 5302, 1852, 4290], "rank": [1, 2, 1, 2],
            "preference": ["blocking", "blocking", "non_blocking",
                           "non_blocking"],
        })

        groups = fmod.intervention_groups(
            candidates, [], combine_top=[2], preference="non_blocking",
        )

        assert groups == [("top2-nonblocking-pref", [1852, 4290])]

    @pytest.mark.parametrize(
        "preference, init_group, resolved",
        [("auto", "non_blocking", "blocking"),
         ("auto", "blocking", "non_blocking"),
         ("blocking", "blocking", "blocking")],
    )
    def test_resolve_preference(
            self,
            preference: str,
            init_group: str,
            resolved: str,
    ) -> None:
        r'''auto amplifies what the other group of days prefers.'''
        args = fmod.build_parser().parse_args([
            "--candidate-preference", preference,
            "--init-group", init_group,
        ])

        assert fmod.resolve_preference(args) == resolved

    def test_gamma_label(self) -> None:
        r'''Gamma labels drop trailing zeros.'''
        assert fmod.gamma_label(0.050) == "gamma=0.05"

    def test_panel_titles_name_forced_values_gamma(self) -> None:
        r'''Hybrid runs at one gamma are titled by their forced value.'''
        args = fmod.build_parser().parse_args(
            ["--force-values", "0.1", "0.2", "--gammas", "1"],
        )

        titles = fmod.panel_titles(fmod.intervention_settings(args), args)

        assert titles == {
            "gamma=1,force=0.1": "gamma=0.1",
            "gamma=1,force=0.2": "gamma=0.2",
        }

    def test_panel_titles_name_suppress_runs_by_gamma(self) -> None:
        r'''Suppress runs (times 1 - gamma) are titled by their gamma.'''
        args = fmod.build_parser().parse_args(
            ["--force-mode", "suppress", "--gammas", "1", "2", "3"],
        )

        titles = fmod.panel_titles(fmod.intervention_settings(args), args)

        assert list(titles.values()) == ["gamma=1", "gamma=2", "gamma=3"]

    @pytest.mark.parametrize(
        "extra",
        [["--gammas", "0.3", "1"], ["--intervention", "scale"],
         ["--force-mode", "set"]],
    )
    def test_panel_titles_keep_other_source_names(
            self,
            extra: list[str],
    ) -> None:
        r'''Several gammas, scaling or other modes keep source names.'''
        args = fmod.build_parser().parse_args(extra)
        settings = fmod.intervention_settings(args)

        titles = fmod.panel_titles(settings, args)

        assert titles == {label: label for label, _, _ in settings}

    def test_refine_for_display_keeps_grid_values(self) -> None:
        r'''The refined field passes through the grid, linear between.'''
        field = xr.DataArray(
            np.array([[0.0, 2.0, 4.0], [6.0, 8.0, 10.0]]),
            dims=("latitude", "longitude"),
            coords={"latitude": [5.0, 0.0], "longitude": [0.0, 1.0, 2.0]},
        )

        lon, lat, values = fmod.refine_for_display(field, 4)

        assert values.shape == (5, 9)
        np.testing.assert_allclose(lon[::4], [0.0, 1.0, 2.0])
        np.testing.assert_allclose(lat[[0, -1]], [0.0, 5.0])
        np.testing.assert_allclose(values[0, ::4], [6.0, 8.0, 10.0])
        np.testing.assert_allclose(values[-1, ::4], [0.0, 2.0, 4.0])
        # Midway in latitude between 7 (lat 0) and 1 (lat 5), lon 0.5.
        assert values[2, 2] == pytest.approx(4.0)

    def test_plot_difference_maps_draws_filled_contours(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The difference maps are contoured, not drawn cell by cell.'''
        coords = {
            "init": pd.to_datetime(["2020-01-01", "2020-01-09"]),
            "lead": [0, 1],
            "latitude": np.linspace(-87.1875, 87.1875, 32),
            "longitude": np.arange(64) * 5.625,
        }
        rng = np.random.default_rng(19921225)
        anomaly, difference = (
            xr.DataArray(rng.normal(scale=50.0, size=(2, 2, 32, 64)),
                         dims=tuple(coords), coords=coords)
            for _ in range(2)
        )

        figure = fmod.plot_difference_maps(
            anomaly, {"gamma=0.1": difference}, [1], "t",
            tmp_path / "maps.png", (0.0, 60.0, 35.0, 85.0), dpi=30,
        )
        plt.close(figure)

        assert (tmp_path / "maps.png").is_file()
        # The two map panels come first, the colour bars after them.
        assert not any(isinstance(artist, QuadMesh)
                       for axis in figure.axes[:2]
                       for artist in axis.get_children())


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestFeatureModificationErrors:
    r'''Invalid settings are refused.'''

    def test_select_features_raises_on_missing_rank(self) -> None:
        r'''A rank without candidate is refused.'''
        candidates = pd.DataFrame({
            "feature": [5877], "rank": [1], "preference": ["blocking"],
        })

        with pytest.raises(ValueError, match="ranks"):
            fmod.select_features(candidates, [3])

    def test_multi_feature_rejects_bad_features(self) -> None:
        r'''Features must be distinct and inside the dictionary.'''
        parts = _make_substitution_parts()
        common = (parts["network"], parts["sae"], parts["mean"],
                  parts["scale"])

        with pytest.raises(ValueError, match="distinct"):
            fmod.MultiFeatureSubstitution(*common, [1, 1], layer_index=0)
        with pytest.raises(ValueError, match="feature_index"):
            fmod.MultiFeatureSubstitution(*common, [1, 6], layer_index=0)

    def test_regional_forcing_rejects_bad_inputs(self) -> None:
        r'''Values, modes, masks and token axes are checked.'''
        parts = _make_substitution_parts()
        common = (parts["network"], parts["sae"], parts["mean"],
                  parts["scale"], [2])
        mask = np.array([True, False, True, False, False])

        with pytest.raises(ValueError, match="value"):
            fmod.RegionalFeatureForcing(*common, -0.1, mask, layer_index=0)
        with pytest.raises(ValueError, match="mode"):
            fmod.RegionalFeatureForcing(*common, 0.1, mask, mode="scale",
                                        layer_index=0)
        with pytest.raises(ValueError, match="token_mask"):
            fmod.RegionalFeatureForcing(*common, 0.1, np.zeros(5, bool),
                                        layer_index=0)
        with pytest.raises(ValueError, match="gamma"):
            fmod.RegionalFeatureForcing(*common, 0.1, mask, layer_index=0,
                                        gamma=float("nan"))
        forcing = fmod.RegionalFeatureForcing(
            *common, 0.1, np.ones(4, bool), layer_index=0,
        )
        with pytest.raises(ValueError, match="token axis"):
            forcing.modify(parts["hidden"])

    def test_regional_forcing_rejects_bad_zeroed_features(self) -> None:
        r'''Zeroed features are distinct, not forced, in the dictionary.'''
        parts = _make_substitution_parts()
        common = (parts["network"], parts["sae"], parts["mean"],
                  parts["scale"], [2], 0.1,
                  np.array([True, False, True, False, False]))

        with pytest.raises(ValueError, match="Zeroed"):
            fmod.RegionalFeatureForcing(*common, layer_index=0,
                                        zero_indices=[2])
        with pytest.raises(ValueError, match="Zeroed"):
            fmod.RegionalFeatureForcing(*common, layer_index=0,
                                        zero_indices=[4, 4])
        with pytest.raises(ValueError, match="feature_index"):
            fmod.RegionalFeatureForcing(*common, layer_index=0,
                                        zero_indices=[6])

    def test_modified_forecast_zeroing_needs_forcing(self) -> None:
        r'''Zeroed features without a forced value are refused.'''
        args = fmod.build_parser().parse_args([])

        with pytest.raises(ValueError, match="force intervention"):
            fmod.modified_forecast(
                None, None, "truth", pd.Timestamp("2020-01-01"), args,
                "gpm", dictionary=(None, None, 1.0), features=[1],
                zero_features=[2],
            )

    def test_intervention_groups_raises(self) -> None:
        r'''Missing top ranks and empty selections are refused.'''
        with pytest.raises(ValueError, match="ranks"):
            fmod.intervention_groups(_make_candidates(), [],
                                     combine_top=[5])
        with pytest.raises(ValueError, match="No feature"):
            fmod.intervention_groups(_make_candidates(), [])

    def test_filter_unblocked_raises_on_unknown_source(self) -> None:
        r'''Only the known source choices are accepted.'''
        with pytest.raises(ValueError, match="require"):
            fmod.filter_unblocked(pd.DataFrame(), "forecast")

    def test_replot_blocking_matrix_requires_files(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A directory without the sweep files is refused.'''
        with pytest.raises(FileNotFoundError, match="lead_diagnostics"):
            fmod.replot_blocking_matrix(tmp_path)

    def test_refine_for_display_rejects_zero_factor(self) -> None:
        r'''At least one point per grid interval is needed.'''
        field = xr.DataArray(np.zeros((2, 2)),
                             dims=("latitude", "longitude"),
                             coords={"latitude": [0.0, 1.0],
                                     "longitude": [0.0, 1.0]})

        with pytest.raises(ValueError, match="factor"):
            fmod.refine_for_display(field, 0)

    def test_summarise_transitions_needs_reference(self) -> None:
        r'''The reference source must be present.'''
        with pytest.raises(KeyError, match="Reference"):
            fmod.summarise_transitions(_make_table(), "unhooked")

    def test_non_blocking_run_starts_raises(self) -> None:
        r'''Runs need at least one day.'''
        with pytest.raises(ValueError, match="min_run_days"):
            fmod.non_blocking_run_starts(
                pd.DataFrame({"time": [], "group": []}), 0,
            )

    @pytest.mark.parametrize(
        "changes, match",
        [
            ({"gammas": [0.01, 0.01]}, "repeat"),
            ({"gammas": [float("inf")]}, "finite"),
            ({"step_hours": 5}, "step-hours"),
            ({"min_event_days": 0}, "min-event-days"),
            ({"max_inits": 0}, "max-inits"),
            ({"combine_top": [0]}, "combine-top"),
            ({"min_blocking_days": 0}, "min-blocking-days"),
            ({"force_values": [-0.01]}, "force-values"),
            ({"force_values": [0.01, 0.01]}, "force-values"),
            ({"force_region": [60.0, 0.0, 35.0, 85.0]}, "force-region"),
            ({"zero_opposite_top": -1}, "zero-opposite-top"),
            ({"zero_opposite_top": 5, "intervention": "scale"},
             "intervention force"),
        ],
    )
    def test_validate_args(self, changes: dict, match: str) -> None:
        r'''Gammas, steps and counts are checked.'''
        args = fmod.build_parser().parse_args([])
        for name, value in changes.items():
            setattr(args, name, value)

        with pytest.raises(ValueError, match=match):
            fmod._validate_args(args)

    def test_parser_defaults(self) -> None:
        r'''Defaults: gammas 0.1-0.5, 7 lead days, rank 1, no top-N.'''
        args = fmod.build_parser().parse_args([])
        tops = fmod.build_parser().parse_args(
            ["--candidate-ranks", "--combine-top", "5", "10"],
        )

        assert isinstance(args, argparse.Namespace)
        assert args.gammas == [1.0]
        assert args.intervention == "force"
        assert args.force_values == [0.05, 0.1, 0.15]
        assert args.force_region == [0.0, 60.0, 35.0, 85.0]
        assert args.force_mode == "hybrid"
        assert args.require_no_blocking == "none"
        assert args.require_blocking == "none"
        assert args.init_group == "non_blocking"
        assert args.blocking_inits == "event-start"
        assert args.candidate_preference == "auto"
        assert args.max_lead_days == 7
        assert args.candidate_ranks == [1]
        assert args.combine_top == []
        assert args.min_event_days == 3
        assert tops.candidate_ranks == []
        assert tops.combine_top == [5, 10]
