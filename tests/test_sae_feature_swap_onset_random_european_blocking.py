# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/feature_swap_onset_random_european_blocking.py.

Covers the feature strengths, the random groups matched to the
selected features, the sources of the sweep, the comparison with the
random groups, the run tag, the argument checks, and a sweep with
synthetic forecasts redrawn from its files.
'''

# System modules
import json
import pathlib
from typing import Optional

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import (
    feature_swap_onset_random_european_blocking as control,
)


LATITUDE = np.linspace(-87.1875, 87.1875, 32)
LONGITUDE = np.arange(64) * 5.625
# Daily-mean Z500 above this is a blocking day for the fake diagnostics.
BLOCKED_ABOVE = 5500.0
QUIET_VALUES = [5400.0] * 4
# Blocking from lead 1, as the selected swap of the synthetic sweep.
ONSET_VALUES = [5400.0, 5600.0, 5600.0, 5600.0]


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_daily(
        init: pd.Timestamp,
        values: list[float],
) -> xr.DataArray:
    r'''Daily Z500, uniform on the model grid, one value per lead day.'''
    data = np.broadcast_to(
        np.asarray(values, dtype=np.float32)[:, None, None],
        (len(values), LATITUDE.size, LONGITUDE.size),
    ).copy()
    return xr.DataArray(
        data, dims=("time", "latitude", "longitude"),
        coords={"time": pd.date_range(init, periods=len(values)),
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


def _make_strength() -> np.ndarray:
    r'''Strengths: 0 and 10 selected, 1-3 and 11-13 within 10 %.'''
    strength = np.full(20, 50.0)
    strength[[0, 1, 2, 3, 4]] = [1.0, 1.04, 0.97, 1.08, 0.5]
    strength[[10, 11, 12, 13, 14]] = [2.0, 2.1, 1.9, 2.15, 3.0]
    return strength


def _make_summary(changes: list[float]) -> pd.DataFrame:
    r'''Summary of the selected swap (first change) and random groups.'''
    groups = ["selected"] + [f"random{index:02d}"
                             for index in range(1, len(changes))]
    return pd.DataFrame({
        "source": [f"{group},gamma=1" for group in groups],
        "group": groups, "gamma": 1.0,
        "blocking_days_change": changes,
    })


def _create_metrics(
        path: pathlib.Path,
        complete: Optional[list[bool]] = None,
) -> pathlib.Path:
    r'''sae_daily_metrics.npz of three days and two features.'''
    arrays = {"intensity": np.array([[1.0, 0.0], [9.0, 9.0], [3.0, 2.0]],
                                    dtype=np.float32)}
    if complete is not None:
        arrays["complete"] = np.asarray(complete)
    np.savez(path, **arrays)
    return path


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestRandomControlFunctional:
    r'''A sweep with synthetic forecasts, and its redrawing.'''

    def test_run_controls_ranks_selected_against_random(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Only the selected swap blocks: it ranks first of all groups.'''
        monkeypatch.setattr(control.blocking, "compute_daily_diagnostics",
                            _fake_diagnostics)
        args = control.build_parser().parse_args([
            "--gammas", "1", "--max-lead-days", "3", "--dpi", "30",
        ])
        inits = list(pd.to_datetime(["2020-02-01", "2020-03-01"]))
        baseline = {
            init: {"analysis": _make_daily(init, QUIET_VALUES),
                   "original": _make_daily(init, QUIET_VALUES)}
            for init in inits
        }
        groups = {"selected": ([1], [2]), "random01": ([3], [4]),
                  "random02": ([5], [6])}
        calls = []

        def forecast(
                init: pd.Timestamp,
                amplify: list[int],
                zero: list[int],
                gamma: float,
        ) -> tuple[xr.DataArray, dict]:
            r'''The selected features block from lead 1, others never.'''
            calls.append((amplify, zero))
            values = ONSET_VALUES if amplify == [1] else QUIET_VALUES
            return _make_daily(init, values), {"n_forced_token_steps": 1}

        comparison = control.run_controls(
            args, groups, inits, baseline, forecast, None,
            np.ones(512, dtype=bool), tmp_path,
        ).set_index("metric")

        assert len(calls) == 6
        assert comparison.loc["blocking_days_change", "selected"] == 6.0
        assert comparison.loc["blocking_days_change", "p_value"] == (
            pytest.approx(1.0 / 3.0)
        )
        assert comparison.loc["n_lost_events", "expected"] == "lower"
        summary = pd.read_csv(tmp_path / "source_summary.csv")
        assert summary.set_index("source").loc[
            "random01,gamma=1", "blocking_days_change"] == 0
        for name in ("lead_diagnostics.csv", "persistence.csv",
                     "random_comparison.csv", "modified_tokens.csv",
                     "daily_z500.nc", control.RANDOM_MATRIX_FILE,
                     "random_control_leads.png",
                     "random_control_summary.png"):
            assert (tmp_path / name).is_file()
        # The selected swap's matrix is the onset swap's own.
        assert not (tmp_path / "blocking_matrix.png").exists()
        parameters = json.loads(
            (tmp_path / "run_parameters.json").read_text(),
        )
        assert parameters["groups"]["random02"] == {"amplified": [5],
                                                    "zeroed": [6]}

        for name in ("random_control_leads.png",
                     "random_control_summary.png"):
            (tmp_path / name).unlink()
        control.main(["--replot-dir", str(tmp_path), "--dpi", "30"])

        assert (tmp_path / "random_control_leads.png").is_file()
        assert (tmp_path / "random_control_summary.png").is_file()


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestRandomControlUnittest:
    r'''Strengths, random groups, settings, comparison and names.'''

    def test_draw_random_sets_match_strength(self) -> None:
        r'''Random features lie within 10 % of their target, unique.'''
        table = control.draw_random_sets(
            _make_strength(), {"amplified": [0], "zeroed": [10]},
            n_random=3,
        )

        roles = table.groupby("role")["feature"].apply(set).to_dict()
        assert roles == {"amplified": {1, 2, 3}, "zeroed": {11, 12, 13}}
        assert table["group"].unique().tolist() == [
            "random01", "random02", "random03",
        ]
        assert table["ratio"].between(0.9, 1.1).all()
        assert table["n_eligible"].tolist() == [3] * 6

    def test_draw_random_sets_skip_excluded_and_repeat(self) -> None:
        r'''Excluded features are never drawn; a seed repeats the draw.'''
        targets = {"amplified": [0], "zeroed": [10]}

        first = control.draw_random_sets(_make_strength(), targets, {1},
                                         n_random=2, seed=7)
        second = control.draw_random_sets(_make_strength(), targets, {1},
                                          n_random=2, seed=7)

        amplified = first.loc[first["role"] == "amplified", "feature"]
        assert set(amplified) == {2, 3}
        pd.testing.assert_frame_equal(first, second)

    def test_group_features_put_selected_first(self) -> None:
        r'''Selected, then the random groups with their two roles.'''
        sets = control.draw_random_sets(
            _make_strength(), {"amplified": [0], "zeroed": [10]},
            n_random=2,
        )

        groups = control.group_features(
            sets, {"amplify": ("red", [0]), "zero": ("blue", [10])},
        )

        assert list(groups) == ["selected", "random01", "random02"]
        assert groups["selected"] == ([0], [10])
        assert all(len(amplified) == 1 and len(zeroed) == 1
                   for amplified, zeroed in groups.values())

    def test_control_settings_cover_every_group_and_gamma(self) -> None:
        r'''One source per group and gamma, gamma by gamma.'''
        settings = control.control_settings([0.01, 0.05],
                                            ["selected", "random01"])

        assert settings == [
            ("selected,gamma=0.01", "selected", 0.01),
            ("random01,gamma=0.01", "random01", 0.01),
            ("selected,gamma=0.05", "selected", 0.05),
            ("random01,gamma=0.05", "random01", 0.05),
        ]

    @pytest.mark.parametrize(
        "init_group, extreme, p_value",
        [("non_blocking", 1, 0.5), ("blocking", 2, 0.75)],
    )
    def test_compare_with_random_follows_the_aim(
            self,
            init_group: str,
            extreme: int,
            p_value: float,
    ) -> None:
        r'''The extreme side follows the aim of the starting group.'''
        comparison = control.compare_with_random(
            _make_summary([6.0, 1.0, -2.0, 7.0]), init_group,
        ).iloc[0]

        assert comparison["n_as_extreme"] == extreme
        assert comparison["p_value"] == pytest.approx(p_value)
        assert comparison["random_max"] == 7.0

    def test_feature_strength_uses_complete_days(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Incomplete days are left out of the mean activation.'''
        complete = control.feature_strength(_create_metrics(
            tmp_path / "flags.npz", [True, False, True],
        ))
        every = control.feature_strength(_create_metrics(
            tmp_path / "plain.npz",
        ))

        np.testing.assert_allclose(complete, [2.0, 1.0])
        np.testing.assert_allclose(every, [13.0 / 3.0, 11.0 / 3.0],
                                   rtol=1e-6)

    def test_metrics_path_from_option_or_analysis(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''--sae-metrics wins; otherwise the analysis run names it.'''
        (tmp_path / "analysis_summary.json").write_text(json.dumps(
            {"arguments": {"sae_metrics": "metrics/sae.npz"}},
        ))
        args = control.build_parser().parse_args([
            "--analysis-dir", str(tmp_path),
        ])
        given = control.build_parser().parse_args([
            "--analysis-dir", str(tmp_path), "--sae-metrics", "other.npz",
        ])

        assert control._metrics_path(args) == pathlib.Path("metrics/sae.npz")
        assert control._metrics_path(given) == pathlib.Path("other.npz")

    def test_run_tag_and_parser_defaults(self) -> None:
        r'''The tag extends the onset swap's; ten groups within 15 %.'''
        args = control.build_parser().parse_args([
            "--lifecycle-dir", "run", "--n-random", "20",
            "--tolerance", "0.05",
        ])
        roles = {"amplify": ("red", [1]), "zero": ("blue", [2])}

        tag = control._run_tag(args, roles)

        assert tag == ("lead1_from-non-blocking_amplify-red1_zero-blue1_"
                       "region_lifecycle_random20_tol5")
        defaults = control.build_parser().parse_args([])
        assert (defaults.n_random, defaults.tolerance) == (10, 0.15)
        assert defaults.output_dir == control.OUTPUT_DIR
        # --n-random is the control's own option, not the onset swap's
        # count of gamma draws.
        options = [option for action in control.build_parser()._actions
                   for option in action.option_strings]
        assert options.count("--n-random") == 1

    def test_random_matrix_titles_and_columns(self) -> None:
        r'''Panels read Random <k>, γ; one row per group while drawn.'''
        before = control.fmod.MATRIX_COLUMNS

        with control._matrix_columns(3):
            inside = control.fmod.MATRIX_COLUMNS

        assert control._random_title("random03", 0.04) == (
            "Random 3, γ = 0.04")
        assert control._random_title("other", 1.0) == "other, γ = 1"
        assert inside == 3
        assert control.fmod.MATRIX_COLUMNS == before

    def test_silent_features_follow_the_onset_swap(self) -> None:
        r'''Silent features go to gamma by default; --silent zero is tagged.'''
        args = control.build_parser().parse_args(["--gammas", "0.04"])
        firing = control.build_parser().parse_args(["--silent", "zero"])
        roles = {"amplify": ("blue", [1]), "zero": ("red", [2])}

        value = control.fswap.silent_activation(
            args.gammas[0], args.silent, args.silent_value)

        assert value == pytest.approx(0.04)
        assert control._run_tag(firing, roles).endswith(
            "_firingonly_random10_tol15")


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestRandomControlErrors:
    r'''Invalid settings and inputs are refused.'''

    @pytest.mark.parametrize(
        "options, match",
        [
            (["--variants", "swap", "zero"], "swap only"),
            (["--n-random", "0"], "n-random"),
            (["--tolerance", "1.5"], "tolerance"),
            (["--gammas", "-0.1"], "gammas"),
            (["--random-gammas", "0.01", "0.1"], "random-gammas"),
        ],
    )
    def test_validate_args(self, options: list[str], match: str) -> None:
        r'''Swap only, a group, tolerance below 1, gammas >= 0, no draws.'''
        args = control.build_parser().parse_args(options)

        with pytest.raises(ValueError, match=match):
            control._validate_args(args)

    def test_draw_random_sets_needs_enough_matches(self) -> None:
        r'''More groups than matching features raise ValueError.'''
        with pytest.raises(ValueError, match="within 15%"):
            control.draw_random_sets(
                _make_strength(), {"amplified": [0], "zeroed": [10]},
                n_random=4,
            )

    def test_draw_random_sets_need_an_active_target(self) -> None:
        r'''A target that never fires has no strength to match.'''
        strength = _make_strength()
        strength[0] = 0.0

        with pytest.raises(ValueError, match="never fires"):
            control.draw_random_sets(strength, {"amplified": [0]})

    def test_feature_strength_needs_intensity(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A metrics file without intensity raises ValueError.'''
        path = tmp_path / "metrics.npz"
        np.savez(path, active=np.ones((2, 2)))

        with pytest.raises(ValueError, match="intensity"):
            control.feature_strength(path)

    def test_metrics_path_needs_a_source(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Without --sae-metrics the analysis summary must exist.'''
        args = control.build_parser().parse_args([
            "--analysis-dir", str(tmp_path),
        ])

        with pytest.raises(FileNotFoundError, match="sae-metrics"):
            control._metrics_path(args)

    def test_replot_needs_run_files(self, tmp_path: pathlib.Path) -> None:
        r'''A directory without run files cannot be redrawn.'''
        with pytest.raises(FileNotFoundError, match="run_parameters"):
            control.replot_run(tmp_path)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestRandomControlEdgeCases:
    r'''Missing values and empty inputs.'''

    def test_compare_with_random_skips_missing_values(self) -> None:
        r'''NaN random values are left out; none left gives NaN p.'''
        partial = control.compare_with_random(
            _make_summary([6.0, np.nan, 7.0]),
        ).iloc[0]
        empty = control.compare_with_random(
            _make_summary([6.0, np.nan]),
        ).iloc[0]

        assert partial["n_random"] == 1
        assert partial["p_value"] == pytest.approx(1.0)
        assert empty["n_random"] == 0
        assert np.isnan(empty["p_value"])
        assert np.isnan(empty["random_mean"])

    def test_feature_strength_needs_a_complete_day(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A file whose days are all incomplete raises ValueError.'''
        path = _create_metrics(tmp_path / "none.npz", [False] * 3)

        with pytest.raises(ValueError, match="complete"):
            control.feature_strength(path)
