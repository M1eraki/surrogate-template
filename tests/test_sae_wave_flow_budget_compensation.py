# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/wave_flow/analyze_budget_compensation.py.

Covers the band split of a case series, the correlation and slope of a
term pair, the controls and steered differences of the box-mean
series, the per-case and pooled table and the whole script, on
synthetic ``compute_lwa`` output whose term I reaches the tendency of
<A> only in a known share, so the slope of IV on I is known exactly.
'''

# System modules
import argparse
import json
from pathlib import Path

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae.wave_flow import analyze_budget_compensation as comp
from evaluation.sae.wave_flow import analyze_lwa_budget as lwa_budget
from evaluation.sae.wave_flow import common


SEED = 19921225
LATITUDE = np.array([30.0, 45.0, 60.0, 75.0])
LONGITUDE = np.arange(8) * 45.0
STEERED = {"swap,gamma=0.01": 0.01, "swap,gamma=0.1": 0.1}
SOURCES = [common.ANALYSIS, common.ORIGINAL, *STEERED]
INITS = [pd.Timestamp("2020-08-18"), pd.Timestamp("2021-05-29")]
BOX = (0.0, 90.0, 40.0, 70.0)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_lwa(reach: float, n_days: int = 3) -> xr.Dataset:
    r'''compute_lwa output whose term I varies at random in time.

    A share ``reach`` of every interval mean of I enters the tendency
    of <A>; the rest returns, with the opposite sign, in the residual
    IV.  II and III are constant; fields are uniform in space.
    '''
    rng = np.random.default_rng(SEED)
    n_times = 4 * n_days + 1
    n_sources = len(SOURCES)
    shape = (len(INITS), n_sources, n_times, LATITUDE.size,
             LONGITUDE.size)
    hours = np.arange(n_times) * common.STEP_HOURS
    term = rng.normal(size=(len(INITS), n_sources, n_times))
    mid = 0.5 * (term[..., :-1] + term[..., 1:])
    steps = reach * mid * common.STEP_HOURS / 24.0
    lwa = 10.0 + np.concatenate(
        [np.zeros((len(INITS), n_sources, 1)), np.cumsum(steps, axis=-1)],
        axis=-1,
    )

    def _spread(values: np.ndarray) -> np.ndarray:
        return np.broadcast_to(values[..., None, None], shape).copy()

    data = {
        "lwa": _spread(lwa),
        "zonal_flux_convergence": _spread(term),
        "eddy_momentum_term": np.full(shape, 0.25),
        "heat_flux_term": np.full(shape, 0.125),
    }
    dims = ("init", "source", "time", "latitude", "longitude")
    return xr.Dataset(
        {name: (dims, values) for name, values in data.items()},
        coords={"init": INITS, "source": SOURCES,
                "time": pd.to_timedelta(hours, unit="h"),
                "lead_hours": ("time", hours),
                "latitude": LATITUDE, "longitude": LONGITUDE},
    )


def _make_table(reach: float) -> pd.DataFrame:
    r'''Compensation table of the synthetic run with ``reach``.'''
    series = comp.pair_series(lwa_budget.interval_budget(_make_lwa(reach)),
                              STEERED, BOX)
    return comp.compensation_table(series)


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestBudgetCompensationFunctional:
    r'''End-to-end tests on synthetic budgets with a known answer.'''

    @pytest.mark.parametrize("reach", [0.0, 0.5])
    def test_slope_is_share_of_i_returned_by_residual(
            self,
            reach: float,
    ) -> None:
        r'''IV on I has slope -(1 - reach) and r = -1 in every row.'''
        table = _make_table(reach)

        rows = table[table["terms"] == "I-IV"]

        assert len(rows) == 4 * 3 * (len(INITS) + 1)
        np.testing.assert_allclose(rows["slope"], -(1.0 - reach),
                                   atol=1e-10)
        np.testing.assert_allclose(rows["r"], -1.0, atol=1e-10)

    def test_partial_rows_match_simple_when_iii_is_constant(self) -> None:
        r'''With III constant, IV on I with III held is the plain slope.'''
        table = _make_table(0.5)

        simple = table[table["terms"] == "I-IV"].reset_index(drop=True)
        held = table[table["terms"] == "I-IV|III"].reset_index(drop=True)

        np.testing.assert_allclose(held["slope"], simple["slope"],
                                   atol=1e-10)
        assert set(table["terms"]) == {"I-IV", "III-IV", "I-III",
                                       "I-IV|III", "III-IV|I"}

    def test_full_reach_leaves_no_compensation(self) -> None:
        r'''I wholly in the tendency: IV constant and slope 0.'''
        table = _make_table(1.0)

        rows = table[table["terms"] == "I-IV"]

        np.testing.assert_allclose(rows["slope"], 0.0, atol=1e-10)
        np.testing.assert_allclose(rows["std_y"], 0.0, atol=1e-10)
        assert (rows["std_x"] > 0.1).all()

    def test_main_writes_table_series_figure_and_record(
            self,
            monkeypatch: pytest.MonkeyPatch,
            tmp_path: Path,
    ) -> None:
        r'''main writes every output under lwa_budget/compensation.'''
        context = {
            "run_dir": tmp_path / "run", "init_group": "non_blocking",
            "inits": INITS, "sources": STEERED,
            "output_dir": tmp_path / "run",
        }
        monkeypatch.setattr(common, "resolve_run", lambda args: context)
        monkeypatch.setattr(common, "load_lwa",
                            lambda context, sources: _make_lwa(0.5))

        table = comp.main(["--init-group", "non_blocking"])

        out_dir = tmp_path / "run" / common.BUDGET_SUBDIR / comp.OUTPUT_SUBDIR
        for name in (comp.TABLE_FILE, comp.SERIES_FILE, comp.FIGURE_FILE,
                     "run_parameters.json"):
            assert (out_dir / name).is_file()
        stored = pd.read_csv(out_dir / comp.TABLE_FILE)
        assert set(stored["pair"]) == {comp.ERA5_PAIR, comp.ERROR_PAIR,
                                       *STEERED}
        assert set(table["case"]) == {"2020-08-18", "2021-05-29",
                                      comp.POOLED}
        record = json.loads((out_dir / "run_parameters.json").read_text())
        assert record["box"] == list(common.ANALYSIS_BOX)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestBudgetCompensationUnittest:
    r'''Isolated tests of the band split, statistics and series.'''

    def test_band_values_split_six_hourly_daily_and_within_day(
            self,
    ) -> None:
        r'''Case anomalies, daily-mean anomalies and within-day parts.'''
        bands = comp.band_values(np.array([1.0, 3.0, 5.0, 7.0]),
                                 np.array([0, 0, 1, 1]))

        np.testing.assert_allclose(bands["6h"], [-3.0, -1.0, 1.0, 3.0])
        np.testing.assert_allclose(bands["daily"], [-2.0, 2.0])
        np.testing.assert_allclose(bands["subdaily"], [-1.0, 1.0, -1.0, 1.0])

    def test_pair_statistics_of_exact_line(self) -> None:
        r'''y = -0.5 x + 2 gives slope -0.5 and r = -1.'''
        x = np.array([1.0, 2.0, 3.0, 4.0])

        stats = comp.pair_statistics(x, -0.5 * x + 2.0)

        assert stats["n"] == 4
        assert stats["slope"] == pytest.approx(-0.5)
        assert stats["r"] == pytest.approx(-1.0)
        assert stats["std_x"] == pytest.approx(np.std(x))
        assert stats["std_y"] == pytest.approx(0.5 * np.std(x))

    def test_partial_statistics_remove_a_confounding_term(self) -> None:
        r'''IV = -I with III tied to I: III held 0, I held -1.'''
        rng = np.random.default_rng(SEED)
        first = rng.normal(size=200)
        third = 0.5 * first + 0.1 * rng.normal(size=200)
        residual = -first

        plain = comp.pair_statistics(third, residual)
        third_held = comp.partial_statistics(third, residual, first)
        first_held = comp.partial_statistics(first, residual, third)

        assert plain["slope"] < -1.5
        assert third_held["slope"] == pytest.approx(0.0, abs=1e-10)
        assert first_held["slope"] == pytest.approx(-1.0)
        assert first_held["r"] == pytest.approx(-1.0)
        assert first_held["n"] == 200

    def test_pair_series_holds_controls_and_steered_differences(
            self,
    ) -> None:
        r'''ERA5 alone, original - ERA5 and steered - original.'''
        data = lwa_budget.interval_budget(_make_lwa(0.0))
        term = data["zonal_flux_convergence"].isel(latitude=0, longitude=0)

        series = comp.pair_series(data, STEERED, BOX)

        first = series["zonal_flux_convergence"]
        np.testing.assert_allclose(
            first.sel(pair=comp.ERA5_PAIR).values,
            term.sel(source=common.ANALYSIS).values)
        np.testing.assert_allclose(
            first.sel(pair=comp.ERROR_PAIR).values,
            (term.sel(source=common.ORIGINAL)
             - term.sel(source=common.ANALYSIS)).values)
        steered = "swap,gamma=0.1"
        np.testing.assert_allclose(
            first.sel(pair=steered).values,
            (term.sel(source=steered)
             - term.sel(source=common.ORIGINAL)).values)
        gamma = series["gamma"].values
        assert np.isnan(gamma[:2]).all()
        np.testing.assert_allclose(gamma[2:], [0.01, 0.1])
        np.testing.assert_allclose(series["lead_start_hours"],
                                   data["lead_start_hours"])

    def test_pair_label_names_controls_and_gamma(self) -> None:
        r'''Tick labels of the controls and of a steered gamma.'''
        assert comp.pair_label(comp.ERA5_PAIR, np.nan) == "ERA5"
        assert comp.pair_label(comp.ERROR_PAIR, np.nan) == "Original\n− ERA5"
        assert comp.pair_label("swap,gamma=0.1", 0.1) == "γ = 0.1"

    def test_parser_defaults_to_top_ten_and_budget_box(self) -> None:
        r'''Top-10 run and the box of analyze_lwa_budget by default.'''
        args = comp.build_parser().parse_args([])

        assert isinstance(args, argparse.Namespace)
        assert args.n_top == 10
        assert tuple(args.box) == common.ANALYSIS_BOX


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestBudgetCompensationErrors:
    r'''Missing sources are named.'''

    def test_pair_series_requires_analysis_and_original(self) -> None:
        r'''A budget without ERA5 raises a KeyError naming it.'''
        data = lwa_budget.interval_budget(_make_lwa(0.0))
        data = data.sel(source=[common.ORIGINAL, *STEERED])

        with pytest.raises(KeyError, match=common.ANALYSIS):
            comp.pair_series(data, STEERED, BOX)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestBudgetCompensationEdgeCases:
    r'''Too few points, no variance and missing states.'''

    def test_pair_statistics_nan_with_too_few_points(self) -> None:
        r'''Fewer than three finite pairs give NaN r and slope.'''
        stats = comp.pair_statistics(np.array([1.0, np.nan, 2.0]),
                                     np.array([0.0, 1.0, np.nan]))

        assert stats["n"] == 1
        assert np.isnan(stats["r"]) and np.isnan(stats["slope"])

    def test_pair_statistics_without_variance(self) -> None:
        r'''Constant x: NaN slope; constant y: slope 0, NaN r.'''
        x = np.array([1.0, 2.0, 3.0])

        flat_x = comp.pair_statistics(np.ones(3), x)
        flat_y = comp.pair_statistics(x, np.ones(3))

        assert np.isnan(flat_x["slope"]) and np.isnan(flat_x["r"])
        assert flat_y["slope"] == 0.0 and np.isnan(flat_y["r"])

    def test_partial_statistics_with_missing_or_flat_held_term(
            self,
    ) -> None:
        r'''Too few triples give NaN; a constant held term changes none.'''
        x = np.array([1.0, 2.0, 4.0, 3.0])
        y = np.array([2.0, 1.0, 0.0, 5.0])

        short = comp.partial_statistics(x, y, np.array([1.0, np.nan,
                                                        np.nan, 2.0]))
        flat = comp.partial_statistics(x, y, np.ones(4))

        assert short["n"] == 2 and np.isnan(short["slope"])
        assert flat == comp.pair_statistics(x, y)

    def test_band_values_ignore_missing_states(self) -> None:
        r'''A failed interval stays NaN and leaves the others finite.'''
        bands = comp.band_values(np.array([1.0, np.nan, 5.0, 7.0]),
                                 np.array([0, 0, 1, 1]))

        assert np.isnan(bands["6h"][1]) and np.isnan(bands["subdaily"][1])
        assert np.isfinite(np.delete(bands["subdaily"], 1)).all()
        assert np.isfinite(bands["daily"]).all()
