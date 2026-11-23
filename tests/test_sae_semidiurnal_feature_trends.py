# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/semidiurnal_feature_trends.py.

Covers the per-time metrics, the daily level and alternation indices,
the seasonal maps, the regional change decomposition and the full run
on synthetic activations.
'''

# System modules
import pathlib

# External modules
import numpy as np
import pandas as pd
import pytest

# Internal modules
from evaluation.sae import semidiurnal_feature_trends as trends


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_stamps(days: int) -> np.ndarray:
    r'''6-hourly times over ``days`` days from 2020-01-01.'''
    return (
        np.datetime64("2020-01-01T00", "h")
        + np.arange(4 * days) * np.timedelta64(6, "h")
    )


def _make_series(stamps: np.ndarray, n_tokens: int = 512) -> np.ndarray:
    r'''Two features: one at 00/12 UTC, one at 06/18, stronger in JAS.'''
    rng = np.random.default_rng(seed=19921225)
    index = pd.DatetimeIndex(stamps)
    series = rng.random((len(stamps), 2, n_tokens)).astype(np.float32)
    series[rng.random(series.shape) < 0.5] = 0.0
    even = np.isin(index.hour, [0, 12])
    series[even, 1] *= 0.2
    series[~even, 0] *= 0.2
    series[np.isin(index.month, [7, 8, 9])] *= 2.0
    return series


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestSemidiurnalTrendsUnittest:
    r'''Isolated tests of the diagnostics.'''

    def test_activation_metrics_follow_the_definitions(self) -> None:
        r'''S sums, C counts firing tokens, M averages them.'''
        series = np.array([[[0.0, 2.0, 4.0, 0.0], [0.0, 0.0, 0.0, 0.0]]])

        metrics = trends.activation_metrics(series)

        np.testing.assert_allclose(metrics["S"], [[6.0, 0.0]])
        np.testing.assert_allclose(metrics["C"], [[0.5, 0.0]])
        assert metrics["M"][0, 0] == pytest.approx(3.0)
        assert np.isnan(metrics["M"][0, 1])

    def test_band_sums_add_up_to_the_global_sum(self) -> None:
        r'''NH, tropics and SH token sums split the global S exactly.'''
        token_lat = np.linspace(-80.0, 80.0, 16)
        series = _make_series(_make_stamps(2), 16)
        masks = trends.region_masks(token_lat)

        totals = {
            name: trends.activation_metrics(series, mask)["S"]
            for name, mask in masks.items()
        }

        np.testing.assert_allclose(
            totals["NH"] + totals["tropics"] + totals["SH"],
            totals["global"], rtol=1e-12,
        )

    def test_daily_indices_compute_level_and_alternation(self) -> None:
        r'''B is the 4-hour mean, H = (S00 + S12)/2 - (S06 + S18)/2.'''
        table = pd.DataFrame({
            "feature": 3,
            "date": np.repeat(pd.date_range("2020-01-01", periods=3), 4),
            "hour": [0, 6, 12, 18] * 3,
            "S": [4.0, 1.0, 2.0, 1.0] * 3,
        })

        daily = trends.daily_indices(table, 3)

        np.testing.assert_allclose(daily["B"], 2.0)
        np.testing.assert_allclose(daily["H"], 2.0)
        np.testing.assert_allclose(daily["H_smooth"], 2.0)

    def test_daily_indices_drop_incomplete_days(self) -> None:
        r'''A day missing one UTC hour gets no index.'''
        table = pd.DataFrame({
            "feature": 1,
            "date": pd.Timestamp("2020-01-01"),
            "hour": [0, 6, 12], "S": 1.0,
        })

        assert trends.daily_indices(table, 1).empty

    def test_season_maps_average_each_hour_of_the_period(self) -> None:
        r'''Only the period's times at that hour enter its map.'''
        stamps = _make_stamps(366)
        series = _make_series(stamps, 4)
        index = pd.DatetimeIndex(stamps)

        maps = trends.season_maps(series, stamps, [7, 8, 9])

        chosen = np.isin(index.month, [7, 8, 9]) & (index.hour == 6)
        assert maps.shape == (2, 4, 4)
        np.testing.assert_allclose(
            maps[:, 1], series[chosen].mean(axis=0), rtol=1e-6,
        )

    def test_regional_change_shares_add_to_one(self) -> None:
        r'''Band shares of the global change of S sum to one.'''
        stamps = _make_stamps(366)
        token_lat = np.linspace(-80.0, 80.0, 16)
        series = _make_series(stamps, 16)
        table = trends.metrics_table(
            stamps, [6242, 4208], series,
            trends.region_masks(token_lat), token_lat,
        )

        change = trends.regional_change(
            table, [1, 2, 3], [7, 8, 9], ("JFM", "JAS"),
        )

        bands = change[
            (change["metric"] == "S") & (change["hour"] == "all")
            & change["region"].isin(trends.BANDS)
        ]
        np.testing.assert_allclose(
            bands.groupby("feature")["share_of_global"].sum(), 1.0,
        )
        assert change.loc[change["metric"] == "C",
                          "share_of_global"].isna().all()
        verdict = trends.dominant_regions(change)
        assert set(verdict["direction"]) == {"increase"}

    def test_dominant_regions_flag_compensating_bands(self) -> None:
        r'''Opposite band changes give a small net-to-gross ratio.'''
        change = pd.DataFrame({
            "feature": 1, "hour": "all", "metric": "S",
            "region": ["global", "NH", "tropics", "SH"],
            "change": [-0.3, 3.6, -0.9, -3.0],
            "relative_change_pct": [-4.0, 135.0, -39.0, -83.0],
            "share_of_global": [1.0, -12.0, 3.0, 10.0],
        })

        verdict = trends.dominant_regions(change).iloc[0]

        assert verdict["largest_increase_region"] == "NH"
        assert verdict["largest_decrease_region"] == "SH"
        assert verdict["net_to_gross"] == pytest.approx(0.3 / 7.5)

    def test_period_label_uses_month_initials(self) -> None:
        r'''Months map to their initials.'''
        assert trends.period_label([12, 1, 2]) == "DJF"


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestSemidiurnalTrendsFunctional:
    r'''Full run on synthetic activations.'''

    def test_main_writes_tables_and_figures(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Every CSV and figure is written; H keeps #6242 positive.'''
        stamps = _make_stamps(731)
        series = _make_series(stamps)
        monkeypatch.setattr(
            trends.modes, "_load_sae",
            lambda args: (None, stamps, "cpu", None),
        )
        monkeypatch.setattr(
            trends.modes, "hourly_feature_means",
            lambda *args, **kwargs: (None, series),
        )

        trends.main(["--output-dir", str(tmp_path), "--dpi", "40"])

        stem = "semidiurnal_trends_6242_4208_20200101_20201231"
        for name in ("timeseries", "monthly_hourly", "daily",
                     "season_difference", "regional_change",
                     "regional_monthly", "regional_summary"):
            assert (tmp_path / f"{stem}_{name}.csv").exists()
        for name in ("monthly_hourly", "daily_BH", "season_means",
                     "season_difference", "regional"):
            assert (tmp_path / f"{stem}_{name}.png").exists()
        daily = pd.read_csv(tmp_path / f"{stem}_daily.csv")
        assert len(daily) == 2 * 366
        means = daily.groupby("feature")["H"].mean()
        assert means[6242] > 0 > means[4208]
        six_stem = (
            "semidiurnal_trends_6242_4208_six_hourly_S_20200101_20211231"
        )
        six = pd.read_csv(tmp_path / f"{six_stem}.csv")
        assert len(six) == 4 * 731
        np.testing.assert_allclose(
            six["S_4208"], series[:, 1].sum(axis=1), rtol=1e-5,
        )
        assert (tmp_path / f"{six_stem}.png").exists()

    def test_main_skips_six_hourly_figure_on_request(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--no-six-hourly encodes only the analysis period.'''
        stamps = _make_stamps(366)
        series = _make_series(stamps)
        periods = []

        def _fake_load(args: object) -> tuple:
            periods.append((args.start_time, args.end_time))
            return None, stamps, "cpu", None

        monkeypatch.setattr(trends.modes, "_load_sae", _fake_load)
        monkeypatch.setattr(
            trends.modes, "hourly_feature_means",
            lambda *args, **kwargs: (None, series),
        )

        trends.main(["--output-dir", str(tmp_path), "--dpi", "40",
                     "--no-six-hourly"])

        assert periods == [("2020-01-01T00:00:00", "2021-01-01T00:00:00")]
        assert not list(tmp_path.glob("*six_hourly*"))


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestSemidiurnalTrendsErrors:
    r'''Invalid inputs.'''

    def test_overlapping_periods_raise(self) -> None:
        r'''The two periods may not share a month.'''
        args = trends.build_parser().parse_args(
            ["--period-a", "1", "2", "--period-b", "2", "3"],
        )

        with pytest.raises(ValueError, match="overlap"):
            trends._validate_args(args)

    def test_empty_mask_raises(self) -> None:
        r'''A region without tokens is rejected.'''
        with pytest.raises(ValueError, match="at least one"):
            trends.activation_metrics(np.ones((1, 1, 2)),
                                      np.array([False, False]))

    def test_season_without_an_hour_raises(self) -> None:
        r'''A period lacking one UTC hour is rejected.'''
        stamps = np.array(["2020-01-01T00"], dtype="datetime64[h]")

        with pytest.raises(ValueError, match="06 UTC"):
            trends.season_maps(np.ones((1, 1, 2)), stamps, [1])
