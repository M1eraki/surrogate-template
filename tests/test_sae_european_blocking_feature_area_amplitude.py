# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/european_blocking_feature_area_amplitude.py.

Covers the 6-hourly TM labels, the alignment with the SAE cache and its
missing times, the cos(latitude) region sums, the time metrics A, q and
c, both conditional amplitudes, the seasonal standardisation and its
missing controls, the arithmetic decomposition, the identity checks and
the end-to-end run with its files.
'''

# System modules
import gzip
import json
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

# Internal modules
import MyModel.interpret
from evaluation.sae import european_blocking_feature_area_amplitude as area
from MyModel.interpret import token_coordinates


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _IdentitySAEStub:
    r'''Encoder returning its input: activations are the cache values.'''

    n_input = 4
    n_dict = 4

    def encode(self, values: torch.Tensor) -> tuple[torch.Tensor, None]:
        return values, None

    def to(self, device: object) -> "_IdentitySAEStub":
        return self

    def eval(self) -> "_IdentitySAEStub":
        return self


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

_LATITUDES = np.arange(30.0, 91.0, 5.0)
_LONGITUDES = np.arange(64) * 5.625


def _make_times(n_times: int) -> pd.DatetimeIndex:
    r'''6-hourly times from 2020-01-01T00.'''
    return pd.date_range(
        "2020-01-01T00", periods=n_times, freq=pd.Timedelta(hours=6),
    )


def _make_z500(
        times: pd.DatetimeIndex,
        blocked: set[int],
        missing: set[int] = frozenset(),
) -> xr.DataArray:
    r'''Zonal Z500: a cut-off high at ``blocked``, NaN at 60 N at
    ``missing``, a poleward decrease elsewhere.'''
    normal = 5800.0 - 10.0 * (_LATITUDES - 30.0)
    high = 5000.0 + 600.0 * np.exp(-((_LATITUDES - 60.0) / 10.0) ** 2)
    values = np.empty((len(times), _LATITUDES.size, _LONGITUDES.size))
    for index in range(len(times)):
        profile = high if index in blocked else normal
        values[index] = profile[:, None]
    for index in missing:
        values[index, _LATITUDES == 60.0, :] = np.nan
    return xr.DataArray(
        values, dims=("time", "latitude", "longitude"),
        coords={"time": times, "latitude": _LATITUDES,
                "longitude": _LONGITUDES},
    )


def _make_climatology(offset: float = 0.0) -> xr.DataArray:
    r'''Uniform day-of-year climatology of ``5500 + offset`` gpm.'''
    return xr.DataArray(
        np.full((366, _LATITUDES.size, _LONGITUDES.size), 5500.0 + offset),
        dims=("dayofyear", "latitude", "longitude"),
        coords={"dayofyear": np.arange(1, 367), "latitude": _LATITUDES,
                "longitude": _LONGITUDES},
    )


def _make_sums(
        z: np.ndarray,
        weights: np.ndarray,
        threshold: float = 0.0,
) -> dict[str, np.ndarray]:
    r'''Region sums of activations ``(time, token, feature)``.'''
    active = (z > threshold).astype(np.float64)
    return {
        "weighted_sum": np.einsum("tnf,n->tf", z, weights),
        "active_weight": np.einsum("tnf,n->tf", active, weights),
        "above_sum": np.einsum("tnf,n->tf", z * active, weights),
    }


def _make_random_values(
        threshold: float = 0.0,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    r'''Sparse metrics of 12 times and 5 features with known gaps.

    Feature 0 never fires; feature 1 never fires on the blocking times
    (the first six); every time alternates between January and
    February.
    '''
    rng = np.random.default_rng(seed=19921225)
    z = rng.exponential(size=(12, 6, 5)) * (rng.random((12, 6, 5)) < 0.3)
    z[:, :, 0] = 0.0
    z[:6, :, 1] = 0.0
    weights = np.cos(np.deg2rad(np.linspace(-60.0, 60.0, 6)))
    metrics = area.time_metrics(
        _make_sums(z, weights, threshold), weights.sum(),
    )
    labels = np.array(["blocking"] * 6 + ["non_blocking"] * 6, dtype=object)
    strata = np.array(["01", "02"] * 6, dtype=object)
    return metrics, labels, strata


def _europe_token() -> tuple[int, float]:
    r'''First European token and its share w_n / W of the region.'''
    lon, lat = token_coordinates(degrees=True)
    mask, weights = area.region_weights(lon, lat, "europe")
    index = np.flatnonzero(mask)
    return int(index[0]), float(weights[0] / weights.sum())


def _create_inputs(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: pathlib.Path,
) -> list[str]:
    r'''Eight times: blocking 1, 2, 5; no snapshot at 3; NaN Z500 at 6.

    At the first European token, feature 0 fires (2.0) on the blocking
    times, feature 1 (1.0) on the non-blocking ones and feature 3
    (3.0) always; feature 2 fires (50.0) only outside the region.
    '''
    times = _make_times(8)
    blocking_times = {1, 2, 5}
    z500 = _make_z500(times, blocking_times, {6})
    monkeypatch.setattr(area.blocking, "load_z500",
                        lambda *args, **kwargs: z500)
    monkeypatch.setattr(area.blocking, "load_climatology",
                        lambda args, hours=None: _make_climatology())
    monkeypatch.setattr(MyModel.interpret, "load_sae_checkpoint",
                        lambda *args, **kwargs: _IdentitySAEStub())
    token, _ = _europe_token()
    kept = [index for index in range(8) if index != 3]
    cache = np.zeros((len(kept), 512, 4), dtype=np.float32)
    for row, index in enumerate(kept):
        cache[row, token, 0 if index in blocking_times else 1] = (
            2.0 if index in blocking_times else 1.0
        )
        cache[row, token, 3] = 3.0
        cache[row, 0, 2] = 50.0
    np.save(tmp_path / "test.npy", cache)
    np.savez(tmp_path / "test_meta.npz",
             times=times[kept].to_numpy().astype("datetime64[h]"))
    sae_path = tmp_path / "dict_test" / "sae_best.pt"
    sae_path.parent.mkdir()
    sae_path.write_bytes(b"")
    return ["--cache-path", str(tmp_path / "test.npy"),
            "--sae-path", str(sae_path),
            "--output-dir", str(tmp_path / "out"),
            "--start-date", "2020-01-01T00",
            "--end-date", "2020-01-02T18",
            "--device", "cpu", "--top-n", "2"]


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestAreaAmplitudeFunctional:
    r'''End-to-end run on synthetic Z500 and cache files.'''

    def test_main_writes_every_output(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Labels, tables, arrays, checks and README are written.'''
        arguments = _create_inputs(monkeypatch, tmp_path)

        area.main(arguments)

        run_dir = (
            tmp_path / "out" / "sae_dict_test" / "europe_0-60E_35-85N_month"
        )
        labels = pd.read_csv(run_dir / "time_labels.csv")
        assert labels["label"].tolist() == [
            "non_blocking", "blocking", "blocking", "missing",
            "non_blocking", "blocking", "missing", "non_blocking",
        ]
        assert labels["invalid_reason"].fillna("").tolist()[3] == (
            "missing_sae"
        )
        assert labels["invalid_reason"].fillna("").tolist()[6] == (
            "nonfinite_z500"
        )
        with gzip.open(run_dir / "time_feature_metrics.csv.gz", "rt") as f:
            long_table = pd.read_csv(f)
        assert len(long_table) == 32
        assert set(long_table.columns) >= {
            "time", "label", "feature", "A", "q", "c", "valid",
            "invalid_reason",
        }
        arrays = np.load(run_dir / "time_metrics.npz")
        assert arrays["A"].shape == (8, 4)
        assert np.isnan(arrays["A"][[3, 6]]).all()
        for name in ("feature_summary.csv", "candidates.csv",
                     "stratum_composition.csv", "run_parameters.json",
                     "README.md", "group_mean_scatter_linear.png",
                     "activation_proportion_scatter.png",
                     "z500_anomaly_global.png",
                     "z500_anomaly_0-60E_30-85N.png"):
            assert (run_dir / name).exists()
        composite = xr.open_dataset(run_dir / "z500_anomaly_composites.nc")
        assert (composite.attrs["n_blocking"],
                composite.attrs["n_non_blocking"]) == (3, 3)
        composite.close()
        checks = json.loads((run_dir / "data_checks.json").read_text())
        assert checks["identities"]["all_passed"] is True
        assert checks["prevalence"]["season_adjust"] == "none"
        assert checks["prevalence"]["missing_controls"] == []
        assert checks["coverage"]["labels"] == {
            "blocking": 3, "non_blocking": 3, "missing": 2,
        }
        assert checks["coverage"]["label_overlap"]["passed"] is True
        assert checks["weights"]["n_tokens"] == int(
            np.asarray(checks["weights"]["token_weight"]).size
        )
        parameters = json.loads(
            (run_dir / "run_parameters.json").read_text()
        )
        assert parameters["arguments"]["season_adjust"] == "none"
        readme = (run_dir / "README.md").read_text(encoding="utf-8")
        assert "python -m evaluation.sae" in readme
        assert "p_blocking" in readme and "p_non_blocking" in readme
        assert "q(t) > 0" in readme

    def test_main_summary_values_and_both_signs(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Area weights, both signs and the undefined split are kept.'''
        arguments = _create_inputs(monkeypatch, tmp_path)
        _, share = _europe_token()

        ranked = area.main(arguments + ["--skip-z500-maps"])

        run_dir = (
            tmp_path / "out" / "sae_dict_test" / "europe_0-60E_35-85N_month"
        )
        assert not (run_dir / "z500_anomaly_global.png").exists()
        rows = ranked.set_index("feature")
        assert ranked["feature"].tolist()[:2] == [0, 1]
        assert rows.loc[0, "p_blocking"] == pytest.approx(1.0)
        assert rows.loc[0, "p_non_blocking"] == pytest.approx(0.0)
        assert rows.loc[0, "p_diff"] == pytest.approx(1.0)
        assert rows.loc[0, "p_direction"] == "blocking_higher"
        assert rows.loc[1, "p_direction"] == "non_blocking_higher"
        assert rows.loc[3, "p_diff"] == pytest.approx(0.0)
        candidates = pd.read_csv(run_dir / "candidates.csv")
        assert candidates["feature"].tolist() == [0, 1]
        assert set(candidates.columns) >= {
            "p_blocking", "p_non_blocking", "p_diff", "p_direction",
        }
        assert rows.loc[0, "delta_A_adj"] == pytest.approx(2.0 * share)
        assert rows.loc[1, "delta_A_adj"] == pytest.approx(-share)
        assert rows.loc[1, "direction_adj"] == "non_blocking_higher"
        assert rows.loc[0, "mean_q_blocking"] == pytest.approx(share)
        assert rows.loc[0, "delta_q_raw_percentage_points"] == (
            pytest.approx(100.0 * share)
        )
        assert rows.loc[0, "C_pooled_blocking"] == pytest.approx(2.0)
        assert np.isnan(rows.loc[0, "C_pooled_non_blocking"])
        assert rows.loc[0, "decomposition_status_raw"] == (
            "no_active_area_non_blocking"
        )
        assert np.isnan(rows.loc[0, "area_term_arithmetic_raw"])
        assert rows.loc[2, "decomposition_status_adj"] == (
            "no_active_area_both"
        )
        assert rows.loc[3, "area_term_arithmetic_adj"] == pytest.approx(0.0)
        assert rows.loc[3, "C_day_blocking"] == pytest.approx(3.0)
        assert rows.loc[3, "n_active_times_blocking"] == 3
        assert rows.loc[0, "A_active_mean_blocking"] == pytest.approx(
            2.0 * share
        )
        assert np.isnan(rows.loc[0, "A_active_mean_non_blocking"])
        assert rows.loc[1, "q_active_mean_non_blocking"] == pytest.approx(
            share
        )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestAreaAmplitudeUnittest:
    r'''Isolated tests of labels, sums, metrics and statistics.'''

    def test_prevalence_season_adjust_defaults_to_none(self) -> None:
        r'''Active-time prevalence is unadjusted unless requested.'''
        args = area.build_parser().parse_args([])

        assert args.season_adjust == "none"

    @pytest.mark.parametrize("mode", ["month", "season"])
    def test_run_tag_isolates_prevalence_adjustment(
            self,
            mode: str,
    ) -> None:
        r'''Different prevalence weighting modes cannot overwrite a run.'''
        args = area.build_parser().parse_args(["--season-adjust", mode])

        assert area._run_tag(args).endswith(f"_prevalence-{mode}")

    def test_feature_prevalence_equal_times_and_directions(self) -> None:
        r'''With no adjustment, p is the active 6-hourly-time fraction.'''
        q = np.array([
            [0.2, 0.0, 0.1, 0.0],
            [0.4, 0.0, 0.0, 0.0],
            [0.0, 0.3, 0.1, 0.0],
            [0.0, 0.2, 0.0, 0.0],
        ])
        labels = np.array([
            "blocking", "blocking", "non_blocking", "non_blocking",
        ], dtype=object)

        table, missing = area.feature_prevalence(
            q, labels, season_adjust="none",
        )

        assert missing == []
        np.testing.assert_allclose(
            table["p_blocking"], [1.0, 0.0, 0.5, 0.0],
        )
        np.testing.assert_allclose(
            table["p_non_blocking"], [0.0, 1.0, 0.5, 0.0],
        )
        np.testing.assert_allclose(
            table["p_diff"], [1.0, -1.0, 0.0, 0.0],
        )
        assert table["p_direction"].tolist() == [
            "blocking_higher", "non_blocking_higher",
            "no_difference", "no_difference",
        ]

    def test_feature_prevalence_targets_blocking_months(self) -> None:
        r'''Month adjustment uses the blocking-time month composition.'''
        q = np.array([[1.0], [1.0], [1.0], [1.0],
                      [1.0], [0.0], [0.0]])
        labels = np.array(["blocking"] * 4 + ["non_blocking"] * 3,
                          dtype=object)
        times = pd.to_datetime([
            "2020-01-01", "2020-02-01", "2020-02-02", "2020-02-03",
            "2020-01-02", "2020-01-03", "2020-02-04",
        ])

        table, missing = area.feature_prevalence(
            q, labels, times, season_adjust="month",
        )

        assert missing == []
        assert table.loc[0, "p_blocking"] == pytest.approx(1.0)
        assert table.loc[0, "p_non_blocking"] == pytest.approx(0.125)

    def test_feature_prevalence_missing_control_is_undefined(self) -> None:
        r'''A weighted blocking month without controls makes p undefined.'''
        q = np.ones((3, 2))
        labels = np.array(["blocking", "blocking", "non_blocking"],
                          dtype=object)
        times = pd.to_datetime([
            "2020-03-01", "2020-04-01", "2020-04-02",
        ])

        table, missing = area.feature_prevalence(
            q, labels, times, season_adjust="month",
        )

        assert missing == ["03"]
        assert table["p_non_blocking"].isna().all()
        assert table["p_diff"].isna().all()
        assert set(table["p_direction"]) == {"undefined"}

    def test_feature_prevalence_standardises_seasons(self) -> None:
        r'''Season adjustment uses the blocking-time season composition.'''
        q = np.array([[1.0], [1.0], [1.0], [1.0],
                      [0.0], [0.0], [0.0]])
        labels = np.array(["blocking"] * 3 + ["non_blocking"] * 4,
                          dtype=object)
        times = pd.to_datetime([
            "2020-01-01", "2020-01-02", "2020-07-01",
            "2020-02-01", "2020-02-02", "2020-08-01", "2020-08-02",
        ])

        table, missing = area.feature_prevalence(
            q, labels, times, season_adjust="season",
        )

        assert missing == []
        assert table.loc[0, "p_blocking"] == pytest.approx(1.0)
        assert table.loc[0, "p_non_blocking"] == pytest.approx(1.0 / 3.0)

    def test_label_times_classifies_every_time(self) -> None:
        r'''Each 6-hourly field is labelled alone; NaN is missing.'''
        times = _make_times(4)

        table = area.label_times(_make_z500(times, {1, 3}, {2}))

        assert table["tm_label"].tolist() == [
            "non_blocking", "blocking", "missing", "blocking",
        ]
        assert table["z500_finite"].tolist() == [True, True, False, True]
        assert table["max_contiguous_blocked_cells"].tolist()[:2] == [
            0.0, 11.0,
        ]
        assert np.isnan(table["max_contiguous_blocked_cells"][2])

    def test_align_and_finalize_record_reasons(self) -> None:
        r'''Missing Z500, snapshots and non-finite values are named.'''
        times = _make_times(4)
        tm = pd.DataFrame({
            "time": times[:3],
            "z500_finite": [True, False, True],
            "european_blocking": [True, False, False],
            "max_contiguous_blocked_cells": [3.0, np.nan, 0.0],
            "tm_label": ["blocking", "missing", "non_blocking"],
        })
        stamps = times[[0, 2, 3]].to_numpy().astype("datetime64[h]")

        table = area.align_times(times, tm, stamps)
        table = area.finalize_labels(
            table, [True, False, True, False], [False, False, True, False],
        )

        assert table["cache_index"].tolist() == [0, -1, 1, 2]
        assert table["invalid_reason"].tolist() == [
            "nonfinite_sae", "nonfinite_z500;missing_sae", "",
            "missing_z500",
        ]
        assert table["label"].tolist() == [
            "missing", "missing", "non_blocking", "missing",
        ]
        assert table["valid"].tolist() == [False, False, True, False]

    def test_load_cache_period_allows_gaps(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A gap of the 6-hourly grid is kept for later reporting.'''
        times = _make_times(5)[[0, 1, 3, 4]]
        np.save(tmp_path / "test.npy", np.zeros((4, 2, 3), np.float32))
        np.savez(tmp_path / "test_meta.npz",
                 times=times.to_numpy().astype("datetime64[h]"))

        cache, stamps, mode, _ = area.load_cache_period(
            tmp_path / "test.npy", times[1], times[3],
        )

        assert cache.shape == (3, 2, 3)
        assert stamps.astype(str).tolist() == [
            "2020-01-01T06", "2020-01-01T18", "2020-01-02T00",
        ]
        assert mode == "centered_mean_norm"

    def test_region_weights_use_cos_latitude(self) -> None:
        r'''Weights are cos(latitude); Europe is the TM sector.'''
        lon, lat = token_coordinates(degrees=True)

        mask, weights = area.region_weights(lon, lat, "europe")
        all_mask, all_weights = area.region_weights(lon, lat, "global")

        np.testing.assert_allclose(weights, np.cos(np.deg2rad(lat[mask])))
        assert int(mask.sum()) == 30
        assert all_mask.all() and all_weights.size == 512
        assert (lon[mask] <= 60.0).all() and (lat[mask] >= 35.0).all()

    def test_encode_region_sums_weights_tokens(self) -> None:
        r'''Only region tokens count, each by its weight.'''
        cache = np.zeros((2, 512, 4), dtype=np.float32)
        cache[0, 0, 0], cache[0, 1, 0] = 2.0, 4.0
        cache[1, 1, 2] = 1.0
        cache[:, 2, 0] = 100.0
        mask = np.zeros(512, dtype=bool)
        mask[:2] = True

        sums, finite, info = area.encode_region_sums(
            _IdentitySAEStub(), cache, np.array([0, 1]), "cpu", 1, mask,
            np.array([1.0, 0.5]),
        )

        np.testing.assert_allclose(sums["weighted_sum"][:, 0], [4.0, 0.0])
        np.testing.assert_allclose(sums["active_weight"][0], [1.5, 0, 0, 0])
        np.testing.assert_allclose(sums["above_sum"][1], [0, 0, 0.5, 0])
        assert finite.tolist() == [True, True]
        assert info == {"min_activation": 0.0, "n_negative_activations": 0}

    def test_encode_region_sums_threshold(self) -> None:
        r'''With tau > 0 only tokens above tau are active.'''
        cache = np.zeros((1, 512, 4), dtype=np.float32)
        cache[0, 0, 0], cache[0, 1, 0] = 2.0, 4.0
        mask = np.zeros(512, dtype=bool)
        mask[:2] = True

        sums, _, _ = area.encode_region_sums(
            _IdentitySAEStub(), cache, np.array([0]), "cpu", 4, mask,
            np.array([1.0, 0.5]), threshold=3.0,
        )

        assert sums["weighted_sum"][0, 0] == pytest.approx(4.0)
        assert sums["active_weight"][0, 0] == pytest.approx(0.5)
        assert sums["above_sum"][0, 0] == pytest.approx(2.0)

    def test_time_metrics_definitions(self) -> None:
        r'''A, q and c follow their definitions; c is NaN at q = 0.'''
        metrics = area.time_metrics({
            "weighted_sum": np.array([[3.0, 0.0, 1.0]]),
            "active_weight": np.array([[1.5, 0.0, 0.5]]),
            "above_sum": np.array([[3.0, 0.0, 0.6]]),
        }, 3.0)

        np.testing.assert_allclose(metrics["A"], [[1.0, 0.0, 1.0 / 3.0]])
        np.testing.assert_allclose(metrics["q"], [[0.5, 0.0, 0.5 / 3.0]])
        np.testing.assert_allclose(metrics["c"][0, [0, 2]], [2.0, 1.2])
        assert np.isnan(metrics["c"][0, 1])
        np.testing.assert_allclose(
            metrics["A_below"], [[0.0, 0.0, 0.4 / 3.0]], atol=1e-15,
        )

    def test_group_statistics_two_amplitudes(self) -> None:
        r'''The pooled C weighs by area; C_day is a plain mean.'''
        share = np.array([[0.5], [0.1], [0.25], [0.0]])
        amplitude = np.array([[4.0], [1.0], [2.0], [np.nan]])
        above = np.nan_to_num(share * amplitude)
        values = {"A": above, "q": share, "c": amplitude, "A_above": above}
        labels = np.array(["blocking", "blocking", "non_blocking",
                           "non_blocking"], dtype=object)

        stats = area.group_statistics(values, labels)

        blocking = stats["blocking"]
        assert blocking["C_pooled"][0] == pytest.approx(2.1 / 0.6)
        assert blocking["C_day"][0] == pytest.approx(2.5)
        assert blocking["mean_A"][0] == pytest.approx(
            blocking["mean_q"][0] * blocking["C_pooled"][0]
        )
        assert stats["non_blocking"]["n_active_times"][0] == 1
        assert stats["non_blocking"]["C_day"][0] == pytest.approx(2.0)

    def test_group_statistics_active_means_leave_out_zeros(self) -> None:
        r'''Active-time means of A and q skip the times with q = 0.'''
        share = np.array([[0.5], [0.1], [0.25], [0.0]])
        amplitude = np.array([[4.0], [1.0], [2.0], [np.nan]])
        above = np.nan_to_num(share * amplitude)
        values = {"A": above, "q": share, "c": amplitude, "A_above": above}
        labels = np.array(["blocking", "blocking", "non_blocking",
                           "non_blocking"], dtype=object)

        stats = area.group_statistics(values, labels)

        non_blocking = stats["non_blocking"]
        assert non_blocking["mean_A"][0] == pytest.approx(0.25)
        assert non_blocking["A_active_mean"][0] == pytest.approx(0.5)
        assert non_blocking["mean_q"][0] == pytest.approx(0.125)
        assert non_blocking["q_active_mean"][0] == pytest.approx(0.25)
        assert stats["blocking"]["A_active_mean"][0] == pytest.approx(1.05)

    def test_seasonal_adjustment_targets_blocking_months(self) -> None:
        r'''Non-blocking months are reweighted to the blocking ones.'''
        a_values = np.array([[2.0], [4.0], [4.0], [4.0], [1.0], [1.0],
                             [5.0]])
        values = {"A": a_values, "q": a_values / 2.0, "A_above": a_values}
        labels = np.array(["blocking"] * 4 + ["non_blocking"] * 3,
                          dtype=object)
        strata = np.array(["01", "02", "02", "02", "01", "01", "02"],
                          dtype=object)

        adjusted, composition, missing = area.seasonal_adjustment(
            values, labels, strata, area.STRATUM_ORDER["month"],
        )

        assert missing == []
        assert adjusted["non_blocking"]["A"][0] == pytest.approx(4.0)
        assert adjusted["blocking"]["A"][0] == pytest.approx(3.5)
        assert adjusted["blocking"]["C"][0] == pytest.approx(2.0)
        rows = composition.set_index("stratum")
        assert rows.loc["01", "weight"] == pytest.approx(0.25)
        assert rows.loc["02", "n_non_blocking"] == 1
        assert rows["used_in_adjustment"].sum() == 2

    def test_decompose_terms_sum_to_delta(self) -> None:
        r'''Area and amplitude terms add up to Q_B C_B - Q_N C_N.'''
        q_b, q_n = np.array([0.4]), np.array([0.1])
        c_b, c_n = np.array([3.0]), np.array([5.0])
        delta = q_b * c_b - q_n * c_n

        parts = area.decompose(delta, q_b, q_n, c_b, c_n)

        assert parts["area"][0] == pytest.approx(0.3 * 4.0)
        assert parts["amplitude"][0] == pytest.approx(-2.0 * 0.25)
        assert parts["residual"][0] == pytest.approx(0.0, abs=1e-15)

    def test_summarize_features_identities_pass(self) -> None:
        r'''Time, group and decomposition identities hold.'''
        metrics, labels, strata = _make_random_values()

        summary, _, missing, details = area.summarize_features(
            metrics, labels, strata, area.STRATUM_ORDER["month"],
        )
        checks = area.identity_checks(metrics, details, summary, 0.0)

        assert missing == []
        assert checks["all_passed"] is True
        assert checks["time_A_equals_q_times_c"]["n_checked"] > 0
        assert checks["decomposition_raw"]["n_checked"] >= 3
        np.testing.assert_allclose(
            summary["mean_A_blocking"], metrics["A"][:6].mean(axis=0),
        )
        assert summary["decomposition_status_raw"].tolist()[:2] == [
            "no_active_area_both", "no_active_area_blocking",
        ]

    def test_summarize_features_with_threshold(self) -> None:
        r'''With tau > 0, A = q c is not claimed and A_below is kept.'''
        metrics, labels, strata = _make_random_values(threshold=0.5)

        summary, _, _, details = area.summarize_features(
            metrics, labels, strata, area.STRATUM_ORDER["month"],
        )
        checks = area.identity_checks(metrics, details, summary, 0.5)

        assert checks["all_passed"] is True
        assert isinstance(checks["time_A_equals_q_times_c"], str)
        assert checks["time_max_abs_A_below_threshold"] > 0.0
        defined = summary[summary["decomposition_status_raw"] == "defined"]
        assert len(defined) >= 3
        np.testing.assert_allclose(
            defined["delta_A_raw"],
            defined["delta_A_below_raw"]
            + defined["area_term_arithmetic_raw"]
            + defined["amplitude_term_arithmetic_raw"],
            atol=1e-12,
        )

    def test_rank_by_magnitude_keeps_both_signs(self) -> None:
        r'''Negative changes are ranked by size, NaN unranked.'''
        rank = area.rank_by_magnitude(np.array([0.1, -0.5, np.nan, 0.3]))

        assert rank[[1, 3, 0]].tolist() == [1.0, 2.0, 3.0]
        assert np.isnan(rank[2])

    def test_z500_anomaly_uses_climatology_of_each_hour(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Every time loses the climatology of its own hour.'''
        z500 = _make_z500(_make_times(4), set())
        monkeypatch.setattr(
            area.blocking, "load_climatology",
            lambda args, hours=None: _make_climatology(float(hours[0])),
        )

        anomaly = area.z500_anomaly(z500, None)

        np.testing.assert_allclose(
            anomaly.values, z500.values - np.array(
                [5500.0, 5506.0, 5512.0, 5518.0],
            )[:, None, None],
        )

    def test_plot_group_scatter_counts_undefined(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Never-active features are left out; top features labelled.'''
        metrics, labels, strata = _make_random_values()
        summary, _, _, _ = area.summarize_features(
            metrics, labels, strata, area.STRATUM_ORDER["month"],
        )
        defined = summary[summary["decomposition_status_raw"] == "defined"]
        top = defined.sort_values("rank_abs_delta_A_adj").head(2)

        figure = area.plot_group_scatter(
            summary, top, "title", tmp_path / "scatter.png", dpi=30,
        )

        texts = [text.get_text() for axis in figure.axes
                 for text in axis.texts]
        assert len(figure.axes) == 3
        assert texts.count("3 features shown\n2 left out (undefined)") == 3
        assert texts.count(f"#{int(top['feature'].iloc[0])}") == 3
        assert (tmp_path / "scatter.png").exists()
        plt.close(figure)

    def test_plot_group_scatter_log_leaves_out_zeros(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Log axes drop the zero group means and say so.'''
        metrics, labels, strata = _make_random_values()
        summary, _, _, _ = area.summarize_features(
            metrics, labels, strata, area.STRATUM_ORDER["month"],
        )

        figure = area.plot_group_scatter(
            summary, summary.head(0), "title", tmp_path / "scatter.png",
            scale="log", dpi=30,
        )

        texts = [text.get_text() for text in figure.axes[0].texts]
        assert texts == ["3 features shown\n2 left out (undefined or zero)"]
        assert figure.axes[0].get_xscale() == "log"
        plt.close(figure)

    def test_plot_activation_proportion_scatter(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The prevalence figure shows both directions on fixed axes.'''
        table = pd.DataFrame({
            "feature": [4, 7, 9, 11],
            "p_blocking": [0.8, 0.1, 0.4, np.nan],
            "p_non_blocking": [0.2, 0.7, 0.4, 0.5],
            "p_diff": [0.6, -0.6, 0.0, np.nan],
            "p_direction": [
                "blocking_higher", "non_blocking_higher",
                "no_difference", "undefined",
            ],
        })

        figure = area.plot_activation_proportion_scatter(
            table, "title", tmp_path / "prevalence.png",
            n_labels=2, dpi=30,
        )

        axis = figure.axes[0]
        assert axis.get_xlabel() == "Non-blocking active-time proportion"
        assert axis.get_ylabel() == "Blocking active-time proportion"
        assert axis.get_xlim() == pytest.approx((0.0, 1.0))
        assert axis.get_ylim() == pytest.approx((0.0, 1.0))
        assert {text.get_text() for text in axis.texts} >= {"#4", "#7"}
        assert (tmp_path / "prevalence.png").exists()
        plt.close(figure)

    @pytest.mark.parametrize("region", [None, (0.0, 60.0, 30.0, 85.0)])
    def test_plot_z500_maps_tight_title_and_large_fonts(
            self,
            tmp_path: pathlib.Path,
            region: tuple[float, float, float, float] | None,
    ) -> None:
        r'''The title hugs the maps; fonts are large; two colour bars.'''
        field = _make_z500(_make_times(1), set()).isel(time=0) - 5500.0
        result = xr.Dataset({
            "blocking": field, "non_blocking": -field,
            "difference": 2.0 * field,
        }, attrs={"n_blocking": 3, "n_non_blocking": 5})

        figure = area.plot_z500_maps(
            result, "title\nsecond line", tmp_path / "maps.png", region,
            dpi=30,
        )

        height = figure.get_size_inches()[1]
        maps, bars = figure.axes[:3], figure.axes[3:]
        title = figure.texts[0]
        gap = (title.get_position()[1] - maps[0].get_position().y1) * height
        assert len(bars) == 2
        assert gap == pytest.approx(area.MAP_TITLE_GAP_IN)
        assert title.get_fontsize() >= 20
        assert maps[0].title.get_fontsize() >= 20
        assert maps[1].get_title() == "Non-blocking (n = 5)"
        assert (tmp_path / "maps.png").exists()
        plt.close(figure)

    def test_map_ticks_are_interior_and_round(self) -> None:
        r'''At most five ticks, none on the map edges.'''
        assert area._map_ticks(0.0, 60.0) == [15.0, 30.0, 45.0]
        assert area._map_ticks(30.0, 85.0) == [45.0, 60.0, 75.0]
        assert area._map_ticks(-90.0, 90.0) == [-45.0, 0.0, 45.0]

    def test_stratum_keys_month_and_season(self) -> None:
        r'''Months are zero-padded; December belongs to DJF.'''
        times = pd.to_datetime(["2020-12-01", "2020-07-15"])

        assert area.stratum_keys(times, "month").tolist() == ["12", "07"]
        assert area.stratum_keys(times, "season").tolist() == [
            "DJF", "JJA",
        ]


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestAreaAmplitudeErrors:
    r'''Error conditions of the helpers and the command line.'''

    @pytest.mark.parametrize(
        "start, end, match",
        [("2020-01-01T03", "2020-01-02T00", "6-hourly grid"),
         ("2020-01-02T00", "2020-01-01T00", "precedes")],
    )
    def test_expected_times_rejects_bad_period(
            self,
            start: str,
            end: str,
            match: str,
    ) -> None:
        r'''Off-grid or reversed periods are refused.'''
        with pytest.raises(ValueError, match=match):
            area.expected_times(start, end)

    def test_align_times_rejects_repeated_z500(self) -> None:
        r'''A Z500 time cannot hold two labels.'''
        times = _make_times(2)
        tm = pd.DataFrame({
            "time": [times[0], times[0]], "z500_finite": [True, True],
            "european_blocking": [True, False],
            "max_contiguous_blocked_cells": [2.0, 0.0],
            "tm_label": ["blocking", "non_blocking"],
        })

        with pytest.raises(ValueError, match="repeat"):
            area.align_times(times, tm, times.to_numpy())

    def test_plot_group_scatter_rejects_scale(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Only linear and log axes exist.'''
        metrics, labels, strata = _make_random_values()
        summary, _, _, _ = area.summarize_features(
            metrics, labels, strata, area.STRATUM_ORDER["month"],
        )

        with pytest.raises(ValueError, match="scale must be one of"):
            area.plot_group_scatter(
                summary, summary.head(1), "title", tmp_path / "s.png",
                scale="sqrt",
            )

    def test_load_cache_period_errors(self, tmp_path: pathlib.Path) -> None:
        r'''Missing files and empty periods are reported.'''
        with pytest.raises(FileNotFoundError, match="Missing cache"):
            area.load_cache_period(tmp_path / "none.npy", "2020", "2021")
        np.save(tmp_path / "test.npy", np.zeros((1, 2, 3), np.float32))
        np.savez(tmp_path / "test_meta.npz",
                 times=np.array(["2019-01-01T00"], dtype="datetime64[h]"))

        with pytest.raises(ValueError, match="No snapshot"):
            area.load_cache_period(
                tmp_path / "test.npy", "2020-01-01T00", "2020-01-02T00",
            )

    def test_group_statistics_requires_both_groups(self) -> None:
        r'''A group without valid time cannot be averaged.'''
        metrics, labels, _ = _make_random_values()

        with pytest.raises(ValueError, match="No valid non_blocking"):
            area.group_statistics(metrics, np.full(12, "blocking", object))

    def test_encode_region_sums_rejects_bad_mask(self) -> None:
        r'''An empty mask or misfit weights are refused.'''
        cache = np.zeros((1, 512, 4), dtype=np.float32)

        with pytest.raises(ValueError, match="mask"):
            area.encode_region_sums(
                _IdentitySAEStub(), cache, np.array([0]), "cpu", 1,
                np.zeros(512, bool), np.array([]),
            )
        with pytest.raises(ValueError, match="weights"):
            area.encode_region_sums(
                _IdentitySAEStub(), cache, np.array([0]), "cpu", 1,
                np.ones(512, bool), np.ones(3),
            )

    @pytest.mark.parametrize(
        "extra, match",
        [(["--top-n", "0"], "--top-n"),
         (["--activation-threshold", "-1"], "--activation-threshold"),
         (["--europe-bounds", "60", "0", "35", "85"], "no extent"),
         (["--start-date", "2020-01-01T03"], "6-hourly grid"),
         (["--min-blocked-cells", "0"], "--min-blocked-cells"),
         (["--map-region", "10", "0", "30", "85"], "--map-region"),
         (["--scatter-labels", "-1"], "--scatter-labels")],
    )
    def test_main_rejects_arguments(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
            extra: list[str],
            match: str,
    ) -> None:
        r'''Invalid options stop the run before any data is read.'''
        arguments = _create_inputs(monkeypatch, tmp_path)

        with pytest.raises(ValueError, match=match):
            area.main(arguments + extra)

    def test_main_requires_sae_checkpoint(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A missing checkpoint is reported by name.'''
        arguments = _create_inputs(monkeypatch, tmp_path)
        arguments[arguments.index("--sae-path") + 1] = str(
            tmp_path / "none.pt"
        )

        with pytest.raises(FileNotFoundError, match="SAE checkpoint"):
            area.main(arguments)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestAreaAmplitudeEdgeCases:
    r'''Zero activity, missing controls and non-finite activations.'''

    def test_all_zero_feature_is_undefined_not_zero(self) -> None:
        r'''A never-active feature keeps NaN amplitudes and split.'''
        metrics, labels, strata = _make_random_values()

        summary, _, _, _ = area.summarize_features(
            metrics, labels, strata, area.STRATUM_ORDER["month"],
        )

        row = summary.iloc[0]
        assert row["mean_A_blocking"] == 0.0 and row["mean_q_blocking"] == 0
        assert np.isnan(row["C_pooled_blocking"])
        assert np.isnan(row["C_day_non_blocking"])
        assert row["n_active_times_blocking"] == 0
        assert np.isnan(row["amplitude_term_arithmetic_adj"])
        assert row["delta_A_adj"] == 0.0

    def test_partially_inactive_times_leave_c_nan(self) -> None:
        r'''Times with q = 0 have c = NaN and leave C_day out.'''
        metrics, _, _ = _make_random_values()
        inactive = metrics["q"][:, 2:] == 0.0

        assert inactive.any() and (~inactive).any()
        assert np.isnan(metrics["c"][:, 2:][inactive]).all()
        np.testing.assert_allclose(metrics["A"][:, 2:][inactive], 0.0)

    def test_missing_control_is_reported_and_nan(self) -> None:
        r'''A blocking month without control yields NaN, not a drop.'''
        values = {name: np.ones((3, 1)) for name in ("A", "q", "A_above")}
        labels = np.array(["blocking", "blocking", "non_blocking"],
                          dtype=object)
        months = np.array(["03", "04", "04"], dtype=object)

        adjusted, composition, missing = area.seasonal_adjustment(
            values, labels, months, area.STRATUM_ORDER["month"],
        )
        seasons = np.array(["MAM", "MAM", "MAM"], dtype=object)
        by_season, _, none = area.seasonal_adjustment(
            values, labels, seasons, area.STRATUM_ORDER["season"],
        )

        assert missing == ["03"]
        assert np.isnan(adjusted["non_blocking"]["A"]).all()
        assert not composition.set_index("stratum").loc[
            "03", "control_available"
        ]
        assert none == []
        assert by_season["non_blocking"]["A"][0] == pytest.approx(1.0)

    def test_missing_control_sets_status(self) -> None:
        r'''The adjusted split is marked missing_seasonal_control.'''
        metrics, labels, _ = _make_random_values()
        strata = np.array(["01"] * 6 + ["02"] * 6, dtype=object)

        summary, _, missing, _ = area.summarize_features(
            metrics, labels, strata, area.STRATUM_ORDER["month"],
        )

        assert missing == ["01"]
        assert set(summary["decomposition_status_adj"]) == {
            "missing_seasonal_control",
        }
        assert summary["rank_abs_delta_A_adj"].isna().all()
        assert summary["rank_abs_delta_A_raw"].notna().all()

    def test_encode_marks_nonfinite_snapshot(self) -> None:
        r'''A NaN in the region voids its snapshot; outside it is ignored.'''
        cache = np.zeros((2, 512, 4), dtype=np.float32)
        cache[1, 0, 3] = np.nan
        cache[0, 5, 3] = np.nan
        mask = np.zeros(512, dtype=bool)
        mask[:2] = True

        sums, finite, _ = area.encode_region_sums(
            _IdentitySAEStub(), cache, np.array([0, 1]), "cpu", 2, mask,
            np.array([1.0, 1.0]),
        )

        assert finite.tolist() == [True, False]
        assert np.isnan(sums["weighted_sum"][1]).all()
        np.testing.assert_allclose(sums["weighted_sum"][0], 0.0)
