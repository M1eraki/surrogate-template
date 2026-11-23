# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/analyze_blocking_sae_lifecycle.py.

Covers the event difference vectors with equal event weights, the
sign-flip test, bootstrap and feature statistics with zero
activations, the leakage-free discovery and validation split and the
run without validation, the candidate selection, validation and stage
categories, the similarity summaries and an end-to-end run on a
synthetic study with planted onset, maintenance and shared features.
'''

# System modules
import json
import pathlib
from typing import Optional

# External modules
import numpy as np
import pandas as pd
import pytest

# Internal modules
from evaluation.sae import analyze_blocking_sae_lifecycle as study


# Ten years, four 8-day events a year, one control per case day.
YEARS = range(2000, 2010)
EVENT_OFFSETS = (19, 99, 179, 259)
LEADS = (1, 3, 5)
MAINTENANCE_DAYS = (2, 3, 4, 5)
# Planted features: 0 onset (lead 1) only, 1 maintenance only, 2 up
# and 3 down on every case day, 4 never active, 5 noise.
N_FEATURES = 6


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _plant(
        values: np.ndarray,
        row: int,
        rng: np.random.Generator,
        lead1: bool = False,
        maintenance: bool = False,
) -> None:
    r'''Write the case-day signals of one day into ``values``.'''
    values[row, 2] = 1.0 + 0.05 * rng.normal()
    values[row, 3] = 0.2 + 0.05 * rng.normal()
    if lead1:
        values[row, 0] = 2.0 + 0.1 * rng.normal()
    if maintenance:
        values[row, 1] = 1.5 + 0.1 * rng.normal()


def _create_study(
        directory: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    r'''Write the lifecycle tables and the daily metrics of a study.'''
    rng = np.random.default_rng(19921225)
    days = pd.date_range("2000-01-01", "2009-12-31")
    row_of = {day: index for index, day in enumerate(days)}
    values = np.zeros((days.size, N_FEATURES), dtype=np.float32)
    values[:, 3] = 1.0 + 0.1 * rng.normal(size=days.size)
    values[:, 5] = rng.gamma(2.0, 0.5, size=days.size)
    catalog, onset, maintenance = [], [], []
    for year in YEARS:
        for offset in EVENT_OFFSETS:
            start = pd.Timestamp(year, 1, 1) + pd.Timedelta(days=offset)
            event_id = f"E{start:%Y%m%d}"
            catalog.append({
                "event_id": event_id, "start_date": start,
                "end_date": start + pd.Timedelta(days=7),
                "duration_days": 8,
            })
            for lead in LEADS:
                case = start - pd.Timedelta(days=lead)
                control = start + pd.Timedelta(days=20 + lead)
                onset.append({
                    "case_id": f"{event_id}_lead{lead}",
                    "event_id": event_id, "lead_days": lead,
                    "case_date": case, "onset_date": start,
                    "control_id": f"onset_lead{lead}_{control:%Y%m%d}",
                    "control_rank": 1, "control_date": control,
                })
                _plant(values, row_of[case], rng, lead1=lead == 1)
            for day in MAINTENANCE_DAYS:
                case = start + pd.Timedelta(days=day)
                control = case + pd.Timedelta(days=30)
                maintenance.append({
                    "case_id": f"{event_id}_day{day}",
                    "event_id": event_id, "case_date": case,
                    "relative_day": day,
                    "control_id": f"maintenance_{control:%Y%m%d}",
                    "control_rank": 1, "control_date": control,
                })
                _plant(values, row_of[case], rng, maintenance=True)
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(catalog).to_csv(directory / "event_catalog.csv",
                                 index=False)
    pd.DataFrame(onset).to_csv(
        directory / "onset_matched_controls.csv", index=False,
    )
    pd.DataFrame(maintenance).to_csv(
        directory / "maintenance_matched_controls.csv", index=False,
    )
    metrics = directory / "sae_daily_metrics.npz"
    np.savez(
        metrics, days=np.asarray(days.values).astype("datetime64[D]"),
        intensity=values, area_fraction=values / 4.0, active=values > 0,
        complete=np.ones(days.size, dtype=bool),
    )
    return directory, metrics


def _make_differences(
        delta: np.ndarray,
        case: Optional[np.ndarray] = None,
        control: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    r'''Event differences with case and control means.'''
    delta = np.asarray(delta, dtype=np.float64)
    control = np.ones_like(delta) if control is None else control
    case = control + delta if case is None else case
    return {
        "event_id": np.asarray([f"e{i}" for i in range(delta.shape[0])]),
        "delta": delta, "case_mean": case, "control_mean": control,
        "n_case_days": np.ones(delta.shape[0], dtype=np.int64),
        "n_control_days": np.ones(delta.shape[0], dtype=np.int64),
    }


def _run_study(tmp_path: pathlib.Path, *extra: str) -> pathlib.Path:
    r'''Run main on the synthetic study with small resampling.'''
    lifecycle_dir, metrics = _create_study(tmp_path / "study")
    return study.main([
        "--lifecycle-dir", str(lifecycle_dir),
        "--sae-metrics", str(metrics), "--n-permutations", "2000",
        "--refine-permutations", "0", "--n-bootstrap", "200",
        "--n-null", "200", "--top-k", "3",
        "--output-dir", str(tmp_path / "out"), *extra,
    ])


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestLifecycleAnalysisFunctional:
    r'''End-to-end run on the synthetic study.'''

    def test_main_recovers_planted_features(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Planted features land in the right stage category.'''
        run_dir = _run_study(tmp_path)

        for name in ("event_differences.npz", "similarity_matrices.npz",
                     "feature_statistics.csv", "candidate_features.csv",
                     "stage_feature_categories.csv", "event_table.csv",
                     "excluded_pairs.csv", "analysis_summary.json"):
            assert (run_dir / name).is_file()
        categories = pd.read_csv(run_dir / "stage_feature_categories.csv")
        lead1 = categories[categories["comparison"] == "lead1"].set_index(
            "feature",
        )
        assert lead1.loc[0, "category"] == "onset_specific"
        assert lead1.loc[1, "category"] == "maintenance_specific"
        assert lead1.loc[2, "category"] == "shared"
        assert lead1.loc[2, "direction"] == "positive"
        assert lead1.loc[3, "direction"] == "negative"
        assert 4 not in lead1.index

    def test_main_replicates_and_summarises(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Planted candidates replicate; events share a direction.'''
        run_dir = _run_study(tmp_path)

        candidates = pd.read_csv(run_dir / "candidate_features.csv")
        planted = candidates[(candidates["set"] == "maintenance")
                             & candidates["feature"].isin([1, 2, 3])]
        assert len(planted) == 3
        assert planted["replicated"].all()
        summary = json.loads(
            (run_dir / "analysis_summary.json").read_text(),
        )
        assert summary["sets"]["lead1"]["inference"]
        assert summary["sets"]["lead1"]["n_events"]["discovery"] == 24
        assert summary["similarity"]["lead1_discovery"]["p_value"] < 0.05
        cosine = summary["stages"]["lead1"]["direction_cosine"]
        assert cosine["discovery"]["cosine"] > 0.0
        with np.load(run_dir / "event_differences.npz") as data:
            assert data["maintenance_discovery_delta"].shape == (
                24, N_FEATURES,
            )

    def test_main_keeps_leads_apart(self, tmp_path: pathlib.Path) -> None:
        r'''The lead-1 feature is no candidate at leads 3 and 5.'''
        run_dir = _run_study(tmp_path)

        candidates = pd.read_csv(run_dir / "candidate_features.csv")
        lead1 = set(candidates.loc[candidates["set"] == "lead1", "feature"])
        lead5 = set(candidates.loc[candidates["set"] == "lead5", "feature"])
        assert 0 in lead1
        assert 0 not in lead5

    def test_main_without_validation_uses_every_event(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''--split none selects on all 40 events and validates nothing.'''
        run_dir = _run_study(tmp_path, "--split", "none")

        assert run_dir.name.endswith("_intensity_nosplit")
        summary = json.loads(
            (run_dir / "analysis_summary.json").read_text(),
        )
        assert summary["split"]["subsets"] == ["discovery"]
        assert summary["removed_pairs"] == {}
        assert summary["sets"]["lead1"]["n_events"] == {"discovery": 40}
        assert "lead1_validation" not in summary["similarity"]
        assert list(
            summary["stages"]["lead1"]["direction_cosine"],
        ) == ["discovery"]
        statistics = pd.read_csv(run_dir / "feature_statistics.csv")
        assert set(statistics["subset"]) == {"discovery"}
        candidates = pd.read_csv(run_dir / "candidate_features.csv")
        maintenance = candidates[candidates["set"] == "maintenance"]
        assert {1, 2, 3} <= set(maintenance["feature"])
        assert (candidates["validation_n_events"] == 0).all()
        assert not candidates["replicated"].astype(bool).any()
        with np.load(run_dir / "event_differences.npz") as data:
            assert data["maintenance_discovery_delta"].shape == (
                40, N_FEATURES,
            )
            assert "maintenance_validation_delta" not in data.files


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestLifecycleAnalysisUnittest:
    r'''Isolated tests of the statistics and the split.'''

    def test_event_differences_weigh_events_equally(self) -> None:
        r'''A long event gives one vector, the mean of its day pairs.'''
        pairs = pd.DataFrame({
            "event_id": ["long"] * 4 + ["short"],
            "case_id": ["a", "b", "c", "d", "e"],
            "case_date": pd.to_datetime([
                "2000-01-01", "2000-01-02", "2000-01-03", "2000-01-04",
                "2000-01-05",
            ]),
            "control_date": pd.to_datetime([
                "2000-01-06", "2000-01-07", "2000-01-08", "2000-01-09",
                "2000-01-10",
            ]),
        })
        days = pd.date_range("2000-01-01", periods=10)
        values = np.r_[[1.0, 2.0, 3.0, 4.0, 10.0], np.zeros(5)][:, None]

        found = study.event_differences(pairs, days, values)

        assert found["event_id"].tolist() == ["long", "short"]
        np.testing.assert_allclose(found["delta"][:, 0], [2.5, 10.0])
        assert found["n_case_days"].tolist() == [4, 1]

    def test_sign_flip_exact_for_few_events(self) -> None:
        r'''Three equal differences have the exact p-value 2 / 8.'''
        p_values = study.sign_flip_pvalues(np.ones((3, 1)))

        assert p_values.tolist() == [0.25]

    @pytest.mark.parametrize(
        "alternative, small", [("greater", True), ("less", False)],
    )
    def test_sign_flip_one_sided_direction(
            self,
            alternative: str,
            small: bool,
    ) -> None:
        r'''One-sided tests are small only in the observed direction.'''
        rng = np.random.default_rng(19921225)
        delta = 1.0 + 0.1 * rng.normal(size=(30, 1))

        p_value = study.sign_flip_pvalues(
            delta, 500, alternative=alternative,
        )[0]

        assert (p_value < 0.01) == small

    def test_sign_flip_refines_smallest_pvalues(self) -> None:
        r'''Refined features reach below 1 / (n_permutations + 1).'''
        delta = np.ones((30, 2))
        delta[:, 1] = np.where(np.arange(30) % 2, 1.0, -1.0)

        p_values = study.sign_flip_pvalues(
            delta, 100, refine_permutations=900, refine_below=0.02,
        )

        assert p_values[0] == pytest.approx(1.0 / 1001.0)
        assert p_values[1] > 0.5

    def test_feature_statistics_handles_zero_activation(self) -> None:
        r'''Never-active features are untested with NaN effects.'''
        rng = np.random.default_rng(19921225)
        delta = np.zeros((12, 3))
        delta[:, 0] = 1.0 + 0.1 * rng.normal(size=12)
        delta[:, 1] = 0.5
        zeros = np.zeros_like(delta)
        found = _make_differences(delta, case=delta.clip(0), control=zeros)

        table = study.feature_statistics(
            found, min_active_events=3, n_bootstrap=100,
            n_permutations=500, refine_permutations=0,
        )

        assert table["tested"].tolist() == [True, True, False]
        assert np.isnan(table.loc[2, "p_value"])
        assert np.isnan(table.loc[1, "effect_size"])
        assert table.loc[0, "consistency"] == pytest.approx(1.0)
        assert table.loc[0, "diff_ci_lo"] < table.loc[0, "mean_diff"]
        assert table.loc[0, "q_value"] < 0.05

    def test_feature_statistics_uses_fixed_scale(self) -> None:
        r'''A given scale divides the mean; no test is run.'''
        found = _make_differences(np.array([[1.0], [3.0]]))

        table = study.feature_statistics(
            found, 1, scale=np.array([4.0]), test=False, n_bootstrap=0,
        )

        assert table.loc[0, "effect_size"] == pytest.approx(0.5)
        assert np.isnan(table.loc[0, "p_value"])

    def test_assign_subsets_by_year_covers_every_year(self) -> None:
        r'''The year split assigns every data year, events follow.'''
        catalog = pd.DataFrame({
            "event_id": ["a", "b", "c"],
            "start_date": pd.to_datetime(
                ["2000-02-01", "2001-02-01", "2002-02-01"],
            ),
        })

        events, years = study.assign_subsets(
            catalog, [1999, 2000, 2001, 2002], validation_years=[2001],
        )

        assert events["subset"].tolist() == [
            "discovery", "validation", "discovery",
        ]
        assert years.loc[1999] == "discovery"

    def test_assign_subsets_by_event_fraction(self) -> None:
        r'''The event split puts the requested share in validation.'''
        catalog = pd.DataFrame({
            "event_id": [f"e{i}" for i in range(10)],
            "start_date": pd.date_range("2000-01-01", periods=10),
        })

        events, years = study.assign_subsets(
            catalog, [2000], "event", 0.3,
        )

        assert (events["subset"] == "validation").sum() == 3
        assert years is None

    def test_assign_subsets_none_keeps_every_event(self) -> None:
        r'''Without a split every event is in discovery.'''
        catalog = pd.DataFrame({
            "event_id": ["a", "b"],
            "start_date": pd.to_datetime(["2000-02-01", "2001-02-01"]),
        })

        events, years = study.assign_subsets(catalog, [2000, 2001], "none")

        assert events["subset"].tolist() == ["discovery", "discovery"]
        assert years is None
        assert study.split_subsets("none") == ("discovery",)
        assert study.split_subsets("event") == study.SUBSETS

    def test_prepare_pairs_removes_leaking_days(self) -> None:
        r'''Other-year controls and discovery days leave validation.'''
        events = pd.DataFrame({
            "event_id": ["d", "v"], "year": [2000, 2001],
            "subset": ["discovery", "validation"],
        })
        pairs = pd.DataFrame({
            "set": ["maintenance", "lead1", "lead3", "lead5"],
            "event_id": ["d", "d", "v", "v"],
            "case_id": ["d1", "d2", "v1", "v2"],
            "case_date": pd.to_datetime([
                "2000-05-01", "2000-03-01", "2001-04-01", "2001-04-03",
            ]),
            "control_date": pd.to_datetime([
                "2000-06-01", "2001-01-05", "2001-06-01", "2001-08-01",
            ]),
        })
        days = pd.date_range("2000-01-01", "2001-07-31")
        years = pd.Series(["discovery", "validation"], index=[2000, 2001])

        usable, removed = study.prepare_pairs(pairs, events, years, days)

        assert usable["case_id"].tolist() == ["d1", "v1"]
        assert removed.set_index("case_id")["reason"].to_dict() == {
            "d2": "control_in_other_subset_year",
            "v2": "control_day_without_sae",
        }

    def test_prepare_pairs_keeps_days_in_one_subset(self) -> None:
        r'''A validation pair reusing a discovery day is removed.'''
        events = pd.DataFrame({
            "event_id": ["d", "v"], "year": [2000, 2000],
            "subset": ["discovery", "validation"],
        })
        pairs = pd.DataFrame({
            "set": ["maintenance", "lead1"], "event_id": ["d", "v"],
            "case_id": ["d1", "v1"],
            "case_date": pd.to_datetime(["2000-05-01", "2000-07-01"]),
            "control_date": pd.to_datetime(["2000-06-01", "2000-06-01"]),
        })

        usable, removed = study.prepare_pairs(
            pairs, events, None, pd.date_range("2000-01-01", periods=366),
        )

        assert usable["case_id"].tolist() == ["d1"]
        assert removed["reason"].tolist() == ["day_used_in_discovery"]

    def test_select_and_validate_candidates(self) -> None:
        r'''Validation scales by the discovery sd and checks the sign.'''
        stats = pd.DataFrame({
            "feature": [0, 1], "tested": [True, True],
            "q_value": [0.001, 0.001], "effect_size": [2.0, -2.0],
            "mean_diff": [1.0, -1.0], "consistency_nonzero": [1.0, 1.0],
        })
        candidates = study.select_stage_candidates(stats)
        delta = np.tile([[1.0, 1.0]], (12, 1))

        checked = study.validate_candidates(
            candidates, _make_differences(delta), np.array([0.5, 0.5]),
            n_permutations=500,
        ).set_index("feature")

        assert checked.loc[0, "validation_effect_size"] == pytest.approx(2.0)
        assert checked.loc[0, "replicated"]
        assert not checked.loc[1, "validation_sign_agrees"]
        assert not checked.loc[1, "replicated"]

    def test_stage_categories_marks_opposite_and_mixed(self) -> None:
        r'''Opposite stages and disagreeing leads are flagged.'''
        candidates = pd.DataFrame({
            "set": ["lead1", "lead3", "maintenance"],
            "feature": [7, 7, 7],
            "direction": ["positive", "negative", "negative"],
            "replicated": [False, False, True],
        })

        table = study.stage_categories(candidates, (1, 3))

        found = table.set_index("comparison")["category"].to_dict()
        assert found == {
            "lead1": "opposite", "lead3": "shared", "onset_any": "mixed",
        }

    def test_top_feature_overlap_counts_and_tail(self) -> None:
        r'''Identical rankings overlap fully with a small tail.'''
        stats = pd.DataFrame({
            "tested": [True] * 6,
            "effect_size": [3.0, 2.0, 1.0, -1.0, -2.0, -3.0],
        })

        overlap = study.top_feature_overlap(stats, stats, 2)

        assert overlap["positive"]["features"] == [0, 1]
        assert overlap["negative"]["features"] == [4, 5]
        assert overlap["positive"]["jaccard"] == 1.0
        assert overlap["positive"]["p_value"] == pytest.approx(1.0 / 15.0)
        assert overlap["rank_correlation"] == pytest.approx(1.0)

    def test_similarity_detects_shared_direction(self) -> None:
        r'''Aligned event vectors beat the sign-flip null.'''
        rng = np.random.default_rng(19921225)
        delta = np.ones((10, 4)) + 0.1 * rng.normal(size=(10, 4))

        summary, null = study.similarity_summary(
            study.cosine_matrix(delta), 500,
        )

        assert summary["mean"] > 0.9
        assert summary["p_value"] < 0.05
        assert abs(summary["null_mean"]) < 0.2
        assert null.shape == (500,)

    def test_cosine_matrix_marks_zero_vectors(self) -> None:
        r'''A zero event vector has NaN similarities.'''
        matrix = study.cosine_matrix(np.array([[1.0, 0.0], [0.0, 0.0]]))

        assert matrix[0, 0] == pytest.approx(1.0)
        assert np.isnan(matrix[1]).all()

    @pytest.mark.parametrize("sign, expected", [(1.0, 1.0), (-1.0, -1.0)])
    def test_stage_direction_cosine_sign(
            self,
            sign: float,
            expected: float,
    ) -> None:
        r'''Parallel stages give +1, opposite ones -1.'''
        rng = np.random.default_rng(19921225)
        first = _make_differences(1.0 + 0.1 * rng.normal(size=(8, 3)))
        second = dict(first, delta=sign * first["delta"])

        result = study.stage_direction_cosine(
            first, second, n_bootstrap=100, n_null=100,
        )

        assert result["cosine"] == pytest.approx(expected)
        assert result["ci_lo"] == pytest.approx(expected)
        assert result["ci_hi"] == pytest.approx(expected)

    def test_discovery_weights_skip_silent_features(self) -> None:
        r'''Features without discovery differences get weight 0.'''
        weights = study.discovery_weights(
            [{"delta": np.array([[3.0, 0.0], [4.0, 0.0]])}], 2,
        )

        np.testing.assert_allclose(weights, [1.0 / np.sqrt(12.5), 0.0])

    def test_load_daily_metric_drops_incomplete_days(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Incomplete days count as missing unless allowed.'''
        path = tmp_path / "m.npz"
        np.savez(
            path, days=np.array(["2000-01-01", "2000-01-02"],
                                dtype="datetime64[D]"),
            intensity=np.ones((2, 3)), complete=np.array([True, False]),
        )

        days, values = study.load_daily_metric(path)
        kept, _ = study.load_daily_metric(path, allow_incomplete=True)

        assert days.size == 1 and values.shape == (1, 3)
        assert kept.size == 2


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestLifecycleAnalysisErrors:
    r'''Invalid inputs and settings.'''

    @pytest.mark.parametrize(
        "extra, match",
        [
            (["--leads", "6"], "leads"),
            (["--leads", "1", "1"], "leads"),
            (["--validation-fraction", "1.5"], "validation-fraction"),
            (["--split", "event", "--validation-years", "2000"],
             "validation-years"),
            (["--split", "none", "--validation-years", "2000"],
             "validation-years"),
            (["--n-permutations", "0"], "n-permutations"),
            (["--n-bootstrap", "-1"], "n-bootstrap"),
            (["--fdr-alpha", "0"], "fdr-alpha"),
            (["--min-consistency", "1.5"], "min-consistency"),
            (["--min-effect-size", "-1"], "min-effect-size"),
        ],
    )
    def test_validate_args_rejects_invalid_settings(
            self,
            extra: list[str],
            match: str,
    ) -> None:
        r'''Invalid statistics settings raise ValueError.'''
        args = study.build_parser().parse_args(
            ["--lifecycle-dir", "run", "--sae-metrics", "m.npz", *extra],
        )

        with pytest.raises(ValueError, match=match):
            study._validate_args(args)

    def test_load_lifecycle_requires_tables(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A lifecycle directory without tables raises.'''
        with pytest.raises(FileNotFoundError, match="event_catalog"):
            study.load_lifecycle(tmp_path)

    def test_load_lifecycle_rejects_repeated_controls(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A control day serving two cases of one set raises.'''
        directory, _ = _create_study(tmp_path / "study")
        path = directory / "maintenance_matched_controls.csv"
        table = pd.read_csv(path)
        table.loc[1, "control_date"] = table.loc[0, "control_date"]
        table.to_csv(path, index=False)

        with pytest.raises(ValueError, match="repeat within set"):
            study.load_lifecycle(directory)

    def test_load_lifecycle_rejects_control_on_case_day(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A control day that is also a case day raises.'''
        directory, _ = _create_study(tmp_path / "study")
        path = directory / "onset_matched_controls.csv"
        table = pd.read_csv(path)
        table.loc[0, "control_date"] = table.loc[1, "case_date"]
        table.to_csv(path, index=False)

        with pytest.raises(ValueError, match="also case days"):
            study.load_lifecycle(directory)

    def test_load_daily_metric_rejects_non_finite(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''NaN metric values raise ValueError.'''
        path = tmp_path / "m.npz"
        np.savez(
            path, days=np.array(["2000-01-01"], dtype="datetime64[D]"),
            intensity=np.array([[np.nan]]),
        )

        with pytest.raises(ValueError, match="non-finite"):
            study.load_daily_metric(path)

    def test_assign_subsets_requires_both_subsets(self) -> None:
        r'''Validation years without events raise ValueError.'''
        catalog = pd.DataFrame({
            "event_id": ["a"],
            "start_date": pd.to_datetime(["2000-02-01"]),
        })

        with pytest.raises(ValueError, match="no validation"):
            study.assign_subsets(catalog, [2000, 2001],
                                 validation_years=[2001])

    def test_split_subsets_rejects_unknown_split(self) -> None:
        r'''An unknown split raises ValueError.'''
        with pytest.raises(ValueError, match="split must be"):
            study.split_subsets("month")

    def test_sign_flip_rejects_unknown_alternative(self) -> None:
        r'''An unknown alternative raises ValueError.'''
        with pytest.raises(ValueError, match="alternative"):
            study.sign_flip_pvalues(np.ones((2, 1)), alternative="up")


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestLifecycleAnalysisEdgeCases:
    r'''Empty and degenerate samples.'''

    def test_statistics_without_events_are_nan(self) -> None:
        r'''A set without events gives NaN statistics, no test.'''
        found = _make_differences(np.zeros((0, 2)))

        table = study.feature_statistics(found, n_bootstrap=10)

        assert not table["tested"].any()
        assert table["mean_diff"].isna().all()

    def test_validation_without_events_never_replicates(self) -> None:
        r'''Candidates without validation events stay unreplicated.'''
        candidates = pd.DataFrame({
            "feature": [0], "direction": ["positive"],
        })

        checked = study.validate_candidates(
            candidates, _make_differences(np.zeros((0, 1))),
            np.array([1.0]),
        )

        assert checked["validation_n_events"].tolist() == [0]
        assert not checked["replicated"].any()

    def test_similarity_needs_two_vectors(self) -> None:
        r'''Fewer than two non-zero vectors give a NaN summary.'''
        summary, null = study.similarity_summary(
            study.cosine_matrix(np.array([[1.0, 0.0], [0.0, 0.0]])), 10,
        )

        assert summary["n_zero_vectors"] == 1
        assert np.isnan(summary["mean"])
        assert null.size == 0

    def test_stage_direction_cosine_without_events(self) -> None:
        r'''A stage without events gives a NaN cosine.'''
        empty = _make_differences(np.zeros((0, 2)))
        filled = _make_differences(np.ones((3, 2)))

        result = study.stage_direction_cosine(empty, filled)

        assert np.isnan(result["cosine"])
