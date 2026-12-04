# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_blocking_z500_tsne.py.

Covers the sample tables read from a lifecycle dataset, the time
clusters, the region, weighting and principal components of the
anomaly, the separation metrics (kNN outside the own cluster, its
cluster permutation test, silhouette, blocked discriminant), the
openTSNE call and an end-to-end run on synthetic files, with a stub in
place of openTSNE.
'''

# System modules
import json
import sys
from pathlib import Path

# External modules
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import build_blocking_lifecycle_dataset as lifecycle
from evaluation.sae import plot_blocking_z500_tsne as tsne


SEED = 19921225
EVENT_STARTS = pd.to_datetime(
    ["2000-01-10", "2000-03-10", "2000-05-10", "2000-07-10"],
)
EVENT_DAYS = 7
LATITUDE = np.array([25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0])
LONGITUDE = np.arange(36) * 10.0
# Maintenance days, their controls and transition days of 4 events.
N_CASES = 4 * 3
N_TRANSITION = 4 * 9


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_labels() -> pd.DataFrame:
    r'''Lifecycle labels of four 7-day events, Day -5 to +6.'''
    rows = []
    for start in EVENT_STARTS:
        event_id = f"E{start:%Y%m%d}"
        for offset in range(-lifecycle.PRE_ONSET_DAYS, EVENT_DAYS):
            phase = lifecycle._phase_names(np.array([offset]), EVENT_DAYS)[0]
            case = ""
            if phase == "maintenance":
                case = f"{event_id}_day{offset}"
            elif offset in (-1, -3, -5):
                case = f"{event_id}_lead{-offset}"
            rows.append({
                "event_id": event_id,
                "date": start + pd.Timedelta(days=offset),
                "relative_day": offset,
                "phase": phase,
                "phase_available": True,
                "case_id": case,
            })
    return pd.DataFrame(rows)


def _make_controls(labels: pd.DataFrame) -> pd.DataFrame:
    r'''One control per maintenance case, 30 days after it.'''
    cases = labels[labels["phase"] == "maintenance"]
    dates = pd.DatetimeIndex(cases["date"]) + pd.Timedelta(days=30)
    return pd.DataFrame({
        "case_id": cases["case_id"].to_numpy(),
        "event_id": cases["event_id"].to_numpy(),
        "case_date": cases["date"].to_numpy(),
        "relative_day": cases["relative_day"].to_numpy(),
        "control_id": [f"maintenance_{date:%Y%m%d}" for date in dates],
        "control_rank": 1,
        "control_date": dates,
        "match_rule": "calendar",
        "calendar_distance_days": 30,
    })


def _make_field(n_times: int = 2) -> xr.DataArray:
    r'''Random (time, latitude, longitude) field on the test grid.'''
    rng = np.random.default_rng(seed=SEED)
    values = rng.normal(size=(n_times, LATITUDE.size, LONGITUDE.size))
    return xr.DataArray(
        values.astype(np.float32),
        dims=("time", "latitude", "longitude"),
        coords={
            "time": pd.date_range("2000-01-01", periods=n_times),
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
        },
    )


def _create_z500(
        tmp_path: Path,
        labels: pd.DataFrame | None = None,
        drop: pd.Timestamp | None = None,
) -> Path:
    r'''Daily Z500 of 2000 in gpm, raised in 55-85 N, 0-60 E on the
    maintenance days of ``labels``; ``drop`` leaves one day out.'''
    times = pd.date_range("2000-01-01", "2000-12-31", freq="D")
    if drop is not None:
        times = times[times != drop]
    rng = np.random.default_rng(seed=SEED)
    values = 5500.0 + rng.normal(
        scale=5.0, size=(times.size, LATITUDE.size, LONGITUDE.size),
    )
    if labels is not None:
        days = labels.loc[labels["phase"] == "maintenance", "date"]
        box = (LATITUDE[:, None] >= 55.0) & (LONGITUDE[None, :] <= 60.0)
        values[times.isin(days)] += 150.0 * box
    path = tmp_path / "z500.nc"
    xr.Dataset(
        {"geopotential": (("time", "latitude", "longitude"),
                          values.astype(np.float32))},
        coords={"time": times, "latitude": LATITUDE,
                "longitude": LONGITUDE},
    ).to_netcdf(path)
    return path


def _create_climatology(tmp_path: Path) -> Path:
    r'''Constant 5500 gpm day-of-year climatology on the test grid.'''
    path = tmp_path / "climatology.nc"
    values = np.full((366, LATITUDE.size, LONGITUDE.size), 5500.0)
    xr.Dataset(
        {"geopotential": (("dayofyear", "latitude", "longitude"),
                          values.astype(np.float32))},
        coords={"dayofyear": np.arange(1, 367), "latitude": LATITUDE,
                "longitude": LONGITUDE},
    ).to_netcdf(path)
    return path


def _create_dataset(tmp_path: Path, z500_path: Path) -> Path:
    r'''Lifecycle run directory: summary, labels and controls.'''
    labels = _make_labels()
    run_dir = tmp_path / "lifecycle" / "train_20000101_20001231_event5d"
    run_dir.mkdir(parents=True)
    labels.to_csv(run_dir / tsne.LABELS_FILE, index=False)
    _make_controls(labels).to_csv(run_dir / tsne.CONTROLS_FILE,
                                  index=False)
    summary = {
        "arguments": {
            "input": str(z500_path), "variable": "geopotential",
            "level": 500.0, "z500_units": "gpm",
            "incomplete_days": "error", "buffer_days": 7,
        },
        "training_period": ["2000-01-01", "2000-12-31"],
    }
    (run_dir / tsne.SUMMARY_FILE).write_text(json.dumps(summary))
    return run_dir


def _make_settings(path: Path) -> dict:
    r'''Z500 reading rules of the synthetic store.'''
    return {
        "input": str(path), "variable": "geopotential", "level": 500.0,
        "z500_units": "gpm", "incomplete_days": "error",
    }


def _build_tsne_stub(calls: list) -> type:
    r'''openTSNE stand-in that records its settings and embeds by the
    first two inputs.'''

    class _TsneStub:
        def __init__(self, **settings: object) -> None:
            calls.append(settings)

        def fit(self, points: np.ndarray) -> np.ndarray:
            return np.asarray(points)[:, :2].copy()

    return _TsneStub


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestTsneFunctional:
    r'''End-to-end run on synthetic lifecycle files.'''

    def test_main_writes_tables_embeddings_and_figures(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''main writes every output and separates the raised days.'''
        calls: list = []
        monkeypatch.setattr(
            tsne, "_load_tsne", lambda: _build_tsne_stub(calls),
        )
        dataset_dir = _create_dataset(
            tmp_path, _create_z500(tmp_path, _make_labels()),
        )
        climatology = _create_climatology(tmp_path)

        run_dir = tsne.main([
            "--dataset-dir", str(dataset_dir),
            "--climatology-input", str(climatology),
            "--output-dir", str(tmp_path / "out"),
            "--n-pcs", "4", "--perplexities", "2",
            "--reference-perplexity", "2", "--n-seeds", "2",
            "--k-neighbours", "3", "--n-permutations", "20",
            "--n-folds", "2", "--dpi", "40",
        ])
        tsne.plt.close("all")

        names = {path.name for path in run_dir.iterdir()}
        assert {
            "samples.csv", "transition_samples.csv", "embeddings.npz",
            "metrics.csv", "run_parameters.json", "class_embeddings.png",
            "month_embedding.png", "event_embedding.png",
            "one_per_event_embedding.png", "transition_embedding.png",
        }.issubset(names)
        metrics = pd.read_csv(run_dir / "metrics.csv")
        assert metrics["space"].tolist() == [
            "pca4", "pca2", "tsne", "tsne", "pca4", "tsne",
        ]
        assert metrics.loc[0, "knn_balanced_accuracy"] == pytest.approx(1.0)
        assert metrics.loc[0, "lda_balanced_accuracy"] == pytest.approx(1.0)
        assert len(calls) == 4
        assert {call["perplexity"] for call in calls} == {2.0}
        samples = pd.read_csv(run_dir / "samples.csv")
        assert samples["sample_class"].value_counts().to_dict() == {
            "blocking": N_CASES, "non_blocking": N_CASES,
        }
        assert int(samples["one_per_event"].sum()) == 8
        transition = pd.read_csv(run_dir / "transition_samples.csv")
        assert len(transition) == N_TRANSITION
        parameters = json.loads(
            (run_dir / "run_parameters.json").read_text(),
        )
        assert parameters["counts"]["blocking_events"] == 4
        assert parameters["grid"]["n_points"] == 50


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestTsneUnittest:
    r'''Isolated tests of the tables, field and metric helpers.'''

    def test_build_samples_orders_both_classes_by_date(self) -> None:
        r'''build_samples keeps maintenance cases and controls by date.'''
        labels = _make_labels()

        samples = tsne.build_samples(labels, _make_controls(labels))

        assert samples["sample_class"].value_counts().to_dict() == {
            "blocking": N_CASES, "non_blocking": N_CASES,
        }
        assert samples["date"].is_monotonic_increasing
        blocking = samples[samples["sample_class"] == "blocking"]
        assert blocking["control_id"].eq("").all()
        assert blocking["case_id"].str.contains("_day").all()
        assert samples["month"].iloc[0] == 1

    def test_build_transition_samples_drops_used_days(self) -> None:
        r'''build_transition_samples leaves out days already sampled.'''
        labels = _make_labels()
        used = labels.loc[labels["phase"] == "onset", "date"].iloc[:1]

        transition = tsne.build_transition_samples(labels, used)

        assert len(transition) == N_TRANSITION - 1
        assert set(transition["phase"]) == set(tsne.TRANSITION_PHASES)

    def test_build_transition_samples_keeps_shared_day_once(self) -> None:
        r'''A day in the windows of two events is one transition day.'''
        labels = _make_labels()
        shared = labels.iloc[[0]].assign(event_id="E_other")

        transition = tsne.build_transition_samples(
            pd.concat([labels, shared], ignore_index=True), [],
        )

        assert transition["date"].is_unique
        assert len(transition) == N_TRANSITION

    def test_assign_time_clusters_splits_on_gaps(self) -> None:
        r'''A gap longer than gap_days starts a new cluster.'''
        dates = pd.to_datetime(["2000-01-01", "2000-01-06", "2000-01-12"])

        clusters = tsne.assign_time_clusters(dates, 5)

        np.testing.assert_array_equal(clusters, [0, 0, 1])

    def test_select_region_crosses_greenwich(self) -> None:
        r'''select_region keeps 30 W-60 E, sorted in -180-180.'''
        box = tsne.select_region(_make_field(), (-30.0, 60.0, 30.0, 80.0))

        np.testing.assert_allclose(
            box["longitude"].values, np.arange(-30.0, 61.0, 10.0),
        )
        np.testing.assert_allclose(
            box["latitude"].values, [35.0, 45.0, 55.0, 65.0, 75.0],
        )

    def test_weighted_matrix_scales_by_sqrt_cosine(self) -> None:
        r'''weighted_matrix multiplies each row by sqrt(cos(lat)).'''
        field = xr.DataArray(
            np.ones((2, 2, 3)), dims=("time", "latitude", "longitude"),
            coords={"latitude": [0.0, 60.0],
                    "longitude": [0.0, 10.0, 20.0]},
        )

        matrix = tsne.weighted_matrix(field)

        assert matrix.shape == (2, 6)
        np.testing.assert_allclose(
            matrix[0], [1.0, 1.0, 1.0] + [np.sqrt(0.5)] * 3,
        )

    def test_fit_pca_reconstructs_rows(self) -> None:
        r'''All components reconstruct the rows and are orthonormal.'''
        rng = np.random.default_rng(seed=SEED)
        matrix = rng.normal(size=(20, 5))

        basis = tsne.fit_pca(matrix, 5)
        scores = basis.project(matrix)

        np.testing.assert_allclose(
            scores @ basis.components + basis.mean, matrix, atol=1e-10,
        )
        np.testing.assert_allclose(
            basis.components @ basis.components.T, np.eye(5), atol=1e-10,
        )
        assert basis.explained_variance_ratio.sum() == pytest.approx(1.0)

    def test_fit_pca_makes_largest_loading_positive(self) -> None:
        r'''The largest loading of every component is positive.'''
        rng = np.random.default_rng(seed=SEED)

        basis = tsne.fit_pca(-np.abs(rng.normal(size=(10, 4))), 3)

        largest = np.abs(basis.components).argmax(axis=1)
        assert (basis.components[np.arange(3), largest] > 0).all()

    def test_neighbour_indices_skip_own_cluster(self) -> None:
        r'''Neighbours are the nearest days of other clusters.'''
        points = np.array([[0.0], [0.1], [5.0], [5.1]])

        neighbours = tsne.neighbour_indices(
            points, np.array([0, 0, 1, 1]), 1,
        )

        np.testing.assert_array_equal(neighbours.ravel(), [2, 2, 1, 1])

    def test_knn_permutation_test_flags_separated_classes(self) -> None:
        r'''Separated classes score 1 against a null near 0.5.'''
        rng = np.random.default_rng(seed=SEED)
        points = np.concatenate([
            rng.normal(0.0, 1.0, size=(40, 2)),
            rng.normal(8.0, 1.0, size=(40, 2)),
        ])
        labels = np.repeat([False, True], 40)
        clusters = np.arange(80)
        neighbours = tsne.neighbour_indices(points, clusters, 5)

        observed, null, p_value = tsne.knn_permutation_test(
            neighbours, labels, clusters, 200,
            np.random.default_rng(seed=SEED),
        )

        assert observed == pytest.approx(1.0)
        assert null.mean() == pytest.approx(0.5, abs=0.1)
        assert p_value == pytest.approx(1.0 / 201.0)

    def test_silhouette_matches_hand_computation(self) -> None:
        r'''silhouette averages (b - a) / max(a, b) over the days.'''
        value = tsne.silhouette(
            np.array([[0.0], [1.0], [10.0], [11.0]]),
            np.array([True, True, False, False]),
        )

        expected = (2.0 * 9.5 / 10.5 + 2.0 * 8.5 / 9.5) / 4.0
        assert value == pytest.approx(expected)

    def test_lda_cross_validated_separates_shifted_classes(self) -> None:
        r'''Shifted Gaussian classes are classified almost perfectly.'''
        rng = np.random.default_rng(seed=SEED)
        labels = np.tile([False, True], 30)
        points = rng.normal(size=(60, 3)) + 4.0 * labels[:, None]

        score = tsne.lda_cross_validated(points, labels, np.arange(60), 5)

        assert score > 0.95

    def test_run_tsne_passes_settings_to_opentsne(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''run_tsne asks openTSNE for a seeded 2-D PCA-started run.'''
        calls: list = []
        monkeypatch.setattr(
            tsne, "_load_tsne", lambda: _build_tsne_stub(calls),
        )
        points = np.arange(20.0).reshape(10, 2)

        embedding = tsne.run_tsne(points, 30.0, 7, 2)

        np.testing.assert_allclose(embedding, points)
        assert calls == [{
            "n_components": 2, "perplexity": 3.0,
            "initialization": "pca", "metric": "euclidean", "n_jobs": 2,
            "random_state": 7, "verbose": False,
        }]

    def test_usable_k_lowers_to_an_odd_count(self) -> None:
        r'''usable_k stays below the days outside a cluster, odd.'''
        assert tsne.usable_k(15, np.array([0, 0, 1, 1])) == 1
        assert tsne.usable_k(15, np.array([0, 0, 1, 1, 2])) == 3

    def test_select_one_per_event_takes_middle_day_and_control(
            self,
    ) -> None:
        r'''One middle maintenance day per event and its control.'''
        labels = _make_labels()
        samples = tsne.build_samples(labels, _make_controls(labels))

        chosen = samples.iloc[tsne.select_one_per_event(samples)]

        assert len(chosen) == 8
        blocking = chosen[chosen["sample_class"] == "blocking"]
        assert blocking["relative_day"].tolist() == [3, 3, 3, 3]
        controls = chosen[chosen["sample_class"] == "non_blocking"]
        assert set(controls["case_id"]) == set(blocking["case_id"])

    def test_resolve_dataset_dir_finds_the_only_run(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Without a directory, the only run under the root is used.'''
        run_dir = tmp_path / "train_x"
        run_dir.mkdir()
        (run_dir / tsne.SUMMARY_FILE).write_text("{}")

        assert tsne.resolve_dataset_dir(None, tmp_path) == run_dir

    def test_load_dataset_keeps_empty_case_ids(
            self,
            tmp_path: Path,
    ) -> None:
        r'''load_dataset parses dates and keeps empty ids as "".'''
        dataset_dir = _create_dataset(tmp_path, tmp_path / "z500.nc")

        summary, labels, controls = tsne.load_dataset(dataset_dir)

        assert summary["arguments"]["variable"] == "geopotential"
        assert (labels["case_id"] == "").any()
        assert pd.api.types.is_datetime64_any_dtype(labels["date"])
        assert len(controls) == N_CASES


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestTsneErrors:
    r'''Invalid inputs and settings.'''

    def test_build_samples_rejects_shared_day(self) -> None:
        r'''A control on a maintenance day is rejected.'''
        labels = _make_labels()
        controls = _make_controls(labels)
        controls.loc[0, "control_date"] = labels.loc[
            labels["phase"] == "maintenance", "date"
        ].iloc[0]

        with pytest.raises(ValueError, match="used twice"):
            tsne.build_samples(labels, controls)

    def test_build_samples_rejects_missing_controls(self) -> None:
        r'''A dataset without controls is rejected.'''
        labels = _make_labels()

        with pytest.raises(ValueError, match="both classes"):
            tsne.build_samples(labels, _make_controls(labels).iloc[:0])

    def test_cluster_purity_rejects_mixed_cluster(self) -> None:
        r'''A time cluster holding both classes is rejected.'''
        with pytest.raises(ValueError, match="mix blocking"):
            tsne._validate_cluster_purity(
                np.array([0, 0]), np.array([True, False]),
            )

    def test_neighbour_indices_rejects_too_many_neighbours(self) -> None:
        r'''k above the days outside a cluster is rejected.'''
        with pytest.raises(ValueError, match="neighbours outside"):
            tsne.neighbour_indices(np.zeros((3, 1)), np.array([0, 0, 1]), 2)

    def test_lda_rejects_fold_without_a_class(self) -> None:
        r'''A training set of one class is rejected.'''
        with pytest.raises(ValueError, match="leaves one class"):
            tsne.lda_cross_validated(
                np.arange(4.0)[:, None],
                np.array([False, False, True, True]), np.arange(4), 2,
            )

    def test_select_region_rejects_empty_box(self) -> None:
        r'''A box between grid longitudes is rejected.'''
        with pytest.raises(ValueError, match="no grid point"):
            tsne.select_region(_make_field(), (101.0, 109.0, 30.0, 80.0))

    def test_weighted_matrix_rejects_nan(self) -> None:
        r'''A field with NaN is rejected.'''
        field = _make_field()
        field[0, 0, 0] = np.nan

        with pytest.raises(ValueError, match="non-finite"):
            tsne.weighted_matrix(field)

    def test_load_daily_anomaly_rejects_missing_day(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A day absent from the store is rejected.'''
        path = _create_z500(tmp_path, drop=pd.Timestamp("2000-06-01"))
        climatology = xr.DataArray(
            np.full((366, LATITUDE.size, LONGITUDE.size), 5500.0),
            dims=("dayofyear", "latitude", "longitude"),
            coords={"dayofyear": np.arange(1, 367), "latitude": LATITUDE,
                    "longitude": LONGITUDE},
        )

        with pytest.raises(ValueError, match="missing from"):
            tsne.load_daily_anomaly(
                pd.to_datetime(["2000-05-31", "2000-06-01"]),
                _make_settings(path), climatology,
            )

    def test_resolve_dataset_dir_rejects_several_runs(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Several runs under the root need --dataset-dir.'''
        for name in ("a", "b"):
            (tmp_path / name).mkdir()
            (tmp_path / name / tsne.SUMMARY_FILE).write_text("{}")

        with pytest.raises(ValueError, match="Several"):
            tsne.resolve_dataset_dir(None, tmp_path)

    def test_resolve_dataset_dir_rejects_empty_root(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A root without any run is rejected.'''
        with pytest.raises(FileNotFoundError, match="No lifecycle"):
            tsne.resolve_dataset_dir(None, tmp_path)

    def test_main_rejects_even_neighbours(self) -> None:
        r'''An even --k-neighbours is rejected before any reading.'''
        with pytest.raises(ValueError, match="odd"):
            tsne.main(["--k-neighbours", "4"])

    def test_load_tsne_reports_missing_opentsne(
            self,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Without openTSNE the error names the package to install.'''
        monkeypatch.setitem(sys.modules, "openTSNE", None)

        with pytest.raises(ImportError, match="pip install openTSNE"):
            tsne._load_tsne()


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestTsneEdgeCases:
    r'''Boundary sizes of the metric and embedding helpers.'''

    def test_effective_perplexity_caps_at_a_third(self) -> None:
        r'''Perplexity is lowered to (n - 1) / 3.'''
        assert tsne.effective_perplexity(30.0, 10) == pytest.approx(3.0)

    def test_effective_perplexity_rejects_three_points(self) -> None:
        r'''Three points are too few for t-SNE.'''
        with pytest.raises(ValueError, match="at least 4"):
            tsne.effective_perplexity(30.0, 3)

    def test_fit_pca_caps_components_at_the_shape(self) -> None:
        r'''More components than rows are capped.'''
        assert tsne.fit_pca(np.eye(3), 10).n_components == 3

    def test_assign_time_clusters_of_no_day(self) -> None:
        r'''No day gives no cluster.'''
        assert tsne.assign_time_clusters([], 5).size == 0

    def test_silhouette_scores_a_lone_day_zero(self) -> None:
        r'''A day alone in its class scores 0.'''
        value = tsne.silhouette(
            np.array([[0.0], [5.0], [6.0]]), np.array([True, False, False]),
        )

        assert value == pytest.approx((0.0 + 0.8 + 5.0 / 6.0) / 3.0)

    def test_can_embed_needs_both_classes(self) -> None:
        r'''A subset of one class cannot be scored.'''
        assert not tsne._can_embed(np.ones(5, dtype=bool))
        assert tsne._can_embed(np.array([True, False, True, False]))
