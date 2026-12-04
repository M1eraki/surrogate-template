# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_swap_onset_z500_tsne.py.

Covers the reading of onset swap runs, the lead days and anomalies of
every source, the flipped days, the nearest training days, percentiles
and residual shares, the paired shifts and summaries, and an
end-to-end run on synthetic lifecycle datasets and swap runs, with a
stub in place of openTSNE.
'''

# System modules
import argparse
import dataclasses
import json
from pathlib import Path

# External modules
from matplotlib.collections import PathCollection
import numpy as np
import pandas as pd
import pytest
import xarray as xr

# Internal modules
from evaluation.sae import plot_swap_onset_z500_tsne as swap
from tests import test_plot_all_days_z500_tsne as alldays_test
from tests import test_plot_blocking_z500_tsne as base


SEED = base.SEED
LATITUDE = base.LATITUDE
LONGITUDE = base.LONGITUDE
SETTINGS = [
    {"source": "swap,gamma=0.1", "gamma": 0.1, "zeroed": True},
    {"source": "swap,gamma=0.2", "gamma": 0.2, "zeroed": True},
]
SWAP_INITS = pd.to_datetime(["2000-09-01", "2000-10-01"])
# Lead days 0 ... 3 in the files, 1 ... 3 used.
N_LEADS = 4
N_SOURCES = 2 + len(SETTINGS)


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _EmbeddingStub(np.ndarray):
    r'''TSNEEmbedding stand-in: new points go to their first inputs.'''

    def transform(self, points: np.ndarray) -> np.ndarray:
        r'''First two inputs of every new point.'''
        return np.asarray(points)[:, :2].copy()


class _RefusingForecaster:
    r'''Model stand-in that fails if used: the cache must serve.'''

    def __init__(self, run: object) -> None:
        raise AssertionError("No forecast was expected.")


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _build_tsne_stub(calls: list) -> type:
    r'''openTSNE stand-in that records its settings and embeds by the
    first two inputs.'''

    class _TsneStub:
        def __init__(self, **settings: object) -> None:
            calls.append(settings)

        def fit(self, points: np.ndarray) -> np.ndarray:
            return np.asarray(points)[:, :2].copy().view(_EmbeddingStub)

    return _TsneStub


def _build_forecaster(calls: list) -> type:
    r'''Model stand-in: Z500 raised in 55-85 N, 0-60 E by 1000 gamma,
    recording every (initial time, gamma) it forecasts.'''

    class _ForecasterStub:
        def __init__(self, run: object) -> None:
            self.run = run

        def __enter__(self) -> "_ForecasterStub":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def forecast(self, init: pd.Timestamp,
                     gamma: float) -> xr.DataArray:
            calls.append((pd.Timestamp(init), float(gamma)))
            box = (LATITUDE[:, None] >= 55.0) & (LONGITUDE[None, :] <= 60.0)
            values = 5500.0 + 1000.0 * gamma * np.broadcast_to(
                box, (N_LEADS, *box.shape),
            )
            return xr.DataArray(
                values, dims=("time", "latitude", "longitude"),
                coords={"time": pd.date_range(init, periods=N_LEADS),
                        "latitude": LATITUDE, "longitude": LONGITUDE},
            )

    return _ForecasterStub


def _main_arguments(tmp_path: Path, *extra: str) -> list[str]:
    r'''Synthetic datasets and two swap runs, and the command line of
    main on them.'''
    z500 = base._create_z500(tmp_path, base._make_labels())
    climatology = base._create_climatology(tmp_path)
    reference_dir = base._create_dataset(tmp_path / "reference", z500)
    test_dir = base._create_dataset(tmp_path / "test", z500)
    runs = [
        _create_swap_run(tmp_path, "from_non_blocking", "non_blocking",
                         test_dir),
        _create_swap_run(tmp_path, "from_blocking", "blocking", test_dir),
    ]
    return [
        "--swap-dirs", *[str(path) for path in runs],
        "--reference-dir", str(reference_dir),
        "--climatology-input", str(climatology),
        "--output-dir", str(tmp_path / "out"),
        "--n-pcs", "4", "--k-neighbours", "3", "--dpi", "40", *extra,
    ]


def _load_run(tmp_path: Path, group: str = "non_blocking") -> object:
    r'''A loaded synthetic swap run.'''
    return swap.load_swap_run(
        _create_swap_run(tmp_path, "run", group, tmp_path),
    )


def _create_swap_run(
        tmp_path: Path,
        name: str,
        group: str,
        lifecycle_dir: Path,
) -> Path:
    r'''Onset swap run of two initial times and two gammas.

    From non-blocking days only ``swap,gamma=0.2`` blocks (raised Z500
    in 55-85 N, 0-60 E at leads >= 1); from blocking events ERA5 and
    the original forecast block and the swaps do not.
    '''
    run_dir = tmp_path / "swaps" / name
    run_dir.mkdir(parents=True)
    sources = ["analysis", "original"] + [s["source"] for s in SETTINGS]
    blocked = (
        {"swap,gamma=0.2"}
        if group == "non_blocking"
        else {"analysis", "original"}
    )
    rng = np.random.default_rng(seed=SEED)
    box = (LATITUDE[:, None] >= 55.0) & (LONGITUDE[None, :] <= 60.0)
    shape = (SWAP_INITS.size, N_LEADS, LATITUDE.size, LONGITUDE.size)
    data, rows = {}, []
    for source in sources:
        values = 5500.0 + rng.normal(scale=5.0, size=shape)
        if source in blocked:
            values[:, 1:] += 150.0 * box
        data[source] = (("init", "lead", "latitude", "longitude"),
                        values.astype(np.float32))
        for init in SWAP_INITS:
            for lead in range(N_LEADS):
                rows.append({
                    "init_date": init, "source": source,
                    "lead_days": lead,
                    "european_blocking_day": source in blocked and lead > 0,
                })
    xr.Dataset(data, coords={
        "init": SWAP_INITS, "lead": np.arange(N_LEADS),
        "latitude": LATITUDE, "longitude": LONGITUDE,
    }).to_netcdf(run_dir / swap.FIELDS_FILE)
    pd.DataFrame(rows).to_csv(run_dir / swap.DIAGNOSTICS_FILE, index=False)
    _write_parameters(run_dir, {
        "init_group": group, "lead_sampling": "daily-mean",
        "lifecycle_dir": str(lifecycle_dir),
    })
    return run_dir


def _write_parameters(
        run_dir: Path,
        arguments: dict,
        settings: list | None = None,
) -> None:
    r'''run_parameters.json of a swap run.'''
    parameters = {
        "settings": SETTINGS if settings is None else settings,
        "inits": [f"{day:%Y-%m-%d}" for day in SWAP_INITS],
        "arguments": arguments,
    }
    (run_dir / swap.PARAMETERS_FILE).write_text(json.dumps(parameters))


def _make_climatology() -> xr.DataArray:
    r'''Constant 5500 gpm climatology on the test grid.'''
    return xr.DataArray(
        np.full((366, LATITUDE.size, LONGITUDE.size), 5500.0),
        dims=("dayofyear", "latitude", "longitude"),
        coords={"dayofyear": np.arange(1, 367), "latitude": LATITUDE,
                "longitude": LONGITUDE},
    )


def _make_reference(
        kind: str = "lifecycle",
        threshold: float = 0.5,
) -> object:
    r'''Four training days, the first blocking, embedded by their
    principal components.'''
    matrix = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [9.0, 9.0]])
    basis = swap.tsne.fit_pca(matrix, 2)
    scores = basis.project(matrix)
    return swap.Reference(
        Path("reference"), [], pd.DataFrame(),
        np.array([True, False, False, False]), basis, scores,
        scores.view(_EmbeddingStub), scores, pd.DataFrame(),
        np.zeros((0, 2)), np.ones(4), np.zeros(4), {},
        kind=kind, threshold=threshold,
        lifecycle_class=np.array(["blocking", "", "non_blocking", ""],
                                 dtype=object),
    )


def _make_points() -> pd.DataFrame:
    r'''Original and one swap forecast at two leads of one start.'''
    share = [0.2, 0.2, 0.8, 0.4]
    return pd.DataFrame({
        "run": "r", "group": "non_blocking",
        "init_date": pd.Timestamp("2000-01-01"),
        "source": ["original", "original", "swap,gamma=1",
                   "swap,gamma=1"],
        "gamma": [np.nan, np.nan, 1.0, 1.0],
        "lead": [1, 2, 1, 2],
        "tm_blocking": [False, False, True, False],
        "flip": ["", "", "induced", ""],
        "blocking_share": share,
        "knn_class": ["non_blocking", "non_blocking", "blocking",
                      "non_blocking"],
        "blocking_share_2d": share,
        "nn_percentile": [50.0, 50.0, 99.0, 60.0],
    })


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestSwapTsneFunctional:
    r'''End-to-end run on synthetic datasets and swap runs.'''

    def test_main_places_flipped_days_in_their_target_cloud(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Induced days land with blocking, suppressed ones without.'''
        calls: list = []
        monkeypatch.setattr(
            swap.tsne, "_load_tsne", lambda: _build_tsne_stub(calls),
        )

        run_dir = swap.main(_main_arguments(tmp_path))
        swap.plt.close("all")

        names = {path.name for path in run_dir.iterdir()}
        assert {
            "reference_points.csv", "background_points.csv",
            "test_points.csv", "test_period_points.csv",
            "paired_shifts.csv", "summary.csv", "embedding.npz",
            "run_parameters.json", "projection_by_gamma.png",
            "positive_controls.png", "blocking_share.png",
            "nearest_distance.png",
        }.issubset(names)
        assert len(calls) == 1
        assert calls[0]["perplexity"] == pytest.approx(23.0 / 3.0)
        points = pd.read_csv(run_dir / "test_points.csv",
                             keep_default_na=False)
        assert len(points) == 2 * N_SOURCES * SWAP_INITS.size * 3
        assert points["flip"].value_counts().to_dict() == {
            "": 30, "suppressed": 12, "induced": 6,
        }
        summary = pd.read_csv(run_dir / "summary.csv").set_index(
            ["run", "source"],
        )
        induced = summary.loc[("from_non_blocking", "swap,gamma=0.2")]
        assert induced["n_flipped_days"] == 6
        assert induced["flipped_share_in_target_cloud"] == pytest.approx(1.0)
        assert induced["mean_shift_vs_original"] > 0.5
        suppressed = summary.loc[("from_blocking", "swap,gamma=0.1")]
        assert suppressed["n_flipped_days"] == 6
        assert suppressed["flipped_share_in_target_cloud"] == (
            pytest.approx(1.0)
        )
        assert suppressed["mean_shift_vs_original"] < -0.5
        period = summary.loc[swap.PERIOD_RUN]
        np.testing.assert_allclose(period["share_in_own_cloud"], 1.0)

    def test_main_on_all_days_writes_an_alldays_run(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--reference all-days places the days on every training day.'''
        monkeypatch.setattr(
            swap.tsne, "_load_tsne", lambda: _build_tsne_stub([]),
        )
        monkeypatch.setattr(swap.composites, "detect_blocking",
                            alldays_test._build_detector([]))

        run_dir = swap.main(_main_arguments(
            tmp_path, "--reference", "all-days", "--exclusion-days", "2",
        ))
        swap.plt.close("all")

        assert run_dir.name.endswith(swap.ALL_DAYS_SUFFIX)
        assert (run_dir / "projection_by_gamma.png").is_file()
        reference = pd.read_csv(run_dir / "reference_points.csv")
        assert len(reference) == 366
        assert int(reference["tm_blocking"].sum()) == base.N_CASES
        parameters = json.loads(
            (run_dir / "run_parameters.json").read_text(),
        )
        assert parameters["reference_kind"] == "all_days"
        assert parameters["blocking_cloud_threshold"] == pytest.approx(
            base.N_CASES / 366.0,
        )
        summary = pd.read_csv(run_dir / "summary.csv").set_index(
            ["run", "source"],
        )
        for key in (("from_non_blocking", "swap,gamma=0.2"),
                    ("from_blocking", "swap,gamma=0.1")):
            assert summary.loc[key, "flipped_share_in_target_cloud"] == (
                pytest.approx(1.0)
            )
        np.testing.assert_allclose(
            summary.loc[swap.PERIOD_RUN, "share_in_own_cloud"], 1.0,
        )

    def test_main_draws_one_sweep_figure_per_initial_time(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--sweep-gammas forecasts only gammas the runs lack.'''
        monkeypatch.setattr(
            swap.tsne, "_load_tsne", lambda: _build_tsne_stub([]),
        )
        calls: list = []
        monkeypatch.setattr(swap, "_ModelForecaster",
                            _build_forecaster(calls))

        run_dir = swap.main(_main_arguments(
            tmp_path, "--sweep-gammas", "0.1", "0.3", "--sweep-lead", "3",
        ))
        swap.plt.close("all")

        assert len(calls) == 2 * SWAP_INITS.size
        assert {gamma for _, gamma in calls} == {0.3}
        for name in ("from_non_blocking", "from_blocking"):
            target = run_dir / "gamma_sweep" / name
            points = pd.read_csv(target / "sweep_points.csv")
            assert len(points) == 4 * SWAP_INITS.size * 3
            assert {"flip", "original_tm_blocking"}.issubset(points.columns)
            assert {
                f"init_{day:%Y-%m-%d}_lead3.png" for day in SWAP_INITS
            }.issubset({path.name for path in target.iterdir()})


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestSwapTsneUnittest:
    r'''Isolated tests of the run reading and the measures.'''

    def test_load_swap_run_reads_settings_and_fields(
            self,
            tmp_path: Path,
    ) -> None:
        r'''load_swap_run keeps the gammas and the five sources.'''
        path = _create_swap_run(tmp_path, "run", "blocking", tmp_path)

        run = swap.load_swap_run(path)

        assert run.group == "blocking"
        assert run.name == "run"
        assert run.settings["gamma"].tolist() == [0.1, 0.2]
        assert set(run.fields.data_vars) == {
            "analysis", "original", "swap,gamma=0.1", "swap,gamma=0.2",
        }

    def test_swap_fields_drops_lead_zero_and_nonfinite_days(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Lead 0 and a blown-up day are left out, gammas attached.'''
        run = swap.load_swap_run(
            _create_swap_run(tmp_path, "run", "non_blocking", tmp_path),
        )
        run.fields["swap,gamma=0.1"][0, 2] = np.nan

        table, matrix = swap.swap_fields(
            run, _make_climatology(), (-30.0, 60.0, 30.0, 80.0),
        )

        assert len(table) == N_SOURCES * SWAP_INITS.size * 3 - 1
        assert matrix.shape == (len(table), 50)
        assert table["lead"].min() == 1
        swapped = table[table["source"] == "swap,gamma=0.2"]
        assert swapped["tm_blocking"].all()
        assert swapped["gamma"].eq(0.2).all()
        assert table.loc[table["source"] == "original", "gamma"].isna().all()

    def test_mark_flips_needs_the_original_at_the_same_lead(self) -> None:
        r'''A suppressed day needs a blocking original at its lead.'''
        table = pd.DataFrame({
            "run": "r", "group": "blocking",
            "init_date": pd.Timestamp("2000-01-01"),
            "lead": [1, 1, 2],
            "source": ["original", "swap,gamma=1", "swap,gamma=1"],
            "tm_blocking": [True, False, False],
        })

        flips = swap.mark_flips(table)["flip"].tolist()

        assert flips == ["", "suppressed", ""]

    def test_mark_flips_reads_sweep_sources(self) -> None:
        r'''A sweep gamma turned blocking from a non-blocking start.'''
        table = pd.DataFrame({
            "run": "r", "group": "non_blocking",
            "init_date": pd.Timestamp("2000-01-01"), "lead": 1,
            "source": ["analysis", "original", "gamma=0.1", "gamma=0.3"],
            "tm_blocking": [True, False, False, True],
        })

        flips = swap.mark_flips(table)["flip"].tolist()

        assert flips == ["", "", "", "induced"]

    def test_reference_neighbours_are_sorted_by_distance(self) -> None:
        r'''Neighbours come nearest first with their distances.'''
        indices, distances = swap.reference_neighbours(
            np.array([[0.0], [1.0], [10.0]]), np.array([[0.2], [9.0]]), 2,
        )

        np.testing.assert_array_equal(indices, [[0, 1], [2, 1]])
        np.testing.assert_allclose(distances, [[0.2, 0.8], [1.0, 8.0]])

    def test_percentile_of_counts_ties_below(self) -> None:
        r'''A value equal to a reference value counts it.'''
        found = swap.percentile_of([0.5, 2.0, 9.0], [1.0, 2.0, 3.0, 4.0])

        np.testing.assert_allclose(found, [0.0, 50.0, 100.0])

    def test_residual_share_is_energy_outside_components(self) -> None:
        r'''A row off the component line keeps all its energy outside.'''
        basis = swap.tsne.fit_pca(
            np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]]), 1,
        )

        shares = swap.residual_share(
            np.array([[2.0, 3.0], [4.0, 0.0], [2.0, 0.0]]), basis,
        )

        np.testing.assert_allclose(shares, [1.0, 0.0, 0.0], atol=1e-12)

    def test_summarise_points_counts_flips_and_shifts(self) -> None:
        r'''Flipped days, target-cloud share and shifts per source.'''
        points = _make_points()

        summary = swap.summarise_points(
            points, swap.paired_shift(points),
        ).set_index("source")

        row = summary.loc["swap,gamma=1"]
        assert row["n_flipped_days"] == 1
        assert row["flipped_share_in_target_cloud"] == pytest.approx(1.0)
        assert row["mean_shift_vs_original"] == pytest.approx(0.4)
        assert row["n_inits_shift_up"] == 1
        assert row["share_off_manifold"] == pytest.approx(0.5)
        assert summary.loc["original", "flip"] == ""

    def test_resolve_test_dataset_dir_reads_lifecycle_dir(
            self,
            tmp_path: Path,
    ) -> None:
        r'''The test dataset is the --lifecycle-dir of the runs.'''
        dataset_dir = tmp_path / "lifecycle_run"
        dataset_dir.mkdir()
        (dataset_dir / swap.tsne.SUMMARY_FILE).write_text("{}")
        runs = [
            swap.SwapRun(Path(name), "blocking", pd.DataFrame(),
                         xr.Dataset(), pd.DataFrame(),
                         {"lifecycle_dir": str(dataset_dir)})
            for name in ("a", "b")
        ]

        assert swap.resolve_test_dataset_dir(runs) == dataset_dir

    def test_source_text_names_gammas(self) -> None:
        r'''Swap sources are named by gamma, ERA5 and original plainly.'''
        assert swap._source_text("analysis") == "ERA5"
        assert swap._source_text("original") == "Original"
        assert swap._source_text("swap,gamma=0.04", 0.04) == "γ = 0.04"
        assert swap._source_text("zero") == "zero"

    def test_embedding_limits_pad_by_the_margin(self) -> None:
        r'''Limits enclose every point with a margin of the extent.'''
        points = np.array([[-2.0, 1.0], [8.0, 6.0], [3.0, 3.0]])

        limits = swap._embedding_limits(points, 0.1)

        np.testing.assert_allclose(limits, [[-3.0, 9.0], [0.5, 6.5]])

    def test_draw_steered_draws_only_the_swap_days(self) -> None:
        r'''Only the two swap days are drawn, as markers, no lines.'''
        points = _make_points().assign(tsne_x=[0.0, 1.0, 2.0, 3.0],
                                       tsne_y=[0.0, 1.0, 2.0, 3.0])
        figure, axis = swap.plt.subplots()

        swap._draw_steered(axis, points[points["source"] != "original"])

        kinds = {type(item) for item in axis.collections}
        drawn = np.concatenate([item.get_offsets()
                                for item in axis.collections])
        # Non-blocking plain dots: the third scatter.
        fill = axis.collections[2].get_facecolor()
        swap.plt.close(figure)
        assert kinds == {PathCollection}
        assert not axis.lines
        np.testing.assert_allclose(np.sort(drawn[:, 0]), [2.0, 3.0])
        np.testing.assert_allclose(
            fill[0],
            swap.matplotlib.colors.to_rgba(swap.DARK_COLORS["non_blocking"]),
        )

    def test_finish_projection_axis_letters_the_panel_left(self) -> None:
        r'''The letter and gamma form one left title, none centred.'''
        figure, axis = swap.plt.subplots()

        swap._finish_projection_axis(
            axis, "γ = 0.04", ((0.0, 1.0), (0.0, 1.0)), label="(b)",
        )

        left, centre = axis.get_title(loc="left"), axis.get_title()
        swap.plt.close(figure)
        assert left == "(b) γ = 0.04"
        assert centre == ""

    def test_projection_handles_list_markers_only(self) -> None:
        r'''No line and no original-forecast entry; two coloured stars.'''
        handles = swap._projection_handles()
        labels = [handle.get_label() for handle in handles]

        assert "Same initial time and lead" not in labels
        assert not any(label.startswith("Original") for label in labels)
        assert all(handle.get_marker() in ("o", "*") for handle in handles)
        stars = {handle.get_label(): handle for handle in handles
                 if handle.get_marker() == "*"}
        for label, name in (
                ("Flipped, TM blocking (induced)", "blocking"),
                ("Flipped, no TM blocking (suppressed)", "non_blocking"),
        ):
            np.testing.assert_allclose(
                swap.matplotlib.colors.to_rgba(
                    stars.pop(label).get_markerfacecolor(),
                ),
                swap.matplotlib.colors.to_rgba(swap.DARK_COLORS[name]),
            )
        assert not stars

    def test_describe_points_uses_the_reference_threshold(self) -> None:
        r'''A share above the reference threshold is the blocking cloud.'''
        reference = _make_reference("all_days", 0.25)
        day = np.array([[0.3, 0.3]])

        low = swap.describe_points(day, reference, 3)
        high = swap.describe_points(
            day, dataclasses.replace(reference, threshold=0.5), 3,
        )

        assert low["blocking_share"].iloc[0] == pytest.approx(1.0 / 3.0)
        assert low["knn_class"].iloc[0] == "blocking"
        assert high["knn_class"].iloc[0] == "non_blocking"

    def test_projection_handles_pair_all_days_entries(self) -> None:
        r'''All-day clouds list the lifecycle colours, not the greys.'''
        handles = swap._projection_handles(_make_reference("all_days"))

        labels = [handle.get_label() for handle in handles]
        assert len(labels) == 6
        assert labels[:2] == [
            "Training, TM blocking", "Training, no TM blocking",
        ]
        assert "All training days, TM blocking" not in labels

    def test_training_entries_of_all_days_keep_greys_on_request(
            self,
    ) -> None:
        r'''The grey TM entries come first unless left out.'''
        reference = _make_reference("all_days")

        kept = swap._training_entries(reference)
        dropped = swap._training_entries(reference, greys=False)

        assert [label for label, _, _ in kept][:2] == [
            "All training days, TM blocking",
            "All training days, no TM blocking",
        ]
        assert [label for label, _, _ in dropped] == [
            "Training, TM blocking", "Training, no TM blocking",
        ]
        assert len(kept) == len(dropped) + 2

    def test_sweep_figures_leave_out_the_grey_days(self) -> None:
        r'''The sweep legend and limits use the lifecycle days only.'''
        reference = _make_reference("all_days")

        _, labels = swap._sweep_legend([0.0, 0.04], "blocking", reference)
        coloured = swap._coloured_points(reference)

        assert "Training, TM blocking" in labels
        assert "All training days, TM blocking" not in labels
        np.testing.assert_allclose(coloured, reference.points[[0, 2]])
        assert swap._coloured_points(_make_reference()).shape == (4, 2)

    def test_zoom_limits_keep_shape_minimum_and_bounds(self) -> None:
        r'''The window has the map's shape, a minimum size, stays inside.'''
        full = ((0.0, 100.0), (0.0, 50.0))

        near_edge = swap._zoom_limits(
            full, np.array([[98.0, 49.0], [99.0, 49.5]]), 0.3, 0.25,
        )
        wide = swap._zoom_limits(
            full, np.array([[10.0, 20.0], [70.0, 22.0]]), 0.3, 0.25,
        )

        np.testing.assert_allclose(near_edge, [[70.0, 100.0], [35.0, 50.0]])
        np.testing.assert_allclose(wide, [[0.0, 90.0], [0.0, 45.0]])

    def test_inset_corner_avoids_points_then_crowded_corners(self) -> None:
        r'''The inset never covers the points, then the fewest days.'''
        full = ((0.0, 10.0), (0.0, 10.0))
        # Upper left 2 days, lower right 1, lower left none; the points
        # sit in the upper right.
        reference = np.array([[1.0, 9.0], [2.0, 8.0], [9.0, 1.0]])

        corner = swap._inset_corner(full, reference,
                                    np.array([[9.0, 9.0]]))

        np.testing.assert_allclose(corner[:2], [0.015, 0.015])
        assert corner[2:] == [swap.SWEEP_INSET_SIZE] * 2

    def test_sweep_legend_states_size_not_gammas(self) -> None:
        r'''The legend keys the size to gamma without listing gammas.'''
        handles, labels = swap._sweep_legend([0.0, 0.01, 0.04, 0.07],
                                             "non_blocking")

        assert len(handles) == len(labels)
        assert "Dot or star size ∝ γ" in labels
        assert not any(f"{gamma:g}" in label for label in labels
                       for gamma in (0.01, 0.04, 0.07))
        key = handles[labels.index("Dot or star size ∝ γ")]
        sizes = [handle.get_markersize() for handle in key]
        assert sizes == sorted(sizes)

    def test_sweep_gamma_list_adds_zero_and_sorts(self) -> None:
        r'''The original (gamma 0) is added, repeats dropped.'''
        assert swap.sweep_gamma_list([0.04, 0.01, 0.04]) == [0.0, 0.01, 0.04]

    def test_gamma_marker_size_is_linear_in_gamma(self) -> None:
        r'''Half the largest gamma gets the middle marker size.'''
        low, high = swap.SWEEP_RADIUS_PT

        size = swap.gamma_marker_size(0.035, 0.07)

        assert size == pytest.approx(((low + high) / 2.0) ** 2)

    def test_sweep_fields_reuses_run_and_caches_new_gammas(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Gamma 0 and run gammas come from the run, others are cached.'''
        run = _load_run(tmp_path)
        cache = tmp_path / "cache.nc"
        calls: list = []

        sweep = swap.sweep_fields(run, [0.0, 0.1, 0.3], cache,
                                  _build_forecaster(calls))
        again = swap.sweep_fields(run, [0.0, 0.1, 0.3], cache,
                                  _RefusingForecaster)

        assert {gamma for _, gamma in calls} == {0.3}
        assert len(calls) == SWAP_INITS.size
        np.testing.assert_allclose(sweep["z500"].sel(gamma=0.0).values,
                                   run.fields["original"].values)
        np.testing.assert_allclose(sweep["z500"].sel(gamma=0.1).values,
                                   run.fields["swap,gamma=0.1"].values)
        np.testing.assert_allclose(again["z500"].values,
                                   sweep["z500"].values, rtol=1e-6)
        with xr.open_dataset(cache) as data:
            assert data["gamma"].values.tolist() == [0.3]

    def test_sweep_fields_ignores_cache_of_other_features(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A cache made for other features is forecast again.'''
        run = _load_run(tmp_path)
        cache = tmp_path / "cache.nc"
        swap.sweep_fields(run, [0.0, 0.3], cache, _build_forecaster([]))
        run.features = {"amplify": [1], "zero": [2]}
        calls: list = []

        swap.sweep_fields(run, [0.0, 0.3], cache, _build_forecaster(calls))

        assert len(calls) == SWAP_INITS.size

    def test_sweep_table_gives_every_lead_of_every_gamma(
            self,
            tmp_path: Path,
    ) -> None:
        r'''ERA5 and every gamma give lead days 1-3 of every start.'''
        run = _load_run(tmp_path)
        sweep = swap.sweep_fields(run, [0.0, 0.1, 0.3],
                                  tmp_path / "cache.nc",
                                  _build_forecaster([]))

        table, matrix = swap.sweep_table(
            run, sweep, _make_climatology(), (-30.0, 60.0, 30.0, 80.0),
        )

        assert table["source"].unique().tolist() == [
            "analysis", "original", "gamma=0.1", "gamma=0.3",
        ]
        assert len(table) == 4 * SWAP_INITS.size * 3
        assert matrix.shape == (len(table), 50)
        assert table.loc[table["source"] == "analysis",
                         "gamma"].isna().all()

    def test_swap_namespace_restores_paths(self) -> None:
        r'''Recorded strings of Path options become Path again.'''
        parser = argparse.ArgumentParser()
        parser.add_argument("--one", type=Path, default=None)
        parser.add_argument("--many", type=Path, nargs="+", default=None)

        namespace = swap._swap_namespace(
            parser, {"one": "a/b", "many": ["c", "d"], "other": 1},
        )

        assert namespace.one == Path("a/b")
        assert namespace.many == [Path("c"), Path("d")]
        assert namespace.other == 1


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestSwapTsneErrors:
    r'''Unusable runs and settings.'''

    def test_load_swap_run_rejects_unknown_group(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A run without a known init group is rejected.'''
        path = _create_swap_run(tmp_path, "run", "blocking", tmp_path)
        _write_parameters(path, {"init_group": "other"})

        with pytest.raises(ValueError, match="init_group"):
            swap.load_swap_run(path)

    def test_load_swap_run_rejects_instantaneous_leads(
            self,
            tmp_path: Path,
    ) -> None:
        r'''00 UTC leads do not match the daily-mean reference.'''
        path = _create_swap_run(tmp_path, "run", "blocking", tmp_path)
        _write_parameters(path, {"init_group": "blocking",
                                 "lead_sampling": "instant"})

        with pytest.raises(ValueError, match="instantaneous"):
            swap.load_swap_run(path)

    def test_load_swap_run_rejects_missing_source(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A setting without its field is rejected.'''
        path = _create_swap_run(tmp_path, "run", "blocking", tmp_path)
        _write_parameters(
            path, {"init_group": "blocking"},
            SETTINGS + [{"source": "swap,gamma=9", "gamma": 9.0}],
        )

        with pytest.raises(ValueError, match="lacks"):
            swap.load_swap_run(path)

    def test_load_swap_run_rejects_missing_file(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A directory without the run files is rejected.'''
        with pytest.raises(FileNotFoundError, match="not found"):
            swap.load_swap_run(tmp_path)

    def test_swap_fields_rejects_day_without_label(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A finite day missing from lead_diagnostics.csv is rejected.'''
        run = swap.load_swap_run(
            _create_swap_run(tmp_path, "run", "blocking", tmp_path),
        )
        run.diagnostics = run.diagnostics[
            run.diagnostics["source"] != "original"
        ]

        with pytest.raises(ValueError, match="no TM label"):
            swap.swap_fields(run, _make_climatology(),
                             (-30.0, 60.0, 30.0, 80.0))

    def test_resolve_test_dataset_dir_rejects_two_datasets(self) -> None:
        r'''Runs started from different datasets need an explicit one.'''
        runs = [
            swap.SwapRun(Path(name), "blocking", pd.DataFrame(),
                         xr.Dataset(), pd.DataFrame(),
                         {"lifecycle_dir": name})
            for name in ("a", "b")
        ]

        with pytest.raises(ValueError, match="2 lifecycle runs"):
            swap.resolve_test_dataset_dir(runs)

    def test_reference_neighbours_rejects_too_many(self) -> None:
        r'''More neighbours than reference points are rejected.'''
        with pytest.raises(ValueError, match="reference"):
            swap.reference_neighbours(np.zeros((2, 1)), np.zeros((1, 1)), 3)

    def test_percentile_of_rejects_empty_reference(self) -> None:
        r'''An empty reference sample is rejected.'''
        with pytest.raises(ValueError, match="empty"):
            swap.percentile_of([1.0], [])

    def test_main_rejects_even_neighbours(self) -> None:
        r'''An even --k-neighbours is rejected before any reading.'''
        with pytest.raises(ValueError, match="odd"):
            swap.main(["--k-neighbours", "2"])

    def test_main_rejects_repeated_run_names(self) -> None:
        r'''Two runs of one name would share their table key.'''
        with pytest.raises(ValueError, match="repeat"):
            swap.main(["--swap-dirs", "a/run", "b/run"])

    def test_main_rejects_negative_exclusion_days(self) -> None:
        r'''A negative --exclusion-days is rejected before any reading.'''
        with pytest.raises(ValueError, match="exclusion-days"):
            swap.main(["--exclusion-days", "-1"])

    def test_main_rejects_sweep_lead_zero(self) -> None:
        r'''Lead 0 mixes in the analysis and is not drawn.'''
        with pytest.raises(ValueError, match="sweep-lead"):
            swap.main(["--sweep-gammas", "0.1", "--sweep-lead", "0"])

    def test_main_rejects_negative_sweep_gamma(self) -> None:
        r'''A negative --sweep-gammas is rejected before any reading.'''
        with pytest.raises(ValueError, match="sweep-gammas"):
            swap.main(["--sweep-gammas", "-0.1"])

    def test_model_forecaster_needs_recorded_features(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A run without amplified features cannot be forecast.'''
        with pytest.raises(ValueError, match="no amplified feature"):
            swap._ModelForecaster(_load_run(tmp_path))


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestSwapTsneEdgeCases:
    r'''Empty inputs and missing values.'''

    def test_place_points_of_no_point(self) -> None:
        r'''No new point gives an empty (0, 2) array.'''
        assert swap.place_points(None, np.zeros((0, 3))).shape == (0, 2)

    def test_mean_of_nothing_is_nan(self) -> None:
        r'''An empty set has a NaN mean.'''
        assert np.isnan(swap._mean([]))

    def test_paired_shift_skips_days_without_original(self) -> None:
        r'''A swap day without its original has no shift.'''
        points = _make_points()
        points = points[~((points["source"] == "original")
                          & (points["lead"] == 2))]

        shifts = swap.paired_shift(points)

        assert shifts["lead"].tolist() == [1]
