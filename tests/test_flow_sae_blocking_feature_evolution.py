# -*- coding: utf-8 -*-
r'''Tests for MyModel/flow_sae/plot_flow_sae_blocking_feature_evolution.py.

Writes a strict flow test cache of four days with all 25 Euler steps
stacked in blocks, a strict online SAE and a lifecycle run with two
kept blocking events, one excluded event and two matched controls (so
one event has both a blocking case and a control), then runs the
script end to end: the sums and counts against direct encoding of each
case's 25 rows, the case layout, the tables, the figures of the
matched event only, the reuse of saved sums and the fixed-noise label;
plus the ranking of the strongest features, the panels and the error
conditions.
'''

# System modules
import pathlib

# External modules
from matplotlib.colors import to_rgba
import numpy as np
import pandas as pd
import pytest
import torch

# Internal modules
from evaluation.sae import (
    plot_european_blocking_z500_composites as composites,
)
from MyModel.flow_sae import (
    plot_flow_sae_blocking_feature_evolution as fe,
)
from MyModel.interpret import load_sae_checkpoint, token_coordinates
from tests.test_sae_plot_flow_feature_maps import (
    N_DICT,
    N_INPUT,
    N_TOKENS,
    _create_flow_cache,
    _create_sae_checkpoint,
    _make_meta,
    _make_unix_ns,
)


SEED = 19921225
N_DAYS = 4
N_SNAPSHOTS = 4 * N_DAYS
FIRST_TIME = np.datetime64("2020-01-01T00", "h")
ALL_STEPS = np.arange(25)
CATALOG = (
    "event_id,start_date,duration_days,pre_onset_available,"
    "pre_onset_reason\n"
    "E20200102,2020-01-02,5,True,\n"
    "E20200103,2020-01-03,6,True,\n"
    "E20200104,2020-01-04,5,False,blocking_before_onset\n"
)
CONTROL_HEADER = (
    "case_id,event_id,lead_days,case_date,onset_date,control_id,"
    "control_rank,control_date,control_window_end,match_rule,"
    "calendar_distance_days\n"
)
# Lead-1 controls of E20200103 and of the excluded E20200104, and a
# lead-3 control the script must ignore.
CONTROLS = (
    "E20200103_lead1,E20200103,1,2020-01-02,2020-01-03,c1,1,"
    "2020-01-03,2020-01-04,calendar,1\n"
    "E20200104_lead1,E20200104,1,2020-01-03,2020-01-04,c2,1,"
    "2020-01-04,2020-01-05,calendar,1\n"
    "E20200102_lead3,E20200102,3,2019-12-30,2020-01-02,c3,1,"
    "2020-01-02,2020-01-05,calendar,2\n"
)
# Cases in the order of the script: by row, then column.
EXPECTED_INITS = np.array(
    ["2020-01-01T00", "2020-01-02T00", "2020-01-03T00", "2020-01-04T00"],
    dtype="datetime64[h]",
)
EXPECTED_INDEX = np.array([0, 4, 8, 12])
EXPECTED_GROUPS = ["blocking", "blocking", "non_blocking", "non_blocking"]
EXPECTED_EVENTS = ["E20200102", "E20200103", "E20200103", "E20200104"]
EXPECTED_ROWS = [0, 0, 1, 1]
EXPECTED_COLUMNS = [0, 1, 1, 2]
# Only E20200103 has both a blocking case (1) and a control (2).
EXPECTED_PAIRS = [(1, 2)]
CLOSE = {"rtol": 1e-5, "atol": 1e-6}


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _EncoderStub:
    r'''SAE stub whose codes are its inputs, optionally negated.'''

    def __init__(self, n_dict: int, sign: float = 1.0) -> None:
        self.n_dict = n_dict
        self.sign = sign

    def encode(self, batch: torch.Tensor) -> tuple:
        r'''Return the batch as codes and as dense activations.'''
        return self.sign * batch, batch


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_stamps(n_snapshots: int = N_SNAPSHOTS) -> np.ndarray:
    r'''Return six-hourly stamps from FIRST_TIME.'''
    return FIRST_TIME + np.arange(n_snapshots) * np.timedelta64(6, "h")


def _create_all_step_cache(
        cache_dir: pathlib.Path,
        **overrides: object,
) -> pathlib.Path:
    r'''Write a 25-step strict flow test cache whose steps differ.'''
    times = _make_stamps()
    rng = np.random.default_rng(seed=SEED)
    drift = rng.normal(size=N_INPUT)
    blocks = [
        rng.normal(size=(times.size, N_TOKENS, N_INPUT)) + 0.2 * step * drift
        for step in ALL_STEPS
    ]
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(
        cache_dir / "test.npy",
        np.concatenate(blocks).astype(np.float32),
    )
    meta = _make_meta(times)
    meta.update({
        "n_snapshots": np.int64(ALL_STEPS.size * times.size),
        "times": np.tile(_make_unix_ns(times), ALL_STEPS.size),
        "cached_euler_steps": ALL_STEPS,
        "cached_pseudo_times": ALL_STEPS / 25.0,
    })
    meta.update(overrides)
    np.savez(cache_dir / "test_meta.npz", **meta)
    return cache_dir / "test.npy"


def _create_lifecycle_dir(
        directory: pathlib.Path,
        catalog: str = CATALOG,
        controls: str = CONTROLS,
) -> pathlib.Path:
    r'''Write the event catalog and onset controls of a lifecycle run.'''
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "event_catalog.csv").write_text(catalog)
    (directory / "onset_matched_controls.csv").write_text(
        CONTROL_HEADER + controls,
    )
    return directory


def _make_direct_totals(
        run: dict,
        index: int,
        mask: np.ndarray,
) -> tuple:
    r'''Encode one case's 25 rows in one call and reduce the tokens.'''
    sae = load_sae_checkpoint(str(run["sae_path"]))
    cache = np.load(run["cache_path"])
    rows = torch.from_numpy(cache[ALL_STEPS * N_SNAPSHOTS + index])
    with torch.no_grad():
        codes, _ = sae.encode(rows.reshape(-1, N_INPUT))
    codes = codes.reshape(ALL_STEPS.size, N_TOKENS, N_DICT)
    codes = codes.double().numpy()[:, mask]
    return codes.sum(axis=1), (codes > 0).sum(axis=1)


def _make_region_mask() -> np.ndarray:
    r'''Return the tokens of the default token region.'''
    token_lon, token_lat = token_coordinates(degrees=True)
    return composites.token_region_mask(
        token_lon, token_lat, composites.DEFAULT_TOKEN_REGION,
    )


def _make_plot_data(fixed: bool = False, n_features: int = 6) -> dict:
    r'''Return collected data of a blocking case and its control.'''
    rng = np.random.default_rng(seed=SEED)
    sums = rng.random((2, 25, n_features)).astype(np.float32)
    return {
        "euler_step": np.arange(1, 26),
        "pseudo_time": np.arange(25) / 25.0,
        "sum_global": sums,
        "sum_region": sums / 2.0,
        "group": np.array(["blocking", "non_blocking"]),
        "event_id": np.array(["E20200103", "E20200103"]),
        "control_rank": np.array([0, 1]),
        "init_time": EXPECTED_INITS[1:3],
        "lead": np.int64(1),
        "n_dict": np.int64(n_features),
        "k": np.int64(2),
        "fixed_noise": np.bool_(fixed),
        "noise_seed": np.int64(1),
        "token_region": np.array([0.0, 60.0, 35.0, 85.0]),
        "n_tokens_global": np.int64(512),
        "n_tokens_region": np.int64(30),
    }


def _load_npz(path: pathlib.Path) -> dict:
    r'''Return the arrays of an npz file.'''
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _feature_labels(ax: object) -> list:
    r'''Return the feature numbers written below a panel.'''
    return [text.get_text() for text in ax.texts]


def _bar_heights(ax: object) -> list:
    r'''Return the heights of the bars of a panel.'''
    return [bar.get_height() for bar in ax.patches]


@pytest.fixture()
def blocking_run(
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
) -> dict:
    r'''
    Write a 25-step cache, an SAE and a lifecycle run for the script.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest fixture providing a temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Pytest fixture for attribute patching.

    Returns
    -------
    dict
        ``cache_path``, ``sae_path``, ``lifecycle_dir``, the command
        line ``argv`` and the default ``output_dir``.
    '''
    cache_path = _create_all_step_cache(tmp_path / "cache")
    sae_path = _create_sae_checkpoint(
        tmp_path / "cache" / "dict_m16_k3" / "sae_best.pt",
    )
    lifecycle_dir = _create_lifecycle_dir(tmp_path / "lifecycle")
    results = tmp_path / "results"
    monkeypatch.setattr(fe, "dictionary_output_dir", lambda path: results)
    argv = [
        "--cache", str(cache_path), "--sae", str(sae_path),
        "--lifecycle-dir", str(lifecycle_dir), "--device", "cpu",
        "--batch-size", "7", "--dpi", "30",
    ]
    return {
        "cache_path": cache_path,
        "sae_path": sae_path,
        "lifecycle_dir": lifecycle_dir,
        "argv": argv,
        "output_dir": results / "feature_evolution" / "blocking_lead1",
    }


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestBlockingEvolutionFunctional:
    r'''End-to-end runs of the blocking feature evolution.'''

    def test_main_sums_match_direct_encoding(
            self,
            blocking_run: dict,
    ) -> None:
        r'''Saved sums and counts equal direct encoding of every case.'''
        out = fe.main(blocking_run["argv"])

        data = _load_npz(out / fe.RESULT_FILE)
        region = _make_region_mask()
        assert out == blocking_run["output_dir"]
        assert data["sum_global"].shape == (4, 25, N_DICT)
        assert int(data["n_tokens_region"]) == int(region.sum())
        for case, index in enumerate(EXPECTED_INDEX):
            for name, mask in (("global", np.ones(N_TOKENS, dtype=bool)),
                               ("region", region)):
                sums, counts = _make_direct_totals(blocking_run, index, mask)
                np.testing.assert_allclose(
                    data[f"sum_{name}"][case], sums, **CLOSE,
                )
                np.testing.assert_array_equal(
                    data[f"count_{name}"][case], counts,
                )

    def test_main_records_the_cases_of_the_swap(
            self,
            blocking_run: dict,
    ) -> None:
        r'''Saved cases are the lead-1 blocking days and controls.'''
        out = fe.main(blocking_run["argv"])

        data = _load_npz(out / fe.RESULT_FILE)
        np.testing.assert_array_equal(data["init_time"], EXPECTED_INITS)
        assert data["group"].tolist() == EXPECTED_GROUPS
        assert data["event_id"].tolist() == EXPECTED_EVENTS
        assert data["row"].tolist() == EXPECTED_ROWS
        assert data["column"].tolist() == EXPECTED_COLUMNS
        np.testing.assert_array_equal(data["euler_step"], np.arange(1, 26))
        np.testing.assert_allclose(
            data["pseudo_time"], np.arange(25) / 25.0,
        )

    def test_main_draws_only_the_matched_event(
            self,
            blocking_run: dict,
    ) -> None:
        r'''Only events with a blocking case and a control are drawn.'''
        out = fe.main(blocking_run["argv"])

        for token_set in fe.TOKEN_SETS:
            assert (
                out / f"top5_features_E20200103_{token_set}.png"
            ).is_file()
            for event in ("E20200102", "E20200104"):
                assert not (
                    out / f"top5_features_{event}_{token_set}.png"
                ).exists()

    def test_main_writes_the_ranked_tables(
            self,
            blocking_run: dict,
    ) -> None:
        r'''Top-feature tables rank every case and step by activation.'''
        out = fe.main(blocking_run["argv"])

        data = _load_npz(out / fe.RESULT_FILE)
        cases = pd.read_csv(out / "cases.csv")
        active = pd.read_csv(out / "case_feature_by_step.csv")
        assert cases["event_id"].tolist() == EXPECTED_EVENTS
        assert cases["init_time"].tolist()[0] == "2020-01-01 00:00"
        assert len(active) == int((data["sum_global"] > 0).sum())
        for token_set in fe.TOKEN_SETS:
            table = pd.read_csv(out / f"top5_features_{token_set}.csv")
            sums = data[f"sum_{token_set}"]
            first = table[(table["event_id"] == "E20200103")
                          & (table["group"] == "non_blocking")
                          & (table["euler_step"] == 25)]
            totals = sums[2, 24].astype(np.float64)
            order = np.argsort(-totals, kind="stable")[:5]
            assert len(table) == 4 * 25 * 5
            assert first["rank"].tolist() == [1, 2, 3, 4, 5]
            assert first["feature"].tolist() == np.where(
                totals[order] > 0, order, fe.NO_FEATURE,
            ).tolist()
            np.testing.assert_allclose(
                first["total_activation"], totals[order], **CLOSE,
            )

    def test_main_n_ranks_and_output_name_their_files(
            self,
            blocking_run: dict,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The number of ranks names the files in --output.'''
        custom = tmp_path / "custom"
        argv = blocking_run["argv"] + [
            "--n-ranks", "3", "--output", str(custom),
        ]

        out = fe.main(argv)

        assert out == custom
        assert (out / "top3_features_E20200103_global.png").is_file()
        table = pd.read_csv(out / "top3_features_region.csv")
        assert sorted(table["rank"].unique()) == [1, 2, 3]

    def test_main_reuses_saved_results(
            self,
            blocking_run: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Matching saved sums are reused; refresh or new inputs not.'''
        fe.main(blocking_run["argv"])

        def _fail(*args: object, **kwargs: object) -> None:
            raise AssertionError("encoded again")

        monkeypatch.setattr(fe, "encode_case", _fail)
        out = fe.main(blocking_run["argv"])

        assert (out / fe.RESULT_FILE).is_file()
        with pytest.raises(AssertionError, match="encoded again"):
            fe.main(blocking_run["argv"] + ["--refresh"])
        with pytest.raises(AssertionError, match="encoded again"):
            fe.main(
                blocking_run["argv"]
                + ["--token-region", "0", "60", "30", "60"]
            )

    def test_main_fixed_noise_cache_names_its_directory(
            self,
            blocking_run: dict,
    ) -> None:
        r'''A fixed-noise cache writes to its own labelled directory.'''
        _create_all_step_cache(
            blocking_run["cache_path"].parent,
            fixed_noise=np.asarray(True), noise_seed=np.int64(1),
        )

        out = fe.main(blocking_run["argv"])

        data = _load_npz(out / fe.RESULT_FILE)
        assert out.name == "blocking_lead1_fixed_noise_seed1"
        assert bool(data["fixed_noise"])
        assert int(data["noise_seed"]) == 1


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestBlockingEvolutionUnittest:
    r'''Isolated tests of the helpers.'''

    def test_parser_defaults_follow_the_swap(self) -> None:
        r'''Defaults read the all-step cache, k128, lead 1, five ranks.'''
        args = fe.build_parser().parse_args([])

        assert args.cache == fe.CACHE_PATH
        assert args.cache.parent.name == "all_steps"
        assert args.sae.parent.name == "dict_m8192_k128"
        assert args.lifecycle_dir == fe.LIFECYCLE_DIR
        assert (args.lead, args.n_ranks) == (1, 5)
        assert tuple(args.token_region) == tuple(
            composites.DEFAULT_TOKEN_REGION
        )

    def test_select_cases_places_controls_below_their_event(
            self,
            blocking_run: dict,
    ) -> None:
        r'''Blocking cases fill row 0, controls the row of their rank.'''
        cases = fe.select_cases(blocking_run["lifecycle_dir"])

        assert cases["group"].tolist() == EXPECTED_GROUPS
        assert cases["event_id"].tolist() == EXPECTED_EVENTS
        assert cases["row"].tolist() == EXPECTED_ROWS
        assert cases["column"].tolist() == EXPECTED_COLUMNS
        np.testing.assert_array_equal(
            fe._init_times(cases), EXPECTED_INITS,
        )

    def test_select_cases_min_event_length_drops_short_events(
            self,
            blocking_run: dict,
    ) -> None:
        r'''Short events lose their blocking case, not their control.'''
        cases = fe.select_cases(blocking_run["lifecycle_dir"], 1, 6)

        assert cases["group"].tolist() == [
            "blocking", "non_blocking", "non_blocking",
        ]
        assert cases["event_id"].tolist() == EXPECTED_EVENTS[1:]
        assert cases["column"].tolist() == [0, 0, 1]

    def test_matched_pairs_keep_events_with_both_cases(
            self,
            blocking_run: dict,
    ) -> None:
        r'''Only a blocking case with a rank-1 control forms a pair.'''
        cases = fe.select_cases(blocking_run["lifecycle_dir"])

        assert fe.matched_pairs(cases) == EXPECTED_PAIRS

    def test_case_indices_find_cached_snapshots(self) -> None:
        r'''Every initial time maps to its snapshot index.'''
        stamps = _make_stamps()

        index = fe.case_indices(
            stamps, EXPECTED_INITS, pathlib.Path("test.npy"),
        )

        np.testing.assert_array_equal(index, EXPECTED_INDEX)

    def test_encode_case_sums_and_counts_each_token_set(self) -> None:
        r'''Token sums and positive counts follow each mask.'''
        rng = np.random.default_rng(seed=SEED)
        rows = rng.random((5, 4, 3)).astype(np.float32)
        rows[rows < 0.5] = 0.0
        masks = {
            "global": np.ones(4, dtype=bool),
            "region": np.array([True, False, True, False]),
        }

        totals = fe.encode_case(
            _EncoderStub(3), rows, masks, torch.device("cpu"), 2,
        )

        for label, mask in masks.items():
            np.testing.assert_allclose(
                totals[f"sum_{label}"], rows[:, mask].sum(axis=1),
                **CLOSE,
            )
            np.testing.assert_array_equal(
                totals[f"count_{label}"], (rows[:, mask] > 0).sum(axis=1),
            )

    def test_top_features_rank_by_total_activation(self) -> None:
        r'''Features are ranked per step; ties keep the lower number.'''
        sums = np.array([
            [[1.0, 4.0, 2.0, 4.0]],
            [[0.5, 0.0, 3.0, 1.0]],
        ])

        features, values = fe.top_features(sums, 3)

        assert features.shape == (2, 1, 3)
        assert features[0, 0].tolist() == [1, 3, 2]
        assert features[1, 0].tolist() == [2, 3, 0]
        np.testing.assert_allclose(values[0, 0], [4.0, 4.0, 2.0])
        np.testing.assert_allclose(values[1, 0], [3.0, 1.0, 0.5])

    def test_top_feature_table_lists_every_case_step_and_rank(
            self,
    ) -> None:
        r'''The table holds one row per case, step and rank.'''
        data = _make_plot_data()

        table = fe.top_feature_table(data, "region", 2)

        features, values = fe.top_features(data["sum_region"], 2)
        assert len(table) == 2 * 25 * 2
        assert table["init_time"].iloc[0] == "2020-01-02 00:00"
        assert table["feature"].tolist() == features.ravel().tolist()
        np.testing.assert_allclose(
            table["total_activation"], values.ravel(), **CLOSE,
        )
        assert table["rank"].tolist()[:4] == [1, 2, 1, 2]

    def test_feature_colours_follow_first_appearance(self) -> None:
        r'''Features take palette colours in order; NO_FEATURE none.'''
        features = np.array([[7, 3], [fe.NO_FEATURE, 7], [5, 3]])

        colours = fe.feature_colours(features)

        assert list(colours) == [7, 3, 5]
        assert [colours[feature] for feature in (7, 3, 5)] == list(
            fe.PALETTE[:3]
        )

    def test_plot_pair_draws_one_rank_per_row(self) -> None:
        r'''Row r shows the r-th strongest totals as bars, numbered.'''
        data = _make_plot_data()

        figure = fe.plot_pair(data, 0, 1, "global", 3)

        axes = np.array(figure.axes).reshape(3, 2)
        features, values = fe.top_features(data["sum_global"], 3)
        for rank in range(3):
            for column in range(2):
                ax = axes[rank, column]
                np.testing.assert_allclose(
                    _bar_heights(ax), values[column, :, rank], **CLOSE,
                )
                np.testing.assert_allclose(
                    [bar.get_x() + bar.get_width() / 2
                     for bar in ax.patches],
                    np.arange(1, 26), **CLOSE,
                )
                assert _feature_labels(ax) == [
                    str(feature) for feature in features[column, :, rank]
                ]
        assert axes[0, 0].get_title() == (
            "Blocking, Day −1: 2020-01-02 00 UTC"
        )
        assert axes[0, 1].get_title() == (
            "Matched non-blocking: 2020-01-03 00 UTC"
        )
        assert axes[2, 0].get_ylabel() == "Rank 3\ntotal activation"
        assert "Total activation over all 512 tokens" in (
            figure._suptitle.get_text()
        )

    def test_plot_pair_gives_each_feature_one_colour(self) -> None:
        r'''A feature has one bar colour in every panel, its own.'''
        data = _make_plot_data()

        figure = fe.plot_pair(data, 0, 1, "global", 3)

        axes = np.array(figure.axes).reshape(3, 2)
        features, _ = fe.top_features(data["sum_global"], 3)
        seen: dict = {}
        for rank in range(3):
            for column in range(2):
                bars = axes[rank, column].patches
                for feature, bar in zip(features[column, :, rank], bars):
                    seen.setdefault(int(feature), set()).add(
                        tuple(bar.get_facecolor())
                    )
        assert all(len(colours) == 1 for colours in seen.values())
        assert len({min(colours) for colours in seen.values()}) == len(seen)
        np.testing.assert_allclose(
            axes[0, 0].patches[0].get_facecolor(), to_rgba(fe.PALETTE[0]),
        )

    def test_plot_pair_names_region_and_fixed_noise(self) -> None:
        r'''The title gives the event, token region and fixed noise.'''
        data = _make_plot_data(fixed=True)

        figure = fe.plot_pair(data, 0, 1, "region")

        title = figure._suptitle.get_text()
        assert len(figure.axes) == 2 * fe.DEFAULT_N_RANKS
        assert title.startswith("E20200103 · 5 strongest")
        assert "TM sector 0–60°E, 35–85°N (30 tokens)" in title
        assert "fixed initial noise, seed 1" in title


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestBlockingEvolutionErrors:
    r'''Error conditions of the blocking feature evolution.'''

    @pytest.mark.parametrize(
        ("option", "value"),
        [
            ("--lead", "0"),
            ("--lead", "6"),
            ("--n-ranks", "0"),
            ("--batch-size", "0"),
            ("--dpi", "0"),
        ],
    )
    def test_main_rejects_invalid_settings(
            self,
            blocking_run: dict,
            option: str,
            value: str,
    ) -> None:
        r'''Invalid settings stop the run before any file is read.'''
        with pytest.raises(ValueError, match=option):
            fe.main(blocking_run["argv"] + [option, value])

    def test_main_rejects_run_without_matched_event(
            self,
            blocking_run: dict,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Nothing is drawn when no blocking case has a control.'''
        lifecycle_dir = _create_lifecycle_dir(
            tmp_path / "unmatched",
            controls=(
                "E20200104_lead1,E20200104,1,2020-01-03,2020-01-04,c2,1,"
                "2020-01-04,2020-01-05,calendar,1\n"
            ),
        )
        argv = blocking_run["argv"] + ["--lifecycle-dir", str(lifecycle_dir)]

        with pytest.raises(ValueError, match="No blocking case has"):
            fe.main(argv)

    def test_main_rejects_uncached_initial_time(
            self,
            blocking_run: dict,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A case outside the cache is named in the error.'''
        lifecycle_dir = _create_lifecycle_dir(
            tmp_path / "late",
            controls=(
                "E20200103_lead1,E20200103,1,2020-01-02,2020-01-03,c1,1,"
                "2020-01-09,2020-01-10,calendar,7\n"
            ),
        )
        argv = blocking_run["argv"] + ["--lifecycle-dir", str(lifecycle_dir)]

        with pytest.raises(ValueError, match="2020-01-09T00 are not cached"):
            fe.main(argv)

    def test_main_rejects_two_step_cache(
            self,
            blocking_run: dict,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A cache without all 25 Euler steps is refused.'''
        cache_path = _create_flow_cache(tmp_path / "two_steps")

        with pytest.raises(ValueError, match="all 25 Euler steps"):
            fe.main(blocking_run["argv"] + ["--cache", str(cache_path)])

    def test_select_cases_rejects_run_without_case(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A run with no blocking case and no control is refused.'''
        lifecycle_dir = _create_lifecycle_dir(
            tmp_path / "empty",
            catalog=(
                "event_id,start_date,duration_days,pre_onset_available,"
                "pre_onset_reason\n"
                "E20200104,2020-01-04,5,False,blocking_before_onset\n"
            ),
            controls="",
        )

        with pytest.raises(ValueError, match="no lead-1 blocking case"):
            fe.select_cases(lifecycle_dir)

    def test_encode_case_rejects_negative_codes(self) -> None:
        r'''Negative activations are refused.'''
        rows = np.ones((2, 4, 3), dtype=np.float32)
        masks = {"global": np.ones(4, dtype=bool)}

        with pytest.raises(ValueError, match="non-negative"):
            fe.encode_case(
                _EncoderStub(3, sign=-1.0), rows, masks,
                torch.device("cpu"),
            )

    @pytest.mark.parametrize("n_ranks", [0, 5])
    def test_top_features_rejects_impossible_ranks(
            self,
            n_ranks: int,
    ) -> None:
        r'''Ranks must lie between 1 and the number of features.'''
        with pytest.raises(ValueError, match="n_ranks must lie in 1-4"):
            fe.top_features(np.ones((2, 4)), n_ranks)

    def test_plot_pair_rejects_unknown_token_set(self) -> None:
        r'''Only the global and region sums can be drawn.'''
        with pytest.raises(ValueError, match="Unknown token set"):
            fe.plot_pair(_make_plot_data(), 0, 1, "europe")

    def test_top_feature_table_rejects_unknown_token_set(self) -> None:
        r'''Only the global and region sums can be ranked.'''
        with pytest.raises(ValueError, match="Unknown token set"):
            fe.top_feature_table(_make_plot_data(), "europe")


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestBlockingEvolutionEdgeCases:
    r'''Boundary conditions of the blocking feature evolution.'''

    def test_top_features_mark_ranks_beyond_active_features(self) -> None:
        r'''A step with too few active features gets NO_FEATURE.'''
        sums = np.array([[0.0, 2.0, 0.0, 1.0]])

        features, values = fe.top_features(sums, 3)

        assert features.tolist() == [[1, 3, fe.NO_FEATURE]]
        np.testing.assert_allclose(values, [[2.0, 1.0, 0.0]])

    def test_plot_pair_labels_missing_features_with_a_dash(self) -> None:
        r'''A rank without an active feature is labelled with a dash.'''
        data = _make_plot_data(n_features=3)
        data["sum_global"][:, :, 2] = 0.0

        figure = fe.plot_pair(data, 0, 1, "global", 3)

        assert set(_feature_labels(figure.axes[4])) == {"–"}
        np.testing.assert_allclose(_bar_heights(figure.axes[4]), 0.0)
        np.testing.assert_allclose(
            figure.axes[4].patches[0].get_facecolor(),
            to_rgba(fe.NO_FEATURE_COLOUR),
        )

    def test_feature_colours_repeat_beyond_the_palette(
            self,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''More features than colours reuse the palette, with a warning.'''
        n_colours = len(fe.PALETTE)

        colours = fe.feature_colours(np.arange(n_colours + 1))

        assert colours[n_colours] == fe.PALETTE[0]
        assert f"{n_colours + 1} features share {n_colours} colours" in (
            capsys.readouterr().out
        )

    def test_case_indices_reject_time_before_the_cache(self) -> None:
        r'''A time before the first snapshot is not cached.'''
        stamps = _make_stamps()
        early = np.array(["2019-12-31T18"], dtype="datetime64[h]")

        with pytest.raises(ValueError, match="2019-12-31T18"):
            fe.case_indices(stamps, early, pathlib.Path("test.npy"))
