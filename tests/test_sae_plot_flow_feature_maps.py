# -*- coding: utf-8 -*-
r'''Tests for MyModel/flow_sae/plot_flow_sae_feature_maps.py.

Writes a small strict flow test cache -- two Euler steps stacked in
blocks, 512 tokens, eight snapshots across a year boundary -- and a
strict online SAE, then draws the leading features of each step end to
end: the atlases against direct encoding of each block, the period
selection, the column of ranks at the other step, the titles, the reuse
of saved atlases and the restored plot settings; plus the helpers and
the error conditions.
'''

# System modules
import os
import pathlib

# External modules
import numpy as np
import pytest
import torch

# Internal modules
from MyModel.flow_sae import plot_flow_sae_feature_maps as pfm
from evaluation.sae import plot_sae_feature_maps as fm
from MyModel.interpret import (
    TopKSAE,
    initialise_sae,
    load_sae_checkpoint,
    token_coordinates,
)


SEED = 19921225
ONLINE = "sample_centered_unit_norm_online"
N_INPUT = 8
N_DICT = 16
K = 3
N_SNAPSHOTS = 8
N_TOKENS = 512
CACHED_STEPS = np.array([0, 24])
PSEUDO_TIMES = np.array([0.0, 0.96])
FIRST_TIME = np.datetime64("2020-12-31T12", "h")
DICT_NAME = f"dict_m{N_DICT}_k{K}"
WHOLE_LABEL = "20201231T12-20210102T06"
WHOLE_TITLE = "2020-12-31T12 to 2021-01-02T06"
DAY_LABEL = "20210101T00-20210101T18"
ZONAL_SUFFIX = (
    ", zonal mean removed (eddy = share of the map's variance left)"
)
FM_SETTINGS = (
    "MODE", "ATLAS", "OUTPUT_PATH", "SUMMARY_PATH", "ZONAL_OUTPUT_PATH",
    "FIGURE_TITLE", "N_FEATURES", "N_COLUMNS", "RANK_BY", "FIELD",
    "UPSAMPLE", "UPSAMPLE_METHOD",
)
CLOSE = {"rtol": 1e-5, "atol": 1e-7}


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_stamps(n_snapshots: int = N_SNAPSHOTS) -> np.ndarray:
    r'''Return six-hourly stamps from FIRST_TIME.'''
    return FIRST_TIME + np.arange(n_snapshots) * np.timedelta64(6, "h")


def _make_unix_ns(stamps: np.ndarray) -> np.ndarray:
    r'''Return stamps as float64 Unix nanoseconds, as caches store them.'''
    nanoseconds = stamps.astype("datetime64[ns]").astype(np.int64)
    return nanoseconds.astype(np.float64)


def _make_meta(times: np.ndarray, **overrides: object) -> dict:
    r'''Return the metadata of a strict flow test cache.'''
    token_lon, token_lat = token_coordinates(degrees=True)
    meta = {
        "mean": np.zeros(N_INPUT, dtype=np.float32),
        "scale": np.float64(1.0),
        "layer_index": np.int64(7),
        "n_snapshots": np.int64(CACHED_STEPS.size * times.size),
        "token_lon": token_lon,
        "token_lat": token_lat,
        "times": np.tile(_make_unix_ns(times), CACHED_STEPS.size),
        "split": np.asarray("test"),
        "ckpt_path": np.asarray("data/models/flow_stub_run/best.ckpt"),
        "load_ema": np.asarray(True),
        "normalisation_mode": np.asarray(ONLINE),
        "model_kind": np.asarray("flow"),
        "cached_euler_steps": CACHED_STEPS,
        "cached_pseudo_times": PSEUDO_TIMES,
        "integration_steps": np.int64(25),
        "n_dataset_snapshots": np.int64(times.size),
    }
    meta.update(overrides)
    return meta


def _create_flow_cache(cache_dir: pathlib.Path) -> pathlib.Path:
    r'''Write a strict flow test cache whose two steps differ.'''
    times = _make_stamps()
    rng = np.random.default_rng(seed=SEED)
    shape = (times.size, N_TOKENS, N_INPUT)
    early = rng.normal(size=shape)
    late = rng.normal(size=shape) + 3.0 * rng.normal(size=N_INPUT)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(
        cache_dir / "test.npy",
        np.concatenate([early, late]).astype(np.float32),
    )
    np.savez(cache_dir / "test_meta.npz", **_make_meta(times))
    return cache_dir / "test.npy"


def _create_sae_checkpoint(
        path: pathlib.Path,
        mode: str = ONLINE,
) -> pathlib.Path:
    r'''Write a randomly initialised strict SAE checkpoint.'''
    sae = TopKSAE(
        n_input=N_INPUT, n_dict=N_DICT, k=K, k_aux=4,
        encoder_bias=False, unit_norm_decoder=True,
        normalisation_mode=mode,
    )
    initialise_sae(sae, generator=torch.Generator().manual_seed(SEED))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": sae.state_dict(),
            "n_input": N_INPUT,
            "n_dict": N_DICT,
            "k": K,
            "k_aux": 4,
            "encoder_bias": False,
            "unit_norm_decoder": True,
            "normalisation_mode": mode,
        },
        path,
    )
    return path


def _make_direct_codes(
        flow_cache: dict,
        block: int,
        first: int = 0,
        stop: int = N_SNAPSHOTS,
) -> np.ndarray:
    r'''Encode a block's rows in one call, without the script.'''
    sae = load_sae_checkpoint(str(flow_cache["sae_path"]))
    cache = np.load(flow_cache["cache_path"])
    offset = block * N_SNAPSHOTS
    rows = torch.from_numpy(cache[offset + first:offset + stop])
    with torch.no_grad():
        codes, _ = sae.encode(rows.reshape(-1, N_INPUT))
    return codes.reshape(stop - first, N_TOKENS, N_DICT).double().numpy()


def _make_expected_atlas(codes: np.ndarray) -> dict:
    r'''Return the atlas statistics of directly encoded latents.'''
    fired = codes != 0
    count = fired.sum(axis=(0, 1)).astype(np.float64)
    total = codes.sum(axis=(0, 1))
    return {
        "geo_mean": codes.mean(axis=0).T.reshape(N_DICT, 32, 16),
        "geo_rate": fired.mean(axis=0).T.reshape(N_DICT, 32, 16),
        "fire_rate": count / float(codes.shape[0] * N_TOKENS),
        "mean_act": np.divide(
            total, count, out=np.zeros_like(total), where=count > 0,
        ),
        "max_act": codes.max(axis=(0, 1)),
        "total": total,
    }


def _make_output(flow_cache: dict, label: str, step: int) -> pathlib.Path:
    r'''Return the figure path the script writes for a step.'''
    name = f"maps_m{N_DICT}_k{K}_test{label}_step{step:02d}.png"
    return flow_cache["output_dir"] / name


def _make_atlas_path(
        flow_cache: dict,
        label: str,
        step: int,
) -> pathlib.Path:
    r'''Return the atlas path the script writes for a step.'''
    name = f"atlas_sae_best_test{label}_step{step:02d}"
    return flow_cache["output_dir"] / "cache" / DICT_NAME / name / "atlas.npz"


def _load_npz(path: pathlib.Path) -> dict:
    r'''Return the arrays of an npz file.'''
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _read_csv(path: pathlib.Path) -> tuple:
    r'''Return the header and the rows of a CSV file.'''
    lines = path.read_text().splitlines()
    return lines[0].split(","), [line.split(",") for line in lines[1:]]


def _make_rank_atlas(totals: list) -> dict:
    r'''Return an atlas whose features have constant maps.'''
    token_lon, token_lat = token_coordinates(degrees=True)
    geo_mean = np.stack([
        np.full((32, 16), value / N_TOKENS, dtype=np.float32)
        for value in totals
    ])
    return {
        "geo_mean": geo_mean,
        "geo_rate": np.ones_like(geo_mean),
        "token_lon": token_lon,
        "token_lat": token_lat,
        "n_snapshots": np.int64(1),
    }


@pytest.fixture()
def flow_cache(
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
) -> dict:
    r'''
    Write a flow test cache and an SAE, and point the script at them.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest fixture providing a temporary directory.
    monkeypatch : pytest.MonkeyPatch
        Pytest fixture for attribute patching.

    Returns
    -------
    dict
        The ``cache_dir``, ``cache_path``, ``sae_path`` and the figure
        ``output_dir``.
    '''
    cache_dir = tmp_path / "cache"
    cache_path = _create_flow_cache(cache_dir)
    sae_path = _create_sae_checkpoint(
        cache_dir / DICT_NAME / "sae_best.pt",
    )
    output_dir = tmp_path / "figures"
    settings = {
        "LAYER_INDEX": 7,
        "CACHE_DIR": cache_dir,
        "DICT_NAME": DICT_NAME,
        "SAE_CHECKPOINT": "sae_best.pt",
        "SAE_PATH": sae_path,
        "EVAL_CACHE": cache_path,
        "START_TIME": "",
        "END_TIME": "",
        "EULER_STEPS": "",
        "MODEL_LABEL": "",
        "OUTPUT_DIR": output_dir,
        "OUTPUT_PREFIX": "maps",
        "N_FEATURES": 4,
        "N_COLUMNS": 2,
        "RANK_BY": "total",
        "FIELD": "geo_mean",
        "UPSAMPLE": True,
        "UPSAMPLE_METHOD": "bilinear",
        "SNAPSHOTS_PER_BATCH": 3,
        "RECOMPUTE": False,
        "DEVICE": "cpu",
        "LOG_EVERY": 1,
    }
    for name, value in settings.items():
        monkeypatch.setattr(pfm, name, value)
    monkeypatch.setattr(fm, "PLOT_DPI", 20)
    monkeypatch.setattr(fm, "HAS_CARTOPY", False)
    return {
        "cache_dir": cache_dir,
        "cache_path": cache_path,
        "sae_path": sae_path,
        "output_dir": output_dir,
    }


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestPlotFlowFeatureMapsFunctional:
    r'''End-to-end tests for the per-step flow feature maps.'''

    def test_atlas_separates_noise_variants(
            self, flow_cache: dict, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        original = pfm._atlas_path("2020", "test", 1)
        other = flow_cache["cache_dir"].with_name("cache_noise2")
        monkeypatch.setattr(pfm, "EVAL_CACHE", other / "test.npy")
        variant = pfm._atlas_path("2020", "test", 1)
        assert variant == (original.parents[1] / "cache_noise2"
                           / original.parent.name / original.name)

    def test_main_writes_maps_tables_and_atlases_per_step(
            self,
            flow_cache: dict,
    ) -> None:
        r'''main writes both figures, the table and the atlas per step.'''
        pfm.main()

        for step in (1, 25):
            output = _make_output(flow_cache, WHOLE_LABEL, step)
            assert output.exists()
            assert output.with_name(
                f"{output.stem}_zonal_anomaly.png"
            ).exists()
            assert output.with_suffix(".csv").exists()
            assert _make_atlas_path(flow_cache, WHOLE_LABEL, step).exists()

    def test_main_atlases_match_direct_encoding_of_each_block(
            self,
            flow_cache: dict,
    ) -> None:
        r'''Each step's atlas reduces only its own block of the cache.'''
        pfm.main()

        for block, step in enumerate((1, 25)):
            atlas = _load_npz(
                _make_atlas_path(flow_cache, WHOLE_LABEL, step)
            )
            expected = _make_expected_atlas(
                _make_direct_codes(flow_cache, block)
            )
            for key in (
                    "geo_mean", "geo_rate", "fire_rate", "mean_act",
                    "max_act",
            ):
                np.testing.assert_allclose(
                    atlas[key], expected[key], **CLOSE,
                )
            assert int(atlas["n_snapshots"]) == N_SNAPSHOTS
            assert int(atlas["euler_step"]) == step
            assert int(atlas["k"]) == K
            assert float(atlas["pseudo_time"]) == pytest.approx(
                PSEUDO_TIMES[block]
            )

    def test_main_tables_rank_by_own_total_and_add_other_step_rank(
            self,
            flow_cache: dict,
    ) -> None:
        r'''CSV rows follow the step's total; the last column the other's.'''
        pfm.main()

        for block, (step, other) in enumerate(((1, 25), (25, 1))):
            header, rows = _read_csv(
                _make_output(flow_cache, WHOLE_LABEL, step)
                .with_suffix(".csv")
            )
            own = _make_expected_atlas(
                _make_direct_codes(flow_cache, block)
            )["total"]
            rival = _make_expected_atlas(
                _make_direct_codes(flow_cache, 1 - block)
            )["total"]
            features = [int(row[1]) for row in rows]
            other_ranks = [int(row[-1]) for row in rows]
            assert header[:3] == ["rank", "feature", "total_score"]
            assert header[-2:] == [
                "eddy_fraction", f"rank_at_step_{other}",
            ]
            np.testing.assert_allclose(
                own[features], np.sort(own)[::-1][:len(rows)], **CLOSE,
            )
            np.testing.assert_allclose(
                rival[features],
                np.sort(rival)[::-1][np.asarray(other_ranks) - 1],
                **CLOSE,
            )

    def test_main_titles_name_model_step_and_period(
            self,
            flow_cache: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Both figures of a step carry its model, step, t and period.'''
        titles = []
        original = fm._render_grid

        def _recording(*args: object, **kwargs: object) -> object:
            titles.append(args[7])
            return original(*args, **kwargs)

        monkeypatch.setattr(fm, "_render_grid", _recording)

        pfm.main()

        first = f"flow_stub_run, Euler step 1 (t = 0.00), test {WHOLE_TITLE}"
        last = f"flow_stub_run, Euler step 25 (t = 0.96), test {WHOLE_TITLE}"
        assert titles == [
            first, first + ZONAL_SUFFIX, last, last + ZONAL_SUFFIX,
        ]

    def test_main_period_selects_complete_sub_grid(
            self,
            flow_cache: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''START_TIME and END_TIME restrict every step to the period.'''
        monkeypatch.setattr(pfm, "START_TIME", "2021-01-01")
        monkeypatch.setattr(pfm, "END_TIME", "2021-01-02")

        pfm.main()

        atlas = _load_npz(_make_atlas_path(flow_cache, DAY_LABEL, 25))
        expected = _make_expected_atlas(
            _make_direct_codes(flow_cache, 1, first=2, stop=6)
        )
        np.testing.assert_allclose(
            atlas["geo_mean"], expected["geo_mean"], **CLOSE,
        )
        assert int(atlas["n_snapshots"]) == 4
        assert str(atlas["period_start"]) == "2021-01-01T00"
        assert str(atlas["period_end"]) == "2021-01-02T00"
        assert _make_output(flow_cache, DAY_LABEL, 1).exists()

    def test_main_reuses_matching_atlas_without_encoding(
            self,
            flow_cache: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A second run reads the saved atlases instead of encoding.'''
        pfm.main()

        def _fail(*args: object, **kwargs: object) -> dict:
            raise AssertionError("re-encoded a saved atlas")

        monkeypatch.setattr(pfm, "compute_step_atlas", _fail)

        pfm.main()

        assert _make_output(flow_cache, WHOLE_LABEL, 25).exists()

    def test_main_recompute_encodes_again(
            self,
            flow_cache: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''RECOMPUTE encodes every step again despite saved atlases.'''
        pfm.main()
        blocks = []
        original = pfm.compute_step_atlas

        def _counting(*args: object, **kwargs: object) -> dict:
            blocks.append(args[3])
            return original(*args, **kwargs)

        monkeypatch.setattr(pfm, "compute_step_atlas", _counting)
        monkeypatch.setattr(pfm, "RECOMPUTE", True)

        pfm.main()

        assert blocks == [0, 1]

    def test_main_rebuilds_atlas_of_retrained_sae(
            self,
            flow_cache: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A newer SAE checkpoint invalidates the saved atlases.'''
        pfm.main()
        stat = flow_cache["sae_path"].stat()
        os.utime(
            flow_cache["sae_path"],
            ns=(stat.st_atime_ns, stat.st_mtime_ns + 10 ** 9),
        )
        blocks = []
        original = pfm.compute_step_atlas

        def _counting(*args: object, **kwargs: object) -> dict:
            blocks.append(args[3])
            return original(*args, **kwargs)

        monkeypatch.setattr(pfm, "compute_step_atlas", _counting)

        pfm.main()

        assert blocks == [0, 1]

    def test_main_warns_about_other_period_than_deterministic(
            self,
            flow_cache: dict,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''A period other than the deterministic one is announced.'''
        pfm.main()

        assert "not directly comparable" in capsys.readouterr().out

    def test_main_restores_plot_settings(self, flow_cache: dict) -> None:
        r'''plot_sae_feature_maps keeps its own settings after main.'''
        before = {name: getattr(fm, name) for name in FM_SETTINGS}

        pfm.main()

        assert {name: getattr(fm, name) for name in FM_SETTINGS} == before


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestPlotFlowFeatureMapsUnittest:
    r'''Isolated unit tests for the flow feature-map helpers.'''

    def test_period_labels_name_whole_years(self) -> None:
        r'''Whole years are named by their first and last year.'''
        labels = pfm._period_labels(
            np.datetime64("2020-01-01T00", "h"),
            np.datetime64("2022-01-01T00", "h"),
        )

        assert labels == ("2020-2021", "2020–2021")

    def test_period_labels_name_single_year(self) -> None:
        r'''One whole year is named by that year alone.'''
        labels = pfm._period_labels(
            np.datetime64("2020-01-01T00", "h"),
            np.datetime64("2021-01-01T00", "h"),
        )

        assert labels == ("2020", "2020")

    def test_period_labels_name_partial_period_by_times(self) -> None:
        r'''Other periods are named by their first and last time.'''
        labels = pfm._period_labels(
            np.datetime64("2020-12-31T12", "h"),
            np.datetime64("2021-01-02T12", "h"),
        )

        assert labels == (WHOLE_LABEL, WHOLE_TITLE)

    def test_default_period_is_that_of_deterministic_maps(self) -> None:
        r'''The default period is plot_sae_feature_maps's online one.'''
        assert pfm.DEFAULT_START_TIME == fm.ONLINE_START_TIME
        assert pfm.DEFAULT_END_TIME == fm.ONLINE_END_TIME

    def test_default_period_selects_2020_of_test_store(self) -> None:
        r'''On the 2020-2021 test record the default keeps 1,464 times.'''
        stamps = np.arange(
            np.datetime64("2020-01-01T00", "h"),
            np.datetime64("2021-12-31T18", "h"),
            np.timedelta64(6, "h"),
        )

        first, stop, start, end = pfm._resolve_period(
            stamps, pfm.DEFAULT_START_TIME, pfm.DEFAULT_END_TIME,
        )

        assert stamps.size == 2923
        assert (first, stop) == (0, fm.EXPECTED_ONLINE_SNAPSHOTS)
        assert pfm._period_labels(start, end) == ("2020", "2020")
        assert pfm._matches_deterministic_period(start, end)

    def test_matches_deterministic_period_rejects_whole_cache(self) -> None:
        r'''The 2020-2021 period is not that of the deterministic maps.'''
        assert not pfm._matches_deterministic_period(
            np.datetime64("2020-01-01T00", "h"),
            np.datetime64("2022-01-01T00", "h"),
        )

    def test_resolve_period_defaults_to_whole_record(self) -> None:
        r'''Without bounds the period is every snapshot of the cache.'''
        stamps = _make_stamps()

        first, stop, start, end = pfm._resolve_period(stamps)

        assert (first, stop) == (0, N_SNAPSHOTS)
        assert start == stamps[0]
        assert end == stamps[-1] + np.timedelta64(6, "h")

    def test_select_steps_defaults_to_every_cached_step(self) -> None:
        r'''An empty selection returns the cached steps from 1.'''
        meta = _make_meta(_make_stamps())

        steps = pfm._select_steps(meta)

        assert steps == [(0, 1, 0.0), (1, 25, 0.96)]

    def test_select_steps_keeps_order_without_repeats(self) -> None:
        r'''Requested steps keep their order and appear once.'''
        meta = _make_meta(_make_stamps())

        steps = pfm._select_steps(meta, "25, 1,25")

        assert steps == [(1, 25, 0.96), (0, 1, 0.0)]

    def test_model_label_defaults_to_flow_matching(self) -> None:
        r'''Titles name the model Flow matching unless told otherwise.'''
        assert pfm.MODEL_LABEL == "Flow matching"

    def test_model_label_prefers_explicit_name(self) -> None:
        r'''An explicit label wins over the checkpoint directory.'''
        meta = _make_meta(_make_stamps())

        assert pfm._model_label(meta) == "flow_stub_run"
        assert pfm._model_label(meta, "other") == "other"

    def test_figure_title_formats_step_and_time(self) -> None:
        r'''The title names model, step, t to two decimals and period.'''
        title = pfm._figure_title("flow_train_003", 25, 0.96, "test", "2020")

        assert title == "flow_train_003, Euler step 25 (t = 0.96), test 2020"

    def test_feature_ranks_order_by_total_score(self) -> None:
        r'''The largest total ranks first.'''
        ranks = pfm.feature_ranks(_make_rank_atlas([2.0, 5.0, 1.0]))

        np.testing.assert_array_equal(ranks, [2, 1, 3])

    def test_feature_ranks_restore_rank_by(self) -> None:
        r'''Ranking by another score leaves the script's RANK_BY alone.'''
        before = fm.RANK_BY

        pfm.feature_ranks(_make_rank_atlas([2.0, 5.0]), "contribution")

        assert fm.RANK_BY == before

    def test_add_other_step_ranks_appends_one_column_per_step(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Every row gains the rank of its feature at each other step.'''
        path = tmp_path / "maps.csv"
        path.write_text("rank,feature,total_score\n1,2,5\n2,0,3\n")

        features = pfm.add_other_step_ranks(
            path, {25: np.array([7, 8, 9]), 13: np.array([1, 2, 3])},
        )

        header, rows = _read_csv(path)
        assert features == [2, 0]
        assert header == [
            "rank", "feature", "total_score",
            "rank_at_step_25", "rank_at_step_13",
        ]
        assert rows == [["1", "2", "5", "9", "3"], ["2", "0", "3", "7", "1"]]

    def test_patched_restores_attributes_on_error(self) -> None:
        r'''_patched restores the attributes when the block raises.'''
        before = fm.N_FEATURES

        with pytest.raises(RuntimeError, match="inside"):
            with pfm._patched(fm, {"N_FEATURES": before + 7}):
                assert fm.N_FEATURES == before + 7
                raise RuntimeError("inside")

        assert fm.N_FEATURES == before

    def test_shared_leading_counts_common_features(self) -> None:
        r'''Each pair of steps counts the features both lead with.'''
        shared = pfm._shared_leading(
            {25: [5, 3, 9], 1: [3, 4, 5], 13: [0]},
        )

        assert shared == {(1, 13): 0, (1, 25): 2, (13, 25): 0}

    def test_reusable_atlas_requires_same_provenance(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A saved atlas is reused only with the provenance it records.'''
        path = pfm.save_atlas(
            {"euler_step": np.int64(1), "geo_mean": np.zeros(2)},
            tmp_path / "atlas" / "atlas.npz",
        )

        same = pfm._reusable_atlas(path, {"euler_step": np.int64(1)})
        other = pfm._reusable_atlas(path, {"euler_step": np.int64(25)})
        absent = pfm._reusable_atlas(path, {"period_end": "2021"})

        assert set(same) == {"euler_step", "geo_mean"}
        assert other is None
        assert absent is None
        assert not path.with_name("atlas.partial.npz").exists()

    def test_encode_rows_is_independent_of_batch_size(
            self,
            flow_cache: dict,
    ) -> None:
        r'''Batches of one and of five snapshots give the same sums.'''
        sae = load_sae_checkpoint(str(flow_cache["sae_path"]))
        cache = np.load(flow_cache["cache_path"], mmap_mode="r")
        device = torch.device("cpu")

        single, n_single = pfm._encode_rows(sae, cache, 0, 8, device, 1)
        grouped, n_grouped = pfm._encode_rows(sae, cache, 0, 8, device, 5)

        assert n_single == n_grouped == N_SNAPSHOTS
        for key in ("fire_count", "act_sum", "act_max", "geo_sum"):
            np.testing.assert_allclose(single[key], grouped[key], **CLOSE)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestPlotFlowFeatureMapsErrors:
    r'''Error condition tests for the flow feature maps.'''

    def test_validate_flow_meta_rejects_deterministic_cache(self) -> None:
        r'''A cache without model_kind flow is refused.'''
        meta = _make_meta(_make_stamps(), model_kind=np.asarray("det"))

        with pytest.raises(ValueError, match="not a flow cache"):
            pfm._validate_flow_meta(meta, pathlib.Path("test.npy"), 7)

    def test_validate_flow_meta_rejects_other_normalisation(self) -> None:
        r'''A flow cache of another normalisation is refused.'''
        meta = _make_meta(
            _make_stamps(),
            normalisation_mode=np.asarray("centered_mean_norm"),
        )

        with pytest.raises(ValueError, match="strict"):
            pfm._validate_flow_meta(meta, pathlib.Path("test.npy"), 7)

    def test_validate_flow_meta_rejects_other_block(self) -> None:
        r'''A cache of another block than LAYER_INDEX is refused.'''
        meta = _make_meta(_make_stamps())

        with pytest.raises(ValueError, match="LAYER_INDEX=3"):
            pfm._validate_flow_meta(meta, pathlib.Path("test.npy"), 3)

    def test_validate_cache_rejects_other_token_count(self) -> None:
        r'''A cache without 512 tokens cannot be drawn as maps.'''
        meta = _make_meta(_make_stamps())

        with pytest.raises(ValueError, match="512 tokens"):
            pfm._validate_cache(
                np.zeros((2, 256, N_INPUT)), meta, pathlib.Path("t.npy"),
            )

    def test_validate_cache_rejects_flat_cache(self) -> None:
        r'''A cache that is not three-dimensional is refused.'''
        meta = _make_meta(_make_stamps())

        with pytest.raises(ValueError, match="rows, tokens, features"):
            pfm._validate_cache(
                np.zeros((2, N_INPUT)), meta, pathlib.Path("t.npy"),
            )

    def test_load_meta_rejects_missing_metadata(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A cache without its metadata file is refused.'''
        with pytest.raises(FileNotFoundError, match="test_meta.npz"):
            pfm._load_meta(tmp_path / "test.npy")

    def test_snapshot_times_rejects_row_mismatch(self) -> None:
        r'''Rows that are not steps times snapshots are refused.'''
        meta = _make_meta(_make_stamps())

        with pytest.raises(ValueError, match="15 rows"):
            pfm._snapshot_times(meta, 15)

    def test_snapshot_times_rejects_short_time_record(self) -> None:
        r'''Metadata with fewer times than rows is refused.'''
        meta = _make_meta(_make_stamps())
        meta["times"] = meta["times"][:N_SNAPSHOTS]

        with pytest.raises(ValueError, match="times for 16 rows"):
            pfm._snapshot_times(meta, 2 * N_SNAPSHOTS)

    def test_snapshot_times_rejects_blocks_of_other_snapshots(self) -> None:
        r'''A step block holding other snapshots than block 0 is refused.'''
        meta = _make_meta(_make_stamps())
        meta["times"] = meta["times"].copy()
        meta["times"][-1] += 6 * 3600 * 1e9

        with pytest.raises(ValueError, match="Block 1"):
            pfm._snapshot_times(meta, 2 * N_SNAPSHOTS)

    def test_snapshot_times_rejects_empty_record(self) -> None:
        r'''Metadata without cached steps is refused.'''
        meta = _make_meta(
            _make_stamps(), cached_euler_steps=np.array([], dtype=int),
        )

        with pytest.raises(ValueError, match="no cached step"):
            pfm._snapshot_times(meta, 0)

    def test_select_steps_rejects_uncached_step(self) -> None:
        r'''A step that the cache does not hold is refused.'''
        meta = _make_meta(_make_stamps())

        with pytest.raises(ValueError, match=r"\[3\] are not cached"):
            pfm._select_steps(meta, "3")

    def test_select_steps_rejects_non_integer(self) -> None:
        r'''A selection that is not a list of integers is refused.'''
        meta = _make_meta(_make_stamps())

        with pytest.raises(ValueError, match="integers"):
            pfm._select_steps(meta, "last")

    def test_select_steps_rejects_empty_list(self) -> None:
        r'''A selection of separators only is refused.'''
        meta = _make_meta(_make_stamps())

        with pytest.raises(ValueError, match="selects no step"):
            pfm._select_steps(meta, " , ")

    def test_resolve_period_rejects_reversed_period(self) -> None:
        r'''An end before the start is refused.'''
        with pytest.raises(ValueError, match="must follow"):
            pfm._resolve_period(
                _make_stamps(), "2021-01-02", "2021-01-01",
            )

    def test_resolve_period_rejects_period_without_snapshots(self) -> None:
        r'''A period outside the cache is refused.'''
        with pytest.raises(ValueError, match="contains no cached"):
            pfm._resolve_period(
                _make_stamps(), "2030-01-01", "2030-01-02",
            )

    def test_resolve_period_rejects_gap(self) -> None:
        r'''A period with a missing six-hour snapshot is refused.'''
        stamps = np.delete(_make_stamps(), 3)

        with pytest.raises(ValueError, match="complete continuous"):
            pfm._resolve_period(stamps)

    def test_main_rejects_unknown_ranking(
            self,
            flow_cache: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''An unknown RANK_BY is refused before any encoding.'''
        monkeypatch.setattr(pfm, "RANK_BY", "peak")

        with pytest.raises(ValueError, match="RANK_BY='peak'"):
            pfm.main()

    def test_main_rejects_batch_below_one(
            self,
            flow_cache: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''SNAPSHOTS_PER_BATCH below one is refused.'''
        monkeypatch.setattr(pfm, "SNAPSHOTS_PER_BATCH", 0)

        with pytest.raises(ValueError, match="SNAPSHOTS_PER_BATCH"):
            pfm.main()

    def test_main_rejects_missing_sae(
            self,
            flow_cache: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A missing SAE checkpoint is reported by name.'''
        monkeypatch.setattr(
            pfm, "SAE_PATH", flow_cache["cache_dir"] / "missing.pt",
        )

        with pytest.raises(FileNotFoundError, match="SAE checkpoint"):
            pfm.main()

    def test_main_rejects_sae_of_other_normalisation(
            self,
            flow_cache: dict,
    ) -> None:
        r'''An SAE trained in another space does not encode the cache.'''
        _create_sae_checkpoint(
            flow_cache["sae_path"], mode="sample_centered_unit_norm",
        )

        with pytest.raises(ValueError, match="normalisation mode"):
            pfm.main()

    def test_main_rejects_other_block(
            self,
            flow_cache: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A cache of another block than LAYER_INDEX is refused.'''
        monkeypatch.setattr(pfm, "LAYER_INDEX", 3)

        with pytest.raises(ValueError, match="LAYER_INDEX=3"):
            pfm.main()


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestPlotFlowFeatureMapsEdgeCases:
    r'''Boundary condition tests for the flow feature maps.'''

    def test_main_single_step_adds_no_rank_column(
            self,
            flow_cache: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''With one step there is no other step to rank against.'''
        monkeypatch.setattr(pfm, "EULER_STEPS", "25")

        pfm.main()

        header, _ = _read_csv(
            _make_output(flow_cache, WHOLE_LABEL, 25).with_suffix(".csv")
        )
        assert header[-1] == "eddy_fraction"
        assert not _make_output(flow_cache, WHOLE_LABEL, 1).exists()

    def test_main_period_of_one_snapshot(
            self,
            flow_cache: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A period of a single analysis time is drawn from that row.'''
        monkeypatch.setattr(pfm, "START_TIME", "2021-01-01T00")
        monkeypatch.setattr(pfm, "END_TIME", "2021-01-01T06")
        monkeypatch.setattr(pfm, "EULER_STEPS", "1")

        pfm.main()

        label = "20210101T00-20210101T00"
        atlas = _load_npz(_make_atlas_path(flow_cache, label, 1))
        expected = _make_expected_atlas(
            _make_direct_codes(flow_cache, 0, first=2, stop=3)
        )
        assert int(atlas["n_snapshots"]) == 1
        np.testing.assert_allclose(
            atlas["geo_mean"], expected["geo_mean"], **CLOSE,
        )

    def test_main_explicit_model_label_in_title(
            self,
            flow_cache: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''MODEL_LABEL replaces the checkpoint directory in the title.'''
        titles = []
        original = fm._render_grid

        def _recording(*args: object, **kwargs: object) -> object:
            titles.append(args[7])
            return original(*args, **kwargs)

        monkeypatch.setattr(fm, "_render_grid", _recording)
        monkeypatch.setattr(pfm, "MODEL_LABEL", "Flow matching")
        monkeypatch.setattr(pfm, "EULER_STEPS", "1")

        pfm.main()

        assert titles[0].startswith("Flow matching, Euler step 1 ")
