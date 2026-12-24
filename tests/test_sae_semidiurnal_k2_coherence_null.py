# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/semidiurnal_k2_coherence_null.py.

Covers the single encoding pass (hourly means, activity, target maps),
the saved means, the feature table and its control groups, the
placement of the targets, the hour-permutation nulls of coherence and
amplitude, the figure, and end-to-end runs on a synthetic migrating
tide: two target features carry the wave with opposite signs, MSLP and
W500 carry it moved by known shifts, and the other features are dense
noise, active noise, sparse firings and silence.
'''

# System modules
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr

# Internal modules
from evaluation.sae import plot_sae_feature_hourly_mean_maps as hourly
from evaluation.sae import plot_sae_feature_peak_variables as peaks
from evaluation.sae import semidiurnal_contrast_wavenumber2 as k2
from evaluation.sae import semidiurnal_k2_coherence_null as null


SEED = 19921225
N_DAYS = 8
N_FEATURES = 6
TARGETS = [0, 1]
THRESHOLDS = {"dense": 0.9, "active": 0.5, "broad": 3}
LONGITUDE = 5.625 * np.arange(64)
LATITUDE = np.linspace(-87.1875, 87.1875, 32)
LEVELS = [500, 850]
VAR_NAMES = ["vertical_velocity", k2.MSLP_VARIABLE]
# Crest of each reference east of feature 0's, degrees.
SHIFTS = {"MSLP": -45.0, "W500": 60.0, "W850": 0.0}
PHASE = 0.7
# Feature 3 fires on the first tokens only; feature 4 at these pairs.
ACTIVE_TOKENS = 320
SPARSE_TIMES = [0, 1, 2, 3, 4]
SPARSE_TOKENS = [10, 20, 30, 40, 50]
# The analysis lacks 2020-01-03 06 UTC: seven complete days remain.
MISSING = 9
PERMUTATIONS = 50
STEM = "semidiurnal_k2_coherence_null_20200101_20200108"


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _IdentitySAEStub:
    r'''Encodes each input vector to its positive part.'''

    def __init__(self, width: int) -> None:
        self.n_input = width
        self.n_dict = width

    def encode(self, values: torch.Tensor) -> tuple[torch.Tensor, None]:
        return values.clamp(min=0.0), None


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_times(n_days: int, start: str = "2020-01-01") -> np.ndarray:
    r'''Six-hourly times of ``n_days`` days.'''
    return pd.date_range(start, periods=4 * n_days, freq="6h").values


def _wave(times: np.ndarray, shift: float) -> np.ndarray:
    r'''Migrating S2 of cos(latitude) moved east by ``shift``.

    Returns ``(time, 64, 32)``; its contrast is
    ``cos(phi) cos(2 (lambda - shift) - PHASE)``.
    '''
    lam = np.deg2rad(LONGITUDE - shift)[None, :, None]
    phi = np.deg2rad(LATITUDE)[None, None, :]
    hours = pd.DatetimeIndex(times).hour.to_numpy(float)[:, None, None]
    sun = 2.0 * np.pi * hours / 24.0
    return np.cos(phi) * np.cos(2.0 * (lam + sun) - PHASE)


def _token_wave(times: np.ndarray, shift: float = 0.0) -> np.ndarray:
    r'''The wave pooled on the token grid, ``(time, 512)``.'''
    return k2.patch_mean(_wave(times, shift), LATITUDE).reshape(
        len(times), -1)


def _token_weights() -> np.ndarray:
    r'''cos(latitude) of the token rows, (32, 16).'''
    lat = LATITUDE.reshape(16, 2).mean(axis=1)
    return np.broadcast_to(np.cos(np.deg2rad(lat)), (32, 16))


def _reference(times: np.ndarray, shift: float) -> np.ndarray:
    r'''D_k2 of the unit token wave moved by ``shift``, (32, 16).'''
    maps = _token_wave(times, shift).reshape(-1, 4, 32, 16).mean(axis=0)
    return k2.keep_wavenumber(k2.semidiurnal_contrast(maps))


def _make_cache(times: np.ndarray) -> np.ndarray:
    r'''Inputs whose positive parts are the six synthetic features.

    0: 2 + 0.5 wave, 1: 2 - 0.5 wave, 2: dense noise, 3: noise on
    ``ACTIVE_TOKENS`` tokens, 4: five sparse firings, 5: silent.
    '''
    rng = np.random.default_rng(seed=SEED)
    noise = 0.05 * rng.normal(size=(len(times), 512, N_FEATURES))
    wave = _token_wave(times)
    cache = np.full((len(times), 512, N_FEATURES), -1.0)
    cache[..., 0] = 2.0 + 0.5 * wave + noise[..., 0]
    cache[..., 1] = 2.0 - 0.5 * wave + noise[..., 1]
    cache[..., 2] = 1.0 + noise[..., 2]
    cache[:, :ACTIVE_TOKENS, 3] = 1.0 + noise[:, :ACTIVE_TOKENS, 3]
    cache[SPARSE_TIMES, SPARSE_TOKENS, 4] = 1.0
    return cache.astype(np.float32)


def _encode(
        cache: np.ndarray,
        indices: np.ndarray | None = None,
        batch: int = 5,
) -> dict[str, np.ndarray]:
    r'''``encode_hourly_means`` of the stub on CPU.'''
    if indices is None:
        indices = np.arange(cache.shape[0])
    return null.encode_hourly_means(
        _IdentitySAEStub(cache.shape[-1]), cache, indices, indices % 4,
        TARGETS, torch.device("cpu"), batch,
    )


def _make_result() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    r'''Times and the encoding of the full synthetic cache.'''
    times = _make_times(N_DAYS)
    return times, _encode(_make_cache(times))


def _make_null_inputs() -> dict[str, object]:
    r'''Table, nulls and placements of the synthetic encoding.'''
    times, result = _make_result()
    references = {name: _reference(times, SHIFTS[name])
                  for name in ("MSLP", "W500")}
    weights = _token_weights()
    table = null.feature_table(result, references, weights, times.size,
                               TARGETS, THRESHOLDS)
    nulls = {}
    for index, target in enumerate(TARGETS):
        permuted = null.permutation_null(result["series"][:, index],
                                         references, weights,
                                         PERMUTATIONS)
        nulls.update({(target, name): values
                      for name, values in permuted.items()})
    percentiles = null.percentile_table(table, TARGETS,
                                        list(references), nulls)
    return {"table": table, "nulls": nulls, "percentiles": percentiles,
            "references": list(references)}


def _make_placement_table() -> pd.DataFrame:
    r'''Hand-made feature table: two targets and three controls.'''
    return pd.DataFrame({
        "feature": [0, 1, 2, 3, 4],
        "coherence_MSLP": [0.8, 0.9, 0.5, 0.7, np.nan],
        "k2_rms": [2.0, 1.0, 0.1, 0.2, 0.0],
        "dense": [False, False, True, True, False],
        "active": [False, False, True, True, True],
        "broad": [False, False, True, True, True],
    })


def _create_analysis(path: pathlib.Path,
                     times: np.ndarray) -> pathlib.Path:
    r'''Analysis zarr with MSLP and W carrying the shifted waves.'''
    truth = np.zeros((len(times), len(VAR_NAMES), len(LEVELS), 64, 32),
                     dtype=np.float32)
    truth[:, 1] = (101000.0 + 100.0 * _wave(times, SHIFTS["MSLP"]))[
        :, None]
    for index, level in enumerate(LEVELS):
        truth[:, 0, index] = 0.01 * _wave(times, SHIFTS[f"W{level}"])
    xr.Dataset(
        {"truth": (("time", "var_name", "level", "longitude",
                    "latitude"), truth)},
        coords={"time": np.asarray(times).astype("datetime64[ns]"),
                "var_name": VAR_NAMES, "level": LEVELS,
                "longitude": LONGITUDE, "latitude": LATITUDE},
    ).to_zarr(path, consolidated=True)
    return path


def _create_inputs(root: pathlib.Path) -> dict[str, object]:
    r'''Eight cache days and an analysis lacking one time.'''
    times = _make_times(N_DAYS)
    return {
        "cache": _make_cache(times),
        "stamps": times.astype("datetime64[h]"),
        "analysis": _create_analysis(root / "analysis.zarr",
                                     np.delete(times, MISSING)),
    }


def _patch_loaders(
        patch: pytest.MonkeyPatch,
        inputs: dict[str, object],
) -> None:
    r'''Serve the synthetic cache and stub instead of the files.'''

    def _load_inputs(args: object, device: object) -> tuple:
        return (inputs["cache"], inputs["stamps"],
                _IdentitySAEStub(N_FEATURES))

    def _load_cache(cache_path: pathlib.Path, start_time: str,
                    end_time: str) -> tuple:
        return (inputs["cache"], inputs["stamps"], "none",
                pathlib.Path(cache_path))

    patch.setattr(hourly, "_load_inputs", _load_inputs)
    patch.setattr(peaks, "_load_cache", _load_cache)


def _refuse_encoding(args: object, device: object) -> tuple:
    r'''Stand-in for the SAE loader when it must not be called.'''
    raise AssertionError("--reuse must not load the SAE.")


def _run_main(
        root: pathlib.Path,
        inputs: dict[str, object],
        *extra: str,
) -> pd.DataFrame:
    r'''Run ``main`` on the synthetic inputs, outputs in ``out``.'''
    return null.main([
        "--targets", *(str(target) for target in TARGETS),
        "--cache-path", str(root / "cache.npy"),
        "--sae-path", str(root / "sae.pt"),
        "--analysis-path", str(inputs["analysis"]),
        "--start-time", "2020-01-01T00", "--end-time", "2020-01-09T00",
        "--min-firings", str(THRESHOLDS["broad"]),
        "--permutations", str(PERMUTATIONS),
        "--snapshots-per-batch", "5", "--device", "cpu",
        "--block-times", "7", "--output-dir", str(root / "out"),
        "--dpi", "20", *extra,
    ])


def _legend_texts(axis: plt.Axes) -> list[str]:
    r'''Texts of the legend of ``axis``.'''
    return [text.get_text() for text in axis.get_legend().get_texts()]


# -----------------------------------------------------------
# Fixtures
# -----------------------------------------------------------

@pytest.fixture(scope="module")
def main_run(tmp_path_factory: pytest.TempPathFactory) -> dict:
    r'''
    Encode with ``main``, then rerun it with ``--reuse``.

    Parameters
    ----------
    tmp_path_factory : pytest.TempPathFactory
        Pytest factory of module-wide temporary directories.

    Returns
    -------
    dict
        ``out`` (output directory), ``encoded`` and ``reused``
        (percentile tables) and ``features`` (feature table of the
        encoding run).
    '''
    root = tmp_path_factory.mktemp("coherence_null")
    inputs = _create_inputs(root)
    with pytest.MonkeyPatch.context() as patch:
        _patch_loaders(patch, inputs)
        encoded = _run_main(root, inputs)
        features = pd.read_csv(root / "out" / f"{STEM}_features.csv")
        patch.setattr(hourly, "_load_inputs", _refuse_encoding)
        reused = _run_main(root, inputs, "--reuse")
    plt.close("all")
    return {"out": root / "out", "encoded": encoded, "reused": reused,
            "features": features}


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestCoherenceNullFunctional:
    r'''End-to-end runs of main on the synthetic tide.'''

    def test_main_writes_means_tables_and_figures(
            self,
            main_run: dict,
    ) -> None:
        r'''main writes the means NPZ, both CSVs, the PNG and the PDF.'''
        for suffix in ("_hourly_means.npz", "_features.csv",
                       "_percentiles.csv", ".png", ".pdf"):
            assert (main_run["out"] / f"{STEM}{suffix}").is_file()

    def test_main_saves_complete_days_only(self, main_run: dict) -> None:
        r'''The saved means hold the seven complete days and targets.'''
        path = main_run["out"] / f"{STEM}_hourly_means.npz"

        with np.load(path) as saved:
            times = saved["times"].astype("datetime64[h]")
            np.testing.assert_array_equal(saved["targets"], TARGETS)
            np.testing.assert_array_equal(saved["counts"], [7] * 4)
            assert saved["series"].shape == (28, 2, 512)
            assert saved["means"].shape == (N_FEATURES, 4, 512)

        assert times.size == 28
        assert np.datetime64("2020-01-03T00", "h") not in times

    def test_main_groups_follow_coverage_and_firings(
            self,
            main_run: dict,
    ) -> None:
        r'''Targets leave the groups; coverage and firings set the rest.'''
        features = main_run["features"]

        assert features.loc[features["target"], "feature"].tolist() == (
            TARGETS)
        for group, members in (("dense", [2]), ("active", [2, 3]),
                               ("broad", [2, 3, 4])):
            assert features.loc[features[group],
                                "feature"].tolist() == members

    def test_main_recovers_reference_shifts(self, main_run: dict) -> None:
        r'''Both targets cohere with MSLP and W500 at the known shifts.'''
        features = main_run["features"].set_index("feature")

        for name in ("MSLP", "W500"):
            np.testing.assert_allclose(
                features.loc[TARGETS, f"coherence_{name}"], 1.0,
                atol=2e-3,
            )
        np.testing.assert_allclose(
            features.loc[TARGETS, "shift_MSLP"], [45.0, -45.0], atol=1.0,
        )
        np.testing.assert_allclose(
            features.loc[TARGETS, "shift_W500"], [-60.0, 30.0], atol=1.0,
        )

    def test_main_places_targets_in_every_null(
            self,
            main_run: dict,
    ) -> None:
        r'''Each target has group, permutation and amplitude rows.'''
        percentiles = main_run["encoded"]

        assert len(percentiles) == len(TARGETS) * (2 * 4 + 1)
        first = percentiles[percentiles["target"] == 0]
        assert first["null"].tolist() == (
            ["dense", "active", "broad", "permutation"] * 2
            + ["permutation"])
        assert first["reference"].tolist() == (
            ["MSLP"] * 4 + ["W500"] * 4 + [null.AMPLITUDE])
        dense = first[first["null"] == "dense"]
        np.testing.assert_allclose(dense["percentile"], 100.0)
        np.testing.assert_array_equal(dense["rank"], [1, 1])
        np.testing.assert_array_equal(dense["n"], [1, 1])

    def test_main_amplitude_beats_every_shuffle(
            self,
            main_run: dict,
    ) -> None:
        r'''The wave amplitude exceeds all hour-shuffled amplitudes.'''
        percentiles = main_run["encoded"]
        rows = percentiles[percentiles["reference"] == null.AMPLITUDE]

        assert rows["target"].tolist() == TARGETS
        np.testing.assert_allclose(rows["p_value"],
                                   1.0 / (PERMUTATIONS + 1))
        np.testing.assert_allclose(rows["percentile"], 100.0)
        assert np.all(rows["value"] > rows["q99"])

    def test_main_reuse_reproduces_the_placements(
            self,
            main_run: dict,
    ) -> None:
        r'''--reuse gives the encoding run's placements, SAE unloaded.'''
        pd.testing.assert_frame_equal(
            main_run["reused"], main_run["encoded"], check_exact=False,
            rtol=1e-4,
        )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestCoherenceNullUnittest:
    r'''Isolated tests of encoding, tables, nulls and the figure.'''

    def test_build_parser_defaults(self) -> None:
        r'''Defaults: targets 6242 4208, W500, 1000 shuffles, seed.'''
        args = null.build_parser().parse_args([])

        assert args.targets == [6242, 4208]
        assert (args.w_level, args.permutations, args.seed) == (
            500, 1000, 19921225)
        assert (args.dense_coverage, args.active_coverage,
                args.min_firings) == (0.9, 0.5, 1000)
        assert not args.reuse

    def test_encode_hourly_means_matches_direct_means(self) -> None:
        r'''Means, counts, activity and target maps match NumPy.'''
        cache = _make_cache(_make_times(2))
        slots = np.arange(8) % 4
        acts = np.clip(cache.astype(np.float64), 0.0, None)

        result = _encode(cache, batch=3)

        expected = np.stack([acts[slots == hour].mean(axis=0)
                             for hour in range(4)])
        np.testing.assert_allclose(result["means"],
                                   expected.transpose(2, 0, 1),
                                   rtol=1e-12)
        np.testing.assert_array_equal(result["counts"], [2, 2, 2, 2])
        positive = acts > 0
        np.testing.assert_array_equal(result["firings"],
                                      positive.sum(axis=(0, 1)))
        np.testing.assert_array_equal(
            result["snapshots"], positive.any(axis=1).sum(axis=0))
        np.testing.assert_array_equal(
            result["tokens"], positive.any(axis=0).sum(axis=0))
        np.testing.assert_allclose(
            result["series"], acts[:, :, TARGETS].transpose(0, 2, 1))
        assert result["series"].dtype == np.float32

    def test_encode_hourly_means_reads_only_indexed_snapshots(
            self,
    ) -> None:
        r'''Snapshots outside ``indices`` add no means or firings.'''
        cache = _make_cache(_make_times(3))
        indices = np.arange(4, 12)

        result = _encode(cache, indices)

        reference = _encode(np.ascontiguousarray(cache[4:]))
        np.testing.assert_allclose(result["means"], reference["means"])
        np.testing.assert_allclose(result["series"], reference["series"])
        assert result["firings"][4] == 1

    def test_encode_hourly_means_is_batch_independent(self) -> None:
        r'''One snapshot per batch and one batch give the same result.'''
        cache = _make_cache(_make_times(2))

        single = _encode(cache, batch=1)
        whole = _encode(cache, batch=8)

        for key in ("means", "series"):
            np.testing.assert_allclose(single[key], whole[key],
                                       rtol=1e-12)
        for key in ("counts", "firings", "snapshots", "tokens"):
            np.testing.assert_array_equal(single[key], whole[key])

    def test_save_and_load_round_trip(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Saved means load back as float64 with all activity arrays.'''
        times, result = _make_result()
        path = tmp_path / "sub" / "means.npz"

        null.save_hourly_means(result, times, TARGETS, path,
                               pathlib.Path("sae.pt"),
                               pathlib.Path("cache.npy"))
        loaded = null.load_hourly_means(path, times, TARGETS)

        assert loaded["means"].dtype == np.float64
        np.testing.assert_allclose(loaded["means"], result["means"],
                                   rtol=1e-6)
        for key in ("counts", "firings", "snapshots", "tokens", "series"):
            np.testing.assert_array_equal(loaded[key], result[key])

    def test_feature_table_rates_and_groups(self) -> None:
        r'''Rates follow the firings; groups follow the thresholds.'''
        table = _make_null_inputs()["table"]

        np.testing.assert_allclose(table["firing_rate"][:3], 1.0)
        assert table["snapshot_rate"][4] == pytest.approx(5 / 32)
        assert table["token_coverage"][3] == pytest.approx(320 / 512)
        assert table["token_coverage"][4] == pytest.approx(5 / 512)
        np.testing.assert_array_equal(table["target"],
                                      [True, True] + [False] * 4)
        assert table.index[table["dense"]].tolist() == [2]
        assert table.index[table["active"]].tolist() == [2, 3]
        assert table.index[table["broad"]].tolist() == [2, 3, 4]

    def test_feature_table_coherence_and_amplitude_of_targets(
            self,
    ) -> None:
        r'''Targets keep half the unit wave, R2 near 1, coherence 1.'''
        times = _make_times(N_DAYS)
        table = _make_null_inputs()["table"]
        unit = float(null._weighted_rms(_reference(times, 0.0),
                                        _token_weights()))

        np.testing.assert_allclose(table["k2_rms"][:2], 0.5 * unit,
                                   rtol=1e-2)
        assert np.all(table["R2"][:2] > 0.99)
        np.testing.assert_allclose(table["coherence_MSLP"][:2], 1.0,
                                   atol=2e-3)
        np.testing.assert_allclose(table["shift_MSLP"][:2],
                                   [45.0, -45.0], atol=1.0)
        assert table["coherence_MSLP"][2] < 0.99

    def test_percentile_table_adds_permutation_and_amplitude_rows(
            self,
    ) -> None:
        r'''Groups, the coherence shuffle and the amplitude shuffle.'''
        nulls = {(0, "MSLP"): np.array([0.1, 0.9, 0.5, 0.3]),
                 (0, null.AMPLITUDE): np.array([0.5, 1.0, 3.0])}

        table = null.percentile_table(_make_placement_table(), [0],
                                      ["MSLP"], nulls)

        assert table["null"].tolist() == [
            "dense", "active", "broad", "permutation", "permutation"]
        assert table["reference"].tolist() == ["MSLP"] * 4 + ["k2_rms"]
        np.testing.assert_array_equal(table["n"], [2, 2, 2, 4, 3])
        np.testing.assert_allclose(
            table["percentile"], [100.0, 100.0, 100.0, 75.0, 200.0 / 3])
        np.testing.assert_array_equal(table["rank"], [1, 1, 1, 2, 2])
        np.testing.assert_allclose(
            table["p_value"], [1 / 3, 1 / 3, 1 / 3, 0.4, 0.5])
        np.testing.assert_allclose(table["value"],
                                   [0.8, 0.8, 0.8, 0.8, 2.0])

    def test_percentile_table_without_nulls_has_groups_only(self) -> None:
        r'''No nulls: one row per group for each target and reference.'''
        table = null.percentile_table(_make_placement_table(), [0, 1],
                                      ["MSLP"])

        assert len(table) == 6
        assert set(table["null"]) == set(null.GROUPS)
        np.testing.assert_allclose(table["q50"][:1], 0.6)

    def test_place_counts_ties_in_p_value(self) -> None:
        r'''Ties count against the value; the share below excludes them.'''
        place = null._place(0.5, np.array([0.5, 0.2, 0.7]))

        assert place["n"] == 3
        assert place["percentile"] == pytest.approx(100.0 / 3)
        assert place["rank"] == 2
        assert place["p_value"] == pytest.approx(0.75)
        assert place["q50"] == pytest.approx(0.5)

    def test_permutation_null_is_reproducible_per_seed(self) -> None:
        r'''The same seed repeats the nulls; another seed changes them.'''
        times, result = _make_result()
        references = {"MSLP": _reference(times, SHIFTS["MSLP"])}
        series = result["series"][:, 0]

        first = null.permutation_null(series, references,
                                      _token_weights(), 20, seed=1)
        again = null.permutation_null(series, references,
                                      _token_weights(), 20, seed=1)
        other = null.permutation_null(series, references,
                                      _token_weights(), 20, seed=2)

        assert set(first) == {"MSLP", null.AMPLITUDE}
        for name in first:
            assert first[name].shape == (20,)
            np.testing.assert_array_equal(first[name], again[name])
        assert not np.array_equal(first[null.AMPLITUDE],
                                  other[null.AMPLITUDE])

    def test_weighted_rms_uses_cosine_weights(self) -> None:
        r'''A map of ones has RMS 1; weights favour the equator rows.'''
        maps = np.zeros((2, 32, 16))
        maps[0] = 1.0
        maps[1, :, 8] = 1.0
        weights = _token_weights()

        rms = null._weighted_rms(maps, weights)

        expected = np.sqrt(weights[:, 8].sum() / weights.sum())
        np.testing.assert_allclose(rms, [1.0, expected])

    def test_plot_null_draws_four_lettered_panels(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Four panels (a)-(d) with target and amplitude legends.'''
        inputs = _make_null_inputs()

        figure = null.plot_null(inputs["table"], inputs["percentiles"],
                                inputs["nulls"], TARGETS,
                                inputs["references"], tmp_path / "n.png",
                                dpi=20)

        axes = figure.axes
        assert [axis.get_title(loc="left") for axis in axes] == [
            "(a)", "(b)", "(c)", "(d)"]
        assert any("#0:" in text and "% dense" in text
                   for text in _legend_texts(axes[0]))
        assert axes[2].get_xscale() == "log"
        assert sum("shuffled median" in text
                   for text in _legend_texts(axes[3])) == 2
        assert (tmp_path / "n.png").is_file()
        plt.close(figure)

    def test_plot_null_writes_vector_pdf(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The PDF embeds TrueType text and no Type 3 fonts.'''
        inputs = _make_null_inputs()

        figure = null.plot_null(inputs["table"], inputs["percentiles"],
                                inputs["nulls"], TARGETS,
                                inputs["references"], tmp_path / "n.png",
                                dpi=20)
        plt.close(figure)

        pdf = (tmp_path / "n.pdf").read_bytes()
        assert b"/FontFile2" in pdf
        assert b"/Type3" not in pdf


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestCoherenceNullErrors:
    r'''Error conditions of the encoding, tables, nulls and main.'''

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"targets": [6]}, "outside the dictionary"),
            ({"tokens": 100}, "tokens, not 512"),
            ({"slots": np.arange(7) % 4}, "snapshots for"),
            ({"slots": np.zeros(8, dtype=int)}, "slots needs a snapshot"),
            ({"batch": 0}, "snapshots_per_batch"),
        ],
    )
    def test_encode_hourly_means_rejects_bad_inputs(
            self,
            kwargs: dict,
            match: str,
    ) -> None:
        r'''Targets, token count, slots and batch size are checked.'''
        cache = np.ones((8, kwargs.get("tokens", 512), N_FEATURES),
                        dtype=np.float32)

        with pytest.raises(ValueError, match=match):
            null.encode_hourly_means(
                _IdentitySAEStub(N_FEATURES), cache, np.arange(8),
                kwargs.get("slots", np.arange(8) % 4),
                kwargs.get("targets", TARGETS), "cpu",
                kwargs.get("batch", 2),
            )

    def test_load_hourly_means_requires_the_file(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A missing file points to a run without --reuse.'''
        with pytest.raises(FileNotFoundError, match="without --reuse"):
            null.load_hourly_means(tmp_path / "none.npz",
                                   _make_times(1), TARGETS)

    @pytest.mark.parametrize(
        ("times", "targets", "match"),
        [
            (_make_times(N_DAYS, "2021-01-01"), TARGETS, "other times"),
            (_make_times(N_DAYS), [1, 0], "keeps targets"),
        ],
    )
    def test_load_hourly_means_rejects_other_runs(
            self,
            tmp_path: pathlib.Path,
            times: np.ndarray,
            targets: list[int],
            match: str,
    ) -> None:
        r'''Other times or another target order are refused.'''
        saved_times, result = _make_result()
        path = null.save_hourly_means(
            result, saved_times, TARGETS, tmp_path / "m.npz",
            pathlib.Path("sae.pt"), pathlib.Path("cache.npy"),
        )

        with pytest.raises(ValueError, match=match):
            null.load_hourly_means(path, times, targets)

    def test_percentile_table_requires_targets_in_table(self) -> None:
        r'''A target missing from the table raises KeyError.'''
        with pytest.raises(KeyError, match="Target 9"):
            null.percentile_table(_make_placement_table(), [9], ["MSLP"])

    @pytest.mark.parametrize(
        ("n_times", "n_permutations", "match"),
        [(6, 10, "not whole days"), (0, 10, "not whole days"),
         (8, 0, "At least one permutation")],
    )
    def test_permutation_null_rejects_bad_inputs(
            self,
            n_times: int,
            n_permutations: int,
            match: str,
    ) -> None:
        r'''Partial days, no times and no permutations are refused.'''
        series = np.ones((n_times, 512))
        references = {"MSLP": np.ones((32, 16))}

        with pytest.raises(ValueError, match=match):
            null.permutation_null(series, references, _token_weights(),
                                  n_permutations)

    def test_plot_null_needs_two_references(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''One reference cannot fill panels (a) and (b).'''
        with pytest.raises(ValueError, match="two references"):
            null.plot_null(pd.DataFrame(), pd.DataFrame(), {}, TARGETS,
                           ["MSLP"], tmp_path / "n.png")

    def test_plot_null_needs_the_amplitude_null(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Without amplitude shuffles panel (d) raises KeyError.'''
        inputs = _make_null_inputs()
        nulls = {key: values for key, values in inputs["nulls"].items()
                 if key[1] != null.AMPLITUDE}
        percentiles = null.percentile_table(
            inputs["table"], TARGETS, inputs["references"], nulls)

        with pytest.raises(KeyError, match="No permutation placement"):
            null.plot_null(inputs["table"], percentiles, nulls, TARGETS,
                           inputs["references"], tmp_path / "n.png",
                           dpi=20)
        plt.close("all")

    @pytest.mark.parametrize(
        ("argv", "match"),
        [
            (["--targets", "1", "1"], "distinct"),
            (["--targets", "-1"], "distinct"),
            (["--targets", "1", "2", "3", "4", "5"], "At most 4"),
            (["--dense-coverage", "0"], "dense-coverage must be in"),
            (["--active-coverage", "1.5"], "active-coverage must be in"),
            (["--dense-coverage", "0.4"], ">= --active-coverage"),
            (["--min-firings", "-1"], "min-firings must be >= 0"),
            (["--permutations", "0"], "permutations must be >= 1"),
            (["--snapshots-per-batch", "0"], "snapshots-per-batch"),
            (["--block-times", "0"], "block-times must be >= 1"),
            (["--dpi", "0"], "dpi must be >= 1"),
            (["--start-time", "2021-01-01", "--end-time", "2020-01-01"],
             "precede"),
        ],
    )
    def test_main_rejects_bad_options(
            self,
            argv: list[str],
            match: str,
    ) -> None:
        r'''Options are checked before any input is read.'''
        with pytest.raises(ValueError, match=match):
            null.main(argv)

    def test_main_reuse_requires_saved_means(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--reuse without a previous run raises FileNotFoundError.'''
        inputs = _create_inputs(tmp_path)
        _patch_loaders(monkeypatch, inputs)

        with pytest.raises(FileNotFoundError, match="without --reuse"):
            _run_main(tmp_path, inputs, "--reuse")

    def test_main_rejects_absent_w_level(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A W level missing from the analysis raises KeyError.'''
        inputs = _create_inputs(tmp_path)
        _patch_loaders(monkeypatch, inputs)

        with pytest.raises(KeyError):
            _run_main(tmp_path, inputs, "--w-level", "300")


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestCoherenceNullEdgeCases:
    r'''Boundary behaviour of placements, nulls and silent features.'''

    @pytest.mark.parametrize(
        "controls", [np.array([]), np.array([np.nan, np.nan])],
    )
    def test_place_without_finite_controls(
            self,
            controls: np.ndarray,
    ) -> None:
        r'''No finite control: n 0, rank 1, NaN shares and quantiles.'''
        place = null._place(0.3, controls)

        assert (place["n"], place["rank"]) == (0, 1)
        for key in ("percentile", "p_value", "q50", "q90", "q95", "q99"):
            assert np.isnan(place[key])

    def test_silent_feature_has_no_wave(self) -> None:
        r'''A silent feature has zero amplitude and NaN coherence, R2.'''
        table = _make_null_inputs()["table"]
        silent = table.loc[5]

        assert silent["k2_rms"] == 0.0
        assert np.isnan(silent["coherence_MSLP"])
        assert np.isnan(silent["R2"])
        assert not silent["broad"]

    def test_noiseless_wave_shuffles_keep_shape_not_size(self) -> None:
        r'''Shuffled pure waves keep their shape at whole-day sizes.'''
        times = _make_times(N_DAYS)
        series = _token_wave(times)
        references = {"F0": _reference(times, 0.0)}
        observed = float(null._weighted_rms(references["F0"],
                                            _token_weights()))

        nulls = null.permutation_null(series, references,
                                      _token_weights(), 200)

        # Signs that cancel leave round-off whose shape is arbitrary.
        kept = nulls[null.AMPLITUDE] > 1e-6 * observed
        assert 0 < np.sum(kept) < kept.size
        np.testing.assert_allclose(nulls["F0"][kept], 1.0, rtol=1e-9)
        days = N_DAYS * nulls[null.AMPLITUDE] / observed
        np.testing.assert_allclose(days, np.round(days), atol=1e-8)
        assert np.all(nulls[null.AMPLITUDE] <= observed * (1 + 1e-12))

    def test_single_permutation_gives_one_value(self) -> None:
        r'''One permutation returns arrays of length one.'''
        times, result = _make_result()
        references = {"MSLP": _reference(times, SHIFTS["MSLP"])}

        nulls = null.permutation_null(result["series"][:, 0],
                                      references, _token_weights(), 1)

        assert {name: values.shape for name, values in nulls.items()} == {
            "MSLP": (1,), null.AMPLITUDE: (1,)}

    def test_encode_batch_larger_than_period(self) -> None:
        r'''A batch larger than the period encodes it in one pass.'''
        cache = _make_cache(_make_times(2))

        result = _encode(cache, batch=100)

        assert result["series"].shape == (8, 2, 512)
        np.testing.assert_array_equal(result["counts"], [2, 2, 2, 2])
        np.testing.assert_allclose(result["means"],
                                   _encode(cache, batch=1)["means"],
                                   rtol=1e-12)
