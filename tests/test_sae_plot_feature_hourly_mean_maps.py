# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_sae_feature_hourly_mean_maps.py.

Covers the hour index, the one-pass hourly mean maps (zeros included,
independent of the batch size), the table, the saved maps read back by
--replot, the 2 x 4 figure on one colour scale with its vector PDF, and
end-to-end runs with the cache and SAE replaced by an identity encoder.
'''

# System modules
import argparse
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.collections import QuadMesh

# Internal modules
from evaluation.sae import plot_sae_feature_hourly_mean_maps as hourly
from evaluation.sae import plot_sae_leading_feature_coverage as leading


N_DAYS = 3
N_INPUT = 3
STEM = "hourly_mean_activation_2_0_20200101_20201231"


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _IdentitySAEStub:
    r'''Encoder returning its input: activations are the cache values.'''

    n_input = N_INPUT
    n_dict = N_INPUT

    def encode(self, values: torch.Tensor) -> tuple[torch.Tensor, None]:
        r'''Return ``values`` as the activations.'''
        return values, None


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_stamps(n_days: int = N_DAYS) -> np.ndarray:
    r'''Six-hourly times from 2020-01-01 00 UTC.'''
    return pd.date_range("2020-01-01", periods=4 * n_days,
                         freq="6h").values


def _make_cache(n_days: int = N_DAYS) -> np.ndarray:
    r'''Sparse non-negative activations; feature 1 silent at 06 UTC.'''
    rng = np.random.default_rng(seed=19921225)
    cache = rng.random((4 * n_days, hourly.N_TOKENS, N_INPUT))
    cache[cache < 0.4] = 0.0
    cache[1::4, :, 1] = 0.0
    return cache.astype(np.float32)


def _expected_maps(cache: np.ndarray, features: list[int]) -> np.ndarray:
    r'''Mean over the times of every hour, as (feature, hour, 32, 16).'''
    maps = np.stack([
        np.stack([cache[slot::4, :, feature].mean(axis=0)
                  for slot in range(4)])
        for feature in features
    ])
    return maps.reshape(len(features), 4, leading.N_LON_PATCHES,
                        leading.N_LAT_PATCHES)


def _make_result() -> dict:
    r'''Hourly maps of features 2 and 0 of the synthetic cache.'''
    return hourly.hourly_mean_maps(
        _IdentitySAEStub(), _make_cache(), _make_stamps(), [2, 0], "cpu",
        snapshots_per_batch=5,
    )


def _main(
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch,
        *extra: str,
) -> pd.DataFrame:
    r'''Run main on the synthetic cache, its loading replaced.'''
    monkeypatch.setattr(
        hourly, "_load_inputs",
        lambda args, device: (_make_cache(), _make_stamps(),
                              _IdentitySAEStub()),
    )
    return hourly.main(["--features", "2", "0", "--output-dir",
                        str(tmp_path), "--device", "cpu", "--dpi", "20",
                        *extra])


def _meshes(figure: plt.Figure) -> list[QuadMesh]:
    r'''The activation meshes of the map axes (the bar is the last).'''
    return [artist for axis in figure.axes[:-1]
            for artist in axis.collections if isinstance(artist, QuadMesh)]


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestHourlyMeanMapsFunctional:
    r'''End-to-end runs on the synthetic cache.'''

    def test_main_writes_maps_table_and_figures(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''main saves the maps, the table, the PNG and the PDF.'''
        table = _main(tmp_path, monkeypatch)

        for suffix in (".npz", ".csv", ".png", ".pdf"):
            assert (tmp_path / f"{STEM}{suffix}").is_file()
        assert table["feature"].tolist() == [2] * 4 + [0] * 4
        assert table["hour_utc"].tolist() == [0, 6, 12, 18] * 2
        assert set(table["n_times"]) == {N_DAYS}
        expected = _expected_maps(_make_cache(), [2, 0])
        np.testing.assert_allclose(
            table["map_max"], expected.max(axis=(2, 3)).ravel(), rtol=1e-6,
        )
        saved = pd.read_csv(tmp_path / f"{STEM}.csv")
        np.testing.assert_allclose(saved["mean_token_sum"],
                                   table["mean_token_sum"])

    def test_replot_reads_the_saved_maps(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''--replot draws the saved maps and encodes nothing.'''
        first = _main(tmp_path, monkeypatch)

        def _refuse(*args: object) -> None:
            raise AssertionError("encoded again")

        monkeypatch.setattr(hourly, "_load_inputs", _refuse)
        again = hourly.main(["--features", "2", "0", "--output-dir",
                             str(tmp_path), "--dpi", "20", "--replot"])

        pd.testing.assert_frame_equal(again, first)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestHourlyMeanMapsUnittest:
    r'''Isolated tests of the maps, table, files and figure.'''

    def test_hour_slots_index_the_hours(self) -> None:
        r'''Each time gets the index of its hour among 00 ... 18 UTC.'''
        slots = hourly.hour_slots(_make_stamps(2))

        np.testing.assert_array_equal(slots, [0, 1, 2, 3] * 2)

    def test_maps_average_every_time_of_the_hour(self) -> None:
        r'''Each map is the mean over that hour's times, zeros included.'''
        cache = _make_cache()

        result = _make_result()

        np.testing.assert_allclose(result["maps"],
                                   _expected_maps(cache, [2, 0]),
                                   rtol=1e-6)
        np.testing.assert_array_equal(result["counts"], [N_DAYS] * 4)
        assert result["features"] == [2, 0]
        assert result["first"] == "2020-01-01 00:00:00"
        assert result["last"] == "2020-01-03 18:00:00"

    def test_fired_counts_times_with_any_active_token(self) -> None:
        r'''A feature silent at 06 UTC has no fired time there.'''
        result = hourly.hourly_mean_maps(
            _IdentitySAEStub(), _make_cache(), _make_stamps(), [1], "cpu",
        )

        np.testing.assert_array_equal(result["fired"], [[N_DAYS, 0,
                                                         N_DAYS, N_DAYS]])
        np.testing.assert_allclose(result["maps"][0, 1], 0.0)

    def test_batch_size_does_not_change_the_maps(self) -> None:
        r'''One snapshot per batch gives the maps of larger batches.'''
        result = hourly.hourly_mean_maps(
            _IdentitySAEStub(), _make_cache(), _make_stamps(), [2, 0],
            "cpu", snapshots_per_batch=1,
        )

        np.testing.assert_allclose(result["maps"], _make_result()["maps"])
        np.testing.assert_array_equal(result["fired"],
                                      _make_result()["fired"])

    def test_summary_table_has_a_row_per_feature_and_hour(self) -> None:
        r'''The table sums each map and takes its maximum.'''
        result = _make_result()

        table = hourly.summary_table(result)

        assert len(table) == 8
        np.testing.assert_allclose(
            table["mean_token_sum"],
            result["maps"].sum(axis=(2, 3)).ravel(),
        )
        assert table["n_fired"].tolist() == result["fired"].ravel().tolist()

    def test_saved_maps_are_read_back(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''load_maps returns what save_maps wrote.'''
        result = _make_result()
        path = tmp_path / "maps.npz"
        hourly.save_maps(result, path, pathlib.Path("sae.pt"),
                         pathlib.Path("test.npy"))

        loaded = hourly.load_maps(path, [2, 0])

        np.testing.assert_allclose(loaded["maps"], result["maps"])
        np.testing.assert_array_equal(loaded["fired"], result["fired"])
        assert loaded["first"] == result["first"]
        assert loaded["hours"] == [0, 6, 12, 18]

    def test_plot_shares_one_scale_and_writes_a_vector_pdf(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Eight maps on one scale, lettered, with a TrueType PDF.'''
        result = _make_result()
        lon_edges, lat_edges = leading.patch_edges()
        path = tmp_path / "maps.png"

        figure = hourly.plot_hourly_maps(
            result["features"], result["hours"], result["maps"],
            lon_edges, lat_edges, path, dpi=20,
        )

        meshes = _meshes(figure)
        letters = [axis.get_title(loc="left") for axis in figure.axes[:8]]
        columns = [axis.get_title() for axis in figure.axes[:4]]
        plt.close(figure)
        pdf = path.with_suffix(".pdf").read_bytes()
        assert len(meshes) == 8
        np.testing.assert_allclose([mesh.norm.vmax for mesh in meshes],
                                   float(result["maps"].max()))
        assert len(figure.axes) == 9
        assert letters == [f"({letter})" for letter in "abcdefgh"]
        assert columns == ["00 UTC", "06 UTC", "12 UTC", "18 UTC"]
        assert path.is_file()
        assert b"/FontFile2" in pdf
        assert b"/Type3" not in pdf

    def test_output_stem_names_features_and_days(self) -> None:
        r'''The stem ends at the day before the exclusive end.'''
        stem = hourly._output_stem([2, 0], "2020-01-01T00",
                                   "2021-01-01T00")

        assert stem == STEM

    def test_panel_letters_continue_past_z(self) -> None:
        r'''Panels are lettered a ... z, then aa.'''
        assert [hourly._panel_letter(index) for index in (0, 7, 25, 26)] \
            == ["a", "h", "z", "aa"]


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestHourlyMeanMapsErrors:
    r'''Invalid inputs and options.'''

    def test_hour_slots_rejects_other_hours(self) -> None:
        r'''A time at 03 UTC is not among the hours.'''
        stamps = np.array(["2020-01-01T03"], dtype="datetime64[h]")

        with pytest.raises(ValueError, match=r"\[3\] UTC"):
            hourly.hour_slots(stamps)

    @pytest.mark.parametrize(
        ("features", "batch", "match"),
        [([3], 2, "outside the dictionary"),
         ([0], 0, "snapshots_per_batch")],
    )
    def test_maps_reject_features_and_batches(
            self,
            features: list[int],
            batch: int,
            match: str,
    ) -> None:
        r'''Features outside the dictionary and empty batches fail.'''
        with pytest.raises(ValueError, match=match):
            hourly.hourly_mean_maps(_IdentitySAEStub(), _make_cache(),
                                    _make_stamps(), features, "cpu", batch)

    def test_maps_reject_another_token_grid(self) -> None:
        r'''A cache of 64 tokens is not on the 32 x 16 grid.'''
        cache = np.zeros((4, 64, N_INPUT), dtype=np.float32)

        with pytest.raises(ValueError, match="64 tokens"):
            hourly.hourly_mean_maps(_IdentitySAEStub(), cache,
                                    _make_stamps(1), [0], "cpu")

    def test_maps_reject_times_of_another_length(self) -> None:
        r'''Every snapshot needs one time.'''
        with pytest.raises(ValueError, match="times for"):
            hourly.hourly_mean_maps(_IdentitySAEStub(), _make_cache(),
                                    _make_stamps(1), [0], "cpu")

    def test_maps_reject_an_hour_without_times(self) -> None:
        r'''Two times, 00 and 06 UTC, leave 12 and 18 UTC empty.'''
        cache = _make_cache(1)[:2]

        with pytest.raises(ValueError, match="No time at 12, 18 UTC"):
            hourly.hourly_mean_maps(_IdentitySAEStub(), cache,
                                    _make_stamps(1)[:2], [0], "cpu")

    def test_load_maps_needs_the_file(self, tmp_path: pathlib.Path) -> None:
        r'''--replot without saved maps names the missing file.'''
        with pytest.raises(FileNotFoundError, match="without --replot"):
            hourly.load_maps(tmp_path / "none.npz", [2, 0])

    def test_load_maps_rejects_other_features(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Maps of features 2 and 0 do not serve features 0 and 2.'''
        path = tmp_path / "maps.npz"
        hourly.save_maps(_make_result(), path, pathlib.Path("sae.pt"),
                         pathlib.Path("test.npy"))

        with pytest.raises(ValueError, match="holds features"):
            hourly.load_maps(path, [0, 2])

    def test_load_maps_rejects_another_grid(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Saved maps of another shape are refused.'''
        result = _make_result()
        result["maps"] = result["maps"][..., :8]
        path = tmp_path / "maps.npz"
        hourly.save_maps(result, path, pathlib.Path("sae.pt"),
                         pathlib.Path("test.npy"))

        with pytest.raises(ValueError, match="maps of shape"):
            hourly.load_maps(path, [2, 0])

    @pytest.mark.parametrize(
        ("maps", "match"),
        [(np.zeros((2, 4, 32, 8)), "expected"),
         (np.full((2, 4, 32, 16), np.nan), "no finite value")],
    )
    def test_plot_rejects_wrong_maps(
            self,
            tmp_path: pathlib.Path,
            maps: np.ndarray,
            match: str,
    ) -> None:
        r'''Maps of another shape or without values are refused.'''
        lon_edges, lat_edges = leading.patch_edges()

        with pytest.raises(ValueError, match=match):
            hourly.plot_hourly_maps([2, 0], [0, 6, 12, 18], maps,
                                    lon_edges, lat_edges,
                                    tmp_path / "maps.png")

    @pytest.mark.parametrize(
        ("argv", "match"),
        [(["--features", "1", "1"], "distinct"),
         (["--features", "-1"], "non-negative"),
         (["--snapshots-per-batch", "0"], "snapshots-per-batch"),
         (["--dpi", "0"], "dpi"),
         (["--end-time", "2020-01-01T00"], "precede")],
    )
    def test_validate_args_rejects_options(
            self,
            argv: list[str],
            match: str,
    ) -> None:
        r'''Repeated or negative features and empty settings fail.'''
        args = hourly.build_parser().parse_args(argv)

        with pytest.raises(ValueError, match=match):
            hourly._validate_args(args)

    def test_load_inputs_needs_the_sae(self, tmp_path: pathlib.Path) -> None:
        r'''A missing SAE checkpoint is named before any cache is read.'''
        args = argparse.Namespace(sae_path=tmp_path / "none.pt",
                                  cache_path=tmp_path / "test.npy",
                                  start_time="2020-01-01T00",
                                  end_time="2021-01-01T00")

        with pytest.raises(FileNotFoundError, match="SAE checkpoint"):
            hourly._load_inputs(args, "cpu")


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestHourlyMeanMapsEdgeCases:
    r'''Silent features and single rows.'''

    def test_silent_feature_draws_on_a_positive_scale(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''All-zero maps still get a valid, positive colour scale.'''
        lon_edges, lat_edges = leading.patch_edges()

        figure = hourly.plot_hourly_maps(
            [5], [0, 6, 12, 18], np.zeros((1, 4, 32, 16)), lon_edges,
            lat_edges, tmp_path / "maps.png", dpi=20,
        )

        meshes = _meshes(figure)
        plt.close(figure)
        assert all(mesh.norm.vmax > 0.0 for mesh in meshes)
        assert len(meshes) == 4
