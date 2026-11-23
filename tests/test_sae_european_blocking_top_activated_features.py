# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_european_blocking_top_activated_features.py.

Covers the equal snapshot weights of the TM-labelled times of each
group, the weighted token means of one encoding pass, the ranking of
the accumulated activation, the overlap table, the filled and hollow
bars, the token maps and the end-to-end run with its files.
'''

# System modules
import json
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch

# Internal modules
import MyModel.interpret
from evaluation.sae import plot_european_blocking_top_activated_features as top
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

def _make_stamps() -> np.ndarray:
    r'''Twenty 6-hourly snapshot times from 2020-01-01T00.'''
    return (
        np.datetime64("2020-01-01T00", "h")
        + np.arange(20) * np.timedelta64(6, "h")
    )


def _make_times() -> pd.DataFrame:
    r'''TM labels: four times each of blocking, non-blocking, blocking,
    non-blocking and missing, in that order.'''
    return pd.DataFrame({
        "time": pd.DatetimeIndex(_make_stamps().astype("datetime64[ns]")),
        "tm_label": np.repeat(
            ["blocking", "non_blocking", "blocking", "non_blocking",
             "missing"], 4,
        ),
    })


def _make_cache() -> np.ndarray:
    r'''Activations of the twenty snapshots, 512 tokens.

    Feature 0 fires on tokens 0 and 1 (2.0) at blocking times, feature
    1 on token 5 (3.0) at non-blocking times, feature 2 on token 10
    (1.0) always; feature 3 fires only at the missing times (100.0).
    '''
    labels = _make_times()["tm_label"].to_numpy()
    cache = np.zeros((20, 512, 4), dtype=np.float32)
    cache[labels == "blocking", :2, 0] = 2.0
    cache[labels == "non_blocking", 5, 1] = 3.0
    cache[:, 10, 2] = 1.0
    cache[labels == "missing", 0, 3] = 100.0
    return cache


def _make_means() -> dict[str, np.ndarray]:
    r'''Token means of the synthetic record.'''
    weights = top.snapshot_weights(_make_stamps(), _make_times())
    means, _ = top.accumulate_token_means(
        _IdentitySAEStub(), _make_cache(), "cpu", 3, weights,
    )
    return means


def _patch_inputs(
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: pathlib.Path,
) -> list[str]:
    r'''Stub the labelled period, the SAE and its checks.'''
    monkeypatch.setattr(
        top.area, "prepare_period",
        lambda *args, **kwargs: (
            _make_times(), None, _make_cache(), _make_stamps(),
            "centered_mean_norm", tmp_path / "test_meta.npz",
        ),
    )
    monkeypatch.setattr(top, "_validate_sae_cache_mode",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(MyModel.interpret, "load_sae_checkpoint",
                        lambda *args, **kwargs: _IdentitySAEStub())
    sae_path = tmp_path / "dict_test" / "sae_best.pt"
    sae_path.parent.mkdir()
    sae_path.write_bytes(b"")
    return ["--sae-path", str(sae_path), "--output-dir", str(tmp_path),
            "--device", "cpu", "--dpi", "30"]


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestTopActivatedFeaturesFunctional:
    r'''End-to-end runs on synthetic data.'''

    def test_main_writes_tables_and_figures(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Table, maps, bars, arrays and parameters are written.'''
        paths = _patch_inputs(monkeypatch, tmp_path)

        table = top.main(paths + ["--top-n", "2", "--row-size", "1",
                                  "--map-columns", "2"])

        output_dir = tmp_path / "tm_6hourly" / "sae_dict_test"
        saved = pd.read_csv(output_dir / "top_features.csv")
        assert saved["feature"].tolist() == [0, 2, 1, 2]
        assert table["shared"].tolist() == [False, True, False, True]
        for name in ("top_features_bars", "top_features_maps_blocking",
                     "top_features_maps_non_blocking"):
            assert (output_dir / f"{name}.png").exists()
        arrays = np.load(output_dir / "token_mean_activation.npz")
        assert arrays["maps_blocking"].shape == (2, 32, 16)
        np.testing.assert_allclose(arrays["maps_blocking"][0, 0, :2], 2.0)
        labels = pd.read_csv(output_dir / "time_labels.csv")
        assert len(labels) == 20
        parameters = json.loads(
            (output_dir / "run_parameters.json").read_text()
        )
        assert parameters["n_times"] == {"blocking": 8, "non_blocking": 8}
        assert parameters["n_times_unused"] == 4
        assert parameters["shared_features"] == [2]

    def test_plot_group_maps_restores_settings(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Bilinear maps are written and the atlas settings restored.'''
        means = _make_means()
        table = top.top_feature_table(means, 2)
        lon, lat = token_coordinates(degrees=True)
        before = top.feature_maps.N_COLUMNS, top.feature_maps.PLOT_DPI

        figure = top.plot_group_maps(
            means["non_blocking"], table, "non_blocking", lon, lat,
            "title", tmp_path / "maps.png", columns=1, method="bilinear",
            dpi=30,
        )

        assert (tmp_path / "maps.png").exists()
        assert len(figure.axes) >= 2
        assert (top.feature_maps.N_COLUMNS,
                top.feature_maps.PLOT_DPI) == before
        plt.close(figure)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestTopActivatedFeaturesUnittest:
    r'''Isolated tests of weights, means, ranking and bars.'''

    def test_snapshot_weights_weigh_every_time_equally(self) -> None:
        r'''Each labelled time weighs 1 / N_g; missing times weigh 0.'''
        weights = top.snapshot_weights(_make_stamps(), _make_times())

        np.testing.assert_allclose(
            weights["blocking"][[0, 3, 8, 11]], 1.0 / 8.0,
        )
        assert np.flatnonzero(weights["non_blocking"]).tolist() == [
            4, 5, 6, 7, 12, 13, 14, 15,
        ]
        assert weights["blocking"][16:].sum() == 0.0

    def test_snapshot_weights_ignore_unlabelled_stamps(self) -> None:
        r'''Snapshots absent from the label table get no weight.'''
        times = _make_times().iloc[:8]

        weights = top.snapshot_weights(_make_stamps(), times)

        assert np.flatnonzero(weights["blocking"]).tolist() == [0, 1, 2, 3]
        assert weights["non_blocking"].sum() == pytest.approx(1.0)

    def test_accumulate_token_means_weights_each_group(self) -> None:
        r'''Group means include zeros and ignore the missing times.'''
        means = _make_means()

        np.testing.assert_allclose(means["blocking"][:2, 0], 2.0)
        np.testing.assert_allclose(means["non_blocking"][5, 1], 3.0)
        np.testing.assert_allclose(means["blocking"][10, 2], 1.0)
        assert means["blocking"][:, 3].sum() == 0.0
        assert means["blocking"].shape == (512, 4)

    def test_accumulate_token_means_reports_lowest(self) -> None:
        r'''The smallest encoded activation is returned.'''
        cache = _make_cache()
        cache[0, 3, 3] = -0.5
        weights = top.snapshot_weights(_make_stamps(), _make_times())

        _, lowest = top.accumulate_token_means(
            _IdentitySAEStub(), cache, "cpu", 4, weights,
        )

        assert lowest == pytest.approx(-0.5)

    def test_top_features_order_and_ties(self) -> None:
        r'''Largest first; equal sums keep the feature order.'''
        means = np.array([[1.0, 2.0, 2.0, 0.0], [0.0, 1.0, 1.0, 5.0]])

        features, accumulated = top.top_features(means, 3)

        assert features.tolist() == [3, 1, 2]
        np.testing.assert_allclose(accumulated, [1.0, 3.0, 3.0, 5.0])

    def test_top_feature_table_overlap(self) -> None:
        r'''Shared features carry their rank in the other group.'''
        table = top.top_feature_table(_make_means(), 2)

        blocking = table[table["group"] == "blocking"]
        assert blocking["feature"].tolist() == [0, 2]
        assert blocking["accumulated_activation"].tolist() == (
            pytest.approx([4.0, 1.0])
        )
        assert blocking["accumulated_non_blocking"].tolist() == (
            pytest.approx([0.0, 1.0])
        )
        assert np.isnan(blocking["rank_in_other_group"].iloc[0])
        assert blocking["rank_in_other_group"].iloc[1] == 2

    def test_plot_top_bars_fills_shared_features_only(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''One rank per row; shared bars filled, the others hollow.'''
        table = top.top_feature_table(_make_means(), 2)

        figure = top.plot_top_bars(
            table, 1, "title", tmp_path / "bars.png", dpi=30,
        )

        axes = figure.axes
        assert len(axes) == 2
        bars = [patch for axis in axes for patch in axis.patches]
        filled = [bar.get_facecolor()[3] > 0 for bar in bars]
        assert len(bars) == 4
        assert sorted(filled) == [False, False, True, True]
        labels = [text.get_text() for text in axes[1].texts]
        assert sorted(labels) == ["#2", "#2"]
        assert (tmp_path / "bars.png").exists()
        plt.close(figure)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestTopActivatedFeaturesErrors:
    r'''Error conditions of the helpers and the command line.'''

    def test_snapshot_weights_raise_without_group(self) -> None:
        r'''A group without snapshots cannot be averaged.'''
        times = _make_times().assign(tm_label="blocking")

        with pytest.raises(ValueError, match="No non_blocking snapshot"):
            top.snapshot_weights(_make_stamps(), times)

    def test_accumulate_raises_on_bad_inputs(self) -> None:
        r'''A zero batch or misaligned weights are refused.'''
        cache = _make_cache()
        weights = top.snapshot_weights(_make_stamps(), _make_times())

        with pytest.raises(ValueError, match="positive"):
            top.accumulate_token_means(
                _IdentitySAEStub(), cache, "cpu", 0, weights,
            )
        with pytest.raises(ValueError, match="Weights cover"):
            top.accumulate_token_means(
                _IdentitySAEStub(), cache[:4], "cpu", 2, weights,
            )

    def test_top_features_raise_on_count(self) -> None:
        r'''More features than the dictionary holds are refused.'''
        with pytest.raises(ValueError, match="Cannot keep 5"):
            top.top_features(np.ones((2, 4)), 5)

    def test_top_feature_table_requires_both_groups(self) -> None:
        r'''Both groups are needed for the overlap.'''
        with pytest.raises(ValueError, match="non_blocking"):
            top.top_feature_table({"blocking": np.ones((2, 4))}, 2)

    def test_plot_top_bars_requires_positive_rows(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Rows must hold at least one rank.'''
        table = top.top_feature_table(_make_means(), 2)

        with pytest.raises(ValueError, match="row_size"):
            top.plot_top_bars(table, 0, "title", tmp_path / "bars.png")

    def test_accumulate_raises_on_nonfinite_activation(self) -> None:
        r'''A NaN would poison every group mean and is refused.'''
        cache = _make_cache()
        cache[5, 4, 1] = np.nan
        weights = top.snapshot_weights(_make_stamps(), _make_times())

        with pytest.raises(ValueError, match="Non-finite"):
            top.accumulate_token_means(
                _IdentitySAEStub(), cache, "cpu", 4, weights,
            )

    @pytest.mark.parametrize(
        "extra, match",
        [(["--top-n", "0"], "--top-n"),
         (["--row-size", "0"], "--row-size"),
         (["--start-date", "2020-01-01T03"], "6-hourly grid"),
         (["--min-blocked-cells", "0"], "--min-blocked-cells")],
    )
    def test_main_rejects_arguments(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
            extra: list[str],
            match: str,
    ) -> None:
        r'''Invalid counts and hours stop the run before encoding.'''
        paths = _patch_inputs(monkeypatch, tmp_path)

        with pytest.raises(ValueError, match=match):
            top.main(paths + extra)

    def test_main_requires_sae_checkpoint(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A missing checkpoint is reported by name.'''
        paths = _patch_inputs(monkeypatch, tmp_path)
        paths[paths.index("--sae-path") + 1] = str(tmp_path / "none.pt")

        with pytest.raises(FileNotFoundError, match="SAE checkpoint"):
            top.main(paths)


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestTopActivatedFeaturesEdgeCases:
    r'''Boundary conditions of the time labels.'''

    def test_snapshot_weights_single_time_per_group(self) -> None:
        r'''One time per group carries the whole weight.'''
        times = _make_times().assign(tm_label="missing")
        times.loc[2, "tm_label"] = "blocking"
        times.loc[9, "tm_label"] = "non_blocking"

        weights = top.snapshot_weights(_make_stamps(), times)

        assert np.flatnonzero(weights["blocking"]).tolist() == [2]
        assert weights["non_blocking"][9] == 1.0

    def test_main_rejects_period_without_blocking(
            self,
            tmp_path: pathlib.Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A period with no blocking time is refused.'''
        paths = _patch_inputs(monkeypatch, tmp_path)
        times = _make_times().assign(tm_label="non_blocking")
        monkeypatch.setattr(
            top.area, "prepare_period",
            lambda *args, **kwargs: (
                times, None, _make_cache(), _make_stamps(),
                "centered_mean_norm", tmp_path / "test_meta.npz",
            ),
        )

        with pytest.raises(ValueError, match="No blocking snapshot"):
            top.main(paths)
