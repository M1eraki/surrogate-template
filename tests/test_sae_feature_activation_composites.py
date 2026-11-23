# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_sae_feature_activation_composites.py.

Covers the spatial-maximum series, the percentile groups of non-zero
activations, the group composites and the group-by-quantity figure.
'''

# System modules
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

# Internal modules
from evaluation.sae import plot_sae_feature_activation_composites as comp
from evaluation.sae import plot_sae_feature_peak_variables as peaks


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
# Unit tests
# -----------------------------------------------------------

class TestCompositesUnittest:
    r'''Isolated tests for weights, groups and composites.'''

    def test_spatial_max_of_a_sum_is_taken_after_summing(self) -> None:
        r'''Peaks at different tokens: max of the sum, not sum of max.'''
        cache = np.zeros((2, 512, 2), dtype=np.float32)
        cache[:, 0, 0] = [3.0, 1.0]
        cache[:, 1, 1] = [2.0, 4.0]

        token_activations = peaks.summed_feature_maps(
            _IdentitySAEStub(2), cache, [0, 1], torch.device("cpu"), 1,
        )

        np.testing.assert_allclose(token_activations.max(axis=1), [3.0, 4.0])

    def test_histogram_counts_nonzero_tokens_and_density(self) -> None:
        r'''Zeros stay out of the bins but count in the density.'''
        values = np.zeros((4, 512))
        values[0, :3] = [0.5, 1.5, 2.0]
        values[3, 10] = 2.0

        result = comp.activation_histogram(values, 4)

        assert result["counts"].sum() == 4
        assert result["n_active"] == 4
        assert result["n_total"] == 4 * 512
        assert result["density"] == pytest.approx(4 / 2048)
        np.testing.assert_allclose(result["edges"][[0, -1]], [0.0, 2.0])

    def test_latitude_bands_split_tokens_by_centre(self) -> None:
        r'''Bands hold 3, 2, 6, 2 and 3 latitude rows; PDFs integrate.'''
        lat = np.tile(-84.375 + 11.25 * np.arange(16), 32)
        values = np.zeros((2, 512))
        values[0, lat > 60.0] = 1.0
        values[1, np.abs(lat) < 30.0] = np.linspace(0.1, 2.0, 192)

        result = comp.latitude_band_pdfs(values, lat, 10)

        bands = result["bands"]
        assert [band["n_tokens"] // 2 for band in bands] == [
            96, 64, 192, 64, 96,
        ]
        assert bands[0]["density"] == pytest.approx(0.5)
        assert bands[1]["pdf"] is None and bands[1]["density"] == 0.0
        width = np.diff(result["edges"])
        assert float((bands[2]["pdf"] * width).sum()) == pytest.approx(1.0)

    def test_snapshot_series_is_spatial_max_or_token_sum(self) -> None:
        r'''max takes the strongest token, sum all 512 of them.'''
        values = np.zeros((2, 512))
        values[0, :2] = [4.0, 3.0]
        values[1, :3] = 3.0

        np.testing.assert_allclose(
            comp.snapshot_series(values, "max"), [4.0, 3.0],
        )
        np.testing.assert_allclose(
            comp.snapshot_series(values, "sum"), [7.0, 9.0],
        )

    def test_parser_switches_the_grouping_score(self) -> None:
        r'''max is the default; sum is accepted.'''
        parser = comp.build_parser()

        assert parser.parse_args([]).peak_selection_mode == "max"
        assert parser.parse_args(
            ["--peak-selection-mode", "sum"],
        ).peak_selection_mode == "sum"

    def test_groups_use_percentiles_of_nonzero_values(self) -> None:
        r'''Zeros never enter a group; bands follow the table.'''
        series = np.r_[np.zeros(5), np.arange(1.0, 101.0)]

        groups = comp.activation_groups(series)

        assert [group["name"] for group in groups] == [
            "Low", "Medium", "High",
        ]
        assert not any(group["mask"][:5].any() for group in groups)
        assert series[groups[0]["mask"]].max() <= 21.0
        assert series[groups[1]["mask"]].min() >= 40.0
        assert series[groups[1]["mask"]].max() <= 61.0
        assert series[groups[2]["mask"]].min() >= 80.0
        assert series[groups[2]["mask"]].max() == 100.0

    def test_group_maps_average_member_snapshots(self) -> None:
        r'''Each composite is the mean map of its member snapshots.'''
        values = np.zeros((4, 512))
        values[:, 0] = [11.0, 12.0, 13.0, 14.0]
        masks = [
            np.array([True, True, False, False]),
            np.array([False, False, False, True]),
        ]

        maps = comp.group_mean_maps(values, masks)

        np.testing.assert_allclose(maps[:, 0], [11.5, 14.0])
        np.testing.assert_allclose(maps[:, 1:], 0.0)


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestCompositesFunctional:
    r'''Figure-level tests.'''

    def test_plot_has_group_columns_and_quantity_rows(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Three groups and two variables give 3 x 3 maps, 3 bars.'''
        rng = np.random.default_rng(seed=19921225)
        groups = comp.activation_groups(np.arange(1.0, 51.0))
        specs = [peaks.parse_variable("z500"), peaks.parse_variable("t2m")]
        fields = [
            5500.0 + 50.0 * rng.normal(size=(3, 64, 32)),
            10.0 * rng.normal(size=(3, 64, 32)),
        ]

        figure = comp.plot_group_composites(
            groups, rng.random((3, 64, 32)), fields, specs,
            5.625 * np.arange(64), np.linspace(-87.1875, 87.1875, 32),
            tmp_path / "groups.png", "test", dpi=60,
        )

        assert figure.axes[0].get_title().startswith("Low (0-20%)")
        assert figure.axes[2].get_title().startswith("High (80-100%)")
        assert len(figure.axes) == 9 + 3
        assert figure.axes[9].get_ylabel() == "SAE activation"
        assert figure.axes[-1]._colorbar.cmap.name == "seismic"
        assert (tmp_path / "groups.png").exists()
        plt.close(figure)

    def test_histogram_figure_labels_feature_and_density(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''The corner label names the feature and its density.'''
        values = np.zeros((2, 512))
        values[0, :8] = np.linspace(0.1, 2.0, 8)
        histogram = comp.activation_histogram(values, 5)

        figure = comp.plot_activation_histogram(
            histogram, "Feature #12665", tmp_path / "hist.png", "test",
            dpi=60,
        )

        texts = [text.get_text() for text in figure.axes[0].texts]
        assert "Feature #12665\nDensity = 0.78%" in texts
        assert len(figure.axes[0].patches) == 5
        assert (tmp_path / "hist.png").exists()
        plt.close(figure)

    def test_latitude_pdf_figure_has_a_line_per_band(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Five legend entries, titled with the feature, outside axes.'''
        lat = np.tile(-84.375 + 11.25 * np.arange(16), 32)
        values = np.random.default_rng(seed=19921225).random((3, 512))
        result = comp.latitude_band_pdfs(values, lat, 8)

        figure = comp.plot_latitude_pdfs(
            result, "Feature #7652", tmp_path / "pdf.png", "test", dpi=60,
        )

        legend = figure.axes[0].get_legend()
        assert legend.get_title().get_text() == "Feature #7652"
        assert len(legend.get_texts()) == 5
        assert legend.get_texts()[0].get_text().startswith("60°N–90°N")
        assert (tmp_path / "pdf.png").exists()
        plt.close(figure)

    @pytest.mark.parametrize("log_scale", [False, True])
    def test_histogram_label_stays_above_the_bars(
            self,
            tmp_path: pathlib.Path,
            log_scale: bool,
    ) -> None:
        r'''The tallest bar, wherever it is, ends below the label box.'''
        values = np.zeros((4, 512))
        values[:, :400] = 1.0
        values[0, 400:410] = 0.1
        histogram = comp.activation_histogram(values, 10)

        figure = comp.plot_activation_histogram(
            histogram, "Feature #1", tmp_path / "hist.png", "test",
            log_scale=log_scale, dpi=60,
        )

        axis = figure.axes[0]
        figure.canvas.draw()
        box = axis.texts[0].get_bbox_patch().get_window_extent()
        label_bottom = box.transformed(axis.transAxes.inverted()).y0
        peak = float(histogram["counts"].max())
        bar_top = axis.transAxes.inverted().transform(
            axis.transData.transform((0.5, peak))
        )[1]
        assert bar_top < label_bottom
        plt.close(figure)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestCompositesErrors:
    r'''Error condition tests.'''

    def test_snapshot_series_rejects_unknown_mode(self) -> None:
        r'''A mode other than max or sum raises ValueError.'''
        with pytest.raises(ValueError, match="peak selection mode"):
            comp.snapshot_series(np.ones((1, 4)), "mean")

    def test_histogram_needs_positive_bin_count(self) -> None:
        r'''Zero bins raise ValueError.'''
        with pytest.raises(ValueError, match="hist-bins"):
            comp.activation_histogram(np.ones((1, 4)), 0)

    def test_groups_need_a_positive_value(self) -> None:
        r'''An all-zero series raises ValueError.'''
        with pytest.raises(ValueError, match="never positive"):
            comp.activation_groups(np.zeros(10))

