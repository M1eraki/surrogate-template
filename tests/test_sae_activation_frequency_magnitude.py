import csv
import matplotlib
import numpy as np
import pytest
import torch

matplotlib.use("Agg")

from evaluation.sae.plot_sae_activation_frequency_magnitude import (
    accumulate_feature_statistics,
    compute_diagnostics,
    plot_frequency_magnitude,
    plot_spatial_decomposition,
    plot_top20_decomposition,
    summarise_feature_statistics,
    summarise_spatial_maps,
    validate_inputs,
    write_statistics_csv,
)


class FakeSAE(torch.nn.Module):
    n_input = 3
    n_dict = 4
    k = 2
    normalisation_mode = "uncentered_rms"

    def encode(self, x):
        activations = torch.stack(
            (
                torch.relu(x[:, 0]),
                torch.where(x[:, 1] > 0, torch.full_like(x[:, 1], 2.0), torch.zeros_like(x[:, 1])),
                torch.zeros_like(x[:, 0]),
                torch.relu(x[:, 0] + x[:, 1]),
            ),
            dim=1,
        )
        return activations, torch.empty(0, device=x.device)


def _expected(cache, start, stop):
    x = torch.from_numpy(cache[start:stop].reshape(-1, cache.shape[-1]))
    acts, _ = FakeSAE().encode(x)
    return (
        acts.sum(dim=0, dtype=torch.float64).numpy(),
        (acts > 0).sum(dim=0).numpy(),
        acts.amax(dim=0).numpy(),
    )


def test_accumulate_statistics_streams_exact_positive_activations():
    cache = np.asarray(
        [
            [[-1, 0, 0], [1, 1, 0]],
            [[2, -1, 0], [0, 3, 0]],
            [[4, 2, 0], [-2, 1, 0]],
            [[3, 0, 0], [1, -3, 0]],
        ],
        dtype=np.float32,
    )
    expected_total, expected_count, expected_max = _expected(cache, 1, 4)
    totals = accumulate_feature_statistics(
        FakeSAE(),
        cache,
        start=1,
        stop=4,
        device=torch.device("cpu"),
        snapshots_per_batch=2,
        log_every=0,
        map_features=np.asarray([0, 3]),
    )
    assert totals["n_samples"] == 6
    np.testing.assert_allclose(totals["total_activation"], expected_total)
    np.testing.assert_array_equal(totals["n_active"], expected_count)
    np.testing.assert_allclose(totals["max_activation"], expected_max)

    x = torch.from_numpy(cache[1:4])
    flat = x.reshape(-1, x.shape[-1])
    acts, _ = FakeSAE().encode(flat)
    acts = acts.reshape(3, 2, 4)[:, :, [0, 3]]
    np.testing.assert_array_equal(totals["map_feature_ids"], [0, 3])
    np.testing.assert_allclose(
        totals["spatial_total_activation"],
        acts.sum(dim=0, dtype=torch.float64).T.numpy(),
    )
    np.testing.assert_array_equal(
        totals["spatial_active_count"],
        (acts > 0).sum(dim=0).T.numpy(),
    )


def test_summary_keeps_dead_features_and_satisfies_decomposition():
    totals = {
        "total_activation": np.asarray([10.0, 6.0, 0.0, 10.0]),
        "n_active": np.asarray([5, 2, 0, 4]),
        "max_activation": np.asarray([3.0, 4.0, 0.0, 5.0]),
        "n_samples": 10,
    }
    summary = summarise_feature_statistics(totals)
    np.testing.assert_array_equal(summary["order"], [0, 3, 1, 2])
    assert np.isnan(summary["conditional_mean_activation"][2])
    assert summary["activation_frequency"][2] == 0.0
    alive = summary["n_active"] > 0
    np.testing.assert_allclose(
        summary["mean_activation"][alive],
        summary["activation_frequency"][alive]
        * summary["conditional_mean_activation"][alive],
    )


def test_spatial_summary_decomposes_each_token():
    totals = {
        "map_feature_ids": np.asarray([3, 7]),
        "spatial_total_activation": np.asarray(
            [[4.0, 0.0, 9.0], [2.0, 8.0, 0.0]]
        ),
        "spatial_active_count": np.asarray(
            [[2, 0, 3], [1, 4, 0]]
        ),
        "n_snapshots": 4,
    }
    maps = summarise_spatial_maps(totals)
    np.testing.assert_allclose(
        maps["mean_activation"],
        [[1.0, 0.0, 2.25], [0.5, 2.0, 0.0]],
    )
    np.testing.assert_allclose(
        maps["activation_frequency"],
        [[0.5, 0.0, 0.75], [0.25, 1.0, 0.0]],
    )
    assert np.isnan(maps["conditional_mean_activation"][0, 1])
    alive = maps["spatial_active_count"] > 0
    np.testing.assert_allclose(
        maps["mean_activation"][alive],
        maps["activation_frequency"][alive]
        * maps["conditional_mean_activation"][alive],
    )


class MetadataSAE:
    def __init__(
        self,
        n_input=1024,
        n_dict=4096,
        k=64,
        normalisation_mode="uncentered_rms",
    ):
        self.n_input = n_input
        self.n_dict = n_dict
        self.k = k
        self.normalisation_mode = normalisation_mode


@pytest.mark.parametrize(
    "shape,n_times,mode,sae,error",
    [
        ((4, 511, 1024), 4, "uncentered_rms", MetadataSAE(), "512"),
        ((4, 512, 1023), 4, "uncentered_rms", MetadataSAE(), "1024"),
        ((4, 512, 1024), 3, "uncentered_rms", MetadataSAE(), "timestamps"),
        ((4, 512, 1024), 4, "centered_mean_norm", MetadataSAE(), "metadata"),
        ((4, 512, 1024), 4, "uncentered_rms", MetadataSAE(normalisation_mode="centered_mean_norm"), "checkpoint"),
        ((4, 512, 1024), 4, "uncentered_rms", MetadataSAE(n_dict=2048), "4096"),
        ((4, 512, 1024), 4, "uncentered_rms", MetadataSAE(k=32), "64"),
    ],
)
def test_validate_inputs_rejects_mismatches(shape, n_times, mode, sae, error):
    with pytest.raises(ValueError, match=error):
        validate_inputs(shape, n_times, mode, sae)


def _small_summary():
    totals = {
        "total_activation": np.asarray([12.0, 8.0, 0.0, 4.0]),
        "n_active": np.asarray([6, 2, 0, 1]),
        "max_activation": np.asarray([3.0, 5.0, 0.0, 4.0]),
        "n_samples": 8,
    }
    return summarise_feature_statistics(totals)


def test_csv_contains_every_feature_in_rank_order(tmp_path):
    summary = _small_summary()
    path = tmp_path / "statistics.csv"
    write_statistics_csv(summary, path)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["feature_id"]) for row in rows] == [0, 1, 3, 2]
    assert [int(row["rank"]) for row in rows] == [1, 2, 3, 4]
    assert rows[-1]["conditional_mean_activation"].lower() == "nan"
    assert all(int(row["n_samples"]) == 8 for row in rows)


def test_diagnostics_reports_identity_and_threshold_counts():
    diagnostics = compute_diagnostics(_small_summary())
    assert diagnostics["max_absolute_difference"] == pytest.approx(0.0)
    assert diagnostics["max_relative_difference"] == pytest.approx(0.0)
    assert diagnostics["n_dead"] == 1
    assert diagnostics["n_frequency_gt_0_99"] == 0
    assert diagnostics["n_frequency_gt_0_9"] == 0
    assert diagnostics["n_frequency_lt_0_1"] == 1
    assert diagnostics["n_frequency_lt_0_01"] == 1
    assert diagnostics["frequency_quantiles"].shape == (9,)
    assert diagnostics["conditional_quantiles"].shape == (9,)


def test_plot_functions_create_only_requested_pngs(tmp_path):
    summary = _small_summary()
    scatter = tmp_path / "frequency.png"
    top20 = tmp_path / "top20.png"
    spatial = tmp_path / "spatial.png"
    plot_frequency_magnitude(summary, scatter, n_top=3, dpi=100)
    plot_top20_decomposition(summary, top20, n_top=3, dpi=100)
    token_lon = np.repeat(np.linspace(5.625, 354.375, 32), 16)
    token_lat = np.tile(np.linspace(-84.375, 84.375, 16), 32)
    spatial_maps = {
        "feature_ids": np.asarray([0, 1, 3]),
        "mean_activation": np.ones((3, 512)),
        "activation_frequency": np.full((3, 512), 0.5),
        "conditional_mean_activation": np.full((3, 512), 2.0),
        "spatial_active_count": np.ones((3, 512), dtype=np.int64),
    }
    plot_spatial_decomposition(
        spatial_maps, token_lon, token_lat, spatial, dpi=100
    )
    assert scatter.is_file() and scatter.stat().st_size > 0
    assert top20.is_file() and top20.stat().st_size > 0
    assert spatial.is_file() and spatial.stat().st_size > 0
    assert not list(tmp_path.glob("*.pdf"))


def test_validate_inputs_accepts_expected_configuration():
    validate_inputs(
        (1464, 512, 1024),
        1464,
        "uncentered_rms",
        MetadataSAE(),
    )


def test_spatial_plot_reserves_non_overlapping_title_and_colorbar_space(
    tmp_path, monkeypatch
):
    import evaluation.sae.plot_sae_activation_frequency_magnitude as module

    token_lon = np.repeat(np.linspace(5.625, 354.375, 32), 16)
    token_lat = np.tile(np.linspace(-84.375, 84.375, 16), 32)
    spatial_maps = {
        "feature_ids": np.asarray([1838, 3418, 646]),
        "mean_activation": np.ones((3, 512)),
        "activation_frequency": np.full((3, 512), 0.5),
        "conditional_mean_activation": np.full((3, 512), 2.0),
        "spatial_active_count": np.ones((3, 512), dtype=np.int64),
    }
    map_axes = []
    color_axes = []
    original_draw_map = module._draw_map
    original_add_colorbar = module._add_panel_colorbar

    def record_map(axis, *args, **kwargs):
        map_axes.append(axis)
        return original_draw_map(axis, *args, **kwargs)

    def record_colorbar(figure, axis, mesh, label, *args, **kwargs):
        bar = original_add_colorbar(
            figure, axis, mesh, label, *args, **kwargs
        )
        color_axes.append(bar.ax)
        return bar

    def inspect_layout(figure, *_args, **_kwargs):
        figure.canvas.draw()
        assert len(map_axes) == 9
        assert len(color_axes) == 9
        for index, (map_axis, color_axis) in enumerate(
            zip(map_axes, color_axes)
        ):
            map_box = map_axis.get_position()
            color_box = color_axis.get_position()
            assert color_box.x0 > map_box.x1
            assert color_box.height == pytest.approx(map_box.height, rel=0.01)
            column = index % 3
            if column < 2:
                next_map_box = map_axes[index + 1].get_position()
                assert color_box.x1 < next_map_box.x0
                label_box = color_axis.yaxis.label.get_window_extent(
                    figure.canvas.get_renderer()
                )
                next_map_pixels = map_axes[index + 1].get_window_extent()
                assert label_box.x1 < next_map_pixels.x0

        renderer = figure.canvas.get_renderer()
        title_boxes = [axis.title.get_window_extent(renderer) for axis in map_axes[:3]]
        super_box = figure._suptitle.get_window_extent(renderer)
        assert super_box.y0 > max(box.y1 for box in title_boxes)

    monkeypatch.setattr(module, "_draw_map", record_map)
    monkeypatch.setattr(module, "_add_panel_colorbar", record_colorbar)
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", inspect_layout)
    module.plot_spatial_decomposition(
        spatial_maps,
        token_lon,
        token_lat,
        tmp_path / "layout.png",
        dpi=100,
    )
