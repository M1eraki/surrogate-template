# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/plot_sae_european_heatwave_reconstruction_quality.py.

Covers the per-token reconstruction metrics, the raw-space
reconstruction against the forecast substitution hook, the colour
limits and the map figure.
'''

# System modules
import pathlib

# External modules
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch

# Internal modules
from evaluation.sae import (
    plot_sae_european_heatwave_reconstruction_quality as quality,
)
from MyModel.interpret.sae import TopKSAE, initialise_sae
from MyModel.interpret.substitution import SAESubstitution


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _build_sae(mode: str) -> TopKSAE:
    r'''Return a small initialised autoencoder of width 4.'''
    online = mode == quality.ONLINE_MODE
    sae = TopKSAE(
        n_input=4, n_dict=8, k=2, k_aux=2,
        encoder_bias=not online, unit_norm_decoder=online,
        normalisation_mode=mode,
    )
    initialise_sae(
        sae, generator=torch.Generator().manual_seed(19921225)
    )
    sae.eval()
    sae.requires_grad_(False)
    return sae


def _build_network() -> torch.nn.Module:
    r'''Return a module exposing a list of linear blocks.'''
    network = torch.nn.Module()
    network.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
    return network


def _make_hidden() -> np.ndarray:
    r'''Return deterministic raw activations shaped (2, 5, 4).'''
    rng = np.random.default_rng(seed=19921225)
    return (3.0 + rng.normal(size=(2, 5, 4))).astype(np.float32)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestReconstructionQualityUnittest:
    r'''Isolated tests for metrics, reconstruction and limits.'''

    def test_token_metrics_of_identical_vectors(self) -> None:
        r'''A perfect reconstruction has cosine 1 and zero error.'''
        hidden = _make_hidden()

        metrics = quality.token_metrics(hidden, hidden)

        np.testing.assert_allclose(metrics["cosine"], 1.0, atol=1e-12)
        np.testing.assert_allclose(metrics["relative_error"], 0.0)
        np.testing.assert_allclose(
            metrics["norm"], np.linalg.norm(hidden, axis=-1), rtol=1e-6,
        )

    def test_token_metrics_of_known_vectors(self) -> None:
        r'''Orthogonal and halved vectors give the textbook values.'''
        hidden = np.asarray([[3.0, 4.0], [2.0, 0.0]])
        recon = np.asarray([[-4.0, 3.0], [1.0, 0.0]])

        metrics = quality.token_metrics(hidden, recon)

        np.testing.assert_allclose(metrics["norm"], [5.0, 2.0])
        np.testing.assert_allclose(metrics["recon_norm"], [5.0, 1.0])
        np.testing.assert_allclose(metrics["cosine"], [0.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(
            metrics["relative_error"], [np.sqrt(2.0), 0.5],
        )

    @pytest.mark.parametrize(
        "mode", [quality.ONLINE_MODE, "centered_mean_norm"],
    )
    def test_reconstruct_hidden_matches_substitution_hook(
            self,
            mode: str,
    ) -> None:
        r'''The raw reconstruction equals the forecast hook's.'''
        sae = _build_sae(mode)
        mean = torch.tensor([0.5, -0.2, 0.1, 0.0])
        scale = 1.3
        hidden = _make_hidden()
        hook = SAESubstitution(_build_network(), sae, mean, scale, 0)
        expected = hook.reconstruct(torch.from_numpy(hidden)).numpy()

        actual = quality.reconstruct_hidden(sae, hidden, mean, scale)

        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)

    def test_metric_norms_cover_values_with_natural_bounds(self) -> None:
        r'''Cosine ends at 1, error starts at 0, all values inside.'''
        display = {
            "norm": np.asarray([123.0, 178.0]),
            "cosine": np.asarray([0.934, 0.999]),
            "relative_error": np.asarray([0.04, 0.361]),
        }

        norms = quality.metric_norms(display)

        assert (norms["norm"].vmin, norms["norm"].vmax) == (120.0, 180.0)
        assert norms["cosine"].vmin == pytest.approx(0.93)
        assert norms["cosine"].vmax == pytest.approx(1.0)
        assert norms["relative_error"].vmin == pytest.approx(0.0)
        assert norms["relative_error"].vmax == pytest.approx(0.37)

    def test_recon_norm_shares_the_norm_colour_scale(self) -> None:
        r'''||h_hat|| uses the ||h|| limits, widened to cover both.'''
        display = {
            "norm": np.asarray([123.0, 178.0]),
            "recon_norm": np.asarray([101.0, 150.0]),
            "cosine": np.asarray([0.95]),
            "relative_error": np.asarray([0.1]),
        }

        norms = quality.metric_norms(display, include_recon_norm=True)

        assert norms["recon_norm"] is norms["norm"]
        assert (norms["norm"].vmin, norms["norm"].vmax) == (100.0, 180.0)
        assert "recon_norm" not in quality.metric_norms(display)

    def test_accumulate_means_averages_per_state_reconstruction(
            self,
    ) -> None:
        r'''h_hat is reconstructed state by state, then averaged.'''
        rng = np.random.default_rng(seed=19921225)
        states = rng.normal(size=(5, 3, 2)).astype(np.float32)

        mean_h, mean_hat, count = quality.accumulate_means(
            [states[:2], states[2:]], lambda chunk: np.abs(chunk),
        )

        assert count == 5
        np.testing.assert_allclose(mean_h, states.mean(axis=0), rtol=1e-6)
        np.testing.assert_allclose(
            mean_hat, np.abs(states).mean(axis=0), rtol=1e-6,
        )

    def test_year_chunks_from_cache_keep_only_that_year(self) -> None:
        r'''Cached states outside the year are not averaged.'''
        times = np.arange(
            np.datetime64("2019-12-31T12"), np.datetime64("2020-01-02T00"),
            np.timedelta64(6, "h"),
        )
        cache = np.arange(times.size, dtype=np.float32)[:, None, None]

        chunks = list(quality._year_hidden_chunks(
            2020, None, "", None, cache, times,
        ))

        values = np.concatenate(chunks).ravel()
        np.testing.assert_array_equal(values, [2.0, 3.0, 4.0, 5.0])

    def test_saved_annual_means_of_another_sae_are_ignored(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Means saved for another checkpoint trigger a recompute.'''
        path = tmp_path / "annual.npz"
        np.savez(
            path, mean_h=np.zeros((2, 2)), mean_h_hat=np.zeros((2, 2)),
            n_states=np.int64(4), sae_path=np.asarray("/other/sae.pt"),
        )

        assert quality._load_annual_means(path) is None
        assert quality._load_annual_means(tmp_path / "missing.npz") is None

    def test_interior_ticks_leave_out_the_edges(self) -> None:
        r'''No tick sits on a panel boundary, where neighbours collide.'''
        np.testing.assert_allclose(
            quality.interior_ticks(-180.0, 180.0, 90.0), [-90.0, 0.0, 90.0],
        )
        np.testing.assert_allclose(
            quality.interior_ticks(-10.0, 60.0, 20.0), [0.0, 20.0, 40.0],
        )
        np.testing.assert_allclose(
            quality.interior_ticks(-90.0, 90.0, 30.0),
            [-60.0, -30.0, 0.0, 30.0, 60.0],
        )

    def test_readable_lon_step_widens_on_narrow_global_panels(self) -> None:
        r'''A 2.5 inch global panel needs 90 degrees between labels.'''
        assert quality.readable_lon_step(360.0, 2.5) == 90.0
        assert quality.readable_lon_step(70.0, 2.5) == 20.0
        assert quality.readable_lon_step(360.0, 0.1) == 180.0

    def test_channel_norms_are_shared_and_zero_centred(self) -> None:
        r'''Each channel's bound covers both h and h_hat.'''
        original = np.asarray([[[1.0, -2.0]], [[0.5, 0.2]]])
        recon = np.asarray([[[0.5, 3.0]], [[0.0, 0.0]]])

        norms = quality.channel_norms(original, recon)

        assert [(n.vmin, n.vmax) for n in norms] == [
            (-3.0, 3.0), (-0.5, 0.5),
        ]

    def test_map_layout_rows_are_one_map_tall(self) -> None:
        r'''The row height follows the extent aspect, gaps stay fixed.'''
        (width, height), adjust = quality.map_layout(
            4, 3, quality.GLOBAL_EXTENT,
        )
        panel_width = (
            width * (adjust["right"] - adjust["left"])
            / (3 + adjust["wspace"] * 2)
        )
        map_height = panel_width / 2.0

        assert height == pytest.approx(
            quality.HEADER_IN + quality.BOTTOM_IN
            + 4 * map_height + 3 * quality.ROW_GAP_IN
        )
        assert adjust["hspace"] == pytest.approx(
            quality.ROW_GAP_IN / map_height
        )

    def test_map_tick_steps_widen_for_the_globe(self) -> None:
        r'''Regional maps keep 20-degree ticks; the globe 60 and 30.'''
        assert quality.map_tick_steps((-10.0, 60.0, 30.0, 70.0)) == (
            20.0, 20.0,
        )
        assert quality.map_tick_steps(quality.GLOBAL_EXTENT) == (
            60.0, 30.0,
        )

    def test_global_map_flag_defaults_off(self) -> None:
        r'''The global view is opt-in.'''
        assert not quality.build_parser().parse_args([]).global_map
        assert quality.build_parser().parse_args(
            ["--global-map"]
        ).global_map

    def test_region_tokens_wrap_longitudes(self) -> None:
        r'''Tokens at 355 E fall inside a region starting at 10 W.'''
        mask = quality._region_tokens(
            np.asarray([355.0, 100.0, 20.0]),
            np.asarray([50.0, 50.0, 80.0]),
            (-10.0, 60.0, 30.0, 70.0),
        )

        assert mask.tolist() == [True, False, False]


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestReconstructionQualityFunctional:
    r'''Figure-level tests.'''

    @pytest.mark.parametrize(
        ("extent", "show_recon_norm"),
        [
            ((-10.0, 60.0, 30.0, 70.0), False),
            (quality.GLOBAL_EXTENT, True),
        ],
    )
    def test_plot_maps_draws_four_rows_with_colorbars(
            self,
            tmp_path: pathlib.Path,
            extent: tuple,
            show_recon_norm: bool,
    ) -> None:
        r'''One row per metric plus T2m, each with its own colour bar.'''
        rng = np.random.default_rng(seed=19921225)
        shape = (2, 64, 32)
        metric_maps = {
            "norm": 100.0 + 50.0 * rng.random(shape),
            "recon_norm": 90.0 + 50.0 * rng.random(shape),
            "cosine": 0.9 + 0.1 * rng.random(shape),
            "relative_error": 0.4 * rng.random(shape),
        }
        event = pd.Series({
            "event_id": 1,
            "start_date": pd.Timestamp("2020-07-05"),
            "end_date": pd.Timestamp("2020-07-06"),
        })

        figure = quality._plot_maps(
            event=event,
            times=np.asarray([
                np.datetime64("2020-07-05"), np.datetime64("2020-07-06"),
            ]),
            metric_maps=metric_maps,
            t2m_celsius=20.0 + rng.normal(size=shape),
            longitude=np.linspace(0.0, 360.0, 64, endpoint=False),
            latitude=np.linspace(-87.1875, 87.1875, 32),
            map_extent=extent,
            t2m_cmap="coolwarm",
            display_interpolation_factor=1,
            contour_levels=8,
            output_path=tmp_path / "maps.png",
            show_recon_norm=show_recon_norm,
        )

        assert (tmp_path / "maps.png").exists()
        expected = [
            quality.NORM_CMAP, quality.COSINE_CMAP,
            quality.ERROR_CMAP, "coolwarm",
        ]
        if show_recon_norm:
            expected.insert(1, quality.NORM_CMAP)
        bars = figure.axes[-len(expected):]
        assert [bar._colorbar.cmap.name for bar in bars] == expected
        assert len(figure.axes) == len(expected) * 3
        plt.close(figure)

    @pytest.mark.parametrize(
        "extent", [(-10.0, 60.0, 30.0, 70.0), quality.GLOBAL_EXTENT],
    )
    def test_plot_channels_draws_h_over_h_hat(
            self,
            tmp_path: pathlib.Path,
            extent: tuple,
    ) -> None:
        r'''Two rows of maps and one horizontal colour bar per column.'''
        rng = np.random.default_rng(seed=19921225)
        hidden = rng.normal(size=(512, 16))
        event = pd.Series({"event_id": 3})

        figure = quality._plot_channels(
            event=event,
            time=np.datetime64("2020-08-06"),
            hidden=hidden,
            reconstruction=0.8 * hidden,
            channels=[0, 1, 2],
            longitude=np.linspace(0.0, 360.0, 64, endpoint=False),
            latitude=np.linspace(-87.1875, 87.1875, 32),
            map_extent=extent,
            display_interpolation_factor=1,
            contour_levels=8,
            output_path=tmp_path / "dims.png",
        )

        assert (tmp_path / "dims.png").exists()
        assert len(figure.axes) == 2 * 3 + 3
        bars = figure.axes[-3:]
        assert all(
            bar._colorbar.orientation == "horizontal" for bar in bars
        )
        assert [bar._colorbar.cmap.name for bar in bars] == [
            quality.CHANNEL_CMAP,
        ] * 3
        plt.close(figure)

    def test_error_vs_norm_reports_region_correlation(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Pearson r uses only tokens inside the region.'''
        table = pd.DataFrame({
            "norm": [1.0, 2.0, 3.0, 10.0],
            "relative_error": [0.1, 0.2, 0.3, 0.0],
            "in_region": [True, True, True, False],
        })

        pearson = quality._plot_error_vs_norm(
            table, "test", tmp_path / "scatter.png",
        )

        assert pearson == pytest.approx(1.0)
        assert (tmp_path / "scatter.png").exists()


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestReconstructionQualityErrors:
    r'''Error condition tests.'''

    def test_token_metrics_shape_mismatch_raises(self) -> None:
        r'''Arrays of different shapes raise ValueError.'''
        with pytest.raises(ValueError, match="differ"):
            quality.token_metrics(np.zeros((2, 4)), np.zeros((3, 4)))

    def test_plot_channels_rejects_out_of_range_dimension(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A dimension past the vector width raises ValueError.'''
        with pytest.raises(ValueError, match="outside"):
            quality._plot_channels(
                event=pd.Series({"event_id": 1}),
                time=np.datetime64("2020-07-05"),
                hidden=np.zeros((512, 4)),
                reconstruction=np.zeros((512, 4)),
                channels=[4],
                longitude=np.linspace(0.0, 360.0, 64, endpoint=False),
                latitude=np.linspace(-87.1875, 87.1875, 32),
                map_extent=(-10.0, 60.0, 30.0, 70.0),
                display_interpolation_factor=1,
                contour_levels=8,
                output_path=tmp_path / "dims.png",
            )

    def test_accumulate_means_without_states_raises(self) -> None:
        r'''An empty source cannot produce an annual mean.'''
        with pytest.raises(ValueError, match="No state"):
            quality.accumulate_means([], lambda chunk: chunk)

    def test_day_stride_must_be_positive(self) -> None:
        r'''A zero day stride is rejected before any data is read.'''
        with pytest.raises(ValueError, match="day-stride"):
            quality.main(["--day-stride", "0"])
