# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/correlate_sae_features_with_climatology.py.

Covers the 2 x 2 patch pooling against the model tokenizer, the grid
alignment check, the (weighted) correlation, the tables and the figure.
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
from einops import rearrange

# Internal modules
from evaluation.sae import correlate_sae_features_with_climatology as corr
from MyModel.interpret import token_coordinates


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_grid() -> tuple[np.ndarray, np.ndarray]:
    r'''Model-grid longitudes and latitudes, latitude ascending.'''
    return 5.625 * np.arange(64), np.linspace(-87.1875, 87.1875, 32)


def _make_dataset() -> xr.Dataset:
    r'''Climatology with one level variable (2 levels) and one surface.'''
    lon, lat = _make_grid()
    rng = np.random.default_rng(seed=19921225)
    return xr.Dataset(
        {
            "geopotential": (
                ("level", "longitude", "latitude"),
                rng.normal(size=(2, 64, 32)),
            ),
            "2m_temperature": (
                ("longitude", "latitude"), rng.normal(size=(64, 32)),
            ),
        },
        coords={"level": [500, 850], "longitude": lon, "latitude": lat},
    )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestClimatologyCorrelationUnittest:
    r'''Isolated tests for pooling, alignment and correlation.'''

    def test_pooling_matches_the_model_tokenizer(self) -> None:
        r'''A 2x2 stride-2 averaging conv + (w h) flatten equals pooling.'''
        rng = np.random.default_rng(seed=19921225)
        field = rng.normal(size=(64, 32)).astype(np.float32)
        conv = torch.nn.Conv2d(1, 1, kernel_size=2, stride=2, bias=False)
        with torch.no_grad():
            conv.weight.fill_(0.25)
            tokens = rearrange(
                conv(torch.from_numpy(field)[None, None]),
                "b c w h -> b (w h) c",
            )[0, :, 0].numpy()

        np.testing.assert_allclose(
            corr.pool_to_tokens(field), tokens, rtol=1e-5, atol=1e-6,
        )

    def test_pooled_centres_sit_on_token_centres(self) -> None:
        r'''The ascending-latitude model grid aligns with the tokens.'''
        lon, lat = _make_grid()
        token_lon, token_lat = token_coordinates(degrees=True)

        corr._validate_patch_alignment(lon, lat, token_lon, token_lat)

    def test_pooling_keeps_leading_axes(self) -> None:
        r'''A (level, lon, lat) stack pools to (level, 512).'''
        assert corr.pool_to_tokens(np.zeros((3, 64, 32))).shape == (3, 512)

    def test_pearson_plain_and_weighted(self) -> None:
        r'''Weights that drop the outlier restore a perfect correlation.'''
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.array([2.0, 4.0, 6.0, -10.0])

        assert corr.pearson(x, y) < 0.0
        assert corr.pearson(
            x, y, np.array([1.0, 1.0, 1.0, 0.0]),
        ) == pytest.approx(1.0)

    def test_cosine_is_uncentred_and_offset_sensitive(self) -> None:
        r'''Cosine ignores scale but not an added constant, unlike r.'''
        x = np.array([0.0, 1.0, 2.0, 3.0])
        y = np.array([3.0, 2.0, 1.0, 0.0])

        assert corr.cosine(x, 5.0 * x) == pytest.approx(1.0)
        assert corr.cosine(x, y) == pytest.approx(4.0 / 14.0)
        assert corr.pearson(x, y + 273.15) == pytest.approx(-1.0)
        assert corr.cosine(x, y + 273.15) > 0.0
        assert np.isnan(corr.cosine(x, np.zeros(4)))

    def test_cosine_weights_drop_tokens(self) -> None:
        r'''A zero weight removes that token from the cosine.'''
        x = np.array([1.0, 0.0, 5.0])
        y = np.array([1.0, 1.0, -5.0])

        assert corr.cosine(
            x, y, np.array([1.0, 1.0, 0.0]),
        ) == pytest.approx(1.0 / np.sqrt(2.0))

    def test_temperature_cosine_uses_the_requested_units(self) -> None:
        r'''Celsius and kelvin give different cosines but the same r.'''
        lon, lat = _make_grid()
        field = 273.15 + np.tile(np.linspace(-30.0, 30.0, 32), (64, 1))
        dataset = xr.Dataset(
            {"2m_temperature": (("longitude", "latitude"), field)},
            coords={"longitude": lon, "latitude": lat},
        )
        fields = corr.climatology_tokens(dataset)
        activation = np.clip(fields[0]["display"], 0.0, None)[:, None]
        _, token_lat = token_coordinates(degrees=True)

        celsius = corr.correlation_table(
            [1], ["#1"], activation, fields, token_lat, "display",
        )
        kelvin = corr.correlation_table(
            [1], ["#1"], activation, fields, token_lat, "raw",
        )

        np.testing.assert_allclose(fields[0]["display"],
                                   fields[0]["values"] - 273.15)
        assert celsius["r"].item() == pytest.approx(kelvin["r"].item())
        assert celsius["cosine"].item() > kelvin["cosine"].item()

    def test_zonal_anomaly_removes_each_latitude_mean(self) -> None:
        r'''Every latitude of A* averages to zero over the 32 longitudes.'''
        rng = np.random.default_rng(seed=19921225)
        values = rng.normal(size=(2, 512))

        anomaly = corr.zonal_anomaly(values)

        np.testing.assert_allclose(
            anomaly.reshape(2, 32, 16).mean(axis=1), 0.0, atol=1e-12,
        )
        np.testing.assert_allclose(
            values.reshape(2, 32, 16) - anomaly.reshape(2, 32, 16),
            np.broadcast_to(
                values.reshape(2, 32, 16).mean(axis=1, keepdims=True),
                (2, 32, 16),
            ),
        )

    def test_residual_r_ignores_shared_latitude_structure(self) -> None:
        r'''A common zonal profile gives r near 1 but residual r near 0.'''
        rng = np.random.default_rng(seed=19921225)
        zonal = np.tile(np.linspace(-1.0, 1.0, 16) ** 2, 32) * 10.0
        activation = zonal + rng.normal(size=512)
        field = zonal + rng.normal(size=512)
        _, token_lat = token_coordinates(degrees=True)
        fields = [{
            "variable": "x", "short": "X", "level": None,
            "values": field, "display": field,
        }]

        table = corr.correlation_table(
            [1], ["#1"], activation[:, None], fields, token_lat,
        )

        assert table["r"].item() > 0.9
        assert abs(table["residual_r"].item()) < 0.2
        assert table["feature_eddy_fraction"].item() < 0.2

    def test_residual_r_finds_shared_longitude_structure(self) -> None:
        r'''A common land-sea pattern survives removing zonal means.'''
        rng = np.random.default_rng(seed=19921225)
        pattern = np.repeat(np.sin(np.linspace(0.0, 6.0, 32)), 16)
        zonal = np.tile(np.linspace(0.0, 5.0, 16), 32)
        activation = zonal + pattern
        field = -3.0 * zonal ** 2 + pattern + 0.01 * rng.normal(size=512)
        _, token_lat = token_coordinates(degrees=True)
        fields = [{
            "variable": "x", "short": "X", "level": None,
            "values": field, "display": field,
        }]

        table = corr.correlation_table(
            [1], ["#1"], activation[:, None], fields, token_lat,
        )

        assert table["r"].item() < 0.0
        assert table["residual_r"].item() == pytest.approx(1.0, abs=1e-3)

    def test_correlation_table_covers_every_level_and_surface(self) -> None:
        r'''One row per feature per level and per surface variable.'''
        fields = corr.climatology_tokens(_make_dataset())
        activation = np.stack(
            [fields[0]["values"], -fields[2]["values"]], axis=1,
        )
        _, token_lat = token_coordinates(degrees=True)

        table = corr.correlation_table(
            [4, 9], ["#4", "#9"], activation, fields, token_lat,
        )

        assert len(table) == 2 * 3
        assert table["level"].isna().tolist()[:3] == [False, False, True]
        first = table[(table["feature"] == 4) & (table["level"] == 500)]
        last = table[(table["feature"] == 9) & table["level"].isna()]
        assert first["r"].item() == pytest.approx(1.0)
        assert last["r"].item() == pytest.approx(-1.0)

    def test_wide_table_has_a_column_per_feature(self) -> None:
        r'''The wide table keeps field order and feature labels.'''
        fields = corr.climatology_tokens(_make_dataset())
        _, token_lat = token_coordinates(degrees=True)
        table = corr.correlation_table(
            [1, 2], ["#1", "#2"], np.ones((512, 2)) + np.arange(512)[:, None],
            fields, token_lat,
        )

        wide = corr.wide_table(table)

        assert wide.columns.tolist() == ["short", "level", "#1", "#2"]
        assert wide["short"].tolist() == ["Z", "Z", "T2m"]


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestClimatologyCorrelationFunctional:
    r'''File and figure tests.'''

    def test_load_climatology_reads_the_saved_mean(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''An existing time-mean NetCDF is read without the zarr.'''
        path = tmp_path / "mean.nc"
        _make_dataset().to_netcdf(path)

        dataset = corr.load_climatology(path, tmp_path / "missing.zarr")

        assert set(dataset.data_vars) == {"geopotential", "2m_temperature"}

    def test_plot_draws_profiles_and_surface_bars(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Two features: two profile panels above two bar panels.'''
        fields = corr.climatology_tokens(_make_dataset())
        _, token_lat = token_coordinates(degrees=True)
        table = corr.correlation_table(
            [1, 2], ["#1", "#2"],
            np.stack([fields[0]["values"], fields[2]["values"]], axis=1),
            fields, token_lat,
        )

        figure = corr.plot_correlations(
            table, "test", tmp_path / "corr.png", dpi=60,
        )

        assert [axis.get_title(loc="left") for axis in figure.axes] == [
            "(a) #1", "(b) #2", "(c) #1", "(d) #2",
        ]
        assert figure._suptitle is None
        assert len(figure.legends) == 1
        assert len(figure.axes[0].get_lines()) == 1 + 1
        assert len(figure.axes[2].patches) == 1
        assert (tmp_path / "corr.png").exists()
        plt.close(figure)


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestClimatologyCorrelationErrors:
    r'''Error condition tests.'''

    def test_zonal_anomaly_rejects_other_lengths(self) -> None:
        r'''A vector that is not 512 tokens raises ValueError.'''
        with pytest.raises(ValueError, match="512"):
            corr.zonal_anomaly(np.zeros(500))

    def test_pooling_rejects_other_grids(self) -> None:
        r'''A grid that is not 64 x 32 raises ValueError.'''
        with pytest.raises(ValueError, match="not"):
            corr.pool_to_tokens(np.zeros((32, 64)))

    def test_alignment_rejects_flipped_latitude(self) -> None:
        r'''A north-to-south grid is caught before correlating.'''
        lon, lat = _make_grid()
        token_lon, token_lat = token_coordinates(degrees=True)

        with pytest.raises(ValueError, match="orientation"):
            corr._validate_patch_alignment(
                lon, lat[::-1], token_lon, token_lat,
            )

    def test_correlation_table_rejects_unknown_cosine_units(self) -> None:
        r'''Units other than display or raw raise ValueError.'''
        with pytest.raises(ValueError, match="cosine_units"):
            corr.correlation_table(
                [1], ["#1"], np.ones((512, 1)), [], np.zeros(512), "K",
            )

    def test_load_climatology_rejects_missing_inputs(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Without the mean file and the zarr, FileNotFoundError.'''
        with pytest.raises(FileNotFoundError):
            corr.load_climatology(tmp_path / "a.nc", tmp_path / "b.zarr")
