# -*- coding: utf-8 -*-
r'''Tests for MyModel/networks/token_coords.py.

Covers grid coordinates (default and from zarr), the pole-row
removal and the token centroids and harmonic features used by the
Swin U-Net rotary embeddings.
'''

# System modules
import pathlib

# External modules
import numpy as np
import pytest
import torch
import xarray as xr

# Internal modules
from MyModel.networks import token_coords


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _create_grid_store(
        path: pathlib.Path,
        lat_deg: np.ndarray,
        lon_deg: np.ndarray,
        latitude_name: str = "latitude",
) -> str:
    r'''Write a zarr store holding only a grid and a dummy field.'''
    field = np.zeros((lon_deg.size, lat_deg.size), dtype=np.float32)
    ds = xr.Dataset(
        {"field": (("longitude", latitude_name), field)},
        coords={"longitude": lon_deg, latitude_name: lat_deg},
    )
    ds.to_zarr(str(path), mode="w")
    return str(path)


def _small_grid() -> tuple:
    r'''Return a 16 lon x 8 lat grid without the south pole.'''
    lat_deg = np.linspace(-90.0, 90.0, 9)[1:]
    lon_deg = np.arange(16) * 22.5
    return lat_deg, lon_deg


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestTokenCoordsFunctional:
    r'''End-to-end tests for grid and token coordinates.'''

    def test_resolve_grid_coords_reads_store(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''resolve_grid_coords returns the coordinates in a store.'''
        lat_deg = np.linspace(-90.0, 90.0, 5)
        lon_deg = np.arange(8) * 45.0
        path = _create_grid_store(
            tmp_path / "grid.zarr", lat_deg, lon_deg,
        )

        lat, lon = token_coords.resolve_grid_coords(
            [8, 5], coord_source_path=path,
        )

        np.testing.assert_allclose(lat, lat_deg)
        np.testing.assert_allclose(lon, lon_deg)

    def test_default_grid_matches_wb2_1p5_degree(self) -> None:
        r'''Default (240, 121) grid is the WB2 1.5 degree grid.'''
        lat, lon = token_coords.default_grid_coords([240, 121])

        assert lat.shape == (121,)
        assert lon.shape == (240,)
        np.testing.assert_allclose(lat[:3], [-90.0, -88.5, -87.0])
        assert lat[-1] == pytest.approx(90.0)
        assert lon[1] == pytest.approx(1.5)
        assert lon[-1] == pytest.approx(358.5)

    def test_mesh_features_cover_1p5_degree_bottleneck(self) -> None:
        r'''Bottleneck features have one row per 60 x 30 token.'''
        lat, lon = token_coords.default_grid_coords([240, 121])
        lat = token_coords.drop_pole_latitude(lat)

        mesh = token_coords.build_token_mesh_features(
            lat, lon, n_pool=2, max_l=3,
        )

        assert mesh.shape == (1800, 16)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestTokenCoordsUnittest:
    r'''Isolated unit tests for the coordinate helpers.'''

    @pytest.mark.parametrize("pole_index", [0, -1])
    def test_validate_pole_index_accepts_first_and_last(
            self,
            pole_index: int,
    ) -> None:
        r'''validate_pole_index returns 0 and -1 unchanged.'''
        assert token_coords.validate_pole_index(pole_index) == (
            pole_index
        )

    def test_resolve_grid_coords_defaults_without_store(self) -> None:
        r'''resolve_grid_coords builds the default grid for None.'''
        lat, lon = token_coords.resolve_grid_coords([8, 5])

        np.testing.assert_allclose(lat, [-90.0, -45.0, 0.0, 45.0, 90.0])
        np.testing.assert_allclose(lon, np.arange(8) * 45.0)

    def test_drop_pole_latitude_removes_first_row(self) -> None:
        r'''pole_index 0 removes the south pole of an S->N grid.'''
        lat = token_coords.drop_pole_latitude([-90.0, -45.0, 0.0])

        np.testing.assert_allclose(lat, [-45.0, 0.0])

    def test_drop_pole_latitude_removes_last_row(self) -> None:
        r'''pole_index -1 removes the south pole of an N->S grid.'''
        lat = token_coords.drop_pole_latitude(
            [90.0, 0.0, -90.0], pole_index=-1,
        )

        np.testing.assert_allclose(lat, [90.0, 0.0])

    def test_build_token_coords_is_longitude_major(self) -> None:
        r'''Token axis 0 is longitude and axis 1 latitude.'''
        lat_deg, lon_deg = _small_grid()

        coords = token_coords.build_token_coords(
            lat_deg, lon_deg, n_pool=1,
        )

        assert coords.shape == (8, 4, 2)
        assert coords[0, 0, 1].item() == pytest.approx(
            np.deg2rad(11.25), abs=1e-5,
        )
        assert coords[1, 0, 1].item() == pytest.approx(
            np.deg2rad(56.25), abs=1e-5,
        )
        assert coords[0, 1, 0] < coords[0, 0, 0]

    def test_build_token_coords_pools_twice(self) -> None:
        r'''n_pool=2 merges 4 x 4 grid points per token.'''
        lat_deg, lon_deg = _small_grid()

        coords = token_coords.build_token_coords(
            lat_deg, lon_deg, n_pool=2,
        )

        assert coords.shape == (4, 2, 2)
        assert coords[0, 0, 1].item() == pytest.approx(
            np.deg2rad(33.75), abs=1e-5,
        )

    def test_build_token_mesh_features_rows_follow_tokens(
            self,
    ) -> None:
        r'''Mesh rows equal tokens and degree 0 is constant.'''
        lat_deg, lon_deg = _small_grid()

        mesh = token_coords.build_token_mesh_features(
            lat_deg, lon_deg, n_pool=1, max_l=2,
        )

        assert mesh.shape == (32, 9)
        torch.testing.assert_close(mesh[:, 0], torch.ones(32))


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestTokenCoordsErrors:
    r'''Error condition tests for the coordinate helpers.'''

    def test_validate_pole_index_rejects_middle_row(self) -> None:
        r'''validate_pole_index rejects indices other than 0, -1.'''
        with pytest.raises(ValueError, match="pole_index"):
            token_coords.validate_pole_index(1)

    @pytest.mark.parametrize("shape", [[240], [0, 121], [240, 1]])
    def test_default_grid_coords_rejects_bad_shape(
            self,
            shape: list,
    ) -> None:
        r'''default_grid_coords rejects malformed grid shapes.'''
        with pytest.raises(ValueError, match="raw_grid_shape"):
            token_coords.default_grid_coords(shape)

    def test_read_grid_coords_raises_on_missing_coordinate(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''read_grid_coords raises KeyError without latitude.'''
        path = _create_grid_store(
            tmp_path / "grid.zarr",
            np.linspace(-90.0, 90.0, 5),
            np.arange(8) * 45.0,
            latitude_name="lat",
        )

        with pytest.raises(KeyError, match="latitude"):
            token_coords.read_grid_coords(path)

    def test_resolve_grid_coords_raises_on_shape_mismatch(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''resolve_grid_coords rejects a store of another size.'''
        path = _create_grid_store(
            tmp_path / "grid.zarr",
            np.linspace(-90.0, 90.0, 5),
            np.arange(8) * 45.0,
        )

        with pytest.raises(ValueError, match="expected"):
            token_coords.resolve_grid_coords(
                [8, 7], coord_source_path=path,
            )

    def test_drop_pole_latitude_raises_on_wrong_pole(self) -> None:
        r'''drop_pole_latitude rejects a row that is not the pole.'''
        with pytest.raises(ValueError, match="latitude order"):
            token_coords.drop_pole_latitude([90.0, 0.0, -90.0])

    def test_drop_pole_latitude_raises_on_2d_input(self) -> None:
        r'''drop_pole_latitude requires 1D latitudes.'''
        with pytest.raises(ValueError, match="1D latitudes"):
            token_coords.drop_pole_latitude([[-90.0, 0.0]])

    def test_build_token_coords_raises_on_zero_pool(self) -> None:
        r'''build_token_coords needs at least one pooling round.'''
        lat_deg, lon_deg = _small_grid()

        with pytest.raises(ValueError, match="n_pool"):
            token_coords.build_token_coords(lat_deg, lon_deg, 0)

    def test_build_token_coords_raises_on_indivisible_grid(
            self,
    ) -> None:
        r'''build_token_coords rejects grids not divisible by 2**n.'''
        lat_deg = np.linspace(-87.0, 90.0, 6)
        lon_deg = np.arange(16) * 22.5

        with pytest.raises(ValueError, match="not divisible"):
            token_coords.build_token_coords(lat_deg, lon_deg, 2)

    def test_build_token_mesh_features_raises_on_negative_l(
            self,
    ) -> None:
        r'''build_token_mesh_features rejects a negative max_l.'''
        lat_deg, lon_deg = _small_grid()

        with pytest.raises(ValueError, match="max_l"):
            token_coords.build_token_mesh_features(
                lat_deg, lon_deg, 1, -1,
            )


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestTokenCoordsEdgeCases:
    r'''Boundary condition tests for the coordinate helpers.'''

    def test_drop_pole_latitude_keeps_two_row_grid(self) -> None:
        r'''A two-row grid keeps its single non-pole row.'''
        lat = token_coords.drop_pole_latitude([-90.0, 90.0])

        np.testing.assert_allclose(lat, [90.0])

    def test_build_token_mesh_features_degree_zero(self) -> None:
        r'''max_l=0 yields a single constant feature.'''
        lat_deg, lon_deg = _small_grid()

        mesh = token_coords.build_token_mesh_features(
            lat_deg, lon_deg, n_pool=1, max_l=0,
        )

        assert mesh.shape == (32, 1)
