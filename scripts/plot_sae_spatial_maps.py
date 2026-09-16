#!/bin/env python
# -*- coding: utf-8 -*-
#
# @author: Anonymous, anonymous@example.com
#
#    Copyright (C) 2026  Anonymous

r'''Plot time-mean maps of SAE features with largest total activation.'''

# System modules
import logging
from pathlib import Path
from typing import Sequence

# External modules
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point
import hydra
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig

# Internal modules


main_logger = logging.getLogger(__name__)


def _total_activation_scores(
        geo_mean: np.ndarray,
        n_snapshots: int,
) -> np.ndarray:
    r'''Return total activation from the atlas time-mean maps.

    Parameters
    ----------
    geo_mean : np.ndarray
        Time-mean activation shaped ``(feature, longitude, latitude)``.
    n_snapshots : int
        Number of time samples accumulated in ``geo_mean``.

    Returns
    -------
    np.ndarray
        Total activation per feature in float64.

    Raises
    ------
    ValueError
        If maps or the snapshot count violate the atlas contract.
    '''
    values = np.asarray(geo_mean)
    if values.ndim != 3:
        raise ValueError("geo_mean must be three-dimensional.")
    if not np.all(np.isfinite(values)):
        raise ValueError("geo_mean values must be finite.")
    if np.any(values < 0.0):
        raise ValueError("geo_mean values must be non-negative.")
    if (
            not isinstance(n_snapshots, (int, np.integer))
            or n_snapshots <= 0
    ):
        raise ValueError("n_snapshots must be a positive integer.")
    return (
        values.astype(np.float64).sum(axis=(1, 2))
        * float(n_snapshots)
    )


def _top_feature_indices(
        scores: np.ndarray,
        top_n: int,
) -> np.ndarray:
    r'''Select feature IDs with the requested descending argsort.

    Parameters
    ----------
    scores : np.ndarray
        One total-activation score per feature.
    top_n : int
        Number of feature IDs to select.

    Returns
    -------
    np.ndarray
        Feature IDs ordered from largest to smallest score.

    Raises
    ------
    ValueError
        If scores or ``top_n`` are invalid.
    '''
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not np.all(np.isfinite(scores)):
        raise ValueError("Feature scores must be a finite vector.")
    if not isinstance(top_n, (int, np.integer)) or top_n <= 0:
        raise ValueError("top_n must be a positive integer.")
    if top_n > scores.size:
        raise ValueError("top_n exceeds the number of features.")
    return np.argsort(scores)[-top_n:][::-1]


def _grid_coordinates(
        token_lon: np.ndarray,
        token_lat: np.ndarray,
        grid_shape: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    r'''Validate and return longitude and latitude coordinate axes.

    The model flattens tokens with longitude as the outer index and
    latitude as the fastest-varying inner index.

    Parameters
    ----------
    token_lon, token_lat : np.ndarray
        Flattened token-centre coordinates in degrees.
    grid_shape : Sequence[int]
        Atlas spatial shape ``(n_longitude, n_latitude)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        One-dimensional longitude and latitude axes.

    Raises
    ------
    ValueError
        If coordinates do not match the atlas grid and token ordering.
    '''
    if len(grid_shape) != 2:
        raise ValueError("Atlas grid_shape must contain two axes.")
    n_lon, n_lat = map(int, grid_shape)
    lon = np.asarray(token_lon, dtype=np.float64)
    lat = np.asarray(token_lat, dtype=np.float64)
    if (
            lon.shape != (n_lon * n_lat,)
            or lat.shape != (n_lon * n_lat,)
    ):
        raise ValueError(
            "Coordinate token count does not match atlas grid."
        )
    if not np.all(np.isfinite(lon)) or not np.all(np.isfinite(lat)):
        raise ValueError("Token coordinates must be finite.")
    lon_grid = lon.reshape(n_lon, n_lat)
    lat_grid = lat.reshape(n_lon, n_lat)
    expected_lon = np.repeat(lon_grid[:, :1], n_lat, axis=1)
    expected_lat = np.repeat(lat_grid[:1, :], n_lon, axis=0)
    if not np.allclose(lon_grid, expected_lon) or not np.allclose(
            lat_grid, expected_lat,
    ):
        raise ValueError(
            "Token coordinates must use longitude-major, "
            "latitude-fastest ordering."
        )
    lon_axis = lon_grid[:, 0]
    lat_axis = lat_grid[0, :]
    if (
            np.unique(lon_axis).size != n_lon
            or np.unique(lat_axis).size != n_lat
    ):
        raise ValueError(
            "Coordinate axis counts do not match atlas grid."
        )
    return lon_axis, lat_axis


def _panel_field(feature_map: np.ndarray) -> np.ndarray:
    r'''Transpose one longitude-by-latitude map for plotting.'''
    values = np.asarray(feature_map, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("A feature map must be two-dimensional.")
    return values.T


def _panel_style(
        field: np.ndarray,
        colormap: str,
        zero_color: str,
) -> tuple[
    np.ma.MaskedArray,
    mpl.colors.Normalize,
    mpl.colors.Colormap,
]:
    r'''Mask exact zeros and create a feature-local linear scale.'''
    values = np.asarray(field, dtype=np.float64)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("Panel values must be a finite matrix.")
    if np.any(values < 0.0):
        raise ValueError("Panel values must be non-negative.")
    maximum = float(values.max())
    if maximum <= 0.0:
        raise ValueError(
            "A selected panel must have a positive maximum."
        )
    masked = np.ma.masked_equal(values, 0.0)
    cmap = mpl.colormaps[colormap].copy()
    # Cartopy's wrapped pcolormesh requires masked cells to be fully
    # transparent.  The axes background supplies their visible color.
    cmap.set_bad(zero_color, alpha=0.0)
    return masked, mpl.colors.Normalize(0.0, maximum), cmap


def _render_feature_maps(
        geo_mean: np.ndarray,
        feature_ids: np.ndarray,
        scores: np.ndarray,
        longitude: np.ndarray,
        latitude: np.ndarray,
        panel_rows: int,
        panel_columns: int,
        colormap: str,
        zero_color: str,
        central_longitude: float,
        coastline_resolution: str,
        coastline_linewidth: float,
        gridline_linewidth: float,
        figure_width_mm: float,
        figure_height_mm: float,
) -> plt.Figure:
    r'''Render independently normalized maps without colorbars.

    Parameters
    ----------
    geo_mean : np.ndarray
        Time-mean atlas maps shaped ``(feature, longitude, latitude)``.
    feature_ids : np.ndarray
        Selected features in display order.
    scores : np.ndarray
        Total summed activation for every atlas feature.
    longitude, latitude : np.ndarray
        One-dimensional token-centre coordinates.
    panel_rows, panel_columns : int
        Small-multiple layout.
    colormap, zero_color : str
        Sequential map palette and exact-zero color.
    central_longitude : float
        Central longitude for the Plate Carree display projection.
    coastline_resolution : str
        Cartopy Natural Earth coastline resolution.
    coastline_linewidth, gridline_linewidth : float
        Geographic overlay widths in points.
    figure_width_mm, figure_height_mm : float
        Final canvas dimensions in millimetres.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing only the requested geographic panel axes.

    Raises
    ------
    ValueError
        If layout or score dimensions are inconsistent.
    '''
    feature_ids = np.asarray(feature_ids, dtype=np.int64)
    if panel_rows * panel_columns != feature_ids.size:
        raise ValueError(
            "Panel rows times columns must equal top_n."
        )
    if np.asarray(scores).shape != (geo_mean.shape[0],):
        raise ValueError(
            "Score count must match atlas feature count."
        )

    projection = ccrs.PlateCarree(
        central_longitude=float(central_longitude)
    )
    figure, axes = plt.subplots(
        panel_rows,
        panel_columns,
        figsize=(
            figure_width_mm / 25.4,
            figure_height_mm / 25.4,
        ),
        subplot_kw={"projection": projection},
        squeeze=False,
    )
    for rank, (axis, feature_id) in enumerate(
            zip(axes.ravel(), feature_ids), start=1,
    ):
        axis.set_facecolor(zero_color)
        field = _panel_field(geo_mean[feature_id])
        field, norm, cmap = _panel_style(
            field, colormap, zero_color
        )
        cyclic, cyclic_lon = add_cyclic_point(
            field, coord=longitude, axis=1
        )
        axis.pcolormesh(
            cyclic_lon,
            latitude,
            cyclic,
            transform=ccrs.PlateCarree(),
            shading="auto",
            cmap=cmap,
            norm=norm,
            rasterized=True,
        )
        axis.set_global()
        axis.coastlines(
            resolution=coastline_resolution,
            linewidth=coastline_linewidth,
            color="#303030",
        )
        axis.gridlines(
            draw_labels=False,
            linewidth=gridline_linewidth,
            color="#777777",
            alpha=0.45,
            linestyle=":",
        )
        axis.set_title(
            f"#{rank:02d}  F{feature_id}  "
            f"S={scores[feature_id]:.3e}",
            fontsize=6.5,
            pad=2.0,
        )
    figure.subplots_adjust(
        left=0.015,
        right=0.985,
        bottom=0.015,
        top=0.985,
        wspace=0.035,
        hspace=0.11,
    )
    return figure


def _output_path(
        out_dir: Path,
        output_name: str,
        overwrite: bool,
) -> Path:
    r'''Validate the sole PNG output and protect completed figures.'''
    output = Path(out_dir) / output_name
    if output.suffix.lower() != ".png":
        raise ValueError("The spatial-map output must be PNG.")
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"{output} exists; set overwrite=true to replace it."
        )
    return output


def spatial_maps_task(cfg: DictConfig) -> Path:
    r'''Load an atlas, rank its features, and write one PNG map grid.

    Parameters
    ----------
    cfg : omegaconf.DictConfig
        Input paths, selection, layout, styling, and output controls.

    Returns
    -------
    pathlib.Path
        Path to the completed PNG.

    Raises
    ------
    FileNotFoundError
        If the configured atlas is missing.
    ValueError
        If atlas contents or the figure configuration are invalid.
    FileExistsError
        If the PNG exists and overwriting is disabled.
    '''
    logging.basicConfig(
        level=getattr(logging, str(cfg.logging_level).upper()),
        format=(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        ),
    )
    atlas_path = Path(cfg.atlas_path)
    if not atlas_path.is_file():
        raise FileNotFoundError(f"Atlas not found: {atlas_path}")
    output = _output_path(
        Path(cfg.out_dir),
        str(cfg.output_name),
        bool(cfg.overwrite),
    )
    with np.load(atlas_path) as atlas:
        required = {
            "geo_mean",
            "token_lon",
            "token_lat",
            "n_snapshots",
        }
        missing = required.difference(atlas.files)
        if missing:
            raise ValueError(
                f"Atlas is missing keys: {sorted(missing)}"
            )
        geo_mean = np.asarray(atlas["geo_mean"])
        token_lon = np.asarray(atlas["token_lon"])
        token_lat = np.asarray(atlas["token_lat"])
        n_snapshots = int(
            np.asarray(atlas["n_snapshots"]).item()
        )

    scores = _total_activation_scores(geo_mean, n_snapshots)
    feature_ids = _top_feature_indices(scores, int(cfg.top_n))
    longitude, latitude = _grid_coordinates(
        token_lon,
        token_lat,
        geo_mean.shape[1:],
    )
    if (
            int(cfg.panel_rows) * int(cfg.panel_columns)
            != int(cfg.top_n)
    ):
        raise ValueError(
            "Panel rows times columns must equal top_n."
        )
    for feature_id in feature_ids:
        _panel_style(
            _panel_field(geo_mean[feature_id]),
            str(cfg.colormap),
            str(cfg.zero_color),
        )

    figure = _render_feature_maps(
        geo_mean=geo_mean,
        feature_ids=feature_ids,
        scores=scores,
        longitude=longitude,
        latitude=latitude,
        panel_rows=int(cfg.panel_rows),
        panel_columns=int(cfg.panel_columns),
        colormap=str(cfg.colormap),
        zero_color=str(cfg.zero_color),
        central_longitude=float(cfg.central_longitude),
        coastline_resolution=str(cfg.coastline_resolution),
        coastline_linewidth=float(cfg.coastline_linewidth),
        gridline_linewidth=float(cfg.gridline_linewidth),
        figure_width_mm=float(cfg.figure_width_mm),
        figure_height_mm=float(cfg.figure_height_mm),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(
            output,
            dpi=int(cfg.figure_dpi),
            facecolor="white",
        )
    finally:
        plt.close(figure)
    main_logger.info("Wrote %s", output)
    return output


@hydra.main(
    version_base=None,
    config_path="../configs/",
    config_name="sae_spatial_maps",
)
def main_spatial_maps(cfg: DictConfig) -> None:
    r'''Hydra entry point for SAE top-feature spatial maps.'''
    spatial_maps_task(cfg)


if __name__ == "__main__":
    main_spatial_maps()
