# SAE Top-20 Spatial Activation Maps Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a reproducible Python workflow that ranks the main layer-7 SAE features by total summed activation and exports one 4-column by 5-row PNG of their time-mean geographic activation maps.

**Architecture:** Read the existing atlas only; derive `S[j]` from `n_snapshots * geo_mean.sum((1, 2))`, recover the model's longitude-major token grid, and render the selected maps with Cartopy. Keep validation, ranking, grid reconstruction, panel preparation, rendering, and Hydra orchestration as separate helpers so scientific definitions and visual behavior can be tested independently.

**Tech Stack:** Python 3.12, NumPy, matplotlib, Cartopy, Hydra/OmegaConf, pytest.

---

## File structure

- Create `configs/sae_spatial_maps.yaml`: main-SAE input, 4-by-5 layout,
  visual settings, output PNG, and overwrite policy.
- Create `scripts/plot_sae_spatial_maps.py`: validation, total-activation
  ranking, token-grid reconstruction, plotting, and Hydra entry point.
- Create `tests/test_sae_spatial_maps.py`: focused unit and integration tests
  for the complete workflow.
- Read, but do not modify, `scripts/feature_atlas.py`: source contract for
  `geo_mean`, token coordinates, and `n_snapshots`.

### Task 1: Define the Hydra configuration contract

**Files:**
- Create: `configs/sae_spatial_maps.yaml`
- Create: `tests/test_sae_spatial_maps.py`

- [ ] **Step 1: Write the failing configuration test**

Create `tests/test_sae_spatial_maps.py` with:

```python
# -*- coding: utf-8 -*-
r'''Tests for SAE top-feature spatial activation maps.'''

from pathlib import Path

from hydra import compose, initialize_config_dir


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_spatial_map_config_targets_main_sae_and_one_png() -> None:
    r'''Defaults describe the approved main-SAE figure contract.'''
    with initialize_config_dir(
            config_dir=str(PROJECT_ROOT / "configs"),
            version_base=None,
    ):
        cfg = compose(config_name="sae_spatial_maps")

    assert cfg.layer_index == 7
    assert cfg.atlas_path.endswith("dict_m4096_k32/atlas/atlas.npz")
    assert cfg.top_n == 20
    assert cfg.panel_columns == 4
    assert cfg.panel_rows == 5
    assert cfg.output_name.endswith(".png")
    assert not hasattr(cfg, "c1")
    assert not hasattr(cfg, "c2")
    assert "area_weight" not in str(cfg).lower()
```

- [ ] **Step 2: Run the test and verify that the missing config fails**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest tests/test_sae_spatial_maps.py::test_spatial_map_config_targets_main_sae_and_one_png -v
```

Expected: FAIL because Hydra cannot find `sae_spatial_maps`.

- [ ] **Step 3: Add the minimal approved configuration**

Create `configs/sae_spatial_maps.yaml`:

```yaml
# Top-20 SAE time-mean spatial activation maps.

defaults:
  - hydra: default
  - _self_

layer_index: 7
cache_dir: data/sae/layer${layer_index}
dict_dir: ${cache_dir}/dict_m4096_k32
atlas_dir: ${dict_dir}/atlas

atlas_path: ${atlas_dir}/atlas.npz
out_dir: ${atlas_dir}
output_name: figure_top20_mean_activation_maps.png

top_n: 20
panel_columns: 4
panel_rows: 5
colormap: viridis
zero_color: "#ffffff"
central_longitude: 180.0
coastline_resolution: 110m
coastline_linewidth: 0.35
gridline_linewidth: 0.20

figure_width_mm: 183.0
figure_height_mm: 230.0
figure_dpi: 600
overwrite: false
logging_level: INFO
exp_name: "sae_spatial_maps_l${layer_index}"

hydra:
  run:
    dir: data/sae/runs/${exp_name}
```

- [ ] **Step 4: Run the configuration test**

Run the command from Step 2.

Expected: PASS.

- [ ] **Step 5: Commit the configuration contract**

```bash
git add configs/sae_spatial_maps.yaml tests/test_sae_spatial_maps.py
git commit -m "test: define SAE spatial map configuration"
```

### Task 2: Validate atlas arrays and rank by total summed activation

**Files:**
- Create: `scripts/plot_sae_spatial_maps.py`
- Modify: `tests/test_sae_spatial_maps.py`

- [ ] **Step 1: Add failing score, ordering, and validation tests**

Append:

```python
import numpy as np
import pytest


def test_total_scores_equal_explicit_time_token_sum() -> None:
    r'''Atlas means recover total activation after multiplying by time.'''
    from scripts.plot_sae_spatial_maps import _total_activation_scores

    activations = np.array(
        [
            [[[1.0, 4.0], [2.0, 0.0]],
             [[3.0, 2.0], [4.0, 2.0]]],
            [[[5.0, 0.0], [6.0, 1.0]],
             [[7.0, 3.0], [8.0, 4.0]]],
        ]
    )  # (time, longitude, latitude, feature)
    geo_mean = activations.mean(axis=0).transpose(2, 0, 1)

    actual = _total_activation_scores(geo_mean, n_snapshots=2)
    expected = activations.sum(axis=(0, 1, 2))

    np.testing.assert_allclose(actual, expected)


def test_ranking_uses_total_sum_not_cosine_area_weight() -> None:
    r'''Large polar totals win even when cosine weighting would not.'''
    from scripts.plot_sae_spatial_maps import (
        _top_feature_indices,
        _total_activation_scores,
    )

    geo_mean = np.array(
        [
            [[100.0, 0.0, 100.0]],
            [[0.0, 150.0, 0.0]],
        ]
    )
    latitudes = np.array([-80.0, 0.0, 80.0])
    weighted = np.einsum(
        "fxy,y->f", geo_mean, np.cos(np.deg2rad(latitudes))
    )
    scores = _total_activation_scores(geo_mean, n_snapshots=1)

    assert int(np.argmax(weighted)) == 1
    np.testing.assert_array_equal(
        _top_feature_indices(scores, top_n=1), [0]
    )


def test_top_indices_match_requested_descending_argsort() -> None:
    r'''Selection follows argsort(scores)[-top_n:][::-1].'''
    from scripts.plot_sae_spatial_maps import _top_feature_indices

    scores = np.array([2.0, 9.0, 4.0, 7.0])

    np.testing.assert_array_equal(
        _top_feature_indices(scores, top_n=3),
        np.argsort(scores)[-3:][::-1],
    )


@pytest.mark.parametrize(
    "geo_mean,n_snapshots,message",
    [
        (np.ones((2, 3)), 4, "three-dimensional"),
        (np.array([[[np.nan]]]), 4, "finite"),
        (np.array([[[-1.0]]]), 4, "non-negative"),
        (np.ones((2, 1, 1)), 0, "positive integer"),
    ],
)
def test_score_inputs_reject_invalid_values(
        geo_mean: np.ndarray,
        n_snapshots: int,
        message: str,
) -> None:
    r'''Invalid atlas maps never enter feature ranking.'''
    from scripts.plot_sae_spatial_maps import _total_activation_scores

    with pytest.raises(ValueError, match=message):
        _total_activation_scores(geo_mean, n_snapshots)
```

- [ ] **Step 2: Run the new tests and verify import failure**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest tests/test_sae_spatial_maps.py -k "total or ranking or top_indices or score_inputs" -v
```

Expected: FAIL because `scripts.plot_sae_spatial_maps` does not exist.

- [ ] **Step 3: Implement score validation and exact ranking semantics**

Create `scripts/plot_sae_spatial_maps.py` with:

```python
#!/bin/env python
# -*- coding: utf-8 -*-
r'''Plot time-mean maps of SAE features with largest total activation.'''

import logging
from pathlib import Path
from typing import Sequence

import hydra
import numpy as np
from omegaconf import DictConfig


main_logger = logging.getLogger(__name__)


def _total_activation_scores(
        geo_mean: np.ndarray,
        n_snapshots: int,
) -> np.ndarray:
    r'''Return S[j] = n_snapshots * sum_p geo_mean[j, p].'''
    values = np.asarray(geo_mean)
    if values.ndim != 3:
        raise ValueError("geo_mean must be three-dimensional.")
    if not np.all(np.isfinite(values)):
        raise ValueError("geo_mean values must be finite.")
    if np.any(values < 0.0):
        raise ValueError("geo_mean values must be non-negative.")
    if not isinstance(n_snapshots, (int, np.integer)) or n_snapshots <= 0:
        raise ValueError("n_snapshots must be a positive integer.")
    return (
        values.astype(np.float64).sum(axis=(1, 2))
        * float(n_snapshots)
    )


def _top_feature_indices(
        scores: np.ndarray,
        top_n: int,
) -> np.ndarray:
    r'''Select feature IDs with the requested descending argsort.'''
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not np.all(np.isfinite(scores)):
        raise ValueError("Feature scores must be a finite vector.")
    if not isinstance(top_n, (int, np.integer)) or top_n <= 0:
        raise ValueError("top_n must be a positive integer.")
    if top_n > scores.size:
        raise ValueError("top_n exceeds the number of features.")
    return np.argsort(scores)[-top_n:][::-1]
```

- [ ] **Step 4: Run the focused tests**

Run the command from Step 2.

Expected: all selected tests PASS.

- [ ] **Step 5: Commit ranking behavior**

```bash
git add scripts/plot_sae_spatial_maps.py tests/test_sae_spatial_maps.py
git commit -m "feat: rank SAE features by total activation"
```

### Task 3: Recover the token grid and prepare independently scaled panels

**Files:**
- Modify: `scripts/plot_sae_spatial_maps.py`
- Modify: `tests/test_sae_spatial_maps.py`

- [ ] **Step 1: Add failing grid and normalization tests**

Append:

```python
def test_token_coordinates_restore_longitude_major_grid() -> None:
    r'''Latitude varies fastest in the flattened token sequence.'''
    from scripts.plot_sae_spatial_maps import (
        _grid_coordinates,
        _panel_field,
    )

    token_lon = np.array([0.0, 0.0, 90.0, 90.0])
    token_lat = np.array([-45.0, 45.0, -45.0, 45.0])
    lon, lat = _grid_coordinates(token_lon, token_lat, (2, 2))
    field = _panel_field(np.array([[1.0, 2.0], [3.0, 4.0]]))

    np.testing.assert_allclose(lon, [0.0, 90.0])
    np.testing.assert_allclose(lat, [-45.0, 45.0])
    np.testing.assert_allclose(field, [[1.0, 3.0], [2.0, 4.0]])


def test_panel_style_masks_zero_and_uses_own_linear_maximum() -> None:
    r'''Each feature has a zero-to-own-maximum linear color range.'''
    from scripts.plot_sae_spatial_maps import _panel_style

    field_a = np.array([[0.0, 2.0], [1.0, 4.0]])
    field_b = np.array([[0.0, 20.0], [10.0, 40.0]])
    masked_a, norm_a, cmap_a = _panel_style(
        field_a, "viridis", "#ffffff"
    )
    masked_b, norm_b, _ = _panel_style(
        field_b, "viridis", "#ffffff"
    )

    assert masked_a.mask[0, 0]
    assert masked_b.mask[0, 0]
    assert norm_a.vmin == 0.0
    assert norm_a.vmax == 4.0
    assert norm_b.vmin == 0.0
    assert norm_b.vmax == 40.0
    assert cmap_a.get_bad()[:3] == pytest.approx((1.0, 1.0, 1.0))


@pytest.mark.parametrize(
    "token_lon,token_lat,message",
    [
        ([0.0, 90.0, 0.0, 90.0], [-45.0, -45.0, 45.0, 45.0],
         "longitude-major"),
        ([0.0, 0.0, 90.0], [-45.0, 45.0, -45.0], "token count"),
        ([0.0, np.nan, 90.0, 90.0], [-45.0, 45.0, -45.0, 45.0],
         "finite"),
    ],
)
def test_grid_coordinates_reject_bad_metadata(
        token_lon: Sequence[float],
        token_lat: Sequence[float],
        message: str,
) -> None:
    r'''Coordinates must match atlas token ordering exactly.'''
    from scripts.plot_sae_spatial_maps import _grid_coordinates

    with pytest.raises(ValueError, match=message):
        _grid_coordinates(
            np.asarray(token_lon), np.asarray(token_lat), (2, 2)
        )
```

Also add `from typing import Sequence` to the test imports.

- [ ] **Step 2: Run the tests and verify the helpers are missing**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest tests/test_sae_spatial_maps.py -k "token_coordinates or panel_style or grid_coordinates" -v
```

Expected: FAIL with import errors for the new helpers.

- [ ] **Step 3: Implement grid reconstruction and panel styling**

Add matplotlib imports and helpers to `scripts/plot_sae_spatial_maps.py`:

```python
import matplotlib as mpl


def _grid_coordinates(
        token_lon: np.ndarray,
        token_lat: np.ndarray,
        grid_shape: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    r'''Validate and return one-dimensional longitude and latitude axes.'''
    if len(grid_shape) != 2:
        raise ValueError("Atlas grid_shape must contain two axes.")
    n_lon, n_lat = map(int, grid_shape)
    lon = np.asarray(token_lon, dtype=np.float64)
    lat = np.asarray(token_lat, dtype=np.float64)
    if lon.shape != (n_lon * n_lat,) or lat.shape != (n_lon * n_lat,):
        raise ValueError("Coordinate token count does not match atlas grid.")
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
    if np.unique(lon_axis).size != n_lon or np.unique(lat_axis).size != n_lat:
        raise ValueError("Coordinate axis counts do not match atlas grid.")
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
) -> tuple[np.ma.MaskedArray, mpl.colors.Normalize, mpl.colors.Colormap]:
    r'''Mask exact zeros and create a feature-local linear normalization.'''
    values = np.asarray(field, dtype=np.float64)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("Panel values must be a finite matrix.")
    if np.any(values < 0.0):
        raise ValueError("Panel values must be non-negative.")
    maximum = float(values.max())
    if maximum <= 0.0:
        raise ValueError("A selected panel must have a positive maximum.")
    masked = np.ma.masked_equal(values, 0.0)
    cmap = mpl.colormaps[colormap].copy()
    cmap.set_bad(zero_color)
    return masked, mpl.colors.Normalize(0.0, maximum), cmap
```

- [ ] **Step 4: Run the grid and panel tests**

Run the command from Step 2.

Expected: PASS.

- [ ] **Step 5: Commit map preparation**

```bash
git add scripts/plot_sae_spatial_maps.py tests/test_sae_spatial_maps.py
git commit -m "feat: restore SAE token maps for plotting"
```

### Task 4: Render the 4-by-5 map grid without colorbars

**Files:**
- Modify: `scripts/plot_sae_spatial_maps.py`
- Modify: `tests/test_sae_spatial_maps.py`

- [ ] **Step 1: Add a failing rendering-structure test**

Append:

```python
def test_render_has_twenty_map_axes_and_no_colorbar(monkeypatch) -> None:
    r'''The figure is exactly a 4-column by 5-row map grid.'''
    import matplotlib.pyplot as plt
    from cartopy.mpl.geoaxes import GeoAxes
    from scripts.plot_sae_spatial_maps import _render_feature_maps

    monkeypatch.setattr(
        GeoAxes,
        "coastlines",
        lambda self, *args, **kwargs: self,
    )
    n_features, n_lon, n_lat = 20, 2, 2
    geo_mean = np.arange(
        1,
        n_features * n_lon * n_lat + 1,
        dtype=float,
    ).reshape(n_features, n_lon, n_lat)
    figure = _render_feature_maps(
        geo_mean=geo_mean,
        feature_ids=np.arange(n_features),
        scores=np.arange(n_features, dtype=float) + 1.0,
        longitude=np.array([0.0, 180.0]),
        latitude=np.array([-45.0, 45.0]),
        panel_rows=5,
        panel_columns=4,
        colormap="viridis",
        zero_color="#ffffff",
        central_longitude=180.0,
        coastline_resolution="110m",
        coastline_linewidth=0.35,
        gridline_linewidth=0.20,
        figure_width_mm=183.0,
        figure_height_mm=230.0,
    )

    assert len(figure.axes) == 20
    assert [axis.get_title() for axis in figure.axes][0].startswith(
        "#01  F0  S="
    )
    plt.close(figure)
```

- [ ] **Step 2: Run the test and verify the renderer is missing**

```bash
MPLCONFIGDIR=/tmp/mpl-sae-spatial \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest tests/test_sae_spatial_maps.py::test_render_has_twenty_map_axes_and_no_colorbar -v
```

Expected: FAIL because `_render_feature_maps` does not exist.

- [ ] **Step 3: Implement the Python-only Cartopy renderer**

Add imports and the helper:

```python
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point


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
    r'''Render independently normalized maps with no colorbar axes.'''
    feature_ids = np.asarray(feature_ids, dtype=np.int64)
    if panel_rows * panel_columns != feature_ids.size:
        raise ValueError("Panel rows times columns must equal top_n.")
    if np.asarray(scores).shape != (geo_mean.shape[0],):
        raise ValueError("Score count must match atlas feature count.")

    projection = ccrs.PlateCarree(
        central_longitude=float(central_longitude)
    )
    figure, axes = plt.subplots(
        panel_rows,
        panel_columns,
        figsize=(figure_width_mm / 25.4, figure_height_mm / 25.4),
        subplot_kw={"projection": projection},
        squeeze=False,
    )
    for rank, (axis, feature_id) in enumerate(
            zip(axes.ravel(), feature_ids), start=1,
    ):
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
            f"#{rank:02d}  F{feature_id}  S={scores[feature_id]:.3e}",
            fontsize=6.5,
            pad=2.0,
        )
    figure.subplots_adjust(
        left=0.015, right=0.985, bottom=0.015, top=0.985,
        wspace=0.035, hspace=0.11,
    )
    return figure
```

Do not call `figure.colorbar` or add any legend axes.

- [ ] **Step 4: Run the renderer test**

Run the command from Step 2.

Expected: PASS with exactly 20 axes.

- [ ] **Step 5: Commit the renderer**

```bash
git add scripts/plot_sae_spatial_maps.py tests/test_sae_spatial_maps.py
git commit -m "feat: render SAE top-feature map grid"
```

### Task 5: Add atlas loading, output protection, and the Hydra entry point

**Files:**
- Modify: `scripts/plot_sae_spatial_maps.py`
- Modify: `tests/test_sae_spatial_maps.py`

- [ ] **Step 1: Add failing end-to-end and overwrite tests**

Append:

```python
def _write_tiny_atlas(path: Path, n_features: int = 20) -> None:
    r'''Write a valid 2-by-2 atlas for integration tests.'''
    geo_mean = np.arange(
        1,
        n_features * 4 + 1,
        dtype=np.float32,
    ).reshape(n_features, 2, 2)
    np.savez(
        path,
        geo_mean=geo_mean,
        token_lon=np.array([0.0, 0.0, 180.0, 180.0]),
        token_lat=np.array([-45.0, 45.0, -45.0, 45.0]),
        n_snapshots=np.int64(3),
    )


def test_spatial_maps_task_writes_only_png(
        tmp_path: Path,
        monkeypatch,
) -> None:
    r'''A valid atlas produces the single configured PNG.'''
    from cartopy.mpl.geoaxes import GeoAxes
    from omegaconf import OmegaConf
    from scripts.plot_sae_spatial_maps import spatial_maps_task

    monkeypatch.setattr(
        GeoAxes,
        "coastlines",
        lambda self, *args, **kwargs: self,
    )
    atlas_path = tmp_path / "atlas.npz"
    _write_tiny_atlas(atlas_path)
    cfg = OmegaConf.create(
        {
            "atlas_path": str(atlas_path),
            "out_dir": str(tmp_path / "output"),
            "output_name": "maps.png",
            "top_n": 20,
            "panel_rows": 5,
            "panel_columns": 4,
            "colormap": "viridis",
            "zero_color": "#ffffff",
            "central_longitude": 180.0,
            "coastline_resolution": "110m",
            "coastline_linewidth": 0.35,
            "gridline_linewidth": 0.20,
            "figure_width_mm": 80.0,
            "figure_height_mm": 100.0,
            "figure_dpi": 30,
            "overwrite": False,
            "logging_level": "INFO",
        }
    )

    output = spatial_maps_task(cfg)

    assert output == tmp_path / "output" / "maps.png"
    assert output.is_file()
    assert sorted(path.suffix for path in output.parent.iterdir()) == [
        ".png"
    ]


def test_existing_png_requires_explicit_overwrite(tmp_path: Path) -> None:
    r'''A completed figure cannot be replaced accidentally.'''
    from scripts.plot_sae_spatial_maps import _output_path

    output = tmp_path / "maps.png"
    output.touch()

    with pytest.raises(FileExistsError, match="overwrite=true"):
        _output_path(tmp_path, "maps.png", overwrite=False)


def test_output_rejects_non_png_extension(tmp_path: Path) -> None:
    r'''The workflow cannot emit an unapproved figure format.'''
    from scripts.plot_sae_spatial_maps import _output_path

    with pytest.raises(ValueError, match="PNG"):
        _output_path(tmp_path, "maps.pdf", overwrite=False)
```

- [ ] **Step 2: Run integration tests and verify missing orchestration**

```bash
MPLCONFIGDIR=/tmp/mpl-sae-spatial \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest tests/test_sae_spatial_maps.py -k "task_writes or existing_png or non_png" -v
```

Expected: FAIL because `spatial_maps_task` and `_output_path` do not exist.

- [ ] **Step 3: Implement protected output and Hydra orchestration**

Add:

```python
def _output_path(
        out_dir: Path,
        output_name: str,
        overwrite: bool,
) -> Path:
    r'''Validate the sole PNG output and refuse accidental replacement.'''
    output = Path(out_dir) / output_name
    if output.suffix.lower() != ".png":
        raise ValueError("The spatial-map output must be PNG.")
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"{output} exists; set overwrite=true to replace it."
        )
    return output


def spatial_maps_task(cfg: DictConfig) -> Path:
    r'''Load the atlas, rank features, and write one PNG map grid.'''
    logging.basicConfig(
        level=getattr(logging, str(cfg.logging_level).upper()),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    atlas_path = Path(cfg.atlas_path)
    if not atlas_path.is_file():
        raise FileNotFoundError(f"Atlas not found: {atlas_path}")
    output = _output_path(
        Path(cfg.out_dir), str(cfg.output_name), bool(cfg.overwrite)
    )
    with np.load(atlas_path) as atlas:
        required = {"geo_mean", "token_lon", "token_lat", "n_snapshots"}
        missing = required.difference(atlas.files)
        if missing:
            raise ValueError(f"Atlas is missing keys: {sorted(missing)}")
        geo_mean = np.asarray(atlas["geo_mean"])
        token_lon = np.asarray(atlas["token_lon"])
        token_lat = np.asarray(atlas["token_lat"])
        n_snapshots = int(np.asarray(atlas["n_snapshots"]).item())

    scores = _total_activation_scores(geo_mean, n_snapshots)
    feature_ids = _top_feature_indices(scores, int(cfg.top_n))
    longitude, latitude = _grid_coordinates(
        token_lon, token_lat, geo_mean.shape[1:]
    )
    if int(cfg.panel_rows) * int(cfg.panel_columns) != int(cfg.top_n):
        raise ValueError("Panel rows times columns must equal top_n.")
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
```

- [ ] **Step 4: Run all focused tests**

```bash
MPLCONFIGDIR=/tmp/mpl-sae-spatial \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest tests/test_sae_spatial_maps.py -v
```

Expected: all spatial-map tests PASS.

- [ ] **Step 5: Commit the executable workflow**

```bash
git add scripts/plot_sae_spatial_maps.py tests/test_sae_spatial_maps.py
git commit -m "feat: export SAE top20 spatial activation maps"
```

### Task 6: Run regression checks and generate the real PNG

**Files:**
- Verify: `configs/sae_spatial_maps.yaml`
- Verify: `scripts/plot_sae_spatial_maps.py`
- Verify: `tests/test_sae_spatial_maps.py`
- Generate: `data/sae/layer7/dict_m4096_k32/atlas/figure_top20_mean_activation_maps.png`

- [ ] **Step 1: Run SAE-focused regression tests**

```bash
MPLCONFIGDIR=/tmp/mpl-sae-spatial \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest \
  tests/test_feature_atlas.py \
  tests/test_sae_temporal_spectrum.py \
  tests/test_sae_spatial_maps.py -v
```

Expected: all selected tests PASS.

- [ ] **Step 2: Run syntax validation**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m py_compile scripts/plot_sae_spatial_maps.py
```

Expected: exit code 0 and no output.

- [ ] **Step 3: Run the complete repository suite for regression evidence**

```bash
MPLCONFIGDIR=/tmp/mpl-sae-spatial \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q
```

Expected: no failures attributable to the new spatial-map files. Compare any
failures with the established pre-change baseline of 49 unrelated failures;
do not claim a clean full suite if those baseline failures remain.

- [ ] **Step 4: Generate the real figure**

```bash
MPLCONFIGDIR=/tmp/mpl-sae-spatial \
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  scripts/plot_sae_spatial_maps.py
```

Expected: one PNG at
`data/sae/layer7/dict_m4096_k32/atlas/figure_top20_mean_activation_maps.png`.

- [ ] **Step 5: Verify the real ranking and output contract**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -c \
"import numpy as np; a=np.load('data/sae/layer7/dict_m4096_k32/atlas/atlas.npz'); s=int(a['n_snapshots'])*a['geo_mean'].astype(np.float64).sum((1,2)); print(np.argsort(s)[-20:][::-1].tolist())"
```

Expected:

```text
[22, 1300, 2083, 1260, 1591, 350, 3139, 2534, 1891, 1642,
 3664, 1967, 505, 2891, 2992, 1788, 1865, 2120, 1288, 3342]
```

Then confirm that the atlas output directory contains the new PNG and no new
PDF, SVG, or TIFF created by this workflow.

- [ ] **Step 6: Perform visual QA using the generated PNG**

Inspect the PNG at original resolution and confirm:

- panels are ordered from rank 1 through 20;
- every title contains rank, feature ID, and `S`;
- each map has coastlines and a closed longitude seam;
- exact-zero regions are white;
- all panels use the native coarse token grid without smoothing;
- no shared or per-panel colorbar is present; and
- titles and coastlines remain legible at the intended page size.

If visual QA exposes a defect, first add a focused failing test, implement the
smallest correction, rerun Tasks 6.1 through 6.3, and commit the fix with a
specific message such as:

```bash
git add scripts/plot_sae_spatial_maps.py tests/test_sae_spatial_maps.py
git commit -m "fix: correct SAE spatial map longitude seam"
```

Do not commit the generated data-directory PNG unless repository policy has
explicitly opted that output into version control.
