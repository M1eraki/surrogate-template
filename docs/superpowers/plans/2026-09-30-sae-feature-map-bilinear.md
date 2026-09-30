# SAE Feature-Map Bilinear Upsampling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in bilinear display mode that converts SAE maps from `(32, 16)` token cells to the model's `(64, 32)` longitude-latitude grid while preserving the existing nearest-replication default.

**Architecture:** Extend the existing `_to_model_grid` helper with a backward-compatible `method="nearest"` argument and implement bilinear interpolation as two separable NumPy linear interpolation passes. Destination coordinates follow half-pixel resizing, longitude indices wrap periodically, and latitude indices clamp at the poles. A new `UPSAMPLE_METHOD` environment variable selects the method only when `UPSAMPLE=1`.

**Tech Stack:** Python, NumPy, Matplotlib, pytest

---

## File structure

- Modify `evaluation/sae/plot_sae_feature_maps.py`: parse the new display option, implement interpolation, use it in `main`, and document the command interface.
- Modify `tests/test_sae_feature_map_axes.py`: add focused unit tests for nearest compatibility, bilinear shape and values, periodic longitude, constant preservation, and invalid method handling.

### Task 1: Specify grid-conversion behavior with failing tests

**Files:**
- Modify: `tests/test_sae_feature_map_axes.py`
- Test: `tests/test_sae_feature_map_axes.py`

- [ ] **Step 1: Add tests for the requested behavior**

Append tests equivalent to:

```python
def test_to_model_grid_nearest_retains_patch_replication():
    maps = np.arange(2 * 32 * 16, dtype=np.float64).reshape(2, 32, 16)
    expected = np.repeat(np.repeat(maps, 2, axis=1), 2, axis=2)
    actual = feature_maps._to_model_grid(maps, method="nearest")
    np.testing.assert_array_equal(actual, expected)


def test_to_model_grid_bilinear_has_model_shape_and_preserves_constant():
    maps = np.full((3, 32, 16), 7.5, dtype=np.float64)
    actual = feature_maps._to_model_grid(maps, method="bilinear")
    assert actual.shape == (3, 64, 32)
    np.testing.assert_allclose(actual, 7.5)


def test_to_model_grid_bilinear_wraps_longitude_and_clamps_latitude():
    maps = np.zeros((1, 32, 16), dtype=np.float64)
    maps[:, -1, :] = 4.0
    actual = feature_maps._to_model_grid(maps, method="bilinear")
    # First output longitude is source index -0.25: 25% of the last
    # longitude plus 75% of the first longitude.
    np.testing.assert_allclose(actual[0, 0, :], 1.0)

    latitude_edge = np.zeros((1, 32, 16), dtype=np.float64)
    latitude_edge[:, :, 0] = 8.0
    edge_actual = feature_maps._to_model_grid(
        latitude_edge, method="bilinear"
    )
    # The first output latitude is source index -0.25 and therefore clamps
    # to the first source latitude rather than extrapolating beyond it.
    np.testing.assert_allclose(edge_actual[0, :, 0], 8.0)


def test_to_model_grid_rejects_unknown_method():
    maps = np.zeros((1, 32, 16), dtype=np.float64)
    with pytest.raises(ValueError, match="UPSAMPLE_METHOD"):
        feature_maps._to_model_grid(maps, method="cubic")
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```bash
pytest -q tests/test_sae_feature_map_axes.py
```

Expected: the new tests fail because `_to_model_grid` does not accept a
`method` argument.

- [ ] **Step 3: Commit the failing specification tests**

```bash
git add tests/test_sae_feature_map_axes.py
git commit -m "test: specify SAE map bilinear upsampling"
```

### Task 2: Implement periodic bilinear upsampling

**Files:**
- Modify: `evaluation/sae/plot_sae_feature_maps.py:1-170`
- Modify: `evaluation/sae/plot_sae_feature_maps.py:300-335`
- Modify: `evaluation/sae/plot_sae_feature_maps.py:580-590`
- Test: `tests/test_sae_feature_map_axes.py`

- [ ] **Step 1: Add the environment setting without changing defaults**

Define next to `UPSAMPLE`:

```python
# How the patch grid is restored to the model grid when UPSAMPLE=1.
# "nearest" keeps the historical 2 x 2 replication; "bilinear" performs
# periodic-longitude, edge-clamped-latitude interpolation.
UPSAMPLE_METHOD = os.environ.get("UPSAMPLE_METHOD", "nearest").strip().lower()
```

- [ ] **Step 2: Implement the minimum grid conversion needed by the tests**

Replace `_to_model_grid` with a backward-compatible method-aware helper:

```python
def _to_model_grid(
        maps: np.ndarray,
        method: str = "nearest",
) -> np.ndarray:
    method = str(method).strip().lower()
    if method == "nearest":
        return np.repeat(np.repeat(maps, 2, axis=1), 2, axis=2)
    if method != "bilinear":
        raise ValueError(
            f"Unknown UPSAMPLE_METHOD={method!r}. Choose nearest or bilinear."
        )
    if maps.ndim != 3 or maps.shape[1:] != (32, 16):
        raise ValueError(
            "Bilinear upsampling expects maps shaped "
            f"(n_features, 32, 16), got {tuple(maps.shape)}."
        )

    n_lon, n_lat = maps.shape[1:]
    lon_coordinate = (np.arange(2 * n_lon, dtype=np.float64) + 0.5) / 2 - 0.5
    lon_lower = np.floor(lon_coordinate).astype(np.int64)
    lon_fraction = lon_coordinate - lon_lower
    lon_upper = (lon_lower + 1) % n_lon
    lon_lower %= n_lon
    along_lon = (
        maps[:, lon_lower, :] * (1.0 - lon_fraction)[None, :, None]
        + maps[:, lon_upper, :] * lon_fraction[None, :, None]
    )

    lat_coordinate = (np.arange(2 * n_lat, dtype=np.float64) + 0.5) / 2 - 0.5
    lat_coordinate = np.clip(lat_coordinate, 0.0, n_lat - 1.0)
    lat_lower = np.floor(lat_coordinate).astype(np.int64)
    lat_upper = np.minimum(lat_lower + 1, n_lat - 1)
    lat_fraction = lat_coordinate - lat_lower
    return (
        along_lon[:, :, lat_lower] * (1.0 - lat_fraction)[None, None, :]
        + along_lon[:, :, lat_upper] * lat_fraction[None, None, :]
    )
```

- [ ] **Step 3: Pass the selected method from `main`**

Change the upsampling call to:

```python
if UPSAMPLE:
    maps = _to_model_grid(maps, method=UPSAMPLE_METHOD)
    lon_edges, lat_edges = _model_grid_edges(lon_edges, lat_edges)
```

Include the chosen method in the grid status message when upsampling is active.

- [ ] **Step 4: Document the new mode**

Update the module docstring to state that nearest replication remains the
default and add this example:

```bash
UPSAMPLE=1 UPSAMPLE_METHOD=bilinear \
    python -m evaluation.sae.plot_sae_feature_maps
```

- [ ] **Step 5: Run the focused test and verify GREEN**

Run:

```bash
pytest -q tests/test_sae_feature_map_axes.py
```

Expected: all tests pass, with the Cartopy-specific axes test skipped only if
Cartopy is unavailable.

- [ ] **Step 6: Commit the implementation**

```bash
git add evaluation/sae/plot_sae_feature_maps.py tests/test_sae_feature_map_axes.py
git commit -m "feat: add bilinear SAE feature-map upsampling"
```

### Task 3: Verify compatibility and command-line execution

**Files:**
- Verify: `evaluation/sae/plot_sae_feature_maps.py`
- Verify: `tests/test_sae_feature_map_axes.py`

- [ ] **Step 1: Compile the changed Python files**

Run:

```bash
python -m py_compile \
    evaluation/sae/plot_sae_feature_maps.py \
    tests/test_sae_feature_map_axes.py
```

Expected: exit code 0 with no output.

- [ ] **Step 2: Run related SAE organization tests**

Run:

```bash
pytest -q tests/test_sae_feature_map_axes.py tests/test_sae_reorganization.py
```

Expected: all applicable tests pass.

- [ ] **Step 3: Check the final diff**

Run:

```bash
git diff --check HEAD~2..HEAD
git status --short
```

Expected: no whitespace errors and no uncommitted implementation files.
