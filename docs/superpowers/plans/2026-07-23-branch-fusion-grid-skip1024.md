# Branch-Fusion Grid And Skip-1024 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make branch-fusion networks coordinate-aware, add an optional global additive branch skip, and switch the two active configurations from a 768-wide fusion bottleneck to 1024.

**Architecture:** Read latitude, longitude, and the spatial dimension order from the configured Zarr store, pool the coordinates to the tokenizer grid, and construct spherical-harmonic RoPE features with the existing GeoArches utilities. Preserve the concatenated branch tokens around the fusion stack and add them back when `use_branch_skip` is enabled. Pass the resolved token grid into the PixelShuffle heads instead of using fixed 32-by-16 constants.

**Tech Stack:** Python, PyTorch, xarray/Zarr, Hydra YAML, pytest.

## Global Constraints

- Existing non-branch Transformer and PixelShuffle users retain their current defaults.
- Branch-fusion inputs must match the Zarr variable's named spatial order exactly.
- The tokenizer patch size remains 2 by 2, so both spatial dimensions must be even.
- Current variable/channel ordering remains unchanged.

---

### Task 1: Coordinate-Aware Stage-One Mesh

**Files:**
- Modify: `MyModel/networks/geoarches_spherical_rope.py`
- Test: `tests/test_branch_fusion_transformer.py`

**Interfaces:**
- Produces: a public helper that reads one data variable's latitude/longitude dimensions from Zarr and returns stage-one mesh features, raw tensor spatial shape, and token-grid shape.

- [ ] Write a failing test with a temporary Zarr store whose data variable uses `(longitude, latitude)` and assert the helper resolves `(8, 4)` input and `(4, 2)` token shapes.
- [ ] Run the focused test and verify it fails because the helper is absent.
- [ ] Implement coordinate-name validation, dimension-order validation, even-size validation, one-stage spherical pooling, and harmonic feature generation.
- [ ] Run the focused test and verify it passes.

### Task 2: Dynamic Decoder Grid

**Files:**
- Modify: `MyModel/networks/transformer_conv_pixelshuffle.py`
- Test: `tests/test_branch_fusion_transformer.py`

**Interfaces:**
- Consumes: `token_grid_shape: Sequence[int]`.
- Produces: `ConvPixelShuffleHead(..., token_grid_shape=(32, 16))` with backward-compatible default behavior.

- [ ] Write a failing test that decodes an 8-token `(4, 2)` token grid to `(8, 4)`.
- [ ] Run the focused test and verify the fixed 32-by-16 reshape fails.
- [ ] Add validated dynamic token-grid dimensions while retaining `(32, 16)` as the default.
- [ ] Run the focused test and verify it passes.

### Task 3: Branch Skip And Coordinate-Aware RoPE

**Files:**
- Modify: `MyModel/networks/branch_fusion_transformer.py`
- Test: `tests/test_branch_fusion_transformer.py`

**Interfaces:**
- Consumes: `coord_source_path`, `coord_variable`, coordinate names, and `use_branch_skip`.
- Produces: strict spatial-shape validation, GeoArches mesh-based Transformer blocks, dynamic heads, and optional `fused_tokens + branch_tokens`.

- [ ] Write failing tests for correct Zarr-derived forward shape, rejection of swapped spatial axes, and additive skip behavior.
- [ ] Run the tests and verify they fail for the missing arguments and fixed token count.
- [ ] Wire the stage-one mesh into branch and fusion blocks, validate every input against the Zarr-derived shape, and pass the token shape to each head.
- [ ] Preserve concatenated branch tokens and add them after deprojection only when `use_branch_skip` is true.
- [ ] Run all branch-fusion tests and verify they pass.

### Task 4: Activate Current Configurations

**Files:**
- Modify: `configs/network/branch_fusion_det_transformer.yaml`
- Modify: `configs/network/branch_fusion_flow_transformer.yaml`
- Test: `tests/test_branch_fusion_transformer.py`

**Interfaces:**
- Produces: both current configs with `fusion_hidden_features: 1024`, `use_branch_skip: true`, and coordinates sourced from `${data.train_path}` / `${data.state_variables.0}`.

- [ ] Write a failing config test for all required values.
- [ ] Run it and verify the old 768-width configs fail.
- [ ] Update both YAML files.
- [ ] Run focused tests, syntax compilation, and the related network test suite.

