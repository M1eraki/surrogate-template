from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr

from MyModel.networks.branch_fusion_transformer import BranchFusionTransformer
from MyModel.networks.geoarches_spherical_rope import (
    build_stage1_mesh_from_zarr,
)
from MyModel.networks.transformer_conv_pixelshuffle import (
    ConvPixelShuffleHead,
)
from MyModel.networks.transformer import get_spherical_features


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def lon_lat_zarr(tmp_path: Path) -> Path:
    path = tmp_path / "grid.zarr"
    ds = xr.Dataset(
        {
            "truth": (
                (
                    "time",
                    "variable",
                    "level",
                    "longitude",
                    "latitude",
                ),
                np.zeros((1, 1, 1, 8, 4), dtype=np.float32),
            )
        },
        coords={
            "time": [0],
            "variable": [0],
            "level": [500],
            "longitude": np.arange(0.0, 360.0, 45.0),
            "latitude": np.array([-67.5, -22.5, 22.5, 67.5]),
        },
    )
    ds.to_zarr(path, mode="w")
    return path


def _tiny_model(
    zarr_path: Path,
    *,
    use_branch_skip: bool,
) -> BranchFusionTransformer:
    return BranchFusionTransformer(
        n_level_variables=1,
        level_input_channels=1,
        level_output_channels=1,
        surface_input_channels=1,
        surface_output_channels=1,
        branch_features=8,
        branch_blocks=0,
        fusion_blocks=0,
        branch_heads=2,
        fusion_heads=2,
        fusion_hidden_features=16,
        n_embedding=8,
        head_hidden_channels=8,
        coord_source_path=str(zarr_path),
        coord_variable="truth",
        use_branch_skip=use_branch_skip,
    ).eval()


def test_stage1_mesh_is_derived_from_zarr_dimension_order(
    lon_lat_zarr: Path,
) -> None:
    spec = build_stage1_mesh_from_zarr(
        coord_source_path=str(lon_lat_zarr),
        data_variable="truth",
        max_l=1,
    )

    assert spec.spatial_order == "lon_lat"
    assert spec.raw_spatial_shape == (8, 4)
    assert spec.token_spatial_shape == (4, 2)
    assert spec.mesh_features.shape == (8, 4)


def test_default_grid_preserves_legacy_spherical_features() -> None:
    model = BranchFusionTransformer(
        n_level_variables=1,
        level_input_channels=1,
        level_output_channels=1,
        surface_input_channels=1,
        surface_output_channels=1,
        branch_features=8,
        branch_blocks=1,
        fusion_blocks=0,
        branch_heads=2,
        fusion_heads=2,
        fusion_hidden_features=16,
        n_embedding=8,
        head_hidden_channels=8,
        rope_max_l=1,
    )

    actual = (
        model.surface_encoder.blocks[0]
        .attn.rope_layer.mesh_features
    )
    torch.testing.assert_close(actual, get_spherical_features(max_l=1))


def test_pixelshuffle_head_accepts_dynamic_token_grid() -> None:
    head = ConvPixelShuffleHead(
        n_features=8,
        n_output=3,
        n_embedding=8,
        hidden_channels=8,
        token_grid_shape=(4, 2),
    )

    output = head(
        torch.randn(2, 8, 8),
        torch.randn(2, 8),
    )

    assert output.shape == (2, 3, 8, 4)


def test_branch_fusion_uses_zarr_grid_and_rejects_swapped_axes(
    lon_lat_zarr: Path,
) -> None:
    model = _tiny_model(lon_lat_zarr, use_branch_skip=False)
    x_lev = torch.randn(1, 1, 1, 8, 4)
    x_sfc = torch.randn(1, 1, 8, 4)

    pred_lev, pred_sfc = model(x_lev, x_sfc)

    assert pred_lev.shape == (1, 1, 1, 8, 4)
    assert pred_sfc.shape == (1, 1, 8, 4)
    with pytest.raises(ValueError, match="expected spatial shape.*8, 4"):
        model(
            torch.randn(1, 1, 1, 4, 8),
            torch.randn(1, 1, 4, 8),
        )


def test_global_branch_skip_adds_original_branch_tokens(
    lon_lat_zarr: Path,
) -> None:
    without_skip = _tiny_model(lon_lat_zarr, use_branch_skip=False)
    with_skip = _tiny_model(lon_lat_zarr, use_branch_skip=True)
    with_skip.load_state_dict(without_skip.state_dict())
    x_lev = torch.randn(1, 1, 1, 8, 4)
    x_sfc = torch.randn(1, 1, 8, 4)
    captured: dict[str, torch.Tensor] = {}

    def capture(name: str):
        def hook(_module, args):
            captured[name] = args[0].detach().clone()

        return hook

    handle_without = without_skip.surface_head.register_forward_pre_hook(
        capture("without")
    )
    handle_with = with_skip.surface_head.register_forward_pre_hook(
        capture("with")
    )
    try:
        without_skip(x_lev, x_sfc)
        with_skip(x_lev, x_sfc)
    finally:
        handle_without.remove()
        handle_with.remove()

    torch.testing.assert_close(
        captured["with"],
        2.0 * captured["without"],
    )


@pytest.mark.parametrize(
    "config_name",
    [
        "branch_fusion_det_transformer.yaml",
        "branch_fusion_flow_transformer.yaml",
    ],
)
def test_branch_fusion_configs_enable_skip1024_and_zarr_grid(
    config_name: str,
) -> None:
    text = (REPO_ROOT / "configs" / "network" / config_name).read_text()

    assert "fusion_hidden_features: 1024" in text
    assert "use_branch_skip: true" in text
    assert "coord_source_path: ${data.train_path}" in text
    assert "coord_variable: ${data.state_variables.0}" in text
