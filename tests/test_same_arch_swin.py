"""Single-resolution Swin shape, shift and gradient checks."""

import pytest
import torch

from MyModel.networks.same_arch_swin import SameArchSwin


def small_model(**kwargs):
    return SameArchSwin(
        raw_grid_shape=(16, 9), n_features=16, n_heads=2,
        window_size=(4, 2), shift_size=(2, 1),
        rope_max_l=2, head_hidden_channels=8, **kwargs,
    )


def test_single_resolution_and_checkpoint_gradients():
    net = small_model(depth=4, use_checkpoint=True)
    assert [b.attn.shift_size for b in net.model.blocks] == [
        (0, 0), (2, 1), (0, 0), (2, 1),
    ]
    shapes = []
    for block in net.model.blocks:
        block.register_forward_hook(lambda m, args, y: shapes.append(y.shape))
    x = torch.randn(2, 82, 16, 8, requires_grad=True)
    y = net(x)
    assert y.shape == x.shape
    assert shapes == [(2, 32, 16)] * 4
    y.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    net.eval()
    with torch.no_grad():
        torch.testing.assert_close(y, net(x))


def test_grid_and_depth_checks():
    with pytest.raises(ValueError, match="depth"):
        small_model(depth=0)
    with pytest.raises(ValueError, match="cropped"):
        small_model(depth=2)(torch.randn(1, 82, 16, 9))
