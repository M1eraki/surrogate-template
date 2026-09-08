# Longitude-Circular Decoder Padding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add isolated deterministic and flow-matching model variants whose Conv2d + PixelShuffle decoder wraps longitude circularly while retaining zero padding at latitude boundaries.

**Architecture:** Keep every existing baseline source file, Hydra config, and launcher unchanged. Add a decoder implementation that preserves `[B, C, lon, lat]`, explicitly circular-pads the penultimate axis, and lets Conv2d zero-pad only the final axis; expose it through a same-arch wrapper and separate deterministic/flow experiment entry points.

**Tech Stack:** Python, PyTorch, einops, Hydra/OmegaConf, pytest, Bash.

---

## File map

- Create `MyModel/networks/transformer_conv_pixelshuffle_lon_circular.py`: longitude-aware convolution, ConvPixelShuffle decoder, Transformer subclass, and factory.
- Create `MyModel/networks/same_arch_transformer_lon_circular.py`: training-facing wrapper with the same public contract as `SameArchTransformer`.
- Create `tests/test_longitude_circular_padding.py`: padding semantics, output shape, initialization, and state-dictionary compatibility.
- Create `tests/test_longitude_circular_configs.py`: Hydra composition and launcher isolation checks.
- Create `configs/network/same_arch_det_transformer_lon_circular.yaml`: deterministic network selection.
- Create `configs/network/same_arch_flow_transformer_lon_circular.yaml`: flow network selection.
- Create `configs/experiments/same_arch_det_lon_circular_train.yaml`: deterministic training experiment.
- Create `configs/experiments/same_arch_flow_lon_circular_train.yaml`: flow training experiment.
- Create `scripts/submit_det_lon_circular_train.sh`: deterministic launcher with explicit non-zero seed.
- Create `scripts/submit_flow_lon_circular_train.sh`: flow launcher with explicit non-zero seed.
- Do not modify `MyModel/networks/transformer_conv_pixelshuffle.py`, `MyModel/networks/same_arch_transformer.py`, `MyModel/networks/__init__.py`, or existing YAML/shell entry points.

### Task 1: Longitude-only circular convolution

**Files:**
- Create: `tests/test_longitude_circular_padding.py`
- Create: `MyModel/networks/transformer_conv_pixelshuffle_lon_circular.py`

- [ ] **Step 1: Write failing boundary tests**

Create `tests/test_longitude_circular_padding.py` with:

```python
#!/bin/env python
# -*- coding: utf-8 -*-

r'''Tests for longitude-circular, latitude-zero decoder padding.'''

import pytest
import torch

from MyModel.networks.transformer_conv_pixelshuffle_lon_circular import (
    LongitudeCircularConv2d,
)


def _single_weight_conv(kernel_row: int, kernel_column: int):
    conv = LongitudeCircularConv2d(1, 1, kernel_size=3, bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[0, 0, kernel_row, kernel_column] = 1.0
    return conv


def test_longitude_boundary_wraps_last_index_into_first_output() -> None:
    conv = _single_weight_conv(kernel_row=0, kernel_column=1)
    in_tensor = torch.zeros(1, 1, 4, 3)
    in_tensor[0, 0, -1, 1] = 7.0

    out_tensor = conv(in_tensor)

    assert out_tensor.shape == in_tensor.shape
    assert out_tensor[0, 0, 0, 1].item() == pytest.approx(7.0)


def test_latitude_boundary_is_zero_padded_not_wrapped() -> None:
    conv = _single_weight_conv(kernel_row=1, kernel_column=0)
    in_tensor = torch.zeros(1, 1, 4, 3)
    in_tensor[0, 0, 1, -1] = 7.0

    out_tensor = conv(in_tensor)

    assert out_tensor[0, 0, 1, 0].item() == pytest.approx(0.0)


def test_longitude_circular_conv_rejects_non_field_input() -> None:
    conv = LongitudeCircularConv2d(1, 1, kernel_size=3)

    with pytest.raises(ValueError, match=r"\[B, C, longitude, latitude\]"):
        conv(torch.zeros(1, 4, 3))
```

- [ ] **Step 2: Run the tests and verify the import fails**

Run:

```bash
pytest tests/test_longitude_circular_padding.py -q
```

Expected: collection fails with `ModuleNotFoundError` for `transformer_conv_pixelshuffle_lon_circular`.

- [ ] **Step 3: Add the minimal longitude-aware convolution**

Create `MyModel/networks/transformer_conv_pixelshuffle_lon_circular.py` with:

```python
#!/bin/env python
# -*- coding: utf-8 -*-

r'''ConvPixelShuffle decoder with periodic longitude boundaries.'''

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LongitudeCircularConv2d(nn.Conv2d):
    r'''Conv2d for fields laid out as [B, C, longitude, latitude].'''

    def __init__(self, *args, **kwargs) -> None:
        requested_padding = kwargs.pop("padding", 1)
        if requested_padding not in (1, (1, 1)):
            raise ValueError(
                "LongitudeCircularConv2d requires one-cell padding for "
                f"a 3x3 kernel, got padding={requested_padding}."
            )
        kwargs["padding"] = (0, 1)
        kwargs["padding_mode"] = "zeros"
        super().__init__(*args, **kwargs)

    def forward(self, in_tensor: torch.Tensor) -> torch.Tensor:
        if in_tensor.ndim != 4:
            raise ValueError(
                "LongitudeCircularConv2d expects "
                "[B, C, longitude, latitude], "
                f"got shape {tuple(in_tensor.shape)}."
            )
        in_tensor = F.pad(
            in_tensor,
            (0, 0, 1, 1),
            mode="circular",
        )
        return super().forward(in_tensor)
```

- [ ] **Step 4: Run the boundary tests**

Run:

```bash
pytest tests/test_longitude_circular_padding.py -q
```

Expected: `3 passed`.

- [ ] **Step 5: Commit the boundary operator**

```bash
git add tests/test_longitude_circular_padding.py MyModel/networks/transformer_conv_pixelshuffle_lon_circular.py
git commit -m "feat: add longitude circular convolution"
```

### Task 2: Circular ConvPixelShuffle model

**Files:**
- Modify: `tests/test_longitude_circular_padding.py`
- Modify: `MyModel/networks/transformer_conv_pixelshuffle_lon_circular.py`

- [ ] **Step 1: Add failing model-contract tests**

Append to `tests/test_longitude_circular_padding.py`:

```python
from MyModel.networks.transformer_conv_pixelshuffle import (
    Transformer as ZeroPaddingTransformer,
)
from MyModel.networks.transformer_conv_pixelshuffle_lon_circular import (
    ConvPixelShuffleHead,
    Transformer as CircularTransformer,
)


SMALL_MODEL_KWARGS = {
    "n_input": 4,
    "n_output": 3,
    "n_features": 16,
    "n_blocks": 1,
    "n_heads": 2,
    "n_embedding": 8,
    "mult": 1,
    "use_time": False,
    "head_hidden_channels": 8,
}


def test_circular_transformer_preserves_full_resolution_shape() -> None:
    model = CircularTransformer(**SMALL_MODEL_KWARGS).eval()

    out_tensor = model(torch.randn(1, 4, 64, 32))

    assert out_tensor.shape == (1, 3, 64, 32)


def test_all_decoder_convolutions_use_longitude_circular_padding() -> None:
    head = ConvPixelShuffleHead(
        n_features=16,
        n_output=3,
        n_embedding=8,
        hidden_channels=8,
    )

    assert isinstance(head.pre[0], LongitudeCircularConv2d)
    assert isinstance(head.up, LongitudeCircularConv2d)
    assert isinstance(head.out, LongitudeCircularConv2d)


def test_circular_and_baseline_models_have_identical_initial_parameters() -> None:
    torch.manual_seed(42)
    baseline = ZeroPaddingTransformer(**SMALL_MODEL_KWARGS)
    torch.manual_seed(42)
    circular = CircularTransformer(**SMALL_MODEL_KWARGS)

    baseline_state = baseline.state_dict()
    circular_state = circular.state_dict()

    assert baseline_state.keys() == circular_state.keys()
    for key in baseline_state:
        assert baseline_state[key].shape == circular_state[key].shape
        assert torch.equal(baseline_state[key], circular_state[key]), key


def test_up_convolution_retains_icnr_repeated_subkernels() -> None:
    head = ConvPixelShuffleHead(
        n_features=16,
        n_output=3,
        n_embedding=8,
        hidden_channels=8,
    )
    kernels = head.up.weight.detach().reshape(8, 4, 8, 3, 3)

    assert torch.equal(kernels[:, 0], kernels[:, 1])
    assert torch.equal(kernels[:, 0], kernels[:, 2])
    assert torch.equal(kernels[:, 0], kernels[:, 3])
```

- [ ] **Step 2: Run the new tests and verify missing symbols fail**

Run:

```bash
pytest tests/test_longitude_circular_padding.py -q
```

Expected: collection fails because `ConvPixelShuffleHead` and `Transformer` are not yet defined in the circular module.

- [ ] **Step 3: Complete the isolated decoder and Transformer factory**

Keep `LongitudeCircularConv2d` and append the following imports and definitions to `MyModel/networks/transformer_conv_pixelshuffle_lon_circular.py`. Move imports to the top-level import section as required by normal Python style.

```python
from typing import Optional, Sequence

from einops import rearrange

from .transformer import (
    MixedPrecisionRMSNorm,
    Transformer as BaseTransformer,
)
from .transformer_conv_pixelshuffle import ICNR_init


__all__ = [
    "LongitudeCircularConv2d",
    "ConvPixelShuffleHead",
    "Transformer",
    "get_net",
]

TOKEN_GRID_W = 32
TOKEN_GRID_H = 16


class ConvPixelShuffleHead(nn.Module):
    r'''Decode tokens with circular longitude and zero latitude padding.'''

    def __init__(
        self,
        n_features: int,
        n_output: int,
        n_embedding: int = 256,
        hidden_channels: Optional[int] = None,
        up_factor: int = 2,
        token_grid_shape: Sequence[int] = (TOKEN_GRID_W, TOKEN_GRID_H),
    ) -> None:
        super().__init__()
        token_grid_shape = tuple(int(value) for value in token_grid_shape)
        if len(token_grid_shape) != 2 or any(
            size <= 0 for size in token_grid_shape
        ):
            raise ValueError(
                "token_grid_shape must contain two positive values, "
                f"got {token_grid_shape}."
            )
        self.n_features = n_features
        self.n_output = n_output
        self.map_w, self.map_h = token_grid_shape

        hidden = int(hidden_channels or n_features)
        self.gate_layer = nn.Linear(n_embedding, n_features, bias=True)
        self.in_norm = MixedPrecisionRMSNorm(n_features)
        self.pre = nn.Sequential(
            LongitudeCircularConv2d(
                n_features,
                hidden,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GELU(),
        )
        self.up = LongitudeCircularConv2d(
            hidden,
            hidden * (up_factor ** 2),
            kernel_size=3,
            padding=1,
            bias=True,
        )
        ICNR_init(
            self.up.weight,
            initializer=nn.init.kaiming_normal_,
            upscale_factor=up_factor,
        )
        nn.init.zeros_(self.up.bias)
        self.pixelshuffle = nn.PixelShuffle(up_factor)
        self.out = LongitudeCircularConv2d(
            hidden,
            n_output,
            kernel_size=3,
            padding=1,
            bias=True,
        )

    def forward(
        self,
        in_tensor: torch.Tensor,
        embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if embedding is None:
            embedding = torch.zeros(
                in_tensor.shape[0],
                self.gate_layer.in_features,
                device=in_tensor.device,
                dtype=in_tensor.dtype,
            )
        else:
            embedding = embedding.to(
                device=in_tensor.device,
                dtype=in_tensor.dtype,
            )

        gate_tensor = self.gate_layer(embedding).unsqueeze(1)
        in_normed = self.in_norm(in_tensor) * gate_tensor
        expected_tokens = self.map_w * self.map_h
        if in_normed.shape[1] != expected_tokens:
            raise ValueError(
                f"Expected {expected_tokens} tokens for grid "
                f"{(self.map_w, self.map_h)}, got {in_normed.shape[1]}."
            )
        lowres_map = rearrange(
            in_normed,
            "b (w h) c -> b c w h",
            w=self.map_w,
            h=self.map_h,
        )
        out_tensor = self.pre(lowres_map)
        out_tensor = self.up(out_tensor)
        out_tensor = self.pixelshuffle(out_tensor)
        return self.out(out_tensor)


class Transformer(BaseTransformer):
    def __init__(
        self,
        n_input: int = 3,
        n_output: int = 3,
        n_features: int = 512,
        n_blocks: int = 4,
        n_heads: int = 8,
        n_embedding: int = 256,
        mult: int = 2,
        rope_max_l: int = 7,
        rope_alpha: float = 1.0,
        wave_length: float = 0.1,
        use_time: bool = True,
        head_hidden_channels: Optional[int] = None,
    ) -> None:
        super().__init__(
            n_input=n_input,
            n_output=n_output,
            n_features=n_features,
            n_blocks=n_blocks,
            n_heads=n_heads,
            n_embedding=n_embedding,
            mult=mult,
            rope_max_l=rope_max_l,
            rope_alpha=rope_alpha,
            wave_length=wave_length,
            use_time=use_time,
        )
        self.head = ConvPixelShuffleHead(
            n_features=n_features,
            n_output=n_output,
            n_embedding=n_embedding,
            hidden_channels=head_hidden_channels,
        )


def get_net(
    n_input=7,
    n_output=7,
    n_blocks=8,
    n_features=512,
    n_heads=8,
    mult=2,
    rope_max_l=7,
    rope_alpha=0.025,
    use_time=False,
    n_embedding=256,
    wave_length=0.1,
    head_hidden_channels=None,
    device=None,
    dtype=torch.float32,
):
    transformer = Transformer(
        n_input=n_input,
        n_output=n_output,
        n_blocks=n_blocks,
        n_features=n_features,
        n_heads=n_heads,
        mult=mult,
        rope_max_l=rope_max_l,
        rope_alpha=rope_alpha,
        use_time=use_time,
        n_embedding=n_embedding,
        wave_length=wave_length,
        head_hidden_channels=head_hidden_channels,
    )
    if device is None:
        device = torch.device("cpu")
    return transformer.to(device=device, dtype=dtype)
```

- [ ] **Step 4: Run the decoder/model tests**

Run:

```bash
pytest tests/test_longitude_circular_padding.py -q
```

Expected: `7 passed`.

- [ ] **Step 5: Commit the circular model**

```bash
git add tests/test_longitude_circular_padding.py MyModel/networks/transformer_conv_pixelshuffle_lon_circular.py
git commit -m "feat: add circular ConvPixelShuffle model"
```

### Task 3: Training-facing same-arch wrapper

**Files:**
- Modify: `tests/test_longitude_circular_padding.py`
- Create: `MyModel/networks/same_arch_transformer_lon_circular.py`

- [ ] **Step 1: Add a failing wrapper-contract test**

Append to `tests/test_longitude_circular_padding.py`:

```python
def test_same_arch_circular_wrapper_preserves_public_contract() -> None:
    from MyModel.networks.same_arch_transformer_lon_circular import (
        SameArchTransformerLonCircular,
    )

    model = SameArchTransformerLonCircular(
        n_input=8,
        n_output=4,
        level_variable_indices=(0,),
        surface_variable_indices=(1,),
        level_count=2,
        n_blocks=1,
        n_features=16,
        n_heads=2,
        mult=1,
        use_time=True,
        n_embedding=8,
        head_hidden_channels=8,
    ).eval()

    output = model(
        torch.randn(1, 8, 64, 32),
        pseudo_time=torch.rand(1, 1),
    )

    assert output.shape == (1, 4, 64, 32)
    assert model.n_input == 8
    assert model.n_output == 4
    assert model.level_variable_indices == (0,)
    assert model.surface_variable_indices == (1,)
    assert isinstance(model.model.head, ConvPixelShuffleHead)
```

- [ ] **Step 2: Run the wrapper test and verify it fails**

Run:

```bash
pytest tests/test_longitude_circular_padding.py::test_same_arch_circular_wrapper_preserves_public_contract -q
```

Expected: FAIL with `ModuleNotFoundError` for `same_arch_transformer_lon_circular`.

- [ ] **Step 3: Add the independent wrapper**

Create `MyModel/networks/same_arch_transformer_lon_circular.py` with:

```python
#!/bin/env python
# -*- coding: utf-8 -*-

r'''Same-arch wrapper using longitude-circular decoder convolutions.'''

from typing import Sequence

import torch

from .transformer_conv_pixelshuffle_lon_circular import get_net


__all__ = ["SameArchTransformerLonCircular"]


class SameArchTransformerLonCircular(torch.nn.Module):
    r'''Instantiate the same-arch Transformer with circular longitude padding.'''

    def __init__(
        self,
        n_input: int | None = None,
        n_output: int | None = None,
        level_variable_indices: Sequence[int] = (0, 1, 2, 3, 4, 5),
        surface_variable_indices: Sequence[int] = (6, 7, 8, 9),
        level_count: int = 13,
        n_blocks: int = 16,
        n_features: int = 1024,
        n_heads: int = 8,
        mult: int = 2,
        rope_max_l: int = 7,
        rope_alpha: float = 0.025,
        use_time: bool = False,
        n_embedding: int = 256,
        wave_length: float = 0.1,
        head_hidden_channels: int | None = None,
    ) -> None:
        super().__init__()
        self.level_variable_indices = tuple(level_variable_indices)
        self.surface_variable_indices = tuple(surface_variable_indices)
        self.level_count = int(level_count)
        if n_input is None:
            n_input = (
                len(self.level_variable_indices) * self.level_count
                + len(self.surface_variable_indices)
            )
        if n_output is None:
            n_output = n_input
        self.n_input = int(n_input)
        self.n_output = int(n_output)
        self.n_blocks = int(n_blocks)
        self.n_features = int(n_features)
        self.n_heads = int(n_heads)
        self.use_time = bool(use_time)
        self.n_embedding = int(n_embedding)
        self.model = get_net(
            n_input=self.n_input,
            n_output=self.n_output,
            n_blocks=n_blocks,
            n_features=n_features,
            n_heads=n_heads,
            mult=mult,
            rope_max_l=rope_max_l,
            rope_alpha=rope_alpha,
            use_time=use_time,
            n_embedding=n_embedding,
            wave_length=wave_length,
            head_hidden_channels=head_hidden_channels,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

    def forward(
        self,
        in_tensor: torch.Tensor,
        pseudo_time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(in_tensor, pseudo_time=pseudo_time)
```

- [ ] **Step 4: Run the padding and wrapper tests**

Run:

```bash
pytest tests/test_longitude_circular_padding.py -q
```

Expected: `8 passed`.

- [ ] **Step 5: Commit the wrapper**

```bash
git add tests/test_longitude_circular_padding.py MyModel/networks/same_arch_transformer_lon_circular.py
git commit -m "feat: expose same-arch circular model"
```

### Task 4: Deterministic and flow Hydra configurations

**Files:**
- Create: `tests/test_longitude_circular_configs.py`
- Create: `configs/network/same_arch_det_transformer_lon_circular.yaml`
- Create: `configs/network/same_arch_flow_transformer_lon_circular.yaml`
- Create: `configs/experiments/same_arch_det_lon_circular_train.yaml`
- Create: `configs/experiments/same_arch_flow_lon_circular_train.yaml`

- [ ] **Step 1: Write failing Hydra composition tests**

Create `tests/test_longitude_circular_configs.py` with:

```python
#!/bin/env python
# -*- coding: utf-8 -*-

r'''Tests for longitude-circular training configurations and launchers.'''

from functools import lru_cache
from pathlib import Path
import subprocess
import sys

from omegaconf import DictConfig, OmegaConf


ROOT = Path(__file__).resolve().parents[1]
NETWORK_TARGET = (
    "MyModel.networks.same_arch_transformer_lon_circular."
    "SameArchTransformerLonCircular"
)


@lru_cache(maxsize=None)
def _compose_experiment(experiment: str) -> DictConfig:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.train",
            "--cfg",
            "job",
            f"experiments={experiment}",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    config = OmegaConf.create(result.stdout)
    if not isinstance(config, DictConfig):
        raise TypeError("Hydra CLI did not return a mapping config.")
    return config


def test_deterministic_experiment_selects_circular_network() -> None:
    config = _compose_experiment("same_arch_det_lon_circular_train")

    assert config.network._target_ == NETWORK_TARGET
    assert config.network.use_time is False
    assert config.train_module._target_ == "MyModel.modules.SameArchTrainModule"


def test_flow_experiment_selects_circular_network() -> None:
    config = _compose_experiment("same_arch_flow_lon_circular_train")

    assert config.network._target_ == NETWORK_TARGET
    assert config.network.n_input == 164
    assert config.network.n_output == 82
    assert config.network.use_time is True
    assert config.train_module._target_ == (
        "MyModel.modules.SameArchFlowTrainModule"
    )


def test_existing_baseline_experiments_are_unchanged() -> None:
    deterministic = _compose_experiment("same_arch_det_train")
    flow = _compose_experiment("same_arch_flow_train")

    assert deterministic.network._target_ == "MyModel.networks.SameArchTransformer"
    assert flow.network._target_ == "MyModel.networks.SameArchTransformer"
```

- [ ] **Step 2: Run the configuration tests and verify both variants are missing**

Run:

```bash
pytest tests/test_longitude_circular_configs.py -q
```

Expected: two tests fail because the new experiment configurations cannot be found; the baseline isolation test passes.

- [ ] **Step 3: Add the deterministic network configuration**

Create `configs/network/same_arch_det_transformer_lon_circular.yaml`:

```yaml
_target_: MyModel.networks.same_arch_transformer_lon_circular.SameArchTransformerLonCircular

level_variable_indices: [0, 1, 2, 3, 4, 5]
surface_variable_indices: [6, 7, 8, 9]
level_count: 13

n_blocks: 16
n_features: 1024
n_heads: 8
mult: 2
rope_max_l: 7
rope_alpha: 0.025
use_time: false
n_embedding: 256
wave_length: 0.1
```

- [ ] **Step 4: Add the flow network configuration**

Create `configs/network/same_arch_flow_transformer_lon_circular.yaml`:

```yaml
_target_: MyModel.networks.same_arch_transformer_lon_circular.SameArchTransformerLonCircular

n_input: 164
n_output: 82
level_variable_indices: [0, 1, 2, 3, 4, 5]
surface_variable_indices: [6, 7, 8, 9]
level_count: 13

n_blocks: 16
n_features: 1024
n_heads: 8
mult: 2
rope_max_l: 7
rope_alpha: 0.025
use_time: true
n_embedding: 256
wave_length: 0.1
head_hidden_channels: null
```

- [ ] **Step 5: Add the deterministic experiment configuration**

Create `configs/experiments/same_arch_det_lon_circular_train.yaml`:

```yaml
# @package _global_
defaults:
  - override /data: same_arch_det
  - override /pre_pipeline: same_arch_det
  - override /post_pipeline: same_arch_det
  - override /network: same_arch_det_transformer_lon_circular
  - override /train_module: same_arch_det
  - _self_

exp_name: same_arch_det_lon_circular_train
batch_size: 8
num_workers: 4

trainer:
  accelerator: gpu
  devices: 1
  precision: bf16-mixed
  strategy: auto
  num_nodes: 1
  max_epochs: -1
  max_steps: ${train_module.total_steps}
```

- [ ] **Step 6: Add the flow experiment configuration**

Create `configs/experiments/same_arch_flow_lon_circular_train.yaml`:

```yaml
# @package _global_
defaults:
  - override /data: same_arch_flow
  - override /pre_pipeline: identity
  - override /post_pipeline: identity
  - override /network: same_arch_flow_transformer_lon_circular
  - override /train_module: same_arch_flow
  - _self_

exp_name: same_arch_flow_lon_circular_train
batch_size: 8
num_workers: 4

trainer:
  accelerator: gpu
  devices: 1
  precision: bf16-mixed
  strategy: auto
  num_nodes: 1
  max_epochs: -1
  max_steps: ${train_module.total_steps}
```

- [ ] **Step 7: Run the Hydra configuration tests**

Run:

```bash
pytest tests/test_longitude_circular_configs.py -q
```

Expected: `3 passed`.

- [ ] **Step 8: Commit the isolated configurations**

```bash
git add tests/test_longitude_circular_configs.py configs/network/same_arch_det_transformer_lon_circular.yaml configs/network/same_arch_flow_transformer_lon_circular.yaml configs/experiments/same_arch_det_lon_circular_train.yaml configs/experiments/same_arch_flow_lon_circular_train.yaml
git commit -m "config: add circular padding experiments"
```

### Task 5: Independent deterministic and flow launchers

**Files:**
- Modify: `tests/test_longitude_circular_configs.py`
- Create: `scripts/submit_det_lon_circular_train.sh`
- Create: `scripts/submit_flow_lon_circular_train.sh`

- [ ] **Step 1: Add failing launcher tests**

Append to `tests/test_longitude_circular_configs.py`:

```python
import pytest


@pytest.mark.parametrize(
    ("script_name", "experiment"),
    [
        (
            "submit_det_lon_circular_train.sh",
            "same_arch_det_lon_circular_train",
        ),
        (
            "submit_flow_lon_circular_train.sh",
            "same_arch_flow_lon_circular_train",
        ),
    ],
)
def test_submit_script_selects_variant_and_explicit_seed(
    script_name: str,
    experiment: str,
) -> None:
    script_path = ROOT / "scripts" / script_name
    text = script_path.read_text()

    assert f"experiments={experiment}" in text
    assert 'SEED="${SEED:-42}"' in text
    assert 'seed="${SEED}"' in text
    assert 'CMD+=("$@")' in text
    subprocess.run(["bash", "-n", str(script_path)], check=True)
```

- [ ] **Step 2: Run launcher tests and verify missing files fail**

Run:

```bash
pytest tests/test_longitude_circular_configs.py -q
```

Expected: the two parameterized launcher cases fail with `FileNotFoundError`.

- [ ] **Step 3: Add the deterministic launcher**

Create `scripts/submit_det_lon_circular_train.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SESSION_NAME="${SESSION_NAME:-det_lon_circular_train_001}"
EXP_NAME="${EXP_NAME:-det_lon_circular_train_001}"
SEED="${SEED:-42}"

TOTAL_STEPS="${TOTAL_STEPS:-500000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-8}"

TRAINER_ACCELERATOR="${TRAINER_ACCELERATOR:-gpu}"
TRAINER_DEVICES="${TRAINER_DEVICES:-2}"
TRAINER_STRATEGY="${TRAINER_STRATEGY:-ddp}"

CKPT_PATH="${CKPT_PATH:-}"

cd "${REPO_DIR}"

CMD=(
  bash scripts/run_train_tmux.sh
  experiments=same_arch_det_lon_circular_train
  exp_name="${EXP_NAME}"
  seed="${SEED}"
  train_module.total_steps="${TOTAL_STEPS}"
  batch_size="${BATCH_SIZE}"
  num_workers="${NUM_WORKERS}"
  trainer.accelerator="${TRAINER_ACCELERATOR}"
  trainer.devices="${TRAINER_DEVICES}"
  trainer.strategy="${TRAINER_STRATEGY}"
)

if [[ -n "${CKPT_PATH}" ]]; then
  CMD+=("ckpt_path=${CKPT_PATH}")
fi

CMD+=("$@")

SESSION_NAME="${SESSION_NAME}" "${CMD[@]}"
```

- [ ] **Step 4: Add the flow launcher**

Create `scripts/submit_flow_lon_circular_train.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SESSION_NAME="${SESSION_NAME:-flow_lon_circular_train_001}"
EXP_NAME="${EXP_NAME:-flow_lon_circular_train_001}"
SEED="${SEED:-42}"

TOTAL_STEPS="${TOTAL_STEPS:-500000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"

TRAINER_ACCELERATOR="${TRAINER_ACCELERATOR:-gpu}"
TRAINER_DEVICES="${TRAINER_DEVICES:-1}"
TRAINER_STRATEGY="${TRAINER_STRATEGY:-auto}"

CKPT_PATH="${CKPT_PATH:-}"

cd "${REPO_DIR}"

CMD=(
  bash scripts/run_train_tmux.sh
  experiments=same_arch_flow_lon_circular_train
  exp_name="${EXP_NAME}"
  seed="${SEED}"
  train_module.total_steps="${TOTAL_STEPS}"
  batch_size="${BATCH_SIZE}"
  num_workers="${NUM_WORKERS}"
  trainer.accelerator="${TRAINER_ACCELERATOR}"
  trainer.devices="${TRAINER_DEVICES}"
  trainer.strategy="${TRAINER_STRATEGY}"
)

if [[ -n "${CKPT_PATH}" ]]; then
  CMD+=("ckpt_path=${CKPT_PATH}")
fi

CMD+=("$@")

SESSION_NAME="${SESSION_NAME}" "${CMD[@]}"
```

- [ ] **Step 5: Mark both launchers executable**

Run:

```bash
chmod +x scripts/submit_det_lon_circular_train.sh scripts/submit_flow_lon_circular_train.sh
```

Expected: command succeeds; `stat -c '%A %n'` shows execute bits for both files.

- [ ] **Step 6: Run the configuration and launcher tests**

Run:

```bash
pytest tests/test_longitude_circular_configs.py -q
```

Expected: `5 passed`.

- [ ] **Step 7: Commit the launchers**

```bash
git add tests/test_longitude_circular_configs.py scripts/submit_det_lon_circular_train.sh scripts/submit_flow_lon_circular_train.sh
git commit -m "feat: add circular training launchers"
```

### Task 6: Regression and isolation verification

**Files:**
- Verify only; no planned source modifications.

- [ ] **Step 1: Compile the new Python modules**

Run:

```bash
python3 -m py_compile MyModel/networks/transformer_conv_pixelshuffle_lon_circular.py MyModel/networks/same_arch_transformer_lon_circular.py tests/test_longitude_circular_padding.py tests/test_longitude_circular_configs.py
```

Expected: exit code 0 and no output.

- [ ] **Step 2: Validate both shell launchers**

Run:

```bash
bash -n scripts/submit_det_lon_circular_train.sh
bash -n scripts/submit_flow_lon_circular_train.sh
```

Expected: both commands exit 0 with no output.

- [ ] **Step 3: Run focused circular-padding tests**

Run:

```bash
pytest tests/test_longitude_circular_padding.py tests/test_longitude_circular_configs.py -q
```

Expected: `13 passed`.

- [ ] **Step 4: Run baseline regression tests**

Run:

```bash
pytest tests/test_single_state_residual.py tests/test_forecast_training_config.py -q
```

Expected: all selected baseline tests pass.

- [ ] **Step 5: Run the complete test suite**

Run:

```bash
pytest -q
```

Expected: all tests pass. If an unrelated pre-existing failure occurs, record the exact test and demonstrate that the focused new and baseline regression tests still pass.

- [ ] **Step 6: Verify the baseline files are untouched**

Run:

```bash
git diff HEAD -- MyModel/networks/transformer_conv_pixelshuffle.py MyModel/networks/same_arch_transformer.py configs/network/same_arch_det_transformer.yaml configs/network/same_arch_flow_transformer.yaml configs/experiments/same_arch_det_train.yaml configs/experiments/same_arch_flow_train.yaml scripts/submit_det_train.sh scripts/submit_flow_train.sh
```

Expected: no output.

- [ ] **Step 7: Review only intended paths before handoff**

Run:

```bash
git status --short
git log --oneline -6
```

Expected: the circular-padding implementation is committed in focused commits; the user's pre-existing unrelated worktree changes remain present and uncommitted.

## Controlled training comparison

After verification, run each baseline/circular pair with the same explicit non-zero seed, data, device count, and training overrides. The new circular launchers default to `SEED=42`. Invoke baseline training through the existing Hydra experiment with `seed=42`, and do not set `CKPT_PATH` for either from-scratch comparison. Use distinct `SESSION_NAME` and `EXP_NAME` values so checkpoints and W&B runs cannot collide.
