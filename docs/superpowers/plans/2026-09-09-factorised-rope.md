# Pure Factorised RoPE Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add isolated pure Factorised RoPE network variants and training entry points for deterministic `82 -> 82` and flow `164 -> 82` models without changing existing architectures.

**Architecture:** A new `FactorisedRopeLayer` splits each 128-dimensional attention head into 32 zonal and 32 meridional rotary pairs. Fixed relative phases encode longitude and latitude differences, while an independent per-block `[head, latitude, pair]` amplitude table uses `gain = 1 + delta` and pair-wise RMS normalization; the pure variant has no additive latitude embedding.

**Tech Stack:** Python 3.12, PyTorch, einops, Hydra/OmegaConf, pytest, Bash.

**Spec:** `docs/superpowers/specs/2026-09-09-factorised-rope-design.md`

## Global Constraints

- Do not modify `SameArchTransformer`, `SameArchLonRopeLatPETransformer`, their implementation files, or their Hydra targets.
- Add a separate Factorised network stack addressed by the full Hydra class path `MyModel.networks.same_arch_factorised_rope_transformer.SameArchFactorisedRopeTransformer`.
- Use exactly 32 zonal pairs and 32 meridional pairs for the production `1024/8` head shape.
- Use fixed zonal wavenumbers `1..16` repeated twice and fixed meridional wavenumbers `1..16` repeated twice.
- Do not add `LearnedLatitudeEmbedding` to the pure Factorised forward path.
- Give every Transformer block an independent `gain_delta` parameter with shape `[n_heads, n_latitude, n_pairs]`.
- Compute raw amplitude as `1 + gain_delta`; initialize `gain_delta` to zero.
- Normalize gains over the pair dimension with `sqrt(mean(gain**2)).clamp_min(1e-6)`.
- Reuse the existing tokenizer, attention kernel, MLP, norms, time embedding, ConvPixelShuffle decoder, deterministic train module, and flow train module.
- Keep deterministic defaults `82 -> 82`, `use_time=false`; keep flow `164 -> 82`, `use_time=true`.
- Preserve `bf16-mixed` compatibility by casting phase and gain tensors to the activation device and dtype.
- Train the first Factorised models from scratch; do not promise strict checkpoint migration.

## File Structure

**Create:**

- `MyModel/networks/transformer_factorised_rope.py` — phase construction, latitude amplitude, Factorised attention, blocks, and base Transformer.
- `MyModel/networks/transformer_factorised_rope_conv_pixelshuffle.py` — replace the base head with the existing ConvPixelShuffle decoder.
- `MyModel/networks/same_arch_factorised_rope_transformer.py` — Hydra-facing same-architecture wrapper shared by deterministic and flow models.
- `configs/network/same_arch_det_factorised_rope.yaml` — deterministic network contract.
- `configs/network/same_arch_flow_factorised_rope.yaml` — flow network contract.
- `configs/experiments/same_arch_det_factorised_rope_train.yaml` — deterministic training composition.
- `configs/experiments/same_arch_flow_factorised_rope_train.yaml` — flow training composition.
- `scripts/submit_det_factorised_rope_train.sh` — deterministic tmux launcher.
- `scripts/submit_flow_factorised_rope_train.sh` — flow tmux launcher.
- `tests/test_factorised_rope_transformer.py` — layer, attention, backbone, decoder, and wrapper behavior.
- `tests/test_factorised_rope_configs.py` — Hydra composition and launcher routing.

**Do not modify:**

- `MyModel/networks/__init__.py`
- `MyModel/networks/transformer.py`
- `MyModel/networks/transformer_lon_rope_lat_pe.py`
- `MyModel/networks/transformer_conv_pixelshuffle.py`
- existing network, experiment, train-module, data, pre-pipeline, and post-pipeline YAML files.

---

### Task 1: Factorised RoPE Geometry and Latitude Amplitude

**Files:**

- Create: `MyModel/networks/transformer_factorised_rope.py`
- Create: `tests/test_factorised_rope_transformer.py`

**Interfaces:**

- Consumes: PyTorch tensors in `[batch, tokens, heads, head_dim]` layout.
- Produces: `FactorisedRopeLayer(n_features, n_heads, token_grid_shape, n_zonal_pairs, n_meridional_pairs, longitude_max_wavenumber, meridional_max_wavenumber, latitude_gain_normalize=True, gain_epsilon=1e-6)`.
- Produces: `normalized_token_gains(in_tensor) -> Tensor[tokens, heads, pairs]` for tests and forward use.
- Produces buffers: `zonal_wavenumbers`, `meridional_wavenumbers`, `token_longitudes`, `token_latitudes`, `cos_angles`, and `sin_angles`.
- Produces parameter: `gain_delta[heads, latitude, pairs]`.

- [ ] **Step 1: Write failing geometry, gain, and validation tests**

Create the test file with focused small-grid cases:

```python
from __future__ import annotations

import pytest
import torch

from MyModel.networks.transformer_factorised_rope import (
    FactorisedRopeLayer,
)


def make_layer() -> FactorisedRopeLayer:
    return FactorisedRopeLayer(
        n_features=16,
        n_heads=2,
        token_grid_shape=(4, 3),
        n_zonal_pairs=2,
        n_meridional_pairs=2,
        longitude_max_wavenumber=2,
        meridional_max_wavenumber=2,
    )


def test_factorised_rope_allocates_phase_groups() -> None:
    layer = make_layer()
    torch.testing.assert_close(
        layer.zonal_wavenumbers,
        torch.tensor([1.0, 2.0]),
    )
    torch.testing.assert_close(
        layer.meridional_wavenumbers,
        torch.tensor([1.0, 2.0]),
    )
    assert layer.cos_angles.shape == (12, 1, 4)
    assert layer.sin_angles.shape == (12, 1, 4)
    assert layer.gain_delta.shape == (2, 3, 4)


def test_phase_axes_follow_longitude_major_token_order() -> None:
    layer = make_layer()
    angles = layer.phase_angles
    # Tokens 0 and 1 share longitude but use adjacent latitudes.
    torch.testing.assert_close(angles[0, :2], angles[1, :2])
    assert not torch.allclose(angles[0, 2:], angles[1, 2:])
    # Tokens 0 and 3 share latitude but use adjacent longitudes.
    assert not torch.allclose(angles[0, :2], angles[3, :2])
    torch.testing.assert_close(angles[0, 2:], angles[3, 2:])


def test_zero_delta_produces_exact_unit_gain() -> None:
    layer = make_layer()
    reference = torch.zeros(1, 12, 2, 8)
    gains = layer.normalized_token_gains(reference)
    torch.testing.assert_close(gains, torch.ones_like(gains))


def test_latitude_gain_repeats_across_longitude() -> None:
    layer = make_layer()
    with torch.no_grad():
        layer.gain_delta[:, 1, 0] = 0.5
        layer.gain_delta[:, 1, 1] = -0.25
    reference = torch.zeros(1, 12, 2, 8)
    gains = layer.normalized_token_gains(reference).reshape(4, 3, 2, 4)
    for longitude_index in range(1, 4):
        torch.testing.assert_close(gains[0], gains[longitude_index])


def test_factorised_rope_preserves_shape_and_dtype() -> None:
    layer = make_layer()
    values = torch.randn(2, 12, 2, 8, dtype=torch.float32)
    output = layer(values)
    assert output.shape == values.shape
    assert output.dtype == values.dtype


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"n_features": 18}, "head dimension must be even"),
        ({"n_zonal_pairs": 1}, "sum to"),
        ({"longitude_max_wavenumber": 3}, "Nyquist"),
        ({"meridional_max_wavenumber": 0}, "positive"),
    ],
)
def test_factorised_rope_rejects_invalid_geometry(
    kwargs: dict[str, int],
    message: str,
) -> None:
    arguments = {
        "n_features": 16,
        "n_heads": 2,
        "token_grid_shape": (4, 3),
        "n_zonal_pairs": 2,
        "n_meridional_pairs": 2,
        "longitude_max_wavenumber": 2,
        "meridional_max_wavenumber": 2,
    }
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=message):
        FactorisedRopeLayer(**arguments)
```

- [ ] **Step 2: Run the tests and verify the missing module failure**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov \
  tests/test_factorised_rope_transformer.py
```

Expected: collection fails with `ModuleNotFoundError: No module named 'MyModel.networks.transformer_factorised_rope'`.

- [ ] **Step 3: Implement validation, coordinates, phases, and gains**

Create `transformer_factorised_rope.py` with imports from the existing backbone and the following core implementation:

```python
from __future__ import annotations

import math
from typing import Sequence

import torch

from .transformer import (
    Head,
    MLPLayer,
    MixedPrecisionRMSNorm,
    RandomFourierEmbedding,
    Tokenizer,
    self_attention,
)

TOKEN_GRID_SHAPE = (32, 16)


def _validate_token_grid_shape(
    token_grid_shape: Sequence[int],
) -> tuple[int, int]:
    normalized = tuple(int(value) for value in token_grid_shape)
    if len(normalized) != 2 or any(value <= 0 for value in normalized):
        raise ValueError(
            "token_grid_shape must contain two positive values, "
            f"got {normalized}."
        )
    return normalized


class FactorisedRopeLayer(torch.nn.Module):
    def __init__(
        self,
        n_features: int,
        n_heads: int,
        token_grid_shape: Sequence[int] = TOKEN_GRID_SHAPE,
        n_zonal_pairs: int = 32,
        n_meridional_pairs: int = 32,
        longitude_max_wavenumber: int = 16,
        meridional_max_wavenumber: int = 16,
        latitude_gain_normalize: bool = True,
        gain_epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        if n_heads <= 0 or n_features % n_heads != 0:
            raise ValueError(
                "n_features must be divisible by a positive n_heads."
            )
        self.n_features = int(n_features)
        self.n_heads = int(n_heads)
        self.head_features = self.n_features // self.n_heads
        if self.head_features % 2 != 0:
            raise ValueError("The attention head dimension must be even.")
        self.n_pairs = self.head_features // 2
        self.n_zonal_pairs = int(n_zonal_pairs)
        self.n_meridional_pairs = int(n_meridional_pairs)
        if self.n_zonal_pairs <= 0 or self.n_meridional_pairs <= 0:
            raise ValueError("Both rotary pair counts must be positive.")
        if self.n_zonal_pairs + self.n_meridional_pairs != self.n_pairs:
            raise ValueError(
                "n_zonal_pairs and n_meridional_pairs must sum to "
                f"head_dim/2={self.n_pairs}."
            )
        self.n_longitude, self.n_latitude = _validate_token_grid_shape(
            token_grid_shape
        )
        longitude_nyquist = self.n_longitude // 2
        if (
            longitude_max_wavenumber <= 0
            or longitude_max_wavenumber > longitude_nyquist
        ):
            raise ValueError(
                "longitude_max_wavenumber must be positive and cannot "
                f"exceed the longitude Nyquist limit {longitude_nyquist}."
            )
        if meridional_max_wavenumber <= 0:
            raise ValueError("meridional_max_wavenumber must be positive.")
        if gain_epsilon <= 0:
            raise ValueError("gain_epsilon must be positive.")
        self.latitude_gain_normalize = bool(latitude_gain_normalize)
        self.gain_epsilon = float(gain_epsilon)

        zonal_wavenumbers = (
            torch.arange(self.n_zonal_pairs, dtype=torch.float32)
            .remainder(int(longitude_max_wavenumber))
            .add(1)
        )
        meridional_wavenumbers = (
            torch.arange(self.n_meridional_pairs, dtype=torch.float32)
            .remainder(int(meridional_max_wavenumber))
            .add(1)
        )
        longitude = (
            2.0
            * math.pi
            * torch.arange(self.n_longitude, dtype=torch.float32)
            / self.n_longitude
        )
        latitude = (
            -0.5 * math.pi
            + (
                torch.arange(self.n_latitude, dtype=torch.float32) + 0.5
            )
            * math.pi
            / self.n_latitude
        )
        token_longitudes = longitude.repeat_interleave(self.n_latitude)
        token_latitudes = latitude.repeat(self.n_longitude)
        token_latitude_indices = torch.arange(
            self.n_latitude, dtype=torch.long
        ).repeat(self.n_longitude)
        phase_angles = torch.empty(
            self.n_longitude * self.n_latitude,
            self.n_pairs,
            dtype=torch.float32,
        )
        phase_angles[:, : self.n_zonal_pairs] = (
            token_longitudes[:, None] * zonal_wavenumbers[None, :]
        )
        phase_angles[:, self.n_zonal_pairs :] = (
            token_latitudes[:, None] * meridional_wavenumbers[None, :]
        )

        for name, tensor in (
            ("zonal_wavenumbers", zonal_wavenumbers),
            ("meridional_wavenumbers", meridional_wavenumbers),
            ("token_longitudes", token_longitudes),
            ("token_latitudes", token_latitudes),
            ("token_latitude_indices", token_latitude_indices),
            ("phase_angles", phase_angles),
            ("cos_angles", torch.cos(phase_angles).unsqueeze(1)),
            ("sin_angles", torch.sin(phase_angles).unsqueeze(1)),
        ):
            self.register_buffer(name, tensor, persistent=False)

        self.gain_delta = torch.nn.Parameter(
            torch.zeros(self.n_heads, self.n_latitude, self.n_pairs)
        )

    def normalized_token_gains(
        self,
        in_tensor: torch.Tensor,
    ) -> torch.Tensor:
        gain = 1.0 + self.gain_delta
        if self.latitude_gain_normalize:
            gain_rms = gain.square().mean(dim=-1, keepdim=True).sqrt()
            gain = gain / gain_rms.clamp_min(self.gain_epsilon)
        token_gain = gain[:, self.token_latitude_indices, :]
        return token_gain.permute(1, 0, 2).to(
            device=in_tensor.device,
            dtype=in_tensor.dtype,
        )

    def forward(self, in_tensor: torch.Tensor) -> torch.Tensor:
        expected_tokens = self.n_longitude * self.n_latitude
        expected_shape = (
            expected_tokens,
            self.n_heads,
            self.head_features,
        )
        if in_tensor.ndim != 4 or tuple(in_tensor.shape[1:]) != expected_shape:
            raise ValueError(
                "in_tensor must have shape "
                f"(batch, {expected_tokens}, {self.n_heads}, "
                f"{self.head_features}), got {tuple(in_tensor.shape)}."
            )
        cos_angles = self.cos_angles.to(
            device=in_tensor.device, dtype=in_tensor.dtype
        )
        sin_angles = self.sin_angles.to(
            device=in_tensor.device, dtype=in_tensor.dtype
        )
        gain = self.normalized_token_gains(in_tensor)
        even = in_tensor[..., 0::2]
        odd = in_tensor[..., 1::2]
        rotated_even = (even * cos_angles - odd * sin_angles) * gain
        rotated_odd = (even * sin_angles + odd * cos_angles) * gain
        return torch.stack(
            (rotated_even, rotated_odd), dim=-1
        ).reshape_as(in_tensor)
```

- [ ] **Step 4: Run the layer tests and verify they pass**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov \
  tests/test_factorised_rope_transformer.py
```

Expected: all Task 1 tests pass.

- [ ] **Step 5: Commit the geometry layer**

```bash
git add \
  MyModel/networks/transformer_factorised_rope.py \
  tests/test_factorised_rope_transformer.py
git commit -m "feat: add factorised rope geometry"
```

---

### Task 2: Factorised Attention, Blocks, and Base Transformer

**Files:**

- Modify: `MyModel/networks/transformer_factorised_rope.py`
- Modify: `tests/test_factorised_rope_transformer.py`

**Interfaces:**

- Consumes: `FactorisedRopeLayer` from Task 1.
- Produces: `SelfAttentionLayer`, `TransformerBlock`, `Transformer`, and `get_net` with the Factorised constructor arguments defined in Task 1.
- Preserves: global attention, time gating, zero-initialized `gamma_attn` and `gamma_ffn`, existing base `Head`, and `[B,C,64,32]` output shape.

- [ ] **Step 1: Add failing attention and backbone tests**

Append:

```python
from MyModel.networks.transformer_factorised_rope import (
    SelfAttentionLayer,
    Transformer,
)


def roll_longitude(
    tokens: torch.Tensor,
    n_longitude: int,
    n_latitude: int,
    shifts: int,
) -> torch.Tensor:
    token_map = tokens.reshape(
        tokens.shape[0],
        n_longitude,
        n_latitude,
        tokens.shape[-1],
    )
    return torch.roll(token_map, shifts=shifts, dims=1).reshape_as(tokens)


def test_factorised_attention_is_longitude_roll_equivariant() -> None:
    torch.manual_seed(7)
    attention = SelfAttentionLayer(
        n_features=16,
        n_heads=2,
        token_grid_shape=(4, 3),
        n_zonal_pairs=2,
        n_meridional_pairs=2,
        longitude_max_wavenumber=2,
        meridional_max_wavenumber=2,
    ).eval()
    with torch.no_grad():
        attention.rope_layer.gain_delta.normal_(mean=0.0, std=0.1)
    tokens = torch.randn(2, 12, 16)
    actual = attention(roll_longitude(tokens, 4, 3, 1))
    expected = roll_longitude(attention(tokens), 4, 3, 1)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_transformer_uses_independent_gain_per_block() -> None:
    model = Transformer(
        n_input=4,
        n_output=4,
        n_features=16,
        n_blocks=2,
        n_heads=2,
        n_embedding=8,
        mult=1,
        n_zonal_pairs=2,
        n_meridional_pairs=2,
        longitude_max_wavenumber=2,
        meridional_max_wavenumber=2,
        use_time=False,
    )
    first = model.blocks[0].attn.rope_layer.gain_delta
    second = model.blocks[1].attn.rope_layer.gain_delta
    assert first.data_ptr() != second.data_ptr()
    assert not hasattr(model, "latitude_embedding")


def test_base_factorised_transformer_preserves_field_shape() -> None:
    model = Transformer(
        n_input=4,
        n_output=4,
        n_features=16,
        n_blocks=1,
        n_heads=2,
        n_embedding=8,
        mult=1,
        n_zonal_pairs=2,
        n_meridional_pairs=2,
        longitude_max_wavenumber=2,
        meridional_max_wavenumber=2,
        use_time=False,
    ).eval()
    output = model(torch.randn(1, 4, 64, 32))
    assert output.shape == (1, 4, 64, 32)


def test_gain_delta_receives_gradient() -> None:
    layer = make_layer()
    values = torch.randn(2, 12, 2, 8, requires_grad=True)
    layer(values).square().mean().backward()
    assert layer.gain_delta.grad is not None
    assert torch.isfinite(layer.gain_delta.grad).all()
```

- [ ] **Step 2: Run the new tests and verify missing-class failures**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov \
  tests/test_factorised_rope_transformer.py
```

Expected: import fails because `SelfAttentionLayer` and `Transformer` are not yet defined.

- [ ] **Step 3: Add Factorised attention, block, Transformer, and factory**

Add the following public signatures and preserve the existing block equations:

```python
class SelfAttentionLayer(torch.nn.Module):
    def __init__(
        self,
        n_features: int = 512,
        n_heads: int = 8,
        token_grid_shape: Sequence[int] = TOKEN_GRID_SHAPE,
        n_zonal_pairs: int = 32,
        n_meridional_pairs: int = 32,
        longitude_max_wavenumber: int = 16,
        meridional_max_wavenumber: int = 16,
        latitude_gain_normalize: bool = True,
        gain_epsilon: float = 1e-6,
    ) -> None:
        super().__init__()
        if n_heads <= 0 or n_features % n_heads != 0:
            raise ValueError(
                "n_features must be divisible by a positive n_heads."
            )
        self.n_features = int(n_features)
        self.n_heads = int(n_heads)
        self.n_features_head = self.n_features // self.n_heads
        self.qkv_layer = torch.nn.Linear(
            self.n_features, self.n_features * 3, bias=False
        )
        self.q_norm = MixedPrecisionRMSNorm(self.n_features_head)
        self.k_norm = MixedPrecisionRMSNorm(self.n_features_head)
        self.rope_layer = FactorisedRopeLayer(
            n_features=self.n_features,
            n_heads=self.n_heads,
            token_grid_shape=token_grid_shape,
            n_zonal_pairs=n_zonal_pairs,
            n_meridional_pairs=n_meridional_pairs,
            longitude_max_wavenumber=longitude_max_wavenumber,
            meridional_max_wavenumber=meridional_max_wavenumber,
            latitude_gain_normalize=latitude_gain_normalize,
            gain_epsilon=gain_epsilon,
        )
        self.out_layer = torch.nn.Linear(
            self.n_features, self.n_features, bias=False
        )

    def forward(self, in_tensor: torch.Tensor) -> torch.Tensor:
        batch_size, n_tokens, _ = in_tensor.shape
        qkv = self.qkv_layer(in_tensor).view(
            batch_size,
            n_tokens,
            3,
            self.n_heads,
            self.n_features_head,
        )
        q_proj, k_proj, v_proj = qkv.unbind(dim=2)
        q_proj = self.rope_layer(self.q_norm(q_proj))
        k_proj = self.rope_layer(self.k_norm(k_proj))
        output = self_attention(q_proj, k_proj, v_proj)
        return self.out_layer(output.reshape(batch_size, n_tokens, -1))
```

Implement `TransformerBlock` with the existing gate and LayerScale pattern:

```python
gate = self.gate_layer(embedding).unsqueeze(1)
gate_attn, gate_ffn = gate.chunk(2, dim=-1)
attn_input = self.attn_norm(in_tensor) * gate_attn
output = in_tensor + self.gamma_attn * self.attn(attn_input)
ffn_input = self.ffn_norm(output) * gate_ffn
return output + self.gamma_ffn * self.ffn(ffn_input)
```

Its constructor must pass all Factorised arguments to `SelfAttentionLayer` and initialize:

```python
self.gamma_attn = torch.nn.Parameter(torch.zeros(n_features))
self.gamma_ffn = torch.nn.Parameter(torch.zeros(n_features))
```

Implement `Transformer` with the accepted pure path:

```python
self.tokenizer = Tokenizer(n_channels=n_input, n_features=n_features)
self.blocks = torch.nn.ModuleList([
    TransformerBlock(
        n_features=n_features,
        n_heads=n_heads,
        n_embedding=n_embedding,
        mult=mult,
        token_grid_shape=token_grid_shape,
        n_zonal_pairs=n_zonal_pairs,
        n_meridional_pairs=n_meridional_pairs,
        longitude_max_wavenumber=longitude_max_wavenumber,
        meridional_max_wavenumber=meridional_max_wavenumber,
        latitude_gain_normalize=latitude_gain_normalize,
        gain_epsilon=gain_epsilon,
    )
    for _ in range(n_blocks)
])
self.head = Head(
    n_features=n_features,
    n_output=n_output,
    n_embedding=n_embedding,
)
```

Initialize time conditioning explicitly as:

```python
self.n_embedding = int(n_embedding)
if use_time:
    self.embedding = RandomFourierEmbedding(
        n_embedding,
        n_features,
        wave_length,
    )
else:
    self.embedding = None
```

The forward positional path must be exactly:

```python
if self.embedding is not None and pseudo_time is not None:
    embedding = self.embedding(pseudo_time)
else:
    embedding = torch.zeros(
        in_tensor.shape[0],
        self.n_embedding,
        device=in_tensor.device,
        dtype=in_tensor.dtype,
    )
out_tensor = self.tokenizer(in_tensor)
for block in self.blocks:
    out_tensor = block(out_tensor, embedding)
return self.head(out_tensor, embedding)
```

Do not create a `latitude_embedding` attribute. Add a fully typed `get_net(...)`
factory with this signature:

```python
def get_net(
    n_input: int = 7,
    n_output: int = 7,
    n_blocks: int = 8,
    n_features: int = 512,
    n_heads: int = 8,
    mult: int = 2,
    token_grid_shape: Sequence[int] = TOKEN_GRID_SHAPE,
    n_zonal_pairs: int = 32,
    n_meridional_pairs: int = 32,
    longitude_max_wavenumber: int = 16,
    meridional_max_wavenumber: int = 16,
    latitude_gain_normalize: bool = True,
    gain_epsilon: float = 1e-6,
    use_time: bool = False,
    n_embedding: int = 256,
    wave_length: float = 0.1,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Transformer:
```

The factory passes every argument to `Transformer`, defaults a missing device
to `torch.device("cpu")`, and returns
`transformer.to(device=device, dtype=dtype)`.

- [ ] **Step 4: Run all Factorised backbone tests**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov \
  tests/test_factorised_rope_transformer.py
```

Expected: all tests pass, including longitude-roll equivariance and full-resolution output shape.

- [ ] **Step 5: Commit the attention and backbone**

```bash
git add \
  MyModel/networks/transformer_factorised_rope.py \
  tests/test_factorised_rope_transformer.py
git commit -m "feat: add factorised rope transformer"
```

---

### Task 3: ConvPixelShuffle Variant and Same-Architecture Wrapper

**Files:**

- Create: `MyModel/networks/transformer_factorised_rope_conv_pixelshuffle.py`
- Create: `MyModel/networks/same_arch_factorised_rope_transformer.py`
- Modify: `tests/test_factorised_rope_transformer.py`

**Interfaces:**

- Consumes: `Transformer` and `TOKEN_GRID_SHAPE` from Task 2.
- Consumes: existing `ConvPixelShuffleHead`.
- Produces: Factorised ConvPixelShuffle `Transformer` and `get_net`.
- Produces: Hydra-facing `SameArchFactorisedRopeTransformer` with optional `n_input` and `n_output` and the existing `forward(in_tensor, pseudo_time=None)` contract.

- [ ] **Step 1: Add failing decoder and wrapper tests**

Append:

```python
from MyModel.networks.same_arch_factorised_rope_transformer import (
    SameArchFactorisedRopeTransformer,
)
from MyModel.networks.transformer_conv_pixelshuffle import (
    ConvPixelShuffleHead,
)


def make_wrapper(use_time: bool) -> SameArchFactorisedRopeTransformer:
    return SameArchFactorisedRopeTransformer(
        n_input=8,
        n_output=4,
        level_variable_indices=(0,),
        surface_variable_indices=(1,),
        level_count=2,
        n_blocks=1,
        n_features=16,
        n_heads=2,
        mult=1,
        n_zonal_pairs=2,
        n_meridional_pairs=2,
        longitude_max_wavenumber=2,
        meridional_max_wavenumber=2,
        use_time=use_time,
        n_embedding=8,
        head_hidden_channels=8,
    ).eval()


def test_deterministic_wrapper_uses_factorised_conv_head() -> None:
    model = make_wrapper(use_time=False)
    output = model(torch.randn(1, 8, 64, 32))
    assert output.shape == (1, 4, 64, 32)
    assert isinstance(model.model.head, ConvPixelShuffleHead)
    assert not hasattr(model.model, "latitude_embedding")


def test_flow_wrapper_accepts_pseudo_time() -> None:
    model = make_wrapper(use_time=True)
    output = model(
        torch.randn(1, 8, 64, 32),
        pseudo_time=torch.rand(1, 1),
    )
    assert output.shape == (1, 4, 64, 32)


def test_wrapper_derives_deterministic_channel_count() -> None:
    model = SameArchFactorisedRopeTransformer(
        n_blocks=1,
        n_features=16,
        n_heads=2,
        mult=1,
        n_zonal_pairs=2,
        n_meridional_pairs=2,
        longitude_max_wavenumber=2,
        meridional_max_wavenumber=2,
        n_embedding=8,
        head_hidden_channels=8,
    )
    assert model.n_input == 82
    assert model.n_output == 82
```

- [ ] **Step 2: Run tests and verify missing-wrapper failure**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov \
  tests/test_factorised_rope_transformer.py
```

Expected: collection fails for missing `same_arch_factorised_rope_transformer`.

- [ ] **Step 3: Add the ConvPixelShuffle subclass and factory**

Create `transformer_factorised_rope_conv_pixelshuffle.py` following this composition:

```python
from __future__ import annotations

from typing import Sequence

import torch

from .transformer_conv_pixelshuffle import ConvPixelShuffleHead
from .transformer_factorised_rope import (
    TOKEN_GRID_SHAPE,
    Transformer as BaseTransformer,
)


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
        token_grid_shape: Sequence[int] = TOKEN_GRID_SHAPE,
        n_zonal_pairs: int = 32,
        n_meridional_pairs: int = 32,
        longitude_max_wavenumber: int = 16,
        meridional_max_wavenumber: int = 16,
        latitude_gain_normalize: bool = True,
        gain_epsilon: float = 1e-6,
        wave_length: float = 0.1,
        use_time: bool = True,
        head_hidden_channels: int | None = None,
    ) -> None:
        super().__init__(
            n_input=n_input,
            n_output=n_output,
            n_features=n_features,
            n_blocks=n_blocks,
            n_heads=n_heads,
            n_embedding=n_embedding,
            mult=mult,
            token_grid_shape=token_grid_shape,
            n_zonal_pairs=n_zonal_pairs,
            n_meridional_pairs=n_meridional_pairs,
            longitude_max_wavenumber=longitude_max_wavenumber,
            meridional_max_wavenumber=meridional_max_wavenumber,
            latitude_gain_normalize=latitude_gain_normalize,
            gain_epsilon=gain_epsilon,
            wave_length=wave_length,
            use_time=use_time,
        )
        self.head = ConvPixelShuffleHead(
            n_features=n_features,
            n_output=n_output,
            n_embedding=n_embedding,
            hidden_channels=head_hidden_channels,
            token_grid_shape=token_grid_shape,
        )
```

Add this exact factory:

```python
def get_net(
    n_input: int = 7,
    n_output: int = 7,
    n_blocks: int = 8,
    n_features: int = 512,
    n_heads: int = 8,
    mult: int = 2,
    token_grid_shape: Sequence[int] = TOKEN_GRID_SHAPE,
    n_zonal_pairs: int = 32,
    n_meridional_pairs: int = 32,
    longitude_max_wavenumber: int = 16,
    meridional_max_wavenumber: int = 16,
    latitude_gain_normalize: bool = True,
    gain_epsilon: float = 1e-6,
    use_time: bool = False,
    n_embedding: int = 256,
    wave_length: float = 0.1,
    head_hidden_channels: int | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Transformer:
    transformer = Transformer(
        n_input=n_input,
        n_output=n_output,
        n_blocks=n_blocks,
        n_features=n_features,
        n_heads=n_heads,
        mult=mult,
        token_grid_shape=token_grid_shape,
        n_zonal_pairs=n_zonal_pairs,
        n_meridional_pairs=n_meridional_pairs,
        longitude_max_wavenumber=longitude_max_wavenumber,
        meridional_max_wavenumber=meridional_max_wavenumber,
        latitude_gain_normalize=latitude_gain_normalize,
        gain_epsilon=gain_epsilon,
        use_time=use_time,
        n_embedding=n_embedding,
        wave_length=wave_length,
        head_hidden_channels=head_hidden_channels,
    )
    if device is None:
        device = torch.device("cpu")
    return transformer.to(device=device, dtype=dtype)
```

- [ ] **Step 4: Add the same-architecture wrapper**

Create `same_arch_factorised_rope_transformer.py` with:

```python
from __future__ import annotations

from typing import Sequence

import torch

from .transformer_factorised_rope_conv_pixelshuffle import get_net


class SameArchFactorisedRopeTransformer(torch.nn.Module):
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
        token_grid_shape: Sequence[int] = (32, 16),
        n_zonal_pairs: int = 32,
        n_meridional_pairs: int = 32,
        longitude_max_wavenumber: int = 16,
        meridional_max_wavenumber: int = 16,
        latitude_gain_normalize: bool = True,
        gain_epsilon: float = 1e-6,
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
            token_grid_shape=token_grid_shape,
            n_zonal_pairs=n_zonal_pairs,
            n_meridional_pairs=n_meridional_pairs,
            longitude_max_wavenumber=longitude_max_wavenumber,
            meridional_max_wavenumber=meridional_max_wavenumber,
            latitude_gain_normalize=latitude_gain_normalize,
            gain_epsilon=gain_epsilon,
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

- [ ] **Step 5: Run wrapper tests and verify they pass**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov \
  tests/test_factorised_rope_transformer.py
```

Expected: all Factorised layer, backbone, decoder, and wrapper tests pass.

- [ ] **Step 6: Commit the same-architecture network**

```bash
git add \
  MyModel/networks/transformer_factorised_rope_conv_pixelshuffle.py \
  MyModel/networks/same_arch_factorised_rope_transformer.py \
  tests/test_factorised_rope_transformer.py
git commit -m "feat: add same-arch factorised rope network"
```

---

### Task 4: Deterministic and Flow Hydra Configurations

**Files:**

- Create: `configs/network/same_arch_det_factorised_rope.yaml`
- Create: `configs/network/same_arch_flow_factorised_rope.yaml`
- Create: `configs/experiments/same_arch_det_factorised_rope_train.yaml`
- Create: `configs/experiments/same_arch_flow_factorised_rope_train.yaml`
- Create: `tests/test_factorised_rope_configs.py`

**Interfaces:**

- Consumes: full Hydra class path from Task 3.
- Produces: deterministic training composition using existing deterministic data/pipelines/module.
- Produces: flow training composition using existing flow data/identity pipelines/module.

- [ ] **Step 1: Write failing Hydra composition tests**

Create:

```python
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import subprocess
import sys

from omegaconf import DictConfig, OmegaConf


ROOT = Path(__file__).resolve().parents[1]
NETWORK_TARGET = (
    "MyModel.networks.same_arch_factorised_rope_transformer."
    "SameArchFactorisedRopeTransformer"
)


@lru_cache(maxsize=None)
def compose(experiment: str) -> DictConfig:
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
    assert isinstance(config, DictConfig)
    return config


def assert_factorised_geometry(config: DictConfig) -> None:
    assert config.network._target_ == NETWORK_TARGET
    assert config.network.token_grid_shape == [32, 16]
    assert config.network.n_zonal_pairs == 32
    assert config.network.n_meridional_pairs == 32
    assert config.network.longitude_max_wavenumber == 16
    assert config.network.meridional_max_wavenumber == 16
    assert config.network.latitude_gain_normalize is True
    assert config.network.gain_epsilon == 1.0e-6


def test_deterministic_factorised_training_config() -> None:
    config = compose("same_arch_det_factorised_rope_train")
    assert_factorised_geometry(config)
    assert "n_input" not in config.network
    assert "n_output" not in config.network
    assert config.network.use_time is False
    assert config.train_module._target_ == (
        "MyModel.modules.SameArchTrainModule"
    )
    assert config.pre_pipeline._target_ == "MyModel.pipelines.PrePipeline"
    assert config.post_pipeline._target_ == "MyModel.pipelines.PostPipeline"


def test_flow_factorised_training_config() -> None:
    config = compose("same_arch_flow_factorised_rope_train")
    assert_factorised_geometry(config)
    assert config.network.n_input == 164
    assert config.network.n_output == 82
    assert config.network.use_time is True
    assert config.train_module._target_ == (
        "MyModel.modules.SameArchFlowTrainModule"
    )
    assert config.pre_pipeline._target_ == "torch.nn.Identity"
    assert config.post_pipeline._target_ == "torch.nn.Identity"


def test_existing_positional_experiments_keep_their_targets() -> None:
    baseline = compose("same_arch_det_train")
    longitude_latitude = compose("same_arch_det_lon_rope_lat_pe_train")
    assert baseline.network._target_ == "MyModel.networks.SameArchTransformer"
    assert longitude_latitude.network._target_ == (
        "MyModel.networks.SameArchLonRopeLatPETransformer"
    )
```

- [ ] **Step 2: Run config tests and verify missing-config failures**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov \
  tests/test_factorised_rope_configs.py
```

Expected: deterministic and flow composition fail because the experiment configs do not exist.

- [ ] **Step 3: Add deterministic and flow network YAML files**

Create `configs/network/same_arch_det_factorised_rope.yaml`:

```yaml
_target_: MyModel.networks.same_arch_factorised_rope_transformer.SameArchFactorisedRopeTransformer

level_variable_indices: [0, 1, 2, 3, 4, 5]
surface_variable_indices: [6, 7, 8, 9]
level_count: 13

n_blocks: 16
n_features: 1024
n_heads: 8
mult: 2
token_grid_shape: [32, 16]
n_zonal_pairs: 32
n_meridional_pairs: 32
longitude_max_wavenumber: 16
meridional_max_wavenumber: 16
latitude_gain_normalize: true
gain_epsilon: 1.0e-6
use_time: false
n_embedding: 256
wave_length: 0.1
head_hidden_channels: null
```

Create `configs/network/same_arch_flow_factorised_rope.yaml` with the same geometry and:

```yaml
_target_: MyModel.networks.same_arch_factorised_rope_transformer.SameArchFactorisedRopeTransformer

n_input: 164
n_output: 82
level_variable_indices: [0, 1, 2, 3, 4, 5]
surface_variable_indices: [6, 7, 8, 9]
level_count: 13

n_blocks: 16
n_features: 1024
n_heads: 8
mult: 2
token_grid_shape: [32, 16]
n_zonal_pairs: 32
n_meridional_pairs: 32
longitude_max_wavenumber: 16
meridional_max_wavenumber: 16
latitude_gain_normalize: true
gain_epsilon: 1.0e-6
use_time: true
n_embedding: 256
wave_length: 0.1
head_hidden_channels: null
```

- [ ] **Step 4: Add deterministic and flow experiment YAML files**

Create `configs/experiments/same_arch_det_factorised_rope_train.yaml`:

```yaml
# @package _global_
defaults:
  - override /data: same_arch_det
  - override /pre_pipeline: same_arch_det
  - override /post_pipeline: same_arch_det
  - override /network: same_arch_det_factorised_rope
  - override /train_module: same_arch_det
  - _self_

exp_name: same_arch_det_factorised_rope_train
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

Create `configs/experiments/same_arch_flow_factorised_rope_train.yaml`:

```yaml
# @package _global_
defaults:
  - override /data: same_arch_flow
  - override /pre_pipeline: identity
  - override /post_pipeline: identity
  - override /network: same_arch_flow_factorised_rope
  - override /train_module: same_arch_flow
  - _self_

exp_name: same_arch_flow_factorised_rope_train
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

- [ ] **Step 5: Run Hydra composition tests**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov \
  tests/test_factorised_rope_configs.py
```

Expected: all configuration tests pass and existing targets remain unchanged.

- [ ] **Step 6: Commit Hydra configurations**

```bash
git add \
  configs/network/same_arch_det_factorised_rope.yaml \
  configs/network/same_arch_flow_factorised_rope.yaml \
  configs/experiments/same_arch_det_factorised_rope_train.yaml \
  configs/experiments/same_arch_flow_factorised_rope_train.yaml \
  tests/test_factorised_rope_configs.py
git commit -m "config: add factorised rope training variants"
```

---

### Task 5: Deterministic and Flow Training Launchers

**Files:**

- Create: `scripts/submit_det_factorised_rope_train.sh`
- Create: `scripts/submit_flow_factorised_rope_train.sh`
- Modify: `tests/test_factorised_rope_configs.py`

**Interfaces:**

- Consumes: experiment names from Task 4.
- Produces: tmux launchers with environment overrides and Hydra argument pass-through.

- [ ] **Step 1: Add failing launcher routing tests**

Append:

```python
import pytest


@pytest.mark.parametrize(
    "script_name, experiment",
    [
        (
            "submit_det_factorised_rope_train.sh",
            "same_arch_det_factorised_rope_train",
        ),
        (
            "submit_flow_factorised_rope_train.sh",
            "same_arch_flow_factorised_rope_train",
        ),
    ],
)
def test_factorised_launcher_routes_and_accepts_overrides(
    script_name: str,
    experiment: str,
) -> None:
    script = ROOT / "scripts" / script_name
    text = script.read_text()
    assert f"experiments={experiment}" in text
    assert 'CMD+=("$@")' in text
    subprocess.run(["bash", "-n", str(script)], check=True)
```

- [ ] **Step 2: Run launcher tests and verify missing-file failures**

Run:

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov \
  tests/test_factorised_rope_configs.py
```

Expected: the parametrized launcher test fails with `FileNotFoundError`.

- [ ] **Step 3: Add the deterministic launcher**

Create `scripts/submit_det_factorised_rope_train.sh` from this complete command structure:

```bash
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SESSION_NAME="${SESSION_NAME:-det_factorised_rope_train_001}"
EXP_NAME="${EXP_NAME:-det_factorised_rope_train_001}"
TOTAL_STEPS="${TOTAL_STEPS:-300000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-8}"
TRAINER_ACCELERATOR="${TRAINER_ACCELERATOR:-gpu}"
TRAINER_DEVICES="${TRAINER_DEVICES:-2}"
TRAINER_STRATEGY="${TRAINER_STRATEGY:-ddp}"
CKPT_PATH="${CKPT_PATH:-}"

cd "${REPO_DIR}"

CMD=(
  bash scripts/run_train_tmux.sh
  experiments=same_arch_det_factorised_rope_train
  exp_name="${EXP_NAME}"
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

Create `scripts/submit_flow_factorised_rope_train.sh` with this complete content:

```bash
#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

SESSION_NAME="${SESSION_NAME:-flow_factorised_rope_train_001}"
EXP_NAME="${EXP_NAME:-flow_factorised_rope_train_001}"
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
  experiments=same_arch_flow_factorised_rope_train
  exp_name="${EXP_NAME}"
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

- [ ] **Step 5: Mark launchers executable and run tests**

```bash
chmod +x \
  scripts/submit_det_factorised_rope_train.sh \
  scripts/submit_flow_factorised_rope_train.sh

/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov \
  tests/test_factorised_rope_configs.py
```

Expected: all config and launcher tests pass.

- [ ] **Step 6: Commit launchers**

```bash
git add \
  scripts/submit_det_factorised_rope_train.sh \
  scripts/submit_flow_factorised_rope_train.sh \
  tests/test_factorised_rope_configs.py
git commit -m "scripts: add factorised rope training launchers"
```

---

### Task 6: Regression and Contract Verification

**Files:**

- Verify only; no production file is added in this task.

**Interfaces:**

- Consumes: all outputs from Tasks 1–5.
- Produces: evidence that the new variants work and existing positional variants remain unchanged.

- [ ] **Step 1: Run syntax checks without creating bytecode**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -c "from pathlib import Path; files=['MyModel/networks/transformer_factorised_rope.py','MyModel/networks/transformer_factorised_rope_conv_pixelshuffle.py','MyModel/networks/same_arch_factorised_rope_transformer.py']; [compile(Path(f).read_text(), f, 'exec') for f in files]; print('syntax-ok')"
```

Expected: `syntax-ok` and exit code zero.

- [ ] **Step 2: Run the new focused suite**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov \
  tests/test_factorised_rope_transformer.py \
  tests/test_factorised_rope_configs.py
```

Expected: zero failures.

- [ ] **Step 3: Run existing positional-network regression tests**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q --no-cov \
  tests/test_lon_rope_lat_pe_transformer.py \
  tests/test_lon_rope_lat_pe_configs.py \
  tests/test_single_state_residual.py
```

Expected: zero failures. The first two files cover the existing LonRoPE+LatPE
variant and its Hydra routing; `test_single_state_residual.py` contains the
existing `SameArchTransformer` wrapper construction and default-channel tests.

- [ ] **Step 4: Verify full-size constructor contracts without a training run**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python -c "from hydra.utils import instantiate; from omegaconf import OmegaConf; det=instantiate(OmegaConf.load('configs/network/same_arch_det_factorised_rope.yaml')); print(det.n_input, det.n_output, det.use_time); del det; flow=instantiate(OmegaConf.load('configs/network/same_arch_flow_factorised_rope.yaml')); print(flow.n_input, flow.n_output, flow.use_time)"
```

Expected:

```text
82 82 False
164 82 True
```

Do not run full training as part of verification.

- [ ] **Step 5: Verify only intended files changed**

```bash
git status --short
git diff --check
git diff --name-only HEAD~4..HEAD
```

Expected: implementation commits contain only the new network, config, experiment, launcher, and test files listed in this plan. Existing architecture files are absent.

- [ ] **Step 6: Record verification evidence in the handoff**

Report exact passing test counts, warnings, syntax-check output, constructor-contract output, and the fact that no training job was launched. Do not describe training or forecast skill as validated before the user runs the actual experiments.
