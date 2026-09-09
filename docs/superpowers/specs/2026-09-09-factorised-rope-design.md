# Pure Factorised RoPE Architecture Design

Date: 2026-09-09

## 1. Objective

Add an isolated same-architecture Transformer variant implementing pure
Factorised RoPE for both deterministic and flow training. Existing network
classes, experiment configurations, checkpoints, data pipelines, training
modules, and forecast modules must retain their current behavior.

The accepted positional design is:

- 32 zonal rotary pairs;
- 32 meridional rotary pairs;
- no additive learned latitude positional embedding;
- one independent latitude-amplitude table per Transformer block;
- amplitude parameterization `gain = 1 + delta`, with `delta` initialized to
  zero;
- RMS normalization of gains over all rotary pairs.

This is the functional Factorised RoPE design: fixed zonal phases, fixed
meridional phases, and learned absolute-latitude amplitudes. Gaussian
geodesic-kernel or associated-Legendre initialization is deliberately deferred;
the first implementation uses a neutral gain initialization.

## 2. Isolation Strategy

The implementation will add a separate network stack rather than adding flags
to `SameArchTransformer` or `SameArchLonRopeLatPETransformer`.

New network files:

1. `MyModel/networks/transformer_factorised_rope.py`
2. `MyModel/networks/transformer_factorised_rope_conv_pixelshuffle.py`
3. `MyModel/networks/same_arch_factorised_rope_transformer.py`

Hydra configurations will use the full class path
`MyModel.networks.same_arch_factorised_rope_transformer.SameArchFactorisedRopeTransformer`.
This avoids modifying `MyModel/networks/__init__.py` and guarantees that the
existing package-level network targets remain untouched.

The new implementation will reuse, without changing:

- `Tokenizer`, `MLPLayer`, `MixedPrecisionRMSNorm`,
  `RandomFourierEmbedding`, and `self_attention` from `transformer.py`;
- `ConvPixelShuffleHead` from `transformer_conv_pixelshuffle.py`;
- `SameArchTrainModule` for deterministic training;
- `SameArchFlowTrainModule` for flow training;
- the existing deterministic and flow data and processing pipelines.

## 3. Spatial Layout

The raw model input uses the existing layout:

```text
[batch, channels, longitude=64, latitude=32]
```

The existing 2-by-2, stride-2 tokenizer produces:

```text
[batch, features=1024, longitude=32, latitude=16]
```

Flattening follows the existing longitude-major convention:

```text
(lon0, lat0), ..., (lon0, lat15),
(lon1, lat0), ..., (lon1, lat15),
...,
(lon31, lat15)
```

For flattened token index `t`, longitude index `i`, and latitude index `j`:

```text
t = i * n_latitude + j
```

The training dataset latitude axis is ascending from south to north. The raw
32-point grid runs from -87.1875 degrees to 87.1875 degrees. After 2-by-2
tokenization, the 16 token centers are:

```text
-84.375, -73.125, ..., 73.125, 84.375 degrees
```

The implementation will construct these token-center latitudes from the
global equal-angle grid formula rather than opening a Zarr store inside the
network:

```text
phi_j = -pi/2 + (j + 1/2) * pi / n_latitude
```

Longitude token phases use:

```text
lambda_i = 2*pi*i / n_longitude
```

The omitted half-cell longitude offset is a common phase offset and cancels in
Q/K relative phase differences.

## 4. Rotary Pair Allocation

With 1024 features and 8 heads:

```text
head_dim = 1024 / 8 = 128
n_pairs = head_dim / 2 = 64
```

Pairs are allocated contiguously:

```text
pairs 0..31  : zonal
pairs 32..63 : meridional
```

The configuration must explicitly satisfy:

```text
n_zonal_pairs + n_meridional_pairs = head_dim / 2
```

For the accepted default:

```text
n_zonal_pairs = 32
n_meridional_pairs = 32
```

Zonal wavenumbers are `1..16`, repeated twice. Meridional wavenumbers are
`1..16`, repeated twice.

## 5. Factorised Phase Definition

For token `(i, j)` and rotary pair `p`, define the angle:

```text
theta(i,j,p) = m_p * lambda_i    for zonal pairs
theta(i,j,p) = k_p * phi_j       for meridional pairs
```

The complete angle buffer has shape:

```text
[tokens=512, pairs=64]
```

Cosine and sine buffers have shape:

```text
[tokens=512, 1, pairs=64]
```

The singleton head dimension broadcasts the same fixed geometric phase across
all heads. Buffers are non-persistent because they are deterministic functions
of configuration and should not enlarge checkpoints.

For two tokens `(i,j)` and `(k,l)`, the explicit relative phases are:

```text
m_p * (lambda_i - lambda_k)    for zonal pairs
k_p * (phi_j - phi_l)          for meridional pairs
```

No fixed phase depends on absolute longitude.

## 6. Latitude-Dependent Amplitude

Every Transformer block owns an independent trainable parameter:

```text
gain_delta: [n_heads=8, n_latitude=16, n_pairs=64]
```

It is initialized to zero and converted to raw gain by:

```text
gain_raw = 1 + gain_delta
```

This parameterization is preferred over a parameter initialized directly to
one because AdamW weight decay then pulls `gain_delta` toward zero, which is
the neutral state `gain=1`, rather than pulling the physical gain toward zero.

For each head and latitude, gains are RMS-normalized over all 64 pairs:

```text
gain_rms = sqrt(mean_pair(gain_raw**2)).clamp_min(epsilon)
gain = gain_raw / gain_rms
```

The default epsilon is `1e-6` and is applied only as a lower bound on the RMS
denominator. Consequently, `gain_delta=0` produces normalized gain exactly one,
while a degenerate all-zero raw-gain vector remains numerically safe. RMS
normalization prevents unconstrained changes to the overall Q/K norm while
allowing latitude-dependent redistribution between zonal and meridional
frequencies. It does not force gains to remain positive.

Mapping the latitude table onto flattened tokens produces:

```text
token_gain: [tokens=512, heads=8, pairs=64]
```

All longitudes at the same latitude share the same gain.

## 7. Q/K Transformation

Q and K retain the existing shapes:

```text
[batch, tokens=512, heads=8, head_dim=128]
```

The operation order is:

1. Q/K linear projection;
2. per-head Q/K RMSNorm;
3. split the last dimension into 64 two-dimensional pairs;
4. apply the fixed zonal or meridional rotation;
5. multiply both coordinates of each pair by its latitude gain;
6. reconstruct the 128-dimensional head;
7. run the existing scaled dot-product attention.

For Q:

```text
q_tilde(i,j,h,p) = a(h,j,p) * R(theta(i,j,p)) * q(i,j,h,p)
```

K uses the same amplitude table and phase definition. V is unchanged.

The same gain must be used for Q and K. Separate Q and K gains are excluded
because they would lose the symmetric product interpretation
`a(phi_i) * a(phi_j)`.

## 8. Positional Semantics

Zonal-pair attention contributions have the structure:

```text
a(h,j,p) * a(h,l,p)
* cos(m_p * (lambda_i - lambda_k) + content_phase)
```

Meridional-pair contributions have the structure:

```text
a(h,j,p) * a(h,l,p)
* cos(k_p * (phi_j - phi_l) + content_phase)
```

The resulting design represents:

- relative longitude through zonal phase;
- relative latitude through meridional phase;
- absolute latitude through amplitude;
- no explicit absolute longitude.

Because each zonal wavenumber is repeated across multiple pairs, the
latitude-dependent coefficient for a wavenumber is a sum of multiple separable
outer products rather than a single rank-one profile.

## 9. Transformer Composition

`transformer_factorised_rope.py` will define:

- `FactorisedRopeLayer`;
- `SelfAttentionLayer` using `FactorisedRopeLayer`;
- `TransformerBlock` preserving the existing gated attention, FFN, RMSNorm,
  and zero-initialized LayerScale behavior;
- `Transformer` assembling tokenizer, blocks, optional pseudo-time embedding,
  and a base head;
- `get_net` as the construction factory.

The pure Factorised Transformer forward path is:

```text
input -> tokenizer -> factorised blocks -> head
```

It must not instantiate or apply `LearnedLatitudeEmbedding`.

`transformer_factorised_rope_conv_pixelshuffle.py` will subclass the base
Factorised Transformer and replace its base head with the existing
`ConvPixelShuffleHead`, parameterized by the same `[32,16]` token grid.

`same_arch_factorised_rope_transformer.py` will provide the Hydra-facing
wrapper and preserve the existing channel-count and forward contracts.

## 10. Deterministic and Flow Variants

Both variants use the same network code.

Deterministic network:

```text
n_input  = 82 (derived when omitted)
n_output = 82 (derived when omitted)
use_time = false
```

Flow network:

```text
n_input  = 164
n_output = 82
use_time = true
```

Flow pseudo-time continues to use the existing `RandomFourierEmbedding` and
block/head gates. Factorised RoPE itself is independent of pseudo-time.

## 11. New Configuration Files

Network configurations:

- `configs/network/same_arch_det_factorised_rope.yaml`
- `configs/network/same_arch_flow_factorised_rope.yaml`

Both use:

```text
token_grid_shape: [32, 16]
n_zonal_pairs: 32
n_meridional_pairs: 32
longitude_max_wavenumber: 16
meridional_max_wavenumber: 16
latitude_gain_normalize: true
```

The deterministic configuration omits explicit input/output channels and sets
`use_time: false`. The flow configuration sets `n_input: 164`, `n_output: 82`,
and `use_time: true`.

Experiment configurations:

- `configs/experiments/same_arch_det_factorised_rope_train.yaml`
- `configs/experiments/same_arch_flow_factorised_rope_train.yaml`

They reuse the existing data, preprocessing, postprocessing, and train-module
configurations, changing only the network override and experiment name.

## 12. New Training Launchers

Training scripts:

- `scripts/submit_det_factorised_rope_train.sh`
- `scripts/submit_flow_factorised_rope_train.sh`

They follow the existing LonRoPE launcher interface, including environment
overrides for session name, experiment name, total steps, batch size, workers,
accelerator, devices, strategy, and optional checkpoint path. Additional Hydra
overrides remain pass-through arguments.

The deterministic launcher defaults to 300,000 steps. The flow launcher
defaults to 500,000 steps, matching the current dedicated launchers rather than
changing shared train-module defaults.

## 13. Parameter Count

Each block adds:

```text
8 heads * 16 latitudes * 64 pairs = 8,192 parameters
```

Across 16 blocks:

```text
131,072 trainable Factorised amplitude parameters
```

There is no additive latitude table. Fixed phase buffers add runtime memory but
no trainable parameters and no persistent checkpoint entries.

## 14. Validation and Error Handling

Construction must reject:

- non-positive grid dimensions;
- `n_features` not divisible by `n_heads`;
- odd head dimension;
- zonal plus meridional pair counts not equal to `head_dim/2`;
- non-positive pair counts;
- zonal maximum wavenumber above the longitude Nyquist limit;
- non-positive meridional maximum wavenumber;
- input token count, head count, or head dimension inconsistent with the
  configured layer.

Runtime gain and phase tensors must be converted to the input device and dtype
so `bf16-mixed` training remains supported.

## 15. Test Scope

`tests/test_factorised_rope_transformer.py` will verify:

- 32/32 pair allocation;
- repeated `1..16` zonal and meridional frequencies;
- token-coordinate ordering;
- zonal phases vary only with longitude;
- meridional phases vary only with latitude;
- `gain_delta=0` yields RMS-normalized gain one;
- latitude gain repeats across longitude;
- longitude token-roll equivariance of Factorised attention;
- Q/K shape preservation;
- gain gradients when the layer is exercised directly;
- deterministic and flow forward output shapes;
- use of `ConvPixelShuffleHead`;
- mixed-precision-safe buffer casting;
- invalid configurations raise explicit errors.

`tests/test_factorised_rope_configs.py` will verify:

- deterministic and flow Hydra composition;
- deterministic `82 -> 82`, `use_time=false` behavior;
- flow `164 -> 82`, `use_time=true` behavior;
- shared Factorised hyperparameters;
- correct experiment and launcher routing;
- existing baseline and LonRoPE experiment targets remain unchanged.

Tests target the Factorised positional subsystem and network construction. They
do not claim exact longitude equivariance for the complete ConvPixelShuffle
model because its ordinary padded decoder convolutions are outside the
Factorised attention mechanism.

## 16. Training Diagnostics

The existing zero-initialized `gamma_attn` behavior is retained for matched
architecture. Consequently, Factorised gain gradients can initially be delayed
until the attention residual scale moves away from zero. Training diagnostics
should monitor:

- per-block `gamma_attn` magnitude;
- gain-delta RMS and maximum magnitude;
- normalized gains as latitude-by-frequency heatmaps;
- zonal versus meridional gain energy;
- validation loss and forecast skill by latitude band;
- zonal spectra by latitude band;
- token-aligned longitude-roll equivariance.

No custom loss or optimizer parameter group is introduced in the first version.

## 17. Compatibility

- Existing network source files are unchanged.
- Existing Hydra network targets are unchanged.
- Existing checkpoints continue to load into their original classes.
- Factorised checkpoints load only into the new Factorised class.
- Deterministic and flow training modules are reused.
- Existing forecast modules can be reused later with Factorised training
  configurations and checkpoints.

Checkpoint warm-start from an existing architecture is not promised because
the positional parameter keys and half of the rotary phase definitions differ.
The intended first use is training from scratch.

## 18. Non-goals for the First Implementation

- Gaussian geodesic-kernel initialization;
- associated-Legendre initialization;
- additive learned latitude PE;
- shared gains across blocks;
- separate Q and K gains;
- learned phase frequencies;
- changes to the deterministic or flow losses;
- changes to data preprocessing or output decoding;
- forecast-generation launchers and evaluation integration.

These can be evaluated only after the pure Factorised training variant is
validated.

## 19. Acceptance Criteria

The design is implemented when:

1. all new network and configuration tests pass;
2. existing positional-network tests still pass;
3. deterministic Hydra composition builds an `82 -> 82` pure Factorised model;
4. flow Hydra composition builds a `164 -> 82` time-conditioned pure
   Factorised model;
5. small deterministic and flow forward passes preserve the expected
   full-resolution output shape;
6. the Factorised attention passes token-aligned longitude-roll equivariance;
7. existing network files and experiment targets show no behavioral changes;
8. both new training launchers pass shell syntax validation and forward Hydra
   overrides.
