# Longitude-Circular Decoder Padding Design

## Goal

Add an isolated same-architecture Transformer variant whose Conv2d +
PixelShuffle decoder uses circular padding along longitude and zero padding
along latitude. Support both deterministic and flow-matching training without
changing the existing model module, Hydra configurations, or submission
scripts, so the current zero-padding experiments remain reproducible.

## Existing behavior

The decoder restores tokens as `[batch, channel, longitude, latitude]`. Its
three 3x3 convolutions (`pre`, `up`, and `out`) currently use `padding=1` with
PyTorch's default `padding_mode="zeros"`, so both spatial axes receive zero
padding. The tokenizer uses a non-overlapping 2x2 stride-2 convolution with no
padding and remains unchanged.

## Chosen approach

Create a separate network implementation and separate experiment entry points.
Do not add a mode flag to the existing classes because even a backward-compatible
flag would change the code path imported by ongoing baseline runs. Do not copy
the entire Transformer stack; reuse the unchanged tokenizer, attention blocks,
normalization, embeddings, and ICNR initialization from the existing modules.

The new longitude-aware convolution will preserve the established logical axis
order `[B, C, lon, lat]`:

1. Apply explicit circular padding to the penultimate spatial axis using
   `F.pad(x, (0, 0, 1, 1), mode="circular")`.
2. Apply a 3x3 `nn.Conv2d` with `padding=(0, 1)`. In this repository's tensor
   layout, the first padding value applies to longitude and the second to
   latitude. Longitude has already been padded circularly, while latitude is
   padded with zeros by Conv2d.
3. Use this operation for all three decoder convolutions: `pre`, `up`, and
   `out`.

This preserves output sizes, trainable tensor shapes, parameter names, bias
choices, activation placement, PixelShuffle behavior, and ICNR initialization.
Only boundary values used by the decoder convolution change.

## Components and files

### Network implementation

- Add `MyModel/networks/transformer_conv_pixelshuffle_lon_circular.py`.
  It defines the longitude-circular convolution, the matching
  ConvPixelShuffle head, `Transformer`, and `get_net` while reusing the existing
  Transformer backbone utilities.
- Add `MyModel/networks/same_arch_transformer_lon_circular.py`.
  It exposes `SameArchTransformerLonCircular` with the same constructor and
  forward interface as `SameArchTransformer`, but obtains the model from the
  new factory.
- Do not edit `MyModel/networks/transformer_conv_pixelshuffle.py` or
  `MyModel/networks/same_arch_transformer.py`.
- Do not edit `MyModel/networks/__init__.py`. The new Hydra targets will use the
  full module path, which also avoids overlapping the user's current uncommitted
  changes in that file.

### Hydra configurations

Add the following independent network configurations:

- `configs/network/same_arch_det_transformer_lon_circular.yaml`
- `configs/network/same_arch_flow_transformer_lon_circular.yaml`

They copy the corresponding baseline hyperparameters but target
`MyModel.networks.same_arch_transformer_lon_circular.SameArchTransformerLonCircular`.
The deterministic network retains its inferred 82 input/output channels. The
flow network retains 164 input channels, 82 output channels, and time embedding.

Add the following independent experiment configurations:

- `configs/experiments/same_arch_det_lon_circular_train.yaml`
- `configs/experiments/same_arch_flow_lon_circular_train.yaml`

Each experiment reuses the same data, preprocessing, postprocessing, training
module, batch size, worker count, precision, and trainer settings as its
baseline, changing only the selected network configuration and experiment name.

### Submission scripts

Add independent launchers:

- `scripts/submit_det_lon_circular_train.sh`
- `scripts/submit_flow_lon_circular_train.sh`

Their command structure and environment overrides match the corresponding
baseline scripts, but they select the new experiment configurations and use
distinct default session and experiment names. They accept a non-zero `SEED`
setting and pass it as `seed=<value>` to training.

The baseline scripts remain unchanged. For a controlled comparison, launch the
baseline with the same explicit non-zero seed. This is necessary because
`scripts/train.py` currently guards seeding with `if cfg.get("seed")`, so the
repository default `seed: 0` does not call `seed_everything`.

## Compatibility and comparison protocol

The baseline and circular models must have identical state-dictionary key sets
and parameter shapes. This permits structural comparison and checkpoint loading,
although the requested experiments should train from scratch rather than resume
from a baseline checkpoint.

For an interpretable comparison, hold the following constant between each
baseline/circular pair:

- a shared non-zero random seed, such as 42;
- dataset and train/validation split;
- optimizer, scheduler, batch size, total steps, precision, and device count;
- deterministic or flow training module as appropriate;
- evaluation checkpoints, forecast settings, and metrics.

Use distinct run, session, output, and logging names to prevent checkpoint or
W&B artifact collisions. Padding mode should be the only architectural variable.
Because the trainer enables cuDNN benchmarking and does not enforce deterministic
algorithms, identical seeds improve comparability but do not guarantee bitwise
identical training. Compare multiple seeds if the measured effect is small.

## Validation

Add focused tests that verify:

1. A perturbation at the last longitude index affects the first-longitude
   output through the new convolution.
2. A perturbation at the last latitude index does not wrap into the first
   latitude output.
3. Each decoder stage and the full model preserve the expected spatial output
   shape.
4. The baseline and circular variants expose identical state-dictionary keys
   and parameter shapes.
5. ICNR initialization still applies to `up.weight`.
6. Both deterministic and flow Hydra configurations compose and instantiate
   the new wrapper.
7. Existing baseline model and configuration tests continue to pass unchanged.

## Error handling

The longitude-circular convolution documents and enforces the expected
four-dimensional `[B, C, lon, lat]` input. Invalid ranks raise a clear
`ValueError` before padding. Existing token-count validation and model input
channel checks remain unchanged.

## Out of scope

- Changing the tokenizer, Transformer attention, RoPE, data layout, or latitude
  boundary physics.
- Adding circular latitude padding.
- Modifying existing baseline configurations or launch scripts.
- Resuming circular training from an already trained zero-padding checkpoint.
- Adding forecast configurations before the training comparison requires them.
