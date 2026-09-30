# Strict GraphCast-style SAE training

## Scope

Add a second, opt-in GraphCast experiment that matches the public
`graphcast-interpretability` SAE data path more closely. Preserve the existing
`sample_centered_unit_norm` experiment, its float16 caches, inverse sidecars,
checkpoints, commands and default SAE behavior.

The new mode is named `sample_centered_unit_norm_online` and writes to
`data/sae/layer${layer_index}_graphcast_strict`. No existing cache or
dictionary may be accepted silently by this mode.

## Raw activation cache

The strict cache stores the probed residual stream before SAE normalization:

```text
shape = (snapshot, token, feature)
dtype = float32
values = raw model activations
```

Caching does not subtract a per-vector mean, divide by a norm, or cast to
float16. It does not create `*_sample_mean.npy` or `*_sample_norm.npy`
sidecars. Metadata records the normalization mode, raw-value contract and
float32 dtype, along with the existing layer, time, coordinate, checkpoint and
split fields. The legacy `mean=zeros` and `scale=1` compatibility markers may
remain, but they are not normalization statistics.

Add `configs/sae/sae_cache_graphcast_strict.yaml` and keep
`configs/sae/sae_cache_graphcast.yaml` unchanged.

## GraphCast-style snapshot stream

Training uses a dedicated iterable loader over the monolithic raw cache. A
monolithic file avoids tens of thousands of small snapshot files while
reproducing the sampling semantics of GraphCast's per-time-file stream.

For each loader iteration:

1. Build the snapshot index sequence.
2. Shard it across workers using `indices[worker_id::num_workers]`.
3. Initialize the worker RNG with `seed + 997 * worker_id` and shuffle the
   worker's snapshot sequence.
4. Load one complete snapshot and shuffle its token indices with that RNG.
5. Yield consecutive token chunks from that snapshot only.
6. Never combine vectors from different snapshots in one batch.

The approved strict batch size is 128. The current model has 512 tokens per
snapshot, so a complete snapshot yields four `(128, 1024)` batches. If a
future cache has a token count not divisible by the batch size, the final
batch for that snapshot uses its actual smaller size. Dead-feature counters
increment by the actual number of vectors in the yielded batch.

Validation is deterministic and does not update firing counters. It reads raw
float32 vectors and relies on the SAE forward path for normalization.

## SAE forward path

Only strict checkpoints normalize inside `TopKSAE.forward`. For a raw vector
`x`, the model computes:

```python
normalised = x.float() - x.float().mean(dim=-1, keepdim=True)
normalised = normalised / normalised.norm(
    dim=-1, keepdim=True,
).clamp_min(1e-6)
centred = normalised - b_dec
code_pre = torch.relu(centred @ w_enc.T)
code = topk(code_pre, k)
reconstruction = code @ unit_norm(w_dec) + b_dec
```

The reconstruction target is `normalised`, never the raw input. AuxK consumes
the ReLU output `code_pre`, restricts activation to features dead at batch
entry, and reconstructs the detached main residual without decoder bias. The
firing counters update once after the loss has used the entry dead mask.

Legacy and existing GraphCast caches are already normalized, so their forward
path must continue to accept normalized vectors without applying a second
normalization.

The public model applies ReLU before TopK. Implement that explicit order for
the strict path. Preserve the existing three-value MyModel forward API so
downstream loaders and analysis code continue to work; the third value in the
strict path is the nonnegative dense `code_pre` used by AuxK.

## Model constraints and training configuration

The strict mode retains the already aligned GraphCast choices:

- no independent encoder bias;
- one learned shared pre/post bias;
- Gaussian decoder initialization followed by unit-norm projection;
- encoder initialized from the corresponding decoder atoms;
- decoder-gradient projection onto each atom's tangent space;
- decoder renormalization after every optimizer step;
- sample-count death threshold of 3,000,000;
- existing Adam optimizer, AuxK weight and warmup/cosine scheduler.

Add `configs/sae/sae_train_graphcast_strict.yaml` with:

```yaml
normalisation_mode: sample_centered_unit_norm_online
cache_dir: data/sae/layer${layer_index}_graphcast_strict
in_memory: false
batch_size: 128
total_steps: 50000
warmup_steps: 5000

sae:
  encoder_bias: false
  unit_norm_decoder: true
  dead_after_samples: 3000000
```

The remaining inherited defaults include `n_input=1024`, `n_dict=4096`,
`k=32`, `k_aux=512`, `aux_alpha=1/32`, `lr=1e-4`, Adam betas, zero weight
decay and gradient clipping. Sweep overrides may still change `n_dict` and
`k`.

At batch size 128, 50,000 steps process at most 6.4 million vectors. A feature
that never fires crosses the death threshold after 23,438 full batches, so
AuxK can become active during the latter part of the run. This shorter sample
exposure than the existing 8192-batch experiment is intentional for the first
strict experiment.

## Validation and failure handling

Strict training refuses to start unless all of the following hold:

- cache metadata declares `sample_centered_unit_norm_online`;
- cache metadata declares raw activation values;
- the NumPy array dtype is float32;
- cache width matches `sae.n_input`;
- validation metadata uses the same strict mode;
- the snapshot stream batch size is positive.

These checks prevent accidental training on the existing normalized float16
cache. Existing mode validation and checkpoint fallbacks remain unchanged.

Strict checkpoints record the normalization mode and enough constructor
metadata for atlas, spectrum, diagnostic and substitution loaders to restore
the online-normalizing behavior. Raw-space reconstruction or substitution
uses the original raw activation as the reference for the inverse transform.

## Test-driven implementation

Add failing tests before production changes. The tests cover:

1. strict caching writes raw float32 values and no inverse sidecars;
2. strict metadata distinguishes raw caches from normalized caches;
3. every 128-vector training batch belongs to one snapshot;
4. snapshot and token orders follow the seeded GraphCast stream algorithm;
5. worker sharding does not duplicate snapshots;
6. strict forward matches the direct GraphCast normalization, ReLU and TopK
   reference formula;
7. the reconstruction loss targets normalized inputs;
8. AuxK receives nonnegative post-ReLU dense activations;
9. the 3,000,000-sample death boundary uses actual batch sizes;
10. legacy and existing GraphCast modes do not normalize twice;
11. strict Hydra presets resolve to batch size 128, 50,000 total steps, 5,000
    warmup steps and the isolated cache directory;
12. downstream checkpoint loading preserves strict forward behavior.

Focused SAE and interpretation regressions must pass after the new tests.
Long-running cache generation and SAE training are outside implementation
verification and will be launched separately after the code is reviewed.
