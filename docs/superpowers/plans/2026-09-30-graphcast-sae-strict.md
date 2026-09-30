# Strict GraphCast-style SAE implementation plan

**Goal:** Add an isolated strict experiment that caches raw float32 residual
activations, trains with snapshot-local batches of 128 vectors, and performs
per-vector normalization plus ReLU-before-TopK inside the SAE.

**Approved schedule:** total_steps=50000, warmup_steps=5000,
dead_after_samples=3000000. Retain the existing Adam optimizer, cosine
scheduler and AuxK objective.

## 1. Isolated configuration and cache contract

- [x] Add sae_cache_graphcast_strict.yaml.
- [x] Add sae_train_graphcast_strict.yaml.
- [x] Use data/sae/layer7_graphcast_strict.
- [x] Store raw activations as float32 without sample mean/norm sidecars.
- [x] Record cache_values=raw and cache_dtype=float32 in metadata.
- [x] Preserve every existing cache mode and path.

## 2. Snapshot-local stream

- [x] Add SnapshotActivationBatchStream.
- [x] Shuffle snapshot indices, then token indices within each snapshot.
- [x] Shard snapshots across DataLoader workers without duplication.
- [x] Yield batches that never cross snapshot boundaries.
- [x] Retain a smaller final batch when token count is not divisible by 128.

## 3. Strict SAE forward and loss

- [x] Normalize each raw vector by its own feature mean and centered L2 norm.
- [x] Subtract the shared decoder bias before the encoder linear map.
- [x] Disable the independent encoder bias through the strict preset.
- [x] Apply ReLU before TopK in strict mode.
- [x] Return the nonnegative dense activations for AuxK.
- [x] Compute reconstruction loss and explained variance in normalized space.
- [x] Keep decoder gradient projection and post-step unit normalization.
- [x] Keep sample-count dead-feature bookkeeping and the 3,000,000 boundary.
- [x] Preserve all legacy and existing GraphCast forward behavior.

## 4. Training validation and checkpoint behavior

- [x] Select the snapshot stream only for strict training.
- [x] Keep deterministic validation and disable activity updates there.
- [x] Reject non-float32 arrays and metadata not declaring raw strict values.
- [x] Validate train and validation cache contracts.
- [x] Preserve strict normalization mode in checkpoints and loaders.
- [x] Restore substitution reconstructions using each raw vector's statistics.

## 5. Downstream analysis and documentation

- [x] Make strict encode accept raw vectors so atlas and spectrum activation
      paths use the same normalization as training.
- [x] Document cache, single-run, m/k sweep and W&B submission commands.
- [x] Document incompatibility with existing layer7_graphcast caches.

## Verification

~~~bash
python -m MyModel.interpret.train_sae --config-name=sae/sae_train_graphcast_strict --cfg job

python -m pytest -o addopts='' tests/test_sae_graphcast_strict.py tests/test_sae_graphcast.py tests/test_interpret_activation_data.py tests/test_interpret_sae.py tests/test_interpret_substitution.py tests/test_sae_normalisation_isolation.py tests/test_sae_spatial_maps.py tests/test_sae_temporal_spectrum.py -q
~~~

The implementation verification does not launch full cache generation or the
50,000-step training run.
