# Isolated GraphCast-style SAE

Approved scope: add an opt-in experiment; preserve existing defaults, caches,
checkpoints and training behavior. Do not launch long-running training.

The new mode is `sample_centered_unit_norm`: subtract each token vector's
feature mean and divide by its centered L2 norm clamped at 1e-6. Keep the
existing normalized-cache contract `[snapshot, token, feature]`, float16 on
disk and float32 at training time. Save per-vector means and denominators in
separate float32 arrays for offline inversion. Cache quantization means this
is formula-equivalent, not bitwise identical to on-the-fly normalization.

SAE weights retain the current Gaussian, unit-row decoder and copied encoder
initialization. GraphCast mode has no encoder bias; its shared decoder bias
starts at zero. Normalize decoder rows in the main forward pass. Preserve
legacy parameter names/layout and legacy state dictionaries by default.

GraphCast mode stores consecutive missed sample counts. A feature firing in
any training sample resets its count; otherwise add the actual batch size.
The death threshold is >= 3,000,000 samples. AuxK uses the mask at batch entry,
then bookkeeping updates once. Evaluation must never update training state.
Keep Adam, warmup/cosine, gradient projection/clipping and existing AuxK loss.

Use isolated cache/train presets and output directories. Record architecture,
normalization and counting mode in checkpoints. Loading legacy checkpoints
defaults to the legacy architecture. Update downstream loaders, raw encoding
and forecast substitution; reconstruction restores each input's original
mean and denominator, never reconstructed statistics.

Verification: old tests, explicit default config/state-dict isolation,
reference-formula forward/gradient comparisons, normalization round trips,
sample-count boundaries, validation-state invariance, new/old checkpoint
round trips, and tiny CPU cache-to-training-to-inference smoke tests.
