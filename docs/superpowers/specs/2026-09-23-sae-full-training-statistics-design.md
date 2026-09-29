# SAE Full-Training Statistics Design

## Goal

Compute the SAE activation mean and scale from every token of every
1979--2018 training snapshot. Validation and test caches must reuse those
training statistics and must never estimate their own normalisation.

## Design

The training cache job will make two statistics traversals before its cache
traversal. The first traversal accumulates the activation sum and count to
obtain the 1024-dimensional mean. The second traversal uses that fixed mean to
accumulate the L2 norm of every centred token and reproduces the existing
scale definition exactly:

`scale = sqrt(n_features) / mean(||activation - mean||_2)`.

Both accumulations are streaming. No full activation collection is retained in
RAM. Batch reductions are accumulated in float64, while model activations and
the final stored mean remain float32. The existing float16 cache format stays
unchanged.

For `split=val` and `split=test`, `stats_from=auto` must load
`<out_dir>/train_meta.npz`. If that file is absent, the job fails instead of
estimating split-specific statistics. An explicit metadata path remains
supported; disabling statistics reuse for a non-training split is rejected.

## Data flow

1. Iterate over all 58,439 training snapshots and accumulate the mean from
   29,920,768 token vectors.
2. Iterate over all training snapshots again and compute the global scale from
   the same 29,920,768 vectors.
3. Iterate a third time, normalise with the resulting mean and scale, and write
   `train.npy` plus `train_meta.npz`.
4. Validation and test each perform one cache traversal using the mean and
   scale loaded from `train_meta.npz`.

## Validation

Unit tests use several small activation batches and verify that the streaming
two-pass result matches the existing in-memory formula, that every batch is
visited in both passes, and that a non-training split fails when training
metadata is missing. Existing SAE tests remain part of the regression check.

