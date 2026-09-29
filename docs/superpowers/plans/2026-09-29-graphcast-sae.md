# GraphCast SAE Implementation Plan

> Execute inline with test-driven-development and verification-before-completion.

**Goal:** Add the approved GraphCast experiment without changing legacy runs.

**Architecture:** Opt-in normalization and model constructor settings; keep
normalized caches and shared loading APIs. New presets isolate all outputs.

**Tech Stack:** PyTorch, NumPy, Hydra, pytest, MyModel conda environment.

## Tasks

- [x] 1. Add failing tests in `tests/test_sae_graphcast.py`: vector mean/norm
  and inversion, no encoder bias, GraphCast reference forward, sample-based
  death boundary/reset, validation invariance, old/new state-dict round trip,
  isolated Hydra presets and normalized cache with inverse sidecars.
- [x] 2. Implement `activation_data.py` sample normalization helper and
  optional mode; `sae.py` optional encoder bias, decoder normalization,
  missed-sample buffers, and loss bookkeeping without changing old defaults.
  Formula: `z=(h-h.mean(-1,keepdim=True))/centered.norm(...).clamp_min(1e-6)`.
- [x] 3. Implement cache mode and float32 inverse sidecars in
  `cache_activations.py`. Train/val/test do not estimate dataset statistics
  for this mode. Add `sae_cache_graphcast.yaml` and `sae_train_graphcast.yaml`.
- [x] 4. Wire opt-in settings, metadata validation, side-effect-free
  evaluation and checkpoint fields in `train_sae.py`. Retain existing Adam,
  schedule, AuxK formula, random seed and global sample shuffle.
- [x] 5. Update `substitution.py`, atlas/spectrum/diagnostic loaders and raw
  single-feature encoding. Restore with `recon * input_norm + input_mean`.
  Keep historical configurations and checkpoint loading working.
- [x] 6. Run focused regressions and tiny CPU training tests, request a
  fresh code review, fix confirmed issues, and document invocation commands.

## Commands and completion criteria

Use `/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python`.
Run `python -m pytest -o addopts='' tests/test_sae_graphcast.py -q` first:
expect failures for absent new behavior. After implementation expect pass.
Run existing interpret and SAE integration tests with `-o addopts=''` to
avoid modifying the user's existing coverage data during targeted runs.
All legacy/default tests and new behavior tests must pass; report any wider
suite/environment limitation separately. No full-data training is required.

## Execution record

Working on the user's current files, which contain prior uncommitted changes.
Save a pre-edit snapshot in /tmp for review; do not reset or commit those
changes. User approved this design on 2026-09-29. No further design approval
is needed. Existing default configs are left byte-for-byte unchanged.

Core and initial regression checks: 99 legacy tests passed before edits;
new tests failed for absent features; 110 core/new tests passed after core
implementation; 280 interpret/SAE tests passed after downstream adapters.
Original eight YAML configurations were verified byte-for-byte unchanged.
Final checks: all 280 selected tests passed (exit 0); six identical CPU
Adam/AuxK updates produced bitwise-identical legacy weights and buffers
against the pre-edit snapshot. The new Hydra training config resolves to
layer7_graphcast with no encoder bias and 3,000,000 missed samples.
Independent read-only review found no critical/important issues. The minor
review note about update_activity=False is documented: validation disables
AuxK as well as bookkeeping. No production cache, checkpoint or training job
was created. Usage is documented in docs/sae_graphcast.md.
