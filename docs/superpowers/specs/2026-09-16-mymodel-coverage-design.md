# MyModel 100% Coverage Design

## Objective

Raise the line and branch coverage of the migrated MyModel implementation to
100% without changing model behavior. The enforced scope covers the active
deterministic, flow, CRPS, forecast, data-processing, network, CLI, and
SAE/interpretability code owned by MyModel.

GeoArches is a separate model architecture. Its source and existing tests stay
in the repository, but its files do not contribute to the active MyModel
coverage gate. The external `evaluation` symlink and its 27 local tests remain
an independent evaluation suite and are not part of this gate.

## Coverage boundary

The strict project gate measures the importable `MyModel` package with branch
coverage enabled and `fail_under = 100`. It excludes only these architecture-
specific paths:

```text
MyModel/modules/geoarches_*.py
MyModel/networks/geoarches_*.py
```

The exclusion is configured centrally in `pyproject.toml`. It is not
implemented with per-line `pragma: no cover` markers, and no GeoArches source
or tests are deleted.

The three upstream packages remain separate coverage units:

- `flow-core`
- `flow-forecast`
- `flow-train`

Each package must independently satisfy its own 100% gate. Their coverage must
not be aggregated with MyModel because a combined percentage could hide an
under-tested package.

Shell launchers, YAML configuration text, generated files, external data, and
the external `evaluation` checkout are outside Python coverage accounting.
Their existing syntax, composition, and local evaluation checks remain
separate verification steps.

## Current baseline

The migration suite has 248 passing MyModel tests. Before exclusions, MyModel
has 57.99% branch coverage. Applying only the GeoArches exclusion raises the
measured baseline to approximately 68%, so meaningful test additions are still
required.

The upstream Flow packages already reported 100% individually. The principal
remaining gaps are the project-owned flow/CRPS training modules, forecast
adapters and configuration resolution, shared state processing, data-module
edge cases, CLI wrappers, and active Transformer variants.

The SAE/interpretability implementation files currently report 100%, but they
remain inside the strict gate so future changes cannot silently reduce their
coverage.

## Test strategy

### 1. Coverage infrastructure and lightweight compatibility code

First add deterministic unit tests for the coverage runner, forecast output
helper, forecast validation wrappers, normal and trusted forecast CLIs, and
small pipeline compatibility exports. These tests use `tmp_path`, monkeypatch,
and fake builders; they do not access real checkpoints, Zarr forecasts, or
cluster resources.

### 2. Project-owned forecast implementations

Exercise every normal and error branch in the deterministic CRPS and flow
forecast modules. Tests use tiny CPU tensors, synthetic statistics, and fake
networks with explicit `n_input` and `n_output` attributes. They cover:

- missing and malformed truth inputs;
- invalid integration and noise settings;
- statistics/network channel mismatches;
- input normalization and residual denormalization;
- one-step and multi-step flow integration;
- channel-to-state reconstruction;
- output tuple and time-axis contracts.

The tests verify both values and exact tensor shapes. No production forecast
store is overwritten.

### 3. Training modules and shared state transformations

Test deterministic CRPS, flow, and flow-CRPS training behavior with fake
networks and small synthetic batches. Cover construction validation, batch
unpacking, time/noise sampling, flow targets, ensemble CRPS aggregation,
train/validation/test steps, logging calls, optimizers, schedulers, warmup, and
invalid inputs.

Shared preprocessing, postprocessing, residual reconstruction, channel
conversion, and distributed-sampler branches are tested directly so failures
are localized instead of being exercised only through Lightning integration.

### 4. Active network variants

Use deliberately small CPU configurations to cover active Transformer,
ConvPixelShuffle, longitude-circular, longitude-RoPE/latitude-PE, factorised
RoPE, U-Net, and branch-fusion variants. Each applicable variant receives:

- constructor validation tests;
- forward shape/value-invariant tests;
- optional-path parameterization;
- boundary/padding tests;
- backward/gradient smoke tests.

Tests must not weaken architectural assertions merely to make miniature inputs
fit. Fixtures instead construct the smallest valid dimensions for each model.

### 5. Configuration and CLI branch completion

Cover explicit forecast configuration, training-run-derived configuration,
legacy `forecast_module` compatibility, new `inference_module` configuration,
missing artifacts, malformed nodes, checkpoint selection, Hydra-initialized
and uninitialized execution, and trusted/untrusted checkpoint paths.

Error tests assert both the exception class and a stable message fragment.
This keeps defensive branches meaningful while avoiding brittle full-message
comparisons.

## Test organization

Tests stay focused by responsibility rather than accumulating in a single
coverage-only file. Existing test modules are extended where they already own
the behavior; new files are introduced for large uncovered units, especially
flow training and forecast adapters. Shared fake networks, synthetic stats,
and tiny state tensors live in pytest fixtures only when at least two test
modules use them.

All implementation proceeds test-first. Each increment adds one failing test,
confirms that it fails for the expected uncovered behavior, and then makes the
smallest necessary test or production change. Production code is changed only
when a test exposes a real defect or an untestable boundary; coverage alone is
not a reason to alter model mathematics.

## Exclusion policy

The only model-family exclusion approved for the main gate is GeoArches.
Additional files or branches may not be excluded merely because they are hard
to test. A new exclusion requires evidence that the code is generated,
platform-impossible in the supported environment, or an abstract defensive
contract that cannot execute. Such an exclusion must be documented next to the
coverage configuration.

## Verification and acceptance

The strict MyModel command is:

```bash
COVERAGE_FILE=/tmp/mymodel-strict.coverage python -m pytest -q
```

Acceptance requires:

- all collected MyModel tests pass;
- the coverage report shows `TOTAL 100%`;
- no measured statements are missing;
- no measured branches are missing or partial;
- every project-owned forecast and training implementation in scope shows
  100% individually;
- SAE/interpretability remains at 100%;
- each Flow package separately passes its 100% coverage command;
- the 27 external evaluation tests remain documented and independently
  runnable, without becoming part of the main gate.

Coverage is not a substitute for model-quality verification. A separate GPU
smoke run and deterministic forecast comparison remain required before using a
new production training or forecast workflow.

## Non-goals

- Rewriting or deleting GeoArches.
- Changing network mathematics, losses, optimizer behavior, or forecast
  iteration.
- Moving the external `evaluation` checkout into the package.
- Running full production training or destructive forecast generation as part
  of unit coverage.
- Achieving 100% by broad `pragma: no cover` use or by lowering the configured
  threshold.
