# SAE Activation Frequency and Magnitude Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (- [ ]) syntax for tracking.

**Goal:** Add a memory-safe 2020 test-set diagnostic that separates each uncentered-rms SAE feature's firing frequency from its conditional activation magnitude and produces one CSV plus two PNG figures.

**Architecture:** A standalone evaluation module validates the existing cache and checkpoint, streams selected snapshots through the existing TopKSAE loader, and reduces activations into float64 per-feature sufficient statistics. Pure summary, ranking, CSV, and plotting functions keep numerical behavior independently testable while main handles environment configuration and filesystem output.

**Tech Stack:** Python, NumPy, PyTorch, Matplotlib, pathlib, csv, pytest.

---

### Task 1: Streaming statistics and summaries

**Files:**
- Create: evaluation/sae/plot_sae_activation_frequency_magnitude.py
- Create: tests/test_sae_activation_frequency_magnitude.py

- [ ] **Step 1: Write failing tests for streaming accumulation**

Create a deterministic fake SAE whose encode method returns known non-negative
activations, including one dead feature. Verify exact total activation, active
count using acts > 0, maximum activation, and evaluated vector count.

~~~python
def test_accumulate_statistics_streams_exact_positive_activations():
    cache = np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3)
    sae = FakeSAE()
    totals = accumulate_feature_statistics(
        sae, cache, start=1, stop=4,
        device=torch.device("cpu"), snapshots_per_batch=2,
    )
    assert totals["n_samples"] == 6
    np.testing.assert_allclose(totals["total_activation"], expected_sum)
    np.testing.assert_array_equal(totals["n_active"], expected_count)
    np.testing.assert_allclose(totals["max_activation"], expected_max)
~~~

- [ ] **Step 2: Run the focused test and verify failure**

Run:

~~~bash
pytest -q --no-cov tests/test_sae_activation_frequency_magnitude.py
~~~

Expected: import failure because the new module does not exist.

- [ ] **Step 3: Implement streaming accumulation**

Add a module docstring, environment-backed defaults, and:

~~~python
def accumulate_feature_statistics(
    sae: torch.nn.Module,
    cache: np.ndarray,
    start: int,
    stop: int,
    device: torch.device,
    snapshots_per_batch: int,
) -> dict[str, np.ndarray | int]:
    total = torch.zeros(sae.n_dict, dtype=torch.float64)
    count = torch.zeros(sae.n_dict, dtype=torch.int64)
    maximum = torch.zeros(sae.n_dict, dtype=torch.float32)
    with torch.no_grad():
        for left in range(start, stop, snapshots_per_batch):
            right = min(left + snapshots_per_batch, stop)
            block = torch.from_numpy(
                np.asarray(cache[left:right], dtype=np.float32)
            ).to(device)
            acts, _ = sae.encode(block.reshape(-1, block.shape[-1]))
            fired = acts > 0
            total += acts.sum(dim=0, dtype=torch.float64).cpu()
            count += fired.sum(dim=0).cpu()
            maximum = torch.maximum(maximum, acts.amax(dim=0).float().cpu())
    return {
        "total_activation": total.numpy(),
        "n_active": count.numpy(),
        "max_activation": maximum.numpy(),
        "n_samples": (stop - start) * int(cache.shape[1]),
    }
~~~

Do not normalise cache values in this function.

- [ ] **Step 4: Add and test summary calculations**

Implement conditional means with NaN for dead features and deterministic
descending ranking with feature ID as the tie breaker.

~~~python
conditional = np.full(n_dict, np.nan, dtype=np.float64)
np.divide(total, active, out=conditional, where=active > 0)
frequency = active.astype(np.float64) / float(n_samples)
mean = total / float(n_samples)
order = np.lexsort((np.arange(n_dict), -total))
~~~

Test the decomposition identity and dead-feature behavior.

- [ ] **Step 5: Run focused tests**

Run:

~~~bash
pytest -q --no-cov tests/test_sae_activation_frequency_magnitude.py
~~~

Expected: all Task 1 tests pass.

### Task 2: Real input validation and 2020 selection

**Files:**
- Modify: evaluation/sae/plot_sae_activation_frequency_magnitude.py
- Modify: tests/test_sae_activation_frequency_magnitude.py

- [ ] **Step 1: Write failing validation tests**

Test rejection of cache dimensions other than (time, 512, 1024), mismatched
timestamp length, metadata modes other than uncentered_rms, SAE modes other
than uncentered_rms, and checkpoint dimensions other than 1024/4096/64.

- [ ] **Step 2: Run tests and verify failure**

Run the focused pytest command and confirm the new validation tests fail
because validate_inputs is absent.

- [ ] **Step 3: Implement validation and time selection**

Reuse:

~~~python
from evaluation.sae.feature_atlas import _decode_cache_times, _period_bounds
from MyModel.interpret import load_sae_checkpoint
~~~

Read test.npy with mmap_mode="r", read test_meta.npz without pickle, decode
timestamps, and call:

~~~python
start, stop = _period_bounds(
    stamps, "2020-01-01T00", "2021-01-01T00"
)
~~~

Validate that stop - start equals 1464 for the default real cache. Validate
metadata normalisation_mode and sae.normalisation_mode are uncentered_rms.
Do not read or apply metadata mean or scale.

- [ ] **Step 4: Add DRY_RUN support**

When DRY_RUN=1, load and validate the cache, metadata, period, and checkpoint,
print the selected shape and N, then return before inference or plotting.

- [ ] **Step 5: Run tests and real dry run**

Run:

~~~bash
pytest -q --no-cov tests/test_sae_activation_frequency_magnitude.py
DRY_RUN=1 python -m evaluation.sae.plot_sae_activation_frequency_magnitude
~~~

Expected dry-run report: 1464 snapshots, 512 tokens, d_model 1024, n_dict 4096,
k 64, and N 749568.

### Task 3: CSV, terminal diagnostics, and PNG figures

**Files:**
- Modify: evaluation/sae/plot_sae_activation_frequency_magnitude.py
- Modify: tests/test_sae_activation_frequency_magnitude.py

- [ ] **Step 1: Write failing output tests**

Use a small synthetic summary to verify:

- CSV row count includes dead features;
- ranks and zero-based feature IDs follow total activation;
- dead conditional mean is written as nan;
- diagnostic counts and requested quantiles are computed;
- plotting functions create PNG files and no PDF paths.

- [ ] **Step 2: Implement CSV and stdout reporting**

Use csv.DictWriter with columns:

~~~python
CSV_COLUMNS = [
    "rank", "feature_id", "total_activation",
    "activation_frequency", "conditional_mean_activation",
    "mean_activation", "max_activation", "n_active", "n_samples",
]
~~~

Print the leading 20 rows using aligned scientific notation. Print maximum
absolute and relative decomposition errors, dead count, threshold counts, and
the 0, 1, 5, 25, 50, 75, 95, 99, and 100 percent quantiles.

- [ ] **Step 3: Implement the all-feature scatter PNG**

Plot non-dead features only, set xscale("log"), colour points by
log10(mean_activation), and label the colour bar "log10 mean activation".
Overlay the top 20 with large facecolor="none", edgecolor="black" markers.
Annotate zero-based feature IDs with deterministic staggered point offsets.
Use adjustText only when import succeeds. Derive padded limits from finite data
and save at configurable DPI no lower than 300.

- [ ] **Step 4: Implement the top-20 decomposition PNG**

Draw two vertically stacked bar panels in identical rank order. Panel (a)
shows activation frequency, panel (b) conditional mean activation, and the
shared x tick labels are zero-based feature IDs.

- [ ] **Step 5: Run focused tests**

Run the focused pytest command and verify all output tests pass.

### Task 4: End-to-end verification

**Files:**
- Verify: evaluation/sae/plot_sae_activation_frequency_magnitude.py
- Verify: tests/test_sae_activation_frequency_magnitude.py

- [ ] **Step 1: Compile the new script**

Run:

~~~bash
python -m py_compile evaluation/sae/plot_sae_activation_frequency_magnitude.py
~~~

Expected: exit code 0.

- [ ] **Step 2: Run focused and related SAE tests**

Run:

~~~bash
pytest -q --no-cov \
  tests/test_sae_activation_frequency_magnitude.py \
  tests/test_sae_cache_statistics.py \
  tests/test_interpret_sae.py
~~~

Expected: all tests pass.

- [ ] **Step 3: Run real-data dry run**

Run the DRY_RUN command from Task 2 and verify the exact default cache,
checkpoint, mode, selected period, and sample count.

- [ ] **Step 4: Inspect help and defaults**

Run:

~~~bash
python -m evaluation.sae.plot_sae_activation_frequency_magnitude --help
~~~

If the repository style remains environment-only, print the documented
environment variables and exit cleanly when --help is passed.

- [ ] **Step 5: Report the production command**

Provide separate shell commands to change into the repository and run the
full GPU analysis. State the three generated output paths and do not claim the
full inference completed unless it was actually run.
