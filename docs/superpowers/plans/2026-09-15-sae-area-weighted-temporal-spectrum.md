# SAE Area-Weighted Temporal Spectrum Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the main layer-7 SAE's cosine-latitude-weighted global
activation series, quantify feature power at semidiurnal, diurnal,
semiannual, and annual periods, and export one Figure 2A-style PNG.

**Architecture:** Implement one Hydra script with testable boundaries for
validation, weighted encoding, full-record spectra, target scoring,
persistence, and plotting. Stream snapshots during SAE encoding and process
features in FFT batches to bound memory. Keep numerical outputs separate from
the single raster figure.

**Tech Stack:** Python, NumPy, PyTorch, Matplotlib, Hydra/OmegaConf, pytest

---

## File Structure

- Create `configs/sae_spectrum.yaml` for the main-SAE inputs, numerical
  constants, batching, four output names, and PNG settings.
- Create `scripts/sae_temporal_spectrum.py` for the complete workflow.
- Create `tests/test_sae_temporal_spectrum.py` for synthetic unit, error,
  persistence, and PNG smoke tests.
- Do not modify `scripts/feature_atlas.py` and do not read its unweighted
  `atlas/series.npy`.

### Task 1: Define the main-SAE and PNG-only configuration contract

**Files:**
- Create: `configs/sae_spectrum.yaml`
- Create: `tests/test_sae_temporal_spectrum.py`

- [ ] **Step 1: Write the failing configuration test**

```python
# -*- coding: utf-8 -*-
r'''Tests for the SAE area-weighted temporal-spectrum workflow.'''

# System modules
from pathlib import Path

# External modules
from hydra import compose, initialize_config_dir

# Internal modules


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_spectrum_config_targets_only_main_sae() -> None:
    r'''The defaults use the main dictionary and one PNG figure.'''
    with initialize_config_dir(
            config_dir=str(PROJECT_ROOT / "configs"),
            version_base=None,
    ):
        cfg = compose(config_name="sae_spectrum")
    assert cfg.layer_index == 7
    assert cfg.sae_path.endswith("dict_m4096_k32/sae.pt")
    assert cfg.cache_path.endswith("layer7/train.npy")
    assert cfg.output_names.figure == "figure_sae_timescales.png"
    assert set(cfg.targets) == {
        "semidiurnal", "diurnal", "semiannual", "annual",
    }
    assert "unweighted" not in str(cfg).lower()
    assert not hasattr(cfg, "c1")
    assert not hasattr(cfg, "c2")
```

- [ ] **Step 2: Run the test and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -o addopts='' \
  tests/test_sae_temporal_spectrum.py::test_spectrum_config_targets_only_main_sae \
  -v
```

Expected: FAIL because `configs/sae_spectrum.yaml` is absent.

- [ ] **Step 3: Create the configuration**

```yaml
defaults:
  - hydra: default
  - _self_

layer_index: 7
cache_dir: data/sae/layer${layer_index}
dict_dir: ${cache_dir}/dict_m4096_k32
cache_path: ${cache_dir}/train.npy
meta_path: ${cache_dir}/train_meta.npz
sae_path: ${dict_dir}/sae.pt
out_dir: ${dict_dir}/spectrum

snapshots_per_batch: 16
spectrum_features_per_batch: 64
quantile_frequencies_per_batch: 512
sample_interval_hours: 6.0
period_min_days: 0.5
period_max_days: 1000.0
days_per_year: 365.2425
target_half_width_cycles_per_year: 0.05
background_bins_per_side: 20

targets:
  semidiurnal: 0.5
  diurnal: 1.0
  semiannual: 182.62125
  annual: 365.2425

output_names:
  series: area_weighted_series.npy
  scores: feature_timescale_scores.csv
  summary: spectrum_summary.npz
  figure: figure_sae_timescales.png

figure_width_mm: 89.0
figure_height_mm: 65.0
figure_dpi: 600
overwrite: false
device: null
logging_level: INFO
exp_name: "sae_spectrum_l${layer_index}"

hydra:
  run:
    dir: data/sae/runs/${exp_name}
```

- [ ] **Step 4: Run Step 2 again and verify GREEN**

Expected: PASS.

- [ ] **Step 5: Commit the configuration contract**

```bash
git add configs/sae_spectrum.yaml tests/test_sae_temporal_spectrum.py
git commit -m "test: define SAE spectrum configuration contract"
```

### Task 2: Validate cache metadata and cosine-latitude weighting

**Files:**
- Create: `scripts/sae_temporal_spectrum.py`
- Modify: `tests/test_sae_temporal_spectrum.py`

- [ ] **Step 1: Add failing validation tests**

```python
import numpy as np
import pytest

from scripts.sae_temporal_spectrum import (
    _area_weights,
    _validate_cache_metadata,
    _weighted_spatial_mean,
)


def test_area_weights_are_normalized_cosine_latitude() -> None:
    r'''Weights equal normalized cosine cell areas.'''
    actual = _area_weights(np.array([-60.0, 0.0, 60.0]))
    np.testing.assert_allclose(actual, [0.25, 0.5, 0.25])
    assert actual.sum() == pytest.approx(1.0)


def test_weighted_spatial_mean_matches_known_field() -> None:
    r'''Token activations reduce with supplied spatial weights.'''
    values = np.array(
        [[[1.0, 2.0], [3.0, 4.0], [5.0, 8.0]]]
    )
    actual = _weighted_spatial_mean(
        values, np.array([0.25, 0.5, 0.25])
    )
    np.testing.assert_allclose(actual, [[3.0, 4.5]])


@pytest.mark.parametrize(
    "times, message",
    [
        (np.array([0.0, 1.0, np.nan]), "finite"),
        (np.array([0.0, 1.0, 1.0]), "strictly increasing"),
        (np.array([0.0, 1.0, 3.0]), "gap"),
    ],
)
def test_cache_metadata_rejects_bad_times(
        times: np.ndarray,
        message: str,
) -> None:
    r'''Bad timestamp sequences fail before encoding.'''
    with pytest.raises(ValueError, match=message):
        _validate_cache_metadata(
            (3, 2, 4), times, np.array([-30.0, 30.0]), 4
        )


def test_cache_metadata_rejects_width_mismatch() -> None:
    r'''Cache input width must agree with the trained SAE.'''
    with pytest.raises(ValueError, match="n_input"):
        _validate_cache_metadata(
            (3, 2, 5), np.arange(3), np.array([-30.0, 30.0]), 4
        )
```

- [ ] **Step 2: Run the selected tests and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -o addopts='' tests/test_sae_temporal_spectrum.py \
  -k 'area_weights or weighted_spatial_mean or cache_metadata' -v
```

Expected: import failure because the script is absent.

- [ ] **Step 3: Create the script and implement the helpers**

Create the standard project header and grouped imports for `csv`, `logging`,
`os`, `dataclass`, `Path`, `Mapping`, `Sequence`, `hydra`, `numpy`, and
`DictConfig`. Define `main_logger`, then add:

```python
def _area_weights(token_lat_degrees: np.ndarray) -> np.ndarray:
    latitude = np.asarray(token_lat_degrees, dtype=np.float64)
    if latitude.ndim != 1 or not np.all(np.isfinite(latitude)):
        raise ValueError("Token latitudes must be a finite vector.")
    raw = np.cos(np.deg2rad(latitude))
    if not np.all(raw > 0.0):
        raise ValueError("All cosine-latitude weights must be positive.")
    weights = raw / raw.sum(dtype=np.float64)
    if not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=0.0):
        raise ValueError("Normalized latitude weights do not sum to one.")
    return weights


def _weighted_spatial_mean(
        activations: np.ndarray,
        weights: np.ndarray,
) -> np.ndarray:
    values = np.asarray(activations)
    weights = np.asarray(weights, dtype=np.float64)
    if values.ndim != 3 or weights.shape != (values.shape[1],):
        raise ValueError("Activations and weights have incompatible shapes.")
    return np.einsum("btf,t->bf", values, weights, dtype=np.float64)


def _validate_cache_metadata(
        cache_shape: Sequence[int],
        times: np.ndarray,
        token_lat: np.ndarray,
        n_input: int,
        gap_relative_tolerance: float = 0.05,
) -> None:
    if len(cache_shape) != 3:
        raise ValueError("Cache must have snapshot, token, and input axes.")
    n_snapshots, n_tokens, width = map(int, cache_shape)
    if width != int(n_input):
        raise ValueError(
            f"Cache width {width} does not match SAE n_input={n_input}."
        )
    if np.asarray(token_lat).shape != (n_tokens,):
        raise ValueError("Token-coordinate count does not match cache tokens.")
    times = np.asarray(times, dtype=np.float64)
    if times.shape != (n_snapshots,):
        raise ValueError("Timestamp count does not match cache snapshots.")
    if not np.all(np.isfinite(times)):
        raise ValueError("Timestamps must all be finite.")
    differences = np.diff(times)
    if not np.all(differences > 0.0):
        raise ValueError("Timestamps must be strictly increasing.")
    median_difference = float(np.median(differences))
    error = np.abs(differences - median_difference)
    if np.any(error > gap_relative_tolerance * median_difference):
        raise ValueError("Timestamp sequence contains a sampling gap.")
    _area_weights(token_lat)
```

Expand every source function above to a NumPy-style raw docstring with
parameter, return, and error documentation, and keep source lines below 80
characters.

- [ ] **Step 4: Run Step 2 again and verify GREEN**

Expected: all selected tests pass.

- [ ] **Step 5: Commit input validation**

```bash
git add scripts/sae_temporal_spectrum.py \
  tests/test_sae_temporal_spectrum.py
git commit -m "feat: validate SAE spectrum inputs"
```

### Task 3: Atomically encode the area-weighted feature series

**Files:**
- Modify: `scripts/sae_temporal_spectrum.py`
- Modify: `tests/test_sae_temporal_spectrum.py`

- [ ] **Step 1: Add failing streaming and overwrite tests**

```python
import torch

from scripts.sae_temporal_spectrum import (
    _encode_area_weighted_series,
    _output_paths,
    _refuse_existing_outputs,
)


class IdentityFeatureSAE(torch.nn.Module):
    r'''Tiny encoder exposing the production interface.'''

    def __init__(self) -> None:
        super().__init__()
        self.n_input = 2
        self.n_dict = 2

    def encode(
            self,
            values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r'''Return values unchanged.'''
        return values, values


def test_encode_writes_only_weighted_series(tmp_path: Path) -> None:
    r'''Streaming writes feature-by-time float32 output.'''
    cache = np.array(
        [
            [[1.0, 2.0], [3.0, 6.0]],
            [[5.0, 4.0], [1.0, 8.0]],
        ],
        dtype=np.float16,
    )
    output = tmp_path / "area_weighted_series.npy"
    _encode_area_weighted_series(
        IdentityFeatureSAE(), cache, np.array([0.25, 0.75]),
        torch.device("cpu"), 1, output,
    )
    actual = np.load(output)
    np.testing.assert_allclose(
        actual, np.array([[2.5, 2.0], [5.0, 7.0]])
    )
    assert actual.dtype == np.float32
    assert not list(tmp_path.glob("*unweighted*"))
    assert not list(tmp_path.glob("*.tmp.npy"))


def test_existing_output_requires_overwrite(tmp_path: Path) -> None:
    r'''A completed artifact prevents accidental replacement.'''
    paths = _output_paths(
        tmp_path,
        {
            "series": "area_weighted_series.npy",
            "scores": "feature_timescale_scores.csv",
            "summary": "spectrum_summary.npz",
            "figure": "figure_sae_timescales.png",
        },
    )
    paths["figure"].touch()
    with pytest.raises(FileExistsError, match="overwrite=true"):
        _refuse_existing_outputs(paths, overwrite=False)
```

- [ ] **Step 2: Run the selected tests and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -o addopts='' tests/test_sae_temporal_spectrum.py \
  -k 'encode_writes or existing_output' -v
```

Expected: missing-helper failures.

- [ ] **Step 3: Implement output paths, overwrite guard, and SAE loading**

```python
def _output_paths(
        out_dir: Path,
        names: Mapping[str, str],
) -> dict[str, Path]:
    required = {"series", "scores", "summary", "figure"}
    if set(names) != required:
        raise ValueError(f"Output names must be exactly {sorted(required)}.")
    paths = {key: Path(out_dir) / value for key, value in names.items()}
    if paths["figure"].suffix.lower() != ".png":
        raise ValueError("The figure output must use a .png suffix.")
    return paths


def _refuse_existing_outputs(
        paths: Mapping[str, Path],
        overwrite: bool,
) -> None:
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"Outputs already exist: {existing}; set overwrite=true."
        )


def _load_sae(path: Path, device: object) -> object:
    import torch
    from MyModel.interpret import TopKSAE

    payload = torch.load(path, map_location="cpu", weights_only=False)
    sae = TopKSAE(
        n_input=payload["n_input"], n_dict=payload["n_dict"],
        k=payload["k"], k_aux=payload["k_aux"],
        aux_alpha=payload["aux_alpha"],
    )
    sae.load_state_dict(payload["state_dict"])
    sae.eval().requires_grad_(False)
    return sae.to(device)
```

- [ ] **Step 4: Implement atomic weighted-only streaming**

```python
def _encode_area_weighted_series(
        sae: object,
        cache: np.ndarray,
        weights: np.ndarray,
        device: object,
        snapshots_per_batch: int,
        output_path: Path,
) -> None:
    import torch

    if snapshots_per_batch <= 0:
        raise ValueError("snapshots_per_batch must be positive.")
    n_snapshots, n_tokens, _ = cache.shape
    temporary = output_path.with_name(f".{output_path.name}.tmp.npy")
    if temporary.exists():
        temporary.unlink()
    series = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float32,
        shape=(sae.n_dict, n_snapshots),
    )
    token_weights = torch.as_tensor(
        weights, dtype=torch.float32, device=device
    )
    try:
        with torch.no_grad():
            for start in range(0, n_snapshots, snapshots_per_batch):
                stop = min(start + snapshots_per_batch, n_snapshots)
                chunk = np.asarray(cache[start:stop], dtype=np.float32)
                batch = torch.from_numpy(chunk).to(device)
                acts, _ = sae.encode(batch.reshape(-1, sae.n_input))
                acts = acts.reshape(stop - start, n_tokens, sae.n_dict)
                weighted = torch.einsum(
                    "btf,t->bf", acts, token_weights
                )
                values = weighted.T.float().cpu().numpy()
                if not np.all(np.isfinite(values)):
                    raise ValueError("Weighted series is non-finite.")
                series[:, start:stop] = values
        series.flush()
        del series
        os.replace(temporary, output_path)
    except BaseException:
        del series
        if temporary.exists():
            temporary.unlink()
        raise
```

Add full project-style raw docstrings to every source function.

- [ ] **Step 5: Run Step 2 again and verify GREEN**

Expected: both selected tests pass.

- [ ] **Step 6: Commit weighted encoding**

```bash
git add scripts/sae_temporal_spectrum.py \
  tests/test_sae_temporal_spectrum.py
git commit -m "feat: encode weighted SAE feature series"
```

### Task 4: Compute normalized full-record spectra and target scores

**Files:**
- Modify: `scripts/sae_temporal_spectrum.py`
- Modify: `tests/test_sae_temporal_spectrum.py`

- [ ] **Step 1: Add failing synthetic spectrum tests**

```python
from scripts.sae_temporal_spectrum import (
    _compute_normalized_spectra,
    _score_features,
    _validate_period_limits,
)


def _cosine(period_days: float, n_samples: int) -> np.ndarray:
    r'''Return a six-hourly cosine.'''
    days = np.arange(n_samples, dtype=np.float64) * 0.25
    return np.cos(2.0 * np.pi * days / period_days)


def test_four_synthetic_periods_are_recovered() -> None:
    r'''Dominant bins recover the four physical scales.'''
    n_samples = 4 * 365 * 4
    expected = np.array([0.5, 1.0, 182.5, 365.0])
    series = np.stack([_cosine(value, n_samples) for value in expected])
    result = _compute_normalized_spectra(
        series, 6.0, 0.5, 1000.0, features_per_batch=2
    )
    peaks = result.period_days[
        np.argmax(result.normalized_power, axis=1)
    ]
    np.testing.assert_allclose(peaks[:2], expected[:2], atol=1e-12)
    np.testing.assert_allclose(peaks[2:], expected[2:], rtol=0.01)
    assert result.nyquist_period_days == pytest.approx(0.5)


def test_full_resolvable_spectrum_sums_to_one() -> None:
    r'''All positive-frequency power is normalized per feature.'''
    result = _compute_normalized_spectra(
        np.stack([_cosine(1.0, 400), _cosine(25.0, 400)]),
        6.0, 0.5, 100.0, features_per_batch=1,
    )
    np.testing.assert_allclose(
        result.normalized_power.sum(axis=1), 1.0, atol=1e-6
    )


def test_constant_feature_is_excluded() -> None:
    r'''A constant feature receives no artificial spectrum.'''
    result = _compute_normalized_spectra(
        np.stack([np.ones(400), _cosine(1.0, 400)]),
        6.0, 0.5, 100.0, features_per_batch=2,
    )
    np.testing.assert_array_equal(result.valid_feature, [False, True])
    assert np.all(np.isnan(result.normalized_power[0]))


def test_annual_feature_selects_annual_target() -> None:
    r'''An annual signal ranks the annual named band first.'''
    n_samples = 4 * 365 * 4
    result = _compute_normalized_spectra(
        _cosine(365.0, n_samples)[None, :],
        6.0, 0.5, 1000.0, features_per_batch=1,
    )
    rows = _score_features(
        result,
        {
            "semidiurnal": 0.5, "diurnal": 1.0,
            "semiannual": 182.62125, "annual": 365.2425,
        },
        0.05, 365.2425, 20,
    )
    assert rows[0]["strongest_target"] == "annual"
    assert rows[0]["annual_peak_to_background"] > 1.0


def test_unresolvable_period_limit_raises() -> None:
    r'''The interval cannot extend beyond physical resolution.'''
    with pytest.raises(ValueError, match="resolvable"):
        _validate_period_limits(100, 6.0, 0.25, 25.0, [0.5, 1.0])
```

- [ ] **Step 2: Run the selected tests and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -o addopts='' tests/test_sae_temporal_spectrum.py \
  -k 'synthetic or resolvable_spectrum or constant_feature or \
  annual_feature or unresolvable' -v
```

Expected: missing-helper failures.

- [ ] **Step 3: Implement the result type and range validation**

```python
@dataclass(frozen=True)
class SpectrumResult:
    frequency_cycles_per_day: np.ndarray
    period_days: np.ndarray
    normalized_power: np.ndarray
    valid_feature: np.ndarray
    nyquist_period_days: float


def _validate_period_limits(
        n_samples: int,
        sample_interval_hours: float,
        period_min_days: float,
        period_max_days: float,
        target_periods: Sequence[float],
) -> None:
    interval = float(sample_interval_hours) / 24.0
    target = np.asarray(target_periods, dtype=np.float64)
    valid = (
        n_samples >= 3 and interval > 0.0
        and period_min_days >= 2.0 * interval
        and period_max_days <= n_samples * interval
        and period_min_days < period_max_days
        and np.all(np.isfinite(target))
        and np.all(target >= period_min_days)
        and np.all(target <= period_max_days)
    )
    if not valid:
        raise ValueError("Configured periods are outside the resolvable range.")
```

- [ ] **Step 4: Implement batched Hann-windowed periodograms**

```python
def _compute_normalized_spectra(
        series: np.ndarray,
        sample_interval_hours: float,
        period_min_days: float,
        period_max_days: float,
        features_per_batch: int,
) -> SpectrumResult:
    values = np.asarray(series)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("Feature series must be finite and two-dimensional.")
    n_features, n_samples = values.shape
    interval = sample_interval_hours / 24.0
    frequency = np.fft.rfftfreq(n_samples, d=interval)[1:]
    period = 1.0 / frequency
    retained = (period >= period_min_days) & (period <= period_max_days)
    output = np.full(
        (n_features, int(retained.sum())), np.nan, dtype=np.float32
    )
    valid = np.zeros(n_features, dtype=bool)
    window = np.hanning(n_samples)
    for start in range(0, n_features, features_per_batch):
        stop = min(start + features_per_batch, n_features)
        chunk = np.asarray(values[start:stop], dtype=np.float64)
        chunk -= chunk.mean(axis=1, keepdims=True)
        nonzero = np.sum(chunk * chunk, axis=1) > 0.0
        transformed = np.fft.rfft(
            chunk[nonzero] * window[None, :], axis=1
        )[:, 1:]
        power = np.abs(transformed) ** 2
        if n_samples % 2 == 0:
            power[:, :-1] *= 2.0
        else:
            power *= 2.0
        total = power.sum(axis=1, keepdims=True)
        usable = np.isfinite(total[:, 0]) & (total[:, 0] > 0.0)
        index = start + np.flatnonzero(nonzero)[usable]
        output[index] = (power[usable] / total[usable])[:, retained]
        valid[index] = True
    return SpectrumResult(
        frequency[retained], period[retained], output, valid,
        2.0 * interval,
    )
```

Before the loop, reject non-positive `features_per_batch`. This implementation
normalizes over every positive FFT frequency and only then selects
0.5–1000 days, matching the approved estimator order.

- [ ] **Step 5: Implement target-band and local-background scoring**

```python
def _target_indices(
        frequency: np.ndarray,
        period_days: float,
        half_width_cycles_per_year: float,
        days_per_year: float,
) -> np.ndarray:
    center = 1.0 / period_days
    half_width = half_width_cycles_per_year / days_per_year
    lower = max(0.0, center - half_width)
    upper = min(float(frequency.max()), center + half_width)
    return np.flatnonzero((frequency >= lower) & (frequency <= upper))


def _local_peak_ratio(
        frequency: np.ndarray,
        power: np.ndarray,
        band: np.ndarray,
        bins_per_side: int,
) -> float:
    order = np.argsort(frequency)
    positions = np.flatnonzero(np.isin(order, band))
    first, last = int(positions.min()), int(positions.max())
    background_positions = np.concatenate(
        [
            np.arange(max(0, first - bins_per_side), first),
            np.arange(last + 1, min(len(order), last + 1 + bins_per_side)),
        ]
    )
    background = power[order[background_positions]]
    background = background[np.isfinite(background) & (background > 0.0)]
    if background.size == 0:
        return float("nan")
    return float(power[band].max() / np.median(background))


def _score_features(
        result: SpectrumResult,
        targets: Mapping[str, float],
        half_width_cycles_per_year: float,
        days_per_year: float,
        background_bins_per_side: int,
) -> list[dict[str, object]]:
    bands = {
        name: _target_indices(
            result.frequency_cycles_per_day, period,
            half_width_cycles_per_year, days_per_year,
        )
        for name, period in targets.items()
    }
    if any(indices.size == 0 for indices in bands.values()):
        raise ValueError("At least one target band has no FFT bin.")
    rows = []
    for feature_index, is_valid in enumerate(result.valid_feature):
        row: dict[str, object] = {
            "feature_index": feature_index,
            "valid": bool(is_valid),
            "dominant_period_days": float("nan"),
            "dominant_normalized_power": float("nan"),
        }
        for name in targets:
            row[f"{name}_band_power"] = float("nan")
            row[f"{name}_peak_to_background"] = float("nan")
        row["strongest_target"] = ""
        if is_valid:
            power = result.normalized_power[feature_index]
            peak_index = int(np.argmax(power))
            row["dominant_period_days"] = float(
                result.period_days[peak_index]
            )
            row["dominant_normalized_power"] = float(power[peak_index])
            band_power = {}
            for name, indices in bands.items():
                band_power[name] = float(power[indices].sum())
                row[f"{name}_band_power"] = band_power[name]
                row[f"{name}_peak_to_background"] = _local_peak_ratio(
                    result.frequency_cycles_per_day, power, indices,
                    background_bins_per_side,
                )
            row["strongest_target"] = max(
                band_power, key=band_power.__getitem__
            )
        rows.append(row)
    return rows
```

The returned dictionaries have exactly this insertion order:

```text
feature_index, valid, dominant_period_days, dominant_normalized_power,
semidiurnal_band_power, semidiurnal_peak_to_background,
diurnal_band_power, diurnal_peak_to_background,
semiannual_band_power, semiannual_peak_to_background,
annual_band_power, annual_peak_to_background, strongest_target
```

Give these functions complete NumPy-style raw docstrings in the source.

- [ ] **Step 6: Run Step 2 again and verify GREEN**

Expected: all selected tests pass.

- [ ] **Step 7: Commit spectral analysis**

```bash
git add scripts/sae_temporal_spectrum.py \
  tests/test_sae_temporal_spectrum.py
git commit -m "feat: score SAE temporal power spectra"
```

### Task 5: Save auditable artifacts and render one PNG

**Files:**
- Modify: `scripts/sae_temporal_spectrum.py`
- Modify: `tests/test_sae_temporal_spectrum.py`

- [ ] **Step 1: Add failing artifact and figure tests**

```python
from scripts.sae_temporal_spectrum import (
    SpectrumResult,
    _plot_population_spectrum,
    _population_quantiles,
    _validate_spectrum_outputs,
    _write_scores_csv,
    _write_summary_npz,
)


def _small_spectrum_result() -> SpectrumResult:
    r'''Return two valid spectra and one excluded feature.'''
    frequency = np.array([2.0, 1.0, 0.01, 0.005, 0.0025])
    power = np.array(
        [
            [0.4, 0.2, 0.1, 0.2, 0.1],
            [0.2, 0.4, 0.2, 0.1, 0.1],
            [np.nan, np.nan, np.nan, np.nan, np.nan],
        ],
        dtype=np.float32,
    )
    return SpectrumResult(
        frequency, 1.0 / frequency, power,
        np.array([True, True, False]), 0.5,
    )


def test_population_quantiles_exclude_invalid_rows() -> None:
    r'''Quartiles are ordered and use only valid features.'''
    result = _small_spectrum_result()
    quantiles = _population_quantiles(result, frequencies_per_batch=2)
    assert np.all(quantiles["q25"] <= quantiles["median"])
    assert np.all(quantiles["median"] <= quantiles["q75"])


def test_output_validation_rejects_reversed_quantiles() -> None:
    r'''Invalid population ordering cannot be finalized.'''
    result = _small_spectrum_result()
    quantiles = _population_quantiles(result, frequencies_per_batch=2)
    quantiles["q25"][0] = quantiles["q75"][0] + 1.0
    with pytest.raises(ValueError, match="ordered"):
        _validate_spectrum_outputs(result, quantiles)


def test_summary_records_excluded_features(tmp_path: Path) -> None:
    r'''NPZ output records validity and fixed analysis definitions.'''
    result = _small_spectrum_result()
    path = tmp_path / "spectrum_summary.npz"
    _write_summary_npz(
        path, result,
        _population_quantiles(result, 2),
        {"annual": 365.2425},
        {
            "sample_interval_hours": 6.0,
            "source_cache_path": "cache.npy",
            "source_meta_path": "meta.npz",
            "source_sae_path": "sae.pt",
        },
        0.05,
    )
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["excluded_feature_indices"], [2])
        assert int(saved["n_valid_features"]) == 2
        assert str(saved["weight_definition"]) == "normalized_cos_latitude"
        assert str(saved["time_axis_definition"]) == "sample_order_fixed_dt"


def test_score_csv_has_fixed_columns_and_excluded_row(
        tmp_path: Path,
) -> None:
    r'''CSV output is flat, ordered, and retains invalid features.'''
    rows = [
        {
            "feature_index": 0,
            "valid": True,
            "dominant_period_days": 1.0,
            "dominant_normalized_power": 0.4,
            "semidiurnal_band_power": 0.2,
            "semidiurnal_peak_to_background": 2.0,
            "diurnal_band_power": 0.4,
            "diurnal_peak_to_background": 4.0,
            "semiannual_band_power": 0.1,
            "semiannual_peak_to_background": 1.0,
            "annual_band_power": 0.1,
            "annual_peak_to_background": 1.0,
            "strongest_target": "diurnal",
        },
        {
            "feature_index": 1,
            "valid": False,
            "dominant_period_days": float("nan"),
            "dominant_normalized_power": float("nan"),
            "semidiurnal_band_power": float("nan"),
            "semidiurnal_peak_to_background": float("nan"),
            "diurnal_band_power": float("nan"),
            "diurnal_peak_to_background": float("nan"),
            "semiannual_band_power": float("nan"),
            "semiannual_peak_to_background": float("nan"),
            "annual_band_power": float("nan"),
            "annual_peak_to_background": float("nan"),
            "strongest_target": "",
        },
    ]
    path = tmp_path / "feature_timescale_scores.csv"
    _write_scores_csv(path, rows)
    lines = path.read_text().splitlines()
    assert lines[0].split(",") == list(rows[0])
    assert len(lines) == 3


def test_plot_writes_png_only(tmp_path: Path) -> None:
    r'''Renderer writes a readable PNG and no vector side product.'''
    result = _small_spectrum_result()
    output = tmp_path / "figure_sae_timescales.png"
    _plot_population_spectrum(
        output, result, _population_quantiles(result, 2),
        {
            "semidiurnal": 0.5, "diurnal": 1.0,
            "semiannual": 182.62125, "annual": 365.2425,
        },
        89.0, 65.0, 100,
    )
    import matplotlib.image as mpimg
    assert mpimg.imread(output).ndim in (2, 3)
    assert not list(tmp_path.glob("*.pdf"))
    assert not list(tmp_path.glob("*.svg"))
    assert not list(tmp_path.glob("*.tif*"))
```

- [ ] **Step 2: Run selected tests and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -o addopts='' tests/test_sae_temporal_spectrum.py \
  -k 'population_quantiles or summary_records or plot_writes or csv' -v
```

Expected: missing-helper failures.

- [ ] **Step 3: Implement bounded population quantiles**

```python
def _population_quantiles(
        result: SpectrumResult,
        frequencies_per_batch: int,
) -> dict[str, np.ndarray]:
    valid_power = result.normalized_power[result.valid_feature]
    if valid_power.shape[0] == 0:
        raise ValueError("No temporally varying SAE features remain.")
    values = np.empty((3, valid_power.shape[1]), dtype=np.float64)
    for start in range(0, valid_power.shape[1], frequencies_per_batch):
        stop = min(start + frequencies_per_batch, valid_power.shape[1])
        values[:, start:stop] = np.quantile(
            np.asarray(valid_power[:, start:stop], dtype=np.float64),
            [0.25, 0.5, 0.75], axis=0,
        )
    return {"q25": values[0], "median": values[1], "q75": values[2]}


def _validate_spectrum_outputs(
        result: SpectrumResult,
        quantiles: Mapping[str, np.ndarray],
) -> None:
    expected = result.period_days.shape
    if result.frequency_cycles_per_day.shape != expected:
        raise ValueError("Frequency and period axes have different shapes.")
    if np.any(result.period_days <= 0.0):
        raise ValueError("All retained periods must be positive.")
    valid_power = result.normalized_power[result.valid_feature]
    if not np.all(np.isfinite(valid_power)) or np.any(valid_power < 0.0):
        raise ValueError("Valid normalized spectra must be finite and nonnegative.")
    q25 = np.asarray(quantiles["q25"])
    median = np.asarray(quantiles["median"])
    q75 = np.asarray(quantiles["q75"])
    if q25.shape != expected or median.shape != expected or q75.shape != expected:
        raise ValueError("Population curves do not match the period axis.")
    if not all(np.all(np.isfinite(item)) for item in (q25, median, q75)):
        raise ValueError("Population curves must be finite.")
    if np.any(q25 > median) or np.any(median > q75):
        raise ValueError("Population quantiles must be ordered.")
```

Validate a positive batch size and add full source docstrings.

- [ ] **Step 4: Implement atomic CSV and NPZ writers**

```python
def _write_scores_csv(
        path: Path,
        rows: Sequence[Mapping[str, object]],
) -> None:
    if not rows:
        raise ValueError("Feature score rows cannot be empty.")
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _write_summary_npz(
        path: Path,
        result: SpectrumResult,
        quantiles: Mapping[str, np.ndarray],
        targets: Mapping[str, float],
        metadata: Mapping[str, object],
        half_width_cycles_per_year: float,
) -> None:
    order = np.argsort(result.period_days)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        np.savez(
            handle,
            period_days=result.period_days[order],
            frequency_cycles_per_day=(
                result.frequency_cycles_per_day[order]
            ),
            power_q25=quantiles["q25"][order],
            power_median=quantiles["median"][order],
            power_q75=quantiles["q75"][order],
            target_names=np.asarray(list(targets)),
            target_period_days=np.asarray(list(targets.values())),
            target_frequency_cycles_per_day=(
                1.0 / np.asarray(list(targets.values()))
            ),
            target_half_width_cycles_per_year=np.float64(
                half_width_cycles_per_year
            ),
            n_features=np.int64(len(result.valid_feature)),
            n_valid_features=np.int64(result.valid_feature.sum()),
            excluded_feature_indices=np.flatnonzero(
                ~result.valid_feature
            ),
            sample_interval_hours=np.float64(
                metadata["sample_interval_hours"]
            ),
            nyquist_period_days=np.float64(
                result.nyquist_period_days
            ),
            source_cache_path=str(metadata["source_cache_path"]),
            source_meta_path=str(metadata["source_meta_path"]),
            source_sae_path=str(metadata["source_sae_path"]),
            weight_definition="normalized_cos_latitude",
            time_axis_definition="sample_order_fixed_dt",
        )
    os.replace(temporary, path)
```

Call `_validate_spectrum_outputs` at the beginning of the NPZ writer. Add
complete raw docstrings. These writers create no figure formats.

- [ ] **Step 5: Implement the one-panel PNG renderer**

```python
def _plot_population_spectrum(
        path: Path,
        result: SpectrumResult,
        quantiles: Mapping[str, np.ndarray],
        targets: Mapping[str, float],
        width_mm: float,
        height_mm: float,
        dpi: int,
) -> None:
    import matplotlib.pyplot as plt

    order = np.argsort(result.period_days)
    period = result.period_days[order]
    q25 = quantiles["q25"][order]
    median = quantiles["median"][order]
    q75 = quantiles["q75"][order]
    positive = np.concatenate([q25[q25 > 0.0], median[median > 0.0]])
    if positive.size == 0:
        raise ValueError("Population spectrum has no positive power.")
    floor = float(positive.min()) * 0.5
    labels = {
        "semidiurnal": "12 h\nNyquist", "diurnal": "24 h",
        "semiannual": "6 months", "annual": "1 year",
    }
    figure, axis = plt.subplots(
        figsize=(width_mm / 25.4, height_mm / 25.4)
    )
    axis.fill_between(
        period, np.maximum(q25, floor), np.maximum(q75, floor),
        color="#9ecae1", alpha=0.55, linewidth=0.0, label="25–75%",
    )
    axis.plot(
        period, np.maximum(median, floor), color="#08519c",
        linewidth=1.1, label="Median",
    )
    for name, target_period in targets.items():
        axis.axvline(
            target_period, color="#636363", linewidth=0.6,
            linestyle="--", alpha=0.65,
        )
        axis.text(
            target_period, 0.98, labels[name],
            transform=axis.get_xaxis_transform(), ha="left", va="top",
            fontsize=5.5, rotation=90,
        )
    axis.set(xscale="log", yscale="log", xlabel="Period (days)",
             ylabel="Normalized power")
    axis.set_xlim(float(period.min()), float(period.max()))
    axis.legend(frameon=False, fontsize=6.0, loc="lower left")
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=6.0, width=0.6)
    figure.tight_layout(pad=0.4)
    temporary = path.with_name(f".{path.name}.tmp.png")
    figure.savefig(
        temporary, dpi=dpi, format="png", facecolor="white",
        bbox_inches="tight",
    )
    plt.close(figure)
    os.replace(temporary, path)
```

Add the complete raw docstring. Do not call `savefig` for any other format.

- [ ] **Step 6: Run Step 2 again and verify GREEN**

Expected: artifact schema and PNG-only tests pass.

- [ ] **Step 7: Commit persistence and plotting**

```bash
git add scripts/sae_temporal_spectrum.py \
  tests/test_sae_temporal_spectrum.py
git commit -m "feat: export SAE spectrum artifacts and PNG"
```

### Task 6: Wire the Hydra workflow end to end

**Files:**
- Modify: `scripts/sae_temporal_spectrum.py`
- Modify: `tests/test_sae_temporal_spectrum.py`

- [ ] **Step 1: Add failing source and workflow smoke tests**

```python
from omegaconf import OmegaConf

from scripts.sae_temporal_spectrum import (
    _validate_source_paths,
    spectrum_task,
)


def test_missing_source_path_fails_first(tmp_path: Path) -> None:
    r'''Missing cache, metadata, or checkpoint fails preflight.'''
    with pytest.raises(FileNotFoundError, match="cache"):
        _validate_source_paths(
            tmp_path / "cache.npy",
            tmp_path / "meta.npz",
            tmp_path / "sae.pt",
        )


def test_spectrum_task_writes_exact_output_set(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    r'''Tiny end-to-end run writes the four approved artifacts.'''
    cache = np.zeros((400, 2, 2), dtype=np.float16)
    cache[:, :, 0] = _cosine(1.0, 400)[:, None]
    cache[:, :, 1] = _cosine(25.0, 400)[:, None]
    cache_path = tmp_path / "cache.npy"
    meta_path = tmp_path / "meta.npz"
    sae_path = tmp_path / "sae.pt"
    out_dir = tmp_path / "spectrum"
    np.save(cache_path, cache)
    np.savez(
        meta_path,
        times=np.arange(400, dtype=np.float64),
        token_lat=np.array([-30.0, 30.0]),
    )
    sae_path.touch()
    monkeypatch.setattr(
        "scripts.sae_temporal_spectrum._load_sae",
        lambda path, device: IdentityFeatureSAE(),
    )
    cfg = OmegaConf.create(
        {
            "cache_path": str(cache_path),
            "meta_path": str(meta_path),
            "sae_path": str(sae_path),
            "out_dir": str(out_dir),
            "snapshots_per_batch": 32,
            "spectrum_features_per_batch": 1,
            "quantile_frequencies_per_batch": 32,
            "sample_interval_hours": 6.0,
            "period_min_days": 0.5,
            "period_max_days": 100.0,
            "days_per_year": 365.2425,
            "target_half_width_cycles_per_year": 100.0,
            "background_bins_per_side": 2,
            "targets": {
                "semidiurnal": 0.5,
                "diurnal": 1.0,
                "semiannual": 20.0,
                "annual": 50.0,
            },
            "output_names": {
                "series": "area_weighted_series.npy",
                "scores": "feature_timescale_scores.csv",
                "summary": "spectrum_summary.npz",
                "figure": "figure_sae_timescales.png",
            },
            "figure_width_mm": 89.0,
            "figure_height_mm": 65.0,
            "figure_dpi": 80,
            "overwrite": False,
            "device": "cpu",
        }
    )
    spectrum_task(cfg)
    assert sorted(path.name for path in out_dir.iterdir()) == [
        "area_weighted_series.npy",
        "feature_timescale_scores.csv",
        "figure_sae_timescales.png",
        "spectrum_summary.npz",
    ]
```

- [ ] **Step 2: Run orchestration tests and verify RED**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -o addopts='' tests/test_sae_temporal_spectrum.py \
  -k 'source_paths or spectrum_task' -v
```

Expected: missing-helper failures.

- [ ] **Step 3: Implement preflight and orchestration**

```python
def _validate_source_paths(
        cache_path: Path,
        meta_path: Path,
        sae_path: Path,
) -> None:
    for label, path in (
        ("cache", cache_path),
        ("metadata", meta_path),
        ("SAE checkpoint", sae_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")


def spectrum_task(cfg: DictConfig) -> None:
    import torch

    cache_path = Path(cfg.cache_path)
    meta_path = Path(cfg.meta_path)
    sae_path = Path(cfg.sae_path)
    out_dir = Path(cfg.out_dir)
    names = {key: str(value) for key, value in cfg.output_names.items()}
    paths = _output_paths(out_dir, names)
    _validate_source_paths(cache_path, meta_path, sae_path)
    _refuse_existing_outputs(paths, bool(cfg.overwrite))
    device = torch.device(
        cfg.device if cfg.get("device", None) is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    cache = np.load(cache_path, mmap_mode="r")
    with np.load(meta_path) as metadata:
        times = np.asarray(metadata["times"], dtype=np.float64)
        token_lat = np.asarray(metadata["token_lat"], dtype=np.float64)
    sae = _load_sae(sae_path, device)
    _validate_cache_metadata(
        cache.shape, times, token_lat, sae.n_input
    )
    targets = {key: float(value) for key, value in cfg.targets.items()}
    _validate_period_limits(
        cache.shape[0], float(cfg.sample_interval_hours),
        float(cfg.period_min_days), float(cfg.period_max_days),
        list(targets.values()),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    _encode_area_weighted_series(
        sae, cache, _area_weights(token_lat), device,
        int(cfg.snapshots_per_batch), paths["series"],
    )
    series = np.load(paths["series"], mmap_mode="r")
    result = _compute_normalized_spectra(
        series, float(cfg.sample_interval_hours),
        float(cfg.period_min_days), float(cfg.period_max_days),
        int(cfg.spectrum_features_per_batch),
    )
    scores = _score_features(
        result, targets,
        float(cfg.target_half_width_cycles_per_year),
        float(cfg.days_per_year), int(cfg.background_bins_per_side),
    )
    quantiles = _population_quantiles(
        result, int(cfg.quantile_frequencies_per_batch)
    )
    _validate_spectrum_outputs(result, quantiles)
    _write_scores_csv(paths["scores"], scores)
    _write_summary_npz(
        paths["summary"], result, quantiles, targets,
        {
            "sample_interval_hours": float(cfg.sample_interval_hours),
            "source_cache_path": str(cache_path),
            "source_meta_path": str(meta_path),
            "source_sae_path": str(sae_path),
        },
        float(cfg.target_half_width_cycles_per_year),
    )
    _plot_population_spectrum(
        paths["figure"], result, quantiles, targets,
        float(cfg.figure_width_mm), float(cfg.figure_height_mm),
        int(cfg.figure_dpi),
    )
    main_logger.info(
        "Valid features: %d; excluded: %d",
        int(result.valid_feature.sum()),
        int((~result.valid_feature).sum()),
    )
    for path in paths.values():
        main_logger.info("Wrote %s", path)
```

Add full raw docstrings. The task uses sample order plus fixed `dt`; it never
decodes metadata as CF hours and never reads the atlas series.

- [ ] **Step 4: Add the Hydra entry point**

```python
@hydra.main(
    version_base=None,
    config_path="../configs/",
    config_name="sae_spectrum",
)
def main_spectrum(cfg: DictConfig) -> None:
    r'''Run the configured area-weighted SAE spectrum workflow.'''
    spectrum_task(cfg)


if __name__ == "__main__":
    main_spectrum()
```

- [ ] **Step 5: Run orchestration tests and verify GREEN**

Run Step 2 again. Expected: the smoke run creates exactly four outputs.

- [ ] **Step 6: Run the complete focused test file**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -o addopts='' tests/test_sae_temporal_spectrum.py -v
```

Expected: all tests pass.

- [ ] **Step 7: Commit the runnable workflow**

```bash
git add scripts/sae_temporal_spectrum.py \
  tests/test_sae_temporal_spectrum.py
git commit -m "feat: run SAE temporal spectrum workflow"
```

### Task 7: Verify and generate the real main-SAE outputs

**Files:**
- Verify: `configs/sae_spectrum.yaml`
- Verify: `scripts/sae_temporal_spectrum.py`
- Verify: `tests/test_sae_temporal_spectrum.py`
- Generate: `data/sae/layer7/dict_m4096_k32/spectrum/`

- [ ] **Step 1: Check syntax and line length**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m py_compile scripts/sae_temporal_spectrum.py \
  tests/test_sae_temporal_spectrum.py
awk 'length($0) >= 80 {print FNR ":" length($0) ":" $0}' \
  scripts/sae_temporal_spectrum.py tests/test_sae_temporal_spectrum.py
```

Expected: compilation succeeds and `awk` prints nothing.

- [ ] **Step 2: Run the repository coverage gate**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  -m pytest -q
```

Expected: all tests pass and total coverage is at least 99%.

- [ ] **Step 3: Run only the main-SAE analysis**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python \
  scripts/sae_temporal_spectrum.py
```

Expected: four artifacts are written under
`data/sae/layer7/dict_m4096_k32/spectrum/`.

- [ ] **Step 4: Validate real numerical outputs**

```bash
/cerea_raid/users/chaopeng.ji/miniconda3/envs/MyModel/bin/python - <<'PY'
from pathlib import Path
import numpy as np

root = Path("data/sae/layer7/dict_m4096_k32/spectrum")
expected = {
    "area_weighted_series.npy",
    "feature_timescale_scores.csv",
    "figure_sae_timescales.png",
    "spectrum_summary.npz",
}
assert {path.name for path in root.iterdir()} == expected
series = np.load(root / "area_weighted_series.npy", mmap_mode="r")
assert series.shape == (4096, 58439)
assert series.dtype == np.float32
with np.load(root / "spectrum_summary.npz") as summary:
    q25 = summary["power_q25"]
    median = summary["power_median"]
    q75 = summary["power_q75"]
    period = summary["period_days"]
    assert np.all(np.isfinite(q25))
    assert np.all(np.isfinite(median))
    assert np.all(np.isfinite(q75))
    assert np.all(q25 <= median)
    assert np.all(median <= q75)
    assert np.all(np.diff(period) > 0.0)
    assert float(period.min()) >= 0.5
    assert float(period.max()) <= 1000.0
assert (root / "figure_sae_timescales.png").stat().st_size > 0
assert not list(root.glob("*.pdf"))
assert not list(root.glob("*.svg"))
assert not list(root.glob("*.tif*"))
print("validated", series.shape, sorted(expected))
PY
```

Expected: prints `validated (4096, 58439)` and four filenames.

- [ ] **Step 5: Inspect the final PNG at original resolution**

Confirm the median, IQR, four target guides, log axes, and the 12-hour
Nyquist annotation are legible at 89 mm width. Confirm the caption or handoff
only claims that periodic structure is present; without C1, C2, or an
unweighted replication it must not claim that training uniquely created it.

- [ ] **Step 6: Check the final worktree without touching user files**

```bash
git diff --check
git status --short
```

Expected: no whitespace errors. The user-owned changes in
`scripts/run_feature_atlas_tmux.sh` and `scripts/run_sae_sweep_tmux.sh` may
remain, but this plan never stages or commits them.
