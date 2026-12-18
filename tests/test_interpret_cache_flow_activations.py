# -*- coding: utf-8 -*-
r'''Tests for MyModel/interpret/cache_flow_activations.py.

Runs the flow cache end to end on a tiny time-gated velocity network
with the model's 512 tokens and synthetic two-step snapshots: blocked
row layout against snapshots integrated one by one, metadata, the
strict SAE training contract, all three splits with their dtypes,
independence of the batch size, truncation, overwriting and the Hydra
entry point; plus the per-snapshot noise, step resolution, value checks
and error conditions.
'''

# System modules
import logging
from typing import Optional

# External modules
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

# Internal modules
from MyModel.interpret import cache_flow_activations as cfm
from MyModel.interpret.activation_data import SnapshotActivationBatchStream
from MyModel.interpret.flow_trajectory import (
    euler_trajectory,
    flow_condition_and_residual,
)
from MyModel.interpret.hooks import ActivationRecorder
from MyModel.interpret.train_sae import _validate_strict_cache_contract
from MyModel.modules.same_arch_flow_utils import broadcast_channel_stats


SEED = 19921225
N_CHANNELS = 3
N_STEPS = 3
N_FEATURES = 8
N_TOKENS = 512
LAYER = 1
NOISE_SEED = 3
N_TRAIN = 4
N_VAL = 5
N_TEST = 3
CLOSE = {"rtol": 1e-5, "atol": 1e-6}


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _TinyBlock(torch.nn.Module):
    r'''Residual block gated by the time embedding.'''

    def __init__(self, n_features: int, n_embedding: int) -> None:
        super().__init__()
        self.gate = torch.nn.Linear(n_embedding, n_features)
        self.mix = torch.nn.Linear(n_features, n_features)

    def forward(
            self,
            in_tensor: torch.Tensor,
            embedding: torch.Tensor,
    ) -> torch.Tensor:
        gate = self.gate(embedding).unsqueeze(1)
        return in_tensor + torch.tanh(self.mix(in_tensor) * gate)


class _TinyFlowNetwork(torch.nn.Module):
    r'''Velocity network on 2 x 2 patches: 512 tokens on 64 x 32.'''

    def __init__(
            self,
            n_features: int = N_FEATURES,
            n_embedding: int = 4,
    ) -> None:
        super().__init__()
        self.embed = torch.nn.Linear(1, n_embedding)
        self.tokenizer = torch.nn.Conv2d(
            2 * N_CHANNELS, n_features, kernel_size=2, stride=2,
        )
        self.blocks = torch.nn.ModuleList(
            [_TinyBlock(n_features, n_embedding) for _ in range(2)]
        )
        self.head = torch.nn.ConvTranspose2d(
            n_features, N_CHANNELS, kernel_size=2, stride=2,
        )

    def forward(
            self,
            in_tensor: torch.Tensor,
            pseudo_time: torch.Tensor,
    ) -> torch.Tensor:
        embedding = torch.sin(4.0 * self.embed(pseudo_time))
        tokens = self.tokenizer(in_tensor)
        batch, width, n_w, n_h = tokens.shape
        hidden = tokens.flatten(2).transpose(1, 2)
        for block in self.blocks:
            hidden = block(hidden, embedding)
        grid = hidden.transpose(1, 2).reshape(batch, width, n_w, n_h)
        return self.head(grid)


class _FlowModuleStub(torch.nn.Module):
    r'''Flow forecast module surface used by the cache.'''

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(SEED)
        self.network = _TinyFlowNetwork().eval()
        self.state_key = "truth"
        self.level_var_indices = (0,)
        self.surface_var_indices = (1,)
        self.level_count = 2
        self.surface_level_index = 0
        self.integration_steps = N_STEPS
        self.noise_std = 1.0
        self.epsilon = 1e-8
        self.register_buffer("in_mean", torch.tensor([0.1, -0.2, 0.3]))
        self.register_buffer("in_std", torch.tensor([1.5, 0.5, 2.0]))
        self.register_buffer("res_mean", torch.tensor([0.05, 0.0, -0.1]))
        self.register_buffer("res_std", torch.tensor([0.3, 0.7, 1.2]))

    def _normalize_input(self, tensor: torch.Tensor) -> torch.Tensor:
        mean = broadcast_channel_stats(self.in_mean, tensor)
        std = broadcast_channel_stats(self.in_std, tensor)
        return (tensor - mean) / (std + self.epsilon)


class _SnapshotDataset(torch.utils.data.Dataset):
    r'''Synthetic two-step samples on the model's 64 x 32 grid.'''

    def __init__(self, n_snapshots: int, offset: float = 0.0) -> None:
        generator = torch.Generator().manual_seed(SEED + n_snapshots)
        self.truth = torch.randn(
            n_snapshots, 2, 2, 2, 64, 32, generator=generator,
        )
        self.offset = float(offset)

    def __len__(self) -> int:
        return int(self.truth.shape[0])

    def __getitem__(self, index: int) -> dict:
        start = self.offset + 6.0 * float(index)
        return {
            "truth": self.truth[index],
            "time": torch.tensor(
                [start, start + 6.0], dtype=torch.float64,
            ),
        }


class _DataModuleStub:
    r'''Datamodule surface used by the cache, with a test store.'''

    def __init__(self, test_path: str) -> None:
        self._train_dataset = _SnapshotDataset(N_TRAIN)
        self._val_dataset = _SnapshotDataset(N_VAL, offset=1.0e5)
        self.test_path = test_path
        self.state_variables = ["truth"]
        self.forcing_variables = None
        self.auxiliary_path = None
        self.auxiliary_variables = None
        self.n_steps = 2
        self.n_step_size = 1
        self.stages = []

    def setup(self, stage: str) -> None:
        self.stages.append(stage)

    @staticmethod
    def dataset_class(path: str, **kwargs: object) -> _SnapshotDataset:
        return _SnapshotDataset(N_TEST, offset=2.0e5)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _make_cfg(out_dir: object, **overrides: object) -> object:
    r'''Return a resolved-looking cache configuration for the stubs.'''
    values = {
        "normalisation_mode": "sample_centered_unit_norm_online",
        "split": None,
        "splits": ["val"],
        "layer_index": LAYER,
        "out_dir": str(out_dir),
        "batch_size": 2,
        "num_workers": 0,
        "device": "cpu",
        "ckpt_path": "data/models/flow_stub/best.ckpt",
        "load_ema": True,
        "euler_steps": [0, -1],
        "noise_seed": NOISE_SEED,
        "log_every": 2,
        "n_max_snapshots": None,
        "cache_dtype": {"train": "float16", "val": "float32",
                        "test": "float32"},
        "data": {"_target_": "tests.stub.DataModule"},
    }
    values.update(overrides)
    return OmegaConf.create(values)


def _reference_rows(
        module: torch.nn.Module,
        dataset: _SnapshotDataset,
        steps: tuple,
        noise_seed: int = NOISE_SEED,
        n_snapshots: Optional[int] = None,
) -> np.ndarray:
    r'''Block-stacked activations, every snapshot integrated alone.'''
    n_snapshots = len(dataset) if n_snapshots is None else n_snapshots
    blocks = [[] for _ in steps]
    recorder = ActivationRecorder(module.network, layer_index=LAYER)
    with torch.inference_mode(), recorder:
        for index in range(n_snapshots):
            sample = dataset[index]
            cond_norm, _ = flow_condition_and_residual(
                module, sample["truth"][None],
            )
            noise = cfm.snapshot_noise(
                sample["time"][:1], cond_norm.shape[1:], noise_seed,
            )
            kept = {}

            def _keep(
                    step: int,
                    pseudo_time: torch.Tensor,
                    state: torch.Tensor,
            ) -> None:
                kept[step] = recorder.activations.clone()

            euler_trajectory(
                module.network, cond_norm, noise, N_STEPS,
                step_callback=_keep,
            )
            for block, step in enumerate(steps):
                blocks[block].append(kept[step][0].numpy())
    return np.concatenate([np.stack(rows) for rows in blocks])


def _load_meta(path: object) -> dict:
    r'''Return the arrays of a metadata file.'''
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


@pytest.fixture()
def patched(monkeypatch: pytest.MonkeyPatch, tmp_path: object) -> dict:
    r'''
    Replace config resolution, datamodule and model loading by stubs.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pytest fixture for attribute patching.
    tmp_path : pathlib.Path
        Pytest fixture providing a temporary directory.

    Returns
    -------
    dict
        The ``data_module``, the flow ``module`` and the ``out_dir``.
    '''
    test_store = tmp_path / "test.zarr"
    test_store.mkdir()
    data_module = _DataModuleStub(str(test_store))
    module = _FlowModuleStub()
    monkeypatch.setattr(cfm, "resolve_forecast_config", lambda cfg: cfg)
    monkeypatch.setattr(cfm, "instantiate", lambda node: data_module)
    monkeypatch.setattr(cfm, "_load_module", lambda cfg: module)
    return {
        "data_module": data_module,
        "module": module,
        "out_dir": tmp_path / "cache",
    }


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestCacheFlowActivationsFunctional:
    r'''End-to-end tests of the flow activation cache.'''

    def test_task_writes_blocked_rows_of_single_trajectories(
            self,
            patched: dict,
    ) -> None:
        r'''Row b * N + i is snapshot i at step b, as integrated alone.'''
        cfm.flow_cache_task(_make_cfg(patched["out_dir"]))

        cache = np.load(patched["out_dir"] / "val.npy")
        expected = _reference_rows(
            patched["module"],
            patched["data_module"]._val_dataset,
            (0, N_STEPS - 1),
        )
        assert cache.shape == (2 * N_VAL, N_TOKENS, N_FEATURES)
        assert cache.dtype == np.float32
        np.testing.assert_allclose(cache, expected, **CLOSE)
        assert not np.allclose(cache[:N_VAL], cache[N_VAL:])

    def test_task_metadata_describes_every_row(
            self,
            patched: dict,
    ) -> None:
        r'''Metadata holds strict keys and per-row step, time, index.'''
        cfm.flow_cache_task(_make_cfg(patched["out_dir"]))

        meta = _load_meta(patched["out_dir"] / "val_meta.npz")
        cache = np.load(patched["out_dir"] / "val.npy")
        times = 1.0e5 + 6.0 * np.arange(N_VAL)
        assert str(meta["normalisation_mode"]) == (
            "sample_centered_unit_norm_online"
        )
        assert str(meta["cache_values"]) == "raw"
        assert str(meta["cache_dtype"]) == "float32"
        assert str(meta["model_kind"]) == "flow"
        assert str(meta["split"]) == "val"
        assert str(meta["noise_rule"]) == cfm.NOISE_RULE
        assert bool(meta["load_ema"])
        np.testing.assert_array_equal(meta["mean"], np.zeros(N_FEATURES))
        assert float(meta["scale"]) == 1.0
        assert int(meta["layer_index"]) == LAYER
        assert int(meta["n_snapshots"]) == 2 * N_VAL
        assert int(meta["n_dataset_snapshots"]) == N_VAL
        assert int(meta["integration_steps"]) == N_STEPS
        assert int(meta["noise_seed"]) == NOISE_SEED
        assert float(meta["noise_variance"]) == pytest.approx(1.0)
        np.testing.assert_allclose(meta["times"], np.tile(times, 2))
        np.testing.assert_array_equal(
            meta["euler_step"], np.repeat([0, N_STEPS - 1], N_VAL),
        )
        np.testing.assert_allclose(
            meta["pseudo_time"], np.repeat([0.0, 2.0 / 3.0], N_VAL),
        )
        np.testing.assert_array_equal(
            meta["dataset_index"], np.tile(np.arange(N_VAL), 2),
        )
        np.testing.assert_array_equal(
            meta["cached_euler_steps"], [0, N_STEPS - 1],
        )
        np.testing.assert_allclose(
            meta["cached_pseudo_times"], [0.0, 2.0 / 3.0],
        )
        assert float(meta["cache_max_abs"]) == pytest.approx(
            float(np.abs(cache).max()),
        )
        assert meta["token_lon"].shape == (N_TOKENS,)

    def test_cache_meets_strict_sae_training_contract(
            self,
            patched: dict,
    ) -> None:
        r'''The SAE trainer accepts and streams the cache row by row.'''
        cfm.flow_cache_task(_make_cfg(patched["out_dir"]))
        path = patched["out_dir"] / "val.npy"

        _validate_strict_cache_contract(
            path, patched["out_dir"] / "val_meta.npz",
        )
        stream = SnapshotActivationBatchStream(
            str(path), batch_size=128, shuffle=False,
        )
        batches = list(stream)

        assert stream.n_snapshots == 2 * N_VAL
        assert len(batches) == 2 * N_VAL * N_TOKENS // 128
        assert batches[0].shape == (128, N_FEATURES)

    def test_task_caches_all_splits_with_their_dtypes(
            self,
            patched: dict,
    ) -> None:
        r'''train, val and test are cached in one run, each as set.'''
        cfg = _make_cfg(
            patched["out_dir"],
            splits=["train", "val", "test"],
            cache_dtype={"train": "float16", "val": "float16",
                         "test": "float32"},
        )

        cfm.flow_cache_task(cfg)

        out_dir = patched["out_dir"]
        for split, n_rows, dtype in (
                ("train", N_TRAIN, np.float16),
                ("val", N_VAL, np.float16),
                ("test", N_TEST, np.float32),
        ):
            cache = np.load(out_dir / f"{split}.npy", mmap_mode="r")
            meta = _load_meta(out_dir / f"{split}_meta.npz")
            assert cache.shape == (2 * n_rows, N_TOKENS, N_FEATURES)
            assert cache.dtype == dtype
            assert str(meta["split"]) == split
        assert patched["data_module"].stages == ["fit"]
        test_meta = _load_meta(out_dir / "test_meta.npz")
        np.testing.assert_allclose(
            test_meta["times"][:N_TEST], 2.0e5 + 6.0 * np.arange(N_TEST),
        )

    def test_cache_does_not_depend_on_batch_size(
            self,
            patched: dict,
    ) -> None:
        r'''Batches of 1 and of 5 snapshots give the same cache.'''
        out_dir = patched["out_dir"]
        cfm.flow_cache_task(_make_cfg(out_dir / "one", batch_size=1))
        cfm.flow_cache_task(_make_cfg(out_dir / "all", batch_size=N_VAL))

        np.testing.assert_allclose(
            np.load(out_dir / "one" / "val.npy"),
            np.load(out_dir / "all" / "val.npy"),
            **CLOSE,
        )

    def test_n_max_snapshots_truncates_every_block(
            self,
            patched: dict,
    ) -> None:
        r'''A cap of 3 keeps the first 3 snapshots of each step block.'''
        cfm.flow_cache_task(_make_cfg(patched["out_dir"], n_max_snapshots=3))

        cache = np.load(patched["out_dir"] / "val.npy")
        meta = _load_meta(patched["out_dir"] / "val_meta.npz")
        expected = _reference_rows(
            patched["module"],
            patched["data_module"]._val_dataset,
            (0, N_STEPS - 1),
            n_snapshots=3,
        )
        assert cache.shape == (6, N_TOKENS, N_FEATURES)
        np.testing.assert_allclose(cache, expected, **CLOSE)
        np.testing.assert_array_equal(
            meta["dataset_index"], [0, 1, 2, 0, 1, 2],
        )

    def test_rerun_overwrites_cache_and_metadata(
            self,
            patched: dict,
    ) -> None:
        r'''A second run replaces the array and the metadata of a split.'''
        out_dir = patched["out_dir"]
        cfm.flow_cache_task(_make_cfg(out_dir))
        first = np.load(out_dir / "val.npy")

        cfm.flow_cache_task(_make_cfg(out_dir, noise_seed=NOISE_SEED + 1))

        second = np.load(out_dir / "val.npy")
        meta = _load_meta(out_dir / "val_meta.npz")
        assert int(meta["noise_seed"]) == NOISE_SEED + 1
        assert second.shape == first.shape
        assert not np.allclose(first[:N_VAL], second[:N_VAL])

    def test_main_flow_cache_runs_task_on_given_config(
            self,
            monkeypatch: pytest.MonkeyPatch,
            tmp_path: object,
    ) -> None:
        r'''The Hydra entry point hands a passed config to the task.'''
        received = []
        monkeypatch.setattr(cfm, "flow_cache_task", received.append)
        cfg = _make_cfg(tmp_path)

        cfm.main_flow_cache(cfg)

        assert received == [cfg]


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestCacheFlowActivationsUnittest:
    r'''Isolated tests of noise, step resolution and value checks.'''

    def test_snapshot_noise_seed_depends_on_seed_and_time(self) -> None:
        r'''The seed is fixed by (noise_seed, time) and within int64.'''
        seed = cfm.snapshot_noise_seed(1, 6.0)

        assert seed == cfm.snapshot_noise_seed(1, 6.0)
        assert seed != cfm.snapshot_noise_seed(1, 12.0)
        assert seed != cfm.snapshot_noise_seed(2, 6.0)
        assert 0 <= seed < 2 ** 63

    def test_snapshot_noise_draws_each_row_from_its_seed(self) -> None:
        r'''Row i is randn from a generator seeded for times[i].'''
        times = torch.tensor([0.0, 6.0], dtype=torch.float64)

        noise = cfm.snapshot_noise(times, (3, 4, 2), noise_seed=5)

        for row, value in enumerate(times.tolist()):
            generator = torch.Generator().manual_seed(
                cfm.snapshot_noise_seed(5, value)
            )
            torch.testing.assert_close(
                noise[row], torch.randn((3, 4, 2), generator=generator),
            )

    def test_snapshot_noise_is_independent_of_batching(self) -> None:
        r'''Noise of a batch is the rows drawn one batch at a time.'''
        times = [0.0, 6.0, 12.0]

        whole = cfm.snapshot_noise(times, (2, 3), noise_seed=1)
        parts = torch.cat([
            cfm.snapshot_noise(times[:1], (2, 3), noise_seed=1),
            cfm.snapshot_noise(times[1:], (2, 3), noise_seed=1),
        ])
        scaled = cfm.snapshot_noise(times, (2, 3), 1, noise_std=2.0)

        torch.testing.assert_close(whole, parts)
        torch.testing.assert_close(scaled, 2.0 * whole)
        assert whole.dtype == torch.float32

    def test_resolve_euler_steps_counts_negative_from_end(self) -> None:
        r'''[0, -1] of 25 steps resolves to the first and last call.'''
        assert cfm.resolve_euler_steps([0, -1], 25) == (0, 24)
        assert cfm.resolve_euler_steps([3], 25) == (3,)

    def test_flow_activations_keeps_requested_steps(self) -> None:
        r'''One output per requested step and the condition's times.'''
        module = _FlowModuleStub()
        dataset = _SnapshotDataset(2)
        batch = {
            "truth": dataset.truth,
            "time": torch.stack([dataset[i]["time"] for i in range(2)]),
        }
        recorder = ActivationRecorder(module.network, layer_index=LAYER)

        with torch.inference_mode(), recorder:
            acts, times = cfm._flow_activations(
                module, batch, recorder, torch.device("cpu"), (1,), 0,
            )

        assert len(acts) == 1
        assert acts[0].shape == (2, N_TOKENS, N_FEATURES)
        np.testing.assert_allclose(times.numpy(), [0.0, 6.0])

    def test_validate_raw_values_returns_peak(self) -> None:
        r'''The largest absolute value is returned for valid arrays.'''
        small = np.array([[1.0, -3.0]], dtype=np.float32)
        large = np.array([[2.0e5, -1.0]], dtype=np.float32)

        assert cfm._validate_raw_values(
            small, 0, np.dtype(np.float16),
        ) == pytest.approx(3.0)
        assert cfm._validate_raw_values(
            large, 0, np.dtype(np.float32),
        ) == pytest.approx(2.0e5)

    def test_validate_flow_module_accepts_flow_module(self) -> None:
        r'''A module with sampler attributes passes the flow check.'''
        cfm._validate_flow_module(_FlowModuleStub())


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestCacheFlowActivationsErrors:
    r'''Error conditions of the flow activation cache.'''

    def test_task_rejects_normalised_modes(
            self,
            patched: dict,
    ) -> None:
        r'''Only the strict online mode can be cached.'''
        cfg = _make_cfg(
            patched["out_dir"], normalisation_mode="centered_mean_norm",
        )

        with pytest.raises(ValueError, match="raw activations"):
            cfm.flow_cache_task(cfg)

    def test_task_rejects_deterministic_module(
            self,
            patched: dict,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A module without a flow sampler is refused.'''
        monkeypatch.setattr(
            cfm, "_load_module", lambda cfg: torch.nn.Module(),
        )

        with pytest.raises(TypeError, match="not a flow-matching"):
            cfm.flow_cache_task(_make_cfg(patched["out_dir"]))

    def test_task_requires_existing_test_store(
            self,
            patched: dict,
    ) -> None:
        r'''A missing test store fails before the model is loaded.'''
        patched["data_module"].test_path = str(
            patched["out_dir"] / "missing.zarr"
        )
        cfg = _make_cfg(patched["out_dir"], splits=["val", "test"])

        with pytest.raises(FileNotFoundError, match="Test store"):
            cfm.flow_cache_task(cfg)

    def test_task_rejects_empty_cache(
            self,
            patched: dict,
    ) -> None:
        r'''A cap of zero snapshots cannot produce a cache.'''
        cfg = _make_cfg(patched["out_dir"], n_max_snapshots=0)

        with pytest.raises(ValueError, match="empty activation cache"):
            cfm.flow_cache_task(cfg)

    def test_resolve_euler_steps_rejects_out_of_range(self) -> None:
        r'''Indices outside [-n, n) are refused.'''
        with pytest.raises(ValueError, match="outside"):
            cfm.resolve_euler_steps([25], 25)
        with pytest.raises(ValueError, match="outside"):
            cfm.resolve_euler_steps([-26], 25)

    def test_resolve_euler_steps_rejects_unordered_or_empty(self) -> None:
        r'''Empty, repeated or decreasing steps are refused.'''
        for steps in ([], [2, 0], [0, -25]):
            with pytest.raises(ValueError, match="strictly increasing"):
                cfm.resolve_euler_steps(steps, 25)

    def test_snapshot_noise_seed_rejects_bad_inputs(self) -> None:
        r'''Non-finite times and negative seeds are refused.'''
        for noise_seed, value in ((1, float("nan")), (1, float("inf")),
                                  (-1, 0.0)):
            with pytest.raises(ValueError, match="non-negative"):
                cfm.snapshot_noise_seed(noise_seed, value)

    def test_validate_raw_values_rejects_non_finite(self) -> None:
        r'''NaN activations are refused.'''
        values = np.array([[1.0, np.nan]], dtype=np.float32)

        with pytest.raises(ValueError, match="non-finite"):
            cfm._validate_raw_values(values, 4, np.dtype(np.float32))

    def test_validate_raw_values_rejects_float16_overflow(self) -> None:
        r'''Values beyond the float16 range are refused for float16.'''
        values = np.array([[1.0e5]], dtype=np.float32)

        with pytest.raises(ValueError, match="float16"):
            cfm._validate_raw_values(values, 0, np.dtype(np.float16))


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestCacheFlowActivationsEdgeCases:
    r'''Boundary conditions of the flow activation cache.'''

    def test_single_cached_step_writes_one_block(
            self,
            patched: dict,
    ) -> None:
        r'''Caching the last step only writes N rows of that step.'''
        cfm.flow_cache_task(_make_cfg(patched["out_dir"], euler_steps=[-1]))

        cache = np.load(patched["out_dir"] / "val.npy")
        meta = _load_meta(patched["out_dir"] / "val_meta.npz")
        expected = _reference_rows(
            patched["module"],
            patched["data_module"]._val_dataset,
            (N_STEPS - 1,),
        )
        assert cache.shape == (N_VAL, N_TOKENS, N_FEATURES)
        np.testing.assert_allclose(cache, expected, **CLOSE)
        np.testing.assert_array_equal(
            meta["euler_step"], [N_STEPS - 1] * N_VAL,
        )

    def test_progress_logged_every_log_every_batches(
            self,
            patched: dict,
            caplog: pytest.LogCaptureFixture,
    ) -> None:
        r'''Three batches with log_every=2 give one progress line.'''
        with caplog.at_level(logging.INFO, logger=cfm.__name__):
            cfm.flow_cache_task(_make_cfg(patched["out_dir"]))

        progress = [
            record for record in caplog.records
            if "Euler steps," in record.getMessage()
        ]
        assert len(progress) == 1
        assert "4 / 5 val snapshots" in progress[0].getMessage()


def test_fixed_noise_across_times_and_batches(patched, monkeypatch):
    captured = []
    integrate = cfm.euler_trajectory

    def record(network, cond, noise, *args, **kwargs):
        captured.append(noise.clone())
        return integrate(network, cond, noise, *args, **kwargs)

    monkeypatch.setattr(cfm, "euler_trajectory", record)
    out = patched["out_dir"]
    cfm.flow_cache_task(_make_cfg(out, fixed_noise=True, batch_size=2))
    assert len(captured) > 1
    noise = torch.cat(captured)
    field = torch.randn(noise.shape[1:], generator=torch.Generator().manual_seed(NOISE_SEED))
    assert torch.equal(noise, field.expand_as(noise))
    meta = _load_meta(out / "val_meta.npz")
    assert meta["fixed_noise"] and str(meta["noise_rule"]) == cfm.FIXED_NOISE_RULE
    assert len(np.unique(meta["times"])) == N_VAL
    assert not torch.equal(field, cfm.snapshot_noise([1], field.shape, NOISE_SEED + 1,
                                                     fixed_noise=True)[0])
