# -*- coding: utf-8 -*-
r'''Tests for multi-split strict caching and bf16-mixed SAE training.

One caching run writes every configured split, each in its own storage
dtype, overwriting earlier caches in place. Strict training runs its
steps under bfloat16 autocast while validation, TopK selection and the
stored parameters stay float32.
'''

# System modules
from pathlib import Path
from types import SimpleNamespace

# External modules
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

# Internal modules
import MyModel.interpret as interpret
import MyModel.interpret.cache_activations as cache_module
import MyModel.interpret.train_sae as train_module
from MyModel.interpret import (
    SnapshotActivationBatchStream,
    TopKSAE,
    initialise_sae,
)


STRICT = "sample_centered_unit_norm_online"
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
N_TOKENS = 3
N_FEATURES = 8


# -----------------------------------------------------------
# Helper classes
# -----------------------------------------------------------

class _RecorderStub:
    r'''Stand-in for ActivationRecorder on a fake network.'''

    def __init__(self, network: object, layer_index: int,
                 keep_on_cpu: bool) -> None:
        self.layer_index = layer_index


class _ModuleStub:
    r'''Frozen forecast module stub exposing a network.'''

    network = object()

    def to(self, device: object) -> "_ModuleStub":
        return self


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

@pytest.fixture(autouse=True)
def _restore_grad_mode() -> object:
    r'''Undo cache_task's global torch.set_grad_enabled(False).'''
    enabled = torch.is_grad_enabled()
    yield
    torch.set_grad_enabled(enabled)


def _make_items(n_items: int, scale: float = 1.0) -> list:
    r'''Build dataset items with tagged hidden states and times.'''
    rng = np.random.default_rng(seed=19921225)
    items = []
    for index in range(n_items):
        hidden = rng.normal(size=(N_TOKENS, N_FEATURES)) * scale + 5.0
        items.append({
            "hidden": torch.as_tensor(hidden, dtype=torch.float32),
            "time": torch.tensor([float(index), float(index) + 1.0]),
        })
    return items


def _make_cfg(tmp_path: Path, **overrides: object) -> object:
    r'''Build a strict caching configuration for stubbed runs.'''
    values = {
        "normalisation_mode": STRICT,
        "split": None,
        "splits": ["train", "val", "test"],
        "cache_dtype": {
            "train": "float16", "val": "float16", "test": "float32",
        },
        "out_dir": str(tmp_path / "cache"),
        "layer_index": 0,
        "batch_size": 2,
        "num_workers": 0,
        "device": "cpu",
        "seed": None,
        "stats_from": "auto",
        "n_max_snapshots": None,
        "data": {"_target_": "unused"},
        "network": {},
        "inference_module": {"_target_": "unused"},
    }
    values.update(overrides)
    return OmegaConf.create(values)


def _make_data_module(tmp_path: Path, items: list) -> object:
    r'''Build a datamodule stub with train, val and test splits.'''
    test_store = tmp_path / "test.zarr"
    test_store.mkdir(exist_ok=True)
    return SimpleNamespace(
        setup=lambda stage: None,
        _train_dataset=items,
        _val_dataset=items[:2],
        test_path=str(test_store),
        dataset_class=lambda path, **kwargs: items[:3],
        state_variables=None,
        forcing_variables=None,
        auxiliary_path=None,
        auxiliary_variables=None,
        n_steps=2,
        n_step_size=1,
    )


def _patch_pipeline(
        monkeypatch: pytest.MonkeyPatch,
        data_module: object,
) -> None:
    r'''Replace config resolution, model loading and the forward pass.'''
    import hydra.utils

    import MyModel.forecast.training_config as training_config

    monkeypatch.setattr(
        training_config, "resolve_forecast_config", lambda cfg: cfg,
    )
    monkeypatch.setattr(
        hydra.utils, "instantiate", lambda cfg: data_module,
    )
    monkeypatch.setattr(
        cache_module, "_load_module", lambda cfg: _ModuleStub(),
    )
    monkeypatch.setattr(interpret, "ActivationRecorder", _RecorderStub)
    monkeypatch.setattr(
        interpret, "resolve_transformer_blocks", lambda network: [0],
    )
    monkeypatch.setattr(
        cache_module,
        "_forward_activations",
        lambda module, batch, recorder, device: batch["hidden"],
    )


def _write_strict_split(
        directory: Path,
        split: str,
        dtype: object,
        generator: torch.Generator,
) -> None:
    r'''Write one small strict cache split and its metadata.'''
    values = torch.randn(4, 2, 4, generator=generator) * 10 + 50
    np.save(directory / f"{split}.npy", values.numpy().astype(dtype))
    np.savez(
        directory / f"{split}_meta.npz",
        mean=np.zeros(4, dtype=np.float32),
        scale=np.float64(1.0),
        normalisation_mode=np.asarray(STRICT),
        cache_values=np.asarray("raw"),
        cache_dtype=np.asarray(np.dtype(dtype).name),
    )


def _compose_small_strict_training(cache_dir: Path) -> object:
    r'''Compose the strict preset scaled down for a CPU run.'''
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        cfg = compose(config_name="sae/sae_train_graphcast_strict")
    cfg.cache_dir = str(cache_dir)
    cfg.sae.n_input = 4
    cfg.sae.n_dict = 8
    cfg.sae.k = 2
    cfg.sae.k_aux = 4
    cfg.sae.dead_after_samples = 4
    cfg.batch_size = 2
    cfg.total_steps = 3
    cfg.warmup_steps = 1
    cfg.val_every = 1
    cfg.val_batches = 1
    cfg.log_every = 1
    cfg.num_workers = 0
    cfg.use_logger = False
    cfg.device = "cpu"
    return cfg


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestStrictCacheFunctional:
    r'''One caching run writes and overwrites every split.'''

    def test_one_run_writes_three_splits_with_their_dtypes(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''train/val are float16 and test float32, all from one run.'''
        items = _make_items(4)
        _patch_pipeline(monkeypatch, _make_data_module(tmp_path, items))
        cfg = _make_cfg(tmp_path)

        cache_module.cache_task(cfg)

        out_dir = Path(cfg.out_dir)
        expected = {"train": (4, "float16"), "val": (2, "float16"),
                    "test": (3, "float32")}
        for split, (n_snapshots, dtype) in expected.items():
            array = np.load(out_dir / f"{split}.npy")
            assert array.dtype == np.dtype(dtype)
            assert array.shape == (n_snapshots, N_TOKENS, N_FEATURES)
            with np.load(out_dir / f"{split}_meta.npz") as meta:
                assert str(meta["cache_dtype"]) == dtype
                assert str(meta["cache_values"]) == "raw"
                assert str(meta["split"]) == split
                assert float(meta["cache_max_abs"]) > 0.0
            raw = torch.stack(
                [item["hidden"] for item in items[:n_snapshots]]
            ).numpy()
            np.testing.assert_allclose(
                array.astype(np.float32), raw, rtol=1e-3, atol=1e-2,
            )

    def test_rerun_overwrites_float32_cache_in_place(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''An existing float32 train cache is replaced by float16.'''
        items = _make_items(4)
        _patch_pipeline(monkeypatch, _make_data_module(tmp_path, items))
        out_dir = tmp_path / "cache"
        out_dir.mkdir()
        (out_dir / "dict_m8_k2").mkdir()
        np.save(out_dir / "train.npy", np.zeros((9, 1, 1), np.float32))
        np.savez(
            out_dir / "train_meta.npz",
            normalisation_mode=np.asarray(STRICT),
            cache_dtype=np.asarray("float32"),
        )
        cfg = _make_cfg(tmp_path, splits=["train"])

        cache_module.cache_task(cfg)

        array = np.load(out_dir / "train.npy")
        assert array.dtype == np.float16
        assert array.shape == (4, N_TOKENS, N_FEATURES)
        with np.load(out_dir / "train_meta.npz") as meta:
            assert str(meta["cache_dtype"]) == "float16"

    @pytest.mark.parametrize(
        "mode", ["centered_mean_norm", "sample_centered_unit_norm"],
    )
    def test_normalised_modes_cache_float16_in_one_run(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            mode: str,
    ) -> None:
        r'''Normalised modes still write float16, train first.'''
        _patch_pipeline(
            monkeypatch, _make_data_module(tmp_path, _make_items(4)),
        )
        cfg = _make_cfg(
            tmp_path,
            normalisation_mode=mode,
            splits=["val", "train"],
            cache_dtype=None,
        )

        cache_module.cache_task(cfg)

        out_dir = Path(cfg.out_dir)
        for split in ("train", "val"):
            assert np.load(out_dir / f"{split}.npy").dtype == np.float16
            with np.load(out_dir / f"{split}_meta.npz") as meta:
                assert str(meta["cache_dtype"]) == "float16"
                assert str(meta["cache_values"]) == "normalised"
                assert "cache_max_abs" not in meta.files
                assert (
                    "sample_mean_path" in meta.files
                ) == (mode == "sample_centered_unit_norm")

    def test_bf16_strict_training_on_float16_cache(
            self,
            tmp_path: Path,
    ) -> None:
        r'''The strict preset trains under bf16 on float16 caches.'''
        generator = torch.Generator().manual_seed(29)
        _write_strict_split(tmp_path, "train", np.float16, generator)
        _write_strict_split(tmp_path, "val", np.float16, generator)
        cfg = _compose_small_strict_training(tmp_path)

        train_module.train_task(cfg)

        for name in ("sae.pt", "sae_best.pt"):
            payload = torch.load(
                Path(cfg.out_dir) / name,
                map_location="cpu",
                weights_only=False,
            )
            assert payload["precision"] == "bf16-mixed"
            assert payload["cache_dtype"] == "float16"
            assert all(
                value.dtype != torch.bfloat16
                for value in payload["state_dict"].values()
            )
            assert payload["state_dict"]["w_dec"].dtype == torch.float32


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestStrictCacheUnittest:
    r'''Split resolution, dtype selection and training precision.'''

    def test_explicit_split_caches_only_that_split(self) -> None:
        r'''split=<name> wins over the splits list.'''
        cfg = OmegaConf.create({
            "normalisation_mode": STRICT,
            "split": "val",
            "splits": ["train", "val", "test"],
        })

        assert cache_module._resolve_splits(cfg) == ["val"]

    def test_statistics_modes_cache_train_first(self) -> None:
        r'''Modes reusing train statistics process train first.'''
        cfg = OmegaConf.create({
            "normalisation_mode": "centered_mean_norm",
            "split": None,
            "splits": ["test", "val", "train"],
        })

        assert cache_module._resolve_splits(cfg) == [
            "train", "test", "val",
        ]

    def test_strict_mode_keeps_configured_order(self) -> None:
        r'''Strict caching needs no statistics, so order is kept.'''
        cfg = OmegaConf.create({
            "normalisation_mode": STRICT,
            "splits": ["test", "train"],
        })

        assert cache_module._resolve_splits(cfg) == ["test", "train"]

    def test_cache_dtype_defaults(self) -> None:
        r'''Strict defaults to float32; normalised modes are float16.'''
        strict = OmegaConf.create({"normalisation_mode": STRICT})
        legacy = OmegaConf.create({"normalisation_mode": "uncentered_rms"})

        assert cache_module._cache_dtype(strict, "train") == "float32"
        assert cache_module._cache_dtype(legacy, "train") == "float16"

    def test_cache_dtype_accepts_single_name(self) -> None:
        r'''A single dtype name applies to every split.'''
        cfg = OmegaConf.create({
            "normalisation_mode": STRICT, "cache_dtype": "float16",
        })

        assert cache_module._cache_dtype(cfg, "test") == "float16"

    def test_cache_activations_without_stats_defaults_to_float32(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''The stats mapping is optional; unset strict dtype is float32.'''
        items = _make_items(2)
        cfg = OmegaConf.create({"normalisation_mode": STRICT})
        loader = torch.utils.data.DataLoader(items, batch_size=2)
        monkeypatch.setattr(
            cache_module,
            "_forward_activations",
            lambda module, batch, recorder, device: batch["hidden"],
        )

        n_cached, _ = cache_module._cache_activations(
            cfg, None, loader, None, "cpu", None, 1.0,
            str(tmp_path / "train.npy"),
        )

        assert n_cached == 2
        assert np.load(tmp_path / "train.npy").dtype == np.float32

    def test_in_memory_stream_matches_memory_map(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Reading the cache into RAM yields the same batches.'''
        path = tmp_path / "train.npy"
        values = np.arange(3 * 4 * 2, dtype=np.float16).reshape(3, 4, 2)
        np.save(path, values)

        mapped = list(SnapshotActivationBatchStream(
            str(path), batch_size=3, seed=5,
        ))
        loaded = SnapshotActivationBatchStream(
            str(path), batch_size=3, seed=5, in_memory=True,
        )

        assert isinstance(loaded._array, np.ndarray)
        assert not isinstance(loaded._array, np.memmap)
        for expected, actual in zip(mapped, loaded):
            assert actual.dtype == torch.float32
            torch.testing.assert_close(actual, expected)

    def test_bf16_autocast_keeps_topk_inputs_float32(self) -> None:
        r'''Pre-activations leave the bf16 matmul as float32.'''
        sae = TopKSAE(
            n_input=4, n_dict=6, k=2, k_aux=3, encoder_bias=False,
            unit_norm_decoder=True, normalisation_mode=STRICT,
        )
        initialise_sae(sae, torch.Generator().manual_seed(4))
        raw = torch.randn(5, 4) * 30 + 100

        with train_module._autocast_context(
                "bf16-mixed", torch.device("cpu"),
        ):
            acts, dense = sae.encode(raw)

        assert dense.dtype == torch.float32
        assert acts.dtype == torch.float32

    def test_float32_precision_has_no_autocast(self) -> None:
        r'''32-true leaves matmuls in float32.'''
        with train_module._autocast_context(
                "32-true", torch.device("cpu"),
        ):
            product = torch.ones(2, 2) @ torch.ones(2, 2)

        assert product.dtype == torch.float32


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestStrictCacheErrors:
    r'''Invalid splits, dtypes, precisions and values are refused.'''

    @pytest.mark.parametrize(
        ("split", "splits", "message"),
        [
            (None, [], "Set split"),
            (None, ["train", "eval"], "Unknown split"),
            (None, ["train", "train"], "duplicates"),
        ],
    )
    def test_resolve_splits_rejects_bad_lists(
            self, split: object, splits: list, message: str,
    ) -> None:
        r'''Empty, unknown and repeated splits are refused.'''
        cfg = OmegaConf.create({
            "normalisation_mode": STRICT, "split": split,
            "splits": splits,
        })

        with pytest.raises(ValueError, match=message):
            cache_module._resolve_splits(cfg)

    def test_normalised_modes_reject_float32_storage(self) -> None:
        r'''cache_dtype applies only to raw strict caches.'''
        cfg = OmegaConf.create({
            "normalisation_mode": "centered_mean_norm",
            "cache_dtype": {"train": "float32"},
        })

        with pytest.raises(ValueError, match="applies only to"):
            cache_module._cache_dtype(cfg, "train")

    def test_strict_rejects_unknown_dtype(self) -> None:
        r'''Only float32 and float16 raw caches are supported.'''
        cfg = OmegaConf.create({
            "normalisation_mode": STRICT, "cache_dtype": "bfloat16",
        })

        with pytest.raises(ValueError, match="must be one of"):
            cache_module._cache_dtype(cfg, "train")

    @pytest.mark.parametrize(
        ("scale", "value", "message"),
        [
            (1.0e5, None, "beyond float16"),
            (1.0, float("nan"), "non-finite"),
        ],
    )
    def test_float16_cache_refuses_unrepresentable_values(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            scale: float,
            value: object,
            message: str,
    ) -> None:
        r'''Overflowing or non-finite activations are never stored.'''
        items = _make_items(2, scale=scale)
        if value is not None:
            items[1]["hidden"][0, 0] = value
        monkeypatch.setattr(
            cache_module,
            "_forward_activations",
            lambda module, batch, recorder, device: batch["hidden"],
        )
        cfg = OmegaConf.create({
            "normalisation_mode": STRICT,
            "split": "train",
            "cache_dtype": {"train": "float16"},
        })
        loader = torch.utils.data.DataLoader(items, batch_size=2)

        with pytest.raises(ValueError, match=message):
            cache_module._cache_activations(
                cfg, None, loader, None, "cpu", None, 1.0,
                str(tmp_path / "train.npy"),
            )

    def test_cache_task_requires_test_store_before_caching(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''A missing test store fails before any split is written.'''
        data_module = _make_data_module(tmp_path, _make_items(2))
        data_module.test_path = str(tmp_path / "missing.zarr")
        _patch_pipeline(monkeypatch, data_module)
        cfg = _make_cfg(tmp_path)

        with pytest.raises(FileNotFoundError, match="Test store"):
            cache_module.cache_task(cfg)
        assert not (Path(cfg.out_dir) / "train.npy").exists()

    def test_unknown_precision_is_refused(self) -> None:
        r'''Only 32-true and bf16-mixed are supported.'''
        with pytest.raises(ValueError, match="precision must be"):
            train_module._autocast_context("16-mixed", torch.device("cpu"))
