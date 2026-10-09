#!/bin/env python
# -*- coding: utf-8 -*-
r'''Strict GraphCast-style SAE regressions.'''

from pathlib import Path

from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

from MyModel.interpret import TopKSAE, estimate_sae_loss, initialise_sae


STRICT_MODE = "sample_centered_unit_norm_online"
CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _strict_sae() -> TopKSAE:
    sae = TopKSAE(
        n_input=4, n_dict=6, k=2, k_aux=3,
        encoder_bias=False, unit_norm_decoder=True,
        dead_after_samples=3_000_000,
        normalisation_mode=STRICT_MODE,
    )
    initialise_sae(sae, torch.Generator().manual_seed(4))
    return sae


def _tagged_cache(path: Path, n_snapshots: int = 3,
                  n_tokens: int = 8) -> np.ndarray:
    values = np.empty((n_snapshots, n_tokens, 2), dtype=np.float32)
    for snapshot in range(n_snapshots):
        for token in range(n_tokens):
            values[snapshot, token] = (snapshot, token)
    np.save(path, values)
    return values


def test_strict_presets_are_isolated_and_keep_approved_schedule() -> None:
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        cache = compose(config_name="sae/sae_cache_graphcast_strict")
        train = compose(config_name="sae/sae_train_graphcast_strict")
        existing = compose(config_name="sae/sae_train_graphcast")

    expected = "data/sae/layer7_graphcast_strict"
    assert cache.out_dir == train.cache_dir == expected
    assert cache.normalisation_mode == train.normalisation_mode == STRICT_MODE
    assert train.batch_size == 128
    assert train.total_steps == 50_000
    assert train.warmup_steps == 5_000
    assert train.sae.dead_after_samples == 3_000_000
    assert not train.sae.encoder_bias
    assert train.sae.unit_norm_decoder
    assert not train.in_memory
    assert train.precision == "bf16-mixed"
    assert list(cache.splits) == ["train", "val", "test"]
    assert cache.split is None
    assert OmegaConf.to_container(cache.cache_dtype) == {
        "train": "float16", "val": "float16", "test": "float32",
    }
    assert existing.cache_dir == "data/sae/layer7_graphcast"
    assert existing.precision == "32-true"


def test_strict_cache_writes_raw_float32_without_sidecars(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from MyModel.interpret import cache_activations as cache_module

    raw = torch.randn(2, 3, 8)
    batches = [{"hidden": raw, "time": torch.tensor([[0, 1], [2, 3]])}]

    class Loader:
        dataset = [0, 1]

        def __iter__(self):
            return iter(batches)

    monkeypatch.setattr(
        cache_module, "_forward_activations",
        lambda module, batch, recorder, device: batch["hidden"],
    )
    cfg = OmegaConf.create({"normalisation_mode": STRICT_MODE, "split": "train"})
    mean, scale = cache_module._resolve_stats(
        cfg, None, Loader(), None, "cpu", tmp_path,
    )
    path = tmp_path / "train.npy"
    cache_module._cache_activations(
        cfg, None, Loader(), None, "cpu", mean, scale, str(path),
    )

    cached = np.load(path)
    assert cached.dtype == np.float32
    np.testing.assert_array_equal(cached, raw.numpy())
    assert not (tmp_path / "train_sample_mean.npy").exists()
    assert not (tmp_path / "train_sample_norm.npy").exists()


def test_snapshot_stream_never_mixes_snapshots_and_matches_order(
        tmp_path: Path,
) -> None:
    from MyModel.interpret import SnapshotActivationBatchStream

    path = tmp_path / "train.npy"
    values = _tagged_cache(path)
    batches = list(SnapshotActivationBatchStream(
        str(path), batch_size=8, shuffle=True, seed=11,
    ))
    assert all(torch.unique(batch[:, 0]).numel() == 1 for batch in batches)

    rng = np.random.default_rng(11)
    snapshots = np.arange(3)
    rng.shuffle(snapshots)
    expected = []
    for snapshot in snapshots:
        tokens = np.arange(8)
        rng.shuffle(tokens)
        expected.append(values[snapshot, tokens])
    np.testing.assert_array_equal(torch.cat(batches).numpy(), np.concatenate(expected))


def test_snapshot_stream_keeps_partial_batch(tmp_path: Path) -> None:
    from MyModel.interpret import SnapshotActivationBatchStream

    path = tmp_path / "train.npy"
    _tagged_cache(path, n_snapshots=1, n_tokens=10)
    batches = list(SnapshotActivationBatchStream(
        str(path), batch_size=4, shuffle=False,
    ))
    assert [len(batch) for batch in batches] == [4, 4, 2]


def test_strict_forward_normalises_raw_then_relu_then_topk() -> None:
    sae = _strict_sae()
    raw = torch.tensor([
        [10.0, 12.0, 18.0, 20.0],
        [-4.0, 1.0, 2.0, 9.0],
    ])
    normalised = raw - raw.mean(-1, keepdim=True)
    normalised = normalised / normalised.norm(
        dim=-1, keepdim=True,
    ).clamp_min(1e-6)
    dense = torch.relu((normalised - sae.b_dec) @ sae.w_enc.T)
    values, indices = dense.topk(sae.k, dim=-1)
    code = torch.zeros_like(dense).scatter(-1, indices, values)
    expected = code @ (
        sae.w_dec / sae.w_dec.norm(dim=-1, keepdim=True)
    ) + sae.b_dec

    actual, actual_code, actual_dense = sae(raw)
    torch.testing.assert_close(actual_dense, dense)
    torch.testing.assert_close(actual_code, code)
    torch.testing.assert_close(actual, expected)


def test_strict_encode_accepts_raw_vectors_for_analysis_callers() -> None:
    sae = _strict_sae()
    raw = torch.randn(7, 4) * 40 + 300
    normalised = sae.normalise(raw)
    dense = torch.relu((normalised - sae.b_dec) @ sae.w_enc.T)
    values, indices = dense.topk(sae.k, dim=-1)
    expected = torch.zeros_like(dense).scatter(-1, indices, values)

    actual, actual_dense = sae.encode(raw)

    torch.testing.assert_close(actual_dense, dense)
    torch.testing.assert_close(actual, expected)


def test_strict_loss_reconstructs_normalised_target() -> None:
    sae = _strict_sae()
    raw = torch.randn(5, 4) * 20 + 100
    recon, _, _ = sae(raw)
    target = sae.normalise(raw)
    expected = (target - recon).square().sum(-1).mean()
    actual, metrics = estimate_sae_loss(sae, raw, update_activity=False)
    torch.testing.assert_close(actual, expected)
    assert metrics["recon_loss"] == pytest.approx(float(expected.detach()))


def test_strict_substitution_restores_raw_statistics() -> None:
    from MyModel.interpret import SAESubstitution, sample_normalisation

    network = torch.nn.Module()
    network.blocks = torch.nn.ModuleList([torch.nn.Identity()])
    sae = _strict_sae()
    raw = torch.randn(2, 3, 4) * 10 + 50
    _, mean, norm = sample_normalisation(raw)
    expected_normalised = sae(raw.reshape(-1, 4))[0].reshape(raw.shape)
    expected = expected_normalised * norm + mean
    substitution = SAESubstitution(
        network, sae, torch.zeros(4), 1.0, layer_index=0,
    )
    with torch.no_grad():
        actual = substitution.reconstruct(raw)
    torch.testing.assert_close(actual, expected)


def test_snapshot_stream_worker_shards_do_not_overlap(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from MyModel.interpret import SnapshotActivationBatchStream

    path = tmp_path / "train.npy"
    _tagged_cache(path, n_snapshots=6, n_tokens=2)
    stream = SnapshotActivationBatchStream(
        str(path), batch_size=2, shuffle=False,
    )
    snapshot_sets = []
    for worker_id in (0, 1):
        monkeypatch.setattr(
            torch.utils.data, "get_worker_info",
            lambda worker_id=worker_id: SimpleNamespace(
                id=worker_id, num_workers=2,
            ),
        )
        snapshot_sets.append({
            int(batch[0, 0]) for batch in stream
        })
    assert snapshot_sets[0].isdisjoint(snapshot_sets[1])
    assert snapshot_sets[0] | snapshot_sets[1] == set(range(6))


def test_strict_training_loader_uses_snapshot_stream(tmp_path: Path) -> None:
    from MyModel.interpret import SnapshotActivationBatchStream
    from MyModel.interpret.train_sae import _build_loader

    path = tmp_path / "train.npy"
    _tagged_cache(path)
    cfg = OmegaConf.create({
        "normalisation_mode": STRICT_MODE,
        "batch_size": 3,
        "num_workers": 0,
        "seed": 7,
        "in_memory": False,
    })
    loader = _build_loader(cfg, str(path), shuffle=True)
    assert isinstance(loader.dataset, SnapshotActivationBatchStream)
    assert all(
        torch.unique(batch[:, 0]).numel() == 1
        for batch in loader
    )


@pytest.mark.parametrize(
    ("dtype", "declared", "cache_values", "message"),
    [
        (np.float16, "float32", "raw", "metadata declares float32"),
        (np.float32, "float16", "raw", "metadata declares float16"),
        (np.float32, "float32", "normalised", "raw"),
        (np.int8, "int8", "raw", "must be one of"),
    ],
)
def test_strict_cache_contract_rejects_incompatible_cache(
        tmp_path: Path,
        dtype: object,
        declared: str,
        cache_values: str,
        message: str,
) -> None:
    from MyModel.interpret.train_sae import _validate_strict_cache_contract

    path = tmp_path / "train.npy"
    meta = tmp_path / "train_meta.npz"
    np.save(path, np.zeros((2, 3, 4), dtype=dtype))
    np.savez(
        meta,
        mean=np.zeros(4, dtype=np.float32),
        scale=np.float64(1.0),
        normalisation_mode=np.asarray(STRICT_MODE),
        cache_values=np.asarray(cache_values),
        cache_dtype=np.asarray(declared),
    )
    with pytest.raises(ValueError, match=message):
        _validate_strict_cache_contract(path, meta)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_strict_cache_contract_accepts_declared_dtype(
        tmp_path: Path, dtype: object,
) -> None:
    from MyModel.interpret.train_sae import _validate_strict_cache_contract

    path = tmp_path / "train.npy"
    meta = tmp_path / "train_meta.npz"
    np.save(path, np.zeros((2, 3, 4), dtype=dtype))
    np.savez(
        meta,
        normalisation_mode=np.asarray(STRICT_MODE),
        cache_values=np.asarray("raw"),
        cache_dtype=np.asarray(np.dtype(dtype).name),
    )

    _validate_strict_cache_contract(path, meta)


def test_strict_cache_contract_requires_declared_dtype(
        tmp_path: Path,
) -> None:
    from MyModel.interpret.train_sae import _validate_strict_cache_contract

    path = tmp_path / "train.npy"
    meta = tmp_path / "train_meta.npz"
    np.save(path, np.zeros((2, 3, 4), dtype=np.float32))
    np.savez(
        meta,
        normalisation_mode=np.asarray(STRICT_MODE),
        cache_values=np.asarray("raw"),
    )

    with pytest.raises(ValueError, match="missing 'cache_dtype'"):
        _validate_strict_cache_contract(path, meta)


def test_strict_cache_contract_requires_metadata(tmp_path: Path) -> None:
    from MyModel.interpret.train_sae import _validate_strict_cache_contract

    path = tmp_path / "train.npy"
    np.save(path, np.zeros((2, 3, 4), dtype=np.float16))

    with pytest.raises(FileNotFoundError, match="metadata not found"):
        _validate_strict_cache_contract(path, tmp_path / "train_meta.npz")


def test_small_strict_training_and_checkpoint(tmp_path: Path) -> None:
    from MyModel.interpret import load_sae_checkpoint
    from MyModel.interpret.train_sae import train_task

    generator = torch.Generator().manual_seed(23)
    for split in ("train", "val"):
        values = torch.randn(4, 2, 4, generator=generator).numpy()
        np.save(tmp_path / f"{split}.npy", values.astype(np.float32))
        np.savez(
            tmp_path / f"{split}_meta.npz",
            mean=np.zeros(4, dtype=np.float32),
            scale=np.float64(1.0),
            normalisation_mode=np.asarray(STRICT_MODE),
            cache_values=np.asarray("raw"),
            cache_dtype=np.asarray("float32"),
        )
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        cfg = compose(config_name="sae/sae_train_graphcast_strict")
    cfg.cache_dir = str(tmp_path)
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

    train_task(cfg)

    saved = Path(cfg.out_dir) / "sae.pt"
    sae = load_sae_checkpoint(str(saved))
    assert sae.normalisation_mode == STRICT_MODE
    assert sae.b_enc is None
    assert sae.dead_after_samples == 4
    raw = torch.randn(2, 4) * 10 + 50
    assert torch.isfinite(sae(raw)[0]).all()


def test_strict_checkpoint_roundtrip_preserves_raw_forward(
        tmp_path: Path,
) -> None:
    from MyModel.interpret import load_sae_checkpoint

    sae = _strict_sae()
    path = tmp_path / "sae.pt"
    torch.save({
        "state_dict": sae.state_dict(),
        "n_input": sae.n_input,
        "n_dict": sae.n_dict,
        "k": sae.k,
        "k_aux": sae.k_aux,
        "aux_alpha": sae.aux_alpha,
        "encoder_bias": sae.encoder_bias,
        "unit_norm_decoder": sae.unit_norm_decoder,
        "dead_after_samples": sae.dead_after_samples,
        "normalisation_mode": STRICT_MODE,
    }, path)
    loaded = load_sae_checkpoint(str(path))
    raw = torch.randn(3, 4) * 5 + 20
    assert loaded.normalisation_mode == STRICT_MODE
    torch.testing.assert_close(loaded(raw)[0], sae(raw)[0])


def test_feature_atlas_normalises_strict_raw_cache() -> None:
    from evaluation.sae.feature_atlas import _accumulate_atlas

    sae = _strict_sae()
    raw = torch.randn(2, 3, 4) * 30 + 100
    totals = _accumulate_atlas(
        sae, raw.numpy(), torch.device("cpu"), snapshots_per_batch=1,
    )
    expected, _ = sae.encode(sae.normalise(raw.reshape(-1, 4)))
    expected = expected.reshape(2, 3, sae.n_dict)
    np.testing.assert_allclose(
        totals["geo_sum"], expected.sum(dim=0).T.detach().numpy(),
        rtol=1e-6, atol=1e-6,
    )


def test_training_saves_lowest_validation_reconstruction_checkpoint(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from MyModel.interpret import train_sae as train_module

    generator = torch.Generator().manual_seed(31)
    for split in ("train", "val"):
        values = torch.randn(4, 2, 4, generator=generator).numpy()
        np.save(tmp_path / f"{split}.npy", values.astype(np.float32))
        np.savez(
            tmp_path / f"{split}_meta.npz",
            mean=np.zeros(4, dtype=np.float32),
            scale=np.float64(1.0),
            normalisation_mode=np.asarray(STRICT_MODE),
            cache_values=np.asarray("raw"),
            cache_dtype=np.asarray("float32"),
        )

    validation_losses = iter((3.0, 1.0, 2.0))
    validation_states = []

    def fake_evaluate(sae, loader, device, n_batches):
        validation_states.append({
            key: value.detach().cpu().clone()
            for key, value in sae.state_dict().items()
        })
        return {
            "recon_loss": next(validation_losses),
            "explained_var": 0.0,
        }

    monkeypatch.setattr(train_module, "_evaluate", fake_evaluate)
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        cfg = compose(config_name="sae/sae_train_graphcast_strict")
    cfg.cache_dir = str(tmp_path)
    cfg.sae.n_input = 4
    cfg.sae.n_dict = 8
    cfg.sae.k = 2
    cfg.sae.k_aux = 4
    cfg.batch_size = 2
    cfg.total_steps = 4
    cfg.warmup_steps = 1
    cfg.val_every = 1
    cfg.val_batches = 1
    cfg.log_every = 1
    cfg.num_workers = 0
    cfg.use_logger = False
    cfg.device = "cpu"

    train_module.train_task(cfg)

    best = torch.load(
        Path(cfg.out_dir) / "sae_best.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert best["checkpoint_kind"] == "best_val_recon_loss"
    assert best["training_step"] == 2
    assert best["best_step"] == 2
    assert best["best_val_recon_loss"] == pytest.approx(1.0)
    for key, expected in validation_states[1].items():
        torch.testing.assert_close(best["state_dict"][key], expected)

    final = torch.load(
        Path(cfg.out_dir) / "sae.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert final["checkpoint_kind"] == "final"
    assert final["training_step"] == 3
    assert final["best_step"] == 2
    assert final["best_val_recon_loss"] == pytest.approx(1.0)
