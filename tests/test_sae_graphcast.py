#!/bin/env python
# -*- coding: utf-8 -*-
# @author: Chaopeng Ji, chaopeng.ji@enpc.fr
# Copyright (C) 2026 Chaopeng Ji
r'''GraphCast-style SAE behavior and legacy isolation regressions.'''

# System modules
from pathlib import Path

# External modules
from hydra import compose, initialize_config_dir
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch

# Internal modules
from MyModel.interpret import activation_data
from MyModel.interpret import (
    TopKSAE, estimate_sae_loss, initialise_sae, load_sae_checkpoint,
)
from MyModel.interpret.train_sae import _evaluate, train_task


MODE = 'sample_centered_unit_norm'
CONFIGS = Path(__file__).resolve().parents[1] / 'configs'


def _sae(threshold: int = 3_000_000) -> TopKSAE:
    r'''Build a deterministic opt-in model with a tiny dictionary.'''
    sae = TopKSAE(
        n_input=8, n_dict=16, k=2, k_aux=4,
        encoder_bias=False, unit_norm_decoder=True,
        dead_after_samples=threshold, normalisation_mode=MODE,
    )
    initialise_sae(sae, torch.Generator().manual_seed(12))
    return sae


def test_sample_normalisation_and_inverse() -> None:
    r'''Per-vector statistics work independently of batch and token axes.'''
    raw = torch.arange(48).reshape(2, 3, 8).float()
    raw[0, 0] = 7
    z, mean, norm = activation_data.sample_normalisation(raw)
    torch.testing.assert_close(z.mean(-1), torch.zeros(2, 3))
    torch.testing.assert_close(z[1].norm(dim=-1), torch.ones(3))
    torch.testing.assert_close(z[0, 0], torch.zeros(8))
    torch.testing.assert_close(z * norm + mean, raw)
    assert mean.shape == norm.shape == (2, 3, 1)
    actual = activation_data.normalise_activations(
        raw, torch.zeros(8), 1.0, mode=MODE,
    )
    torch.testing.assert_close(actual, z)
    single, _, _ = activation_data.sample_normalisation(raw[1, 2])
    torch.testing.assert_close(single, z[1, 2])


def test_legacy_constructor_and_initialisation_unchanged() -> None:
    r'''Opt-in state and architecture do not leak into legacy models.'''
    sae = TopKSAE(8, 16, 2, 4)
    initialise_sae(sae, torch.Generator().manual_seed(12))
    assert set(sae.state_dict()) == {
        'w_enc', 'w_dec', 'b_enc', 'b_dec', 'act_mean', 'act_scale',
        'last_fired',
    }
    torch.testing.assert_close(sae.w_enc, sae.w_dec)
    torch.testing.assert_close(sae.w_dec.norm(dim=-1), torch.ones(16))


def test_new_initialisation_has_only_shared_bias() -> None:
    r'''New models omit encoder bias and retain the tied initialization.'''
    sae = _sae()
    assert 'b_enc' not in dict(sae.named_parameters())
    torch.testing.assert_close(sae.w_enc, sae.w_dec)
    torch.testing.assert_close(sae.w_dec.norm(dim=-1), torch.ones(16))
    torch.testing.assert_close(sae.b_dec, torch.zeros(8))
    torch.testing.assert_close(sae.miss_counts, torch.zeros(16).long())


def test_forward_matches_graphcast_formula_and_gradients() -> None:
    r'''Weight layout differs but normalized decoding and gradients agree.'''
    sae = _sae()
    with torch.no_grad():
        sae.w_dec.mul_(2)
    raw = torch.randn(7, 8, generator=torch.Generator().manual_seed(21))
    x = raw - raw.mean(-1, keepdim=True)
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    enc = sae.w_enc.detach().clone().requires_grad_()
    dec = sae.w_dec.detach().clone().requires_grad_()
    bias = sae.b_dec.detach().clone().requires_grad_()
    pre = torch.relu((x - bias) @ enc.T)
    values, indices = pre.topk(2, dim=-1)
    code = torch.zeros_like(pre).scatter(-1, indices, values)
    expected = code @ (dec / dec.norm(dim=-1, keepdim=True)) + bias
    actual, actual_code, _ = sae(x)
    torch.testing.assert_close(actual_code, code)
    torch.testing.assert_close(actual, expected)
    (actual - x).square().sum().backward()
    (expected - x).square().sum().backward()
    torch.testing.assert_close(sae.w_enc.grad, enc.grad)
    torch.testing.assert_close(sae.w_dec.grad, dec.grad)
    torch.testing.assert_close(sae.b_dec.grad, bias.grad)


def test_death_counts_actual_samples_boundary_and_reset() -> None:
    r'''Unequal batches count actual samples and firing resets the clock.'''
    sae = _sae(threshold=5)
    sae.update_firing(torch.zeros(3, 16), step=100)
    assert not sae.dead_mask(100, 1220).any()
    sae.update_firing(torch.zeros(2, 16), step=101)
    assert sae.dead_mask(101, 1220).all()
    acts = torch.zeros(1, 16)
    acts[0, 3] = 1
    sae.update_firing(acts, step=102)
    assert sae.miss_counts[3] == 0
    assert sae.miss_counts[2] == 6
    assert not sae.dead_mask(102, 1220)[3]


def test_validation_does_not_touch_sample_counts() -> None:
    r'''Validation preserves both legacy and new activity bookkeeping.'''
    sae = _sae(threshold=5)
    sae.miss_counts.fill_(8)
    sae.last_fired.fill_(7)
    before = {name: value.clone() for name, value in sae.state_dict().items()}
    _evaluate(sae, [torch.randn(4, 8)], torch.device('cpu'), 1)
    for name, value in sae.state_dict().items():
        torch.testing.assert_close(value, before[name])


def test_auxk_uses_entry_mask_and_updates_counts_once() -> None:
    r'''The first batch crossing the death window enables next-batch AuxK.'''
    sae = _sae(threshold=4)
    x = torch.randn(4, 8)
    loss, _ = estimate_sae_loss(sae, x)
    reconstruction = (x - sae(x)[0]).square().sum(-1).mean()
    torch.testing.assert_close(loss, reconstruction)
    assert sae.miss_counts.max() == 4
    loss, _ = estimate_sae_loss(sae, x)
    assert torch.isfinite(loss)
    assert sae.miss_counts.max() == 8


def test_sample_normalisation_requires_reference_for_inversion() -> None:
    r'''Per-sample statistics cannot be inferred from a reconstruction.'''
    sae = _sae()
    raw = torch.randn(3, 2, 8)
    z = sae.normalise(raw)
    torch.testing.assert_close(sae.denormalise(z, reference=raw), raw)
    with pytest.raises(ValueError, match='reference'):
        sae.denormalise(z)


def test_graphcast_presets_are_isolated() -> None:
    r'''New presets select all three changes without altering old defaults.'''
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        old = compose(config_name='sae/sae_train')
        new = compose(config_name='sae/sae_train_graphcast')
        cache = compose(config_name='sae/sae_cache_graphcast')
    assert old.cache_dir == 'data/sae/layer7'
    assert old.dead_after_steps == 1220
    assert old.sae.get('encoder_bias', True)
    assert new.cache_dir == cache.out_dir == 'data/sae/layer7_graphcast'
    assert new.normalisation_mode == cache.normalisation_mode == MODE
    assert not new.sae.encoder_bias
    assert new.sae.unit_norm_decoder
    assert new.sae.dead_after_samples == 3_000_000
    for key in ('lr', 'betas', 'total_steps', 'warmup_steps', 'min_lr'):
        assert new[key] == old[key]


def test_small_graphcast_training_and_checkpoint(tmp_path: Path) -> None:
    r'''Exercise actual Adam training, validation and checkpoint loading.'''
    raw = torch.randn(4, 2, 8)
    centered = raw - raw.mean(-1, keepdim=True)
    normed = centered / centered.norm(dim=-1, keepdim=True)
    for split in ('train', 'val'):
        np.save(tmp_path / f'{split}.npy', normed.numpy().astype('float16'))
        np.savez(
            tmp_path / f'{split}_meta.npz', mean=np.zeros(8), scale=1.,
            normalisation_mode=MODE,
        )
    with initialize_config_dir(config_dir=str(CONFIGS), version_base=None):
        cfg = compose(config_name='sae/sae_train_graphcast')
    cfg.cache_dir = str(tmp_path)
    cfg.sae.n_input = 8
    cfg.sae.n_dict = 16
    cfg.sae.k = 2
    cfg.sae.k_aux = 4
    cfg.sae.dead_after_samples = 4
    cfg.batch_size = 4
    cfg.total_steps = 3
    cfg.warmup_steps = 1
    cfg.val_every = 1
    cfg.val_batches = 1
    cfg.log_every = 1
    cfg.num_workers = 0
    cfg.use_logger = False
    cfg.device = 'cpu'
    train_task(cfg)
    path = Path(cfg.out_dir) / 'sae.pt'
    sae = load_sae_checkpoint(str(path))
    assert sae.normalisation_mode == MODE
    assert sae.b_enc is None
    assert sae.dead_after_samples == 4
    assert sae.unit_norm_decoder
    assert sae.miss_counts.max() <= 12
    output = sae(normed.reshape(-1, 8))[0]
    assert torch.isfinite(output).all()
    assert (Path(cfg.out_dir) / 'history.json').exists()


def test_cache_writes_sample_normalisation_and_inverse_arrays(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    r'''New cache contains normalized vectors and per-vector inverse data.'''
    from MyModel.interpret import cache_activations as cache_module

    raw = torch.randn(2, 3, 8)
    batches = [{'hidden': raw, 'time': torch.tensor([[0, 1], [2, 3]])}]

    class Loader:
        r'''Minimal weather-batch iterable for the cache writer.'''

        dataset = [0, 1]

        def __iter__(self):
            return iter(batches)

    monkeypatch.setattr(
        cache_module, '_forward_activations',
        lambda module, batch, recorder, device: batch['hidden'],
    )
    cfg = OmegaConf.create({'normalisation_mode': MODE, 'split': 'train'})
    mean, scale = cache_module._resolve_stats(
        cfg, None, Loader(), None, 'cpu', tmp_path,
    )
    assert scale == 1
    torch.testing.assert_close(mean, torch.zeros(8))
    path = tmp_path / 'train.npy'
    cache_module._cache_activations(
        cfg, None, Loader(), None, 'cpu', mean, scale, str(path),
    )
    z = np.load(path).astype('float32')
    means = np.load(tmp_path / 'train_sample_mean.npy')
    norms = np.load(tmp_path / 'train_sample_norm.npy')
    assert z.shape == (2, 3, 8)
    assert means.shape == norms.shape == (2, 3, 1)
    np.testing.assert_allclose(z.mean(-1), 0, atol=2e-4)
    np.testing.assert_allclose(np.linalg.norm(z, axis=-1), 1, atol=5e-4)
    np.testing.assert_allclose(z * norms + means, raw, atol=2e-3)


@pytest.mark.parametrize('module_name,with_device', [
    ('feature_atlas', True),
    ('sae_temporal_spectrum', True),
    ('plot_sae_pareto', False),
    ('plot_sae_reconstruction', False),
    ('plot_sae_feature_diagnostic', True),
])
def test_downstream_loaders_preserve_new_architecture(
        tmp_path: Path, module_name: str, with_device: bool,
) -> None:
    r'''Every existing analysis loader reconstructs the opt-in architecture.'''
    import importlib

    sae = _sae()
    path = tmp_path / 'sae.pt'
    torch.save({
        'state_dict': sae.state_dict(), 'n_input': 8, 'n_dict': 16,
        'k': 2, 'k_aux': 4, 'aux_alpha': .03125,
        'encoder_bias': False, 'unit_norm_decoder': True,
        'dead_after_samples': 3_000_000, 'normalisation_mode': MODE,
    }, path)
    module = importlib.import_module(f'evaluation.sae.{module_name}')
    args = (path, torch.device('cpu')) if with_device else (path,)
    loaded = module._load_sae(*args)
    assert loaded.b_enc is None
    assert loaded.dead_after_samples == 3_000_000
    assert loaded.normalisation_mode == MODE
    x = torch.randn(2, 8)
    torch.testing.assert_close(loaded(x)[0], sae(x)[0])


def test_raw_single_feature_uses_new_normalisation() -> None:
    r'''On-the-fly feature analysis must match the training cache formula.'''
    from evaluation.sae.plot_sae_single_feature import (
        _normalise_hidden_for_sae,
    )

    raw = torch.randn(2, 3, 8)
    expected, _, _ = activation_data.sample_normalisation(raw)
    actual = _normalise_hidden_for_sae(
        raw, torch.zeros(8), 1., normalisation_mode=MODE,
    )
    torch.testing.assert_close(actual, expected.reshape(-1, 8))


def test_substitution_restores_each_input_scale() -> None:
    r'''Forecast substitution uses original statistics at each token.'''
    from MyModel.interpret import SAESubstitution

    network = torch.nn.Module()
    network.blocks = torch.nn.ModuleList([torch.nn.Identity()])
    sae = _sae()
    raw = torch.randn(2, 3, 8) * 10 + 50
    # Constant vectors exercise the clamped denominator on inversion.
    raw[0, 0] = 7
    z, mean, norm = activation_data.sample_normalisation(raw)
    expected = sae(z.reshape(-1, 8))[0].reshape(raw.shape) * norm + mean
    substitution = SAESubstitution(
        network, sae, torch.zeros(8), 1., layer_index=0,
    )
    with torch.no_grad():
        actual = substitution.reconstruct(raw)
    torch.testing.assert_close(actual, expected)
