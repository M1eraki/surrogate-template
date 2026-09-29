# -*- coding: utf-8 -*-
r'''Tests for full-training SAE activation statistics.'''

from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import MyModel.interpret.cache_activations as cache_module
from MyModel.interpret import compute_activation_stats


class _ReiterableLoader:
    r'''Small loader that records how often all batches are traversed.'''

    def __init__(self, batches: list[torch.Tensor]) -> None:
        self.batches = batches
        self.iterations = 0

    def __iter__(self):
        self.iterations += 1
        return iter(self.batches)


def test_estimate_stats_uses_every_batch_in_two_passes(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    r'''Mean and scale use every activation in two streaming passes.'''
    batches = [
        torch.tensor([[[1.0, 2.0], [3.0, 5.0]]]),
        torch.tensor([[[7.0, 11.0]]]),
        torch.tensor([[[13.0, 17.0], [19.0, 23.0]]]),
    ]
    loader = _ReiterableLoader(batches)
    monkeypatch.setattr(
        cache_module,
        "_forward_activations",
        lambda module, batch, recorder, device: batch,
    )
    expected_mean, expected_scale = compute_activation_stats(
        torch.cat([batch.reshape(-1, 2) for batch in batches])
    )

    mean, scale = cache_module._estimate_stats(
        module=None,
        loader=loader,
        recorder=None,
        device=None,
    )

    assert loader.iterations == 2
    torch.testing.assert_close(mean, expected_mean)
    assert scale == pytest.approx(expected_scale)


def test_uncentered_rms_uses_one_pass_and_targets_input_width(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    r'''RMS mode keeps zero centre and gives E||x||^2 = width.'''
    batches = [
        torch.tensor([[[1.0, 2.0], [3.0, 5.0]]]),
        torch.tensor([[[7.0, 11.0]]]),
        torch.tensor([[[13.0, 17.0], [19.0, 23.0]]]),
    ]
    loader = _ReiterableLoader(batches)
    monkeypatch.setattr(
        cache_module,
        "_forward_activations",
        lambda module, batch, recorder, device: batch,
    )
    samples = torch.cat([
        batch.reshape(-1, 2) for batch in batches
    ]).float()

    mean, scale = cache_module._estimate_stats(
        module=None,
        loader=loader,
        recorder=None,
        device=None,
        normalisation_mode="uncentered_rms",
    )

    assert loader.iterations == 1
    torch.testing.assert_close(mean, torch.zeros(2))
    normalised = samples * scale
    mean_squared_norm = normalised.square().sum(dim=-1).mean()
    assert float(mean_squared_norm) == pytest.approx(2.0)


def test_non_training_auto_requires_train_metadata(
        tmp_path: Path,
) -> None:
    r'''Validation and test cannot estimate independent statistics.'''
    cfg = OmegaConf.create({"split": "val", "stats_from": "auto"})

    with pytest.raises(
        FileNotFoundError,
        match="training activation statistics",
    ):
        cache_module._resolve_stats(
            cfg,
            module=None,
            loader=[],
            recorder=None,
            device=None,
            out_dir=tmp_path,
        )


def test_non_training_rejects_disabled_statistics_reuse(
        tmp_path: Path,
) -> None:
    r'''A null statistics source is valid only for the train split.'''
    cfg = OmegaConf.create({"split": "test", "stats_from": None})

    with pytest.raises(
        ValueError,
        match="must reuse training activation statistics",
    ):
        cache_module._resolve_stats(
            cfg,
            module=None,
            loader=[],
            recorder=None,
            device=None,
            out_dir=tmp_path,
        )


def test_non_training_reuses_train_metadata(
        tmp_path: Path,
) -> None:
    r'''Auto mode reads the training mean vector and scalar scale.'''
    expected_mean = np.array([1.0, 2.0], dtype=np.float32)
    np.savez(
        tmp_path / "train_meta.npz",
        mean=expected_mean,
        scale=np.float64(3.5),
        split="train",
    )
    cfg = OmegaConf.create({"split": "val", "stats_from": "auto"})

    mean, scale = cache_module._resolve_stats(
        cfg,
        module=None,
        loader=[],
        recorder=None,
        device=None,
        out_dir=tmp_path,
    )

    torch.testing.assert_close(mean, torch.from_numpy(expected_mean))
    assert scale == pytest.approx(3.5)


def test_reused_metadata_rejects_normalisation_mode_mismatch(
        tmp_path: Path,
) -> None:
    r'''A split cannot silently mix centred and uncentred caches.'''
    np.savez(
        tmp_path / "train_meta.npz",
        mean=np.zeros(2, dtype=np.float32),
        scale=np.float64(0.5),
        split="train",
        normalisation_mode=np.asarray("uncentered_rms"),
    )
    cfg = OmegaConf.create({
        "split": "test",
        "stats_from": "auto",
        "normalisation_mode": "centered_mean_norm",
    })

    with pytest.raises(
        ValueError,
        match="normalisation mode",
    ):
        cache_module._resolve_stats(
            cfg,
            module=None,
            loader=[],
            recorder=None,
            device=None,
            out_dir=tmp_path,
        )


def test_reused_metadata_accepts_matching_uncentered_rms_mode(
        tmp_path: Path,
) -> None:
    r'''Validation and test can reuse the training RMS scale.'''
    expected_mean = np.zeros(2, dtype=np.float32)
    np.savez(
        tmp_path / "train_meta.npz",
        mean=expected_mean,
        scale=np.float64(0.5),
        split="train",
        normalisation_mode=np.asarray("uncentered_rms"),
    )
    cfg = OmegaConf.create({
        "split": "val",
        "stats_from": "auto",
        "normalisation_mode": "uncentered_rms",
    })

    mean, scale = cache_module._resolve_stats(
        cfg,
        module=None,
        loader=[],
        recorder=None,
        device=None,
        out_dir=tmp_path,
    )

    torch.testing.assert_close(mean, torch.from_numpy(expected_mean))
    assert scale == pytest.approx(0.5)


def test_token_centered_mean_norm_keeps_token_axis_and_targets_width(
        monkeypatch: pytest.MonkeyPatch,
) -> None:
    r'''Token-centred mode averages over snapshots, not token positions.'''
    batches = [
        torch.tensor([
            [[1.0, 2.0], [10.0, 20.0], [100.0, 200.0]],
            [[3.0, 6.0], [14.0, 28.0], [110.0, 220.0]],
        ]),
        torch.tensor([
            [[5.0, 10.0], [18.0, 36.0], [130.0, 260.0]],
        ]),
    ]
    loader = _ReiterableLoader(batches)
    monkeypatch.setattr(
        cache_module,
        "_forward_activations",
        lambda module, batch, recorder, device: batch,
    )
    samples = torch.cat(batches, dim=0).float()
    expected_mean = samples.mean(dim=0)

    mean, scale = cache_module._estimate_stats(
        module=None,
        loader=loader,
        recorder=None,
        device=None,
        normalisation_mode="token_centered_mean_norm",
    )

    assert loader.iterations == 2
    assert mean.shape == (3, 2)
    torch.testing.assert_close(mean, expected_mean)
    normalised = (samples - mean.unsqueeze(0)) * scale
    assert float(normalised.norm(dim=-1).mean()) == pytest.approx(
        2.0 ** 0.5
    )
    torch.testing.assert_close(
        normalised.mean(dim=0), torch.zeros_like(mean),
        atol=1e-6, rtol=1e-6,
    )


def test_train_cache_mean_shape_matches_normalisation_mode() -> None:
    import MyModel.interpret.train_sae as train_module

    train_module._validate_cache_mean_shape(
        torch.zeros(3, 2),
        normalisation_mode="token_centered_mean_norm",
        n_tokens=3,
        n_features=2,
    )
    train_module._validate_cache_mean_shape(
        torch.zeros(2),
        normalisation_mode="centered_mean_norm",
        n_tokens=3,
        n_features=2,
    )

    with pytest.raises(ValueError, match="token_centered_mean_norm"):
        train_module._validate_cache_mean_shape(
            torch.zeros(2),
            normalisation_mode="token_centered_mean_norm",
            n_tokens=3,
            n_features=2,
        )
    with pytest.raises(ValueError, match="centered_mean_norm"):
        train_module._validate_cache_mean_shape(
            torch.zeros(3, 2),
            normalisation_mode="centered_mean_norm",
            n_tokens=3,
            n_features=2,
        )
