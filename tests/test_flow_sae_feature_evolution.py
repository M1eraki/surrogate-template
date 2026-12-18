"""Check the evolution analysis against independent token and rank statistics."""
import numpy as np
import torch
from scipy.stats import spearmanr

from MyModel.flow_sae import plot_flow_sae_feature_evolution as evolution


def test_nonzero_denominator_and_last_batch():
    class Encoder:
        n_dict = 3

        def encode(self, batch):
            return batch, batch

    rows = np.array([[[1, 0, 0], [0, 0, 2]],
                     [[0, 0, 1], [3, 0, 2]],
                     [[2, 0, 0], [0, 0, 0]]], dtype=np.float32)
    result = evolution.reduce_step(Encoder(), rows, torch.device("cpu"), 2)
    np.testing.assert_array_equal(result["fire_count"], [3, 0, 3])
    np.testing.assert_allclose(result["fire_rate"], [.5, 0, .5])
    np.testing.assert_allclose(result["mean_act"], [2, 0, 5/3])
    np.testing.assert_allclose(result["max_act"], [3, 0, 2])


def test_candidate_ties_constant_and_inactive():
    t = np.arange(25) / 25
    increasing = np.round(t, 1)
    rates = np.column_stack((increasing[::-1], increasing, np.ones(25), np.zeros(25)))
    stats = evolution.summarize(rates, t)
    np.testing.assert_array_equal(stats["candidate"], [True, False, False, False])
    np.testing.assert_allclose(stats["spearman_rho"][0], spearmanr(t, rates[:, 0]).statistic)
    assert np.isnan(stats["spearman_rho"][2:]).all()
    assert np.isnan(stats["centroid"][3])
    np.testing.assert_allclose(stats["centroid"][2], .48)
    np.testing.assert_allclose(stats["early_rate"], rates[:5].mean(axis=0))
    np.testing.assert_allclose(stats["late_rate"], rates[-5:].mean(axis=0))


def test_full_fixed_noise_selection(tmp_path, monkeypatch):
    from types import SimpleNamespace
    stamps = np.arange("2020-01-01", "2021-12-31T18", 6, dtype="datetime64[h]")
    path = tmp_path / "test.npy"
    np.save(path, np.zeros((25*len(stamps), 1, 1), dtype=np.float32))
    np.savez(tmp_path / "test_meta.npz", split="test", integration_steps=25,
             cached_euler_steps=np.arange(25), cached_pseudo_times=np.arange(25)/25,
             n_dataset_snapshots=len(stamps), times=np.tile(stamps, 25),
             fixed_noise=True, noise_seed=1, noise_rule="shared", noise_variance=1.,
             ckpt_path="flow", model_kind="flow", normalisation_mode=evolution.maps.ONLINE_MODE)
    args = evolution.parser().parse_args(["--cache", str(path), "--full-test", "--sae", str(path)])
    monkeypatch.setattr(evolution, "dictionary_output_dir", lambda p: tmp_path)
    monkeypatch.setattr(evolution.maps, "_validate_cache", lambda *a: None)
    monkeypatch.setattr(evolution.maps, "_load_checked_sae", lambda *a: SimpleNamespace(n_dict=1, k=1))
    monkeypatch.setattr(evolution, "reduce_step", lambda s, rows, *a: {"fire_rate": np.array([len(rows)])})
    out, data = evolution.collect(args)
    assert out.name == "test_all_fixed_noise_seed1"
    assert data["fixed_noise"] and data["n_snapshots"] == 2923
    assert (data["fire_rate"] == 2923).all()
    args.full_test = False
    out, data = evolution.collect(args)
    assert out.name == "test2020_fixed_noise_seed1"
    assert data["n_snapshots"] == 1464
