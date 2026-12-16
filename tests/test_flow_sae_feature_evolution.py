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
