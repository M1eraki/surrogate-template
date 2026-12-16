from itertools import combinations
import numpy as np
import torch

from MyModel.flow_sae.daily_noise import Moments, daily_indices


def test_daily():
    dates = np.arange("2020-01-01", "2021-12-31T18", 6, dtype="datetime64[h]")
    np.testing.assert_array_equal(daily_indices(dates), np.arange(0, 2923, 4))


def test_ten_seeds():
    x = np.random.default_rng(42).random((5, 10, 7, 4), dtype=np.float32)
    x[x < .55] = 0
    x[..., 0] = 0
    x[:, :, :, 1] = x[:, :1, :, 1]
    x[0, :9, :, 2] = 0
    acc = Moments(1, 10, 7, 4, "cpu")
    for rows in [x[:2], x[2:4], x[4:]]:
        acc.add(0, torch.tensor(rows))
    result = {k:v[0] for k,v in acc.result(5).items()}
    np.testing.assert_allclose(result["fire_rate"], (x != 0).mean((0, 1, 2)))
    np.testing.assert_allclose(result["total_var"], x.astype(float).var((0, 1, 2)), atol=1e-7)
    np.testing.assert_allclose(result["noise_var"], x.var(1, ddof=1).mean((0, 1)), atol=1e-7)
    np.testing.assert_allclose(result["position_var"], x.mean((0, 1)).var(0), atol=1e-7)
    for k in ("jaccard", "noise_fraction", "spatial_corr"):
        assert np.isnan(result[k][0])
    pairs = list(combinations(range(10), 2))
    diff = np.mean([abs(x[:,i]-x[:,j]).mean((0, 1)) for i,j in pairs], axis=0)
    np.testing.assert_allclose(result["mean_abs_difference"], diff, atol=1e-6)
    for f in (1, 2, 3):
        v = x[...,f]
        scores = []
        for sample in v:
            valid = [np.corrcoef(sample[i], sample[j])[0, 1] for i,j in pairs
                     if np.ptp(sample[i]) and np.ptp(sample[j])]
            if valid:
                scores.append(np.mean(valid))
        np.testing.assert_allclose(result["spatial_corr"][f], np.mean(scores), atol=1e-6)
        np.testing.assert_allclose(result["valid_fraction"][f], len(scores)/5)
        js = [np.count_nonzero(v[:,i]*v[:,j])/np.count_nonzero(v[:,i]+v[:,j])
              for i,j in pairs if np.any(v[:,i]+v[:,j])]
        np.testing.assert_allclose(result["jaccard"][f], np.mean(js))
