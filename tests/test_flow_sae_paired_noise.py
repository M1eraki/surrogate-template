import numpy as np
import torch

from MyModel.flow_sae.paired_noise import PairTotals


def test_paired_statistics():
    rng = np.random.default_rng(42)
    x, y = rng.random((2, 5, 6, 4))
    x[x < .45] = 0
    y[y < .45] = 0
    x[..., 0] = y[..., 0] = 0
    y[..., 1] = x[..., 1]
    y[0, :, 2] = 0
    acc = PairTotals(6, 4, "cpu")
    for rows in [slice(0, 3), slice(3, None)]:
        acc.add(torch.tensor(x[rows]), torch.tensor(y[rows]))
    s = acc.finish()
    values = np.stack((x, y))
    np.testing.assert_allclose(s["total_var"], values.var((0, 1, 2)))
    np.testing.assert_allclose(s["noise_var"], values.var(0, ddof=1).mean((0, 1)))
    np.testing.assert_allclose(s["position_var"], values.mean((0, 1)).var(0))
    np.testing.assert_allclose(s["mean_abs_difference"], abs(x-y).mean((0, 1)))
    np.testing.assert_allclose(s["weather_var"]+s["position_var"]+s["noise_var"], s["total_var"])
    np.testing.assert_allclose(s["spatial_corr"][2], np.mean([
        np.corrcoef(a, b)[0, 1] for a, b in zip(x[1:, :, 2], y[1:, :, 2])]))
    assert s["valid_snapshots"][2] == 4
    for key in ["jaccard", "noise_fraction", "spatial_corr"]:
        assert np.isnan(s[key][0])
    assert s["noise_fraction"][1] == 0
    assert s["jaccard"][1] == 1
    assert s["jaccard"][3] == np.count_nonzero(x[..., 3]*y[..., 3])/np.count_nonzero(x[..., 3]+y[..., 3])
