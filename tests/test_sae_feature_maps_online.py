from pathlib import Path

import numpy as np
import pytest
import torch

from evaluation.sae.plot_sae_feature_maps import (
    _finalize_online_atlas,
    _new_online_totals,
    _update_online_totals,
)


def _activation_batches() -> list[torch.Tensor]:
    first = torch.zeros((1, 512, 3), dtype=torch.float32)
    first[0, 0] = torch.tensor([1.0, 0.0, 2.0])
    first[0, 1] = torch.tensor([0.0, 3.0, 0.0])

    second = torch.zeros((2, 512, 3), dtype=torch.float32)
    second[0, 0] = torch.tensor([4.0, 0.0, 1.0])
    second[0, 2] = torch.tensor([0.0, 5.0, 0.0])
    second[1, 1] = torch.tensor([2.0, 1.0, 0.0])
    return [first, second]


def test_online_reductions_match_full_tensor_calculation():
    batches = _activation_batches()
    full = torch.cat(batches, dim=0).numpy()
    totals = _new_online_totals(n_dict=3, n_tokens=512)

    seen = sum(_update_online_totals(totals, batch) for batch in batches)

    fired = full != 0.0
    assert seen == 3
    np.testing.assert_array_equal(
        totals["fire_count"], fired.sum(axis=(0, 1)),
    )
    np.testing.assert_allclose(
        totals["act_sum"], full.sum(axis=(0, 1), dtype=np.float64),
    )
    np.testing.assert_allclose(
        totals["act_max"], full.max(axis=(0, 1)),
    )
    np.testing.assert_allclose(
        totals["geo_sum"], full.sum(axis=0, dtype=np.float64).T,
    )
    np.testing.assert_array_equal(
        totals["geo_fire"], fired.sum(axis=0).T,
    )


def test_finalize_online_atlas_matches_reference_statistics():
    batches = _activation_batches()
    full = torch.cat(batches, dim=0).numpy()
    totals = _new_online_totals(n_dict=3, n_tokens=512)
    for batch in batches:
        _update_online_totals(totals, batch)
    token_lon = np.repeat(np.arange(32, dtype=np.float64), 16)
    token_lat = np.tile(np.arange(16, dtype=np.float64), 32)

    atlas = _finalize_online_atlas(
        totals,
        n_snapshots=3,
        token_lon=token_lon,
        token_lat=token_lat,
        sae_path=Path("dict/sae_best.pt"),
    )

    fired = full != 0.0
    fire_count = fired.sum(axis=(0, 1))
    act_sum = full.sum(axis=(0, 1), dtype=np.float64)
    conditional_mean = np.divide(
        act_sum,
        fire_count,
        out=np.zeros(3, dtype=np.float64),
        where=fire_count > 0,
    )
    np.testing.assert_allclose(
        atlas["fire_rate"], fire_count / float(3 * 512),
    )
    np.testing.assert_allclose(atlas["mean_act"], conditional_mean)
    np.testing.assert_allclose(
        atlas["max_act"], full.max(axis=(0, 1)),
    )
    np.testing.assert_allclose(
        atlas["geo_mean"],
        (full.sum(axis=0, dtype=np.float64).T / 3.0).reshape(3, 32, 16),
    )
    np.testing.assert_allclose(
        atlas["geo_rate"],
        (fired.sum(axis=0).T / 3.0).reshape(3, 32, 16),
    )
    assert atlas["geo_mean"].shape == (3, 32, 16)
    assert atlas["geo_rate"].shape == (3, 32, 16)
    assert int(atlas["n_snapshots"]) == 3
    assert int(atlas["n_dict"]) == 3
    assert str(atlas["sae_path"]) == "dict/sae_best.pt"


@pytest.mark.parametrize(
    "bad",
    [
        torch.zeros((512, 3)),
        torch.zeros((1, 511, 3)),
        torch.zeros((1, 512, 4)),
        torch.full((1, 512, 3), float("nan")),
    ],
)
def test_online_reductions_reject_invalid_activation_batches(bad):
    totals = _new_online_totals(n_dict=3, n_tokens=512)

    with pytest.raises(ValueError):
        _update_online_totals(totals, bad)
