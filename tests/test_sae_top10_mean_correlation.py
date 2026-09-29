import csv

import numpy as np
import pytest
import torch

from evaluation.sae.compute_sae_top10_mean_correlation import (
    load_ranked_feature_ids_and_rates,
    load_top_feature_ids,
    pearson_correlation,
    plot_token_correlation_comparison,
    plot_token_correlation_map,
    reconstruct_from_selected_features,
    split_feature_ids_by_rate,
    stream_group_reconstruction_means,
    tokenwise_pearson_correlation,
    stream_reconstruction_means,
)


class FakeSAE(torch.nn.Module):
    n_input = 3
    n_dict = 4
    k = 2
    normalisation_mode = "uncentered_rms"

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "w_dec",
            torch.tensor(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [1.0, 1.0, 0.0],
                ]
            ),
        )
        self.register_buffer("b_dec", torch.tensor([0.5, -0.5, 1.0]))

    def encode(self, x):
        activations = torch.stack(
            (
                torch.relu(x[:, 0]),
                torch.relu(x[:, 1]),
                torch.relu(x[:, 2]),
                torch.relu(x[:, 0] + x[:, 1]),
            ),
            dim=1,
        )
        return activations, activations.clone()

    def decode(self, acts):
        return acts @ self.w_dec + self.b_dec


def test_load_top_feature_ids_follows_ranked_feature_csv(tmp_path):
    path = tmp_path / "features.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rank", "feature"])
        writer.writeheader()
        writer.writerows(
            [
                {"rank": 2, "feature": 9},
                {"rank": 1, "feature": 4},
                {"rank": 3, "feature": 7},
            ]
        )
    np.testing.assert_array_equal(
        load_top_feature_ids(path, n_top=2, n_dict=10), [4, 9]
    )


def test_load_ranked_features_and_split_by_strict_rate_threshold(tmp_path):
    path = tmp_path / "features.csv"
    path.write_text(
        "rank,feature,fire_rate\n"
        "2,9,0.990001\n"
        "1,4,1.0\n"
        "3,7,0.99\n"
        "4,6,0.42\n"
    )
    feature_ids, rates = load_ranked_feature_ids_and_rates(
        path, n_features=4, n_dict=10
    )
    np.testing.assert_array_equal(feature_ids, [4, 9, 7, 6])
    np.testing.assert_allclose(rates, [1.0, 0.990001, 0.99, 0.42])

    groups, equal_ids = split_feature_ids_by_rate(
        feature_ids, rates, threshold=0.99
    )
    np.testing.assert_array_equal(groups["rate_gt"], [4, 9])
    np.testing.assert_array_equal(groups["rate_lt"], [6])
    np.testing.assert_array_equal(equal_ids, [7])


def test_selected_feature_reconstruction_matches_zero_masked_decoder():
    sae = FakeSAE()
    x = torch.tensor([[1.0, 2.0, 3.0], [2.0, -1.0, 4.0]])
    acts, _ = sae.encode(x)
    selected = torch.tensor([0, 2])
    actual = reconstruct_from_selected_features(sae, acts, selected)
    masked = torch.zeros_like(acts)
    masked[:, selected] = acts[:, selected]
    torch.testing.assert_close(actual, sae.decode(masked))


def test_stream_reconstruction_means_preserves_token_dimension():
    sae = FakeSAE()
    cache = np.asarray(
        [
            [[1.0, 2.0, 3.0], [2.0, -1.0, 4.0]],
            [[3.0, 1.0, -2.0], [-1.0, 5.0, 2.0]],
            [[0.0, 4.0, 1.0], [4.0, 2.0, 0.0]],
        ],
        dtype=np.float32,
    )
    selected = np.asarray([0, 2])
    result = stream_reconstruction_means(
        sae,
        cache,
        start=0,
        stop=3,
        feature_ids=selected,
        device=torch.device("cpu"),
        snapshots_per_batch=2,
        log_every=0,
    )

    x = torch.from_numpy(cache)
    acts, _ = sae.encode(x.reshape(-1, 3))
    masked = torch.zeros_like(acts)
    masked[:, selected] = acts[:, selected]
    expected_reconstruction = sae.decode(masked).reshape(3, 2, 3)
    np.testing.assert_allclose(result["mu"], x.double().mean(dim=0).numpy())
    np.testing.assert_allclose(
        result["x_ao_mean"],
        expected_reconstruction.double().mean(dim=0).numpy(),
    )
    assert result["x_ao_shape"] == (3, 2, 3)


def test_grouped_stream_reconstruction_means_decodes_both_groups():
    sae = FakeSAE()
    cache = np.asarray(
        [
            [[1.0, 2.0, 3.0], [2.0, -1.0, 4.0]],
            [[3.0, 1.0, -2.0], [-1.0, 5.0, 2.0]],
            [[0.0, 4.0, 1.0], [4.0, 2.0, 0.0]],
        ],
        dtype=np.float32,
    )
    groups = {
        "front10": np.asarray([0, 2]),
        "back10": np.asarray([1, 3]),
    }
    result = stream_group_reconstruction_means(
        sae,
        cache,
        start=0,
        stop=3,
        feature_groups=groups,
        device=torch.device("cpu"),
        snapshots_per_batch=2,
        log_every=0,
    )

    x = torch.from_numpy(cache)
    activations, _ = sae.encode(x.reshape(-1, 3))
    for name, selected in groups.items():
        masked = torch.zeros_like(activations)
        masked[:, selected] = activations[:, selected]
        expected = sae.decode(masked).reshape(3, 2, 3).double().mean(dim=0)
        np.testing.assert_allclose(result[f"x_ao_{name}_mean"], expected.numpy())
    np.testing.assert_allclose(result["mu"], x.double().mean(dim=0).numpy())
    assert result["x_ao_shape"] == (3, 2, 3)


def test_pearson_correlation_flattens_both_spatial_feature_fields():
    first = np.asarray([[1.0, 2.0], [4.0, 8.0]])
    second = np.asarray([[2.0, 1.0], [3.0, 7.0]])
    expected = np.corrcoef(first.reshape(-1), second.reshape(-1))[0, 1]
    assert pearson_correlation(first, second) == pytest.approx(expected)


def test_pearson_correlation_rejects_constant_fields():
    with pytest.raises(ValueError, match="non-zero variance"):
        pearson_correlation(np.ones((2, 3)), np.arange(6).reshape(2, 3))


def test_load_top_feature_ids_rejects_nonconsecutive_ranks(tmp_path):
    path = tmp_path / "features.csv"
    path.write_text("rank,feature\n1,4\n3,7\n")
    with pytest.raises(ValueError, match="consecutive"):
        load_top_feature_ids(path, n_top=2, n_dict=10)


def test_tokenwise_pearson_correlation_uses_hidden_dimension():
    first = np.asarray([[1.0, 2.0, 4.0], [3.0, 3.0, 3.0]])
    second = np.asarray([[2.0, 1.0, 5.0], [1.0, 2.0, 3.0]])
    actual = tokenwise_pearson_correlation(first, second)
    expected = np.corrcoef(first[0], second[0])[0, 1]
    assert actual.shape == (2,)
    assert actual[0] == pytest.approx(expected)
    assert np.isnan(actual[1])


def test_token_correlation_map_writes_png(tmp_path):
    token_lon = np.repeat(np.linspace(5.625, 354.375, 32), 16)
    token_lat = np.tile(np.linspace(-84.375, 84.375, 16), 32)
    correlations = np.linspace(-1.0, 1.0, 512)
    path = tmp_path / "token_correlation.png"
    plot_token_correlation_map(
        correlations, token_lon, token_lat, path, global_correlation=0.75, dpi=100
    )
    assert path.is_file() and path.stat().st_size > 0


def test_token_correlation_comparison_writes_png(tmp_path):
    token_lon = np.repeat(np.linspace(5.625, 354.375, 32), 16)
    token_lat = np.tile(np.linspace(-84.375, 84.375, 16), 32)
    correlations = np.stack(
        (np.linspace(-1.0, 1.0, 512), np.linspace(1.0, -1.0, 512))
    )
    path = tmp_path / "token_correlation_comparison.png"
    plot_token_correlation_comparison(
        correlations,
        token_lon,
        token_lat,
        path,
        global_correlations=np.asarray([0.75, 0.25]),
        panel_labels=("Ranks 1-10", "Ranks 11-20"),
        dpi=100,
    )
    assert path.is_file() and path.stat().st_size > 0
