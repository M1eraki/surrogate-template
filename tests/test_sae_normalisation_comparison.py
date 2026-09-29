import csv

import numpy as np
import pytest
import torch

from evaluation.sae.plot_sae_normalisation_comparison import (
    NORMALISATION_MODES,
    _accumulate_training_moments,
    _draw_figure,
    _evaluate_dictionary_standardised,
    _evaluate_standardised_pca,
    _fit_standardised_pca_bases,
    _normalise_raw,
    _select_time_indices,
    _standardised_fve,
    _standardised_scatter,
    _validate_common_grid,
    _validate_normalisation,
    _write_summary,
)


class _IdentitySAE(torch.nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.n_dict = n_features

    def forward(self, values):
        return values, values, torch.zeros((), device=values.device)


def test_vector_normalisation_uses_sae_mean_and_scalar_scale():
    raw = torch.tensor([[[1.0, 4.0, -2.0], [3.0, 2.0, 5.0]]])
    mean = torch.tensor([0.5, -1.0, 2.0])

    actual = _normalise_raw(raw, mean, scale=2.5)

    torch.testing.assert_close(actual, (raw - mean) * 2.5)


def test_token_normalisation_preserves_token_axis():
    raw = torch.tensor(
        [
            [[1.0, 4.0, -2.0], [3.0, 2.0, 5.0]],
            [[2.0, 8.0, -1.0], [7.0, 4.0, 9.0]],
        ]
    )
    mean = torch.tensor([[0.5, -1.0, 2.0], [10.0, 20.0, 30.0]])

    actual = _normalise_raw(raw, mean, scale=0.25)

    torch.testing.assert_close(actual, (raw - mean) * 0.25)


def test_token_conditioned_mode_rejects_transposed_mean():
    with pytest.raises(ValueError, match=r"expected \(2, 3\)"):
        _validate_normalisation(
            scheme="token_centered_mean_norm",
            mean=torch.zeros(3, 2),
            scale=1.0,
            n_tokens=2,
            n_features=3,
        )


def test_select_time_indices_is_left_closed_and_right_open():
    times = np.asarray(
        [
            "2019-12-31T18",
            "2020-01-01T00",
            "2020-12-31T18",
            "2021-01-01T00",
        ],
        dtype="datetime64[h]",
    )

    selected = _select_time_indices(
        times, start="2020-01-01T00", end="2021-01-01T00"
    )

    np.testing.assert_array_equal(selected, np.asarray([1, 2]))


def test_common_sweep_grid_must_match_across_schemes():
    sweeps = {
        "centered_mean_norm": [(2048, 16, None), (2048, 32, None)],
        "uncentered_rms": [(2048, 16, None), (2048, 32, None)],
        "token_centered_mean_norm": [(2048, 16, None)],
    }

    with pytest.raises(ValueError, match="same completed"):
        _validate_common_grid(sweeps)


@pytest.mark.parametrize(
    "scheme_mean, scale",
    [
        (torch.tensor([0.5, -1.0]), 2.0),
        (torch.zeros(2), 0.75),
        (torch.tensor([[0.5, -1.0], [3.0, 4.0]]), 0.25),
    ],
)
def test_standardised_scatter_uses_exact_sae_mean(scheme_mean, scale):
    raw = np.asarray(
        [
            [[1.0, 4.0], [3.0, 2.0]],
            [[2.0, 8.0], [7.0, 4.0]],
            [[9.0, -1.0], [5.0, 6.0]],
        ],
        dtype=np.float32,
    )
    storage_mean = torch.tensor([1.0, 2.0])
    stored = ((raw - storage_mean.numpy()) * 2.0).astype(np.float16)
    moments = _accumulate_training_moments(
        stored,
        storage_mean=storage_mean,
        storage_scale=2.0,
        chunk_size=2,
        device=torch.device("cpu"),
    )

    scatter = _standardised_scatter(moments, scheme_mean, scale)

    direct = (torch.from_numpy(raw) - scheme_mean) * scale
    flat = direct.reshape(-1, 2).double()
    torch.testing.assert_close(
        scatter.cpu(), flat.T @ flat, rtol=1.0e-12, atol=1.0e-12
    )
    assert moments["n_snapshots"] == 3
    assert moments["n_vectors"] == 6


def test_standardised_fve_uses_energy_about_the_sae_reference_mean():
    assert _standardised_fve(25.0, 100.0) == pytest.approx(0.75)
    with pytest.raises(ValueError, match="positive"):
        _standardised_fve(1.0, 0.0)


@pytest.mark.parametrize(
    "scheme_mean, scheme_scale",
    [
        (torch.tensor([0.5, -1.0, 2.0]), 2.5),
        (torch.zeros(3), 0.75),
        (
            torch.tensor([[0.5, -1.0, 2.0], [10.0, 20.0, 30.0]]),
            0.25,
        ),
    ],
)
def test_exact_sae_reconstruction_has_unit_standardised_fve(
    scheme_mean, scheme_scale
):
    raw = np.asarray(
        [
            [[1.0, 4.0, -2.0], [3.0, 2.0, 5.0]],
            [[2.0, 8.0, -1.0], [7.0, 4.0, 9.0]],
        ],
        dtype=np.float32,
    )
    storage_mean = torch.tensor([1.0, 2.0, 3.0])
    stored = ((raw - storage_mean.numpy()) * 1.5).astype(np.float16)
    standardised = (torch.from_numpy(raw) - scheme_mean) * scheme_scale
    energy = float(standardised.pow(2).sum(dtype=torch.float64))

    result = _evaluate_dictionary_standardised(
        sae=_IdentitySAE(n_features=3),
        canonical_cache=stored,
        indices=np.arange(2),
        storage_mean=storage_mean,
        storage_scale=1.5,
        scheme_mean=scheme_mean,
        scheme_scale=scheme_scale,
        fve_denominator=energy,
        device=torch.device("cpu"),
        chunk_size=1,
    )

    assert result["standardised_fve"] == pytest.approx(1.0, abs=1.0e-11)
    assert result["standardised_residual"] == pytest.approx(0.0, abs=1.0e-9)


def test_pca_uses_all_training_samples_and_scheme_specific_sae_mean():
    raw = np.asarray(
        [
            [[1.0, 0.0], [2.0, 1.0]],
            [[3.0, 1.0], [4.0, 2.0]],
            [[20.0, 8.0], [30.0, 12.0]],
        ],
        dtype=np.float32,
    )
    transforms = {
        "centered_mean_norm": (torch.tensor([10.0, 4.0]), 2.0),
        "uncentered_rms": (torch.zeros(2), 0.5),
        "token_centered_mean_norm": (
            torch.tensor([[8.0, 3.0], [12.0, 5.0]]),
            1.25,
        ),
    }
    moments = _accumulate_training_moments(
        raw.astype(np.float16),
        torch.zeros(2),
        1.0,
        chunk_size=2,
        device=torch.device("cpu"),
    )
    bases = _fit_standardised_pca_bases(moments, transforms)

    scores, denominators = _evaluate_standardised_pca(
        bases=bases,
        canonical_cache=raw.astype(np.float16),
        indices=np.arange(3),
        storage_mean=torch.zeros(2),
        storage_scale=1.0,
        transforms=transforms,
        levels=[2],
        device=torch.device("cpu"),
        chunk_size=2,
    )

    for scheme, (mean, scale) in transforms.items():
        direct = (torch.from_numpy(raw) - mean) * scale
        flat = direct.reshape(-1, direct.shape[-1])
        if scheme == "uncentered_rms":
            expected_denominator = float(
                (flat - flat.mean(dim=0)).pow(2).sum(dtype=torch.float64)
            )
        else:
            expected_denominator = float(
                flat.pow(2).sum(dtype=torch.float64)
            )
        assert denominators[scheme] == pytest.approx(expected_denominator)
        assert scores[scheme][2] == pytest.approx(1.0, abs=1.0e-7)


def _plot_rows():
    rows = {}
    for scheme_index, scheme in enumerate(NORMALISATION_MODES):
        rows[scheme] = [
            {
                "scheme": scheme,
                "n_dict": n_dict,
                "k": k,
                "l0": float(k) - 0.1,
                "standardised_fve": 0.70 + 0.01 * scheme_index + 0.001 * k,
                "standardised_recon_loss": 2.0,
                "dead_frac": 0.01 * (scheme_index + size_index + 1),
                "rare_frac": 0.02,
            }
            for size_index, n_dict in enumerate((2048, 4096))
            for k in (16, 32)
        ]
    return rows


def test_comparison_figure_is_two_by_three_with_scheme_specific_pca():
    pca_scores = {
        scheme: {16: 0.70 + 0.01 * index, 32: 0.76 + 0.01 * index}
        for index, scheme in enumerate(NORMALISATION_MODES)
    }

    figure, axes = _draw_figure(_plot_rows(), pca_scores)

    assert axes.shape == (2, 3)
    assert axes[0, 0].get_shared_y_axes().joined(axes[0, 0], axes[0, 2])
    assert axes[1, 0].get_shared_y_axes().joined(axes[1, 0], axes[1, 2])
    for column, scheme in enumerate(NORMALISATION_MODES):
        line = next(line for line in axes[0, column].lines if line.get_label() == "PCA")
        np.testing.assert_array_equal(line.get_xdata(), [16, 32])
        np.testing.assert_allclose(
            line.get_ydata(), [pca_scores[scheme][16], pca_scores[scheme][32]]
        )
    assert len(figure.legends) == 1
    assert all(axis.get_legend() is None for axis in axes.flat)

    import matplotlib.pyplot as plt
    plt.close(figure)


def test_summary_csv_records_matched_standardised_pca(tmp_path):
    rows = _plot_rows()
    pca_scores = {
        scheme: {16: 0.71 + index, 32: 0.72 + index}
        for index, scheme in enumerate(NORMALISATION_MODES)
    }
    path = tmp_path / "summary.csv"

    _write_summary(path, rows, pca_scores)

    with path.open(newline="") as handle:
        records = list(csv.DictReader(handle))
    assert len(records) == 12
    assert set(records[0]) == {
        "scheme", "n_dict", "k", "l0", "standardised_fve",
        "standardised_recon_loss", "dead_frac", "rare_frac", "pca_fve",
    }
    first = records[0]
    assert float(first["pca_fve"]) == pca_scores[first["scheme"]][int(first["k"])]
