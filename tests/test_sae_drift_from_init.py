# -*- coding: utf-8 -*-
r'''Tests for evaluation/sae/compare_sae_drift_from_init.py.

Covers the regenerated initial state, the per-feature drift metrics and
an end-to-end comparison of two small checkpoints.
'''

# System modules
import pathlib

# External modules
import numpy as np
import pandas as pd
import pytest
import torch

# Internal modules
from evaluation.sae import compare_sae_drift_from_init as drift
from MyModel.interpret.sae import TopKSAE, initialise_sae


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _save_checkpoint(
        path: pathlib.Path,
        shift: float,
        dead: list[int],
) -> None:
    r'''Save a seed-0 SAE whose live atoms were moved by ``shift``.'''
    sae = TopKSAE(
        n_input=8, n_dict=16, k=2, k_aux=2, encoder_bias=False,
        unit_norm_decoder=True, dead_after_samples=10,
    )
    initialise_sae(sae, generator=torch.Generator().manual_seed(0))
    rng = np.random.default_rng(seed=19921225)
    live = torch.as_tensor(np.setdiff1d(np.arange(16), dead))
    with torch.no_grad():
        noise = torch.as_tensor(rng.normal(size=(16, 8)), dtype=torch.float32)
        sae.w_dec[live] += shift * noise[live]
        sae.w_dec.div_(sae.w_dec.norm(dim=1, keepdim=True))
        sae.w_enc[live] *= 2.0
        sae.miss_counts[dead] = 50
    torch.save(
        {
            "state_dict": sae.state_dict(),
            "n_input": 8, "n_dict": 16, "k": 2, "k_aux": 2,
            "encoder_bias": False, "unit_norm_decoder": True,
            "dead_after_samples": 10,
            "normalisation_mode": "sample_centered_unit_norm_online",
        },
        path,
    )


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestDriftUnittest:
    r'''Isolated tests for the initial state and the metrics.'''

    def test_initial_state_is_tied_unit_and_reproducible(self) -> None:
        r'''Unit decoder rows, encoder equal to decoder, zero bias.'''
        first = drift.initial_state(8, 16, 0)
        second = drift.initial_state(8, 16, 0)

        np.testing.assert_allclose(
            np.linalg.norm(first["w_dec"], axis=1), 1.0, rtol=1e-6,
        )
        np.testing.assert_array_equal(first["w_enc"], first["w_dec"])
        np.testing.assert_array_equal(first["b_dec"], 0.0)
        np.testing.assert_array_equal(first["w_dec"], second["w_dec"])
        assert not np.array_equal(
            first["w_dec"], drift.initial_state(8, 16, 1)["w_dec"],
        )

    def test_feature_table_of_the_initial_state(self) -> None:
        r'''An untrained dictionary has not moved at all.'''
        init = drift.initial_state(8, 16, 0)
        run = {**init, "dead": np.zeros(16, dtype=bool)}

        table = drift.feature_table(run, init)

        np.testing.assert_allclose(table["dec_cos_init"], 1.0, rtol=1e-6)
        np.testing.assert_allclose(table["enc_cos_init"], 1.0, rtol=1e-6)
        np.testing.assert_allclose(table["enc_norm"], 1.0, rtol=1e-6)
        np.testing.assert_allclose(table["enc_dec_cos"], 1.0, rtol=1e-6)

    def test_max_cosine_ignores_the_atom_itself(self) -> None:
        r'''Orthogonal atoms have zero off-diagonal cosine.'''
        result = drift.max_cosine_to_others(np.eye(3))

        np.testing.assert_allclose(result, 0.0)

    def test_normal_qq_lies_on_the_diagonal_for_a_gaussian(self) -> None:
        r'''A N(0, s^2) sample reads back z in units of s.'''
        rng = np.random.default_rng(seed=19921225)
        z = np.linspace(-3.0, 3.0, 13)

        qq = drift.normal_qq(rng.normal(0.0, 0.03, 400_000), 0.03, z)

        np.testing.assert_allclose(qq, z, atol=0.03)

    def test_normal_qq_bends_away_for_heavy_tails(self) -> None:
        r'''A Student-t sample exceeds the diagonal in the tails.'''
        rng = np.random.default_rng(seed=19921225)
        sample = rng.standard_t(df=3, size=400_000)
        sample /= sample.std()

        qq = drift.normal_qq(sample, 1.0, np.asarray([-4.0, 0.0, 4.0]))

        assert qq[2] > 4.0 and qq[0] < -4.0
        assert abs(qq[1]) < 0.02

    def test_standard_normal_quantiles_are_symmetric(self) -> None:
        r'''Phi(-z) + Phi(z) = 1 and Phi(0) = 0.5.'''
        z = np.asarray([-2.0, 0.0, 2.0])

        p = drift.standard_normal_quantiles(z)

        assert p[1] == pytest.approx(0.5)
        assert p[0] + p[2] == pytest.approx(1.0)
        assert p[2] == pytest.approx(0.97725, abs=1e-5)

    def test_gaussian_label_shows_the_input_width(self) -> None:
        r'''The reference label spells out 1/n_input numerically.'''
        assert drift._gaussian_label(1.0 / np.sqrt(1024)) == "N(0, 1/1024)"
        assert drift._gaussian_label(1.0 / np.sqrt(8)) == "N(0, 1/8)"

    def test_encoder_entries_are_row_normalised(self) -> None:
        r'''Encoder rows of any length are compared at unit length.'''
        init = drift.initial_state(8, 16, 0)
        run = {
            "w_enc": 3.0 * init["w_enc"],
            "w_dec": init["w_dec"],
            "dead": np.zeros(16, dtype=bool),
        }

        entries = drift._matrix_entries(init, {"run": run}, "w_enc")

        np.testing.assert_allclose(
            entries["run"], entries[drift.INIT_LABEL], rtol=1e-6,
        )
        assert not any("(live)" in label for label in entries)

    def test_excess_kurtosis_of_a_gaussian_is_near_zero(self) -> None:
        r'''A large Gaussian sample has excess kurtosis close to 0.'''
        rng = np.random.default_rng(seed=19921225)

        value = drift.excess_kurtosis(rng.normal(size=200_000))

        assert value == pytest.approx(0.0, abs=0.05)


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestDriftFunctional:
    r'''End-to-end comparison of two checkpoints.'''

    def test_main_separates_moved_and_unmoved_features(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Dead atoms stay at their start; the stronger shift drifts more.'''
        _save_checkpoint(tmp_path / "a.pt", 0.2, dead=[0, 1])
        _save_checkpoint(tmp_path / "b.pt", 2.0, dead=[0, 1])

        summary = drift.main([
            "--runs", f"small={tmp_path / 'a.pt'}",
            f"large={tmp_path / 'b.pt'}",
            "--output-dir", str(tmp_path / "out"),
        ])

        table = pd.read_csv(tmp_path / "out" / "per_feature_drift.csv")
        dead = table[table["dead"]]
        np.testing.assert_allclose(dead["dec_cos_init"], 1.0, rtol=1e-5)
        live = summary[summary["group"] == "live"].set_index("run")
        assert (
            live.loc["large", "median_dec_cos_init"]
            < live.loc["small", "median_dec_cos_init"]
        )
        np.testing.assert_allclose(
            live["median_enc_norm"], 2.0, rtol=1e-5,
        )
        assert "dec_cos_runs" in table.columns
        assert (tmp_path / "out" / "drift_from_init.png").exists()
        assert (tmp_path / "out" / "entry_distributions.png").exists()


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestDriftErrors:
    r'''Error condition tests.'''

    def test_missing_checkpoint_raises(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A missing checkpoint path raises FileNotFoundError.'''
        with pytest.raises(FileNotFoundError, match="Missing checkpoint"):
            drift.main([
                "--runs", f"x={tmp_path / 'none.pt'}",
                "--output-dir", str(tmp_path),
            ])
