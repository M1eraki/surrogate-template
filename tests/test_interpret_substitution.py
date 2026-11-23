# -*- coding: utf-8 -*-
r'''Tests for MyModel/interpret/substitution.py.

Covers checkpoint and normalisation loading, and the forward hook that
replaces a block output by its sparse-autoencoder reconstruction.
'''

# System modules
import pathlib

# External modules
import numpy as np
import pytest
import torch

# Internal modules
from MyModel.interpret.sae import TopKSAE, initialise_sae
from MyModel.interpret.substitution import (
    SAESubstitution,
    load_normalisation,
    load_sae_checkpoint,
)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _build_network(n_blocks: int = 3) -> torch.nn.Module:
    r'''Return a module exposing a list of linear blocks.'''
    torch.manual_seed(19921225)
    network = torch.nn.Module()
    network.blocks = torch.nn.ModuleList(
        [torch.nn.Linear(4, 4) for _ in range(n_blocks)]
    )
    network.requires_grad_(False)
    return network


def _build_sae(n_dict: int = 8, k: int = 2) -> TopKSAE:
    r'''Return a small initialised autoencoder of width 4.'''
    sae = TopKSAE(n_input=4, n_dict=n_dict, k=k, k_aux=2)
    initialise_sae(
        sae, generator=torch.Generator().manual_seed(19921225)
    )
    sae.eval()
    sae.requires_grad_(False)
    return sae


def _make_input(n_tokens: int = 5) -> torch.Tensor:
    r'''Return a deterministic (batch, tokens, 4) activation tensor.'''
    generator = torch.Generator().manual_seed(19921225)
    return torch.randn(2, n_tokens, 4, generator=generator)


def _build_online_sae(n_dict: int = 8, k: int = 2) -> TopKSAE:
    r'''Return a small strict GraphCast-mode autoencoder of width 4.'''
    sae = TopKSAE(
        n_input=4, n_dict=n_dict, k=k, k_aux=2,
        encoder_bias=False, unit_norm_decoder=True,
        normalisation_mode="sample_centered_unit_norm_online",
    )
    initialise_sae(
        sae, generator=torch.Generator().manual_seed(19921225)
    )
    # Unnormalised rows check that the hook uses the decode() atoms.
    with torch.no_grad():
        sae.w_dec.mul_(torch.linspace(0.5, 2.0, n_dict)[:, None])
        sae.b_dec.copy_(torch.tensor([0.1, -0.2, 0.05, 0.0]))
    sae.eval()
    sae.requires_grad_(False)
    return sae


def _partially_active_feature(
        sae: TopKSAE,
        encoder_input: torch.Tensor,
) -> int:
    r'''Return a feature active on some, but not all, tokens.'''
    acts, _ = sae.encode(encoder_input)
    counts = (acts > 0).sum(dim=0)
    candidates = torch.nonzero(
        (counts > 0) & (counts < acts.shape[0])
    ).flatten()
    assert candidates.numel() > 0
    return int(candidates[0])


def _paper_modification(
        sae: TopKSAE,
        hidden: torch.Tensor,
        feature: int,
        gamma: float,
) -> torch.Tensor:
    r'''Apply MacMillan and Ouellette (2025), Eqs. 6-9, to raw tokens.'''
    flat = hidden.reshape(-1, hidden.shape[-1])
    acts, _ = sae.encode(flat)
    scaled = acts.clone()
    scaled[:, feature] = scaled[:, feature] * (1.0 + gamma)
    restored = sae.denormalise(sae.decode(acts), reference=flat)
    modified = sae.denormalise(sae.decode(scaled), reference=flat)
    return (modified + (flat - restored)).reshape(hidden.shape)


def _run_blocks(
        network: torch.nn.Module,
        in_tensor: torch.Tensor,
) -> torch.Tensor:
    r'''Apply every block in sequence, as a transformer would.'''
    out = in_tensor
    for block in network.blocks:
        out = block(out)
    return out


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestSubstitutionFunctional:
    r'''End-to-end tests for the substitution hook.'''

    def test_identity_mode_leaves_forward_unchanged(self) -> None:
        r'''Identity mode reproduces the original forward exactly.'''
        network = _build_network()
        sae = _build_sae()
        inputs = _make_input()
        expected = _run_blocks(network, inputs)

        with SAESubstitution(
            network, sae, torch.zeros(4), 1.0, 1, mode="identity"
        ):
            actual = _run_blocks(network, inputs)

        torch.testing.assert_close(actual, expected)

    def test_zero_mode_replaces_selected_block_output_with_zeros(self) -> None:
        r'''Zero mode removes the complete residual stream after the block.'''
        network = _build_network()
        inputs = _make_input()
        hidden_before_selected = network.blocks[0](inputs)
        expected = network.blocks[2](torch.zeros_like(hidden_before_selected))

        with SAESubstitution(
            network, _build_sae(), torch.zeros(4), 1.0, 1, mode="zero"
        ):
            actual = _run_blocks(network, inputs)

        torch.testing.assert_close(actual, expected)

    def test_reconstruct_mode_feeds_reconstruction_forward(
            self,
    ) -> None:
        r'''Later blocks receive the reconstruction of block l.'''
        network = _build_network()
        sae = _build_sae()
        inputs = _make_input()
        mean = torch.tensor([0.1, -0.2, 0.3, 0.0])
        scale = 1.7
        hidden = network.blocks[1](network.blocks[0](inputs))
        flat = hidden.reshape(-1, 4)
        recon, _, _ = sae((flat - mean) * scale)
        replaced = (recon / scale + mean).reshape(hidden.shape)
        expected = network.blocks[2](replaced)

        with SAESubstitution(network, sae, mean, scale, 1):
            actual = _run_blocks(network, inputs)

        torch.testing.assert_close(actual, expected)

    def test_hook_fires_on_every_forward(self) -> None:
        r'''Each forward call passes through the bottleneck.'''
        network = _build_network()
        substitution = SAESubstitution(
            network, _build_sae(), torch.zeros(4), 1.0, 0
        )

        with substitution:
            for _ in range(3):
                _run_blocks(network, _make_input())

        assert substitution.n_calls == 3

    def test_observe_mode_records_but_passes_original(self) -> None:
        r'''Observe mode keeps the forward exact yet records error.'''
        network = _build_network()
        inputs = _make_input()
        expected = _run_blocks(network, inputs)
        substitution = SAESubstitution(
            network, _build_sae(), torch.zeros(4), 1.0, 1,
            mode="observe",
        )

        with substitution:
            actual = _run_blocks(network, inputs)

        torch.testing.assert_close(actual, expected)
        assert np.isfinite(substitution.explained_variance)

    def test_matched_noise_mode_perturbs_and_records(self) -> None:
        r'''Matched-noise mode changes the forward and records error.'''
        network = _build_network()
        inputs = _make_input()
        expected = _run_blocks(network, inputs)
        substitution = SAESubstitution(
            network, _build_sae(), torch.zeros(4), 1.0, 1,
            mode="matched_noise",
        )

        with substitution:
            actual = _run_blocks(network, inputs)

        assert not torch.allclose(actual, expected)
        assert np.isfinite(substitution.explained_variance)

    def test_step_statistics_follow_call_order(self) -> None:
        r'''Calls are attributed to steps modulo the forecast length.'''
        network = _build_network()
        substitution = SAESubstitution(
            network, _build_sae(), torch.zeros(4), 1.0, 0,
            steps_per_forecast=2,
        )

        with substitution:
            for n_tokens in (3, 5, 3, 5):
                _run_blocks(network, _make_input(n_tokens=n_tokens))
        stats = substitution.step_statistics()

        np.testing.assert_array_equal(stats["step"], np.array([0, 1]))
        np.testing.assert_array_equal(
            stats["n_vectors"], np.array([12, 20])
        )
        assert np.isfinite(stats["explained_variance"]).all()
        assert (stats["mean_signal_energy"] > 0).all()

    def test_modify_mode_zero_gamma_is_bitwise_identity(self) -> None:
        r'''Modify mode with gamma 0 reproduces the forward bit for bit.'''
        network = _build_network()
        inputs = _make_input()
        expected = _run_blocks(network, inputs)

        with SAESubstitution(
            network, _build_online_sae(), torch.zeros(4), 1.0, 1,
            mode="modify", feature_index=3, gamma=0.0,
        ):
            actual = _run_blocks(network, inputs)

        assert torch.equal(actual, expected)

    def test_modify_mode_matches_paper_formula(self) -> None:
        r'''Later blocks receive D(s*alpha) + (h - D(alpha)).'''
        network = _build_network()
        sae = _build_online_sae()
        inputs = _make_input()
        hidden = network.blocks[1](network.blocks[0](inputs))
        feature = _partially_active_feature(sae, hidden.reshape(-1, 4))
        modified = _paper_modification(sae, hidden, feature, 0.5)
        expected = network.blocks[2](modified)

        with SAESubstitution(
            network, sae, torch.zeros(4), 1.0, 1,
            mode="modify", feature_index=feature, gamma=0.5,
        ):
            actual = _run_blocks(network, inputs)

        torch.testing.assert_close(
            actual, expected, atol=1e-5, rtol=1e-5,
        )
        assert not torch.allclose(actual, _run_blocks(network, inputs))

    def test_hook_removed_after_exit(self) -> None:
        r'''Leaving the context restores the original network.'''
        network = _build_network()
        inputs = _make_input()
        expected = _run_blocks(network, inputs)

        with SAESubstitution(
            network, _build_sae(), torch.zeros(4), 1.0, 1
        ):
            _run_blocks(network, inputs)
        actual = _run_blocks(network, inputs)

        torch.testing.assert_close(actual, expected)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestSubstitutionUnittest:
    r'''Isolated tests for loading and diagnostics.'''

    def test_load_sae_checkpoint_roundtrip(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A saved dictionary reloads with identical weights.'''
        sae = _build_sae()
        path = tmp_path / "sae.pt"
        torch.save(
            {
                "state_dict": sae.state_dict(),
                "n_input": sae.n_input,
                "n_dict": sae.n_dict,
                "k": sae.k,
                "k_aux": sae.k_aux,
                "aux_alpha": sae.aux_alpha,
                "normalisation_mode": "uncentered_rms",
                "cache_path": "data/new/train.npy",
            },
            path,
        )

        loaded = load_sae_checkpoint(str(path))

        torch.testing.assert_close(loaded.w_dec, sae.w_dec)
        assert not loaded.training
        assert not loaded.w_dec.requires_grad
        assert loaded.normalisation_mode == "uncentered_rms"
        assert loaded.cache_path == "data/new/train.npy"

    def test_load_sae_checkpoint_defaults_optional_fields(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Missing k_aux and aux_alpha fall back to defaults.'''
        sae = TopKSAE(n_input=4, n_dict=8, k=2, k_aux=1)
        path = tmp_path / "sae.pt"
        torch.save(
            {
                "state_dict": sae.state_dict(),
                "n_input": 4, "n_dict": 8, "k": 2,
            },
            path,
        )

        loaded = load_sae_checkpoint(str(path))

        assert loaded.k_aux == 1
        assert loaded.normalisation_mode == "centered_mean_norm"

    def test_load_normalisation_reads_metadata(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Mean, scale and scalar metadata are returned.'''
        path = tmp_path / "train_meta.npz"
        np.savez(
            path,
            mean=np.arange(4, dtype=np.float32),
            scale=np.float64(2.5),
            layer_index=np.int64(7),
            ckpt_path="data/models/x/best.ckpt",
            normalisation_mode=np.asarray("uncentered_rms"),
        )

        mean, scale, info = load_normalisation(str(path))

        torch.testing.assert_close(mean, torch.arange(4.0))
        assert scale == pytest.approx(2.5)
        assert info["layer_index"] == 7
        assert info["ckpt_path"] == "data/models/x/best.ckpt"
        assert info["normalisation_mode"] == "uncentered_rms"

    def test_explained_variance_matches_manual(self) -> None:
        r'''In-situ explained variance equals the direct formula.'''
        network = _build_network()
        sae = _build_sae()
        mean = torch.tensor([0.5, 0.0, -0.5, 0.2])
        scale = 1.3
        substitution = SAESubstitution(network, sae, mean, scale, 0)
        hidden = torch.randn(
            3, 4, generator=torch.Generator().manual_seed(1)
        )
        normalised = (hidden - mean) * scale
        recon, _, _ = sae(normalised)
        expected = 1.0 - float(
            (normalised - recon).pow(2).sum()
            / normalised.pow(2).sum()
        )

        substitution.reconstruct(hidden)

        assert substitution.explained_variance == pytest.approx(
            expected, rel=1e-5
        )

    def test_matched_noise_matches_error_norm(self) -> None:
        r'''Each token is displaced by exactly its error norm.'''
        substitution = SAESubstitution(
            _build_network(), _build_sae(), torch.zeros(4), 1.0, 0
        )
        hidden = _make_input()
        reconstruction = substitution.reconstruct(hidden)

        perturbed = substitution.matched_noise(hidden, reconstruction)

        torch.testing.assert_close(
            (perturbed - hidden).norm(dim=-1),
            (reconstruction - hidden).norm(dim=-1),
            atol=1e-5, rtol=1e-5,
        )

    def test_matched_noise_is_seeded_and_advances(self) -> None:
        r'''Same seed reproduces a draw; later calls draw anew.'''
        hidden = _make_input()
        reconstruction = torch.zeros_like(hidden)
        first = SAESubstitution(
            _build_network(), _build_sae(), torch.zeros(4), 1.0, 0,
            noise_seed=3,
        )
        second = SAESubstitution(
            _build_network(), _build_sae(), torch.zeros(4), 1.0, 0,
            noise_seed=3,
        )

        draw_a = first.matched_noise(hidden, reconstruction)
        draw_b = second.matched_noise(hidden, reconstruction)
        draw_c = first.matched_noise(hidden, reconstruction)

        torch.testing.assert_close(draw_a, draw_b)
        assert not torch.allclose(draw_a, draw_c)

    def test_modify_legacy_mode_matches_paper_formula(self) -> None:
        r'''Centred-scale dictionaries follow Eqs. 6-9 as well.'''
        sae = _build_sae()
        mean = torch.tensor([0.1, -0.2, 0.3, 0.0])
        scale = 1.7
        hidden = _make_input()
        flat = hidden.reshape(-1, 4)
        normalised = (flat - mean) * scale
        feature = _partially_active_feature(sae, normalised)
        acts, _ = sae.encode(normalised)
        scaled = acts.clone()
        scaled[:, feature] = scaled[:, feature] * 0.9
        recon_delta = sae.decode(scaled) - sae.decode(acts)
        expected = (flat + recon_delta / scale).reshape(hidden.shape)
        substitution = SAESubstitution(
            _build_network(), sae, mean, scale, 0,
            mode="modify", feature_index=feature, gamma=-0.1,
        )

        actual = substitution.modify(hidden)

        torch.testing.assert_close(
            actual, expected, atol=1e-5, rtol=1e-5,
        )

    def test_modify_leaves_inactive_tokens_unchanged(self) -> None:
        r'''Tokens on which the feature is silent pass through exactly.'''
        sae = _build_online_sae()
        hidden = _make_input()
        flat = hidden.reshape(-1, 4)
        feature = _partially_active_feature(sae, flat)
        acts, _ = sae.encode(flat)
        silent = (acts[:, feature] == 0).reshape(hidden.shape[:-1])
        substitution = SAESubstitution(
            _build_network(), sae, torch.zeros(4), 1.0, 0,
            mode="modify", feature_index=feature, gamma=0.5,
        )

        actual = substitution.modify(hidden)

        assert torch.equal(actual[silent], hidden[silent])
        assert not torch.equal(actual[~silent], hidden[~silent])

    def test_modify_counts_active_tokens_per_step(self) -> None:
        r'''Step statistics count the tokens the modification touched.'''
        network = _build_network()
        sae = _build_online_sae()
        inputs = _make_input()
        hidden = network.blocks[0](inputs)
        feature = _partially_active_feature(sae, hidden.reshape(-1, 4))
        acts, _ = sae.encode(hidden.reshape(-1, 4))
        n_active = int((acts[:, feature] > 0).sum())
        substitution = SAESubstitution(
            network, sae, torch.zeros(4), 1.0, 0,
            mode="modify", feature_index=feature, gamma=0.1,
            steps_per_forecast=2,
        )

        with substitution:
            _run_blocks(network, inputs)
        stats = substitution.step_statistics()

        np.testing.assert_array_equal(
            stats["n_modified_tokens"], np.array([n_active, 0])
        )
        assert np.isfinite(stats["explained_variance"][0])

    def test_modify_preserves_dtype(self) -> None:
        r'''The modified activations keep the input dtype.'''
        substitution = SAESubstitution(
            _build_network(), _build_online_sae(), torch.zeros(4), 1.0,
            0, mode="modify", feature_index=0, gamma=0.5,
        )

        out = substitution.modify(_make_input().to(torch.float64))

        assert out.dtype == torch.float64

    def test_reconstruct_preserves_dtype(self) -> None:
        r'''The reconstruction is cast back to the input dtype.'''
        substitution = SAESubstitution(
            _build_network(), _build_sae(), torch.zeros(4), 1.0, 0
        )

        out = substitution.reconstruct(
            _make_input().to(torch.float64)
        )

        assert out.dtype == torch.float64


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestSubstitutionErrors:
    r'''Error condition tests for the substitution.'''

    def test_unknown_mode_raises(self) -> None:
        r'''An unrecognised mode raises ValueError.'''
        with pytest.raises(ValueError, match="mode must be"):
            SAESubstitution(
                _build_network(), _build_sae(), torch.zeros(4), 1.0,
                0, mode="bogus",
            )

    def test_non_positive_scale_raises(self) -> None:
        r'''A zero scale raises ValueError.'''
        with pytest.raises(ValueError, match="scale must be"):
            SAESubstitution(
                _build_network(), _build_sae(), torch.zeros(4), 0.0,
            )

    def test_mean_shape_mismatch_raises(self) -> None:
        r'''A centring vector of the wrong width raises ValueError.'''
        with pytest.raises(ValueError, match="mean has shape"):
            SAESubstitution(
                _build_network(), _build_sae(), torch.zeros(3), 1.0,
            )

    def test_out_of_range_layer_raises(self) -> None:
        r'''A layer index past the network raises IndexError.'''
        with pytest.raises(IndexError, match="out of range"):
            SAESubstitution(
                _build_network(n_blocks=2), _build_sae(),
                torch.zeros(4), 1.0, layer_index=2,
            )

    def test_non_positive_steps_per_forecast_raises(self) -> None:
        r'''A zero forecast length raises ValueError.'''
        with pytest.raises(ValueError, match="steps_per_forecast"):
            SAESubstitution(
                _build_network(), _build_sae(), torch.zeros(4), 1.0,
                steps_per_forecast=0,
            )

    def test_modify_without_feature_raises(self) -> None:
        r'''Modify mode without a feature index raises ValueError.'''
        with pytest.raises(ValueError, match="feature_index"):
            SAESubstitution(
                _build_network(), _build_sae(), torch.zeros(4), 1.0,
                0, mode="modify",
            )

    def test_modify_feature_out_of_range_raises(self) -> None:
        r'''A feature index past the dictionary raises ValueError.'''
        with pytest.raises(ValueError, match="feature_index"):
            SAESubstitution(
                _build_network(), _build_sae(n_dict=8), torch.zeros(4),
                1.0, 0, mode="modify", feature_index=8,
            )

    def test_modify_non_finite_gamma_raises(self) -> None:
        r'''A non-finite gamma raises ValueError.'''
        with pytest.raises(ValueError, match="gamma"):
            SAESubstitution(
                _build_network(), _build_sae(), torch.zeros(4), 1.0,
                0, mode="modify", feature_index=0, gamma=float("nan"),
            )

    def test_width_mismatch_at_call_raises(self) -> None:
        r'''A block output of the wrong width raises ValueError.'''
        substitution = SAESubstitution(
            _build_network(), _build_sae(), torch.zeros(4), 1.0, 0
        )

        with pytest.raises(ValueError, match="emits width"):
            substitution.reconstruct(torch.zeros(2, 3))

    def test_checkpoint_missing_fields_raises(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''A checkpoint without n_dict raises KeyError.'''
        path = tmp_path / "bad.pt"
        torch.save({"state_dict": {}, "n_input": 4, "k": 2}, path)

        with pytest.raises(KeyError, match="missing fields"):
            load_sae_checkpoint(str(path))

    def test_metadata_missing_scale_raises(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Metadata without a scale raises KeyError.'''
        path = tmp_path / "meta.npz"
        np.savez(path, mean=np.zeros(4, dtype=np.float32))

        with pytest.raises(KeyError, match="scale"):
            load_normalisation(str(path))


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestSubstitutionEdgeCases:
    r'''Boundary condition tests for the substitution.'''

    def test_explained_variance_nan_before_reconstruction(
            self,
    ) -> None:
        r'''Without any reconstruction the diagnostic is NaN.'''
        substitution = SAESubstitution(
            _build_network(), _build_sae(), torch.zeros(4), 1.0, 0,
            mode="identity",
        )

        assert np.isnan(substitution.explained_variance)

    def test_step_statistics_none_without_forecast_length(
            self,
    ) -> None:
        r'''Without steps_per_forecast no per-step table exists.'''
        substitution = SAESubstitution(
            _build_network(), _build_sae(), torch.zeros(4), 1.0, 0
        )

        assert substitution.step_statistics() is None

    def test_unvisited_steps_are_nan(self) -> None:
        r'''Steps with nothing reconstructed report NaN.'''
        network = _build_network()
        substitution = SAESubstitution(
            network, _build_sae(), torch.zeros(4), 1.0, 0,
            steps_per_forecast=3,
        )

        with substitution:
            _run_blocks(network, _make_input())
        stats = substitution.step_statistics()

        assert np.isfinite(stats["explained_variance"][0])
        assert np.isnan(stats["explained_variance"][1:]).all()
        assert np.isnan(stats["mean_signal_energy"][1:]).all()

    def test_modify_negative_one_gamma_removes_feature(self) -> None:
        r'''Gamma -1 removes the feature's decoder contribution.'''
        sae = _build_online_sae()
        hidden = _make_input()
        flat = hidden.reshape(-1, 4)
        feature = _partially_active_feature(sae, flat)
        substitution = SAESubstitution(
            _build_network(), sae, torch.zeros(4), 1.0, 0,
            mode="modify", feature_index=feature, gamma=-1.0,
        )

        actual = substitution.modify(hidden)

        torch.testing.assert_close(
            actual,
            _paper_modification(sae, hidden, feature, -1.0),
            atol=1e-5, rtol=1e-5,
        )

    def test_modify_gamma_below_negative_one_floors_at_zero(self) -> None:
        r'''Gamma < -1 sets the activation to zero, as gamma -1 does.'''
        sae = _build_online_sae()
        hidden = _make_input()
        feature = _partially_active_feature(sae, hidden.reshape(-1, 4))
        removed, floored = (
            SAESubstitution(
                _build_network(), sae, torch.zeros(4), 1.0, 0,
                mode="modify", feature_index=feature, gamma=gamma,
            ).modify(hidden)
            for gamma in (-1.0, -3.0)
        )

        assert torch.equal(floored, removed)
        assert not torch.equal(floored, hidden)

    def test_feature_change_is_gamma_times_alpha_above_floor(
            self,
    ) -> None:
        r'''The floor only acts where (1 + gamma) * alpha < 0.'''
        substitution = SAESubstitution(
            _build_network(), _build_sae(), torch.zeros(4), 1.0, 0,
            mode="modify", feature_index=0, gamma=-0.5,
        )
        acts = torch.tensor([0.0, 0.3, 2.0])

        kept = substitution._feature_change(acts)
        substitution.gamma = -2.5
        floored = substitution._feature_change(acts)

        assert torch.equal(kept, -0.5 * acts)
        torch.testing.assert_close(floored, -acts)

    def test_step_statistics_report_zero_modified_outside_modify(
            self,
    ) -> None:
        r'''Other modes report no modified tokens.'''
        network = _build_network()
        substitution = SAESubstitution(
            network, _build_sae(), torch.zeros(4), 1.0, 0,
            steps_per_forecast=1,
        )

        with substitution:
            _run_blocks(network, _make_input())
        stats = substitution.step_statistics()

        np.testing.assert_array_equal(
            stats["n_modified_tokens"], np.array([0])
        )

    def test_exit_without_enter_is_noop(self) -> None:
        r'''Exiting without entering leaves no handle behind.'''
        substitution = SAESubstitution(
            _build_network(), _build_sae(), torch.zeros(4), 1.0, 0
        )

        substitution.__exit__()

        assert substitution._handle is None

    def test_negative_layer_index_selects_last_block(self) -> None:
        r'''A negative index addresses blocks from the end.'''
        network = _build_network(n_blocks=3)

        substitution = SAESubstitution(
            network, _build_sae(), torch.zeros(4), 1.0,
            layer_index=-1,
        )

        assert substitution.block is network.blocks[-1]

    def test_metadata_without_optional_keys(
            self,
            tmp_path: pathlib.Path,
    ) -> None:
        r'''Metadata with only mean and scale yields empty info.'''
        path = tmp_path / "meta.npz"
        np.savez(
            path, mean=np.zeros(4, dtype=np.float32),
            scale=np.float64(1.0),
        )

        _, _, info = load_normalisation(str(path))

        assert info == {}


def test_load_checkpoint_with_token_conditioned_mean(
        tmp_path: pathlib.Path,
) -> None:
    sae = _build_sae()
    token_mean = torch.arange(5 * 4, dtype=torch.float32).reshape(5, 4)
    sae.act_mean = token_mean.clone()
    path = tmp_path / "token_sae.pt"
    torch.save(
        {
            "state_dict": sae.state_dict(),
            "n_input": sae.n_input,
            "n_dict": sae.n_dict,
            "k": sae.k,
            "k_aux": sae.k_aux,
            "aux_alpha": sae.aux_alpha,
            "normalisation_mode": "token_centered_mean_norm",
        },
        path,
    )

    loaded = load_sae_checkpoint(str(path))

    assert loaded.act_mean.shape == (5, 4)
    torch.testing.assert_close(loaded.act_mean, token_mean)
    assert loaded.normalisation_mode == "token_centered_mean_norm"


def test_substitution_centres_each_token_before_flattening() -> None:
    network = _build_network()
    sae = _build_sae()
    inputs = _make_input(n_tokens=5)
    mean = torch.arange(5 * 4, dtype=torch.float32).reshape(5, 4) / 10.0
    scale = 1.7
    hidden = network.blocks[1](network.blocks[0](inputs))
    normalised = (hidden - mean.unsqueeze(0)) * scale
    recon_flat, _, _ = sae(normalised.reshape(-1, 4))
    replaced = (
        recon_flat.reshape(hidden.shape) / scale + mean.unsqueeze(0)
    )
    expected = network.blocks[2](replaced)

    with SAESubstitution(network, sae, mean, scale, 1):
        actual = _run_blocks(network, inputs)

    torch.testing.assert_close(actual, expected)


def test_substitution_rejects_token_mean_with_wrong_token_count() -> None:
    substitution = SAESubstitution(
        _build_network(), _build_sae(), torch.zeros(4, 4), 1.0, 1,
    )

    with pytest.raises(ValueError, match="token-conditioned mean"):
        substitution.reconstruct(torch.zeros(2, 5, 4))
