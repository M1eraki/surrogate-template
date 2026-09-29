# -*- coding: utf-8 -*-
r'''Tests for MyModel/interpret/sae.py.

Covers the TopK sparse autoencoder, its initialisation and decoder
constraints, and the reconstruction loss with the AuxK revival term.
'''

# System modules

# External modules
import pytest
import torch

# Internal modules
from MyModel.interpret.sae import (
    TopKSAE,
    estimate_sae_loss,
    initialise_sae,
    remove_parallel_gradient,
    renormalise_decoder,
)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _build_sae(
        n_input: int = 8,
        n_dict: int = 32,
        k: int = 2,
        k_aux: int = 4,
        aux_alpha: float = 0.03125,
        seed: int = 19921225,
) -> TopKSAE:
    r'''Return a small initialised autoencoder for tests.'''
    sae = TopKSAE(
        n_input=n_input,
        n_dict=n_dict,
        k=k,
        k_aux=k_aux,
        aux_alpha=aux_alpha,
    )
    generator = torch.Generator().manual_seed(seed)
    initialise_sae(sae, generator=generator)
    return sae


def _make_activations(
        n_samples: int = 16,
        n_features: int = 8,
        seed: int = 19921225,
) -> torch.Tensor:
    r'''Return deterministic float32 activation vectors.'''
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(
        n_samples,
        n_features,
        generator=generator,
        dtype=torch.float32,
    )


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestSAEFunctional:
    r'''End-to-end tests for the TopK sparse autoencoder.'''

    def test_forward_returns_expected_shapes(self) -> None:
        r'''Forward returns reconstruction, acts and pre-acts.'''
        sae = _build_sae()
        in_tensor = _make_activations()

        recon, acts, pre_acts = sae(in_tensor)

        assert recon.shape == (16, 8)
        assert acts.shape == (16, 32)
        assert pre_acts.shape == (16, 32)

    def test_forward_enforces_exact_sparsity(self) -> None:
        r'''At most k latents are non-zero per sample.'''
        sae = _build_sae(k=2)
        in_tensor = _make_activations()

        _, acts, _ = sae(in_tensor)

        assert int((acts != 0).sum(dim=-1).max()) <= 2

    def test_training_step_reduces_loss(self) -> None:
        r'''A few Adam steps lower the reconstruction loss.'''
        sae = _build_sae()
        in_tensor = _make_activations(n_samples=64)
        optimiser = torch.optim.Adam(sae.parameters(), lr=1e-2)

        first, _ = estimate_sae_loss(sae, in_tensor, step=0)
        for step in range(20):
            loss, _ = estimate_sae_loss(sae, in_tensor, step=step)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            remove_parallel_gradient(sae)
            optimiser.step()
            renormalise_decoder(sae)
        last, _ = estimate_sae_loss(sae, in_tensor, step=20)

        assert float(last) < float(first)


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestSAEUnittest:
    r'''Isolated tests for autoencoder internals.'''

    def test_initialise_gives_unit_norm_decoder(self) -> None:
        r'''Initialisation puts decoder atoms on the unit sphere.'''
        sae = _build_sae()

        torch.testing.assert_close(
            sae.w_dec.norm(dim=-1),
            torch.ones(sae.n_dict),
            atol=1e-6,
            rtol=1e-6,
        )

    def test_initialise_ties_encoder_to_decoder(self) -> None:
        r'''Initialisation starts the encoder at the decoder.'''
        sae = _build_sae()

        torch.testing.assert_close(sae.w_enc, sae.w_dec)

    def test_initialise_without_generator_runs(self) -> None:
        r'''Initialisation works without an explicit generator.'''
        sae = TopKSAE(n_input=8, n_dict=16, k=2, k_aux=4)

        initialise_sae(sae)

        assert float(sae.w_dec.norm(dim=-1).min()) > 0.0

    def test_initialise_is_reproducible(self) -> None:
        r'''A seeded generator gives identical dictionaries.'''
        first = _build_sae(seed=19921225)
        second = _build_sae(seed=19921225)

        torch.testing.assert_close(first.w_dec, second.w_dec)

    def test_renormalise_restores_unit_norm(self) -> None:
        r'''Renormalisation rescales atoms back to unit norm.'''
        sae = _build_sae()
        with torch.no_grad():
            sae.w_dec.mul_(3.0)

        renormalise_decoder(sae)

        torch.testing.assert_close(
            sae.w_dec.norm(dim=-1),
            torch.ones(sae.n_dict),
            atol=1e-6,
            rtol=1e-6,
        )

    def test_remove_parallel_gradient_orthogonalises(self) -> None:
        r'''The radial decoder gradient component is removed.'''
        sae = _build_sae()
        loss, _ = estimate_sae_loss(
            sae, _make_activations(), step=0
        )
        loss.backward()

        remove_parallel_gradient(sae)

        radial = (sae.w_dec.grad * sae.w_dec).sum(dim=-1)
        torch.testing.assert_close(
            radial,
            torch.zeros(sae.n_dict),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_normalise_denormalise_roundtrip(self) -> None:
        r'''Denormalising inverts normalising.'''
        sae = _build_sae()
        sae.set_normalisation(torch.arange(8).float(), 2.0)
        raw = _make_activations()

        restored = sae.denormalise(sae.normalise(raw))

        torch.testing.assert_close(restored, raw, atol=1e-5,
                                   rtol=1e-5)

    def test_set_normalisation_stores_buffers(self) -> None:
        r'''set_normalisation writes the mean and scale buffers.'''
        sae = _build_sae()
        mean = torch.arange(8).float()

        sae.set_normalisation(mean, 3.5)

        torch.testing.assert_close(sae.act_mean, mean)
        assert float(sae.act_scale) == pytest.approx(3.5)

    def test_decode_uses_decoder_bias(self) -> None:
        r'''Decoding zero activations returns the decoder bias.'''
        sae = _build_sae()
        with torch.no_grad():
            sae.b_dec.fill_(0.5)

        decoded = sae.decode(torch.zeros(2, sae.n_dict))

        torch.testing.assert_close(
            decoded, torch.full((2, 8), 0.5)
        )

    def test_update_firing_records_step(self) -> None:
        r'''Firing atoms have their last-fired step updated.'''
        sae = _build_sae()
        acts = torch.zeros(2, sae.n_dict)
        acts[0, 3] = 1.0

        fired = sae.update_firing(acts, step=17)

        assert bool(fired[3])
        assert int(sae.last_fired[3]) == 17
        assert int(sae.last_fired[0]) == 0

    def test_dead_mask_flags_stale_atoms(self) -> None:
        r'''Atoms idle beyond the threshold count as dead.'''
        sae = _build_sae()
        sae.last_fired.fill_(0)
        sae.last_fired[5] = 90

        dead = sae.dead_mask(step=100, dead_after_steps=50)

        assert not bool(dead[5])
        assert bool(dead[0])

    def test_loss_metrics_report_exact_l0(self) -> None:
        r'''Reported L0 equals the configured k.'''
        sae = _build_sae(k=2)

        _, metrics = estimate_sae_loss(
            sae, _make_activations(), step=0
        )

        assert metrics["l0"] == pytest.approx(2.0)

    def test_auxk_term_increases_loss(self) -> None:
        r'''The AuxK term adds to the loss when atoms are dead.'''
        with_aux = _build_sae(aux_alpha=0.5)
        without_aux = _build_sae(aux_alpha=0.0)
        in_tensor = _make_activations()

        aux_loss, aux_metrics = estimate_sae_loss(
            with_aux, in_tensor, step=1000, dead_after_steps=10
        )
        plain_loss, _ = estimate_sae_loss(
            without_aux, in_tensor, step=1000, dead_after_steps=10
        )

        assert aux_metrics["dead_frac"] > 0.0
        assert float(aux_loss) > float(plain_loss)

    def test_loss_skips_auxk_without_dead_atoms(self) -> None:
        r'''No dead atoms means no auxiliary contribution.'''
        sae = _build_sae()

        _, metrics = estimate_sae_loss(
            sae, _make_activations(), step=0, dead_after_steps=10
        )

        assert metrics["dead_frac"] == 0.0


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestSAEErrors:
    r'''Error condition tests for the sparse autoencoder.'''

    def test_non_positive_n_input_raises(self) -> None:
        r'''A non-positive n_input raises ValueError.'''
        with pytest.raises(ValueError, match="n_input must be"):
            TopKSAE(n_input=0, n_dict=16, k=2, k_aux=2)

    def test_non_positive_n_dict_raises(self) -> None:
        r'''A non-positive n_dict raises ValueError.'''
        with pytest.raises(ValueError, match="n_dict must be"):
            TopKSAE(n_input=8, n_dict=-1, k=2, k_aux=2)

    def test_k_larger_than_dictionary_raises(self) -> None:
        r'''A k exceeding n_dict raises ValueError.'''
        with pytest.raises(ValueError, match="cannot exceed"):
            TopKSAE(n_input=8, n_dict=4, k=8, k_aux=2)

    def test_k_aux_larger_than_dictionary_raises(self) -> None:
        r'''A k_aux exceeding n_dict raises ValueError.'''
        with pytest.raises(ValueError, match="k_aux"):
            TopKSAE(n_input=8, n_dict=4, k=2, k_aux=8)

    def test_set_normalisation_rejects_wrong_shape(self) -> None:
        r'''A mean of the wrong shape raises ValueError.'''
        sae = _build_sae()

        with pytest.raises(ValueError, match="must have shape"):
            sae.set_normalisation(torch.zeros(3), 1.0)

    def test_forward_rejects_non_matrix_input(self) -> None:
        r'''A non two-dimensional input raises ValueError.'''
        sae = _build_sae()

        with pytest.raises(ValueError, match="n_samples"):
            sae(torch.zeros(2, 4, 8))

    def test_forward_rejects_wrong_feature_count(self) -> None:
        r'''An input of the wrong width raises ValueError.'''
        sae = _build_sae(n_input=8)

        with pytest.raises(ValueError, match="Expected 8 features"):
            sae(torch.zeros(2, 5))


# -----------------------------------------------------------
# Edge cases
# -----------------------------------------------------------

class TestSAEEdgeCases:
    r'''Boundary condition tests for the sparse autoencoder.'''

    def test_remove_parallel_gradient_without_grad(self) -> None:
        r'''Removing a missing decoder gradient is a no-op.'''
        sae = _build_sae()

        remove_parallel_gradient(sae)

        assert sae.w_dec.grad is None

    def test_dense_dictionary_keeps_all_latents(self) -> None:
        r'''With k equal to n_dict every latent may be kept.'''
        sae = _build_sae(n_dict=8, k=8, k_aux=8)

        _, acts, _ = sae(_make_activations())

        assert int((acts != 0).sum(dim=-1).max()) <= 8

    def test_single_sample_batch_is_supported(self) -> None:
        r'''A batch of one activation vector reconstructs.'''
        sae = _build_sae()

        recon, _, _ = sae(_make_activations(n_samples=1))

        assert recon.shape == (1, 8)

    def test_k_aux_capped_by_dead_count(self) -> None:
        r'''The AuxK term uses at most the number of dead atoms.'''
        sae = _build_sae(n_dict=32, k=2, k_aux=31)
        sae.last_fired.fill_(0)

        loss, metrics = estimate_sae_loss(
            sae,
            _make_activations(n_samples=2),
            step=1000,
            dead_after_steps=10,
        )

        assert torch.isfinite(loss)
        assert metrics["dead_frac"] > 0.0


def test_token_conditioned_normalisation_roundtrip() -> None:
    sae = _build_sae()
    mean = torch.arange(3 * 8, dtype=torch.float32).reshape(3, 8)
    raw = torch.randn(
        2, 3, 8, generator=torch.Generator().manual_seed(17)
    )

    sae.set_normalisation(mean, 2.5)
    restored = sae.denormalise(sae.normalise(raw))

    assert sae.act_mean.shape == (3, 8)
    torch.testing.assert_close(sae.act_mean, mean)
    torch.testing.assert_close(restored, raw)


def test_token_conditioned_normalisation_rejects_wrong_token_count() -> None:
    sae = _build_sae()
    sae.set_normalisation(torch.zeros(3, 8), 1.0)

    with pytest.raises(ValueError, match="token-conditioned mean"):
        sae.normalise(torch.zeros(2, 4, 8))


def test_state_dict_load_resizes_token_conditioned_mean_buffer() -> None:
    source = _build_sae()
    source.set_normalisation(torch.zeros(3, 8), 2.0)
    restored = _build_sae()

    restored.load_state_dict(source.state_dict())

    assert restored.act_mean.shape == (3, 8)
    torch.testing.assert_close(restored.act_mean, source.act_mean)
