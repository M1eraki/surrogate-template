# -*- coding: utf-8 -*-
r'''Tests for SAE/cache normalisation-mode checks in evaluation/sae.

Every normalisation mode stores 1024-wide vectors, so a dictionary
applied to another mode's cache would run silently. These tests pin the
refusal in each evaluation entry point that pairs a cache with an SAE.
'''

# System modules
from pathlib import Path
from typing import Optional, Tuple

# External modules
import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

# Internal modules
import evaluation.sae.plot_sae_peak_feature_weather as peak_weather
import evaluation.sae.plot_sae_single_feature as single_feature
import MyModel.interpret.substitution as substitution
from evaluation.sae.feature_atlas import (
    _metadata_normalisation_mode,
    _validate_sae_cache_mode,
    atlas_task,
)
from evaluation.sae.sae_temporal_spectrum import spectrum_task
from MyModel.interpret import TopKSAE, initialise_sae


N_TOKENS = 512
N_INPUT = 4
N_DICT = 8


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _create_checkpoint(path: Path, mode: str) -> Path:
    r'''Write a tiny SAE checkpoint recording ``mode``.'''
    sae = TopKSAE(
        n_input=N_INPUT, n_dict=N_DICT, k=2, k_aux=2,
        normalisation_mode=mode,
    )
    initialise_sae(sae, generator=torch.Generator().manual_seed(19921225))
    torch.save(
        {
            "state_dict": sae.state_dict(),
            "n_input": N_INPUT,
            "n_dict": N_DICT,
            "k": 2,
            "k_aux": 2,
            "normalisation_mode": mode,
        },
        path,
    )
    return path


def _create_cache(
        directory: Path,
        mode: Optional[str],
        n_snapshots: int = 2,
) -> Tuple[Path, Path]:
    r'''Write a cache and metadata; ``mode=None`` omits the mode key.'''
    rng = np.random.default_rng(seed=19921225)
    cache_path = directory / "train.npy"
    meta_path = directory / "train_meta.npz"
    np.save(
        cache_path,
        rng.normal(size=(n_snapshots, N_TOKENS, N_INPUT)).astype(
            np.float16
        ),
    )
    entries = {
        "mean": np.zeros(N_INPUT, dtype=np.float32),
        "scale": np.float64(1.0),
        "times": np.arange(n_snapshots, dtype=np.float64) * 6.0,
        "token_lat": np.linspace(-80.0, 80.0, N_TOKENS),
    }
    if mode is not None:
        entries["normalisation_mode"] = np.asarray(mode)
    np.savez(meta_path, **entries)
    return cache_path, meta_path


def _make_atlas_config(
        cache_path: Path,
        meta_path: Path,
        sae_path: Path,
        out_dir: Path,
) -> object:
    r'''Build the minimal feature-atlas configuration.'''
    return OmegaConf.create(
        {
            "cache_path": str(cache_path),
            "meta_path": str(meta_path),
            "sae_path": str(sae_path),
            "out_dir": str(out_dir),
            "snapshots_per_batch": 1,
            "device": "cpu",
            "start_time": None,
            "end_time": None,
        }
    )


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestSaeCacheModeFunctional:
    r'''End-to-end checks through the evaluation entry points.'''

    def test_atlas_runs_when_modes_match(self, tmp_path: Path) -> None:
        r'''atlas_task writes the atlas for a matching SAE and cache.'''
        cache_path, meta_path = _create_cache(
            tmp_path, "centered_mean_norm",
        )
        sae_path = _create_checkpoint(
            tmp_path / "sae.pt", "centered_mean_norm",
        )
        out_dir = tmp_path / "atlas"

        atlas_task(
            _make_atlas_config(cache_path, meta_path, sae_path, out_dir)
        )

        assert (out_dir / "atlas.npz").is_file()
        assert (out_dir / "series.npy").is_file()

    def test_atlas_accepts_legacy_cache_with_centred_sae(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A cache without a recorded mode pairs with a centred SAE.'''
        cache_path, meta_path = _create_cache(tmp_path, None)
        sae_path = _create_checkpoint(
            tmp_path / "sae.pt", "centered_mean_norm",
        )
        out_dir = tmp_path / "atlas"

        atlas_task(
            _make_atlas_config(cache_path, meta_path, sae_path, out_dir)
        )

        assert (out_dir / "atlas.npz").is_file()


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestSaeCacheModeUnittest:
    r'''Isolated tests of the mode helpers.'''

    def test_metadata_mode_reads_npz_entry(self, tmp_path: Path) -> None:
        r'''The recorded mode is read from an opened npz archive.'''
        _, meta_path = _create_cache(tmp_path, "uncentered_rms")

        with np.load(meta_path) as metadata:
            mode = _metadata_normalisation_mode(metadata)

        assert mode == "uncentered_rms"

    def test_metadata_mode_defaults_to_centred(
            self,
            tmp_path: Path,
    ) -> None:
        r'''Legacy metadata without a mode means centered_mean_norm.'''
        _, meta_path = _create_cache(tmp_path, None)

        with np.load(meta_path) as metadata:
            mode = _metadata_normalisation_mode(metadata)

        assert mode == "centered_mean_norm"

    def test_metadata_mode_reads_info_dict(self) -> None:
        r'''The plain-string info of load_normalisation is accepted.'''
        info = {"normalisation_mode": "sample_centered_unit_norm"}

        assert _metadata_normalisation_mode(info) == (
            "sample_centered_unit_norm"
        )

    def test_validate_accepts_matching_modes(self) -> None:
        r'''Matching SAE and cache modes pass silently.'''
        sae = TopKSAE(
            n_input=N_INPUT, n_dict=N_DICT, k=2, k_aux=2,
            normalisation_mode="token_centered_mean_norm",
        )

        _validate_sae_cache_mode(
            sae, "token_centered_mean_norm", "meta.npz",
        )

    def test_validate_defaults_sae_without_mode_to_centred(self) -> None:
        r'''An SAE object lacking the attribute counts as centred.'''

        class _SaeStub:
            pass

        _validate_sae_cache_mode(
            _SaeStub(), "centered_mean_norm", "meta.npz",
        )


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestSaeCacheModeErrors:
    r'''Mismatched SAE and cache modes are refused.'''

    def test_validate_rejects_mismatch(self) -> None:
        r'''The helper names both modes and the metadata path.'''
        sae = TopKSAE(
            n_input=N_INPUT, n_dict=N_DICT, k=2, k_aux=2,
            normalisation_mode="sample_centered_unit_norm_online",
        )

        with pytest.raises(
            ValueError,
            match=r"sample_centered_unit_norm_online.*meta\.npz.*"
                  r"centered_mean_norm",
        ):
            _validate_sae_cache_mode(sae, "centered_mean_norm", "meta.npz")

    def test_atlas_refuses_mismatch_before_writing(
            self,
            tmp_path: Path,
    ) -> None:
        r'''atlas_task raises and writes nothing for a foreign SAE.'''
        cache_path, meta_path = _create_cache(
            tmp_path, "centered_mean_norm",
        )
        sae_path = _create_checkpoint(
            tmp_path / "sae.pt", "sample_centered_unit_norm",
        )
        out_dir = tmp_path / "atlas"

        with pytest.raises(ValueError, match="sample_centered_unit_norm"):
            atlas_task(
                _make_atlas_config(
                    cache_path, meta_path, sae_path, out_dir,
                )
            )
        assert not out_dir.exists()

    def test_spectrum_refuses_mismatch_before_writing(
            self,
            tmp_path: Path,
    ) -> None:
        r'''spectrum_task raises before creating its output directory.'''
        cache_path, meta_path = _create_cache(
            tmp_path, "token_centered_mean_norm",
        )
        sae_path = _create_checkpoint(
            tmp_path / "sae.pt", "uncentered_rms",
        )
        out_dir = tmp_path / "spectrum"
        cfg = OmegaConf.create(
            {
                "cache_path": str(cache_path),
                "meta_path": str(meta_path),
                "sae_path": str(sae_path),
                "out_dir": str(out_dir),
                "overwrite": False,
                "device": "cpu",
                "output_names": {
                    "series": "series.npy",
                    "scores": "scores.csv",
                    "summary": "summary.npz",
                    "figure": "figure.png",
                },
            }
        )

        with pytest.raises(ValueError, match="uncentered_rms"):
            spectrum_task(cfg)
        assert not out_dir.exists()

    def test_peak_weather_refuses_mismatch(
            self,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''_encode_feature refuses an SAE from another mode.'''
        sae_path = _create_checkpoint(
            tmp_path / "sae.pt", "uncentered_rms",
        )
        monkeypatch.setattr(peak_weather, "SAE_PATH", sae_path)
        monkeypatch.setattr(peak_weather, "DEVICE", "cpu")
        cache = np.zeros((1, N_TOKENS, N_INPUT), dtype=np.float32)

        with pytest.raises(ValueError, match="uncentered_rms"):
            peak_weather._encode_feature(
                cache, feature=0, cache_mode="centered_mean_norm",
            )

    @pytest.mark.parametrize(
        "runner",
        ["_run_events", "_run_event_top_features"],
    )
    def test_single_feature_refuses_mismatch_before_model_load(
            self,
            runner: str,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Both event runners refuse a foreign SAE before loading.'''

        class _DatasetStub:
            def close(self) -> None:
                pass

        def _fail_load_forecast() -> None:
            raise AssertionError("forecast model must not be loaded")

        sae = TopKSAE(
            n_input=N_INPUT, n_dict=N_DICT, k=2, k_aux=2,
            normalisation_mode="token_centered_mean_norm",
        )
        events = pd.DataFrame(
            {
                "event_id": [1],
                "peak_date": ["2020-01-01"],
                "init_time": [pd.Timestamp("2020-01-01")],
            }
        )
        monkeypatch.setattr(
            single_feature, "_load_events", lambda *args: events,
        )
        monkeypatch.setattr(
            single_feature,
            "_open_analysis",
            lambda path: (_DatasetStub(), "truth"),
        )
        monkeypatch.setattr(
            single_feature, "_load_forecast", _fail_load_forecast,
        )
        monkeypatch.setattr(
            substitution,
            "load_normalisation",
            lambda path: (
                torch.zeros(N_INPUT),
                1.0,
                {"normalisation_mode": "centered_mean_norm"},
            ),
        )
        monkeypatch.setattr(
            substitution,
            "load_sae_checkpoint",
            lambda path, map_location="cpu": sae,
        )

        with pytest.raises(ValueError, match="token_centered_mean_norm"):
            if runner == "_run_events":
                single_feature._run_events({}, feature=0)
            else:
                single_feature._run_event_top_features({})
