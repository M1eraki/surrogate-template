# -*- coding: utf-8 -*-
r'''Tests that SAE evaluation defaults to the best-validation checkpoint.

Training writes ``sae_best.pt`` (lowest validation reconstruction loss)
beside the final ``sae.pt``. Every evaluation entry point that loads a
dictionary defaults to the former and can be switched back explicitly.
'''

# System modules
import importlib
from pathlib import Path

# External modules
import numpy as np
import pytest
from hydra import compose, initialize_config_dir

# Internal modules
import evaluation.sae.feature_atlas as feature_atlas
import evaluation.sae.plot_sae_normalisation_comparison as comparison
import evaluation.sae.plot_sae_reconstruction as reconstruction


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_MODULES = (
    "evaluation.sae.plot_sae_single_feature",
    "evaluation.sae.plot_sae_peak_feature_weather",
    "evaluation.sae.plot_sae_activation_frequency_magnitude",
    "evaluation.sae.compute_sae_top10_mean_correlation",
)


# -----------------------------------------------------------
# Helper functions
# -----------------------------------------------------------

def _compose(config_name: str, overrides: list) -> object:
    r'''Compose one SAE config from the workspace config root.'''
    with initialize_config_dir(
            config_dir=str(PROJECT_ROOT / "configs"),
            version_base=None,
    ):
        return compose(config_name=config_name, overrides=overrides)


def _create_sweep(root: Path) -> None:
    r'''Create one point with both checkpoints and one with sae.pt only.'''
    both = root / "dict_m8_k2"
    final_only = root / "dict_m8_k4"
    both.mkdir()
    final_only.mkdir()
    (both / "sae.pt").touch()
    (both / "sae_best.pt").touch()
    (final_only / "sae.pt").touch()


# -----------------------------------------------------------
# Functional tests
# -----------------------------------------------------------

class TestBestCheckpointDefaultsFunctional:
    r'''Configured and discovered checkpoints default to sae_best.pt.'''

    @pytest.mark.parametrize(
        ("config_name", "key"),
        [
            ("sae/sae_atlas", "sae_path"),
            ("sae/sae_spectrum", "sae_path"),
        ],
    )
    def test_hydra_configs_default_to_best(
            self,
            config_name: str,
            key: str,
    ) -> None:
        r'''Atlas and spectrum configs select sae_best.pt.'''
        cfg = _compose(config_name, [])

        assert cfg[key].endswith("dict_m4096_k32/sae_best.pt")

    @pytest.mark.parametrize(
        "config_name", ["sae/sae_atlas", "sae/sae_spectrum"],
    )
    def test_hydra_configs_switch_to_final(self, config_name: str) -> None:
        r'''sae_checkpoint=sae.pt restores the final checkpoint.'''
        cfg = _compose(config_name, ["sae_checkpoint=sae.pt"])

        assert cfg.sae_path.endswith("dict_m4096_k32/sae.pt")

    def test_forecast_config_defaults_to_best_and_switches(self) -> None:
        r'''forecast_sae uses sae_best.pt unless sae.checkpoint is set.'''
        default = _compose("sae/forecast_sae", [])
        final = _compose("sae/forecast_sae", ["sae.checkpoint=sae.pt"])

        assert default.sae.sae_path.endswith("dict_m4096_k32/sae_best.pt")
        assert final.sae.sae_path.endswith("dict_m4096_k32/sae.pt")

    @pytest.mark.parametrize("module_name", ENV_MODULES)
    def test_env_scripts_default_to_best(
            self,
            module_name: str,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''Environment-configured scripts default SAE_PATH to best.'''
        monkeypatch.delenv("SAE_PATH", raising=False)
        monkeypatch.delenv("SAE_CHECKPOINT", raising=False)

        module = importlib.reload(importlib.import_module(module_name))

        assert module.SAE_PATH.name == "sae_best.pt"

    @pytest.mark.parametrize("module_name", ENV_MODULES)
    def test_env_scripts_switch_to_final(
            self,
            module_name: str,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''SAE_CHECKPOINT=sae.pt restores the final checkpoint.'''
        monkeypatch.delenv("SAE_PATH", raising=False)
        monkeypatch.setenv("SAE_CHECKPOINT", "sae.pt")

        module = importlib.reload(importlib.import_module(module_name))

        assert module.SAE_PATH.name == "sae.pt"
        monkeypatch.delenv("SAE_CHECKPOINT")
        importlib.reload(module)

    def test_forecast_launcher_passes_checkpoint_and_suffix(self) -> None:
        r'''The launcher selects best and keeps its store name distinct.'''
        source = (
            PROJECT_ROOT / "scripts" / "run_forecast_sae_tmux.sh"
        ).read_text()

        assert 'SAE_CHECKPOINT="${SAE_CHECKPOINT:-sae_best.pt}"' in source
        assert '"sae.checkpoint=${SAE_CHECKPOINT}"' in source
        assert 'sae_best.pt) DEFAULT_EXP+="_best" ;;' in source


# -----------------------------------------------------------
# Unit tests
# -----------------------------------------------------------

class TestBestCheckpointDefaultsUnittest:
    r'''Sweep discovery and atlas provenance checks.'''

    def test_reconstruction_discovers_only_best_points(
            self,
            tmp_path: Path,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''Points without sae_best.pt are skipped and reported.'''
        _create_sweep(tmp_path)

        found = reconstruction._discover_dictionaries(tmp_path)

        assert [(m, k) for m, k, _ in found] == [(8, 2)]
        assert "dict_m8_k4" in capsys.readouterr().out

    def test_comparison_discovers_only_best_points(
            self,
            tmp_path: Path,
            capsys: pytest.CaptureFixture,
    ) -> None:
        r'''The normalisation comparison skips points lacking best.'''
        _create_sweep(tmp_path)

        found = comparison._discover_dictionaries(tmp_path)

        assert [(m, k) for m, k, _ in found] == [(8, 2)]
        assert "dict_m8_k4" in capsys.readouterr().out

    @pytest.mark.parametrize("module", [reconstruction, comparison])
    def test_discovery_switches_to_final(
            self,
            module: object,
            tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        r'''SAE_CHECKPOINT=sae.pt discovers every finished point.'''
        _create_sweep(tmp_path)
        monkeypatch.setattr(module, "SAE_CHECKPOINT", "sae.pt")

        found = module._discover_dictionaries(tmp_path)

        assert [(m, k) for m, k, _ in found] == [(8, 2), (8, 4)]

    def test_atlas_provenance_accepts_same_relative_checkpoint(self) -> None:
        r'''A repository-relative atlas path matches its absolute form.'''
        relative = "data/sae/layer7/dict_m4096_k64/sae_best.pt"
        atlas = {"sae_path": np.asarray(relative)}

        feature_atlas._validate_atlas_sae(
            atlas, feature_atlas._REPO_ROOT / relative,
        )

    def test_atlas_provenance_accepts_legacy_atlas(self) -> None:
        r'''Atlases without a recorded checkpoint are not rejected.'''
        feature_atlas._validate_atlas_sae({}, "anything/sae_best.pt")


# -----------------------------------------------------------
# Error tests
# -----------------------------------------------------------

class TestBestCheckpointDefaultsErrors:
    r'''Mismatched atlas and SAE checkpoints are refused.'''

    def test_atlas_provenance_rejects_other_checkpoint(self) -> None:
        r'''An atlas built with sae.pt cannot rank sae_best.pt features.'''
        atlas = {
            "sae_path": np.asarray(
                "data/sae/layer7/dict_m4096_k64/sae.pt"
            )
        }

        with pytest.raises(ValueError, match="Rebuild the atlas"):
            feature_atlas._validate_atlas_sae(
                atlas,
                feature_atlas._REPO_ROOT
                / "data/sae/layer7/dict_m4096_k64/sae_best.pt",
            )

    def test_discovery_reports_missing_best_checkpoints(
            self,
            tmp_path: Path,
    ) -> None:
        r'''A sweep with no sae_best.pt at all names the checkpoint.'''
        point = tmp_path / "dict_m8_k2"
        point.mkdir()
        (point / "sae.pt").touch()

        with pytest.raises(FileNotFoundError, match="sae_best.pt"):
            reconstruction._discover_dictionaries(tmp_path)
