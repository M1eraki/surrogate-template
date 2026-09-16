from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def read_eval_script(name: str) -> str:
    return (REPO_ROOT / "evaluation" / name).read_text()


def test_spectral_scripts_use_det_crps_forecasts_instead_of_nemb512() -> None:
    script_names = [
        "spectral_fidelity_era5.py",
        "spatial_power_spectrum.py",
    ]

    for script_name in script_names:
        text = read_eval_script(script_name)
        assert "det_crps_forecast_10ens_mean" in text
        assert "det_crps_forecast_10ens_member0" in text
        assert "FLOW_NEMB512_SEED1" not in text
        assert "flow_forecast_nemb512_ens10_seed1" not in text


def test_plot_spectral_fidelity_knows_det_crps_model_keys() -> None:
    text = read_eval_script("spectral_fidelity_era5.py")
    assert '"det_crps_mean"' in text
    assert '"det_crps_member0"' in text


def test_spectral_fidelity_registers_det_crps_ens4_variants() -> None:
    text = read_eval_script("spectral_fidelity_era5.py")

    assert "det_crps_ens4_forecast_10ens_mean" in text
    assert "det_crps_ens4_forecast_10ens_member0" in text
    assert '"det_crps_ens4_mean"' in text
    assert '"det_crps_ens4_member0"' in text


def test_spectral_plot_draws_only_selected_comparison_models() -> None:
    text = read_eval_script("plot_spectral_fidelity_era5.py")

    assert 'model_keys = cache["model_keys"]' in text
    assert 'PLOT_MODEL_KEYS = (\n    "mymodel",\n    "lonrope_det",' in text
    assert "for model_key in PLOT_MODEL_KEYS:" in text
