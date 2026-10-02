import numpy as np
import pandas as pd
import pytest

from evaluation.sae.plot_sae_european_heatwave_daily_max_feature import (
    _event_output_path,
    build_parser,
    kelvin_to_celsius,
    validate_t2m_fields,
)


def test_map_and_colormap_defaults_match_requested_europe_domain():
    args = build_parser().parse_args([])

    assert args.lon_min == -10.0
    assert args.lon_max == 60.0
    assert args.lat_min == 30.0
    assert args.lat_max == 70.0
    assert args.t2m_cmap == "Spectral_r"


def test_kelvin_to_celsius():
    values = np.asarray([273.15, 303.15])

    np.testing.assert_allclose(kelvin_to_celsius(values), [0.0, 30.0])


def test_validate_t2m_fields_requires_daily_model_grid():
    validate_t2m_fields(np.zeros((3, 64, 32)), n_days=3)

    with pytest.raises(ValueError, match=r"\(3, 64, 32\)"):
        validate_t2m_fields(np.zeros((3, 32, 64)), n_days=3)


def test_event_output_path_identifies_heatwave_and_dates(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        "evaluation.sae.plot_sae_european_heatwave_daily_max_feature."
        "OUTPUT_DIR",
        tmp_path,
    )
    event = pd.Series({
        "event_id": 2,
        "start_date": pd.Timestamp("2020-07-27"),
        "end_date": pd.Timestamp("2020-07-31"),
    })

    assert _event_output_path(event).name == (
        "event_02_20200727_20200731_daily_max_feature_t2m.png"
    )
