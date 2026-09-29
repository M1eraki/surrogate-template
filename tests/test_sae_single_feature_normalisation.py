import numpy as np
import pandas as pd
import torch

from evaluation.sae.plot_sae_single_feature import (
    FEATURE_COLUMNS,
    TOP_N_FEATURES,
    _load_events,
    _normalise_hidden_for_sae,
    _rank_and_composite_features,
)


def test_raw_hidden_is_token_centred_before_flattening() -> None:
    hidden = torch.arange(
        2 * 3 * 4, dtype=torch.float32,
    ).reshape(2, 3, 4)
    mean = torch.arange(3 * 4, dtype=torch.float32).reshape(3, 4)

    actual = _normalise_hidden_for_sae(hidden, mean, 2.0)

    expected = ((hidden - mean.unsqueeze(0)) * 2.0).reshape(-1, 4)
    assert actual.shape == (6, 4)
    torch.testing.assert_close(actual, expected)


def test_event_initial_states_use_peak_date(tmp_path) -> None:
    path = tmp_path / "events.csv"
    path.write_text(
        "event_id,start_date,peak_date\n"
        "1,2020-05-24,2020-05-26\n"
        "2,2020-06-06,2020-06-09\n"
    )

    events = _load_events(path, init_hour=6)

    assert events["init_time"].tolist() == [
        pd.Timestamp("2020-05-26T06:00:00"),
        pd.Timestamp("2020-06-09T06:00:00"),
    ]


def test_default_event_composite_selects_64_features_for_8_by_8_grid() -> None:
    assert TOP_N_FEATURES == 64
    assert FEATURE_COLUMNS == 8
    activations = np.broadcast_to(
        np.arange(80, dtype=np.float32), (7, 512, 80)
    ).copy()

    features, scores, maps = _rank_and_composite_features(
        activations, n_features=TOP_N_FEATURES
    )

    np.testing.assert_array_equal(features, np.arange(79, 15, -1))
    np.testing.assert_allclose(scores, features.astype(np.float64))
    assert maps.shape == (64, 32, 16)
    assert int(np.ceil(features.size / FEATURE_COLUMNS)) == 8
