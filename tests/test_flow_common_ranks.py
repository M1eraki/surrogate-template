import pandas as pd
import pytest

from MyModel.flow_sae.group_flow_times_by_dominant_feature import common_rank_tables


def test_common_ranks():
    stamps = pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01"])
    times = {step: pd.DataFrame(dict(time=stamps, feature_1=[4228]*3,
                                     feature_2=second, feature_3=third))
             for step, second, third in [(1, [5, 6, 5], [7, 7, 7]),
                                         (2, [5, 6, 6], [8, 8, 8]),
                                         (25, [5, 6, 5], [7, 7, 7])]}
    t = common_rank_tables(times, 3)
    a = t["A_pairs"].set_index(["position", "feature"])
    b = t["B_trajectories"].set_index(["position", "feature"])
    assert a.loc[(2, 5), "count"] == 5
    assert a.loc[(2, 5), "fraction"] == pytest.approx(5/9)
    assert b.loc[(2, 5), "fraction"] == pytest.approx(1/3)
    assert b.loc[(2, 6), "m02"] == 1
    assert pd.isna(t["B_times"].feature_2.iloc[2])
    assert t["summary"].changed_times.tolist() == [0, 1, 3]
    assert t["C_strict"].feature.tolist() == [4228]
    times[2] = times[2].iloc[::-1]
    with pytest.raises(ValueError, match="identical"):
        common_rank_tables(times, 3)


def test_step_rank_counts_keeps_rare_features_and_step_denominators():
    from MyModel.flow_sae.group_flow_times_by_dominant_feature import step_rank_counts

    tables = {25: pd.DataFrame(dict(feature_1=[11]*4, feature_2=[2, 2, 2, 8])),
              1: pd.DataFrame(dict(feature_1=[11]*4, feature_2=[8]*4))}
    counts = step_rank_counts(tables, positions=2)
    assert counts.groupby(["step", "position"])["count"].sum().tolist() == [4]*4
    shares = counts.set_index(["step", "position", "feature"]).fraction
    assert shares.loc[25, 2, 8] == .25
    assert shares.loc[1, 2, 8] == 1
    assert shares.loc[25, 2, 2] == .75


def test_separate_rank_panels(tmp_path, monkeypatch):
    from MyModel.flow_sae import group_flow_times_by_dominant_feature as g

    frame = pd.DataFrame({"time": pd.date_range("2020-01-01", periods=2),
                          **{f"feature_{p}": [p, p] for p in range(1, 11)}})
    other = frame.copy()
    other.loc[1, "feature_10"] = 20
    calls = []
    def record(table, output, dpi, **kwargs):
        calls.append((kwargs.get("stem"), sorted(table.position.unique())))
    monkeypatch.setattr(g, "plot_step_rank_counts", record)
    g.write_common_ranks({1: frame, 2: other}, 10, tmp_path, list(range(1, 11)), 15, 15)
    assert calls == [(None, [1, 2, 3, 4, 5]), ("step_rank_counts_6-10", [6, 7, 8, 9, 10])]
    lower = pd.read_csv(tmp_path / "step_rank_counts_6-10.csv")
    assert lower.loc[lower.feature == 20, "fraction"].item() == .5
