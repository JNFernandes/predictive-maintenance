"""Features: correct values, and never any information from the future."""

import pandas as pd
from conftest import FAILURE, OLD_REPLACEMENT, make_dataset

from predictive_maintenance.features import feature_columns


def features(ds) -> pd.DataFrame:
    return ds.add_features(ds.build_grid()).set_index(["machineID", "datetime"])


def h(n: int) -> pd.Timedelta:
    return pd.Timedelta(n, unit="h")


def test_thirty_features(dataset):
    rows = dataset.add_features(dataset.build_grid())
    assert len(feature_columns(rows)) == 30


def test_sensor_windows(dataset):
    row = features(dataset).loc[(1, FAILURE)]
    assert row["volt_mean_24h"] == 170.0  # telemetry is constant in the test data
    assert row["volt_std_24h"] == 0.0


def test_error_counts_cover_the_last_48_hours(dataset):
    f = features(dataset).loc[1]
    error_time = FAILURE - h(30)
    assert f.loc[error_time - h(3), "error1_count_48h"] == 0  # before the error
    assert f.loc[error_time, "error1_count_48h"] == 1  # the error hour itself
    assert f.loc[error_time + h(45), "error1_count_48h"] == 1  # 45 h later: still inside
    assert f.loc[error_time + h(48), "error1_count_48h"] == 0  # 48 h later: dropped out
    assert f["error2_count_48h"].sum() == 0


def test_days_since_replacement_is_strictly_before_now(dataset):
    f = features(dataset).loc[1]
    # At the failure moment, the replacement logged at that same moment must NOT count
    assert f.loc[FAILURE, "days_since_comp1"] == (FAILURE - OLD_REPLACEMENT).days
    # 3 h later it does count
    assert f.loc[FAILURE + h(3), "days_since_comp1"] == 3 / 24
    # never replaced → NaN
    assert features(dataset).loc[2, "days_since_comp1"].isna().all()


def test_machine_profile(dataset):
    f = features(dataset)
    m1 = f.loc[1].iloc[0]
    assert (m1["age"], m1["model_3"], m1["model_1"]) == (18, 1, 0)


def test_features_never_use_the_future(tmp_path):
    """Change everything AFTER a cut-off; no feature at or before the cut-off may move."""
    cutoff = pd.Timestamp("2015-01-08 06:00")

    def rewrite_future(tables):
        tel = tables["telemetry"]
        later = tel.datetime > cutoff
        tel.loc[later, ["volt", "rotate", "pressure", "vibration"]] *= 3
        late_error = pd.DataFrame(
            {"datetime": [cutoff + h(1)], "machineID": [2], "errorID": ["error5"]}
        )
        late_repair = pd.DataFrame(
            {"datetime": [cutoff + h(1)], "machineID": [2], "comp": ["comp4"]}
        )
        tables["errors"] = pd.concat([tables["errors"], late_error], ignore_index=True)
        tables["maint"] = pd.concat([tables["maint"], late_repair], ignore_index=True)
        return tables

    original = features(make_dataset(tmp_path / "a"))
    changed = features(make_dataset(tmp_path / "b", rewrite_future))

    cols = feature_columns(original.reset_index())
    past = original.index.get_level_values("datetime") <= cutoff
    pd.testing.assert_frame_equal(original.loc[past, cols], changed.loc[past, cols])
    # sanity check: the future really did change
    assert not original.loc[~past, cols].equals(changed.loc[~past, cols])
