"""AzurePdMDataset on a tiny hand-made dataset where we know every right answer."""

import pandas as pd
import pytest

from predictive_maintenance.config import PdMConfig
from predictive_maintenance.dataset import AzurePdMDataset

FAILURE = pd.Timestamp("2015-01-10 06:00")  # machine 1 fails here


def write_raw(raw_dir, telemetry_hours=None):
    """2 machines, hourly telemetry 2015-01-01 06:00 → 2015-01-20 06:00, one failure."""
    raw_dir.mkdir(parents=True)
    hours = pd.date_range("2015-01-01 06:00", "2015-01-20 06:00", freq="h")
    tel = pd.concat(
        [pd.DataFrame({"datetime": hours, "machineID": m}) for m in (1, 2)], ignore_index=True
    )
    tel[["volt", "rotate", "pressure", "vibration"]] = [170.0, 450.0, 100.0, 40.0]
    if telemetry_hours is not None:
        tel = telemetry_hours(tel)
    tables = {
        "telemetry": tel,
        "errors": pd.DataFrame(
            {
                "datetime": [FAILURE - pd.Timedelta(30, unit="h")],
                "machineID": [1],
                "errorID": ["error1"],
            }
        ),
        "maint": pd.DataFrame(
            {
                "datetime": [pd.Timestamp("2014-12-01 06:00"), FAILURE],
                "machineID": [1, 1],
                "comp": ["comp1", "comp1"],
            }
        ),
        "failures": pd.DataFrame({"datetime": [FAILURE], "machineID": [1], "failure": ["comp1"]}),
        "machines": pd.DataFrame(
            {"machineID": [1, 2], "model": ["model3", "model1"], "age": [18, 5]}
        ),
    }
    for name, df in tables.items():
        df.to_csv(raw_dir / f"PdM_{name}.csv", index=False)


@pytest.fixture
def dataset(tmp_path):
    write_raw(tmp_path / "raw")
    config = PdMConfig(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        train_end=pd.Timestamp("2015-01-13"),
        validation_end=pd.Timestamp("2015-01-16"),
    )
    ds = AzurePdMDataset(config)
    ds.ingest()
    ds.validate()
    return ds


def test_label_is_one_only_in_the_24h_before_the_failure(dataset):
    grid = dataset.build_grid()
    m1 = grid[grid.machineID == 1].set_index("datetime")

    positives = m1.index[m1.label == 1]
    assert positives.min() == FAILURE - pd.Timedelta(24, unit="h")  # 24 h before → 1
    assert positives.max() == FAILURE - pd.Timedelta(3, unit="h")  # last stride before → 1
    assert len(positives) == 8  # 24 h / 3 h stride
    assert m1.loc[FAILURE, "label"] == 0  # at the failure itself → 0
    assert m1.loc[FAILURE - pd.Timedelta(27, unit="h"), "label"] == 0
    assert set(m1.loc[positives, "component"]) == {"comp1"}
    assert grid[grid.machineID == 2].label.sum() == 0  # machine 2 never fails


def test_grid_respects_stride_lookback_and_horizon(dataset):
    grid = dataset.build_grid()
    first = pd.Timestamp("2015-01-01 06:00")
    last = pd.Timestamp("2015-01-20 06:00")
    assert grid.datetime.min() == first + pd.Timedelta(48, unit="h")  # full look-back
    assert grid.datetime.max() <= last - pd.Timedelta(24, unit="h")  # label is known
    steps = grid[grid.machineID == 1].datetime.diff().dropna().unique()
    assert list(steps) == [pd.Timedelta(3, unit="h")]


def test_split_leaves_gaps_before_each_boundary(dataset):
    splits = dataset.split()
    train = pd.read_parquet(splits.train)
    validation = pd.read_parquet(splits.validation)
    test = pd.read_parquet(splits.test)
    gap = pd.Timedelta(48, unit="h")

    assert train.datetime.max() < pd.Timestamp("2015-01-13") - gap + pd.Timedelta(1, unit="s")
    assert validation.datetime.min() >= pd.Timestamp("2015-01-13")
    assert validation.datetime.max() < pd.Timestamp("2015-01-16") - gap + pd.Timedelta(1, unit="s")
    assert test.datetime.min() >= pd.Timestamp("2015-01-16")
    # no training label looks past the boundary
    assert (train.datetime + pd.Timedelta(24, unit="h")).max() < pd.Timestamp("2015-01-13")


def test_validation_rejects_bad_data(tmp_path):
    write_raw(tmp_path / "raw", telemetry_hours=lambda t: t.drop(index=5))  # one missing hour
    ds = AzurePdMDataset(PdMConfig(raw_dir=tmp_path / "raw", processed_dir=tmp_path / "p"))
    ds.ingest()
    with pytest.raises(ValueError, match="different numbers of hourly rows"):
        ds.validate()


def test_missing_files_point_to_dvc(tmp_path):
    ds = AzurePdMDataset(PdMConfig(raw_dir=tmp_path / "nothing", processed_dir=tmp_path / "p"))
    with pytest.raises(FileNotFoundError, match="dvc pull"):
        ds.ingest()
