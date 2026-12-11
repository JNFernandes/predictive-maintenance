"""Shared test data: a tiny hand-made dataset where we know every right answer.

2 machines, hourly telemetry 2015-01-01 06:00 → 2015-01-20 06:00.
Machine 1: error1 30 h before its comp1 failure on 2015-01-10 06:00, then comp1 replaced.
Machine 2: never fails, never replaced.
"""

import pandas as pd
import pytest

from predictive_maintenance.config import PdMConfig
from predictive_maintenance.dataset import AzurePdMDataset

FAILURE = pd.Timestamp("2015-01-10 06:00")
OLD_REPLACEMENT = pd.Timestamp("2014-12-01 06:00")


def make_tables() -> dict[str, pd.DataFrame]:
    hours = pd.date_range("2015-01-01 06:00", "2015-01-20 06:00", freq="h")
    telemetry = pd.concat(
        [pd.DataFrame({"datetime": hours, "machineID": m}) for m in (1, 2)], ignore_index=True
    )
    telemetry[["volt", "rotate", "pressure", "vibration"]] = [170.0, 450.0, 100.0, 40.0]
    return {
        "telemetry": telemetry,
        "errors": pd.DataFrame(
            {
                "datetime": [FAILURE - pd.Timedelta(30, unit="h")],
                "machineID": [1],
                "errorID": ["error1"],
            }
        ),
        "maint": pd.DataFrame(
            {
                "datetime": [OLD_REPLACEMENT, FAILURE],
                "machineID": [1, 1],
                "comp": ["comp1", "comp1"],
            }
        ),
        "failures": pd.DataFrame({"datetime": [FAILURE], "machineID": [1], "failure": ["comp1"]}),
        "machines": pd.DataFrame(
            {"machineID": [1, 2], "model": ["model3", "model1"], "age": [18, 5]}
        ),
    }


def write_raw(raw_dir, modify=None):
    """Write the tables as CSVs. `modify(tables)` can change them first."""
    tables = make_tables()
    if modify is not None:
        tables = modify(tables)
    raw_dir.mkdir(parents=True)
    for name, df in tables.items():
        df.to_csv(raw_dir / f"PdM_{name}.csv", index=False)


def make_dataset(tmp_path, modify=None) -> AzurePdMDataset:
    write_raw(tmp_path / "raw", modify)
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


@pytest.fixture
def dataset(tmp_path):
    return make_dataset(tmp_path)
