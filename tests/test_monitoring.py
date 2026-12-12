"""Monitoring: windows, the simulated incident, and the month check (drift + performance)."""

import numpy as np
import pandas as pd
from conftest import FAILURE, make_dataset

from predictive_maintenance.config import PdMConfig
from predictive_maintenance.dataset import AzurePdMDataset
from predictive_maintenance.feature_store import FeatureStore
from predictive_maintenance.monitoring import (
    RecalibratedDataset,
    check_month,
    month_rows,
    recalibrate,
)

# A larger fleet for the drift tests: 30 machines, 2 months, noisy sensors, no failures.
# (Drift tests need hundreds of rows; the shared 2-machine test data is too small.)
SHIFT = pd.Timestamp("2015-02-08")
START, END = pd.Timestamp("2015-02-08"), pd.Timestamp("2015-03-01")


class AlarmOnErrors:
    """Stand-in champion: alarms when error1 happened in the last 48 h."""

    def predict(self, df):
        proba = (df.error1_count_48h > 0).astype(float)
        return pd.DataFrame({"failure_probability": proba, "alarm": proba.astype(int)})


def fleet(tmp_path, shift: bool) -> AzurePdMDataset:
    rng = np.random.default_rng(0)
    hours = pd.date_range("2015-01-01 06:00", "2015-03-01 06:00", freq="h")
    machines = np.arange(1, 31)
    tel = pd.DataFrame(
        {"datetime": np.tile(hours, len(machines)), "machineID": np.repeat(machines, len(hours))}
    )
    for s, mean, sd in [("volt", 170, 15), ("rotate", 450, 50), ("pressure", 100, 10)]:
        tel[s] = rng.normal(mean, sd, len(tel))
    tel["vibration"] = rng.normal(40, 5, len(tel))
    if shift:
        recalibrate(tel, SHIFT, 1.15)
    ds = AzurePdMDataset(PdMConfig(raw_dir=tmp_path, processed_dir=tmp_path))
    ds.tables = {
        "telemetry": tel,
        "errors": pd.DataFrame({"datetime": [], "machineID": [], "errorID": []}),
        "maint": pd.DataFrame(
            {
                "datetime": [pd.Timestamp("2014-12-01")] * 4 * len(machines),
                "machineID": np.repeat(machines, 4),
                "comp": ["comp1", "comp2", "comp3", "comp4"] * len(machines),
            }
        ),
        "failures": pd.DataFrame({"datetime": [], "machineID": [], "failure": []}),
        "machines": pd.DataFrame(
            {"machineID": machines, "model": ["model1", "model2"] * 15, "age": machines}
        ),
    }
    for empty in ("errors", "failures"):  # no rows, but the right column types
        ds.tables[empty] = ds.tables[empty].astype(
            {"datetime": "datetime64[ns]", "machineID": "int64"}
        )
    return ds


def check_fleet(tmp_path, shift: bool):
    ds = fleet(tmp_path, shift)
    store = FeatureStore(ds.tables, ds.config)
    return check_month(
        store, ds.build_grid(), AlarmOnErrors(), START, END, START, tmp_path / "report.html"
    )


def test_window_ending_puts_the_last_month_in_test():
    c = PdMConfig().window_ending(pd.Timestamp("2016-01-01"))
    assert c.validation_end == pd.Timestamp("2015-12-01")
    assert c.train_end == pd.Timestamp("2015-11-01")
    assert c.test_end == pd.Timestamp("2016-01-01")
    assert c.processed_dir.name.endswith("_until_2016-01")


def test_recalibration_changes_only_even_machines_after_the_start(tmp_path):
    start = pd.Timestamp("2015-01-13")
    clean = make_dataset(tmp_path / "a")
    shifted = RecalibratedDataset(make_dataset(tmp_path / "b").config, start=start)
    shifted.ingest()
    a, b = clean.tables["telemetry"], shifted.tables["telemetry"]
    ratio = b.pressure / a.pressure
    affected = (a.datetime >= start) & (a.machineID % 2 == 0)
    assert np.allclose(ratio[affected], 1.15)
    assert np.allclose(ratio[~affected], 1.0)
    assert shifted.fingerprint() != clean.fingerprint()


def test_month_rows_only_keep_labels_known_at_the_end(dataset):
    dataset.ingest()
    start, end = pd.Timestamp("2015-01-13"), pd.Timestamp("2015-01-20")
    rows = month_rows(dataset.build_grid(), start, end, horizon=24)
    assert rows.datetime.min() >= start
    assert rows.datetime.max() < end - pd.Timedelta(24, unit="h")


def test_stable_fleet_shows_no_drift(tmp_path):
    report = check_fleet(tmp_path, shift=False)
    assert not report.drift.drifted, report.drift.drifted_columns
    assert report.drift.report_path.exists()


def test_recalibration_is_detected_as_pressure_drift(tmp_path):
    report = check_fleet(tmp_path, shift=True)
    assert report.drift.drifted
    assert report.drift.drifted_columns
    assert all(c.startswith("pressure") for c in report.drift.drifted_columns)


def test_performance_is_measured_against_real_failures(tmp_path, dataset):
    dataset.ingest()
    store = FeatureStore(dataset.tables, dataset.config)
    start = pd.Timestamp("2015-01-08 06:00")
    report = check_month(
        store,
        dataset.build_grid(),
        AlarmOnErrors(),
        start,
        pd.Timestamp("2015-01-20"),
        start,
        tmp_path / "report.html",
    )
    # error1 comes 30 h before FAILURE and stays in the 48 h count afterwards, while the
    # label covers only the 24 h before FAILURE: every failure row is caught (recall 1),
    # but some alarms come too early or after the repair (precision < 1)
    assert start < FAILURE
    assert report.failures > 0
    assert report.recall == 1.0
    assert 0 < report.precision < 1
