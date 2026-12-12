"""Feature store: serving builds exactly the inputs training used (no skew)."""

import numpy as np
import pandas as pd
import pytest
from conftest import FAILURE

from predictive_maintenance.feature_store import FeatureStore, UnknownRequest
from predictive_maintenance.models.lstm_model import SEQ_COLUMNS, HourlyStore
from predictive_maintenance.models.moment_model import MOMENT_COLUMNS, sensor_windows


@pytest.fixture
def store_and_splits(dataset):
    splits = dataset.run()
    return FeatureStore(dataset.tables, dataset.config), splits


def test_serving_features_equal_training_features(store_and_splits):
    store, splits = store_and_splits
    trained = pd.read_parquet(splits.test)
    served = store.rows(trained[["machineID", "datetime"]])
    pd.testing.assert_frame_equal(
        served[store.feature_names],
        trained[store.feature_names].reset_index(drop=True),
        check_dtype=False,
    )


def test_serving_sequences_equal_training_sequences(store_and_splits):
    store, splits = store_and_splits
    trained = pd.read_parquet(splits.test)
    served = store.rows(trained[["machineID", "datetime"]])
    hourly = HourlyStore.load(splits.train.parent / "hourly.npz")
    m, h = hourly.index(trained)
    moment = sensor_windows(hourly, m, h).reshape(len(trained), -1)
    lstm = hourly.windows(m, h).reshape(len(trained), -1)
    np.testing.assert_array_equal(served[MOMENT_COLUMNS].to_numpy(), moment)
    np.testing.assert_array_equal(served[SEQ_COLUMNS].to_numpy(), lstm)


@pytest.mark.parametrize(
    ("machine", "when", "message"),
    [
        (99, FAILURE, "Unknown machineID"),
        (1, FAILURE + pd.Timedelta(30, unit="min"), "on the hour"),
        (1, pd.Timestamp("2015-01-02 06:00"), "history"),  # less than 7 days of data
        (1, pd.Timestamp("2016-01-01 06:00"), "between"),  # after the data ends
    ],
)
def test_store_refuses_what_it_cannot_answer(store_and_splits, machine, when, message):
    store, _ = store_and_splits
    with pytest.raises(UnknownRequest, match=message):
        store.rows(pd.DataFrame({"machineID": [machine], "datetime": [when]}))
