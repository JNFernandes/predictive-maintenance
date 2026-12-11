"""LSTM challenger: correct windows, and a saved model that works."""

import mlflow
import numpy as np
import pandas as pd
from conftest import FAILURE

from predictive_maintenance.features import CHANNELS
from predictive_maintenance.models.lstm_model import (
    SEQ_COLUMNS,
    SEQ_HOURS,
    STATIC,
    HourlyStore,
    LSTMModel,
    SequenceRiskModel,
    SplitData,
    sequence_frame,
)


def test_windows_are_the_48_hours_ending_at_now(dataset):
    splits = dataset.run()
    store = HourlyStore.load(splits.train.parent / "hourly.npz")
    assert store.values.shape[2] == len(CHANNELS)

    now = pd.DataFrame({"machineID": [1], "datetime": [FAILURE - pd.Timedelta(6, unit="h")]})
    window = store.windows(*store.index(now))[0]
    assert window.shape == (SEQ_HOURS, len(CHANNELS))
    # error1 happened 30 h before the failure = 24 h before "now" → 24 h from the window's end
    error1 = window[:, CHANNELS.index("error1")]
    assert error1.sum() == 1
    assert error1[SEQ_HOURS - 1 - 24] == 1


def test_sequence_frame_has_the_saved_model_columns():
    seq = np.zeros((2, SEQ_HOURS, len(CHANNELS)), dtype=np.float32)
    frame = sequence_frame(seq, np.zeros((2, len(STATIC)), dtype=np.float32))
    assert list(frame.columns) == SEQ_COLUMNS + STATIC
    assert len(SEQ_COLUMNS) == SEQ_HOURS * len(CHANNELS)


def test_lstm_trains_and_saves_a_working_model(dataset, tmp_path):
    splits = dataset.run()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    with mlflow.start_run():  # fit() logs per-epoch metrics into the active run
        model = LSTMModel("tiny", {"epochs": 1, "hidden": 8, "batch_size": 64})
        model.fit(splits)
        metrics = model.evaluate(splits)
    assert 0.0 <= metrics["threshold"] <= 1.0

    path = tmp_path / "saved"
    mlflow.pyfunc.save_model(
        path, python_model=SequenceRiskModel(model.net, model.scaling, model.threshold)
    )
    test = SplitData.load(splits.test, model.store)
    rows = np.arange(3)
    inputs = sequence_frame(model.store.windows(test.m[rows], test.h[rows]), test.static[rows])
    out = mlflow.pyfunc.load_model(str(path)).predict(inputs)
    assert list(out.columns) == ["failure_probability", "alarm"]
    assert out.failure_probability.between(0, 1).all()
