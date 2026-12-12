"""MOMENT challenger: correct 7-day windows, and all three modes train and save.

A tiny fake MOMENT stands in for the real one, so these tests need no download.
"""

from types import SimpleNamespace

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
from conftest import FAILURE, make_dataset
from torch import nn

from predictive_maintenance.features import SENSORS, feature_columns
from predictive_maintenance.models.lstm_model import HourlyStore
from predictive_maintenance.models.moment_model import (
    CONTEXT_HOURS,
    EMBED_DIM,
    MOMENT_COLUMNS,
    MomentModel,
    MomentRiskModel,
    embed,
    moment_frame,
    sensor_windows,
)


class FakeMoment(nn.Module):
    """Same interface as MOMENT's embed(): (n, 1, hours) → embeddings (n, 512)."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(1, EMBED_DIM)

    def embed(self, x_enc, input_mask):
        return SimpleNamespace(embeddings=self.proj(x_enc.mean(dim=2)))


def fake_loader(trainable: bool) -> FakeMoment:
    torch.manual_seed(0)
    return FakeMoment()


def hour_numbers(tables):
    """volt = hours since the start, so every window position can be checked."""
    t = tables["telemetry"]
    t["volt"] = ((t.datetime - t.datetime.min()) // pd.Timedelta(1, unit="h")).astype(float)
    return tables


def test_windows_are_the_168_hours_ending_at_now(tmp_path):
    splits = make_dataset(tmp_path, hour_numbers).run()
    store = HourlyStore.load(splits.train.parent / "hourly.npz")
    now = FAILURE - pd.Timedelta(6, unit="h")  # 8 days + 18 h after the first hour → hour 210
    m, h = store.index(pd.DataFrame({"machineID": [1], "datetime": [now]}))
    volt = sensor_windows(store, m, h)[0, :, SENSORS.index("volt")]
    assert volt.shape == (CONTEXT_HOURS,)
    assert volt[-1] == 210  # last position = "now"
    assert volt[0] == 210 - CONTEXT_HOURS + 1  # first position = 167 h earlier


def test_first_week_repeats_the_earliest_hour(tmp_path):
    splits = make_dataset(tmp_path, hour_numbers).run()
    store = HourlyStore.load(splits.train.parent / "hourly.npz")
    volt = sensor_windows(store, np.array([0]), np.array([50]))[0, :, 0]
    assert volt[0] == 0 and volt[-1] == 50  # no wrap-around into the end of the year


def test_embed_gives_one_block_per_sensor():
    windows = np.random.default_rng(0).normal(size=(3, CONTEXT_HOURS, len(SENSORS)))
    out = embed(fake_loader(False), windows.astype(np.float32))
    assert out.shape == (3, len(SENSORS) * EMBED_DIM)


@pytest.mark.parametrize("mode", ["frozen", "finetuned", "hybrid"])
def test_every_mode_trains_and_saves_a_working_model(dataset, tmp_path, mode):
    splits = dataset.run()
    model = MomentModel(mode, mode, {"finetune_rows": 32}, loader=fake_loader)
    model.fit(splits)
    metrics = model.evaluate(splits)
    assert {"precision", "recall", "f1", "threshold", "val_f1"} <= metrics.keys()

    # What MLflow stores must load back and answer with probability + alarm
    path = tmp_path / "saved"
    mlflow.pyfunc.save_model(
        path,
        python_model=MomentRiskModel(
            model.moment, mode, model.head, model.tabular, model.threshold
        ),
    )
    df = pd.read_parquet(splits.test).head(4)
    store = HourlyStore.load(splits.train.parent / "hourly.npz")
    frame = moment_frame(
        sensor_windows(store, *store.index(df)),
        df[feature_columns(df)] if mode == "hybrid" else None,
    )
    assert list(frame.columns[: len(MOMENT_COLUMNS)]) == MOMENT_COLUMNS
    out = mlflow.pyfunc.load_model(str(path)).predict(frame)
    assert list(out.columns) == ["failure_probability", "alarm"]
    assert out.failure_probability.between(0, 1).all()
