"""LSTM challenger: reads the raw last 48 hours instead of summary features.

Inputs for each prediction row ("now"):
- sequence: the 48 hourly readings up to "now" of 9 signals
            (volt, rotate, pressure, vibration, error1..error5)            → (48, 9)
- static:   facts that are not a time series: days since each replacement,
            machine age and model                                          → (9,)

The LSTM reads the sequence hour by hour; its final memory is joined with the
static facts, and a small network turns that into a failure probability.
"""

import copy
import logging
import math
from dataclasses import dataclass
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
from mlops_platform.core.interfaces import DataSplits, ModelAdapter
from sklearn import metrics as skm
from torch import nn

from predictive_maintenance.features import CHANNELS, COMPONENTS
from predictive_maintenance.models.common import best_f1_threshold, classification_metrics

log = logging.getLogger(__name__)

SEQ_HOURS = 48
STATIC = [f"days_since_{c}" for c in COMPONENTS] + ["age"] + [f"model_{i}" for i in range(1, 5)]
NEVER_REPLACED_DAYS = 365.0  # stand-in for "no replacement in the log" (NaN)
# Flattened sequence columns, oldest hour first: volt_lag47, rotate_lag47, ..., error5_lag0
SEQ_COLUMNS = [f"{c}_lag{lag}" for lag in range(SEQ_HOURS - 1, -1, -1) for c in CHANNELS]


# ------------------------------------------------------------------- the network
class LSTMNet(nn.Module):
    def __init__(self, n_channels: int, n_static: int, hidden: int):
        super().__init__()
        self.lstm = nn.LSTM(n_channels, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden + n_static, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1)
        )

    def forward(self, seq: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        _, (memory, _) = self.lstm(seq)  # memory after reading the last hour
        return self.head(torch.cat([memory[-1], static], dim=1)).squeeze(1)  # logits


@dataclass
class Scaling:
    """Mean / std learned on the TRAINING months only, reused everywhere after."""

    seq_mean: np.ndarray
    seq_std: np.ndarray
    static_mean: np.ndarray
    static_std: np.ndarray

    def apply(self, seq: np.ndarray, static: np.ndarray):
        return (seq - self.seq_mean) / self.seq_std, (static - self.static_mean) / self.static_std


def predict_proba(net, scaling: Scaling, seq, static, batch: int = 2048) -> np.ndarray:
    net.eval()
    device = next(net.parameters()).device
    out = []
    with torch.no_grad():
        for i in range(0, len(seq), batch):
            s, st = scaling.apply(seq[i : i + batch], static[i : i + batch])
            logits = net(torch.from_numpy(s).to(device), torch.from_numpy(st).to(device))
            out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out)


# ------------------------------------------------------------------ the data
@dataclass
class HourlyStore:
    """The hourly signals written by the dataset (hourly.npz): machines × hours × 9."""

    values: np.ndarray
    machines: np.ndarray
    first: pd.Timestamp

    @classmethod
    def load(cls, path) -> "HourlyStore":
        d = np.load(path)
        return cls(d["values"], d["machines"], pd.Timestamp(str(d["first"])))

    def index(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Row → (machine position, hour position of "now") in the array."""
        m = np.searchsorted(self.machines, df.machineID.to_numpy())
        h = ((df.datetime - self.first) // pd.Timedelta(1, unit="h")).to_numpy()
        return m, h

    def windows(self, m: np.ndarray, h: np.ndarray) -> np.ndarray:
        """The SEQ_HOURS hours ending at "now", for each row → (rows, 48, 9)."""
        hours = h[:, None] + np.arange(-SEQ_HOURS + 1, 1)
        return self.values[m[:, None], hours]


@dataclass
class SplitData:
    m: np.ndarray
    h: np.ndarray
    static: np.ndarray
    y: np.ndarray

    @classmethod
    def load(cls, path, store: HourlyStore) -> "SplitData":
        df = pd.read_parquet(path)
        m, h = store.index(df)
        static = df[STATIC].fillna(NEVER_REPLACED_DAYS).to_numpy(np.float32)
        return cls(m, h, static, df.label.to_numpy(np.float32))


def sequence_frame(seq: np.ndarray, static: np.ndarray) -> pd.DataFrame:
    """Flatten (rows, 48, 9) + static into the table the saved model expects."""
    flat = pd.DataFrame(seq.reshape(len(seq), -1), columns=SEQ_COLUMNS)
    return pd.concat([flat, pd.DataFrame(static, columns=STATIC)], axis=1)


# ------------------------------------------------------------ the saved model
class SequenceRiskModel(mlflow.pyfunc.PythonModel):
    """What gets saved and served: flattened 48 h × 9 signals + static → probability + alarm."""

    def __init__(self, net: LSTMNet, scaling: Scaling, threshold: float):
        self.net = net.cpu()
        self.scaling = scaling
        self.threshold = threshold

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        seq = model_input[SEQ_COLUMNS].to_numpy(np.float32).reshape(-1, SEQ_HOURS, len(CHANNELS))
        static = model_input[STATIC].fillna(NEVER_REPLACED_DAYS).to_numpy(np.float32)
        proba = predict_proba(self.net, self.scaling, seq, static)
        return pd.DataFrame(
            {"failure_probability": proba, "alarm": (proba >= self.threshold).astype(int)}
        )


# --------------------------------------------------------------- the adapter
class LSTMModel(ModelAdapter):
    DEFAULTS = {"hidden": 64, "epochs": 6, "batch_size": 512, "learning_rate": 0.002, "seed": 42}

    def __init__(self, name: str, params: dict[str, Any] | None = None):
        self.name = name
        self.hp = {**self.DEFAULTS, **(params or {})}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def params(self) -> dict[str, Any]:
        return {**self.hp, "seq_hours": SEQ_HOURS, "device": self.device.type}

    def _batch(self, data: SplitData, rows: np.ndarray):
        seq, static = self.scaling.apply(
            self.store.windows(data.m[rows], data.h[rows]), data.static[rows]
        )
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(self.device)  # noqa: E731
        return to(seq), to(static), to(data.y[rows])

    def _proba(self, data: SplitData) -> np.ndarray:
        return predict_proba(
            self.net, self.scaling, self.store.windows(data.m, data.h), data.static
        )

    def fit(self, splits: DataSplits) -> None:
        if splits.validation is None:
            raise ValueError("LSTMModel needs a validation split to choose the threshold")
        torch.manual_seed(self.hp["seed"])
        rng = np.random.default_rng(self.hp["seed"])

        self.store = HourlyStore.load(splits.train.parent / "hourly.npz")
        train = SplitData.load(splits.train, self.store)
        val = SplitData.load(splits.validation, self.store)

        # Scaling from training months only (sensor channels; error counts stay as-is)
        past = self.store.values[:, : train.h.max() + 1]
        seq_mean = past.mean(axis=(0, 1))
        seq_std = past.std(axis=(0, 1))
        n_sensors = 4
        seq_mean[n_sensors:], seq_std[n_sensors:] = 0.0, 1.0
        self.scaling = Scaling(
            seq_mean.astype(np.float32),
            np.clip(seq_std, 1e-6, None).astype(np.float32),
            train.static.mean(axis=0),
            np.clip(train.static.std(axis=0), 1e-6, None),
        )

        self.net = LSTMNet(len(CHANNELS), len(STATIC), self.hp["hidden"]).to(self.device)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.hp["learning_rate"])
        positive_share = train.y.mean()
        # Failures are ~2% of rows: weight them up (square root keeps it moderate)
        pos_weight = torch.tensor(math.sqrt((1 - positive_share) / positive_share))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(self.device))

        best_ap, best_state = -1.0, None
        for epoch in range(self.hp["epochs"]):
            self.net.train()
            order = rng.permutation(len(train.y))
            total = 0.0
            for i in range(0, len(order), self.hp["batch_size"]):
                seq, static, y = self._batch(train, order[i : i + self.hp["batch_size"]])
                loss = loss_fn(self.net(seq, static), y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(y)

            val_ap = skm.average_precision_score(val.y, self._proba(val))
            mlflow.log_metrics(
                {"epoch_train_loss": total / len(order), "epoch_val_pr_auc": val_ap}, step=epoch
            )
            log.info(
                "[%s] epoch %d  loss=%.4f  val_pr_auc=%.4f",
                self.name,
                epoch + 1,
                total / len(order),
                val_ap,
            )
            if val_ap > best_ap:  # keep the best epoch (early stopping on validation)
                best_ap, best_state = val_ap, copy.deepcopy(self.net.state_dict())

        self.net.load_state_dict(best_state)
        val_proba = self._proba(val)
        self.threshold = best_f1_threshold(pd.Series(val.y), val_proba)
        self.validation_metrics = classification_metrics(val.y, val_proba, self.threshold, "val_")
        rows = np.arange(5)
        self._input_example = sequence_frame(
            self.store.windows(train.m[rows], train.h[rows]), train.static[rows]
        )

    def evaluate(self, splits: DataSplits) -> dict[str, float]:
        test = SplitData.load(splits.test, self.store)
        return {
            **classification_metrics(test.y, self._proba(test), self.threshold),
            **self.validation_metrics,
            "threshold": self.threshold,
        }

    def log_model(self) -> str:
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=SequenceRiskModel(copy.deepcopy(self.net), self.scaling, self.threshold),
            input_example=self._input_example,
            pip_requirements=["torch", "pandas", "numpy", "scikit-learn"],
        )
        return info.model_uri
