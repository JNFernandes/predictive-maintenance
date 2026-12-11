"""MOMENT challenger: a pretrained time-series transformer (AutonLab/MOMENT-1-small).

MOMENT reads each sensor's last 7 days (168 hourly values) and turns it into an
embedding of 512 numbers; with 4 sensors that is 2,048 numbers per prediction row.
Three ways to use it, one MLflow run each:

- frozen      MOMENT unchanged; a logistic regression learns on the embeddings
- finetuned   MOMENT's own weights are adjusted for our task, with a small head on top
- hybrid      frozen embeddings + the 30 tabular features, combined in LightGBM

Why 7 days and not 48 h: MOMENT normalizes every window by its own average. A 48 h
window that is entirely "running high" looks normal after that; a 7-day window still
contains normal hours to compare against, so the shift stays visible.

Training uses every failure row plus a random sample of normal rows (MOMENT on a CPU
is too slow for all 191,000); validation and test are always scored in full.
"""

import copy
import logging
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import torch
from mlops_platform.core.interfaces import DataSplits, ModelAdapter
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from predictive_maintenance.features import SENSORS, feature_columns
from predictive_maintenance.models.common import best_f1_threshold, classification_metrics
from predictive_maintenance.models.lstm_model import HourlyStore

log = logging.getLogger(__name__)

MOMENT_ID = "AutonLab/MOMENT-1-small"
CONTEXT_HOURS = 168  # 7 days
EMBED_DIM = 512  # per sensor
# Flattened input columns, oldest hour first: volt_ctx167, rotate_ctx167, ..., vibration_ctx0
MOMENT_COLUMNS = [f"{s}_ctx{lag}" for lag in range(CONTEXT_HOURS - 1, -1, -1) for s in SENSORS]
MODES = ("frozen", "finetuned", "hybrid")
# Uses your NVIDIA GPU when PyTorch was installed with CUDA, otherwise the CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_moment(trainable: bool = False):
    """Download (first time only) and load MOMENT in embedding mode."""
    from momentfm import MOMENTPipeline  # imported here so the rest of the project works without it

    model = MOMENTPipeline.from_pretrained(
        MOMENT_ID,
        model_kwargs={
            "task_name": "embedding",
            "freeze_encoder": not trainable,  # frozen by default; unlocked for fine-tuning
            "freeze_embedder": not trainable,
        },
    )
    model.init()
    return model


# Frozen embeddings never change, so the frozen and hybrid candidates compute them once
_EMBEDDING_CACHE: dict[tuple, np.ndarray] = {}


@lru_cache(maxsize=1)
def shared_frozen_moment():
    """One frozen MOMENT shared by the frozen and hybrid candidates (loaded once)."""
    return load_moment(trainable=False).to(DEVICE).eval()


# ------------------------------------------------------------------ the data
def sensor_windows(store: HourlyStore, m: np.ndarray, h: np.ndarray) -> np.ndarray:
    """The 168 hours ending at "now", sensors only → (rows, 168, 4).

    In the first week of the data there is less history: the earliest hour is repeated.
    """
    hours = np.clip(h[:, None] + np.arange(-CONTEXT_HOURS + 1, 1), 0, None)
    return store.values[m[:, None], hours][:, :, : len(SENSORS)]


def moment_frame(windows: np.ndarray, tabular: pd.DataFrame | None = None) -> pd.DataFrame:
    """Flatten (rows, 168, 4) (+ optional tabular features) into the saved model's input."""
    frame = pd.DataFrame(windows.reshape(len(windows), -1), columns=MOMENT_COLUMNS)
    if tabular is not None:
        frame = pd.concat([frame, tabular.reset_index(drop=True)], axis=1)
    return frame


def embed(moment, windows: np.ndarray, batch: int = 64, grad: bool = False) -> torch.Tensor:
    """(rows, 168, 4) → (rows, 2048): one 512-number embedding per sensor, side by side.

    The result stays on MOMENT's device (GPU or CPU); call .cpu() before .numpy().
    """
    n, hours, n_sensors = windows.shape
    # Each sensor becomes its own single-channel series: (rows * 4, 1, 168)
    x = torch.from_numpy(np.ascontiguousarray(windows.transpose(0, 2, 1))).reshape(-1, 1, hours)
    device = next(moment.parameters()).device
    out = []
    with torch.set_grad_enabled(grad):
        for i in range(0, len(x), batch * n_sensors):
            chunk = x[i : i + batch * n_sensors].to(device)
            mask = torch.ones(chunk.shape[0], hours, device=device)
            out.append(moment.embed(x_enc=chunk, input_mask=mask).embeddings)
    return torch.cat(out).reshape(n, n_sensors * EMBED_DIM)


# ------------------------------------------------------------ the saved model
class MomentRiskModel(mlflow.pyfunc.PythonModel):
    """Saved and served: 168 h × 4 sensors (+ 30 features for hybrid) → probability + alarm."""

    def __init__(self, moment, mode: str, head, tabular_features: list[str], threshold: float):
        self.moment = moment.eval()
        self.mode = mode
        self.head = head.eval() if isinstance(head, nn.Module) else head
        self.tabular_features = tabular_features
        self.threshold = threshold

    def load_context(self, context) -> None:
        """Saved on the CPU; when loaded on a machine with a GPU, move there."""
        self.moment.to(DEVICE)
        if isinstance(self.head, nn.Module):
            self.head.to(DEVICE)

    def probabilities(self, windows: np.ndarray, tabular: pd.DataFrame | None) -> np.ndarray:
        emb = embed(self.moment, windows)
        if self.mode == "finetuned":
            with torch.no_grad():
                return torch.sigmoid(self.head(emb)).squeeze(1).cpu().numpy()
        X = emb.cpu().numpy()
        if self.mode == "hybrid":
            X = np.hstack([X, tabular[self.tabular_features].to_numpy(np.float32)])
        return self.head.predict_proba(X)[:, 1]

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        windows = model_input[MOMENT_COLUMNS].to_numpy(np.float32)
        windows = windows.reshape(-1, CONTEXT_HOURS, len(SENSORS))
        proba = self.probabilities(windows, model_input)
        return pd.DataFrame(
            {"failure_probability": proba, "alarm": (proba >= self.threshold).astype(int)}
        )


# --------------------------------------------------------------- the adapter
class MomentModel(ModelAdapter):
    DEFAULTS = {
        "normal_per_failure": 5,  # training sample: all failure rows + 5 normal rows each
        "finetune_rows": 4000,  # rows used to adjust MOMENT itself (finetuned mode)
        "finetune_lr": 2e-5,
        "head_lr": 1e-3,
        "seed": 42,
    }

    def __init__(
        self,
        name: str,
        mode: str,
        params: dict[str, Any] | None = None,
        loader: Callable[[bool], Any] | None = None,  # tests pass a tiny fake MOMENT
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.name, self.mode = name, mode
        self.hp = {**self.DEFAULTS, **(params or {})}
        self.loader = loader

    def params(self) -> dict[str, Any]:
        return {
            **self.hp,
            "mode": self.mode,
            "moment": MOMENT_ID,
            "context_hours": CONTEXT_HOURS,
            "device": DEVICE,
        }

    # -- helpers ---------------------------------------------------------------
    def _moment(self, trainable: bool):
        if self.loader is not None:
            return self.loader(trainable).to(DEVICE)
        return load_moment(trainable=True) if trainable else shared_frozen_moment()

    def _rows(self, path, sample: bool):
        df = pd.read_parquet(path)
        if sample:  # every failure row + a random sample of normal rows
            rng = np.random.default_rng(self.hp["seed"])
            pos = np.flatnonzero(df.label == 1)
            neg = np.flatnonzero(df.label == 0)
            k = min(len(neg), self.hp["normal_per_failure"] * max(len(pos), 1))
            df = df.iloc[np.sort(np.r_[pos, rng.choice(neg, k, replace=False)])]
        m, h = self.store.index(df)
        return sensor_windows(self.store, m, h), df[feature_columns(df)], df.label.to_numpy()

    def _finetune(self, windows: np.ndarray, y: np.ndarray) -> None:
        """Adjust MOMENT + a small head on a balanced sample of training rows."""
        rng = np.random.default_rng(self.hp["seed"])
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        half = self.hp["finetune_rows"] // 2
        rows = np.r_[
            rng.choice(pos, min(half, len(pos)), replace=False),
            rng.choice(neg, min(half, len(neg)), replace=False),
        ]
        rng.shuffle(rows)
        self.moment.train()
        optimizer = torch.optim.AdamW(
            [
                {"params": self.moment.parameters(), "lr": self.hp["finetune_lr"]},
                {"params": self.head.parameters(), "lr": self.hp["head_lr"]},
            ]
        )
        loss_fn = nn.BCEWithLogitsLoss()
        batch = 16
        for step, i in enumerate(range(0, len(rows), batch)):
            b = rows[i : i + batch]
            logits = self.head(embed(self.moment, windows[b], grad=True)).squeeze(1)
            loss = loss_fn(logits, torch.from_numpy(y[b].astype(np.float32)).to(DEVICE))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            mlflow.log_metric("finetune_loss", loss.item(), step=step)
        self.moment.eval()

    def _frozen_embeddings(self, path, sample: bool, windows: np.ndarray) -> np.ndarray:
        """Embeddings from the shared frozen MOMENT, computed once per split."""
        key = (str(path), sample, self.hp["seed"], self.hp["normal_per_failure"], self.loader)
        if key not in _EMBEDDING_CACHE:
            log.info("[%s] embedding %d rows with MOMENT", self.name, len(windows))
            _EMBEDDING_CACHE[key] = embed(self.moment, windows).cpu().numpy()
        return _EMBEDDING_CACHE[key]

    def _proba(self, path, windows: np.ndarray, tabular: pd.DataFrame) -> np.ndarray:
        if self.mode == "finetuned":
            saved = MomentRiskModel(self.moment, self.mode, self.head, self.tabular, 0.5)
            return saved.probabilities(windows, tabular)
        X = self._frozen_embeddings(path, False, windows)
        if self.mode == "hybrid":
            X = np.hstack([X, tabular[self.tabular].to_numpy(np.float32)])
        return self.head.predict_proba(X)[:, 1]

    # -- the contract ----------------------------------------------------------
    def fit(self, splits: DataSplits) -> None:
        if splits.validation is None:
            raise ValueError("MomentModel needs a validation split to choose the threshold")
        torch.manual_seed(self.hp["seed"])
        self.store = HourlyStore.load(splits.train.parent / "hourly.npz")
        windows, tabular, y = self._rows(splits.train, sample=True)
        self.tabular = list(tabular.columns)
        log.info(
            "[%s] training on %d rows (%d failures) on %s", self.name, len(y), int(y.sum()), DEVICE
        )

        if self.mode == "finetuned":
            self.moment = copy.deepcopy(self._moment(trainable=True)).to(DEVICE)
            self.head = nn.Linear(len(SENSORS) * EMBED_DIM, 1).to(DEVICE)
            self._finetune(windows, y)
        else:
            self.moment = self._moment(trainable=False)
            X = self._frozen_embeddings(splits.train, True, windows)
            if self.mode == "frozen":
                self.head = make_pipeline(
                    StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)
                )
            else:  # hybrid: embeddings + the 30 tabular features
                X = np.hstack([X, tabular.to_numpy(np.float32)])
                self.head = lgb.LGBMClassifier(
                    n_estimators=300, learning_rate=0.05, colsample_bytree=0.3, verbose=-1
                )
            self.head.fit(X, y)

        val_windows, val_tabular, val_y = self._rows(splits.validation, sample=False)
        val_proba = self._proba(splits.validation, val_windows, val_tabular)
        self.threshold = best_f1_threshold(pd.Series(val_y), val_proba)
        self.validation_metrics = classification_metrics(val_y, val_proba, self.threshold, "val_")
        self._input_example = moment_frame(
            windows[:3], tabular.head(3) if self.mode == "hybrid" else None
        )

    def evaluate(self, splits: DataSplits) -> dict[str, float]:
        windows, tabular, y = self._rows(splits.test, sample=False)
        return {
            **classification_metrics(y, self._proba(splits.test, windows, tabular), self.threshold),
            **self.validation_metrics,
            "threshold": self.threshold,
        }

    def log_model(self) -> str:
        # Saved on the CPU so it loads anywhere; load_context moves it to a GPU if there is one
        head = copy.deepcopy(self.head).cpu() if isinstance(self.head, nn.Module) else self.head
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=MomentRiskModel(
                copy.deepcopy(self.moment).cpu(), self.mode, head, self.tabular, self.threshold
            ),
            input_example=self._input_example,
            pip_requirements=["momentfm", "torch", "lightgbm", "scikit-learn", "pandas"],
        )
        return info.model_uri