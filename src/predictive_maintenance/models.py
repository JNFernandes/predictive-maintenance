"""Models for this project, plugged into the platform through the ModelAdapter contract.

LightGBMModel trains on the train months, picks the alarm threshold on the validation
months, and reports metrics on the test months. What it saves to MLflow is a
FailureRiskModel: features in → failure probability + alarm (0/1) out.
"""

from typing import Any

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from mlops_platform.core.interfaces import DataSplits, ModelAdapter
from sklearn import metrics as skm

from predictive_maintenance.features import feature_columns


def load_split(path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_parquet(path)
    return df[feature_columns(df)], df["label"]


def best_f1_threshold(y_true: pd.Series, proba: np.ndarray) -> float:
    """The probability cut-off that maximizes F1 (balance of precision and recall)."""
    if y_true.sum() == 0:  # no failures to tune on → fall back to the usual 0.5
        return 0.5
    precision, recall, thresholds = skm.precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])  # the last point has no threshold


def classification_metrics(y_true, proba, threshold: float, prefix: str = "") -> dict:
    alarm = (proba >= threshold).astype(int)
    out = {
        "precision": skm.precision_score(y_true, alarm, zero_division=0),
        "recall": skm.recall_score(y_true, alarm, zero_division=0),
        "f1": skm.f1_score(y_true, alarm, zero_division=0),
        "alarms_per_1000_rows": 1000 * alarm.mean(),
    }
    if 0 < y_true.sum() < len(y_true):  # these need both classes present
        out["pr_auc"] = skm.average_precision_score(y_true, proba)
        out["roc_auc"] = skm.roc_auc_score(y_true, proba)
    return {f"{prefix}{k}": float(v) for k, v in out.items()}


class FailureRiskModel(mlflow.pyfunc.PythonModel):
    """What gets saved and served: features in → probability + alarm out."""

    def __init__(self, estimator, features: list[str], threshold: float):
        self.estimator = estimator
        self.features = features
        self.threshold = threshold

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        proba = self.estimator.predict_proba(model_input[self.features])[:, 1]
        return pd.DataFrame(
            {"failure_probability": proba, "alarm": (proba >= self.threshold).astype(int)}
        )


class LightGBMModel(ModelAdapter):
    DEFAULTS = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "random_state": 42,
        "verbose": -1,
    }

    def __init__(self, name: str, params: dict[str, Any] | None = None):
        self.name = name
        self.lgbm_params = {**self.DEFAULTS, **(params or {})}

    def params(self) -> dict[str, Any]:
        return {k: v for k, v in self.lgbm_params.items() if k != "verbose"}

    def fit(self, splits: DataSplits) -> None:
        if splits.validation is None:
            raise ValueError("LightGBMModel needs a validation split to choose the threshold")
        X, y = load_split(splits.train)
        self.features = list(X.columns)
        self.estimator = lgb.LGBMClassifier(**self.lgbm_params).fit(X, y)

        # The alarm threshold is a decision: tune it on months the model never trained on
        Xv, yv = load_split(splits.validation)
        proba_v = self.estimator.predict_proba(Xv)[:, 1]
        self.threshold = best_f1_threshold(yv, proba_v)
        self.validation_metrics = classification_metrics(yv, proba_v, self.threshold, "val_")
        self._input_example = X.head(5)

    def evaluate(self, splits: DataSplits) -> dict[str, float]:
        """Test months only: the honest estimate of how it will do in the future."""
        Xt, yt = load_split(splits.test)
        proba = self.estimator.predict_proba(Xt)[:, 1]
        return {
            **classification_metrics(yt, proba, self.threshold),
            **self.validation_metrics,
            "threshold": self.threshold,
        }

    def log_model(self) -> str:
        importance = pd.Series(
            self.estimator.booster_.feature_importance("gain"), index=self.features
        ).sort_values(ascending=False)
        mlflow.log_dict(importance.round(1).to_dict(), "feature_importance.json")
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=FailureRiskModel(self.estimator, self.features, self.threshold),
            input_example=self._input_example,
            pip_requirements=["lightgbm", "pandas", "scikit-learn"],
        )
        return info.model_uri
