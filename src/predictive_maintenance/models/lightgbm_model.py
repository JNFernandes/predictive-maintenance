"""LightGBM: gradient-boosted trees on the 30 engineered features.

Trains on the train months, picks the alarm threshold on the validation months, and
reports metrics on the test months. What it saves to MLflow is a FailureRiskModel:
features in → failure probability + alarm (0/1) out.
"""

from typing import Any

import lightgbm as lgb
import mlflow
import pandas as pd
from mlops_platform.core.interfaces import DataSplits, ModelAdapter

from predictive_maintenance.models.common import (
    best_f1_threshold,
    classification_metrics,
    load_split,
)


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
