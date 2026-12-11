"""Model adapter: threshold choice, metrics, and the saved model's output."""

import mlflow
import numpy as np
import pandas as pd

from predictive_maintenance.models import (
    FailureRiskModel,
    LightGBMModel,
    best_f1_threshold,
    load_split,
)


def test_threshold_separates_the_classes():
    y = pd.Series([0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.8, 0.9])
    assert best_f1_threshold(y, proba) == 0.8


def test_threshold_falls_back_without_failures():
    assert best_f1_threshold(pd.Series([0, 0, 0]), np.array([0.1, 0.5, 0.9])) == 0.5


def test_lightgbm_adapter_trains_and_saves_a_working_model(dataset, tmp_path):
    splits = dataset.run()
    model = LightGBMModel("tiny", {"n_estimators": 20, "min_child_samples": 1})
    model.fit(splits)
    metrics = model.evaluate(splits)
    assert {"precision", "recall", "f1", "threshold", "val_f1"} <= metrics.keys()
    assert 0.0 <= metrics["threshold"] <= 1.0

    # What MLflow stores must load back and answer with probability + alarm
    path = tmp_path / "saved"
    mlflow.pyfunc.save_model(
        path, python_model=FailureRiskModel(model.estimator, model.features, model.threshold)
    )
    X, _ = load_split(splits.test)
    out = mlflow.pyfunc.load_model(str(path)).predict(X.head(4))
    assert list(out.columns) == ["failure_probability", "alarm"]
    assert out.failure_probability.between(0, 1).all()
    assert set(out.alarm) <= {0, 1}
