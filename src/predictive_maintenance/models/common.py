"""Shared by every model: loading a split, choosing the alarm threshold, metrics."""

import numpy as np
import pandas as pd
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
