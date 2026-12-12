"""Step 9: is the champion still trustworthy? Check one month of production, retrain if not.

Run:
  uv run python -m predictive_maintenance.monitoring --month 2015-12
  uv run python -m predictive_maintenance.monitoring --month 2015-12 --simulate recalibration

For the month, the flow:
1. replays production: every machine every 3 h, through the feature store and the
   @champion (what the API would have answered; nobody called it for a whole month)
2. data drift: the month's sensor + error features vs the champion's training period
3. performance: labels arrive 24 h late, so by the end of the month we know which
   alarms were right: recall, precision, PR-AUC
4. if drift OR performance below the floor → retrain on a window ending at this month,
   and the gate compares the new candidates with the champion ON THE SAME test month

--simulate recalibration: from 2015-10-01, pressure sensors on even-numbered machines
read 15% high (a recalibration gone wrong). The real 2015 data barely drifts; this shows
what the loop does when something does change.
"""

import argparse
import logging
from dataclasses import dataclass, replace

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from mlops_platform.config import settings
from mlops_platform.core.registry import CHAMPION, champion_version, load_champion
from mlops_platform.monitoring.drift import DriftResult, detect_drift
from mlops_platform.pipelines.training import run_training
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE
from sklearn.metrics import average_precision_score

from predictive_maintenance.config import PdMConfig
from predictive_maintenance.dataset import AzurePdMDataset
from predictive_maintenance.feature_store import FeatureStore, inputs_for
from predictive_maintenance.features import ERROR_TYPES, KEYS, SENSORS
from predictive_maintenance.pipeline import MODEL_NAME, candidates

log = logging.getLogger(__name__)

RECALIBRATION_START = pd.Timestamp("2015-10-01")
DRIFT_SHARE = 0.1  # retrain if >= 10% of the 21 watched features drifted (3 columns)
PR_AUC_FLOOR = 0.9  # retrain if the month's PR-AUC falls below this
REFERENCE_ROWS = 50_000  # sample of the training period, enough for the drift tests
TRAIN_END_TAG = "train_end"  # on each model version: where its training data stopped


# ------------------------------------------------------------- the simulation
def recalibrate(telemetry: pd.DataFrame, start: pd.Timestamp, factor: float) -> None:
    """In place: from `start`, pressure on even-numbered machines reads `factor` high."""
    affected = (telemetry.datetime >= start) & (telemetry.machineID % 2 == 0)
    telemetry.loc[affected, "pressure"] *= factor


class RecalibratedDataset(AzurePdMDataset):
    """The same data, except: from `start`, pressure on even machines reads `factor` high."""

    def __init__(
        self,
        config: PdMConfig | None = None,
        start: pd.Timestamp = RECALIBRATION_START,
        factor: float = 1.15,
    ):
        super().__init__(config)
        self.start, self.factor = start, factor
        processed = self.config.processed_dir
        self.config = replace(
            self.config, processed_dir=processed.with_name(f"{processed.name}_recalibrated")
        )

    def ingest(self) -> None:
        super().ingest()
        recalibrate(self.tables["telemetry"], self.start, self.factor)
        log.warning(
            "SIMULATION: pressure x%.2f on even machines from %s", self.factor, self.start.date()
        )

    def fingerprint(self) -> str:
        return f"{super().fingerprint()}+recalibrated-{self.start:%Y%m%d}"


def make_dataset(simulate: str | None, config: PdMConfig | None = None) -> AzurePdMDataset:
    if simulate is None:
        return AzurePdMDataset(config)
    if simulate == "recalibration":
        return RecalibratedDataset(config)
    raise ValueError(f"Unknown simulation '{simulate}' (available: recalibration)")


# ---------------------------------------------------------------- the checks
@dataclass
class MonthReport:
    start: pd.Timestamp
    end: pd.Timestamp
    rows: int
    failures: int
    drift: DriftResult
    pr_auc: float
    recall: float
    precision: float
    alarms: int

    @property
    def needs_retraining(self) -> bool:
        return self.drift.drifted or self.pr_auc < PR_AUC_FLOOR

    def summary(self) -> str:
        return (
            f"{self.start:%Y-%m-%d} → {self.end:%Y-%m-%d}: {self.rows:,} predictions, "
            f"{self.failures} failure rows, {self.alarms} alarms | "
            f"PR-AUC {self.pr_auc:.3f} (floor {PR_AUC_FLOOR}), "
            f"recall {self.recall:.3f}, precision {self.precision:.3f} | "
            f"drifted features {self.drift.share:.0%} (alarm at {DRIFT_SHARE:.0%}): "
            f"{', '.join(self.drift.drifted_columns) or 'none'}"
        )


def month_rows(grid: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, horizon: int):
    """Prediction rows in [start, end) whose label is already known at `end`."""
    known = end - pd.Timedelta(horizon, unit="h")
    return grid[(grid.datetime >= start) & (grid.datetime < known)].reset_index(drop=True)


def drift_features(feature_names: list[str]) -> list[str]:
    """The features watched for drift: what the sensors and error logs report (21 columns).

    Left out on purpose: days_since_*, age and model_*. They follow the calendar and the
    fleet (a machine ages every month), so they "drift" every month without anything
    being wrong, and would drown the real signal.
    """
    return [c for c in feature_names if c.startswith(tuple(SENSORS + ERROR_TYPES))]


def check_month(
    store: FeatureStore,
    grid: pd.DataFrame,
    model,
    start: pd.Timestamp,
    end: pd.Timestamp,
    reference_end: pd.Timestamp,
    report_path,
    horizon: int = 24,
) -> MonthReport:
    """Replay [start, end) through `model`, then check drift and performance."""
    month = month_rows(grid, start, end, horizon)
    inputs = store.rows(month[KEYS])
    out = model.predict(inputs_for(model, inputs))

    # Drift: this month's features vs (a sample of) the champion's training period
    past = grid[grid.datetime < reference_end]
    past = past.sample(min(len(past), REFERENCE_ROWS), random_state=0)
    monitored = drift_features(store.feature_names)
    reference, current = store.tabular(past)[monitored], inputs[monitored]
    drift = detect_drift(reference, current, report_path, DRIFT_SHARE)

    # Performance: compare the alarms with what really happened (labels, 24 h later)
    y, alarm = month.label.to_numpy(), out.alarm.to_numpy()
    hits = int((alarm & y).sum())
    return MonthReport(
        start=start,
        end=end,
        rows=len(month),
        failures=int(y.sum()),
        drift=drift,
        pr_auc=float(average_precision_score(y, out.failure_probability)) if y.any() else np.nan,
        recall=hits / y.sum() if y.any() else np.nan,
        precision=hits / alarm.sum() if alarm.any() else np.nan,
        alarms=int(alarm.sum()),
    )


def registry() -> MlflowClient:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    return MlflowClient()


def champion_train_end(model_name: str) -> pd.Timestamp:
    """Where the champion's training data stopped (tag set at retraining; default otherwise)."""
    mv = registry().get_model_version_by_alias(model_name, CHAMPION)
    tag = mv.tags.get(TRAIN_END_TAG)
    return pd.Timestamp(tag) if tag else PdMConfig().train_end


def champion_scorer(store: FeatureStore, model):
    """Scores the current champion on a split's test data (for a fair gate comparison)."""

    def score(splits) -> float:
        test = pd.read_parquet(splits.test)
        out = model.predict(inputs_for(model, store.rows(test[KEYS])))
        return float(average_precision_score(test.label, out.failure_probability))

    return score


# ------------------------------------------------------------------ the flow
@task(cache_policy=NO_CACHE)
def monitor(dataset: AzurePdMDataset, start: pd.Timestamp, end: pd.Timestamp):
    logger = get_run_logger()
    dataset.ingest()
    dataset.validate()
    store = FeatureStore(dataset.tables, dataset.config)
    model = load_champion(MODEL_NAME)
    reference_end = champion_train_end(MODEL_NAME)
    tag = "_recalibrated" if isinstance(dataset, RecalibratedDataset) else ""
    report_path = settings.monitoring_dir / MODEL_NAME / f"drift_{start:%Y-%m}{tag}.html"
    report = check_month(
        store,
        dataset.build_grid(),
        model,
        start,
        end,
        reference_end,
        report_path,
        dataset.config.horizon_hours,
    )
    logger.info("Champion v%s on %s", champion_version(MODEL_NAME), report.summary())
    logger.info("Drift report: %s", report_path)
    return report, store, model


@flow(name="pdm-monitoring", log_prints=True)
def pdm_monitoring(month: str, simulate: str | None = None, moment: bool = False) -> None:
    start = pd.Timestamp(month)
    end = start + pd.DateOffset(months=1)
    report, store, model = monitor(make_dataset(simulate), start, end)

    if not report.needs_retraining:
        print(f"OK: no action needed for {month}. The champion stays.")
        return
    reasons = []
    if report.drift.drifted:
        reasons.append(f"data drift in {', '.join(report.drift.drifted_columns)}")
    if report.pr_auc < PR_AUC_FLOOR:
        reasons.append(f"PR-AUC {report.pr_auc:.3f} < {PR_AUC_FLOOR}")
    print(f"RETRAINING because of {' and '.join(reasons)}")

    window = make_dataset(simulate, PdMConfig().window_ending(end))
    result = run_training(
        window,
        candidates(moment),
        metric="pr_auc",
        model_name=MODEL_NAME,
        score_champion=champion_scorer(store, model),
    )
    registry().set_model_version_tag(
        MODEL_NAME, result.version, TRAIN_END_TAG, str(window.config.train_end)
    )
    print(result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Monitor one month of production")
    parser.add_argument("--month", required=True, help="e.g. 2015-12")
    parser.add_argument("--simulate", choices=["recalibration"], default=None)
    parser.add_argument("--moment", action="store_true", help="also retrain MOMENT candidates")
    args = parser.parse_args()
    pdm_monitoring(args.month, args.simulate, args.moment)
