"""Training pipeline: the platform's standard flow with this project's dataset and models.

Run:  uv run python -m predictive_maintenance.pipeline            (LightGBM + LSTM, ~2 min)
      uv run python -m predictive_maintenance.pipeline --moment   (+ 3 MOMENT candidates)
"""

import logging
import sys

from mlops_platform.pipelines.training import run_training
from prefect import flow

from predictive_maintenance.dataset import AzurePdMDataset
from predictive_maintenance.models import LightGBMModel, LSTMModel, MomentModel

MODEL_NAME = "predictive_maintenance"  # the name in the MLflow model registry


def candidates(moment: bool = False) -> list:
    models = [
        LightGBMModel("lightgbm"),
        # Same model, but rare failures count ~50x more during training
        LightGBMModel("lightgbm_balanced", {"class_weight": "balanced"}),
        # Step 6: reads the raw last 48 h instead of summary features
        LSTMModel("lstm"),
    ]
    if moment:  # Step 7: pretrained time-series transformer, three ways
        models += [
            MomentModel("moment_frozen", "frozen"),
            MomentModel("moment_finetuned", "finetuned"),
            MomentModel("moment_hybrid", "hybrid"),
        ]
    return models


@flow(name="pdm-training", log_prints=True)
def pdm_training(metric: str = "pr_auc", min_delta: float = 0.0, moment: bool = False) -> None:
    result = run_training(
        AzurePdMDataset(),
        candidates(moment),
        metric=metric,
        min_delta=min_delta,
        model_name=MODEL_NAME,
    )
    print(result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    pdm_training(moment="--moment" in sys.argv)
