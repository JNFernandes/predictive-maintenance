"""Training pipeline: the platform's standard flow with this project's dataset and models.

Run:  uv run python -m predictive_maintenance.pipeline
"""

import logging

from mlops_platform.pipelines.training import run_training
from prefect import flow

from predictive_maintenance.dataset import AzurePdMDataset
from predictive_maintenance.models import LightGBMModel

MODEL_NAME = "predictive_maintenance"  # the name in the MLflow model registry


def candidates() -> list[LightGBMModel]:
    return [
        LightGBMModel("lightgbm"),
        # Same model, but rare failures count ~50x more during training
        LightGBMModel("lightgbm_balanced", {"class_weight": "balanced"}),
    ]


@flow(name="pdm-training", log_prints=True)
def pdm_training(metric: str = "pr_auc", min_delta: float = 0.0) -> None:
    result = run_training(
        AzurePdMDataset(),
        candidates(),
        metric=metric,
        min_delta=min_delta,
        model_name=MODEL_NAME,
    )
    print(result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    pdm_training()
