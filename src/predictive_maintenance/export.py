"""Export the current @champion to a plain folder, for serving without the registry.

Run:  uv run python -m predictive_maintenance.export     → models/champion/

Docker needs this: the MLflow registry on your machine stores Windows paths
(C:/Users/...) that don't exist inside a Linux container. A folder with the model
files works anywhere. The API serves it when PDM_MODEL_DIR points to it.
"""

import logging
import shutil

import mlflow
from mlops_platform.config import ROOT, settings
from mlops_platform.core.registry import champion_uri, champion_version

from predictive_maintenance.pipeline import MODEL_NAME

log = logging.getLogger(__name__)

EXPORT_DIR = ROOT / "models" / "champion"


def export_champion(target=EXPORT_DIR) -> str:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    version = champion_version(MODEL_NAME)
    if target.exists():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    mlflow.artifacts.download_artifacts(artifact_uri=champion_uri(MODEL_NAME), dst_path=str(target))
    (target / "VERSION").write_text(version)
    log.info("Exported %s v%s → %s", MODEL_NAME, version, target)
    return version


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    export_champion()
