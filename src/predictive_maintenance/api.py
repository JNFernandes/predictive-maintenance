"""Prediction API: failure risk of a machine at a given hour, from the @champion model.

Run:     uv run uvicorn predictive_maintenance.api:app --port 8000
Docker:  docker compose up --build   (serves the model exported to models/champion)
Docs:    http://127.0.0.1:8000/docs
Metrics: http://127.0.0.1:8000/metrics

The client sends only (machineID, datetime). The feature store builds the inputs with
the training code, and whichever model is @champion answers (LightGBM, LSTM or MOMENT).
From the platform: champion loading and hot-swapping (ChampionHolder), Prometheus
metrics, and the inference log (every answer + its 30 features, for drift checks).
"""

import asyncio
import datetime as dt
import logging
import os
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import mlflow
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from mlops_platform.config import settings
from mlops_platform.serving.app import ChampionHolder
from mlops_platform.serving.metrics import LATENCY, PREDICTIONS, REQUESTS, ROWS, InferenceLog
from prometheus_client import make_asgi_app
from pydantic import BaseModel, Field

from predictive_maintenance.feature_store import FeatureStore, UnknownRequest, inputs_for
from predictive_maintenance.pipeline import MODEL_NAME

log = logging.getLogger("predictive_maintenance.api")


@contextmanager
def tensors_on_cpu():
    """While loading: every torch tensor goes to the CPU, wherever it was saved from.

    A model trained on a GPU can carry CUDA tensors; a machine without a GPU (Docker)
    can't load them. This is the map_location="cpu" fix, applied to everything loaded.
    """
    original = torch.load

    def load(*args, **kwargs):
        kwargs.setdefault("map_location", "cpu")
        return original(*args, **kwargs)

    torch.load = load
    try:
        yield
    finally:
        torch.load = original


class ExportedModel(ChampionHolder):
    """Serves a model exported to a folder (see export.py), without the registry.

    Used in Docker. Same interface as ChampionHolder, so the endpoints don't change.
    """

    def __init__(self, path: Path):
        super().__init__(MODEL_NAME)
        self.path = path

    def refresh(self, force: bool = False) -> bool:
        if self.model is not None and not force:
            return False  # an exported model never changes: rebuild the image to update
        if torch.cuda.is_available():
            self.model = mlflow.pyfunc.load_model(str(self.path))
        else:
            with tensors_on_cpu():
                self.model = mlflow.pyfunc.load_model(str(self.path))
        self.version = (self.path / "VERSION").read_text().strip()
        self.uri = str(self.path)
        self.loaded_at = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        log.info("Serving exported %s v%s (%s)", MODEL_NAME, self.version, self.path)
        return True


# PDM_MODEL_DIR set (Docker) → the exported model; otherwise the registry's @champion
model_dir = os.environ.get("PDM_MODEL_DIR")
holder = ExportedModel(Path(model_dir)) if model_dir else ChampionHolder(MODEL_NAME)
inference_log = InferenceLog(settings.monitoring_dir / MODEL_NAME / "inference.csv")
state: dict[str, FeatureStore] = {}


async def watch_champion(every: int) -> None:
    """Background loop: picks up a newly promoted champion without restarting the API."""
    while True:
        await asyncio.sleep(every)
        try:
            await asyncio.to_thread(holder.refresh)
        except Exception:
            log.exception("Champion check failed, keeping the current model")


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["store"] = await asyncio.to_thread(FeatureStore.from_raw)
    try:
        await asyncio.to_thread(holder.refresh, True)
    except Exception:
        log.exception("No champion available at startup; API starts without a model")
    watcher = asyncio.create_task(watch_champion(settings.serve_reload_seconds))
    yield
    watcher.cancel()


app = FastAPI(title="Predictive maintenance: failure risk API", lifespan=lifespan)
app.mount("/metrics", make_asgi_app())  # Prometheus scrapes this


class MachineAt(BaseModel):
    machineID: int = Field(..., examples=[17])
    datetime: dt.datetime = Field(..., examples=["2015-11-05T06:00:00"])


class PredictRequest(BaseModel):
    requests: list[MachineAt] = Field(..., min_length=1, max_length=1000)


class Risk(BaseModel):
    machineID: int
    datetime: dt.datetime
    failure_probability: float
    alarm: bool  # True = "expect a failure within 24 h, inspect this machine"


class PredictResponse(BaseModel):
    model_name: str
    model_version: str
    predictions: list[Risk]


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "feature_store_ready": "store" in state,
        "model_loaded": holder.model is not None,
    }


@app.get("/model")
def model_info() -> dict:
    return {
        "model_name": holder.model_name,
        "version": holder.version,
        "uri": holder.uri,
        "loaded_at": holder.loaded_at,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    if "store" not in state:
        REQUESTS.labels(status="unavailable").inc()
        raise HTTPException(503, "Feature store is still loading")
    store = state["store"]
    asked = pd.DataFrame([r.model_dump() for r in request.requests])
    with LATENCY.time():
        try:
            rows = store.rows(asked)
        except UnknownRequest as e:
            REQUESTS.labels(status="invalid_input").inc()
            raise HTTPException(422, str(e)) from e
        try:
            out, version = holder.predict(inputs_for(holder.model, rows))
        except HTTPException:
            REQUESTS.labels(status="unavailable").inc()
            raise

    REQUESTS.labels(status="ok").inc()
    ROWS.labels(model_version=version).inc(len(out))
    for alarm in out.alarm:
        PREDICTIONS.labels(prediction=str(int(alarm))).inc()
    # What the model saw (the 30 features) + what it answered → drift checks read this
    logged = pd.concat([asked, rows[store.feature_names]], axis=1).assign(alarm=out.alarm.values)
    inference_log.append(logged, out.failure_probability.round(4).tolist(), version)

    return PredictResponse(
        model_name=holder.model_name,
        model_version=version,
        predictions=[
            Risk(
                machineID=m,
                datetime=t,
                failure_probability=round(float(p), 4),
                alarm=bool(a),
            )
            for m, t, p, a in zip(
                asked.machineID, asked.datetime, out.failure_probability, out.alarm, strict=True
            )
        ],
    )


@app.post("/reload")
def reload() -> dict:
    """Force-reload the champion now (instead of waiting for the background check)."""
    try:
        changed = holder.refresh(force=True)
    except Exception as e:
        raise HTTPException(503, f"Could not load champion: {e}") from e
    return {"reloaded": changed, "version": holder.version}
