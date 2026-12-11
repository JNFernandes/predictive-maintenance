"""Prediction API: failure risk of a machine at a given hour, from the @champion model.

Run:   uv run uvicorn predictive_maintenance.api:app --port 8000
Docs:  http://127.0.0.1:8000/docs

The client sends only (machineID, datetime). The feature store builds the inputs with
the training code, and whichever model is @champion answers (LightGBM, LSTM or MOMENT).
Champion loading and hot-swapping come from the platform (ChampionHolder).
"""

import asyncio
import datetime as dt
import logging
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from mlops_platform.config import settings
from mlops_platform.serving.app import ChampionHolder
from pydantic import BaseModel, Field

from predictive_maintenance.feature_store import FeatureStore, UnknownRequest
from predictive_maintenance.pipeline import MODEL_NAME

log = logging.getLogger("predictive_maintenance.api")

holder = ChampionHolder(MODEL_NAME)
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


def model_inputs(rows: pd.DataFrame) -> pd.DataFrame:
    """Only the columns the champion declares (its MLflow signature), so MLflow does not
    warn about the other models' columns on every request."""
    metadata = getattr(holder.model, "metadata", None)
    schema = metadata.get_input_schema() if metadata is not None else None
    return rows if schema is None else rows[schema.input_names()]


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    if "store" not in state:
        raise HTTPException(503, "Feature store is still loading")
    asked = pd.DataFrame([r.model_dump() for r in request.requests])
    try:
        rows = state["store"].rows(asked)
    except UnknownRequest as e:
        raise HTTPException(422, str(e)) from e
    out, version = holder.predict(model_inputs(rows))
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