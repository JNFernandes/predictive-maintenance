"""API: the client sends (machineID, datetime) and gets the champion's answer."""

import pandas as pd
import pytest
from conftest import FAILURE
from fastapi.testclient import TestClient
from mlops_platform.serving.metrics import InferenceLog

from predictive_maintenance import api
from predictive_maintenance.feature_store import FeatureStore


class FakeChampion:
    """Stands in for the MLflow model: checks it received real inputs, flags high voltage."""

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        assert {"volt_mean_24h", "error1_count_48h", "volt_ctx0", "error5_lag0"} <= set(df)
        proba = (df.volt_mean_24h > 0).astype(float) * 0.9
        return pd.DataFrame({"failure_probability": proba, "alarm": (proba >= 0.5).astype(int)})


@pytest.fixture
def client(dataset, monkeypatch, tmp_path):
    dataset.run()
    monkeypatch.setattr(api, "inference_log", InferenceLog(tmp_path / "inference.csv"))
    monkeypatch.setitem(api.state, "store", FeatureStore(dataset.tables, dataset.config))
    monkeypatch.setattr(api.holder, "model", FakeChampion())
    monkeypatch.setattr(api.holder, "version", "7")
    return TestClient(api.app)  # without `with`: startup (loading real data) is skipped


def test_predict_returns_one_risk_per_request(client):
    when = (FAILURE - pd.Timedelta(6, unit="h")).isoformat()
    response = client.post(
        "/predict",
        json={"requests": [{"machineID": 1, "datetime": when}, {"machineID": 2, "datetime": when}]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "7"
    assert [p["machineID"] for p in body["predictions"]] == [1, 2]
    assert all(p["alarm"] is True and p["failure_probability"] == 0.9 for p in body["predictions"])


def test_unknown_machine_is_a_clear_422(client):
    response = client.post(
        "/predict", json={"requests": [{"machineID": 99, "datetime": FAILURE.isoformat()}]}
    )
    assert response.status_code == 422
    assert "Unknown machineID" in response.json()["detail"]


def test_health_reports_what_is_loaded(client):
    assert client.get("/health").json() == {
        "status": "ok",
        "feature_store_ready": True,
        "model_loaded": True,
    }


def test_every_answer_is_logged_for_drift_checks(client):
    when = (FAILURE - pd.Timedelta(6, unit="h")).isoformat()
    client.post("/predict", json={"requests": [{"machineID": 1, "datetime": when}]})
    logged = pd.read_csv(api.inference_log.path)
    assert len(logged) == 1
    assert {"machineID", "volt_mean_24h", "prediction", "alarm", "model_version"} <= set(logged)


def test_metrics_endpoint_counts_requests(client):
    when = (FAILURE - pd.Timedelta(6, unit="h")).isoformat()
    client.post("/predict", json={"requests": [{"machineID": 1, "datetime": when}]})
    assert 'predict_requests_total{status="ok"}' in client.get("/metrics/").text
