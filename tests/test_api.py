import json
from pathlib import Path

import pytest

from api.app import create_app


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def app(tmp_path):
    application = create_app(ROOT / "heart_model.joblib", tmp_path / "predictions.jsonl")
    application.config.update(TESTING=True)
    return application


@pytest.fixture()
def client(app):
    return app.test_client()


def valid_payload():
    return {
        "age": 63,
        "sex": 1,
        "cp": 4,
        "trestbps": 145,
        "chol": 233,
        "fbs": 1,
        "restecg": 2,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 2.3,
        "slope": 3,
        "ca": 0,
        "thal": 6,
    }


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json()["status"] == "ok"


def test_schema(client):
    response = client.get("/schema")
    assert response.status_code == 200
    data = response.get_json()
    assert len(data["raw_features"]) == 13
    assert set(data["optional"]) == {"ca", "thal"}


def test_valid_prediction(client, tmp_path):
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 200
    data = response.get_json()
    assert data["prediction"] in {"sakit", "sehat"}
    assert data["model_version"] == "1.0.0"
    assert "latency_ms" in data


@pytest.mark.parametrize("payload", [
    {},
    {**valid_payload(), "age": None},
])
def test_missing_input(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_wrong_type(client):
    payload = valid_payload()
    payload["age"] = "63"
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_out_of_range(client):
    payload = valid_payload()
    payload["age"] = 999
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize("optional", [None, "missing"])
def test_optional_input(client, optional):
    payload = valid_payload()
    if optional is None:
        payload["ca"] = None
        payload["thal"] = None
    else:
        payload.pop("ca")
        payload.pop("thal")
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert set(response.get_json()["imputed_fields"]) == {"ca", "thal"}


def test_model_missing(tmp_path):
    app = create_app(tmp_path / "missing.joblib", tmp_path / "log.jsonl")
    app.config.update(TESTING=True)
    client = app.test_client()
    assert client.get("/health").status_code == 503
    assert client.post("/predict", json=valid_payload()).status_code == 503


def test_log_does_not_store_patient_features(tmp_path):
    log_path = tmp_path / "predictions.jsonl"
    app = create_app(ROOT / "heart_model.joblib", log_path)
    app.config.update(TESTING=True)
    response = app.test_client().post("/predict", json=valid_payload())
    assert response.status_code == 200
    record = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert "inputs" not in record
    assert set(record) == {"request_id", "timestamp", "risk", "prediction", "model_version"}
