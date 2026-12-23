from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ml_systems.config import settings
from ml_systems.serving.app import app


def test_health_point() -> None:
    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

def test_predict_returns_503_when_no_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "model_path", tmp_path / "missing.joblib")
    with TestClient(app) as client:
        res = client.post("/predict", json = {"features": [1.0, 2.0]})
        assert res.status_code == 503

def test_predict_with_loaded_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dummy_predictor) -> None:
    artifact = tmp_path / "model.joblib"
    dummy_predictor.save(artifact)
    monkeypatch.setattr(settings, "model_path", artifact)
    
    with TestClient(app) as client:
        res = client.get("/ready")
        assert res.status_code == 200

        res = client.post("/predict", json = {"features": [5.0]})
        assert res.status_code == 200
        body = res.json()
        assert body["prediction"] == 20.0
        assert body["model_version"] == "test-0.1.0"