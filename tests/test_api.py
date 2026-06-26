"""Temel servis testleri. Önce model eğitilmiş olmalı (python -m src.train)."""
from fastapi.testclient import TestClient

from src.api import app


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


def test_model_info():
    with TestClient(app) as client:
        r = client.get("/model-info")
        assert r.status_code == 200
        assert r.json()["n_features"] > 0


def test_predict_returns_valid_probability():
    with TestClient(app) as client:
        payload = {"features": {"V1": -1.3, "V2": 0.4, "Amount": 149.62}}
        r = client.post("/predict", json=payload)
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["fraud_probability"] <= 1.0
        assert isinstance(body["is_fraud"], bool)
