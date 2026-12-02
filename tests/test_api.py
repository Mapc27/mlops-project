"""Контрактные тесты REST API сервиса предсказания оттока."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

VALID_CUSTOMER = {
    "customer_id": "C0000042",
    "tenure_months": 3,
    "monthly_charges": 89.4,
    "total_charges": 268.2,
    "contract_type": "month-to-month",
    "internet_service": "fiber",
    "payment_method": "electronic_check",
    "num_support_calls": 4,
    "has_tech_support": 0,
    "is_senior": 0,
    "avg_monthly_gb": 61.3,
}


@pytest.fixture(scope="module")
def client(trained_pipeline):
    """Подставляем обученную модель из фикстуры, не завися от диска и MLflow."""
    from src.service import app as app_module

    app_module.holder.model = trained_pipeline
    app_module.holder.version = "test:fixture"
    app_module.holder.challenger_model = None
    app_module.holder.challenger_version = None
    with TestClient(app_module.app) as test_client:
        yield test_client


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "test:fixture"


def test_ready_ok(client):
    resp = client.get("/ready")
    assert resp.status_code == 200
    assert resp.json()["model_loaded"] is True


def test_predict_returns_valid_probability_and_request_id(client):
    resp = client.post("/predict", json=VALID_CUSTOMER, headers={"X-Request-ID": "req-123"})
    assert resp.status_code == 200
    assert resp.headers["X-Request-ID"] == "req-123"
    body = resp.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn"] in (0, 1)
    assert body["model_version"] == "test:fixture"


def test_predict_missing_field_returns_422(client):
    broken = dict(VALID_CUSTOMER)
    del broken["tenure_months"]
    assert client.post("/predict", json=broken).status_code == 422


def test_predict_out_of_range_returns_422(client):
    broken = dict(VALID_CUSTOMER, tenure_months=-5)
    assert client.post("/predict", json=broken).status_code == 422


def test_predict_unknown_category_returns_422(client):
    broken = dict(VALID_CUSTOMER, contract_type="lifetime")
    assert client.post("/predict", json=broken).status_code == 422


def test_predict_batch_success(client):
    resp = client.post("/predict/batch", json={"items": [VALID_CUSTOMER, VALID_CUSTOMER]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    assert body["predictions"][0]["churn_probability"] == body["predictions"][1]["churn_probability"]


def test_predict_batch_empty_returns_422(client):
    assert client.post("/predict/batch", json={"items": []}).status_code == 422


def test_explain_returns_top5_features(client):
    resp = client.post("/explain", json=VALID_CUSTOMER)
    assert resp.status_code == 200
    body = resp.json()
    assert body["method"] in ("linear_contribution", "global_importance")
    assert len(body["top_features"]) == 5
    assert body["model_version"] == "test:fixture"


def test_metrics_endpoint_exposes_prometheus(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "prediction_requests_total" in resp.text
    assert "model_loaded" in resp.text
