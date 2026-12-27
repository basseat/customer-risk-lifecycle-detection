"""Integration tests for the FastAPI scoring service.

Uses TestClient so the lifespan handler runs (model loads) exactly like
in production. No mocking of the model — if it doesn't load, the tests
fail loudly, which is what we want.
"""
import pytest
from fastapi.testclient import TestClient

from serving.app import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def suspicious_payload():
    return {
        "account_id": "TEST_HIGH",
        "max_7d_inflow_count": 15.0, "avg_7d_inflow_amount": 9500.0,
        "total_inflows": 45, "total_inflow_amount": 380000.0,
        "avg_hours_to_outflow": 0.5, "fast_pairs": 12,
        "counterparty_link_count": 8, "device_link_count": 3,
        "is_lower_risk": 1, "kyc_documentation_completeness": 0.4,
        "initial_risk_category": "lower_risk_sdd",
        "onboarding_channel": "app", "top_channel": "transfer",
    }


@pytest.fixture
def clean_payload():
    return {
        "account_id": "TEST_LOW",
        "max_7d_inflow_count": 2.0, "avg_7d_inflow_amount": 500.0,
        "total_inflows": 8, "total_inflow_amount": 4000.0,
        "avg_hours_to_outflow": 72.0, "fast_pairs": 0,
        "counterparty_link_count": 5, "device_link_count": 1,
        "is_lower_risk": 0, "kyc_documentation_completeness": 0.95,
        "initial_risk_category": "normal_risk_cdd",
        "onboarding_channel": "app", "top_channel": "card",
    }


class TestHealth:
    def test_health_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["model_version"].startswith("catboost-crl-")


class TestModelInfo:
    def test_model_info_shape(self, client):
        r = client.get("/model/info")
        assert r.status_code == 200
        body = r.json()
        assert body["algorithm"] == "CatBoostClassifier"
        assert "high" in body["thresholds"] and "medium" in body["thresholds"]
        assert body["thresholds"]["high"] > body["thresholds"]["medium"]
        assert len(body["features"]["order"]) == 13


class TestPredict:
    def test_suspicious_scores_high(self, client, suspicious_payload):
        r = client.post("/predict", json=suspicious_payload)
        assert r.status_code == 200
        body = r.json()
        assert body["risk_band"] == "high"
        assert body["action"] == "immediate_review"
        assert 0 <= body["risk_score"] <= 1
        assert len(body["reason_codes"]) == 5

    def test_clean_scores_low(self, client, clean_payload):
        r = client.post("/predict", json=clean_payload)
        assert r.status_code == 200
        body = r.json()
        assert body["risk_band"] == "low"
        assert body["action"] == "monitor"

    def test_reason_codes_have_direction(self, client, suspicious_payload):
        """SHAP contributions must have signed values."""
        r = client.post("/predict", json=suspicious_payload)
        codes = r.json()["reason_codes"]
        # At least one positive (raises risk) contribution for a high-risk case
        assert any(c["contribution"] > 0 for c in codes)

    def test_request_id_echoed(self, client, clean_payload):
        r = client.post("/predict", json=clean_payload, headers={"x-request-id": "test-123"})
        assert r.headers["x-request-id"] == "test-123"
        assert r.json()["request_id"] == "test-123"

    def test_latency_header_present(self, client, clean_payload):
        r = client.post("/predict", json=clean_payload)
        assert "x-latency-ms" in r.headers
        assert float(r.headers["x-latency-ms"]) > 0


class TestValidation:
    def test_bad_enum_rejected(self, client, clean_payload):
        clean_payload["initial_risk_category"] = "not_a_real_category"
        r = client.post("/predict", json=clean_payload)
        assert r.status_code == 422

    def test_negative_value_rejected(self, client, clean_payload):
        clean_payload["total_inflows"] = -5
        r = client.post("/predict", json=clean_payload)
        assert r.status_code == 422

    def test_out_of_range_kyc_rejected(self, client, clean_payload):
        clean_payload["kyc_documentation_completeness"] = 1.5
        r = client.post("/predict", json=clean_payload)
        assert r.status_code == 422

    def test_extra_field_rejected(self, client, clean_payload):
        """extra='forbid' stops schema drift silently working."""
        clean_payload["mystery_field"] = "surprise"
        r = client.post("/predict", json=clean_payload)
        assert r.status_code == 422

    def test_missing_field_rejected(self, client, clean_payload):
        del clean_payload["fast_pairs"]
        r = client.post("/predict", json=clean_payload)
        assert r.status_code == 422


class TestBatch:
    def test_batch_returns_all(self, client, clean_payload, suspicious_payload):
        payload = {"accounts": [clean_payload, suspicious_payload, clean_payload]}
        r = client.post("/predict/batch", json=payload)
        assert r.status_code == 200
        body = r.json()
        assert body["n_scored"] == 3
        assert len(body["predictions"]) == 3
        assert body["predictions"][1]["risk_band"] == "high"
        assert body["predictions"][0]["risk_band"] == "low"

    def test_batch_size_cap(self, client, clean_payload):
        """1001 accounts should be rejected (max_length=1000)."""
        payload = {"accounts": [clean_payload] * 1001}
        r = client.post("/predict/batch", json=payload)
        assert r.status_code == 422

    def test_empty_batch_rejected(self, client):
        r = client.post("/predict/batch", json={"accounts": []})
        assert r.status_code == 422
