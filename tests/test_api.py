# tests/test_api.py
# FastAPI endpoint tests using Starlette / HTTPX TestClient

from fastapi.testclient import TestClient
import pytest

from api.main import app

client = TestClient(app)


def test_health_returns_200():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_name"] == "tcga_brca_cox_ph"
    assert data["model_version"] == "2.0.0"
    assert "conformal_status" in data
    assert "training_cohort" in data
    assert data["training_cohort"]["n"] == 662
    assert data["training_cohort"]["events"] == 67
    assert data["training_cohort"]["stage_km_benchmarks"]["Stage IV"]["60"] == 0.27


def test_valid_prediction_returns_200_and_decreasing_probabilities():
    payload = {
        "age": 55.0,
        "stage": "Stage II",
        "er": "Positive",
        "pr": "Positive",
        "her2": "Negative",
        "pam50": "Luminal A",
        "gene_signature_score": 0.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["model_version"] == "2.0.0"
    assert "linear_predictor" in data
    assert "hazard_ratio" in data
    assert "conformal_lpb_months" in data

    curve = data["survival_curve"]
    assert len(curve) == 3

    # Check 1, 3, 5 year points
    assert curve[0]["timepoint_years"] == 1
    assert curve[1]["timepoint_years"] == 3
    assert curve[2]["timepoint_years"] == 5

    s1 = curve[0]["survival_probability"]
    s3 = curve[1]["survival_probability"]
    s5 = curve[2]["survival_probability"]

    # Monotonicity check
    assert s1 >= s3 >= s5, f"Expected non-increasing probabilities: {s1} -> {s3} -> {s5}"
    assert 0.0 <= s5 <= 1.0

    # Confidence interval checks
    for pt in curve:
        assert pt["lower_ci_95"] <= pt["survival_probability"] <= pt["upper_ci_95"]


def test_invalid_age_returns_422():
    # Out of range age (< 18)
    payload = {
        "age": 12.0,
        "stage": "Stage II",
        "er": "Positive",
        "pr": "Positive",
        "her2": "Negative",
        "pam50": "Luminal A",
        "gene_signature_score": 0.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    data = response.json()
    assert "detail" in data

    # Out of range age (> 100)
    payload["age"] = 115.0
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_invalid_stage_returns_422():
    payload = {
        "age": 55.0,
        "stage": "Stage V",  # Unknown stage
        "er": "Positive",
        "pr": "Positive",
        "her2": "Negative",
        "pam50": "Luminal A",
        "gene_signature_score": 0.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_invalid_pam50_returns_422():
    payload = {
        "age": 55.0,
        "stage": "Stage II",
        "er": "Positive",
        "pr": "Positive",
        "her2": "Negative",
        "pam50": "InvalidSubtype",
        "gene_signature_score": 0.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_missing_required_fields_returns_422():
    payload = {
        "age": 55.0,
        # Missing stage, er, pr, her2
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_drift_endpoint():
    response = client.get("/drift")
    assert response.status_code == 200
    data = response.json()
    assert "total_logged_requests" in data
    assert "drift_detected" in data
    assert "incoming_distribution" in data


def test_index_static_page():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    assert "TCGA-BRCA Survival Prediction Workbench" in response.text

