# tests/test_artifact_loader.py
# Validates that model artifacts load in pure Python without R

import csv
import json
import os
import numpy as np
import pytest

from api.predictor import SurvivalPredictor
from api.schemas import PatientProfile


def test_artifacts_exist():
    required_files = [
        "artifacts/model_coefficients.json",
        "artifacts/baseline_hazard.csv",
        "artifacts/covariance_matrix.json",
        "artifacts/training_cohort_summary.json",
        "artifacts/model_metadata.json",
        "artifacts/oof_cox_calibration.csv",
        "artifacts/training_covariate_matrix.csv",
        "artifacts/r_parity_fixtures.csv",
        "artifacts/pam50_triage_artifact.json",
    ]
    for p in required_files:
        assert os.path.exists(p), f"Missing required artifact: {p}"


def test_coefficients_json_validity():
    with open("artifacts/model_coefficients.json") as f:
        data = json.load(f)

    assert data["model_name"] == "tcga_brca_cox_ph"
    assert data["model_version"] == "2.0.0"
    assert "coefficients" in data
    assert "age" in data["coefficients"]
    assert "stageStage IV" in data["coefficients"]
    assert "erPositive" in data["coefficients"]
    assert "sig_score" in data["coefficients"]


def test_baseline_hazard_csv_validity():
    with open("artifacts/baseline_hazard.csv") as f:
        reader = list(csv.DictReader(f))

    assert len(reader) > 100, "Baseline hazard must contain full step function"
    times = [float(r["time"]) for r in reader]
    hazards = [float(r["hazard"]) for r in reader]

    # Must be non-decreasing
    for i in range(1, len(hazards)):
        assert hazards[i] >= hazards[i - 1], f"Hazard decrease at row {i}"


def test_predictor_loads_without_r():
    predictor = SurvivalPredictor(artifacts_dir="artifacts")
    assert predictor.model_version == "2.0.0"
    assert len(predictor.coefficients) == 13
    assert len(predictor.baseline_times) > 100
    assert "0.10" in predictor.conformal_calibrators
    assert len(predictor.triage_model.gene_names) == 50


def test_prediction_numerical_sanity():
    predictor = SurvivalPredictor(artifacts_dir="artifacts")
    profile = PatientProfile(
        age=58.0,
        stage="Stage II",
        er="Positive",
        pr="Positive",
        her2="Negative",
        pam50="Luminal A",
        gene_signature_score=0.0,
    )
    res = predictor.predict(profile)
    assert res.model_version == "2.0.0"
    assert len(res.survival_curve) == 3
    assert 0.0 <= res.conformal_lpb_months <= res.cox_rmst_60_months <= 60.0

    p1 = res.survival_curve[0].survival_probability
    p3 = res.survival_curve[1].survival_probability
    p5 = res.survival_curve[2].survival_probability

    # Probabilities must be between 0 and 1
    assert 0.0 < p1 <= 1.0
    assert 0.0 < p3 <= 1.0
    assert 0.0 < p5 <= 1.0

    # Probabilities must decrease with time
    assert p1 >= p3 >= p5, f"Monotonicity violated: {p1} -> {p3} -> {p5}"
