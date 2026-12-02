# tests/test_conformal_guarantees.py
# Verifies conformal validity theorems, conditional-IPCW survival LPBs, 5-fold Cross-Conformal triage,
# SQLite drift persistence, active shift mode switching, and Gibbs-Candes ACI feedback.

import os
from fastapi.testclient import TestClient
import numpy as np
import pytest

from api.drift import DriftMonitor
from api.main import app, drift_monitor
from api.schemas import PatientProfile
from conformal.core import (
    SplitConformalClassifier,
    compute_conformal_quantile,
)
from conformal.survival import (
    FixedHorizonIPCWConformalSurvival,
    estimate_censoring_distribution,
    evaluate_lpb_coverage,
)
from conformal.triage import PAM50TriageArtifact

client = TestClient(app)


@pytest.fixture(autouse=True)
def clean_drift_state():
    drift_monitor.reset_state()
    yield
    drift_monitor.reset_state()


def test_finite_sample_rank_and_coverage_monte_carlo():
    scores = np.arange(100, dtype=float)
    assert compute_conformal_quantile(scores, alpha=0.10) == 90.0
    assert np.isinf(compute_conformal_quantile(np.arange(5, dtype=float), alpha=0.05))

    rng = np.random.default_rng(42)
    covered = 0
    n_trials = 400
    for _ in range(n_trials):
        cal = rng.exponential(scale=1.0, size=150)
        test_s = rng.exponential(scale=1.0)
        if test_s <= compute_conformal_quantile(cal, alpha=0.10):
            covered += 1
    assert covered / n_trials >= 0.87


def test_set_size_monotonicity_in_alpha():
    rng = np.random.default_rng(7)
    cal_p = rng.dirichlet(np.ones(5), size=150)
    cal_y = rng.integers(0, 5, size=150)
    test_p = rng.dirichlet(np.ones(5), size=50)

    sizes = []
    for alpha in (0.20, 0.10, 0.05, 0.01):
        sc = SplitConformalClassifier(alpha=alpha)
        sc.calibrate(cal_p, cal_y)
        sizes.append(float(np.mean([len(s) for s in sc.predict(test_p)])))

    for i in range(len(sizes) - 1):
        assert sizes[i] <= sizes[i + 1]


def test_conditional_and_marginal_ipcw_lpb_guarantee():
    times = np.array([5.0, 12.0, 24.0, 40.0, 72.0])
    events = np.array([1, 0, 1, 0, 1])
    u_t, g = estimate_censoring_distribution(times, events)
    assert all(g[i] >= g[i + 1] for i in range(len(g) - 1))

    rng = np.random.default_rng(123)
    n = 300
    true_t = rng.exponential(scale=55.0, size=n)
    cens_t = rng.exponential(scale=75.0, size=n)
    obs_t = np.minimum(true_t, cens_t)
    ev = (true_t <= cens_t).astype(int)
    pred_rmst = np.clip(true_t + rng.normal(scale=10.0, size=n), 5.0, 60.0)
    cond_g = np.clip(np.exp(-obs_t / 75.0), 0.1, 1.0)
    cond_g60 = np.full(n, float(np.exp(-60.0 / 75.0)))

    ipcw = FixedHorizonIPCWConformalSurvival(horizon=60.0, alpha=0.10, weight_clip=20.0)
    ipcw.calibrate(
        pred_rmst[:150],
        obs_t[:150],
        ev[:150],
        censoring_probs=cond_g[:150],
        censoring_probs_horizon=cond_g60[:150],
    )
    assert ipcw.used_conditional_censoring is True
    lpb = ipcw.predict_lower_bound(pred_rmst[150:])
    assert np.all((lpb >= 0.0) & (lpb <= 60.0))

    res = evaluate_lpb_coverage(lpb, obs_t[150:], ev[150:], horizon=60.0, censoring_probs=cond_g[150:])
    assert res["ipcw_coverage"] >= 0.85


def test_cross_conformal_triage_artifact_structure():
    triage = PAM50TriageArtifact("artifacts/pam50_triage_artifact.json")
    assert len(triage.folds) == 5
    assert triage.n_oof_cal >= 170


def test_predict_alpha_ordering_and_validation():
    base = {
        "age": 60.0,
        "stage": "Stage II",
        "er": "Positive",
        "pr": "Positive",
        "her2": "Negative",
        "pam50": "Luminal A",
        "gene_signature_score": 0.0,
    }
    r80 = client.post("/predict", json={**base, "alpha": 0.20})
    r90 = client.post("/predict", json={**base, "alpha": 0.10})
    r95 = client.post("/predict", json={**base, "alpha": 0.05})
    assert r80.status_code == 200
    assert r90.status_code == 200
    assert r95.status_code == 200

    d80, d90, d95 = r80.json(), r90.json(), r95.json()
    assert d90["conformal_mode"] == "exchangeable_ipcw"
    assert d90["effective_alpha"] == 0.10
    assert d95["conformal_lpb_months"] <= d90["conformal_lpb_months"] <= d80["conformal_lpb_months"]
    assert d80["conformal_lpb_months"] <= d80["cox_rmst_60_months"] <= 60.0
    assert d90["conformal_lpb_months"] <= d90["cox_rmst_60_months"] <= 60.0

    bad = client.post("/predict", json={**base, "alpha": 0.15})
    assert bad.status_code == 422


def test_triage_endpoint_singleton_escalation_and_validation():
    r_basal = client.post("/triage", json={"preset": "singleton_basal", "alpha": 0.10})
    assert r_basal.status_code == 200
    db = r_basal.json()
    assert db["set_size"] == 1
    assert db["escalated"] is False
    assert db["recommended_pam50"] == "Basal-like"

    r_amb = client.post("/triage", json={"preset": "ambiguous_boundary", "alpha": 0.10})
    assert r_amb.status_code == 200
    da = r_amb.json()
    assert da["set_size"] >= 2
    assert da["escalated"] is True
    assert da["recommended_pam50"] == "Unknown"

    r_empty = client.post("/triage", json={"alpha": 0.10})
    assert r_empty.status_code == 422


def test_active_covariate_shift_weighting_and_out_of_support_abstention():
    # 1. Moderate Stage III + older-age shift -> enters covariate_shift_weighted mode
    mod_payload = {
        "age": 66.0,
        "stage": "Stage III",
        "er": "Positive",
        "pr": "Negative",
        "her2": "Negative",
        "pam50": "Unknown",
        "gene_signature_score": 0.4,
    }
    for _ in range(11):
        assert client.post("/predict", json=mod_payload).status_code == 200

    r_mod = client.post("/predict", json=mod_payload)
    d_mod = r_mod.json()
    assert d_mod["conformal_mode"] in ("covariate_shift_weighted", "abstained_out_of_support")

    # 2. Extreme Stage IV + high signature shift -> drops ESS < 0.25 -> abstained_out_of_support
    drift_monitor.reset_state()
    extreme_payload = {
        "age": 78.0,
        "stage": "Stage IV",
        "er": "Negative",
        "pr": "Negative",
        "her2": "Positive",
        "pam50": "HER2-enriched",
        "gene_signature_score": 2.2,
    }
    for _ in range(12):
        assert client.post("/predict", json=extreme_payload).status_code == 200

    r_ext = client.post("/predict", json=extreme_payload).json()
    assert r_ext["conformal_mode"] == "abstained_out_of_support"
    assert r_ext["conformal_lpb_months"] == 0.0

    drift = client.get("/drift").json()
    assert drift["drift_detected"] is True
    assert drift["covariate_shift_metrics"]["active_conformal_mode"] == "abstained_out_of_support"


def test_sqlite_persistence_and_aci_feedback_loop(tmp_path):
    db_file = str(tmp_path / "persist_drift.db")
    dm1 = DriftMonitor(artifacts_dir="artifacts", db_path=db_file)
    p = PatientProfile(
        age=55.0,
        stage="Stage II",
        er="Positive",
        pr="Positive",
        her2="Negative",
        pam50="Luminal A",
        gene_signature_score=0.0,
    )
    dm1.log_request(p)
    dm1.log_request(p)

    # Record one informative failure event (death before LPB) -> alpha_t must tighten downward
    fb_err = dm1.record_feedback(observed_time_months=10.0, event=1, predicted_lpb_months=40.0)
    assert fb_err["updated"] is True
    assert fb_err["realized_error"] == 1
    assert fb_err["updated_alpha_t"] < 0.10

    # Early censored patient before LPB -> uninformative, no ACI update
    fb_cens = dm1.record_feedback(observed_time_months=10.0, event=0, predicted_lpb_months=40.0)
    assert fb_cens["updated"] is False

    # Reload from SQLite in a fresh DriftMonitor instance (simulating container restart)
    dm2 = DriftMonitor(artifacts_dir="artifacts", db_path=db_file)
    assert dm2.get_summary()["total_logged_requests"] == 2
    assert dm2.get_aci_state()["current_alpha_t"] == pytest.approx(fb_err["updated_alpha_t"], abs=1e-4)

    # Live HTTP /feedback test
    r_fb = client.post(
        "/feedback",
        json={"observed_time_months": 12.0, "event": 1, "predicted_lpb_months": 42.0},
    )
    assert r_fb.status_code == 200
    assert r_fb.json()["updated"] is True
    assert r_fb.json()["updated_alpha_t"] < 0.10
