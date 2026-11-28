# api/main.py
# FastAPI application serving TCGA-BRCA Cox Survival + Conditional-IPCW Conformal + Cross-Conformal Triage

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.drift import DriftMonitor
from api.predictor import SurvivalPredictor
from api.schemas import (
    DriftSummaryResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PatientProfile,
    PredictionResponse,
    TriageRequest,
    TriageResponse,
)

app = FastAPI(
    title="TCGA-BRCA Conformal Survival & Subtype Service",
    version="2.0.0",
    description=(
        "Prognostic Cox survival API with conditional-IPCW conformal lower predictive bounds, "
        "5-fold Cross-Conformal PAM50 expression triage, SQLite drift persistence, and online ACI feedback."
    ),
)

artifacts_dir = os.environ.get("ARTIFACTS_DIR", os.path.join(_REPO_ROOT, "artifacts"))
predictor = SurvivalPredictor(artifacts_dir=artifacts_dir)
drift_monitor = DriftMonitor(artifacts_dir=artifacts_dir)

static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
async def serve_index():
    index_file = os.path.join(static_dir, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "TCGA-BRCA Survival Service API. Visit /docs for OpenAPI documentation."}


@app.get("/health", response_model=HealthResponse)
async def health_check():
    meta = predictor.model_meta
    training_summary = drift_monitor.training_summary.get("training_cohort", {})
    cal_90 = predictor.conformal_calibrators["0.10"]
    cal_95 = predictor.conformal_calibrators["0.05"]
    return HealthResponse(
        status="healthy",
        model_name=meta.get("model_name", "tcga_brca_cox_ph"),
        model_version=predictor.model_version,
        training_cohort=training_summary,
        conformal_status={
            "horizon_months": 60,
            "censoring_estimator": "5-fold OOF Cox conditional G(t|X)",
            "triage_calibration": "5-fold Cross-Conformal LAC",
            "n_observed_calibration": cal_90.n_observed_cal,
            "q_eta_90_months": round(float(cal_90.q_eta), 2),
            "q_eta_95_months": round(float(cal_95.q_eta), 2),
            "pam50_triage_genes": len(predictor.triage_model.gene_names),
            "aci_state": drift_monitor.get_aci_state(),
        },
        disclaimer=(
            "Research prototype on public TCGA data only. "
            "Not a clinical tool. Not for medical diagnosis or treatment planning."
        ),
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_survival(profile: PatientProfile):
    try:
        drift_monitor.log_request(profile)
        aci_offset = float(drift_monitor.get_aci_state()["aci_offset"])
        shift_state = drift_monitor.get_active_calibration_state(predictor.encode_profile)
        return predictor.predict(profile, aci_offset=aci_offset, shift_state=shift_state)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}",
        )


@app.post("/triage", response_model=TriageResponse)
async def triage_pam50_subtype(req: TriageRequest):
    try:
        return predictor.triage_pam50(req)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Triage error: {str(e)}",
        )


@app.post("/feedback", response_model=FeedbackResponse)
async def submit_survival_feedback(req: FeedbackRequest):
    try:
        res = drift_monitor.record_feedback(
            req.observed_time_months, req.event, req.predicted_lpb_months
        )
        return FeedbackResponse(**res)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Feedback error: {str(e)}",
        )


@app.get("/drift", response_model=DriftSummaryResponse)
async def drift_check():
    cal_90 = predictor.conformal_calibrators.get("0.10")
    base_q = float(cal_90.q_eta) if cal_90 and cal_90.q_eta is not None else None
    summary = drift_monitor.get_summary(
        encode_fn=predictor.encode_profile,
        baseline_q_eta_90=base_q,
    )
    return JSONResponse(content=summary)
