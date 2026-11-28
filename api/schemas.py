# api/schemas.py
# Pydantic schemas for the unified TCGA-BRCA Survival & Conformal Risk Service

import math
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


def _validate_alpha(v: float) -> float:
    for allowed in (0.05, 0.10, 0.20):
        if abs(v - allowed) < 1e-6:
            return allowed
    raise ValueError(f"alpha {v} must be one of 0.05, 0.10, or 0.20.")


class PatientProfile(BaseModel):
    age: float = Field(..., description="Patient age at diagnosis in years (18 to 100)")
    stage: Literal["Stage I", "Stage II", "Stage III", "Stage IV"] = Field(
        ..., description="AJCC pathologic tumor stage"
    )
    er: Literal["Positive", "Negative"] = Field(
        ..., description="Estrogen receptor (ER) status by IHC"
    )
    pr: Literal["Positive", "Negative"] = Field(
        ..., description="Progesterone receptor (PR) status by IHC"
    )
    her2: Literal["Positive", "Negative"] = Field(
        ..., description="HER2 receptor status by IHC/FISH"
    )
    pam50: Literal[
        "Luminal A", "Luminal B", "Basal-like", "HER2-enriched", "Normal-like", "Unknown"
    ] = Field(
        default="Unknown",
        description="PAM50 intrinsic molecular subtype (or Unknown if not tested or escalated)",
    )
    gene_signature_score: float = Field(
        default=0.0,
        description="Standardized multi-omic gene signature score (z-score, typical range -4.0 to +4.0)",
    )
    alpha: float = Field(
        default=0.10,
        description="Conformal miscoverage budget (0.05, 0.10, or 0.20) targeting 1 - alpha LPB coverage",
    )

    @field_validator("age")
    @classmethod
    def validate_age_range(cls, v: float) -> float:
        if v < 18.0 or v > 100.0:
            raise ValueError(f"Age {v} is out of valid range [18.0, 100.0] years.")
        return v

    @field_validator("gene_signature_score")
    @classmethod
    def validate_sig_score_range(cls, v: float) -> float:
        if v < -10.0 or v > 10.0:
            raise ValueError(
                f"Gene signature score {v} is out of realistic standardized range [-10.0, 10.0]."
            )
        return v

    @field_validator("alpha")
    @classmethod
    def validate_alpha_choice(cls, v: float) -> float:
        return _validate_alpha(v)


class SurvivalPoint(BaseModel):
    timepoint_years: int = Field(..., description="Time point in years (1, 3, or 5)")
    timepoint_months: int = Field(..., description="Time point in months (12, 36, or 60)")
    survival_probability: float = Field(
        ..., description="Predicted survival probability S(t|X) in [0, 1]"
    )
    lower_ci_95: float = Field(..., description="Lower bound of 95% Cox parameter confidence interval")
    upper_ci_95: float = Field(..., description="Upper bound of 95% Cox parameter confidence interval")


class PredictionResponse(BaseModel):
    model_version: str
    linear_predictor: float = Field(..., description="Log relative hazard (linear predictor)")
    hazard_ratio: float = Field(
        ..., description="Hazard ratio relative to baseline reference profile"
    )
    cox_rmst_60_months: float = Field(
        ..., description="Cox 5-year restricted mean survival time in months (0 to 60)"
    )
    conformal_lpb_months: float = Field(
        ..., description="Calibrated conditional-IPCW Conformal Lower Predictive Bound in months (0 to 60)"
    )
    conformal_confidence_level: float = Field(
        ..., description="Nominal coverage level 1 - alpha (e.g. 0.90 or 0.95)"
    )
    effective_alpha: float = Field(
        ..., description="Effective miscoverage level after online ACI adjustment"
    )
    conformal_mode: Literal[
        "exchangeable_ipcw", "covariate_shift_weighted", "abstained_out_of_support"
    ] = Field(
        ..., description="Active uncertainty regime accounting for covariate shift ESS"
    )
    conformal_calibrated_quantile_months: float = Field(
        ..., description="Calibrated one-sided IPCW residual quantile q_eta in months"
    )
    conformal_calibration_n: int = Field(
        ..., description="Number of observed 5-year calibration outcomes used for IPCW calibration"
    )
    survival_curve: List[SurvivalPoint] = Field(
        ..., description="Estimated survival probabilities at 1, 3, and 5 years"
    )
    input_profile: Dict[str, object]


class TriageRequest(BaseModel):
    preset: Optional[
        Literal["singleton_luminal_a", "singleton_basal", "ambiguous_boundary"]
    ] = Field(
        default=None,
        description="Held-out TCGA multi-omic RNA expression sample preset",
    )
    gene_expression: Optional[Dict[str, float]] = Field(
        default=None,
        description="Mapping of named HUGO RNA transcripts to unscaled log2 expression values",
    )
    alpha: float = Field(
        default=0.10,
        description="Target subtype error budget (0.05, 0.10, or 0.20)",
    )

    @field_validator("alpha")
    @classmethod
    def validate_triage_alpha(cls, v: float) -> float:
        return _validate_alpha(v)

    @field_validator("gene_expression")
    @classmethod
    def validate_gene_values(cls, v: Optional[Dict[str, float]]) -> Optional[Dict[str, float]]:
        if v is None:
            return v
        for gene, val in v.items():
            if not math.isfinite(val) or val < -5.0 or val > 25.0:
                raise ValueError(
                    f"Gene '{gene}' expression value {val} is outside realistic range [-5.0, 25.0]."
                )
        return v

    @model_validator(mode="after")
    def validate_source_present(self):
        if self.preset is None and self.gene_expression is None:
            raise ValueError("Provide either a valid 'preset' name or 'gene_expression' mapping.")
        return self


class TriageResponse(BaseModel):
    prediction_set: List[str]
    set_size: int
    escalated: bool
    recommended_pam50: str
    top_argmax_subtype: str
    top_argmax_probability: float
    target_coverage: float
    source_sample_id: Optional[str] = None


class FeedbackRequest(BaseModel):
    observed_time_months: float = Field(..., ge=0.0, le=360.0)
    event: Literal[0, 1] = Field(..., description="1 = event (death), 0 = censored")
    predicted_lpb_months: float = Field(..., ge=0.0, le=60.0)


class FeedbackResponse(BaseModel):
    updated: bool
    reason: str
    realized_error: Optional[int] = None
    previous_alpha_t: float
    updated_alpha_t: float
    n_feedback: int


class HealthResponse(BaseModel):
    status: str
    model_name: str
    model_version: str
    training_cohort: Dict[str, object]
    conformal_status: Dict[str, object]
    disclaimer: str


class DriftSummaryResponse(BaseModel):
    total_logged_requests: int
    training_baseline: Dict[str, object]
    incoming_distribution: Dict[str, object]
    drift_detected: bool
    drift_warnings: List[str]
    covariate_shift_metrics: Dict[str, object] = Field(default_factory=dict)
    aci_state: Dict[str, object] = Field(default_factory=dict)
