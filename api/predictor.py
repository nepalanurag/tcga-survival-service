# api/predictor.py
# Pure Python/Numpy Cox PH Predictor + Conditional-IPCW Conformal Survival + Cross-Conformal PAM50 Triage
# Completely decoupled from R at serve time.

import csv
import json
import math
import os
from typing import Dict, List, Optional, Tuple
import numpy as np

from api.schemas import (
    PatientProfile,
    PredictionResponse,
    SurvivalPoint,
    TriageRequest,
    TriageResponse,
)
from conformal.core import compute_weighted_conformal_quantile
from conformal.survival import FixedHorizonIPCWConformalSurvival
from conformal.triage import PAM50TriageArtifact


class SurvivalPredictor:
    def __init__(self, artifacts_dir: str = "artifacts"):
        self.artifacts_dir = artifacts_dir
        self.load_artifacts()

    def load_artifacts(self):
        coef_path = os.path.join(self.artifacts_dir, "model_coefficients.json")
        if not os.path.exists(coef_path):
            raise FileNotFoundError(f"Model coefficients file not found at {coef_path}")

        with open(coef_path, "r") as f:
            self.model_meta = json.load(f)

        self.coefficients: Dict[str, float] = self.model_meta["coefficients"]
        self.model_version: str = self.model_meta.get("model_version", "2.0.0")

        cov_path = os.path.join(self.artifacts_dir, "covariance_matrix.json")
        with open(cov_path, "r") as f:
            cov_data = json.load(f)
            self.cov_features: List[str] = cov_data["features"]
            self.vcov: np.ndarray = np.array(cov_data["matrix"], dtype=float)
            self.cov_var_times: Optional[np.ndarray] = (
                np.array(cov_data["baseline_times"], dtype=float)
                if "baseline_times" in cov_data
                else None
            )
            self.cum_base_var: Optional[np.ndarray] = (
                np.array(cov_data["cum_base_var"], dtype=float)
                if "cum_base_var" in cov_data
                else None
            )
            self.cum_xbar_dh0: Optional[np.ndarray] = (
                np.array(cov_data["cum_xbar_dh0"], dtype=float)
                if "cum_xbar_dh0" in cov_data
                else None
            )

        bh_path = os.path.join(self.artifacts_dir, "baseline_hazard.csv")
        times_list: List[float] = []
        hazards_list: List[float] = []
        with open(bh_path, "r") as f:
            for row in csv.DictReader(f):
                times_list.append(float(row["time"]))
                hazards_list.append(float(row["hazard"]))

        self.baseline_times = np.array(times_list, dtype=float)
        self.baseline_hazards = np.array(hazards_list, dtype=float)

        # Conditional-censoring OOF calibration dataset (R 5-fold Cox + conditional G(t|X))
        oof_path = os.path.join(self.artifacts_dir, "oof_cox_calibration.csv")
        with open(oof_path, "r") as f:
            mo_rows = [r for r in csv.DictReader(f) if r["cohort"] == "multiomic_662"]

        self.oof_times = np.array([float(r["time"]) for r in mo_rows], dtype=float)
        self.oof_events = np.array([int(r["event"]) for r in mo_rows], dtype=int)
        self.oof_rmst_60 = np.array([float(r["T_pred_60_rmst"]) for r in mo_rows], dtype=float)
        self.oof_g_trunc = np.array([float(r["G_cond_trunc"]) for r in mo_rows], dtype=float)
        self.oof_g_60 = np.array([float(r["G_cond_60"]) for r in mo_rows], dtype=float)

        self.conformal_calibrators: Dict[str, FixedHorizonIPCWConformalSurvival] = {}
        for alpha in (0.05, 0.10, 0.20):
            self.conformal_calibrators[f"{alpha:.2f}"] = self._fit_ipcw_calibrator(alpha)

        triage_path = os.path.join(self.artifacts_dir, "pam50_triage_artifact.json")
        self.triage_model = PAM50TriageArtifact(triage_path)

    def _fit_ipcw_calibrator(self, alpha: float) -> FixedHorizonIPCWConformalSurvival:
        cal = FixedHorizonIPCWConformalSurvival(horizon=60.0, alpha=alpha, weight_clip=20.0)
        cal.calibrate(
            self.oof_rmst_60,
            self.oof_times,
            self.oof_events,
            censoring_probs=self.oof_g_trunc,
            censoring_probs_horizon=self.oof_g_60,
        )
        return cal

    def get_variance_components_at(self, target_time: float) -> Tuple[float, np.ndarray]:
        if (
            self.cov_var_times is None
            or self.cum_base_var is None
            or self.cum_xbar_dh0 is None
        ):
            return 0.0, np.zeros(len(self.cov_features), dtype=float)
        idx = np.where(self.cov_var_times <= target_time)[0]
        if len(idx) == 0:
            return 0.0, np.zeros(len(self.cov_features), dtype=float)
        k = int(idx[-1])
        return float(self.cum_base_var[k]), self.cum_xbar_dh0[k]

    def get_baseline_hazard_at(self, target_time: float) -> float:
        idx = np.where(self.baseline_times <= target_time)[0]
        if len(idx) == 0:
            return 0.0
        return float(self.baseline_hazards[idx[-1]])

    def compute_step_rmst_60(self, hazard_ratio: float) -> float:
        horizon = 60.0
        mask = self.baseline_times <= horizon
        t_sub = self.baseline_times[mask]
        h_sub = self.baseline_hazards[mask]
        if len(t_sub) == 0:
            return horizon

        s_grid = np.exp(-h_sub * hazard_ratio)
        area = float(t_sub[0]) * 1.0
        if len(t_sub) > 1:
            area += float(np.sum(np.diff(t_sub) * s_grid[:-1]))
        area += float(horizon - t_sub[-1]) * float(s_grid[-1])
        return area

    def encode_profile(self, profile: PatientProfile) -> Tuple[np.ndarray, float]:
        x = np.zeros(len(self.cov_features), dtype=float)
        lp = 0.0

        for i, feat in enumerate(self.cov_features):
            val = 0.0
            if feat == "age":
                val = profile.age
            elif feat == "stageStage II":
                val = 1.0 if profile.stage == "Stage II" else 0.0
            elif feat == "stageStage III":
                val = 1.0 if profile.stage == "Stage III" else 0.0
            elif feat == "stageStage IV":
                val = 1.0 if profile.stage == "Stage IV" else 0.0
            elif feat == "erPositive":
                val = 1.0 if profile.er == "Positive" else 0.0
            elif feat == "prPositive":
                val = 1.0 if profile.pr == "Positive" else 0.0
            elif feat == "her2Positive":
                val = 1.0 if profile.her2 == "Positive" else 0.0
            elif feat == "pam50Luminal B":
                val = 1.0 if profile.pam50 == "Luminal B" else 0.0
            elif feat == "pam50Basal-like":
                val = 1.0 if profile.pam50 == "Basal-like" else 0.0
            elif feat == "pam50HER2-enriched":
                val = 1.0 if profile.pam50 == "HER2-enriched" else 0.0
            elif feat == "pam50Normal-like":
                val = 1.0 if profile.pam50 == "Normal-like" else 0.0
            elif feat == "pam50Unknown":
                val = 1.0 if profile.pam50 == "Unknown" else 0.0
            elif feat == "sig_score":
                val = profile.gene_signature_score

            x[i] = val
            lp += val * self.coefficients.get(feat, 0.0)

        return x, lp

    def predict(
        self,
        profile: PatientProfile,
        aci_offset: float = 0.0,
        shift_state: Optional[Dict[str, object]] = None,
    ) -> PredictionResponse:
        x, lp = self.encode_profile(profile)
        var_lp = float(np.dot(x, np.dot(self.vcov, x)))
        se_lp = math.sqrt(max(var_lp, 1e-8))
        hazard_ratio = math.exp(lp)

        target_points = [(1, 12.0), (3, 36.0), (5, 60.0)]
        curve: List[SurvivalPoint] = []
        prev_surv = 1.0

        for yrs, months in target_points:
            h0 = self.get_baseline_hazard_at(months)
            cumhaz = h0 * hazard_ratio
            surv_prob = math.exp(-cumhaz)

            if h0 > 0.0 and self.cum_base_var is not None and self.cum_xbar_dh0 is not None:
                bvar, xbh0 = self.get_variance_components_at(months)
                d_vec = x * h0 - xbh0
                var_logH = max(0.0, (bvar + float(np.dot(d_vec, np.dot(self.vcov, d_vec)))) / (h0 * h0))
                se_logH = math.sqrt(var_logH)
                surv_lower = math.exp(-cumhaz * math.exp(1.96 * se_logH))
                surv_upper = math.exp(-cumhaz * math.exp(-1.96 * se_logH))
            else:
                surv_upper = math.exp(-(h0 * math.exp(lp - 1.96 * se_lp)))
                surv_lower = math.exp(-(h0 * math.exp(lp + 1.96 * se_lp)))

            surv_prob = max(0.0, min(1.0, surv_prob))
            surv_lower = max(0.0, min(surv_prob, surv_lower))
            surv_upper = min(1.0, max(surv_prob, surv_upper))

            if surv_prob > prev_surv:
                surv_prob = prev_surv
            prev_surv = surv_prob

            curve.append(
                SurvivalPoint(
                    timepoint_years=yrs,
                    timepoint_months=int(months),
                    survival_probability=round(surv_prob, 4),
                    lower_ci_95=round(surv_lower, 4),
                    upper_ci_95=round(surv_upper, 4),
                )
            )

        rmst_60 = self.compute_step_rmst_60(hazard_ratio)
        eff_alpha = round(max(0.01, min(0.45, profile.alpha + aci_offset)), 4)

        mode = shift_state.get("mode", "exchangeable_ipcw") if shift_state else "exchangeable_ipcw"
        cal_n = self.conformal_calibrators["0.10"].n_observed_cal

        if mode == "abstained_out_of_support":
            q_eta = 60.0
            lpb_months = 0.0
        elif mode == "covariate_shift_weighted" and shift_state is not None:
            q_shifted = compute_weighted_conformal_quantile(
                shift_state["scores"],
                shift_state["joint_weights"],
                alpha=eff_alpha,
                test_weight=float(shift_state["w_test_joint"]),
            )
            if math.isfinite(q_shifted):
                q_eta = float(q_shifted)
                lpb_months = max(0.0, min(rmst_60, rmst_60 - q_eta))
            else:
                mode = "abstained_out_of_support"
                q_eta = 60.0
                lpb_months = 0.0
        else:
            mode = "exchangeable_ipcw"
            key = f"{eff_alpha:.2f}"
            cal = (
                self.conformal_calibrators[key]
                if abs(aci_offset) < 1e-6 and key in self.conformal_calibrators
                else self._fit_ipcw_calibrator(eff_alpha)
            )
            lpb_months = float(cal.predict_lower_bound(np.array([rmst_60]))[0])
            q_eta = float(cal.q_eta) if cal.q_eta is not None and math.isfinite(cal.q_eta) else 60.0
            cal_n = cal.n_observed_cal

        return PredictionResponse(
            model_version=self.model_version,
            linear_predictor=round(lp, 4),
            hazard_ratio=round(hazard_ratio, 4),
            cox_rmst_60_months=round(rmst_60, 2),
            conformal_lpb_months=round(lpb_months, 2),
            conformal_confidence_level=round(1.0 - profile.alpha, 2),
            effective_alpha=eff_alpha,
            conformal_mode=mode,
            conformal_calibrated_quantile_months=round(q_eta, 2),
            conformal_calibration_n=cal_n,
            survival_curve=curve,
            input_profile=profile.model_dump(),
        )

    def triage_pam50(self, req: TriageRequest) -> TriageResponse:
        source_id = None
        if req.preset is not None:
            preset_obj = self.triage_model.sample_presets.get(req.preset)
            if preset_obj is None:
                raise ValueError(f"Unknown triage preset '{req.preset}'")
            expr = dict(preset_obj["expression"])
            source_id = str(preset_obj["patient_id"])
            if req.gene_expression:
                expr.update(req.gene_expression)
        else:
            expr = dict(req.gene_expression or {})

        res = self.triage_model.triage(expr, alpha=req.alpha)
        return TriageResponse(**res, source_sample_id=source_id)
