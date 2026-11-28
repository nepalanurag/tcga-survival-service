# api/drift.py
# SQLite-persisted request logging, live density-ratio shift adaptation, and Gibbs-Candes ACI tracking.

from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
import os
import sqlite3
import threading
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from api.schemas import PatientProfile
from conformal.core import compute_weighted_conformal_quantile
from conformal.shift import compute_effective_sample_size, estimate_density_ratio_weights


class DriftMonitor:
    def __init__(self, artifacts_dir: str = "artifacts", db_path: Optional[str] = None):
        self.lock = threading.Lock()
        self.db_path = db_path or os.environ.get("DRIFT_DB_PATH", "/tmp/tcga_survival_drift.db")
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_db()

        summary_path = os.path.join(artifacts_dir, "training_cohort_summary.json")
        if os.path.exists(summary_path):
            with open(summary_path, "r") as f:
                self.training_summary = json.load(f)
        else:
            self.training_summary = {}

        cov_mat_path = os.path.join(artifacts_dir, "training_covariate_matrix.csv")
        if os.path.exists(cov_mat_path):
            with open(cov_mat_path, "r") as f:
                rows = list(csv.DictReader(f))
            cols = list(rows[0].keys())
            self.X_train = np.array([[float(r[c]) for c in cols] for r in rows], dtype=float)
        else:
            self.X_train = None

        oof_path = os.path.join(artifacts_dir, "oof_cox_calibration.csv")
        if os.path.exists(oof_path):
            with open(oof_path, "r") as f:
                mo_rows = [r for r in csv.DictReader(f) if r["cohort"] == "multiomic_662"]
            self.oof_times = np.array([float(r["time"]) for r in mo_rows], dtype=float)
            self.oof_events = np.array([int(r["event"]) for r in mo_rows], dtype=int)
            self.oof_rmst_60 = np.array([float(r["T_pred_60_rmst"]) for r in mo_rows], dtype=float)
            self.oof_g_trunc = np.array([float(r["G_cond_trunc"]) for r in mo_rows], dtype=float)
            self.oof_g_60 = np.array([float(r["G_cond_60"]) for r in mo_rows], dtype=float)
        else:
            self.oof_times = None

        self._cached_n_req: int = -1
        self._cached_shift: Optional[Dict[str, object]] = None

    def _init_db(self) -> None:
        with self.lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS request_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    age REAL NOT NULL,
                    stage TEXT NOT NULL,
                    er TEXT NOT NULL,
                    pr TEXT NOT NULL,
                    her2 TEXT NOT NULL,
                    pam50 TEXT NOT NULL,
                    gene_signature_score REAL NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS aci_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    target_alpha REAL NOT NULL,
                    current_alpha REAL NOT NULL,
                    n_feedback INTEGER NOT NULL,
                    gamma REAL NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    observed_time_months REAL NOT NULL,
                    event INTEGER NOT NULL,
                    predicted_lpb_months REAL NOT NULL,
                    realized_error INTEGER NOT NULL,
                    updated_alpha REAL NOT NULL
                )
                """
            )
            cur.execute(
                "INSERT OR IGNORE INTO aci_state (id, target_alpha, current_alpha, n_feedback, gamma) VALUES (1, 0.10, 0.10, 0, 0.05)"
            )
            self._conn.commit()

    def reset_state(self) -> None:
        """Clears logged requests and resets ACI state (intended for test isolation)."""
        with self.lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM request_logs")
            cur.execute("DELETE FROM feedback_logs")
            cur.execute(
                "UPDATE aci_state SET target_alpha = 0.10, current_alpha = 0.10, n_feedback = 0 WHERE id = 1"
            )
            self._conn.commit()
            self._cached_n_req = -1
            self._cached_shift = None

    def log_request(self, profile: PatientProfile) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.lock:
            self._conn.execute(
                """
                INSERT INTO request_logs
                (created_at, age, stage, er, pr, her2, pam50, gene_signature_score)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    float(profile.age),
                    profile.stage,
                    profile.er,
                    profile.pr,
                    profile.her2,
                    profile.pam50,
                    float(profile.gene_signature_score),
                ),
            )
            self._conn.commit()
            self._cached_n_req = -1

    def _fetch_logged_profiles(self) -> List[PatientProfile]:
        cur = self._conn.execute(
            "SELECT age, stage, er, pr, her2, pam50, gene_signature_score FROM request_logs ORDER BY id ASC"
        )
        return [
            PatientProfile(
                age=r[0],
                stage=r[1],
                er=r[2],
                pr=r[3],
                her2=r[4],
                pam50=r[5],
                gene_signature_score=r[6],
            )
            for r in cur.fetchall()
        ]

    def get_aci_state(self) -> Dict[str, object]:
        with self.lock:
            cur = self._conn.execute(
                "SELECT target_alpha, current_alpha, n_feedback, gamma FROM aci_state WHERE id = 1"
            )
            target_a, curr_a, n_fb, gamma = cur.fetchone()
        return {
            "target_alpha": float(target_a),
            "current_alpha_t": float(curr_a),
            "aci_offset": float(curr_a - target_a),
            "n_feedback": int(n_fb),
            "step_size_gamma": float(gamma),
        }

    def record_feedback(
        self, observed_time_months: float, event: int, predicted_lpb_months: float
    ) -> Dict[str, object]:
        """Updates Gibbs-Candes (2021) online ACI miscoverage target alpha_t on informative outcomes."""
        with self.lock:
            cur = self._conn.execute(
                "SELECT target_alpha, current_alpha, n_feedback, gamma FROM aci_state WHERE id = 1"
            )
            target_a, curr_a, n_fb, gamma = cur.fetchone()

            if observed_time_months >= predicted_lpb_months - 1e-9:
                err = 0
                reason = "covered_outcome"
            elif event == 1:
                err = 1
                reason = "miscovered_event_before_lpb"
            else:
                return {
                    "updated": False,
                    "reason": "early_censored_before_lpb_uninformative",
                    "realized_error": None,
                    "previous_alpha_t": round(float(curr_a), 4),
                    "updated_alpha_t": round(float(curr_a), 4),
                    "n_feedback": int(n_fb),
                }

            next_a = max(0.005, min(0.50, float(curr_a) + float(gamma) * (float(target_a) - err)))
            new_n = int(n_fb) + 1
            now = datetime.now(timezone.utc).isoformat()
            self._conn.execute(
                "UPDATE aci_state SET current_alpha = ?, n_feedback = ? WHERE id = 1",
                (next_a, new_n),
            )
            self._conn.execute(
                """
                INSERT INTO feedback_logs
                (created_at, observed_time_months, event, predicted_lpb_months, realized_error, updated_alpha)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (now, observed_time_months, int(event), predicted_lpb_months, err, next_a),
            )
            self._conn.commit()
            return {
                "updated": True,
                "reason": reason,
                "realized_error": err,
                "previous_alpha_t": round(float(curr_a), 4),
                "updated_alpha_t": round(next_a, 4),
                "n_feedback": new_n,
            }

    def _compute_shift_arrays(
        self,
        logged: List[PatientProfile],
        encode_fn: Callable[[PatientProfile], Tuple[np.ndarray, float]],
    ) -> Dict[str, object]:
        n_req = len(logged)
        if self._cached_n_req == n_req and self._cached_shift is not None:
            return self._cached_shift

        if self.X_train is None or self.oof_times is None or n_req < 10:
            res = {"mode": "exchangeable_ipcw", "n_req": n_req}
            self._cached_n_req = n_req
            self._cached_shift = res
            return res

        X_incoming = np.array([encode_fn(p)[0] for p in logged], dtype=float)
        w_train, w_inc, _, _ = estimate_density_ratio_weights(
            self.X_train, X_incoming, regularization_C=0.5, max_clip=20.0
        )
        ess = compute_effective_sample_size(w_train)
        ess_ratio = ess / float(len(w_train))

        horizon = 60.0
        obs_mask = ((self.oof_events == 1) & (self.oof_times <= horizon)) | (self.oof_times > horizon)
        t_trunc = np.minimum(self.oof_times[obs_mask], horizon)
        scores = self.oof_rmst_60[obs_mask] - t_trunc

        w_ipcw = np.minimum(1.0 / np.maximum(self.oof_g_trunc[obs_mask], 0.05), 20.0)
        joint_weights = w_ipcw * w_train[obs_mask]
        w_h = np.minimum(1.0 / np.maximum(self.oof_g_60, 0.05), 20.0)
        w_test_joint = float(np.quantile(w_h, 0.75)) * float(np.mean(w_inc))

        q_90 = compute_weighted_conformal_quantile(
            scores, joint_weights, alpha=0.10, test_weight=w_test_joint
        )

        if ess_ratio < 0.25 or not math.isfinite(q_90):
            mode = "abstained_out_of_support"
        elif ess_ratio < 0.75:
            mode = "covariate_shift_weighted"
        else:
            mode = "exchangeable_ipcw"

        res = {
            "mode": mode,
            "n_req": n_req,
            "ess": ess,
            "ess_ratio": ess_ratio,
            "mean_inc_weight": float(np.mean(w_inc)),
            "scores": scores,
            "joint_weights": joint_weights,
            "w_test_joint": w_test_joint,
            "shifted_q_90": q_90,
        }
        self._cached_n_req = n_req
        self._cached_shift = res
        return res

    def get_active_calibration_state(
        self, encode_fn: Callable[[PatientProfile], Tuple[np.ndarray, float]]
    ) -> Dict[str, object]:
        with self.lock:
            logged = self._fetch_logged_profiles()
            return self._compute_shift_arrays(logged, encode_fn)

    def get_summary(
        self,
        encode_fn: Optional[Callable[[PatientProfile], Tuple[np.ndarray, float]]] = None,
        baseline_q_eta_90: Optional[float] = None,
    ) -> Dict[str, object]:
        with self.lock:
            logged = self._fetch_logged_profiles()
            n_req = len(logged)
            base_dist = self.training_summary.get("covariate_distributions", {})

            cur_aci = self._conn.execute(
                "SELECT target_alpha, current_alpha, n_feedback, gamma FROM aci_state WHERE id = 1"
            )
            t_a, c_a, n_fb, gamma = cur_aci.fetchone()
            aci_info = {
                "target_alpha": float(t_a),
                "current_alpha_t": round(float(c_a), 4),
                "aci_offset": round(float(c_a - t_a), 4),
                "n_feedback": int(n_fb),
                "step_size_gamma": float(gamma),
            }

            if n_req == 0:
                return {
                    "total_logged_requests": 0,
                    "message": "No prediction requests logged yet.",
                    "training_baseline": base_dist,
                    "incoming_distribution": {},
                    "drift_detected": False,
                    "drift_warnings": [],
                    "covariate_shift_metrics": {},
                    "aci_state": aci_info,
                }

            ages = [p.age for p in logged]
            mean_age = float(np.mean(ages))
            std_age = float(np.std(ages)) if n_req > 1 else 0.0
            scores_sig = [p.gene_signature_score for p in logged]
            mean_score = float(np.mean(scores_sig))
            std_score = float(np.std(scores_sig)) if n_req > 1 else 0.0

            stage_counts = Counter(p.stage for p in logged)
            er_counts = Counter(p.er for p in logged)
            pr_counts = Counter(p.pr for p in logged)
            her2_counts = Counter(p.her2 for p in logged)
            pam50_counts = Counter(p.pam50 for p in logged)

            incoming_dist = {
                "sample_count": n_req,
                "age": {
                    "mean": round(mean_age, 2),
                    "sd": round(std_age, 2),
                    "min": float(np.min(ages)),
                    "max": float(np.max(ages)),
                },
                "gene_signature_score": {
                    "mean": round(mean_score, 4),
                    "sd": round(std_score, 4),
                },
                "stage_proportions": {k: round(v / n_req, 4) for k, v in stage_counts.items()},
                "er_proportions": {k: round(v / n_req, 4) for k, v in er_counts.items()},
                "pr_proportions": {k: round(v / n_req, 4) for k, v in pr_counts.items()},
                "her2_proportions": {k: round(v / n_req, 4) for k, v in her2_counts.items()},
                "pam50_proportions": {k: round(v / n_req, 4) for k, v in pam50_counts.items()},
            }

            warnings: List[str] = []
            if base_dist and "age" in base_dist and n_req >= 10:
                base_age_mean = base_dist["age"]["mean"]
                base_age_sd = base_dist["age"]["sd"]
                se_age = base_age_sd / math.sqrt(max(n_req, 1))
                if abs(mean_age - base_age_mean) > 2.0 * se_age:
                    warnings.append(
                        f"Age drift detected: incoming mean {mean_age:.1f} vs baseline {base_age_mean:.1f} (threshold: >2 SE)"
                    )

            if base_dist and "stage_proportions" in base_dist and n_req >= 10:
                base_stage = base_dist["stage_proportions"]
                for st, prop in incoming_dist["stage_proportions"].items():
                    base_prop = base_stage.get(st, 0.0)
                    if abs(prop - base_prop) > 0.25:
                        warnings.append(
                            f"Stage distribution shift: {st} is {prop*100:.1f}% vs baseline {base_prop*100:.1f}%"
                        )

            shift_metrics: Dict[str, object] = {}
            if encode_fn is not None and n_req >= 10:
                sh = self._compute_shift_arrays(logged, encode_fn)
                if "ess_ratio" in sh:
                    ess_r = float(sh["ess_ratio"])
                    q_90 = float(sh["shifted_q_90"])
                    if ess_r < 0.50:
                        warnings.append(
                            f"Joint covariate shift detected: density-ratio ESS ratio dropped to {ess_r:.2f} (< 0.50)"
                        )
                    shift_metrics = {
                        "active_conformal_mode": sh["mode"],
                        "density_ratio_ess": round(float(sh["ess"]), 1),
                        "density_ratio_ess_ratio": round(ess_r, 4),
                        "mean_incoming_likelihood_ratio": round(float(sh["mean_inc_weight"]), 3),
                        "baseline_conformal_q_eta_90": (
                            round(baseline_q_eta_90, 2) if baseline_q_eta_90 is not None else None
                        ),
                        "shifted_conformal_q_eta_90": (
                            round(q_90, 2) if math.isfinite(q_90) else None
                        ),
                    }

            return {
                "total_logged_requests": n_req,
                "training_baseline": base_dist,
                "incoming_distribution": incoming_dist,
                "drift_detected": len(warnings) > 0,
                "drift_warnings": warnings,
                "covariate_shift_metrics": shift_metrics,
                "aci_state": aci_info,
            }
