"""Leak-free PAM50 gene-expression Cross-Conformal (5-fold CV+) triage model."""

import csv
import json
import os
from typing import Dict, List, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from conformal.core import SplitConformalClassifier


def load_pam50_raw_expression(
    csv_path: str = "data/processed/tcga_pam50_expression_213.csv",
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str], np.ndarray]:
    """Loads unscaled named HUGO gene counts for the N=213 TCGA PAM50 cohort."""
    with open(csv_path, "r") as f:
        rows = list(csv.DictReader(f))

    gene_names = [k for k in rows[0].keys() if k not in ("PATIENT_ID", "PAM50_SUBTYPE")]
    classes = sorted({r["PAM50_SUBTYPE"] for r in rows})
    c2i = {c: i for i, c in enumerate(classes)}

    X = np.array([[float(r[g]) for g in gene_names] for r in rows], dtype=float)
    y = np.array([c2i[r["PAM50_SUBTYPE"]] for r in rows], dtype=int)
    patient_ids = np.array([r["PATIENT_ID"] for r in rows])
    return X, y, classes, gene_names, patient_ids


class CrossConformalClassifier:
    """5-fold Cross-Conformal LAC predictor using out-of-fold non-conformity scores."""

    def __init__(self, alpha: float = 0.10, n_folds: int = 5, C: float = 0.5, seed: int = 42):
        self.alpha = alpha
        self.n_folds = n_folds
        self.C = C
        self.seed = seed
        self.pipes: List[Pipeline] = []
        self.q_hat: float = float("inf")

    def fit_and_calibrate(self, X_dev: np.ndarray, y_dev: np.ndarray) -> Tuple[np.ndarray, float]:
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.seed)
        n_dev = len(y_dev)
        n_classes = len(np.unique(y_dev))
        probs_oof = np.zeros((n_dev, n_classes), dtype=float)
        self.pipes = []

        for tr_idx, val_idx in skf.split(X_dev, y_dev):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=self.C, max_iter=1000, random_state=self.seed)),
            ])
            pipe.fit(X_dev[tr_idx], y_dev[tr_idx])
            self.pipes.append(pipe)
            probs_oof[val_idx] = pipe.predict_proba(X_dev[val_idx])

        sc = SplitConformalClassifier(alpha=self.alpha)
        self.q_hat = sc.calibrate(probs_oof, y_dev)
        return probs_oof, self.q_hat

    def predict_probs(self, X: np.ndarray) -> np.ndarray:
        fold_probs = [p.predict_proba(X) for p in self.pipes]
        return np.mean(fold_probs, axis=0)

    def predict(self, X: np.ndarray) -> List[List[int]]:
        probs = self.predict_probs(X)
        sc = SplitConformalClassifier(alpha=self.alpha)
        sc.q_hat = self.q_hat
        return sc.predict(probs)


class PAM50TriageArtifact:
    """Zero-runtime-fit inference wrapper over exported 5-fold Cross-Conformal ensemble."""

    def __init__(self, artifact_path: str = "artifacts/pam50_triage_artifact.json"):
        with open(artifact_path, "r") as f:
            data = json.load(f)

        self.classes: List[str] = data["classes"]
        self.gene_names: List[str] = data["gene_names"]
        self.folds: List[Dict[str, np.ndarray]] = []
        for fold_obj in data["fold_models"]:
            self.folds.append({
                "mean": np.array(fold_obj["scaler_mean"], dtype=float),
                "scale": np.array(fold_obj["scaler_scale"], dtype=float),
                "coef": np.array(fold_obj["coef"], dtype=float),
                "intercept": np.array(fold_obj["intercept"], dtype=float),
            })
        self.q_hats: Dict[str, float] = data["cv_lac_q_hats"]
        self.n_oof_cal: int = int(data["n_oof_calibration"])
        self.sample_presets: Dict[str, Dict[str, object]] = data.get("sample_presets", {})

    def predict_probs(self, x_raw: np.ndarray) -> np.ndarray:
        probs_sum = np.zeros((len(x_raw), len(self.classes)), dtype=float)
        for fold in self.folds:
            safe_scale = np.where(fold["scale"] == 0.0, 1.0, fold["scale"])
            x_scaled = (x_raw - fold["mean"]) / safe_scale
            logits = x_scaled @ fold["coef"].T + fold["intercept"]
            logits = logits - np.max(logits, axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs_sum += exp_l / np.sum(exp_l, axis=1, keepdims=True)
        return probs_sum / float(len(self.folds))

    def triage(
        self, gene_expression: Dict[str, float], alpha: float = 0.10
    ) -> Dict[str, object]:
        missing = [g for g in self.gene_names if g not in gene_expression]
        if missing:
            raise ValueError(f"Missing required gene expression keys: {missing[:5]}")

        x_vec = np.array([[float(gene_expression[g]) for g in self.gene_names]], dtype=float)
        probs = self.predict_probs(x_vec)

        alpha_key = f"{alpha:.2f}"
        if alpha_key not in self.q_hats:
            raise ValueError(f"Unsupported alpha={alpha}; expected one of {list(self.q_hats.keys())}")

        sc = SplitConformalClassifier(alpha=alpha)
        sc.q_hat = float(self.q_hats[alpha_key])
        pred_idx_set = sc.predict(probs)[0]
        pred_idx_sorted = sorted(pred_idx_set, key=lambda idx: -float(probs[0, idx]))
        pred_labels = [self.classes[i] for i in pred_idx_sorted]
        top_idx = int(np.argmax(probs[0]))

        escalated = len(pred_labels) != 1
        recommended_pam50 = "Unknown" if escalated else pred_labels[0]

        return {
            "prediction_set": pred_labels,
            "set_size": len(pred_labels),
            "escalated": escalated,
            "recommended_pam50": recommended_pam50,
            "top_argmax_subtype": self.classes[top_idx],
            "top_argmax_probability": round(float(probs[0, top_idx]), 4),
            "target_coverage": round(1.0 - alpha, 2),
        }


def build_and_export_pam50_artifact(
    csv_path: str = "data/processed/tcga_pam50_expression_213.csv",
    out_path: str = "artifacts/pam50_triage_artifact.json",
    seed: int = 42,
) -> Dict[str, object]:
    """Fits leak-free 5-fold Cross-Conformal LAC on 85% dev cohort (n=180), keeping 15% test held out."""
    X, y, classes, gene_names, patient_ids = load_pam50_raw_expression(csv_path)

    # Disjoint 85% CV-calibration cohort (n=180) and 15% held-out test presets (n=33)
    X_dev, X_te, y_dev, y_te, _, pid_te = train_test_split(
        X, y, patient_ids, test_size=0.155, random_state=seed, stratify=y
    )

    cv_model = CrossConformalClassifier(alpha=0.10, n_folds=5, C=0.5, seed=seed)
    probs_oof, _ = cv_model.fit_and_calibrate(X_dev, y_dev)

    q_hats: Dict[str, float] = {}
    for alpha in (0.05, 0.10, 0.20):
        sc = SplitConformalClassifier(alpha=alpha)
        q_hats[f"{alpha:.2f}"] = round(float(sc.calibrate(probs_oof, y_dev)), 6)

    # Extract genuine held-out tumor presets using 5-fold ensemble at alpha=0.10
    probs_te = cv_model.predict_probs(X_te)
    sc_10 = SplitConformalClassifier(alpha=0.10)
    sc_10.q_hat = q_hats["0.10"]
    te_sets = sc_10.predict(probs_te)

    presets: Dict[str, Dict[str, object]] = {}
    for idx_row in range(len(X_te)):
        label = classes[y_te[idx_row]]
        s_len = len(te_sets[idx_row])
        expr_dict = {g: round(float(X_te[idx_row, j]), 4) for j, g in enumerate(gene_names)}
        if s_len == 1 and label == "Luminal A" and "singleton_luminal_a" not in presets:
            presets["singleton_luminal_a"] = {
                "patient_id": str(pid_te[idx_row]),
                "true_subtype": label,
                "expression": expr_dict,
            }
        elif s_len == 1 and label == "Basal-like" and "singleton_basal" not in presets:
            presets["singleton_basal"] = {
                "patient_id": str(pid_te[idx_row]),
                "true_subtype": label,
                "expression": expr_dict,
            }
        elif s_len >= 2 and "ambiguous_boundary" not in presets:
            presets["ambiguous_boundary"] = {
                "patient_id": str(pid_te[idx_row]),
                "true_subtype": label,
                "expression": expr_dict,
            }

    fold_models = []
    for pipe in cv_model.pipes:
        scaler: StandardScaler = pipe.named_steps["scaler"]
        clf: LogisticRegression = pipe.named_steps["clf"]
        fold_models.append({
            "scaler_mean": [round(float(v), 6) for v in scaler.mean_],
            "scaler_scale": [round(float(v), 6) for v in scaler.scale_],
            "coef": [[round(float(w), 6) for w in row] for row in clf.coef_],
            "intercept": [round(float(b), 6) for b in clf.intercept_],
        })

    artifact = {
        "calibration_method": "5-fold Cross-Conformal LAC",
        "classes": classes,
        "gene_names": gene_names,
        "n_oof_calibration": int(len(X_dev)),
        "n_test_held_out": int(len(X_te)),
        "fold_models": fold_models,
        "cv_lac_q_hats": q_hats,
        "sample_presets": presets,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(artifact, f, indent=2)
    return artifact
