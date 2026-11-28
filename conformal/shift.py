"""Covariate-shift density ratio weighting and weighted conformal adaptation (Tibshirani et al., 2019)."""

from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from conformal.core import compute_weighted_conformal_quantile


def compute_effective_sample_size(weights: np.ndarray) -> float:
    """Computes Kish effective sample size ESS = (sum w)^2 / sum(w^2)."""
    w = np.asarray(weights, dtype=float)
    denom = float(np.sum(w ** 2))
    if denom <= 0.0:
        return 0.0
    return float((np.sum(w) ** 2) / denom)


def estimate_density_ratio_weights(
    X_source: np.ndarray,
    X_target: np.ndarray,
    regularization_C: float = 1.0,
    max_clip: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler, LogisticRegression]:
    """Estimates likelihood ratio weights w(x) = p_target(x) / p_source(x) via domain classifier.

    Standardizes source and target jointly strictly on covariate features X (no label use)
    so feature-scale differences do not distort the logistic density ratio.
    Returns (weights_source, weights_target, scaler, classifier).
    """
    n_source = len(X_source)
    n_target = len(X_target)
    if n_source == 0 or n_target == 0:
        raise ValueError("Source and target covariate matrices must be non-empty.")

    X_domain = np.vstack([X_source, X_target])
    y_domain = np.hstack([np.zeros(n_source), np.ones(n_target)])

    scaler = StandardScaler()
    X_domain_scaled = scaler.fit_transform(X_domain)

    clf = LogisticRegression(C=regularization_C, max_iter=1000, random_state=42)
    clf.fit(X_domain_scaled, y_domain)

    prior_ratio = float(n_source) / float(n_target)

    def _to_ratio(X_in: np.ndarray) -> np.ndarray:
        p = clf.predict_proba(scaler.transform(X_in))[:, 1]
        p = np.clip(p, 1e-4, 1.0 - 1e-4)
        return np.clip((p / (1.0 - p)) * prior_ratio, 0.05, max_clip)

    return _to_ratio(X_source), _to_ratio(X_target), scaler, clf


class WeightedConformalClassifier:
    """Weighted Conformal Prediction for classification under covariate shift."""

    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha
        self.cal_scores: Optional[np.ndarray] = None
        self.cal_weights: Optional[np.ndarray] = None

    def calibrate(
        self,
        cal_probs: np.ndarray,
        y_cal: np.ndarray,
        cal_weights: np.ndarray,
    ) -> None:
        n_cal = len(y_cal)
        self.cal_scores = 1.0 - cal_probs[np.arange(n_cal), y_cal]
        self.cal_weights = np.maximum(1e-4, np.asarray(cal_weights, dtype=float))

    def predict(
        self, test_probs: np.ndarray, test_weights: np.ndarray
    ) -> List[List[int]]:
        if self.cal_scores is None or self.cal_weights is None:
            raise RuntimeError("WeightedConformalClassifier must be calibrated before predict.")

        sets: List[List[int]] = []
        for j, row in enumerate(test_probs):
            q_hat = compute_weighted_conformal_quantile(
                self.cal_scores,
                self.cal_weights,
                self.alpha,
                test_weight=float(test_weights[j]),
            )
            cutoff = max(0.0, 1.0 - q_hat) if np.isfinite(q_hat) else 0.0
            included = np.where(row >= cutoff)[0].tolist()
            sets.append(included if included else [int(np.argmax(row))])
        return sets
