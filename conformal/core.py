"""Core distribution-free conformal quantiles, RAPS classifier, and selective metrics."""

import math
from typing import Dict, List, Optional
import numpy as np


def compute_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Computes finite-sample adjusted split-conformal quantile ceil((n+1)*(1-alpha))/n."""
    n = len(scores)
    if n == 0:
        raise ValueError("Calibration set cannot be empty.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float(np.inf)

    sorted_scores = np.sort(scores)
    return float(sorted_scores[k - 1])


def compute_weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    alpha: float,
    test_weight: float = 1.0,
) -> float:
    """Computes weighted conformal quantile following Tibshirani et al. (2019).

    Assigns weights p_i = w_i / (sum(w) + test_weight) and p_test = test_weight / (sum(w) + test_weight).
    Returns inf if the calibration cumulative weight fails to reach 1 - alpha.
    """
    n = len(scores)
    if n == 0:
        raise ValueError("Calibration set cannot be empty.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    w_clean = np.maximum(0.0, np.asarray(weights, dtype=float))
    w_t = max(0.0, float(test_weight))
    total_w = float(np.sum(w_clean)) + w_t
    if total_w <= 0.0:
        return float(np.inf)

    order = np.argsort(scores)
    s_sorted = scores[order]
    cum_w = np.cumsum(w_clean[order] / total_w)

    idx = int(np.searchsorted(cum_w, 1.0 - alpha, side="left"))
    if idx >= n:
        return float(np.inf)
    return float(s_sorted[idx])


class SplitConformalClassifier:
    """Least Ambiguous Classifier (LAC) split conformal sets: s(x, y) = 1 - pi_y(x)."""

    def __init__(self, alpha: float = 0.10):
        self.alpha = alpha
        self.q_hat: Optional[float] = None

    def calibrate(self, probs: np.ndarray, y_true: np.ndarray) -> float:
        n_cal = len(y_true)
        scores = 1.0 - probs[np.arange(n_cal), y_true]
        self.q_hat = compute_conformal_quantile(scores, self.alpha)
        return self.q_hat

    def predict(self, probs: np.ndarray) -> List[List[int]]:
        if self.q_hat is None:
            raise RuntimeError("Classifier must be calibrated before predict.")
        cutoff = max(0.0, 1.0 - self.q_hat)
        sets: List[List[int]] = []
        for row in probs:
            inc = np.where(row >= cutoff)[0].tolist()
            sets.append(inc if inc else [int(np.argmax(row))])
        return sets


class RAPSClassifier:
    """Regularized Adaptive Prediction Sets (Angelopoulos et al., ICLR 2021)."""

    def __init__(
        self,
        alpha: float = 0.10,
        k_reg: int = 1,
        lam: float = 0.10,
        randomized: bool = True,
        seed: Optional[int] = 42,
    ):
        self.alpha = alpha
        self.k_reg = k_reg
        self.lam = lam
        self.randomized = randomized
        self.rng = np.random.default_rng(seed)
        self.q_hat: Optional[float] = None

    def _compute_scores(
        self, probs: np.ndarray, y: np.ndarray, u: np.ndarray
    ) -> np.ndarray:
        n = len(y)
        sorted_indices = np.argsort(-probs, axis=1)
        sorted_probs = np.take_along_axis(probs, sorted_indices, axis=1)
        scores = np.zeros(n, dtype=float)
        for i in range(n):
            rank = int(np.where(sorted_indices[i] == y[i])[0][0]) + 1
            prior = float(np.sum(sorted_probs[i, : rank - 1])) if rank > 1 else 0.0
            penalty = self.lam * max(0, rank - self.k_reg)
            scores[i] = prior + u[i] * sorted_probs[i, rank - 1] + penalty
        return scores

    def calibrate(self, probs: np.ndarray, y_true: np.ndarray) -> float:
        n_cal = len(y_true)
        u_cal = (
            self.rng.uniform(0.0, 1.0, size=n_cal)
            if self.randomized
            else np.ones(n_cal)
        )
        scores = self._compute_scores(probs, y_true, u_cal)
        self.q_hat = compute_conformal_quantile(scores, self.alpha)
        return self.q_hat

    def predict(self, probs: np.ndarray, seed: Optional[int] = None) -> List[List[int]]:
        if self.q_hat is None:
            raise RuntimeError("Classifier must be calibrated before predict.")
        n_test, n_classes = probs.shape
        sorted_indices = np.argsort(-probs, axis=1)
        sorted_probs = np.take_along_axis(probs, sorted_indices, axis=1)

        local_rng = np.random.default_rng(seed) if seed is not None else self.rng
        u_test = (
            local_rng.uniform(0.0, 1.0, size=n_test)
            if self.randomized
            else np.ones(n_test)
        )

        prediction_sets: List[List[int]] = []
        for i in range(n_test):
            included: List[int] = []
            cum_prob = 0.0
            for rank in range(1, n_classes + 1):
                prob_k = sorted_probs[i, rank - 1]
                penalty = self.lam * max(0, rank - self.k_reg)
                if self.randomized:
                    if cum_prob + u_test[i] * prob_k + penalty <= self.q_hat:
                        included.append(int(sorted_indices[i, rank - 1]))
                else:
                    included.append(int(sorted_indices[i, rank - 1]))
                    if cum_prob + prob_k + penalty >= self.q_hat:
                        break
                cum_prob += prob_k
            prediction_sets.append(included if included else [int(sorted_indices[i, 0])])
        return prediction_sets


def evaluate_classification_coverage(
    pred_sets: List[List[int]],
    y_true: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Computes empirical coverage, average set size, and singleton rate."""
    n = len(y_true)
    if n == 0:
        return {}
    covered = np.array([y_true[i] in pred_sets[i] for i in range(n)], dtype=bool)
    sizes = np.array([len(s) for s in pred_sets], dtype=int)

    class_cov: Dict[str, float] = {}
    for c in np.unique(y_true):
        mask = y_true == c
        cname = class_names[c] if class_names and c < len(class_names) else f"class_{c}"
        class_cov[cname] = float(np.mean(covered[mask]))

    return {
        "n_samples": n,
        "marginal_coverage": float(np.mean(covered)),
        "average_set_size": float(np.mean(sizes)),
        "singleton_rate": float(np.mean(sizes == 1)),
        "empty_set_rate": float(np.mean(sizes == 0)),
        "class_conditional_coverage": class_cov,
    }


def compute_selective_metrics(
    pred_sets: List[List[int]], y_pred_argmax: np.ndarray, y_true: np.ndarray
) -> Dict[str, float]:
    """Evaluates error reduction when abstaining on ambiguous sets (|C(X)| >= 2)."""
    n = len(y_true)
    sizes = np.array([len(s) for s in pred_sets], dtype=int)
    accepted = sizes == 1
    n_accepted = int(np.sum(accepted))
    throughput = n_accepted / n if n > 0 else 0.0

    baseline_err = float(np.mean(y_pred_argmax != y_true))
    selective_err = (
        float(np.mean(y_pred_argmax[accepted] != y_true[accepted]))
        if n_accepted > 0
        else 0.0
    )
    reduction = (
        (baseline_err - selective_err) / baseline_err if baseline_err > 0.0 else 0.0
    )

    return {
        "n_total": n,
        "n_accepted": n_accepted,
        "throughput": throughput,
        "escalation_rate": 1.0 - throughput,
        "baseline_error_rate": baseline_err,
        "selective_error_rate": selective_err,
        "error_reduction": reduction,
    }
