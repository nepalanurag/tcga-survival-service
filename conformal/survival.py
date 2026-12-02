"""Fixed-horizon IPCW Conformal Survival Analysis under right-censoring.

Supports both covariate-dependent conditional censoring G(t | X) and marginal
Kaplan-Meier G(t) fallback for weighted Candes-Lei-Ren (2023) Lower Predictive Bounds.
"""

from typing import Dict, Optional, Tuple
import numpy as np

from conformal.core import compute_weighted_conformal_quantile


def estimate_censoring_distribution(
    times: np.ndarray, events: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimates marginal censoring survival function G(t) = P(C > t) via Kaplan-Meier."""
    n = len(times)
    censored_events = (events == 0).astype(int)
    order = np.argsort(times)
    t_sorted = times[order]
    c_sorted = censored_events[order]

    unique_times, indices = np.unique(t_sorted, return_inverse=True)
    n_unique = len(unique_times)
    at_risk = np.zeros(n_unique, dtype=float)
    n_events = np.zeros(n_unique, dtype=float)

    for i in range(n):
        n_events[indices[i]] += c_sorted[i]

    current_risk = float(n)
    for idx in range(n_unique):
        at_risk[idx] = current_risk
        current_risk -= float(np.sum(indices == idx))

    surv = 1.0
    g_probs = np.zeros(n_unique, dtype=float)
    for idx in range(n_unique):
        if at_risk[idx] > 0:
            surv *= 1.0 - (n_events[idx] / at_risk[idx])
        g_probs[idx] = max(1e-3, surv)

    return unique_times, g_probs


def lookup_censoring_prob(
    t: float, unique_times: np.ndarray, g_probs: np.ndarray
) -> float:
    """Looks up left-continuous G(t-) from Kaplan-Meier step function."""
    idx = int(np.searchsorted(unique_times, t, side="left")) - 1
    if idx < 0:
        return 1.0
    return float(g_probs[min(idx, len(g_probs) - 1)])


class FixedHorizonIPCWConformalSurvival:
    """Calibrates IPCW Lower Predictive Bounds L(X) <= horizon for P(T >= L(X)) >= 1 - alpha."""

    def __init__(
        self,
        horizon: float = 60.0,
        alpha: float = 0.10,
        weight_clip: float = 20.0,
    ):
        self.horizon = horizon
        self.alpha = alpha
        self.weight_clip = weight_clip
        self.q_eta: Optional[float] = None
        self.km_times: Optional[np.ndarray] = None
        self.km_g: Optional[np.ndarray] = None
        self.n_observed_cal: int = 0
        self.used_conditional_censoring: bool = False

    def _observed_horizon_mask(
        self, times: np.ndarray, events: np.ndarray
    ) -> np.ndarray:
        return ((events == 1) & (times <= self.horizon)) | (times > self.horizon)

    def calibrate(
        self,
        predicted_rmst: np.ndarray,
        observed_times: np.ndarray,
        events: np.ndarray,
        censoring_probs: Optional[np.ndarray] = None,
        censoring_probs_horizon: Optional[np.ndarray] = None,
    ) -> float:
        """Calibrates one-sided IPCW LPB quantile from OOF Cox predictions.

        Uses conditional censoring weights 1 / G(min(T_i, H) | X_i) when provided,
        falling back to marginal Kaplan-Meier G(t) otherwise.
        """
        obs_mask = self._observed_horizon_mask(observed_times, events)
        self.n_observed_cal = int(np.sum(obs_mask))
        if self.n_observed_cal == 0:
            raise ValueError("No observed outcomes within calibration horizon.")

        t_trunc = np.minimum(observed_times[obs_mask], self.horizon)
        scores = predicted_rmst[obs_mask] - t_trunc

        if censoring_probs is not None:
            self.used_conditional_censoring = True
            g_obs = np.maximum(censoring_probs[obs_mask], 0.05)
            weights = np.minimum(1.0 / g_obs, self.weight_clip)
            if censoring_probs_horizon is not None:
                w_h = np.minimum(1.0 / np.maximum(censoring_probs_horizon, 0.05), self.weight_clip)
                # Upper-quartile test mass balances conservative coverage with stability against rare tails
                w_test = float(np.quantile(w_h, 0.75))
            else:
                w_test = float(np.quantile(weights, 0.75))
        else:
            self.used_conditional_censoring = False
            self.km_times, self.km_g = estimate_censoring_distribution(observed_times, events)
            weights = np.array(
                [
                    min(1.0 / max(lookup_censoring_prob(t_i, self.km_times, self.km_g), 1e-3), self.weight_clip)
                    for t_i in t_trunc
                ],
                dtype=float,
            )
            w_test = min(
                1.0 / max(lookup_censoring_prob(self.horizon, self.km_times, self.km_g), 1e-3),
                self.weight_clip,
            )

        self.q_eta = compute_weighted_conformal_quantile(
            scores, weights, self.alpha, test_weight=w_test
        )
        return self.q_eta

    def predict_lower_bound(self, predicted_rmst: np.ndarray) -> np.ndarray:
        if self.q_eta is None:
            raise RuntimeError("Calibrate must run before predict_lower_bound.")
        if np.isinf(self.q_eta):
            return np.zeros_like(predicted_rmst, dtype=float)
        return np.clip(predicted_rmst - self.q_eta, 0.0, np.minimum(self.horizon, predicted_rmst))


def evaluate_lpb_coverage(
    lower_bounds: np.ndarray,
    observed_times: np.ndarray,
    events: np.ndarray,
    horizon: float = 60.0,
    censoring_probs: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Computes IPCW-weighted and unweighted empirical LPB coverage P(min(T, H) >= L(X))."""
    obs_mask = ((events == 1) & (observed_times <= horizon)) | (observed_times > horizon)
    n_obs = int(np.sum(obs_mask))
    if n_obs == 0:
        return {"n_observed": 0, "ipcw_coverage": 0.0, "raw_coverage": 0.0, "mean_lpb": 0.0}

    t_trunc = np.minimum(observed_times[obs_mask], horizon)
    covered = (t_trunc >= lower_bounds[obs_mask] - 1e-9).astype(float)

    if censoring_probs is not None:
        weights = np.minimum(1.0 / np.maximum(censoring_probs[obs_mask], 0.05), 20.0)
    else:
        km_t, km_g = estimate_censoring_distribution(observed_times, events)
        weights = np.array(
            [min(1.0 / max(lookup_censoring_prob(t_i, km_t, km_g), 1e-3), 20.0) for t_i in t_trunc],
            dtype=float,
        )

    ipcw_cov = float(np.sum(weights * covered) / np.sum(weights))
    return {
        "n_observed": n_obs,
        "ipcw_coverage": ipcw_cov,
        "raw_coverage": float(np.mean(covered)),
        "mean_lpb": float(np.mean(lower_bounds)),
    }
