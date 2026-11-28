"""Empirical benchmark runner for the unified TCGA-BRCA survival + conformal service (v2.1).

Evaluates leak-free pipelines across 50 splits:
1. 5-Fold Cross-Conformal LAC vs Single-Split LAC vs Randomized RAPS on PAM50 RNA data.
2. Fixed-Horizon (60m) Conditional-IPCW Conformal LPB (using 5-fold OOF Cox G(t|X)) vs
   Marginal-KM IPCW vs Parametric Normal LPB across N=662 and N=927 cohorts.
3. Covariate-Shift Robustness using Tibshirani density-ratio weights.
"""

import csv
import json
import os
import sys
from typing import Dict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root_dir)

from conformal.core import (
    RAPSClassifier,
    SplitConformalClassifier,
    compute_selective_metrics,
    evaluate_classification_coverage,
)
from conformal.shift import (
    WeightedConformalClassifier,
    compute_effective_sample_size,
    estimate_density_ratio_weights,
)
from conformal.survival import (
    FixedHorizonIPCWConformalSurvival,
    estimate_censoring_distribution,
    evaluate_lpb_coverage,
    lookup_censoring_prob,
)
from conformal.triage import (
    CrossConformalClassifier,
    build_and_export_pam50_artifact,
    load_pam50_raw_expression,
)


def run_pam50_benchmarks(n_splits: int = 50, seed: int = 42) -> Dict[str, object]:
    X, y, class_names, _, _ = load_pam50_raw_expression(
        os.path.join(root_dir, "data/processed/tcga_pam50_expression_213.csv")
    )
    results: Dict[str, object] = {}

    for alpha in (0.05, 0.10, 0.20):
        nominal = 1.0 - alpha
        sc_covs, sc_sizes, sc_single, sc_red = [], [], [], []
        cv_covs, cv_sizes, cv_single, cv_red = [], [], [], []
        raps_covs, raps_sizes, raps_single, raps_red = [], [], [], []

        for s in range(n_splits):
            sp_seed = seed + s
            # Hold out 20% test strictly untouched
            X_dev, X_te, y_dev, y_te = train_test_split(
                X, y, test_size=0.20, random_state=sp_seed, stratify=y
            )
            # Single split on dev: 75% train (60% overall), 25% cal (20% overall)
            X_tr, X_cal, y_tr, y_cal = train_test_split(
                X_dev, y_dev, test_size=0.25, random_state=sp_seed, stratify=y_dev
            )

            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=sp_seed)),
            ])
            pipe.fit(X_tr, y_tr)
            probs_cal = pipe.predict_proba(X_cal)
            probs_te = pipe.predict_proba(X_te)

            # 1. Single-Split LAC
            sc = SplitConformalClassifier(alpha=alpha)
            sc.calibrate(probs_cal, y_cal)
            sc_sets = sc.predict(probs_te)
            sc_ev = evaluate_classification_coverage(sc_sets, y_te, class_names)
            sc_sel = compute_selective_metrics(sc_sets, np.argmax(probs_te, axis=1), y_te)
            sc_covs.append(sc_ev["marginal_coverage"])
            sc_sizes.append(sc_ev["average_set_size"])
            sc_single.append(sc_ev["singleton_rate"])
            sc_red.append(sc_sel["error_reduction"])

            # 2. 5-Fold Cross-Conformal LAC over ALL dev samples
            cv_cc = CrossConformalClassifier(alpha=alpha, n_folds=5, C=0.5, seed=sp_seed)
            cv_cc.fit_and_calibrate(X_dev, y_dev)
            cv_probs_te = cv_cc.predict_probs(X_te)
            cv_sets = cv_cc.predict(X_te)
            cv_ev = evaluate_classification_coverage(cv_sets, y_te, class_names)
            cv_sel = compute_selective_metrics(cv_sets, np.argmax(cv_probs_te, axis=1), y_te)
            cv_covs.append(cv_ev["marginal_coverage"])
            cv_sizes.append(cv_ev["average_set_size"])
            cv_single.append(cv_ev["singleton_rate"])
            cv_red.append(cv_sel["error_reduction"])

            # 3. Single-Split Randomized RAPS
            raps = RAPSClassifier(alpha=alpha, k_reg=1, lam=0.10, randomized=True, seed=sp_seed)
            raps.calibrate(probs_cal, y_cal)
            raps_sets = raps.predict(probs_te, seed=sp_seed + 1000)
            raps_ev = evaluate_classification_coverage(raps_sets, y_te, class_names)
            raps_sel = compute_selective_metrics(raps_sets, np.argmax(probs_te, axis=1), y_te)
            raps_covs.append(raps_ev["marginal_coverage"])
            raps_sizes.append(raps_ev["average_set_size"])
            raps_single.append(raps_ev["singleton_rate"])
            raps_red.append(raps_sel["error_reduction"])

        results[f"nominal_{int(nominal * 100)}"] = {
            "nominal_coverage": nominal,
            "split_conformal_lac": {
                "coverage_mean": round(float(np.mean(sc_covs)), 4),
                "coverage_sd": round(float(np.std(sc_covs)), 4),
                "set_size_mean": round(float(np.mean(sc_sizes)), 4),
                "singleton_rate": round(float(np.mean(sc_single)), 4),
                "error_reduction_pct": round(float(np.mean(sc_red) * 100.0), 2),
            },
            "cross_conformal_5fold_lac": {
                "coverage_mean": round(float(np.mean(cv_covs)), 4),
                "coverage_sd": round(float(np.std(cv_covs)), 4),
                "set_size_mean": round(float(np.mean(cv_sizes)), 4),
                "singleton_rate": round(float(np.mean(cv_single)), 4),
                "error_reduction_pct": round(float(np.mean(cv_red) * 100.0), 2),
            },
            "raps_randomized": {
                "coverage_mean": round(float(np.mean(raps_covs)), 4),
                "coverage_sd": round(float(np.std(raps_covs)), 4),
                "set_size_mean": round(float(np.mean(raps_sizes)), 4),
                "singleton_rate": round(float(np.mean(raps_single)), 4),
                "error_reduction_pct": round(float(np.mean(raps_red) * 100.0), 2),
            },
        }
    return results


def _load_oof_cohort(cohort_name: str):
    path = os.path.join(root_dir, "artifacts/oof_cox_calibration.csv")
    with open(path, "r") as f:
        rows = [r for r in csv.DictReader(f) if r["cohort"] == cohort_name]
    times = np.array([float(r["time"]) for r in rows], dtype=float)
    events = np.array([int(r["event"]) for r in rows], dtype=int)
    rmst_60 = np.array([float(r["T_pred_60_rmst"]) for r in rows], dtype=float)
    g_trunc = np.array([float(r["G_cond_trunc"]) for r in rows], dtype=float)
    g_60 = np.array([float(r["G_cond_60"]) for r in rows], dtype=float)
    return times, events, rmst_60, g_trunc, g_60


def run_cox_ipcw_lpb_benchmarks(n_splits: int = 50, seed: int = 42) -> Dict[str, object]:
    out: Dict[str, object] = {}
    z_map = {0.10: 1.2816, 0.05: 1.6449}

    for cohort_key in ("multiomic_662", "full_clinical_927"):
        times, events, rmst_60, g_trunc, g_60 = _load_oof_cohort(cohort_key)
        cohort_res: Dict[str, object] = {"n_total": int(len(times)), "n_events": int(np.sum(events))}

        for alpha in (0.10, 0.05):
            cond_covs, cond_lpbs = [], []
            marg_covs, marg_lpbs = [], []
            wald_covs, wald_lpbs = [], []

            for s in range(n_splits):
                sp_seed = seed + s
                idx_cal, idx_te = train_test_split(
                    np.arange(len(times)), test_size=0.50, random_state=sp_seed, stratify=events
                )

                # 1. Conditional-IPCW Conformal LPB (using Cox G(t|X))
                c_ipcw = FixedHorizonIPCWConformalSurvival(horizon=60.0, alpha=alpha, weight_clip=20.0)
                c_ipcw.calibrate(
                    rmst_60[idx_cal],
                    times[idx_cal],
                    events[idx_cal],
                    censoring_probs=g_trunc[idx_cal],
                    censoring_probs_horizon=g_60[idx_cal],
                )
                l_cond = c_ipcw.predict_lower_bound(rmst_60[idx_te])
                ev_cond = evaluate_lpb_coverage(
                    l_cond, times[idx_te], events[idx_te], horizon=60.0, censoring_probs=g_trunc[idx_te]
                )
                cond_covs.append(ev_cond["ipcw_coverage"])
                cond_lpbs.append(ev_cond["mean_lpb"])

                # 2. Marginal-KM IPCW Conformal LPB
                m_ipcw = FixedHorizonIPCWConformalSurvival(horizon=60.0, alpha=alpha, weight_clip=20.0)
                m_ipcw.calibrate(rmst_60[idx_cal], times[idx_cal], events[idx_cal])
                l_marg = m_ipcw.predict_lower_bound(rmst_60[idx_te])
                ev_marg = evaluate_lpb_coverage(
                    l_marg, times[idx_te], events[idx_te], horizon=60.0, censoring_probs=g_trunc[idx_te]
                )
                marg_covs.append(ev_marg["ipcw_coverage"])
                marg_lpbs.append(ev_marg["mean_lpb"])

                # 3. Parametric Normal Wald LPB
                obs_c = ((events[idx_cal] == 1) & (times[idx_cal] <= 60.0)) | (times[idx_cal] > 60.0)
                t_tr_c = np.minimum(times[idx_cal][obs_c], 60.0)
                res_c = rmst_60[idx_cal][obs_c] - t_tr_c
                w_c = 1.0 / np.maximum(g_trunc[idx_cal][obs_c], 0.05)
                w_mean = float(np.average(res_c, weights=w_c))
                w_sd = float(np.sqrt(np.average((res_c - w_mean) ** 2, weights=w_c)))
                l_wald = np.clip(rmst_60[idx_te] - z_map[alpha] * w_sd, 0.0, 60.0)
                ev_wald = evaluate_lpb_coverage(
                    l_wald, times[idx_te], events[idx_te], horizon=60.0, censoring_probs=g_trunc[idx_te]
                )
                wald_covs.append(ev_wald["ipcw_coverage"])
                wald_lpbs.append(ev_wald["mean_lpb"])

            cohort_res[f"nominal_{int((1 - alpha) * 100)}"] = {
                "target_coverage": round(1.0 - alpha, 2),
                "conditional_ipcw_conformal_lpb": {
                    "ipcw_coverage_mean": round(float(np.mean(cond_covs)), 4),
                    "ipcw_coverage_sd": round(float(np.std(cond_covs)), 4),
                    "mean_lpb_months": round(float(np.mean(cond_lpbs)), 2),
                },
                "marginal_km_ipcw_lpb": {
                    "ipcw_coverage_mean": round(float(np.mean(marg_covs)), 4),
                    "ipcw_coverage_sd": round(float(np.std(marg_covs)), 4),
                    "mean_lpb_months": round(float(np.mean(marg_lpbs)), 2),
                },
                "parametric_normal_lpb": {
                    "ipcw_coverage_mean": round(float(np.mean(wald_covs)), 4),
                    "ipcw_coverage_sd": round(float(np.std(wald_covs)), 4),
                    "mean_lpb_months": round(float(np.mean(wald_lpbs)), 2),
                },
            }
        out[cohort_key] = cohort_res
    return out


def run_covariate_shift_benchmarks(n_splits: int = 50, seed: int = 42) -> Dict[str, object]:
    X, y, classes, _, _ = load_pam50_raw_expression(
        os.path.join(root_dir, "data/processed/tcga_pam50_expression_213.csv")
    )
    if "Normal-like" in classes:
        normal_idx = classes.index("Normal-like")
        keep = y != normal_idx
        X, y = X[keep], y[keep]
        uniq = sorted(np.unique(y).tolist())
        mapping = {old: new for new, old in enumerate(uniq)}
        y = np.array([mapping[v] for v in y], dtype=int)

    alpha = 0.10
    unweighted_covs, weighted_covs, ess_ratios = [], [], []

    for s in range(n_splits):
        sp_seed = seed + s
        rng = np.random.default_rng(sp_seed)
        x0_std = (X[:, 0] - np.mean(X[:, 0])) / max(np.std(X[:, 0]), 1e-6)
        prob_target = 1.0 / (1.0 + np.exp(-1.5 * x0_std))
        is_target = rng.uniform(0.0, 1.0, size=len(X)) < prob_target

        X_src, y_src = X[~is_target], y[~is_target]
        X_tgt, y_tgt = X[is_target], y[is_target]
        if len(X_src) < 40 or len(X_tgt) < 40 or len(np.unique(y_src)) < 4:
            continue

        X_tr, X_cal, y_tr, y_cal = train_test_split(
            X_src, y_src, test_size=0.40, random_state=sp_seed, stratify=y_src
        )
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=sp_seed)),
        ])
        pipe.fit(X_tr, y_tr)
        cal_probs = pipe.predict_proba(X_cal)
        tgt_probs = pipe.predict_proba(X_tgt)

        sc = SplitConformalClassifier(alpha=alpha)
        sc.calibrate(cal_probs, y_cal)
        unw_sets = sc.predict(tgt_probs)
        unweighted_covs.append(float(np.mean([y_tgt[i] in unw_sets[i] for i in range(len(y_tgt))])))

        w_cal, w_tgt, _, _ = estimate_density_ratio_weights(X_cal, X_tgt, regularization_C=0.2)
        ess_ratios.append(compute_effective_sample_size(w_cal) / len(w_cal))
        wc = WeightedConformalClassifier(alpha=alpha)
        wc.calibrate(cal_probs, y_cal, w_cal)
        w_sets = wc.predict(tgt_probs, w_tgt)
        weighted_covs.append(float(np.mean([y_tgt[i] in w_sets[i] for i in range(len(y_tgt))])))

    return {
        "nominal_coverage": 0.90,
        "n_valid_splits": len(weighted_covs),
        "mean_ess_ratio": round(float(np.mean(ess_ratios)), 4),
        "unweighted_conformal": {
            "coverage_mean": round(float(np.mean(unweighted_covs)), 4),
            "coverage_sd": round(float(np.std(unweighted_covs)), 4),
        },
        "weighted_conformal": {
            "coverage_mean": round(float(np.mean(weighted_covs)), 4),
            "coverage_sd": round(float(np.std(weighted_covs)), 4),
        },
    }


def main():
    print("=== Unified TCGA-BRCA Conformal Benchmark Suite (50 Splits, Upgraded Fixes) ===")
    triage_art = build_and_export_pam50_artifact(
        csv_path=os.path.join(root_dir, "data/processed/tcga_pam50_expression_213.csv"),
        out_path=os.path.join(root_dir, "artifacts/pam50_triage_artifact.json"),
    )
    print(
        f"Exported 5-fold Cross-Conformal PAM50 artifact (n_oof_cal={triage_art['n_oof_calibration']}, presets={list(triage_art['sample_presets'].keys())})"
    )

    pam50_res = run_pam50_benchmarks(n_splits=50)
    surv_res = run_cox_ipcw_lpb_benchmarks(n_splits=50)
    shift_res = run_covariate_shift_benchmarks(n_splits=50)

    summary = {
        "pam50_triage": pam50_res,
        "cox_ipcw_conformal_lpb": surv_res,
        "covariate_shift": shift_res,
    }
    out_json = os.path.join(root_dir, "artifacts/conformal_benchmark_results.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved benchmark results to {out_json}")
    c90 = pam50_res["nominal_90"]["cross_conformal_5fold_lac"]
    s90 = pam50_res["nominal_90"]["split_conformal_lac"]
    print(f"PAM50 90% Single-Split LAC: cov={s90['coverage_mean']*100:.2f}% +/- {s90['coverage_sd']*100:.2f}%, set={s90['set_size_mean']:.2f}, thr={s90['singleton_rate']*100:.1f}%")
    print(f"PAM50 90% 5-Fold Cross-Conf: cov={c90['coverage_mean']*100:.2f}% +/- {c90['coverage_sd']*100:.2f}%, set={c90['set_size_mean']:.2f}, thr={c90['singleton_rate']*100:.1f}%")
    m662 = surv_res["multiomic_662"]["nominal_95"]
    print(
        f"Multiomic (N=662) 95% LPB: Cond-IPCW={m662['conditional_ipcw_conformal_lpb']['ipcw_coverage_mean']*100:.2f}% "
        f"({m662['conditional_ipcw_conformal_lpb']['mean_lpb_months']}m) | Marg-KM={m662['marginal_km_ipcw_lpb']['ipcw_coverage_mean']*100:.2f}% "
        f"| Normal={m662['parametric_normal_lpb']['ipcw_coverage_mean']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
