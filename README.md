# TCGA-BRCA Conformal Survival & Subtype Service

Live deployment: https://tcga-survival-service.vercel.app

Prognostic breast cancer survival modeling and PAM50 subtype triage on public TCGA-BRCA clinical and multi-omic data. Offline R scripts handle cohort derivation, proportional hazards testing, penalized gene-group modeling, and artifact export, while a standalone FastAPI service runs pure-NumPy Cox survival curves, distribution-free conformal bounds, and shift monitoring without calling R at runtime.

## Overview

Most clinical Cox models report asymptotic parameter confidence intervals that capture coefficient uncertainty rather than finite-sample survival outcome guarantees, and standard subtype classifiers output hard argmax labels even on borderline Luminal A/B tumors. This project connects both parts in one workflow:

- **Survival modeling and PH diagnostics (`R/`)**: Derives the primary clinical survival cohort (`N = 1,083`, `151` deaths, `86.06%` censoring) and complete-case multi-omic cohort (`n = 662`, `67` deaths) from cBioPortal TCGA-BRCA files. Addresses the global Schoenfeld proportional hazards violation (`p = 0.0447`) via stratification (`p = 0.428`) and tests whether an ER-status multi-omic signature adds prognostic value over clinical covariates across five held-out 70/30 splits (`Delta C-index = -0.0051`).
- **PAM50 RNA triage (`POST /triage`, `conformal/triage.py`)**: Evaluates 50 named HUGO RNA-seq transcripts (`n = 213`) using a 5-fold Cross-Conformal LAC ensemble (`CrossConformalClassifier`, `n_oof_calibration = 179`). Ambiguous boundary profiles (`|C(X)| >= 2`) abstain and return `"Unknown"` for secondary IHC/FISH review instead of forcing a single label, cutting classification errors by `57.2%` at `alpha = 0.10` (`50.7%` singleton auto-routing) and `82.0%` at `alpha = 0.05`.
- **Conditional-IPCW survival bounds (`POST /predict`, `conformal/survival.py`)**: Computes 60-month Lower Predictive Bounds (`P(min(T, 60) >= L(X)) >= 1 - alpha_t`) using 5-fold out-of-fold R Cox conditional censoring weights `G(t | X)` alongside unstratified/step-integrated RMST (`T_pred_60_rmst`). Conditional Cox modeling of censoring (`Surv(time, 1 - event)`) confirms censoring depends on age and stage (`LRT p = 2.36e-05` on `N = 927`), avoiding parametric Gaussian under-coverage at `95%`.
- **Drift adaptation & online ACI (`GET /drift`, `POST /feedback`, `api/drift.py`)**: Persists request covariates, feedback outcomes, and Gibbs-Candes (2021) Adaptive Conformal Inference state (`gamma = 0.05`) in SQLite (`DRIFT_DB_PATH`). Computes Tibshirani et al. (2019) logistic density-ratio weights against the stored `662 x 13` training design matrix and switches `/predict` automatically between `exchangeable_ipcw`, `covariate_shift_weighted`, and `abstained_out_of_support` when effective sample size (`ESS`) drops below support thresholds (`< 60`).

## Validation Summary

Across 50 Monte Carlo evaluation splits (`benchmarks/run_conformal_benchmarks.py`, full tables in `REPORT.md`):

| Task / Cohort | Target Coverage | Method | Empirical Coverage (Mean +/- SD) | Notes |
| :--- | :---: | :--- | :---: | :--- |
| Multi-omic LPB (`n = 662`) | 90% | Conditional IPCW | 91.21% +/- 2.57% | Mean LPB 40.30 mo |
| Multi-omic LPB (`n = 662`) | 95% | Conditional IPCW | 96.27% +/- 1.73% | Normal Wald under-covers at 92.87% |
| Full clinical LPB (`N = 927`) | 95% | Conditional IPCW | 95.80% +/- 1.85% | Normal Wald under-covers at 91.97% |
| PAM50 Triage (`n = 213`) | 90% | 5-fold Cross-Conformal LAC | 92.65% +/- 5.19% | Avg set size 1.66, 57.2% error reduction |
| RNA Covariate Shift | 90% | Logistic Density-Ratio Weighted | 94.97% +/- 4.14% | Mean ESS ratio 0.3504 |

## Setup & Running Locally

### 1. Re-run R modeling & export artifacts (optional; exported JSON/CSV artifacts are included)

```bash
Rscript R/00_prep_survival_cohort.R
Rscript R/01_km_and_logrank.R
Rscript R/02_cox_ph_clinical.R
Rscript R/03_penalized_cox_gene_groups.R
Rscript R/04_bridge_thesis_signature.R
Rscript R/05_held_out_validation.R
Rscript R/06_export_model_artifacts.R
```

### 2. Python API, UI, and benchmarks (Python 3.12)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# Run API locally (UI available at http://127.0.0.1:8000/)
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Optional: regenerate 50-split conformal benchmarks and PAM50 artifact
PYTHONPATH=. python benchmarks/run_conformal_benchmarks.py
```

### 3. Tests

```bash
Rscript tests/test_cohort_reproducibility.R
PYTHONPATH=. .venv/bin/pytest -v tests/
```

### 4. Container / Vercel

`Dockerfile` packages only the Python runtime (`api/`, `conformal/`, `artifacts/`), defaulting `DRIFT_DB_PATH` to `/tmp/tcga_survival_drift.db`:

```bash
docker build -t tcga-survival-service .
docker run -p 8000:8000 tcga-survival-service
```

Because the interactive workbench calls live Python endpoints (`/predict`, `/triage`, `/drift`, `/feedback`), static hosts such as GitHub Pages cannot execute the model backend. `vercel.json` and `.vercelignore` are included for serverless Python deployment on Vercel.

## API Endpoints

- `GET /`: Interactive HTML5/Canvas workbench (`api/static/index.html`) comparing predicted Cox trajectories against TCGA stage KM benchmarks and calibrated LPBs.
- `GET /health`: Service metadata, cohort summary, calibrated IPCW quantiles, active estimators, and persisted ACI state.
- `POST /predict`: Computes linear predictor, hazard ratio, 1/3/5-year survival curve with 95% parameter CIs, `cox_rmst_60_months`, active `conformal_mode`, and `conformal_lpb_months` (`alpha in {0.05, 0.10, 0.20}`).
- `POST /triage`: Evaluates held-out expression presets (`singleton_luminal_a`, `singleton_basal`, `ambiguous_boundary`) or custom 50-gene mappings, returning the conformal subtype set and escalation flag.
- `GET /drift`: Compares SQLite-logged requests against baseline cohort distributions, flags >2 SE univariate shifts, and reports Tibshirani density-ratio ESS.
- `POST /feedback`: Records observed follow-up (`observed_time_months`, `event`, `predicted_lpb_months`) and updates the online ACI miscoverage target `alpha_t`.

## Repository Layout

```
tcga-survival-service/
├── R/                  # Cohort derivation, PH diagnostics, and artifact export
├── conformal/          # NumPy conformal quantiles, RAPS, conditional IPCW, shift, triage
├── api/                # FastAPI app, schemas, predictor, SQLite drift monitor, static UI
├── artifacts/          # Exported Cox parameters, OOF predictions, and benchmark outputs
├── benchmarks/         # 50-split conformal classification, LPB, and shift evaluation
├── data/               # Raw clinical inputs and processed survival/expression subsets
├── figures/            # Saved R Kaplan-Meier plots
└── tests/              # Cohort reproducibility, R-Python parity, API, and conformal checks
```

Built on public TCGA-BRCA data for statistical modeling research only. Not validated for clinical diagnosis or patient management.
