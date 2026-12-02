# TCGA-BRCA Conformal Survival & Subtype Service

[![CI](https://github.com/nepalanurag/tcga-survival-service/actions/workflows/ci.yml/badge.svg)](https://github.com/nepalanurag/tcga-survival-service/actions/workflows/ci.yml)


Live deployment: https://tcga-survival-service.vercel.app

Prognostic breast cancer survival modeling and PAM50 subtype triage on public TCGA-BRCA clinical and multi-omic data. Offline R scripts handle cohort derivation, proportional hazards testing, penalized gene-group modeling, and artifact export, while a standalone FastAPI service runs pure-NumPy Cox survival curves, exact `survfit` `log-log` 95% confidence intervals, distribution-free conformal bounds, and shift monitoring without calling R at runtime.

## Key Findings & Modeling Caveats

Standard clinical Cox models report asymptotic parameter confidence intervals rather than finite-sample survival outcome guarantees, and standard RNA classifiers force hard labels on ambiguous boundary tumors. Beyond engineering the conformal serving stack, empirical evaluation across held-out TCGA splits highlights two deliberate negative findings and one PH assumption caveat:

- **Multi-omic signatures do not beat clinical covariates**: Adding the binary-ER multi-omic thesis signature to clinical Cox (`Bridge`) drops held-out C-index slightly (`0.7910 -> 0.7859`, `Delta C-index = -0.0051`, all split p-values > 0.08). Screening 100 multi-omic features with L1 `cv.glmnet` alongside clinical variables (`Penalized Cox`) drops performance sharply to `C = 0.6519` (`5-year Brier = 0.2276`) due to high-dimensional overfitting (`107` features vs ~47 training events under `89.9%` censoring).
- **Survival model calibration & proportional hazards**: Out-of-fold 5-year Cox predictions match empirical Kaplan-Meier survival closely (`0.8323` predicted vs `0.8435` observed on `n = 662`; `0.8330` vs `0.8351` across the 5 held-out 70/30 clinical splits). In `R/02`, clinical Schoenfeld testing finds global non-proportionality (`p = 0.0447`) resolved by stratifying on stage and PR (`strata(stage, pr)`, `p = 0.428`). The served production API model (`R/06`, `n = 662`) keeps `stage` and `pr` as regression covariates against a single Breslow baseline (`cox.zph` global `p = 0.022`, `stage p = 0.088`) so stage-level hazard differences remain inspectable while conformal LPBs provide distribution-free finite-sample coverage.

## Validation Summary

### Held-Out Survival Benchmark (5 Stratified 70/30 Splits, `n = 662`)

| Model | C-Index (Mean +/- SD) | 5-Year AUC | 5-Year Calib Diff (vs 0.8351 KM) | 5-Year Brier |
| :--- | :---: | :---: | :---: | :---: |
| **Clinical Cox** | 0.7910 +/- 0.0311 | 0.7816 | -0.0021 | 0.1191 |
| **Random Survival Forest** | 0.7912 +/- 0.0348 | 0.7873 | -0.0038 | 0.1223 |
| **Bridge (Clinical + ER Sig)** | 0.7859 +/- 0.0361 | 0.7773 | -0.0023 | 0.1209 |
| **Penalized Cox (100 Gene Features)** | 0.6519 +/- 0.0688 | 0.6586 | -0.0362 | 0.2276 |

### Conformal Risk Control & PAM50 Triage (50 Splits, Full Tables in `REPORT.md`)

| Task / Cohort | Target Coverage | Method | Empirical Coverage (Mean +/- SD) | Notes |
| :--- | :---: | :--- | :---: | :--- |
| Multi-omic LPB (`n = 662`) | 90% | Conditional IPCW (`G(t\|X)`) | 91.21% +/- 2.57% | Mean LPB 40.30 mo |
| Multi-omic LPB (`n = 662`) | 95% | Conditional IPCW (`G(t\|X)`) | 96.27% +/- 1.73% | Normal Wald under-covers at 92.87% |
| Full clinical LPB (`N = 927`) | 95% | Conditional IPCW (`G(t\|X)`) | 95.80% +/- 1.85% | Normal Wald under-covers at 91.97% |
| PAM50 Triage (`n = 213`) | 90% | 5-fold Cross-Conformal LAC | 92.65% +/- 5.19% | Avg set size 1.66, 57.2% error reduction |
| RNA Covariate Shift | 90% | Logistic Density-Ratio Weighted | 94.97% +/- 4.14% | Mean ESS ratio 0.3504 |

## Architecture Summary

- **R Modeling & Artifact Export (`R/`)**: Derives the primary survival cohort (`N = 1,083`, `151` deaths, `86.06%` censoring) and multi-omic subcohort (`n = 662`, `67` deaths) from cBioPortal files, exports uncentered Cox parameters, Breslow baseline hazard, exact Tsiatis/survfit variance components (`cum_base_var`, `cum_xbar_dh0`), stage KM benchmarks, and 5-fold OOF conditional censoring probabilities `G(t | X)`.
- **Conformal Risk Control (`conformal/`)**: Pure-NumPy finite-sample quantiles, 5-fold Cross-Conformal PAM50 expression triage (`14` canonical PAM50 genes present in the matrix plus `36` top-variance transcripts), conditional-IPCW lower predictive bounds (`0 <= LPB <= RMST <= 60`), and Tibshirani logistic density-ratio shift reweighting.
- **Serving & Drift State (`api/`)**: FastAPI service validating inputs via Pydantic, dynamically switching between `exchangeable_ipcw`, `covariate_shift_weighted`, and `abstained_out_of_support` (`ESS < 60`), and persisting request telemetry and Gibbs-Candes (2021) online ACI updates (`POST /feedback`, `gamma = 0.05`) in SQLite (`DRIFT_DB_PATH`).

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

`Dockerfile` packages the Python serving runtime (`api/`, `conformal/`, `artifacts/`) with `DRIFT_DB_PATH=/tmp/tcga_survival_drift.db`:

```bash
docker build -t tcga-survival-service .
docker run -p 8000:8000 tcga-survival-service
```

Because the workbench UI calls live Python endpoints (`/predict`, `/triage`, `/drift`, `/feedback`), static-only hosts such as GitHub Pages cannot run the backend. `vercel.json` and `.vercelignore` handle serverless deployment on Vercel.

## API Endpoints

- `GET /`: Interactive HTML5/Canvas workbench (`api/static/index.html`) comparing predicted Cox curves against primary-cohort TCGA stage KM benchmarks and calibrated LPBs.
- `GET /health`: Service metadata, cohort summary, stage KM benchmarks, calibrated IPCW quantiles, active estimators, and persisted ACI state.
- `POST /predict`: Computes linear predictor, hazard ratio, 1/3/5-year survival curve with exact `survfit` `log-log` 95% CIs, `cox_rmst_60_months`, active `conformal_mode`, and `conformal_lpb_months` (`alpha in {0.05, 0.10, 0.20}`).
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
