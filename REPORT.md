# Technical Report: TCGA-BRCA Survival Modeling & Conformal Risk Service

## Cohort Derivation & Modeling Scope

This project combines survival modeling in R (`survival`, `glmnet`, `randomForestSRC`) with decoupled pure-NumPy conformal calibration and FastAPI serving over public cBioPortal TCGA-BRCA clinical and multi-omic data:
- **Cohort & Multi-Omic Data**: Clinical survival outcomes (`OS_MONTHS`, `OS_STATUS`) were extracted from primary cBioPortal clinical files (`N = 1083`), intersected with multi-omic RNA-seq + HM450 methylation matrices (`n = 737` total, `n = 662` complete clinical cases), and evaluated alongside consensus gene groups and five fixed 70/30 split definitions (`data/raw/thesis_splits/`).
- **Diagnostics & Bridge Evaluation**: Beyond Kaplan-Meier stratification, unstratified Cox PH regression, and Schoenfeld residual testing, the pipeline fits penalized group Cox (`glmnet`), evaluates honest held-out cross-validation across five 70/30 splits, tests ER-signature prognostic transfer beyond clinical covariates, exports JSON/CSV parameters independent of R, and enforces finite-sample conformal survival bounds (`conditional-IPCW` + `5-fold Cross-Conformal` triage).

## Data Provenance & Cohort Derivation

- **Data Source**: cBioPortal TCGA-BRCA datahub files:
  - `data_clinical_patient.txt` (1097 patient records)
  - `data_clinical_sample.txt` (1108 sample records)
  - `data_mrna_seq_v2_rsem.txt` (RNA-seq expression)
  - `data_methylation_hm450.txt` (HM450 DNA methylation)
- **Primary Tumor Sample Selection**: Filtered to `SAMPLE_TYPE == "Primary"` (1101 samples). Deduplicated to 1 primary sample per patient by prioritizing vial `01A`, yielding 1097 unique patients.
- **Survival Outcome Definition**: Overall survival months (`OS_MONTHS`) and vital status (`OS_STATUS`). Deaths from any cause are coded as events (1); living patients are censored (0).
- **Survival Cohort Filtering**: 14 patients were excluded due to missing follow-up or non-positive follow-up time (12 patients with `OS_MONTHS == 0`, 1 patient with negative follow-up `OS_MONTHS == -0.23`, and 1 patient with `OS_MONTHS == "[Not Available]"`).
- **Final Survival Cohort (N = 1083)**:
  - Events (Deaths): 151
  - Censored: 932
  - Censoring Rate: 86.06%
  - Median Follow-up (simple): 28.25 months
  - Median Follow-up (reverse Kaplan-Meier): 31.96 months
- **Multi-omic Subcohort (N = 737)**: Intersects the survival cohort with patients having complete profiling across both RNA-seq and HM450 methylation arrays. Contains 95 events and 642 censored (87.11% censoring rate), with median follow-up of 30.98 months. Complete clinical cases with non-missing age, stage, ER, PR, and HER2 total N = 662 (67 events, 89.88% censoring rate).
- **Cohort Size Difference Explanation**: The thesis ER cohort (n = 737) required non-missing ER IHC status and complete multi-omic profiling across both RNA-seq and HM450 methylation arrays. In contrast, the clinical survival cohort (N = 1083) reflects all TCGA-BRCA primary tumor patients with valid non-zero survival follow-up, regardless of whether methylation profiling was performed.

## Kaplan-Meier Survival Analysis

Kaplan-Meier survival estimation on the full cohort (N = 1083) yielded the following trajectory:

| Metric | Full Cohort Value (N = 1083) |
| :--- | :--- |
| Events (Deaths) | 151 |
| Censored | 932 (86.06%) |
| Median Follow-up (Reverse KM) | 31.96 months |
| Median Survival Time | 129.5 months [95% CI: 114.7, 244.9] |
| 1-Year Survival Probability | 0.980 [95% CI: 0.971, 0.989] |
| 5-Year Survival Probability | 0.820 [95% CI: 0.786, 0.856] |
| 10-Year Survival Probability | 0.570 [95% CI: 0.497, 0.654] |

### Stratified Kaplan-Meier Analysis & Log-Rank Tests

1. **By ER Status (N = 1035)**:
   - ER Negative: N = 238, 41 deaths, median survival = 244.9 months [95% CI: 114.0, NA]
   - ER Positive: N = 797, 100 deaths, median survival = 129.5 months [95% CI: 121.0, NA]
   - Log-rank test: chisq = 2.76, df = 1, p-value = 0.0967.
   - Saved figure: `figures/km_by_er_status.png`
2. **By PAM50 Molecular Subtype (N = 510)**:
   - Luminal A: N = 228, 33 deaths, median survival = 130.0 months [95% CI: 112.3, NA]
   - Luminal B: N = 124, 21 deaths, median survival = 107.0 months [95% CI: 81.6, NA]
   - Basal-like: N = 96, 13 deaths, median survival = NA [95% CI: 244.9, NA]
   - HER2-enriched: N = 54, 12 deaths, median survival = 101.0 months [95% CI: 100.6, NA]
   - Normal-like: N = 8, 2 deaths, median survival = NA [95% CI: 65.5, NA]
   - Log-rank test: chisq = 11.026, df = 4, p-value = 0.0263 (statistically significant survival distinction across intrinsic subtypes).
   - Saved figure: `figures/km_by_pam50_subtype.png`
   - Full cohort figure: `figures/km_overall.png`

## Clinical Cox Proportional Hazards Model & Schoenfeld Diagnostics

### Unstratified Model (N = 927 complete cases, 100 events)

Formula: `Surv(time, event) ~ age + stage + er + pr + her2`

| Covariate | Coef | SE | Z | p-value | Hazard Ratio [95% CI] |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Age | 0.0400 | 0.0077 | 5.174 | 2.29e-07 | 1.0408 [1.0251, 1.0567] |
| Stage II (vs Stage I) | 0.3615 | 0.3331 | 1.086 | 0.2777 | 1.4355 [0.7473, 2.7575] |
| Stage III (vs Stage I) | 1.4068 | 0.3435 | 4.095 | 4.22e-05 | 4.0831 [2.0825, 8.0057] |
| Stage IV (vs Stage I) | 2.7657 | 0.4277 | 6.467 | 1.00e-10 | 15.8903 [6.8719, 36.7438] |
| ER Positive (vs Neg) | -0.5490 | 0.3235 | -1.697 | 0.0896 | 0.5775 [0.3064, 1.0886] |
| PR Positive (vs Neg) | -0.2527 | 0.2961 | -0.853 | 0.3935 | 0.7767 [0.4347, 1.3878] |
| HER2 Positive (vs Neg) | 0.0687 | 0.2463 | 0.279 | 0.7802 | 1.0711 [0.6610, 1.7357] |

Concordance (C-index): 0.7883 (SE: 0.0242). Likelihood ratio test: chisq = 85.01 on 7 df, p < 1e-15.

### Proportional Hazards Assumption Test (Schoenfeld Residuals)

| Covariate | Chisq | Df | p-value | Proportional Hazards Violated? |
| :--- | :--- | :--- | :--- | :--- |
| Age | 0.0580 | 1 | 0.8100 | NO |
| Stage | 5.6330 | 3 | 0.1310 | NO |
| ER Status | 0.9680 | 1 | 0.3250 | NO |
| PR Status | 3.7830 | 1 | 0.0518 | BORDERLINE |
| HER2 Status | 0.8070 | 1 | 0.3690 | NO |
| **GLOBAL** | **14.3860** | **7** | **0.0447** | **YES (p < 0.05)** |

### Handling the Proportional Hazards Violation

The global Schoenfeld test reached statistical significance (p = 0.0447), driven by borderline non-proportionality in PR status (p = 0.0518) and tumor stage (p = 0.1310). To satisfy proportional hazards, a stratified Cox model was fit conditioning baseline hazards on tumor stage and PR status:

Formula: `Surv(time, event) ~ age + er + her2 + strata(stage, pr)`

Stratified model diagnostics:
- Age: chisq = 1.356, df = 1, p = 0.244
- ER Status: chisq = 0.253, df = 1, p = 0.615
- HER2 Status: chisq = 0.539, df = 1, p = 0.463
- **GLOBAL**: chisq = 2.775, df = 3, **p = 0.428** (fully satisfies the proportional hazards assumption).
- Age coefficient in stratified model: 0.0339 (HR = 1.0345 [1.0184, 1.0509], p = 2.24e-05).

## Penalized Cox Regression on Gene Groups

Penalized Cox regression (`glmnet` with `family = "cox"`, `cox.ties = "efron"`) was tuned via 10-fold cross-validation on multi-omic consensus gene groups combined with clinical covariates:
- Optimal lambda: $\lambda_{\text{min}} = 0.000093$ (cross-validated partial likelihood deviance = -11.9602).
- Conservative lambda: $\lambda_{\text{1se}} = 0.082986$ (cross-validated deviance = 1.2718).
- Selection at $\lambda_{\text{min}}$: 99 multi-omic features selected across 62 consensus groups.
- Top selected consensus groups:
  - Group 7: S100A7, S100A7A, S100A8 (calcium-binding protein cluster)
  - Group 6: GSTM1, METH_GSTM1 (glutathione S-transferase metabolic cluster)
  - Group 11: METH_BCL2, ESR1
  - Group 329: METH_COL12A1, METH_FOXK1, METH_ZNF462
  - Group 190: METH_IMMT, METH_PRSS27, METH_HUS1, METH_CXADR, METH_GSDMC, METH_ZNF154, FLT3
  - Group 298: METH_SLC35F1, METH_TOX, METH_SNAP91
  - Group 316: METH_KCNA1, METH_KCNA6, METH_GLB1L3, METH_CALN1
  - Group 332: METH_PAK6
  - Group 253: METH_ACCN1

## Bridge to the Thesis: Prognostic Transfer of ER-Status Gene Signature

The core scientific question: *Do the multi-omic features selected by the thesis model for ER status classification also predict overall survival?*

To test this, the thesis-selected gene signature (82 core consensus features across splits) was computed on training data and evaluated on held-out test data across all five 70/30 splits:

| Split | Seed | Clinical C-Index | Bridge C-Index (+ Thesis Sig) | Delta C-Index | Signature HR [95% CI] | Signature p-value |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 20260924 | 0.7396 | 0.7218 | -0.0179 | 1.4618 [0.950, 2.248] | 0.0842 |
| 2 | 20260925 | 0.8183 | 0.8079 | -0.0103 | 1.2833 [0.902, 1.826] | 0.1693 |
| 3 | 20260926 | 0.8061 | 0.8038 | -0.0023 | 1.0783 [0.776, 1.498] | 0.6523 |
| 4 | 20260927 | 0.7854 | 0.7952 | +0.0098 | 1.2253 [0.755, 1.988] | 0.4091 |
| 5 | 20260928 | 0.8056 | 0.8008 | -0.0048 | 0.9581 [0.618, 1.485] | 0.8467 |
| **Mean (SD)** | - | **0.7910 (0.0311)** | **0.7859 (0.0361)** | **-0.0051 (0.0103)** | **1.2014 (0.1915)** | - |

### Scientific Verdict
The thesis ER-status multi-omic signature achieves a high concordance (held-out C-index 0.7859), but does **NOT** improve prognostic discrimination over clinical covariates alone (mean Delta = -0.0051). Furthermore, the signature hazard ratio is not statistically significant in any split when adjusting for clinical age, stage, and ER status (all p > 0.08). The multi-omic features selected for ER status reflect estrogen receptor biology, which is already captured by standard IHC status and age, rather than independent orthogonal determinants of patient mortality.

## Held-Out Validation Across 5 Splits

The five splits used the exact same 70% train / 30% test stratified event sampling discipline as the ER classification splits, computing all feature screening, signature standardization, and Cox / Breslow / RSF fitting strictly on training data. Cox predictions use uncentered linear predictors (`reference = "zero"`) paired with `basehaz(..., centered = FALSE)`, `Penalized_Cox` uses median-centered Breslow hazard estimation, and `RSF` uses native 60-month survival forest curves.

### Per-Split Performance Table

| Model | Split | Seed | C-Index | 5-Year AUC | Observed 5-Yr KM | Mean Pred 5-Yr Surv | 5-Yr Calib Diff | 5-Year Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clinical Cox** | 1 | 20260924 | 0.7396 | 0.7001 | 0.7871 | 0.8503 | +0.0631 | 0.1759 |
| | 2 | 20260925 | 0.8183 | 0.8604 | 0.7944 | 0.8395 | +0.0450 | 0.1194 |
| | 3 | 20260926 | 0.8061 | 0.8054 | 0.8649 | 0.8307 | -0.0342 | 0.0944 |
| | 4 | 20260927 | 0.7854 | 0.7507 | 0.8719 | 0.8146 | -0.0572 | 0.1007 |
| | 5 | 20260928 | 0.8056 | 0.7913 | 0.8573 | 0.8300 | -0.0273 | 0.1051 |
| **Penalized Cox** | 1 | 20260924 | 0.6071 | 0.6268 | 0.7871 | 0.8225 | +0.0354 | 0.1859 |
| | 2 | 20260925 | 0.7264 | 0.7097 | 0.7944 | 0.8780 | +0.0836 | 0.1750 |
| | 3 | 20260926 | 0.5663 | 0.6297 | 0.8649 | 0.7606 | -0.1042 | 0.1723 |
| | 4 | 20260927 | 0.6445 | 0.6523 | 0.8719 | 0.7467 | -0.1252 | 0.2978 |
| | 5 | 20260928 | 0.7153 | 0.6746 | 0.8573 | 0.7866 | -0.0707 | 0.3069 |
| **Bridge (Thesis)** | 1 | 20260924 | 0.7218 | 0.7051 | 0.7871 | 0.8482 | +0.0611 | 0.1833 |
| | 2 | 20260925 | 0.8079 | 0.8333 | 0.7944 | 0.8396 | +0.0451 | 0.1202 |
| | 3 | 20260926 | 0.8038 | 0.8003 | 0.8649 | 0.8316 | -0.0332 | 0.0933 |
| | 4 | 20260927 | 0.7952 | 0.7604 | 0.8719 | 0.8151 | -0.0568 | 0.1026 |
| | 5 | 20260928 | 0.8008 | 0.7873 | 0.8573 | 0.8295 | -0.0278 | 0.1052 |
| **Random Survival Forest** | 1 | 20260924 | 0.7869 | 0.7635 | 0.7871 | 0.8420 | +0.0548 | 0.1587 |
| | 2 | 20260925 | 0.7588 | 0.7528 | 0.7944 | 0.8515 | +0.0571 | 0.1463 |
| | 3 | 20260926 | 0.8480 | 0.8703 | 0.8649 | 0.8287 | -0.0362 | 0.0926 |
| | 4 | 20260927 | 0.7943 | 0.8008 | 0.8719 | 0.8202 | -0.0516 | 0.0955 |
| | 5 | 20260928 | 0.7679 | 0.7492 | 0.8573 | 0.8140 | -0.0433 | 0.1185 |

### Summary Comparison Table (Mean across 5 Splits)

| Model | Held-Out C-Index (Mean +/- SD) | 5-Year AUC (Mean +/- SD) | 5-Year Brier Score (Mean +/- SD) | 5-Year Calibration Diff (Mean +/- SD) |
| :--- | :---: | :---: | :---: | :---: |
| **Clinical Cox** | **0.7910 +/- 0.0311** | 0.7816 +/- 0.0601 | **0.1191 +/- 0.0331** | **-0.0021 +/- 0.0528** |
| **Random Survival Forest** | **0.7912 +/- 0.0348** | **0.7873 +/- 0.0507** | 0.1223 +/- 0.0296 | -0.0038 +/- 0.0549 |
| **Bridge (Clinical + Thesis Sig)** | 0.7859 +/- 0.0361 | 0.7773 +/- 0.0481 | 0.1209 +/- 0.0362 | -0.0023 +/- 0.0521 |
| **Penalized Cox (Gene Groups)** | 0.6519 +/- 0.0688 | 0.6586 +/- 0.0345 | 0.2276 +/- 0.0685 | -0.0362 +/- 0.0911 |

All Clinical Cox, Bridge, and RSF held-out C-indices ranged cleanly from `0.7218` to `0.8480` with near-zero 5-year mean calibration bias (`-0.0021` to `-0.0038` against `0.8351` observed KM survival). In contrast, `Penalized Cox` dropped to `0.6519` C-index and `0.2276` Brier score: screening 100 multi-omic features on `~463` training samples with only `~47` events (`89.9%` censoring) puts 107 variables into L1 Cox (`EPV < 0.5`), triggering `glmnet` separation warnings (`maxit = 100000`) and shrinking clinical covariates.

## Production Artifact Export

The served Cox proportional hazards model (`v2.0.0`, unstratified specification `Surv(time, event) ~ age + stage + er + pr + her2 + pam50 + sig_score` on `n = 662`, 67 events), 5-fold stratified OOF calibration residuals (with fold-internal `sig_score` standardization), baseline training covariate matrix, R-to-Python parity fixtures, and named PAM50 multi-omic expression subset were exported as standalone artifacts:
1. `artifacts/model_coefficients.json`: Feature names, reference baseline categories, feature validation boundaries, and parameter estimates (8-digit JSON precision). Note on proportional hazards: the served unstratified model keeps `stage` and `pr` as explicit covariates (`cox.zph` global `chisq = 25.17, df = 13, p = 0.022`, `stage p = 0.088`), complementing the stratified clinical sensitivity model in `R/02` (`p = 0.428`). One clinical record (`TCGA-OL-A66H`) with missing raw age was median-imputed to `58` years in `R/00`.
2. `artifacts/baseline_hazard.csv`: Discrete step function $H_0(t)$ across 561 observed timepoints.
3. `artifacts/covariance_matrix.json`: $13 \times 13$ variance-covariance matrix $V = \text{vcov}(\hat{\beta})$ plus Tsiatis/Therneau-Grambsch baseline hazard variance `cum_base_var` and cumulative risk-weighted covariate integral `cum_xbar_dh0` for exact `survfit(..., conf.type = "log-log")` 95% survival CIs.
4. `artifacts/oof_cox_calibration.csv`: 5-fold stratified out-of-fold R Cox predictions (`1589` total rows: `662` multi-omic + `927` complete clinical cases), including exact step-integrated 60-month RMST (`T_pred_60_rmst`) and 5-fold OOF conditional Cox censoring probabilities (`G_cond_trunc` `[0.122247, 1.0]` and `G_cond_60` `[0.072647, 1.0]`). Mean OOF predicted 5-year survival is `0.8323` vs `0.8435` observed KM (`multiomic_662`) and `0.8267` vs `0.8383` (`full_clinical_927`).
5. `artifacts/training_covariate_matrix.csv`: $662 \times 13$ encoded training covariate matrix aligned row-for-row with `multiomic_662` OOF residuals for live density-ratio drift weighting.
6. `artifacts/r_parity_fixtures.csv`: 5 reference profiles evaluated directly via `survival::survfit(..., conf.type = "log-log")` (`max diff < 1e-6` in R for survival probabilities and 95% CI bounds; verified `< 1e-3` against Python `SurvivalPredictor`).
7. `artifacts/pam50_triage_artifact.json`: Leak-free 5-fold Cross-Conformal (`CrossConformalClassifier`) ensemble of `StandardScaler + LogisticRegression` models (`n_oof_calibration = 179`, 5 `fold_models`, `cv_lac_q_hats`) trained/calibrated on `data/processed/tcga_pam50_expression_213.csv` (50 named HUGO genes: 14 canonical PAM50 genes present in the variance-filtered thesis matrix plus 36 highest-variance transcripts).
8. `artifacts/training_cohort_summary.json` (including primary-cohort `stage_km_benchmarks`) & `artifacts/model_metadata.json` (`mean_held_out_c_index = 0.791`, `mean_held_out_5yr_auc = 0.7816`, `mean_held_out_5yr_brier = 0.1191`).

## Conformal Risk Control & Uncertainty Calibration (50 Monte Carlo Splits)

All conformal benchmarks were executed in `benchmarks/run_conformal_benchmarks.py` with results saved to `artifacts/conformal_benchmark_results.json`. Feature standardization (`StandardScaler`) was fit strictly inside each training fold.

### 1. Multi-Class PAM50 Gene-Expression Triage (`n = 213`, 50 Named HUGO Genes)

Evaluates single-split LAC (`split_conformal_lac`), 5-fold Cross-Conformal LAC (`cross_conformal_5fold_lac`), and randomized Regularized Adaptive Prediction Sets (`raps_randomized`) across 50 stratified splits (`80% dev / 20% test`).

| Target Nominal (`1 - alpha`) | Single-Split LAC Cov (Set Size, Singleton %) | Single-Split LAC Err Red | 5-Fold Cross-Conformal LAC Cov (Set Size, Singleton %) | 5-Fold Cross-Conformal Err Red | RAPS Cov (Set Size, Singleton %) | RAPS Err Red |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **95.0%** (`alpha = 0.05`) | 96.60% +/- 2.91% (2.28, 30.19%) | 71.22% | **97.30% +/- 2.52%** (2.28, 26.56%) | **81.99%** | 95.21% +/- 3.88% (2.31, 9.95%) | 82.99% |
| **90.0%** (`alpha = 0.10`) | 91.86% +/- 5.33% (1.71, 50.47%) | 53.16% | **92.65% +/- 5.19%** (1.66, 50.74%) | **57.16%** | 91.30% +/- 5.22% (1.73, 34.51%) | 59.82% |
| **80.0%** (`alpha = 0.20`) | 83.12% +/- 5.79% (1.24, 78.51%) | 24.48% | **81.95% +/- 5.47%** (1.15, 85.16%) | 19.27% | 83.30% +/- 5.30% (1.30, 71.26%) | 31.24% |

Deterministic 5-fold Cross-Conformal LAC serves `POST /triage` (`n_oof_calibration = 179`), pooling out-of-fold conformal residuals across all non-test samples to avoid the single-split `n_cal = 53` bottleneck while raising `90%` error reduction from `53.16%` to `57.16%` (`50.74%` singleton throughput) and `95%` error reduction from `71.22%` to `81.99%`. Ambiguous sets (`|C(X)| >= 2`) abstain and map `recommended_pam50 = "Unknown"`.

### 2. Fixed-Horizon (60m) Conditional-IPCW Conformal Cox Survival Lower Predictive Bounds

Diagnostic Cox modeling of the censoring process `Surv(time, 1 - event) ~ age + stage + er + pr + her2` showed statistically significant covariate-dependent censoring across both `full_clinical_927` (LRT `p = 2.3601e-05`: `age p < 0.0001`, `stageStage II p = 0.0228`, `stageStage III p = 0.0093`, `stageStage IV p = 0.0442`) and `multiomic_662` (C-index `0.5599`, LRT `p = 0.018167`). Accordingly, R (`R/06_export_model_artifacts.R`) fits 5-fold OOF conditional censoring probabilities `G(t | X)` (`G_cond_trunc`, `G_cond_60`), and `conformal/survival.py` computes clipped weights `w_i = min(1 / max(G, 0.05), weight_clip)` with `w_test = np.quantile(w_h, 0.75)` alongside marginal KM (`G(t)`) fallback.

Evaluation across 50 splits compares Conditional IPCW (`G(t | X)`), Marginal KM IPCW (`G(t)`), and one-sided Gaussian-residual Wald LPBs:

| Cohort | Target Coverage (`1 - alpha`) | Cond-IPCW Coverage (Mean LPB) | Marginal-KM Coverage (Mean LPB) | Parametric Normal Coverage (Mean LPB) |
| :--- | :---: | :---: | :---: | :---: |
| **Multi-omic (N = 662, 67 events)** | **90.0%** (`alpha = 0.10`) | **91.21% +/- 2.57%** (40.30 mo) | 91.15% +/- 2.48% (40.57 mo) | 90.64% +/- 1.84% (41.05 mo) |
| **Multi-omic (N = 662, 67 events)** | **95.0%** (`alpha = 0.05`) | **96.27% +/- 1.73%** (23.55 mo) | 96.20% +/- 1.69% (23.80 mo) | **92.87% +/- 1.37%** (36.96 mo, under-covers) |
| **Full Clinical (N = 927, 100 events)** | **90.0%** (`alpha = 0.10`) | **90.81% +/- 2.55%** (39.87 mo) | 90.28% +/- 2.43% (40.77 mo) | **89.60% +/- 1.98%** (41.49 mo, under-covers) |
| **Full Clinical (N = 927, 100 events)** | **95.0%** (`alpha = 0.05`) | **95.80% +/- 1.85%** (25.36 mo) | 95.72% +/- 1.81% (25.60 mo) | **91.97% +/- 1.45%** (37.53 mo, under-covers) |

Parametric Gaussian-error bounds under-cover at `90%` on Full Clinical (`89.60%`) and by `2.1` to `3.0` percentage points at `95%` due to right-skewed censored residuals, whereas conditional `G(t | X)` IPCW calibration satisfies strict nominal coverage in all four cells.

### 3. Covariate Shift Robustness, Active Mode Switching, & Online ACI

Across 50 splits with RNA expression shift (`Normal-like` excluded due to `n = 5`), Tibshirani logistic density-ratio reweighting yielded `mean_ess_ratio = 0.3504`, achieving **94.97% +/- 4.14%** coverage vs `94.58% +/- 3.63%` unweighted (`alpha = 0.10`). In production (`api/drift.py`, `api/predictor.py`), incoming covariates, ACI state (`aci_state`), and outcomes (`feedback_logs`) persist in SQLite (`DRIFT_DB_PATH`). Live `POST /predict` dynamically sets `conformal_mode`:
- `"exchangeable_ipcw"` when incoming shift is inactive;
- `"covariate_shift_weighted"` when drift is detected and density-ratio `ESS >= 60`;
- `"abstained_out_of_support"` (`conformal_lpb_months = 0.0`, `conformal_calibrated_quantile_months = 60.0`) when `ESS < 60`.
Additionally, `POST /feedback` implements Gibbs-Candes (2021) online Adaptive Conformal Inference (`gamma = 0.05`) to adjust `effective_alpha` over observed follow-up events.

## API Verification & Runtime Outputs

Verified against the updated conditional-IPCW + 5-fold Cross-Conformal + SQLite/ACI service via live `curl` (port `8012` with temporary SQLite store) and FastAPI `TestClient`:

### Verification 1: `GET /health` (Live `curl`, Port 8012, HTTP 200)
```json
{
  "status": "healthy",
  "model_name": "tcga_brca_cox_ph",
  "model_version": "2.0.0",
  "training_cohort": {
    "name": "TCGA-BRCA Multi-omic Subcohort (Complete Cases)",
    "n": 662,
    "events": 67,
    "censored": 595,
    "censoring_rate_pct": 89.88,
    "median_followup_months": 28.48
  },
  "conformal_status": {
    "horizon_months": 60,
    "censoring_estimator": "5-fold OOF Cox conditional G(t|X)",
    "triage_calibration": "5-fold Cross-Conformal LAC",
    "n_observed_calibration": 199,
    "q_eta_90_months": 14.27,
    "q_eta_95_months": 31.07,
    "pam50_triage_genes": 50
  },
  "aci_state": {
    "target_alpha": 0.1,
    "current_alpha_t": 0.1,
    "aci_offset": 0.0,
    "n_feedback": 0,
    "step_size_gamma": 0.05
  }
}
```

### Verification 2: `POST /predict` -> `POST /feedback` -> Post-Feedback `POST /predict` (Live `curl`, Port 8012, HTTP 200)
- Initial baseline `POST /predict` (`alpha = 0.10`): `linear_predictor: 1.8464`, `hazard_ratio: 6.3371`, `cox_rmst_60_months: 58.68`, `conformal_lpb_months: 44.41`, `effective_alpha: 0.1`, `conformal_mode: "exchangeable_ipcw"`, `conformal_calibrated_quantile_months: 14.27`.
- `POST /feedback` (`observed_time_months = 18`, `event = 1`, `predicted_lpb_months = 44`): `{"updated":true,"reason":"miscovered_event_before_lpb","realized_error":1,"previous_alpha_t":0.1,"updated_alpha_t":0.055,"n_feedback":1}`.
- Subsequent `POST /predict` (`alpha = 0.10`): adapts cleanly to stricter bound `effective_alpha: 0.055`, `conformal_calibrated_quantile_months: 25.83`, `conformal_lpb_months: 32.86`.
- Invariant check holds: $\text{LPB}_{90} = 44.41 \le \text{RMST}_{60} = 58.68 \le 60.0$ months, and post-miscoverage ACI narrows LPB from `44.41` to `32.86` months.

### Verification 3: `POST /triage` (5-Fold Cross-Conformal LAC, Held-Out Presets & Invalid 422, `TestClient`)
- Ambiguous boundary (`ambiguous_boundary` / `TCGA-A1-A0SJ-01`, `HTTP_STATUS: 200`): `{"prediction_set":["Luminal A","Luminal B"],"set_size":2,"escalated":true,"recommended_pam50":"Unknown","top_argmax_subtype":"Luminal A","top_argmax_probability":0.7727,"target_coverage":0.9,"source_sample_id":"TCGA-A1-A0SJ-01"}`
- Definitive Basal-like (`singleton_basal` / `TCGA-B6-A0RT-01`, `HTTP_STATUS: 200`): `{"prediction_set":["Basal-like"],"set_size":1,"escalated":false,"recommended_pam50":"Basal-like","top_argmax_subtype":"Basal-like","top_argmax_probability":0.952,"target_coverage":0.9,"source_sample_id":"TCGA-B6-A0RT-01"}`
- Invalid empty body (`HTTP_STATUS: 422`): `Provide either a valid 'preset' name or 'gene_expression' mapping.`

### Verification 4: Stage IV Shift Abstention & `GET /drift` (`TestClient`, HTTP 200)
Under heavy Stage IV older-age shift (`total_logged_requests: 25`, `96.0%` Stage IV vs `1.1%` baseline), `POST /predict` switched to `"conformal_mode":"abstained_out_of_support"` returning `"conformal_lpb_months":0.0`, `"conformal_calibrated_quantile_months":60.0`, and `GET /drift` returned `3` shift warnings (`Age drift`, `Stage distribution shift`, and `Joint covariate shift detected: density-ratio ESS ratio dropped to 0.03 (< 0.50)`), `active_conformal_mode: "abstained_out_of_support"`, `density_ratio_ess: 17.1`, `density_ratio_ess_ratio: 0.0259`, `mean_incoming_likelihood_ratio: 19.204`, `baseline_conformal_q_eta_90: 14.27`, and `shifted_conformal_q_eta_90: null`.

## Implementation Notes & Test Verification

1. **Deployment Configuration**: `Dockerfile` packages the Python serving stack with `DRIFT_DB_PATH=/tmp/tcga_survival_drift.db`, and `vercel.json` / `.vercelignore` configure `@vercel/python` routing for serverless FastAPI execution.
2. **Kaplan-Meier Figures**: Generated using base R `survival` plotting routines with 95% confidence bounds.
3. **PAM50 Sparse Subtype (`Normal-like`, `n = 5`)**: In `80%` dev splits, `Normal-like` has `4` samples, causing scikit-learn's `StratifiedKFold(n_splits=5)` minimum-class-count warning and monotone likelihood separation on one sparse Cox OOF fold (`lp_oof` min `-13.04`, bounded `RMST_60` `[12.18, 60.0]`); it is excluded from expression covariate-shift splits.
4. **Automated Tests (`22/22 passed` + R cohort check)**: `Rscript tests/test_cohort_reproducibility.R` reproduced `N = 1083, Events = 151, Censored = 932 (86.06%)`; `PYTHONPATH=. .venv/bin/pytest -v tests/` passed all 22 tests covering R-to-Python Cox/RMST/log-log 95% CI parity (`test_r_python_parity.py`), API routes/validation (`test_api.py`), conditional IPCW bounds (`alpha = 0.20, 0.10, 0.05`), 5-fold Cross-Conformal triage, Stage IV abstention, SQLite persistence, and `/feedback` ACI (`test_conformal_guarantees.py`).

## Software Environment

### R Environment (`sessionInfo()`)
```
R version 4.5.1 (2025-06-13)
Platform: aarch64-apple-darwin20
Running under: macOS 27.2.1

Matrix products: default
BLAS:   /Library/Frameworks/R.framework/Versions/4.5-arm64/Resources/lib/libRblas.0.dylib 
LAPACK: /Library/Frameworks/R.framework/Versions/4.5-arm64/Resources/lib/libRlapack.dylib;  LAPACK version 3.12.1

locale:
[1] C.UTF-8/C.UTF-8/C.UTF-8/C/C.UTF-8/C.UTF-8

time zone: America/Los_Angeles
tzcode source: internal

attached base packages:
[1] stats     graphics  grDevices utils     datasets  methods   base     

loaded via a namespace (and not attached):
[1] compiler_4.5.1
```

### Python Virtual Environment (`uv pip freeze`)
```
annotated-doc==0.0.7
annotated-types==0.8.0
anyio==4.16.0
certifi==2026.11.20
click==8.5.1
cloudpickle==3.1.3
fastapi==0.165.0
h11==0.16.0
httpcore==1.0.9
httpx==0.28.1
idna==3.20
iniconfig==2.3.1
joblib==1.6.0
narwhals==2.29.0
numpy==2.5.5
opentelemetry-api==1.45.2
packaging==26.3
pluggy==1.7.0
pydantic==2.14.4
pydantic-core==2.50.5
pygments==2.21.0
pytest==9.2.0
scikit-learn==1.9.1
scipy==1.18.1
starlette==1.10.0
threadpoolctl==3.8.0
typing-extensions==4.16.0
typing-inspection==0.4.5
uvicorn==0.54.0
```
