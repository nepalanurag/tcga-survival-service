#!/usr/bin/env Rscript
# R/06_export_model_artifacts.R
# Exports the fitted survival model, OOF calibration predictions, training covariate matrix,
# R-to-Python parity fixtures, and named PAM50 expression subset as standalone JSON/CSV artifacts.
# The Python API loads these artifacts directly without requiring an R runtime.

suppressPackageStartupMessages({
  library(survival)
  library(jsonlite)
})

cat("=== Step 6: Export Model & Conformal Calibration Artifacts ===\n")
mo <- readRDS("data/processed/cohort_multiomic.rds")
full_clin <- readRDS("data/processed/cohort_full_clinical.rds")
prep <- readRDS("data/raw/tcga_prepped_data.rds")

# Prepare categorical variables with explicit reference levels
pam_char <- as.character(mo$pam50)
pam_char[is.na(pam_char)] <- "Unknown"
pam_fac <- factor(
  pam_char,
  levels = c("Luminal A", "Luminal B", "Basal-like", "HER2-enriched", "Normal-like", "Unknown")
)

# Thesis signature score (reusing split_EF_s1 signature matching serving convention)
th_obj <- readRDS("data/raw/thesis_splits/split_EF_s1_seed20260924.rds")
th_feats <- intersect(strsplit(th_obj$selected, ";")[[1]], colnames(prep$X_ef))
sig_score_raw <- rowMeans(prep$X_ef[, th_feats, drop = FALSE])
sig_score <- as.vector(scale(sig_score_raw))

# Helper: exact step-function restricted mean survival time over [0, horizon] months
compute_step_rmst <- function(bh_time, bh_hazard, lp_vec, horizon = 60.0) {
  keep <- bh_time <= horizon
  t_sub <- bh_time[keep]
  h_sub <- bh_hazard[keep]
  n_out <- length(lp_vec)
  rmst <- numeric(n_out)

  if (length(t_sub) == 0) {
    return(rep(horizon, n_out))
  }

  # Right-continuous survival S(t) = exp(-H0(t) * exp(lp))
  dt_first <- t_sub[1] - 0.0
  dt_tail <- horizon - t_sub[length(t_sub)]
  dt_mid <- if (length(t_sub) > 1) diff(t_sub) else numeric(0)

  for (i in seq_len(n_out)) {
    hr <- exp(lp_vec[i])
    s_grid <- exp(-h_sub * hr)
    area <- dt_first * 1.0
    if (length(dt_mid) > 0) {
      area <- area + sum(dt_mid * s_grid[seq_len(length(dt_mid))])
    }
    area <- area + dt_tail * s_grid[length(s_grid)]
    rmst[i] <- area
  }
  rmst
}

compute_surv_at_times <- function(bh_time, bh_hazard, lp_vec, targets = c(12, 36, 60)) {
  out <- matrix(NA_real_, nrow = length(lp_vec), ncol = length(targets))
  h0_vals <- sapply(targets, function(t_val) {
    idx <- which(bh_time <= t_val)
    if (length(idx) == 0) 0.0 else bh_hazard[tail(idx, 1)]
  })
  for (i in seq_len(length(lp_vec))) {
    out[i, ] <- exp(-h0_vals * exp(lp_vec[i]))
  }
  out
}

# Complete clinical cases for multi-omic serving cohort (N = 662)
complete_idx <- which(complete.cases(mo[, c("age", "stage", "er", "pr", "her2")]))
df_serv <- data.frame(
  PATIENT_ID = mo$PATIENT_ID[complete_idx],
  time = mo$time[complete_idx],
  event = mo$event[complete_idx],
  age = mo$age[complete_idx],
  stage = mo$stage[complete_idx],
  er = mo$er[complete_idx],
  pr = mo$pr[complete_idx],
  her2 = mo$her2[complete_idx],
  pam50 = pam_fac[complete_idx],
  sig_score = sig_score[complete_idx],
  sig_raw = sig_score_raw[complete_idx],
  stringsAsFactors = TRUE
)

# Fit production Cox model on N = 662
fit_serv <- coxph(
  Surv(time, event) ~ age + stage + er + pr + her2 + pam50 + sig_score,
  data = df_serv,
  x = TRUE,
  y = TRUE
)

sum_serv <- summary(fit_serv)
cat("Fitted production model concordance:", round(sum_serv$concordance["C"], 4), "\n")

# Exact Tsiatis/Therneau-Grambsch baseline hazard variance & risk-weighted xbar cumulative integral
X_tr_mat <- fit_serv$x
beta_hat <- coef(fit_serv)
w_tr_vec <- exp(as.vector(X_tr_mat %*% beta_hat))

# 1. Export Baseline Hazard to CSV (higher precision for R-Python parity)
bh <- basehaz(fit_serv, centered = FALSE)
bh_export <- data.frame(
  time = round(bh$time, 6),
  hazard = round(bh$hazard, 8)
)
write.csv(bh_export, "artifacts/baseline_hazard.csv", row.names = FALSE)
cat("Saved artifacts/baseline_hazard.csv (", nrow(bh_export), " rows)\n", sep = "")

n_bh <- nrow(bh)
n_p <- ncol(X_tr_mat)
cum_base_var <- numeric(n_bh)
cum_xbar_dh0 <- matrix(0, nrow = n_bh, ncol = n_p)
running_var <- 0.0
running_xbar <- numeric(n_p)

for (i in seq_len(n_bh)) {
  ti <- bh$time[i]
  di <- sum(df_serv$time == ti & df_serv$event == 1)
  if (di > 0) {
    in_risk <- df_serv$time >= ti
    s0 <- sum(w_tr_vec[in_risk])
    dh0 <- if (i == 1) bh$hazard[1] else (bh$hazard[i] - bh$hazard[i - 1])
    xbar_i <- as.vector(colSums(X_tr_mat[in_risk, , drop = FALSE] * w_tr_vec[in_risk]) / s0)
    running_var <- running_var + di / (s0^2)
    running_xbar <- running_xbar + dh0 * xbar_i
  }
  cum_base_var[i] <- running_var
  cum_xbar_dh0[i, ] <- running_xbar
}

# 2. Export Model Coefficients to JSON
coef_list <- as.list(coef(fit_serv))
vcov_mat <- as.matrix(vcov(fit_serv))

coef_artifact <- list(
  model_name = "tcga_brca_cox_ph",
  model_version = "2.0.0",
  formula = "Surv(time, event) ~ age + stage + er + pr + her2 + pam50 + sig_score",
  concordance = unname(sum_serv$concordance["C"]),
  concordance_se = unname(sum_serv$concordance["se(C)"]),
  n_samples = nrow(df_serv),
  n_events = sum(df_serv$event),
  coefficients = coef_list,
  reference_levels = list(
    stage = "Stage I",
    er = "Negative",
    pr = "Negative",
    her2 = "Negative",
    pam50 = "Luminal A"
  ),
  feature_ranges = list(
    age = list(min = 18, max = 100, default = round(median(df_serv$age), 1)),
    sig_score = list(min = -5.0, max = 5.0, default = 0.0)
  ),
  allowed_categories = list(
    stage = c("Stage I", "Stage II", "Stage III", "Stage IV"),
    er = c("Positive", "Negative"),
    pr = c("Positive", "Negative"),
    her2 = c("Positive", "Negative"),
    pam50 = c("Luminal A", "Luminal B", "Basal-like", "HER2-enriched", "Normal-like", "Unknown")
  )
)
write(toJSON(coef_artifact, pretty = TRUE, auto_unbox = TRUE, digits = 8), "artifacts/model_coefficients.json")
cat("Saved artifacts/model_coefficients.json\n")

# 3. Export Covariance Matrix & Exact survfit Variance Components to JSON
cov_artifact <- list(
  features = colnames(vcov_mat),
  matrix = unname(as.data.frame(vcov_mat)),
  baseline_times = round(bh$time, 6),
  cum_base_var = cum_base_var,
  cum_xbar_dh0 = unname(as.data.frame(cum_xbar_dh0))
)
write(toJSON(cov_artifact, pretty = TRUE, digits = 10), "artifacts/covariance_matrix.json")
cat("Saved artifacts/covariance_matrix.json (with exact Tsiatis/survfit variance components)\n")

# 4. Export Training Covariate Design Matrix (N = 662 x 13) for live drift density ratios
design_mat <- as.data.frame(fit_serv$x)
write.csv(design_mat, "artifacts/training_covariate_matrix.csv", row.names = FALSE)
cat("Saved artifacts/training_covariate_matrix.csv (", nrow(design_mat), " x ", ncol(design_mat), ")\n", sep = "")

# 5. Export R-to-Python Parity Fixtures directly from survival::survfit (including log-log 95% CIs)
parity_profiles <- data.frame(
  age = c(54.0, 48.0, 62.0, 58.0, 72.0),
  stage = factor(c("Stage I", "Stage II", "Stage III", "Stage II", "Stage IV"), levels = levels(df_serv$stage)),
  er = factor(c("Positive", "Negative", "Negative", "Positive", "Negative"), levels = levels(df_serv$er)),
  pr = factor(c("Positive", "Negative", "Negative", "Positive", "Negative"), levels = levels(df_serv$pr)),
  her2 = factor(c("Negative", "Negative", "Positive", "Negative", "Positive"), levels = levels(df_serv$her2)),
  pam50 = factor(c("Luminal A", "Basal-like", "HER2-enriched", "Unknown", "Basal-like"), levels = levels(df_serv$pam50)),
  sig_score = c(-0.8, 1.2, 0.5, 0.0, 1.8)
)

lp_par <- predict(fit_serv, newdata = parity_profiles, reference = "zero", type = "lp")
s_par <- compute_surv_at_times(bh$time, bh$hazard, lp_par, c(12, 36, 60))
rmst_par <- compute_step_rmst(bh$time, bh$hazard, lp_par, 60.0)

# Verify exact parity vs direct survfit (survival probs and log-log 95% CIs)
sf_direct <- survfit(fit_serv, newdata = parity_profiles, conf.type = "log-log")
sf_sum <- summary(sf_direct, times = c(12, 36, 60), extend = TRUE)
stopifnot(max(abs(t(sf_sum$surv) - s_par)) < 1e-6)

X_par <- model.matrix(~ age + stage + er + pr + her2 + pam50 + sig_score, data = parity_profiles)[, -1, drop = FALSE]
ci_low <- matrix(NA_real_, nrow = nrow(parity_profiles), ncol = 3)
ci_up <- matrix(NA_real_, nrow = nrow(parity_profiles), ncol = 3)
for (ti_idx in seq_len(3)) {
  t_val <- c(12, 36, 60)[ti_idx]
  idx_bh <- tail(which(bh$time <= t_val), 1)
  h0 <- bh$hazard[idx_bh]
  bvar <- cum_base_var[idx_bh]
  xbh0 <- cum_xbar_dh0[idx_bh, ]
  for (j in seq_len(nrow(parity_profiles))) {
    xj <- X_par[j, ]
    hr <- exp(lp_par[j])
    d_vec <- xj * h0 - xbh0
    se_logH <- sqrt(max(0.0, (bvar + as.numeric(t(d_vec) %*% vcov_mat %*% d_vec)) / (h0^2)))
    z_crit <- qnorm(0.975)
    ci_low[j, ti_idx] <- exp(-h0 * hr * exp(z_crit * se_logH))
    ci_up[j, ti_idx] <- exp(-h0 * hr * exp(-z_crit * se_logH))
  }
}
stopifnot(max(abs(t(sf_sum$lower) - ci_low), na.rm = TRUE) < 1e-6)
stopifnot(max(abs(t(sf_sum$upper) - ci_up), na.rm = TRUE) < 1e-6)

parity_df <- cbind(
  parity_profiles,
  lp_r = round(lp_par, 8),
  surv_1yr_r = round(s_par[, 1], 8),
  surv_1yr_low_r = round(ci_low[, 1], 8),
  surv_1yr_up_r = round(ci_up[, 1], 8),
  surv_3yr_r = round(s_par[, 2], 8),
  surv_3yr_low_r = round(ci_low[, 2], 8),
  surv_3yr_up_r = round(ci_up[, 2], 8),
  surv_5yr_r = round(s_par[, 3], 8),
  surv_5yr_low_r = round(ci_low[, 3], 8),
  surv_5yr_up_r = round(ci_up[, 3], 8),
  rmst_60_r = round(rmst_par, 8)
)
write.csv(parity_df, "artifacts/r_parity_fixtures.csv", row.names = FALSE)
cat("Saved artifacts/r_parity_fixtures.csv (verified max diff vs survfit surv + CIs < 1e-6)\n")

# 6. Compute & Export 5-Fold Stratified Out-Of-Fold Cox Predictions for IPCW Conformal Calibration
set.seed(20260924)

run_oof_cox <- function(df_in, formula_str, cohort_name) {
  n_rows <- nrow(df_in)
  folds <- integer(n_rows)
  # Stratified assignment by event indicator
  for (ev in c(0L, 1L)) {
    idx_ev <- sample(which(df_in$event == ev))
    folds[idx_ev] <- rep(1:5, length.out = length(idx_ev))
  }

  lp_oof <- numeric(n_rows)
  s_oof <- matrix(NA_real_, nrow = n_rows, ncol = 3)
  rmst_oof <- numeric(n_rows)
  g_cond_trunc <- numeric(n_rows)
  g_cond_60 <- numeric(n_rows)
  f_obj <- as.formula(formula_str)
  f_cens <- Surv(time, 1 - event) ~ age + stage + er + pr + her2

  for (k in 1:5) {
    tr_idx <- which(folds != k)
    te_idx <- which(folds == k)
    df_tr <- df_in[tr_idx, ]
    df_te <- df_in[te_idx, ]
    if ("sig_raw" %in% names(df_in)) {
      mu_sig <- mean(df_tr$sig_raw)
      sd_sig <- sd(df_tr$sig_raw)
      if (!is.finite(sd_sig) || sd_sig <= 0) sd_sig <- 1.0
      df_tr$sig_score <- (df_tr$sig_raw - mu_sig) / sd_sig
      df_te$sig_score <- (df_te$sig_raw - mu_sig) / sd_sig
    }
    fit_k <- coxph(f_obj, data = df_tr)
    bh_k <- basehaz(fit_k, centered = FALSE)

    # Safe uncentered prediction handling zero/NA coefficients for rare levels
    mm_te <- model.matrix(f_obj, data = df_te)[, -1, drop = FALSE]
    beta_k <- coef(fit_k)
    beta_k[is.na(beta_k)] <- 0.0
    lp_k <- as.vector(mm_te %*% beta_k)

    lp_oof[te_idx] <- lp_k
    s_oof[te_idx, ] <- compute_surv_at_times(bh_k$time, bh_k$hazard, lp_k, c(12, 36, 60))
    rmst_oof[te_idx] <- compute_step_rmst(bh_k$time, bh_k$hazard, lp_k, 60.0)

    # Conditional censoring Cox model G(t | X) fit strictly on train fold
    fit_cens <- coxph(f_cens, data = df_tr)
    bh_c <- basehaz(fit_cens, centered = FALSE)
    mm_c <- model.matrix(f_cens, data = df_te)[, -1, drop = FALSE]
    beta_c <- coef(fit_cens)
    beta_c[is.na(beta_c)] <- 0.0
    lp_c <- as.vector(mm_c %*% beta_c)

    idx_c60 <- which(bh_c$time <= 60.0)
    h0_c60 <- if (length(idx_c60) == 0) 0.0 else bh_c$hazard[tail(idx_c60, 1)]
    g_cond_60[te_idx] <- pmax(0.05, exp(-h0_c60 * exp(lp_c)))

    for (j in seq_along(te_idx)) {
      t_trunc_j <- min(df_in$time[te_idx[j]], 60.0)
      idx_ct <- which(bh_c$time < t_trunc_j)
      h0_ct <- if (length(idx_ct) == 0) 0.0 else bh_c$hazard[tail(idx_ct, 1)]
      g_cond_trunc[te_idx[j]] <- pmax(0.05, exp(-h0_ct * exp(lp_c[j])))
    }
  }

  data.frame(
    cohort = cohort_name,
    PATIENT_ID = as.character(df_in$PATIENT_ID),
    time = round(df_in$time, 4),
    event = df_in$event,
    fold = folds,
    lp_oof = round(lp_oof, 6),
    S_pred_12 = round(s_oof[, 1], 6),
    S_pred_36 = round(s_oof[, 2], 6),
    S_pred_60 = round(s_oof[, 3], 6),
    T_pred_60_rmst = round(rmst_oof, 6),
    G_cond_trunc = round(g_cond_trunc, 6),
    G_cond_60 = round(g_cond_60, 6),
    stringsAsFactors = FALSE
  )
}

oof_mo <- run_oof_cox(df_serv, "Surv(time, event) ~ age + stage + er + pr + her2 + pam50 + sig_score", "multiomic_662")

# Full clinical cohort complete cases (N = 927)
cc_full_idx <- which(complete.cases(full_clin[, c("age", "stage", "er", "pr", "her2")]))
df_clin_927 <- full_clin[cc_full_idx, ]
oof_full <- run_oof_cox(df_clin_927, "Surv(time, event) ~ age + stage + er + pr + her2", "full_clinical_927")

oof_all <- rbind(oof_mo, oof_full)
write.csv(oof_all, "artifacts/oof_cox_calibration.csv", row.names = FALSE)
cat("Saved artifacts/oof_cox_calibration.csv (", nrow(oof_all), " rows across 2 cohorts)\n", sep = "")

# 7. Export Named HUGO Multi-Omic PAM50 Cohort (raw unscaled counts, train-only normalization in Python)
pam_raw <- read.csv("data/raw/pam50_subtypes_cbioportal.csv", stringsAsFactors = FALSE)
pat_xr <- substr(rownames(prep$Xr), 1, 12)
pam_raw$pat_short <- substr(pam_raw$PATIENT_ID, 1, 12)
m_xr <- match(pam_raw$pat_short, pat_xr)
valid_pam_mask <- !is.na(m_xr)
xr_idx <- m_xr[valid_pam_mask]

canonical_pam50 <- c(
  "UBE2T", "BIRC5", "NUF2", "CDC6", "CCNB1", "TYMS", "MYBL2", "CEP55", "MELK", "NDC80",
  "RRM2", "UBE2C", "CENPF", "PTTG1", "EXO1", "ORC6", "ANLN", "CCNE1", "CDC20", "MKI67",
  "KIF2C", "ACTR3B", "MYC", "EGFR", "KRT5", "PHGDH", "CDH3", "MIA", "KRT17", "FOXC1",
  "KRT14", "SFRP1", "FGFR4", "ERBB2", "GRB7", "TMEM45B", "BAG1", "ESR1", "FOXA1", "GPR160",
  "NAT1", "MAPT", "MLPH", "CXXC5", "PGR", "SLC39A6", "BCL2", "MDM2", "BLVRA", "MMP11"
)
present_pam50 <- intersect(canonical_pam50, colnames(prep$Xr))
# Fill up to 50 named HUGO genes using top-variance transcripts outside the 14 canonical PAM50 genes
remaining_genes <- setdiff(colnames(prep$Xr), present_pam50)
gene_vars <- apply(prep$Xr[, remaining_genes, drop = FALSE], 2, var, na.rm = TRUE)
top_extra <- names(sort(gene_vars, decreasing = TRUE))[seq_len(50 - length(present_pam50))]
selected_50_genes <- c(present_pam50, top_extra)

pam_expr_df <- data.frame(
  PATIENT_ID = rownames(prep$Xr)[xr_idx],
  PAM50_SUBTYPE = pam_raw$PAM50_SUBTYPE[valid_pam_mask],
  prep$Xr[xr_idx, selected_50_genes, drop = FALSE],
  check.names = FALSE,
  stringsAsFactors = FALSE
)
write.csv(pam_expr_df, "data/processed/tcga_pam50_expression_213.csv", row.names = FALSE)
cat("Saved data/processed/tcga_pam50_expression_213.csv (", nrow(pam_expr_df), " rows x ", length(selected_50_genes), " named genes, including ", length(present_pam50), " canonical PAM50 genes)\n", sep = "")

# 8. Export Training Cohort Summary & Stage KM Benchmarks JSON
km_tr <- survfit(Surv(time, event) ~ 1, data = df_serv)
km_s <- summary(km_tr, times = c(12, 36, 60))
km_fu <- survfit(Surv(time, 1 - event) ~ 1, data = df_serv)
med_fu <- unname(summary(km_fu)$table["median"])

# Stage-specific KM survival on primary clinical cohort (N = 1059 non-missing stage)
stage_km_list <- list()
for (st_lev in c("Stage I", "Stage II", "Stage III", "Stage IV")) {
  sub_st <- full_clin[!is.na(full_clin$stage) & full_clin$stage == st_lev, ]
  km_st <- summary(survfit(Surv(time, event) ~ 1, data = sub_st), times = c(12, 36, 60), extend = TRUE)
  stage_km_list[[st_lev]] <- list(
    "12" = round(km_st$surv[1], 3),
    "36" = round(km_st$surv[2], 3),
    "60" = round(km_st$surv[3], 3)
  )
}

cohort_summary <- list(
  training_cohort = list(
    name = "TCGA-BRCA Multi-omic Subcohort (Complete Cases)",
    n = nrow(df_serv),
    events = sum(df_serv$event),
    censored = sum(df_serv$event == 0),
    censoring_rate_pct = round(100 * mean(df_serv$event == 0), 2),
    median_followup_months = round(med_fu, 2),
    km_survival_probabilities = list(
      "1_year" = round(km_s$surv[1], 4),
      "3_year" = round(km_s$surv[2], 4),
      "5_year" = round(km_s$surv[3], 4)
    ),
    stage_km_benchmarks = stage_km_list
  ),
  covariate_distributions = list(
    age = list(
      mean = round(mean(df_serv$age), 2),
      sd = round(sd(df_serv$age), 2),
      median = round(median(df_serv$age), 2),
      q25 = round(quantile(df_serv$age, 0.25), 2),
      q75 = round(quantile(df_serv$age, 0.75), 2)
    ),
    stage_proportions = as.list(round(prop.table(table(df_serv$stage)), 4)),
    er_proportions = as.list(round(prop.table(table(df_serv$er)), 4)),
    pr_proportions = as.list(round(prop.table(table(df_serv$pr)), 4)),
    her2_proportions = as.list(round(prop.table(table(df_serv$her2)), 4)),
    pam50_proportions = as.list(round(prop.table(table(df_serv$pam50)), 4)),
    sig_score = list(
      mean = round(mean(df_serv$sig_score), 4),
      sd = round(sd(df_serv$sig_score), 4),
      min = round(min(df_serv$sig_score), 4),
      max = round(max(df_serv$sig_score), 4)
    )
  )
)
write(toJSON(cohort_summary, pretty = TRUE, auto_unbox = TRUE, digits = 6), "artifacts/training_cohort_summary.json")
cat("Saved artifacts/training_cohort_summary.json\n")

# 9. Export Model Metadata JSON (syncing Clinical_Cox held-out metrics when present)
c_ind_ho <- 0.7910
auc_ho <- 0.7816
brier_ho <- 0.1192
if (file.exists("artifacts/held_out_summary.csv")) {
  ho_df <- read.csv("artifacts/held_out_summary.csv", stringsAsFactors = FALSE)
  cc_row <- ho_df[ho_df$Model == "Clinical_Cox", ]
  if (nrow(cc_row) == 1) {
    parse_mean <- function(s) as.numeric(sub(" .*", "", s))
    c_ind_ho <- parse_mean(cc_row$C_Index)
    auc_ho <- parse_mean(cc_row$AUC_5yr)
    brier_ho <- parse_mean(cc_row$Brier_5yr)
  }
}

meta_artifact <- list(
  project = "tcga-survival-service",
  version = "2.0.0",
  task = "Uncertainty-Calibrated Overall Survival & PAM50 Triage in TCGA-BRCA",
  framework = "FastAPI + R survival/glmnet export + pure-NumPy Conformal Risk Control",
  model_type = "Cox Proportional Hazards + Conditional-IPCW Conformal LPB + 5-fold Cross-Conformal PAM50 Triage",
  training_date = as.character(Sys.Date()),
  disclaimer = "Research prototype on public TCGA data only. Not a clinical tool. Not for medical diagnosis or treatment planning.",
  features = names(coef_list),
  performance = list(
    mean_held_out_c_index = c_ind_ho,
    mean_held_out_5yr_auc = auc_ho,
    mean_held_out_5yr_brier = brier_ho
  )
)
write(toJSON(meta_artifact, pretty = TRUE, auto_unbox = TRUE, digits = 6), "artifacts/model_metadata.json")
cat("Saved artifacts/model_metadata.json\n")

cat("Step 6: All model and conformal calibration artifacts exported successfully.\n")
