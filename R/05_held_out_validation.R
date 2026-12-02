#!/usr/bin/env Rscript
# R/05_held_out_validation.R
# Honest Held-Out Cross-Validation on five 70/30 splits (seeds 20260924..20260928).
# Split discipline: feature screening and model fitting on TRAIN only.
# Reports per split and Mean (SD) for:
# - Harrell C-index
# - Time-dependent AUC at 5 years (IPCW)
# - 5-year Calibration (Observed KM vs Mean Predicted Survival)
# - Brier Score at 5 years (IPCW)

suppressPackageStartupMessages({
  library(survival)
  library(glmnet)
  library(randomForestSRC)
  library(pROC)
})

cat("=== Step 5: Honest Held-Out Cross-Validation (5 Splits) ===\n")
prep <- readRDS("data/raw/tcga_prepped_data.rds")
mo <- readRDS("data/processed/cohort_multiomic.rds")

complete_idx <- which(complete.cases(mo[, c("age", "stage", "er", "pr", "her2")]))
mo_sub <- mo[complete_idx, ]
X_ef_sub <- prep$X_ef[complete_idx, ]
N <- nrow(mo_sub)

seeds <- 20260923 + 1:5

# Load thesis selections
thesis_files <- list.files("data/raw/thesis_splits", pattern = "split_EF_s.*rds", full.names = TRUE)
thesis_sels <- lapply(thesis_files, function(f) {
  obj <- readRDS(f)
  intersect(strsplit(obj$selected, ";")[[1]], colnames(X_ef_sub))
})

# Metric calculation function
eval_test <- function(test_time, test_event, lp, pred_surv_60, t_star = 60) {
  # 1. Harrell C-index
  c_ind <- concordance(Surv(test_time, test_event) ~ I(-lp))$concordance
  
  # 2. Left-continuous IPCW weights G(T_i-) at t_star = 60 months
  km_c <- survfit(Surv(test_time, 1 - test_event) ~ 1)
  get_G <- function(t_eval) {
    s <- summary(km_c, times = pmax(t_eval, 0), extend = TRUE)
    pmax(s$surv, 0.01)
  }
  G_star <- get_G(t_star)
  G_ti <- sapply(pmax(test_time - 1e-6, 0), get_G)
  
  cases <- (test_time <= t_star & test_event == 1)
  controls <- (test_time > t_star)
  valid <- (cases | controls)
  
  weights <- rep(0, length(test_time))
  weights[cases] <- 1 / G_ti[cases]
  weights[controls] <- 1 / G_star
  
  # 3. Time-dependent AUC at 5 years
  y_bin <- ifelse(cases, 1, 0)
  roc_obj <- suppressMessages(roc(y_bin[valid], lp[valid], weights = weights[valid], quiet = TRUE))
  auc_val <- as.numeric(auc(roc_obj))
  
  # 4. Predicted 5-year survival (bounded away from 0/1 extremes for numerical safety)
  pred_surv <- pmin(pmax(pred_surv_60, 0.001), 0.999)
  
  # 5. Graf et al. (1999) IPCW Brier Score at 5 years
  pred_ev <- 1 - pred_surv
  bs_terms <- rep(0, length(test_time))
  bs_terms[cases] <- ((1 - pred_ev[cases])^2) / G_ti[cases]
  bs_terms[controls] <- ((0 - pred_ev[controls])^2) / G_star
  brier <- mean(bs_terms)
  
  # 6. Calibration: Observed KM vs Mean Predicted
  km_obs <- survfit(Surv(test_time, test_event) ~ 1)
  obs_surv <- summary(km_obs, times = t_star)$surv
  mean_pred <- mean(pred_surv)
  calib_diff <- mean_pred - obs_surv
  
  c(
    C_Index = c_ind,
    AUC_5yr = auc_val,
    Obs_Surv_5yr = obs_surv,
    Pred_Surv_5yr = mean_pred,
    Calib_Diff_5yr = calib_diff,
    Brier_5yr = brier
  )
}

rows_list <- list()

for (s in 1:5) {
  seed <- seeds[s]
  set.seed(seed)
  te <- unlist(lapply(split(seq_len(N), mo_sub$event), function(ii) sample(ii, max(1, round(length(ii) * 0.3)))))
  tr <- setdiff(seq_len(N), te)
  
  train_df <- mo_sub[tr, ]
  test_df <- mo_sub[te, ]
  
  # --- Model 1: Clinical Cox (uncentered reference="zero" matching centered=FALSE basehaz) ---
  fit_clin <- coxph(Surv(time, event) ~ age + stage + er + pr + her2, data = train_df)
  lp_clin <- predict(fit_clin, newdata = test_df, reference = "zero", type = "lp")
  bh_clin <- basehaz(fit_clin, centered = FALSE)
  H0_60_clin <- tail(bh_clin$hazard[bh_clin$time <= 60], 1)
  if (length(H0_60_clin) == 0) H0_60_clin <- 0.05
  p_clin_60 <- exp(-H0_60_clin * exp(lp_clin))
  m_clin <- eval_test(test_df$time, test_df$event, lp_clin, pred_surv_60 = p_clin_60)
  
  # --- Model 2: Penalized Cox (Gene Groups + Clinical) ---
  mm_tr <- model.matrix(~ age + stage + er + pr + her2, data = train_df)[, -1]
  mm_te <- model.matrix(~ age + stage + er + pr + her2, data = test_df)[, -1]
  
  # Score screen top 100 features on train only
  null_tr <- coxph(Surv(time, event) ~ 1, data = train_df)
  M_tr <- residuals(null_tr, type = "martingale")
  scores <- abs(as.vector(t(scale(X_ef_sub[tr, ], center = TRUE, scale = FALSE)) %*% M_tr))
  top100 <- colnames(X_ef_sub)[order(scores, decreasing = TRUE)[1:100]]
  
  X_tr_all <- cbind(mm_tr, X_ef_sub[tr, top100])
  X_te_all <- cbind(mm_te, X_ef_sub[te, top100])
  
  cv_pen <- cv.glmnet(X_tr_all, Surv(train_df$time, train_df$event), family = "cox", cox.ties = "efron", nfolds = 5)
  lp_pen_tr <- as.vector(predict(cv_pen, newx = X_tr_all, s = "lambda.min"))
  lp_pen_te <- as.vector(predict(cv_pen, newx = X_te_all, s = "lambda.min"))
  # Stabilized Breslow baseline at 60m (centered by median train LP to guard against L1 separation overflow)
  shift_lp <- median(lp_pen_tr)
  w_tr <- exp(pmin(pmax(lp_pen_tr - shift_lp, -30), 30))
  ev_t <- sort(unique(train_df$time[train_df$event == 1 & train_df$time <= 60]))
  H0_60_pen <- sum(sapply(ev_t, function(t_ev) {
    sum(train_df$time == t_ev & train_df$event == 1) / sum(w_tr[train_df$time >= t_ev])
  }))
  p_pen_60 <- exp(-H0_60_pen * exp(pmin(pmax(lp_pen_te - shift_lp, -30), 30)))
  m_pen <- eval_test(test_df$time, test_df$event, lp_pen_te, pred_surv_60 = p_pen_60)
  
  # --- Model 3: Bridge (Clinical + Thesis Signature) ---
  th_feats <- thesis_sels[[s]]
  th_tr <- scale(rowMeans(X_ef_sub[tr, th_feats, drop = FALSE]))
  th_te <- scale(rowMeans(X_ef_sub[te, th_feats, drop = FALSE]), center = attr(th_tr, "scaled:center"), scale = attr(th_tr, "scaled:scale"))
  
  train_br <- data.frame(train_df, sig_score = as.vector(th_tr))
  test_br <- data.frame(test_df, sig_score = as.vector(th_te))
  fit_br <- coxph(Surv(time, event) ~ age + stage + er + pr + her2 + sig_score, data = train_br)
  lp_br <- predict(fit_br, newdata = test_br, reference = "zero", type = "lp")
  bh_br <- basehaz(fit_br, centered = FALSE)
  H0_60_br <- tail(bh_br$hazard[bh_br$time <= 60], 1)
  if (length(H0_60_br) == 0) H0_60_br <- 0.05
  p_br_60 <- exp(-H0_60_br * exp(lp_br))
  m_br <- eval_test(test_df$time, test_df$event, lp_br, pred_surv_60 = p_br_60)
  
  # --- Model 4: Random Survival Forest (native 60-month survival prediction) ---
  fit_rsf <- rfsrc(Surv(time, event) ~ age + stage + er + pr + her2 + sig_score, data = train_br, ntree = 100, splitrule = "logrank", seed = seed)
  pred_rsf <- predict(fit_rsf, newdata = test_br)
  lp_rsf <- pred_rsf$predicted
  idx_rsf_60 <- max(which(pred_rsf$time.interest <= 60))
  p_rsf_60 <- pred_rsf$survival[, idx_rsf_60]
  m_rsf <- eval_test(test_df$time, test_df$event, lp_rsf, pred_surv_60 = p_rsf_60)
  
  cat(sprintf("Split %d (Seed %d):\n", s, seed))
  cat(sprintf("  Clinical:   C = %.4f | AUC = %.4f | Brier = %.4f | CalibDiff = %+.4f\n",
              m_clin["C_Index"], m_clin["AUC_5yr"], m_clin["Brier_5yr"], m_clin["Calib_Diff_5yr"]))
  cat(sprintf("  Penalized:  C = %.4f | AUC = %.4f | Brier = %.4f | CalibDiff = %+.4f\n",
              m_pen["C_Index"], m_pen["AUC_5yr"], m_pen["Brier_5yr"], m_pen["Calib_Diff_5yr"]))
  cat(sprintf("  Bridge:     C = %.4f | AUC = %.4f | Brier = %.4f | CalibDiff = %+.4f\n",
              m_br["C_Index"], m_br["AUC_5yr"], m_br["Brier_5yr"], m_br["Calib_Diff_5yr"]))
  cat(sprintf("  RSF:        C = %.4f | AUC = %.4f | Brier = %.4f | CalibDiff = %+.4f\n",
              m_rsf["C_Index"], m_rsf["AUC_5yr"], m_rsf["Brier_5yr"], m_rsf["Calib_Diff_5yr"]))
  
  # Check Gate: if C-index <= 0.5, stop
  if (m_clin["C_Index"] <= 0.5) stop(sprintf("STOP GATE: Clinical C-index <= 0.5 on Split %d", s))
  
  # Store results
  for (m_name in c("Clinical_Cox", "Penalized_Cox", "Bridge_Thesis", "RSF")) {
    m_vals <- get(switch(m_name,
      Clinical_Cox = "m_clin",
      Penalized_Cox = "m_pen",
      Bridge_Thesis = "m_br",
      RSF = "m_rsf"
    ))
    rows_list[[length(rows_list) + 1]] <- data.frame(
      Model = m_name,
      Split = s,
      Seed = seed,
      C_Index = round(m_vals["C_Index"], 4),
      AUC_5yr = round(m_vals["AUC_5yr"], 4),
      Obs_Surv_5yr = round(m_vals["Obs_Surv_5yr"], 4),
      Pred_Surv_5yr = round(m_vals["Pred_Surv_5yr"], 4),
      Calib_Diff_5yr = round(m_vals["Calib_Diff_5yr"], 4),
      Brier_5yr = round(m_vals["Brier_5yr"], 4),
      stringsAsFactors = FALSE
    )
  }
}

val_df <- do.call(rbind, rows_list)

# Compute Mean and SD per Model
models <- unique(val_df$Model)
summary_rows <- list()

for (m in models) {
  sub_m <- val_df[val_df$Model == m, ]
  summary_rows[[length(summary_rows) + 1]] <- data.frame(
    Model = m,
    Split = "Mean (SD)",
    Seed = NA,
    C_Index = sprintf("%.4f (%.4f)", mean(sub_m$C_Index), sd(sub_m$C_Index)),
    AUC_5yr = sprintf("%.4f (%.4f)", mean(sub_m$AUC_5yr), sd(sub_m$AUC_5yr)),
    Obs_Surv_5yr = sprintf("%.4f (%.4f)", mean(sub_m$Obs_Surv_5yr), sd(sub_m$Obs_Surv_5yr)),
    Pred_Surv_5yr = sprintf("%.4f (%.4f)", mean(sub_m$Pred_Surv_5yr), sd(sub_m$Pred_Surv_5yr)),
    Calib_Diff_5yr = sprintf("%+.4f (%.4f)", mean(sub_m$Calib_Diff_5yr), sd(sub_m$Calib_Diff_5yr)),
    Brier_5yr = sprintf("%.4f (%.4f)", mean(sub_m$Brier_5yr), sd(sub_m$Brier_5yr)),
    stringsAsFactors = FALSE
  )
}

summary_df <- do.call(rbind, summary_rows)

cat("\n=== Summary Table: Held-Out Performance (Mean across 5 Splits) ===\n")
print(summary_df)

write.csv(val_df, "artifacts/held_out_per_split.csv", row.names = FALSE)
write.csv(summary_df, "artifacts/held_out_summary.csv", row.names = FALSE)
cat("\nSaved artifacts/held_out_per_split.csv and artifacts/held_out_summary.csv successfully.\n")
