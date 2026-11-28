#!/usr/bin/env Rscript
# R/04_bridge_thesis_signature.R
# Bridge to the thesis:
# Tests whether the multi-omic ER-status signature selected by the thesis model
# (EF-Adap / LF-Adap) provides independent prognostic value for overall survival
# beyond clinical covariates (age, stage, ER, PR, HER2).

suppressPackageStartupMessages({
  library(survival)
})

cat("=== Step 4: Bridge to Thesis Gene Signature ===\n")
prep <- readRDS("data/raw/tcga_prepped_data.rds")
mo <- readRDS("data/processed/cohort_multiomic.rds")

complete_idx <- which(complete.cases(mo[, c("age", "stage", "er", "pr", "her2")]))
mo_sub <- mo[complete_idx, ]
X_ef_sub <- prep$X_ef[complete_idx, ]
N <- nrow(mo_sub)

# Load thesis selections across the 5 splits
thesis_files <- list.files("data/raw/thesis_splits", pattern = "split_EF_s.*rds", full.names = TRUE)
thesis_sels <- lapply(thesis_files, function(f) {
  obj <- readRDS(f)
  intersect(strsplit(obj$selected, ";")[[1]], colnames(X_ef_sub))
})
common_thesis_feats <- Reduce(intersect, thesis_sels)
cat(sprintf("Loaded 5 thesis splits: %d core features in all splits, %d features in split 1\n",
            length(common_thesis_feats), length(thesis_sels[[1]])))

seeds <- 20260923 + 1:5
bridge_results <- data.frame(
  Split = 1:5,
  Seed = seeds,
  Clinical_CIndex = numeric(5),
  Bridge_CIndex = numeric(5),
  Delta_CIndex = numeric(5),
  SigScore_HR = numeric(5),
  SigScore_PVal = numeric(5),
  stringsAsFactors = FALSE
)

for (s in 1:5) {
  seed <- seeds[s]
  set.seed(seed)
  te <- unlist(lapply(split(seq_len(N), mo_sub$event), function(ii) sample(ii, max(1, round(length(ii) * 0.3)))))
  tr <- setdiff(seq_len(N), te)
  
  train_df <- mo_sub[tr, ]
  test_df <- mo_sub[te, ]
  
  # Standardize signature on TRAIN only
  th_feats <- thesis_sels[[s]]
  tr_sig_raw <- rowMeans(X_ef_sub[tr, th_feats, drop = FALSE])
  mean_tr <- mean(tr_sig_raw)
  sd_tr <- sd(tr_sig_raw)
  
  sig_tr <- (tr_sig_raw - mean_tr) / sd_tr
  sig_te <- (rowMeans(X_ef_sub[te, th_feats, drop = FALSE]) - mean_tr) / sd_tr
  
  # Model 1: Clinical only
  fit_clin <- coxph(Surv(time, event) ~ age + stage + er + pr + her2, data = train_df)
  lp_clin <- predict(fit_clin, newdata = test_df, type = "lp")
  c_clin <- concordance(Surv(time, event) ~ I(-lp_clin), data = test_df)$concordance
  
  # Model 2: Clinical + Thesis Signature
  train_br <- data.frame(train_df, sig_score = sig_tr)
  test_br <- data.frame(test_df, sig_score = sig_te)
  fit_br <- coxph(Surv(time, event) ~ age + stage + er + pr + her2 + sig_score, data = train_br)
  lp_br <- predict(fit_br, newdata = test_br, type = "lp")
  c_br <- concordance(Surv(time, event) ~ I(-lp_br), data = test_br)$concordance
  
  s_br <- summary(fit_br)
  hr_sig <- s_br$conf.int["sig_score", "exp(coef)"]
  p_sig <- s_br$coefficients["sig_score", "Pr(>|z|)"]
  
  bridge_results$Clinical_CIndex[s] <- round(c_clin, 4)
  bridge_results$Bridge_CIndex[s] <- round(c_br, 4)
  bridge_results$Delta_CIndex[s] <- round(c_br - c_clin, 4)
  bridge_results$SigScore_HR[s] <- round(hr_sig, 4)
  bridge_results$SigScore_PVal[s] <- p_sig
}

cat("\n--- Held-Out Cross-Validation: Thesis Signature vs Clinical Model ---\n")
print(bridge_results)

mean_clin <- mean(bridge_results$Clinical_CIndex)
sd_clin <- sd(bridge_results$Clinical_CIndex)
mean_br <- mean(bridge_results$Bridge_CIndex)
sd_br <- sd(bridge_results$Bridge_CIndex)
mean_delta <- mean(bridge_results$Delta_CIndex)
sd_delta <- sd(bridge_results$Delta_CIndex)

cat(sprintf("\nMean Held-Out Clinical C-index: %.4f (SD: %.4f)\n", mean_clin, sd_clin))
cat(sprintf("Mean Held-Out Bridge C-index:   %.4f (SD: %.4f)\n", mean_br, sd_br))
cat(sprintf("Mean Delta C-index:             %.4f (SD: %.4f)\n", mean_delta, sd_delta))

# Add Mean and SD summary row
summary_row <- data.frame(
  Split = "Mean (SD)",
  Seed = NA,
  Clinical_CIndex = sprintf("%.4f (%.4f)", mean_clin, sd_clin),
  Bridge_CIndex = sprintf("%.4f (%.4f)", mean_br, sd_br),
  Delta_CIndex = sprintf("%.4f (%.4f)", mean_delta, sd_delta),
  SigScore_HR = sprintf("%.4f (%.4f)", mean(bridge_results$SigScore_HR), sd(bridge_results$SigScore_HR)),
  SigScore_PVal = NA,
  stringsAsFactors = FALSE
)
bridge_export <- rbind(bridge_results, summary_row)
write.csv(bridge_export, "artifacts/thesis_signature_bridge.csv", row.names = FALSE)
cat("Saved artifacts/thesis_signature_bridge.csv successfully.\n")
