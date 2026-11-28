#!/usr/bin/env Rscript
# R/03_penalized_cox_gene_groups.R
# Penalized Cox Regression (glmnet family = "cox") on multi-omic gene groups + clinical covariates.
# Tunes lambda by cross-validation, reports selected consensus groups and CV deviance.

suppressPackageStartupMessages({
  library(survival)
  library(glmnet)
})

cat("=== Step 3: Penalized Cox on Gene Groups + Clinical Covariates ===\n")
prep <- readRDS("data/raw/tcga_prepped_data.rds")
cg <- readRDS("data/raw/tcga_consensus_groups.rds")
mo <- readRDS("data/processed/cohort_multiomic.rds")

# Complete cases
complete_idx <- which(complete.cases(mo[, c("age", "stage", "er", "pr", "her2")]))
mo_sub <- mo[complete_idx, ]
X_ef_sub <- prep$X_ef[complete_idx, ]
cat("Multi-omic complete cases: N =", nrow(mo_sub), ", Events =", sum(mo_sub$event), "\n")

# Clinical design matrix
mm_clin <- model.matrix(~ age + stage + er + pr + her2, data = mo_sub)[, -1]

# Fast score screening of top 100 genomic features
null_fit <- coxph(Surv(time, event) ~ 1, data = mo_sub)
M_res <- residuals(null_fit, type = "martingale")
scores <- abs(as.vector(t(scale(X_ef_sub, center = TRUE, scale = FALSE)) %*% M_res))
top100_feats <- colnames(X_ef_sub)[order(scores, decreasing = TRUE)[1:100]]

# Combine clinical + genomic
X_all <- cbind(mm_clin, X_ef_sub[, top100_feats])
y_surv <- Surv(mo_sub$time, mo_sub$event)

# 10-fold cross-validation
set.seed(20260924)
cv_pen <- cv.glmnet(X_all, y_surv, family = "cox", cox.ties = "efron", nfolds = 10)

cat(sprintf("Optimal lambda.min: %.6f (CV deviance: %.4f)\n", cv_pen$lambda.min, min(cv_pen$cvm)))
cat(sprintf("Optimal lambda.1se: %.6f (CV deviance: %.4f)\n", cv_pen$lambda.1se, cv_pen$cvm[cv_pen$lambda == cv_pen$lambda.1se]))

# Extract selected features at lambda.min
cf_min <- coef(cv_pen, s = "lambda.min")
sel_idx <- which(as.vector(cf_min) != 0)
sel_feats <- rownames(cf_min)[sel_idx]
sel_coefs <- as.vector(cf_min)[sel_idx]

# Map genomic features to consensus groups
sel_table <- data.frame(
  Feature = sel_feats,
  Coefficient = round(sel_coefs, 6),
  HazardRatio = round(exp(sel_coefs), 4),
  Type = ifelse(sel_feats %in% colnames(mm_clin), "Clinical", "Genomic"),
  ConsensusGroup = sapply(sel_feats, function(f) {
    if (f %in% names(cg$grp_ef_cons)) as.character(cg$grp_ef_cons[f]) else "Clinical"
  }),
  stringsAsFactors = FALSE
)
rownames(sel_table) <- NULL

cat("\nSelected Features and Consensus Groups (lambda.min):\n")
print(sel_table)
write.csv(sel_table, "artifacts/penalized_cox_selected_features.csv", row.names = FALSE)

# Selected unique consensus groups
genomic_grps <- sel_table$ConsensusGroup[sel_table$Type == "Genomic"]
unique_grps <- unique(genomic_grps)
cat(sprintf("\nNumber of selected genomic features: %d across %d consensus groups\n",
            sum(sel_table$Type == "Genomic"), length(unique_grps)))
cat("Selected consensus groups:", paste(sort(as.integer(unique_grps)), collapse = ", "), "\n")

# Save model artifact
saveRDS(list(cv_model = cv_pen, selected_table = sel_table, screened_features = top100_feats), "artifacts/penalized_cox_model.rds")
cat("Completed Penalized Cox modeling successfully.\n")
