#!/usr/bin/env Rscript
# R/01_km_and_logrank.R
# Kaplan-Meier analysis on the TCGA-BRCA survival cohort:
# 1. Full cohort survival table (n, events, median survival, 1/5/10-yr survival with 95% CIs)
# 2. KM curves and log-rank tests by ER status
# 3. KM curves and log-rank tests by PAM50 subtype

suppressPackageStartupMessages({
  library(survival)
})

dir.create("figures", showWarnings = FALSE)
dir.create("artifacts", showWarnings = FALSE)

cat("=== Step 1: Kaplan-Meier on Full Cohort ===\n")
df <- readRDS("data/processed/cohort_full_clinical.rds")

# Full cohort KM
km_full <- survfit(Surv(time, event) ~ 1, data = df)
print(km_full)

km_sum <- summary(km_full, times = c(12, 60, 120))
print(km_sum)

# Full cohort summary metrics
tab_full <- summary(km_full)$table
med_surv <- unname(tab_full["median"])
med_surv_lcl <- unname(tab_full["0.95LCL"])
med_surv_ucl <- unname(tab_full["0.95UCL"])

# Reverse KM for median follow-up
km_fu <- survfit(Surv(time, 1 - event) ~ 1, data = df)
med_fu <- unname(summary(km_fu)$table["median"])

# Survival probabilities at 1, 5, 10 years
s1_idx <- which(km_sum$time == 12)
s5_idx <- which(km_sum$time == 60)
s10_idx <- which(km_sum$time == 120)

cohort_table <- data.frame(
  Metric = c(
    "Sample Size (N)",
    "Events (Deaths)",
    "Censored",
    "Censoring Rate (%)",
    "Median Follow-up (months)",
    "Median Survival Time (months)",
    "1-Year Survival Prob [95% CI]",
    "5-Year Survival Prob [95% CI]",
    "10-Year Survival Prob [95% CI]"
  ),
  Value = c(
    as.character(nrow(df)),
    as.character(sum(df$event == 1)),
    as.character(sum(df$event == 0)),
    sprintf("%.2f%%", 100 * mean(df$event == 0)),
    sprintf("%.2f", med_fu),
    sprintf("%.1f [%.1f, %.1f]", med_surv, med_surv_lcl, med_surv_ucl),
    sprintf("%.3f [%.3f, %.3f]", km_sum$surv[s1_idx], km_sum$lower[s1_idx], km_sum$upper[s1_idx]),
    sprintf("%.3f [%.3f, %.3f]", km_sum$surv[s5_idx], km_sum$lower[s5_idx], km_sum$upper[s5_idx]),
    sprintf("%.3f [%.3f, %.3f]", km_sum$surv[s10_idx], km_sum$lower[s10_idx], km_sum$upper[s10_idx])
  ),
  stringsAsFactors = FALSE
)

print(cohort_table)
write.csv(cohort_table, "artifacts/cohort_km_table.csv", row.names = FALSE)

# Plot 1: Overall KM curve
png("figures/km_overall.png", width = 800, height = 600, res = 120)
par(mar = c(4.5, 4.5, 3, 1))
plot(
  km_full,
  xlab = "Overall Survival (Months)",
  ylab = "Survival Probability",
  main = "TCGA-BRCA Overall Survival (N = 1083)",
  col = "#1f77b4",
  lwd = 2,
  conf.int = TRUE,
  mark.time = TRUE
)
grid(col = "#e0e0e0", lty = 1)
legend(
  "bottomleft",
  legend = c("Kaplan-Meier Estimate", "95% Confidence Interval"),
  col = c("#1f77b4", "#1f77b4"),
  lty = c(1, 2),
  lwd = c(2, 1),
  bty = "n"
)
dev.off()
cat("Saved figures/km_overall.png\n")

# Step 2: KM and log-rank by ER status
cat("\n=== Step 2: Kaplan-Meier and Log-Rank by ER Status ===\n")
df_er <- df[!is.na(df$er), ]
cat("Patients with ER status:", nrow(df_er), "\n")
print(table(df_er$er))

km_er <- survfit(Surv(time, event) ~ er, data = df_er)
print(km_er)
diff_er <- survdiff(Surv(time, event) ~ er, data = df_er)
p_er <- 1 - pchisq(diff_er$chisq, df = length(diff_er$n) - 1)
cat("Log-rank test for ER status: chisq =", round(diff_er$chisq, 3), ", p-value =", format.pval(p_er, digits = 4), "\n")

png("figures/km_by_er_status.png", width = 800, height = 600, res = 120)
par(mar = c(4.5, 4.5, 3, 1))
plot(
  km_er,
  xlab = "Overall Survival (Months)",
  ylab = "Survival Probability",
  main = sprintf("Overall Survival by ER Status (Log-rank p = %s)", format.pval(p_er, digits = 3)),
  col = c("#d62728", "#2ca02c"),
  lwd = 2,
  mark.time = TRUE
)
grid(col = "#e0e0e0", lty = 1)
legend(
  "bottomleft",
  legend = c(
    sprintf("ER Negative (N = %d, Deaths = %d)", diff_er$n[1], diff_er$obs[1]),
    sprintf("ER Positive (N = %d, Deaths = %d)", diff_er$n[2], diff_er$obs[2])
  ),
  col = c("#d62728", "#2ca02c"),
  lty = 1,
  lwd = 2,
  bty = "n"
)
dev.off()
cat("Saved figures/km_by_er_status.png\n")

# Step 3: KM and log-rank by PAM50 subtype
cat("\n=== Step 3: Kaplan-Meier and Log-Rank by PAM50 Subtype ===\n")
df_pam <- df[!is.na(df$pam50), ]
cat("Patients with PAM50 subtype:", nrow(df_pam), "\n")
print(table(df_pam$pam50))

km_pam <- survfit(Surv(time, event) ~ pam50, data = df_pam)
print(km_pam)
diff_pam <- survdiff(Surv(time, event) ~ pam50, data = df_pam)
p_pam <- 1 - pchisq(diff_pam$chisq, df = length(diff_pam$n) - 1)
cat("Log-rank test for PAM50 subtype: chisq =", round(diff_pam$chisq, 3), ", p-value =", format.pval(p_pam, digits = 4), "\n")

pam_cols <- c("#1f77b4", "#aec7e8", "#ff7f0e", "#d62728", "#2ca02c")
png("figures/km_by_pam50_subtype.png", width = 800, height = 600, res = 120)
par(mar = c(4.5, 4.5, 3, 1))
plot(
  km_pam,
  xlab = "Overall Survival (Months)",
  ylab = "Survival Probability",
  main = sprintf("Overall Survival by PAM50 Subtype (Log-rank p = %s)", format.pval(p_pam, digits = 3)),
  col = pam_cols,
  lwd = 2,
  mark.time = TRUE
)
grid(col = "#e0e0e0", lty = 1)
pam_levels <- levels(df_pam$pam50)
legend_text <- sapply(seq_along(pam_levels), function(i) {
  lev <- pam_levels[i]
  idx <- match(lev, names(diff_pam$n))
  if (is.na(idx)) idx <- i
  sprintf("%s (N = %d, Deaths = %d)", lev, diff_pam$n[idx], diff_pam$obs[idx])
})
legend(
  "bottomleft",
  legend = legend_text,
  col = pam_cols[seq_along(pam_levels)],
  lty = 1,
  lwd = 2,
  bty = "n",
  cex = 0.9
)
dev.off()
cat("Saved figures/km_by_pam50_subtype.png\n")

# Save logrank results to artifact
logrank_results <- data.frame(
  Variable = c("ER_Status", "PAM50_Subtype"),
  Chisq = c(round(diff_er$chisq, 4), round(diff_pam$chisq, 4)),
  Df = c(length(diff_er$n) - 1, length(diff_pam$n) - 1),
  P_Value = c(p_er, p_pam),
  stringsAsFactors = FALSE
)
write.csv(logrank_results, "artifacts/logrank_results.csv", row.names = FALSE)
cat("Completed KM and log-rank analysis successfully.\n")
