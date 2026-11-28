#!/usr/bin/env Rscript
# R/00_prep_survival_cohort.R
# Prepares the TCGA-BRCA survival cohort from raw cBioPortal clinical files.
# Binding data rules:
# - Source: data_clinical_patient.txt and data_clinical_sample.txt
# - Primary tumor samples only
# - Deduplicated to 1 primary sample per patient
# - Survival fields: OS_MONTHS and OS_STATUS

suppressPackageStartupMessages({
  library(survival)
})

cat("=== Step 0: Loading raw clinical data ===\n")
clin_p <- read.delim("data/raw/data_clinical_patient.txt", comment.char = "#", check.names = FALSE, stringsAsFactors = FALSE)
clin_s <- read.delim("data/raw/data_clinical_sample.txt", comment.char = "#", check.names = FALSE, stringsAsFactors = FALSE)

# Filter samples to primary tumor
prim_s <- clin_s[clin_s$SAMPLE_TYPE == "Primary", ]
cat("Total clinical sample rows:", nrow(clin_s), "\n")
cat("Primary tumor sample rows:", nrow(prim_s), "\n")

# Order samples to ensure reproducible 1-sample-per-patient deduplication
# TCGA barcode: prefer vial 01A
pat_all <- substr(prim_s$SAMPLE_ID, 1, 12)
vial <- substr(prim_s$SAMPLE_ID, 14, 16)
ord <- order(pat_all, !(vial == "01A"))
prim_s_ordered <- prim_s[ord, ]
pat_ordered <- pat_all[ord]
keep_unique <- !duplicated(pat_ordered)
prim_s_dedup <- prim_s_ordered[keep_unique, ]
cat("Unique primary tumor patients in sample file:", nrow(prim_s_dedup), "\n")

# Merge with patient clinical file
m <- match(prim_s_dedup$PATIENT_ID, clin_p$PATIENT_ID)
valid_patient_match <- !is.na(m)
cohort_raw <- cbind(prim_s_dedup[valid_patient_match, ], clin_p[m[valid_patient_match], ])
cat("Patients matched with patient file:", nrow(cohort_raw), "\n")

# Parse survival outcomes
os_months <- suppressWarnings(as.numeric(cohort_raw$OS_MONTHS))
os_status_raw <- cohort_raw$OS_STATUS

# Event coding: 1 = deceased, 0 = living / censored
event <- ifelse(os_status_raw == "1:DECEASED", 1L, ifelse(os_status_raw == "0:LIVING", 0L, NA_integer_))

# Filter to valid survival time (> 0) and non-missing status
valid_surv <- !is.na(os_months) & os_months > 0 & !is.na(event)
cat("Excluded for OS_MONTHS <= 0 or missing:", sum(!valid_surv), "\n")

cohort_clean <- cohort_raw[valid_surv, ]
cohort_clean$os_months <- os_months[valid_surv]
cohort_clean$event <- event[valid_surv]

# Clean clinical covariates
# 1. Age
age <- suppressWarnings(as.numeric(cohort_clean$AGE))
age_clean <- age
age_clean[is.na(age_clean)] <- median(age_clean, na.rm = TRUE)

# 2. Stage
st <- cohort_clean$AJCC_PATHOLOGIC_TUMOR_STAGE
stage <- rep(NA_character_, nrow(cohort_clean))
stage[grepl("^Stage I[AB]?$", st)] <- "Stage I"
stage[grepl("^Stage II[AB]?$", st)] <- "Stage II"
stage[grepl("^Stage III[ABC]?$", st)] <- "Stage III"
stage[grepl("^Stage IV[AB]?$", st)] <- "Stage IV"
stage_fac <- factor(stage, levels = c("Stage I", "Stage II", "Stage III", "Stage IV"))

# 3. ER status
er_raw <- cohort_clean$ER_STATUS_BY_IHC
er_clean <- ifelse(er_raw == "Positive", "Positive", ifelse(er_raw == "Negative", "Negative", NA_character_))
er_fac <- factor(er_clean, levels = c("Negative", "Positive"))

# 4. PR status
pr_raw <- cohort_clean$PR_STATUS_BY_IHC
pr_clean <- ifelse(pr_raw == "Positive", "Positive", ifelse(pr_raw == "Negative", "Negative", NA_character_))
pr_fac <- factor(pr_clean, levels = c("Negative", "Positive"))

# 5. HER2 status (IHC + FISH)
her2_ihc <- cohort_clean$IHC_HER2
her2_fish <- cohort_clean$HER2_FISH_STATUS
her2_clean <- rep(NA_character_, nrow(cohort_clean))
her2_clean[her2_ihc == "Positive" | her2_fish == "Positive"] <- "Positive"
her2_clean[her2_ihc == "Negative" & (her2_fish == "Negative" | her2_fish %in% c("[Not Available]", "[Not Evaluated]", "Indeterminate", "Equivocal"))] <- "Negative"
her2_clean[her2_fish == "Negative" & is.na(her2_clean)] <- "Negative"
her2_fac <- factor(her2_clean, levels = c("Negative", "Positive"))

# 6. PAM50 subtype where available
pam_file <- "data/raw/pam50_subtypes_cbioportal.csv"
if (file.exists(pam_file)) {
  pam_df <- read.csv(pam_file, stringsAsFactors = FALSE)
  pam_match <- match(cohort_clean$PATIENT_ID, pam_df$PATIENT_ID)
  pam50_clean <- pam_df$PAM50_SUBTYPE[pam_match]
} else {
  pam50_clean <- rep(NA_character_, nrow(cohort_clean))
}
pam50_fac <- factor(pam50_clean, levels = c("Luminal A", "Luminal B", "Basal-like", "HER2-enriched", "Normal-like"))

# Compile clinical data frame
df_clinical <- data.frame(
  PATIENT_ID = cohort_clean$PATIENT_ID,
  SAMPLE_ID = cohort_clean$SAMPLE_ID,
  time = cohort_clean$os_months,
  event = cohort_clean$event,
  age = age_clean,
  stage = stage_fac,
  er = er_fac,
  pr = pr_fac,
  her2 = her2_fac,
  pam50 = pam50_fac,
  stringsAsFactors = FALSE
)

cat("\n=== Full Primary Clinical Cohort (N = ", nrow(df_clinical), ") ===\n", sep = "")
n_full <- nrow(df_clinical)
events_full <- sum(df_clinical$event == 1)
censored_full <- sum(df_clinical$event == 0)
censoring_rate_full <- censored_full / n_full * 100
med_fu_all_full <- median(df_clinical$time)

km_fu_full <- survfit(Surv(time, 1 - event) ~ 1, data = df_clinical)
med_fu_revkm_full <- summary(km_fu_full)$table["median"]

cat("N:", n_full, "\n")
cat("Events (deaths):", events_full, "\n")
cat("Censored:", censored_full, "\n")
cat("Censoring rate:", round(censoring_rate_full, 2), "%\n")
cat("Median follow-up (simple):", round(med_fu_all_full, 2), "months\n")
cat("Median follow-up (reverse KM):", round(med_fu_revkm_full, 2), "months\n")

# Intersect with multi-omic prepped data
prep_file <- "data/raw/tcga_prepped_data.rds"
if (file.exists(prep_file)) {
  prep <- readRDS(prep_file)
  pat_737 <- names(prep$y)
  m_mo <- match(df_clinical$PATIENT_ID, pat_737)
  in_mo <- !is.na(m_mo)
  
  df_multiomic <- df_clinical[in_mo, ]
  # Re-order to exactly match prep$X_ef
  re_ord <- match(pat_737, df_multiomic$PATIENT_ID)
  df_multiomic <- df_multiomic[re_ord, ]
  
  cat("\n=== Multi-omic Cohort (N = ", nrow(df_multiomic), ") ===\n", sep = "")
  n_mo <- nrow(df_multiomic)
  events_mo <- sum(df_multiomic$event == 1)
  censored_mo <- sum(df_multiomic$event == 0)
  censoring_rate_mo <- censored_mo / n_mo * 100
  med_fu_all_mo <- median(df_multiomic$time)
  
  km_fu_mo <- survfit(Surv(time, 1 - event) ~ 1, data = df_multiomic)
  med_fu_revkm_mo <- summary(km_fu_mo)$table["median"]
  
  cat("N:", n_mo, "\n")
  cat("Events (deaths):", events_mo, "\n")
  cat("Censored:", censored_mo, "\n")
  cat("Censoring rate:", round(censoring_rate_mo, 2), "%\n")
  cat("Median follow-up (simple):", round(med_fu_all_mo, 2), "months\n")
  cat("Median follow-up (reverse KM):", round(med_fu_revkm_mo, 2), "months\n")
  
  saveRDS(df_multiomic, "data/processed/cohort_multiomic.rds")
}

saveRDS(df_clinical, "data/processed/cohort_full_clinical.rds")

# Export cohort summary CSV
cohort_summary <- data.frame(
  cohort = c("Full_Primary_Clinical", "Multiomic_Thesis_Overlap"),
  n = c(n_full, n_mo),
  events = c(events_full, events_mo),
  censored = c(censored_full, censored_mo),
  censoring_rate_pct = c(round(censoring_rate_full, 2), round(censoring_rate_mo, 2)),
  median_followup_months = c(round(med_fu_revkm_full, 2), round(med_fu_revkm_mo, 2))
)
write.csv(cohort_summary, "data/processed/cohort_summary.csv", row.names = FALSE)
cat("\nSaved processed datasets and cohort_summary.csv successfully.\n")
