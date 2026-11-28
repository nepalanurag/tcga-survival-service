#!/usr/bin/env Rscript
# tests/test_cohort_reproducibility.R
# Validates that the primary cohort table reproduces exactly from raw clinical files.

suppressPackageStartupMessages({
  library(survival)
})

cat("Running test: Cohort table reproducibility from raw clinical files...\n")

clin_p <- read.delim("data/raw/data_clinical_patient.txt", comment.char = "#", check.names = FALSE, stringsAsFactors = FALSE)
clin_s <- read.delim("data/raw/data_clinical_sample.txt", comment.char = "#", check.names = FALSE, stringsAsFactors = FALSE)

# 1. Primary tumor samples only
prim_s <- clin_s[clin_s$SAMPLE_TYPE == "Primary", ]
stopifnot("Primary samples count must be 1101" = nrow(prim_s) == 1101)

# 2. TCGA barcode 1-sample-per-patient deduplication (prefer vial 01A)
pat_all <- substr(prim_s$SAMPLE_ID, 1, 12)
vial <- substr(prim_s$SAMPLE_ID, 14, 16)
ord <- order(pat_all, !(vial == "01A"))
prim_s_ordered <- prim_s[ord, ]
pat_ordered <- pat_all[ord]
keep_unique <- !duplicated(pat_ordered)
prim_s_dedup <- prim_s_ordered[keep_unique, ]
stopifnot("Unique patients with primary sample must be 1101" = nrow(prim_s_dedup) == 1101)

# 3. Match with patient clinical file
m <- match(prim_s_dedup$PATIENT_ID, clin_p$PATIENT_ID)
cohort_raw <- cbind(prim_s_dedup[!is.na(m), ], clin_p[m[!is.na(m)], ])
stopifnot("Matched patients must be 1097" = nrow(cohort_raw) == 1097)

# 4. Valid survival filter (months > 0, status non-NA)
os_months <- suppressWarnings(as.numeric(cohort_raw$OS_MONTHS))
os_status <- cohort_raw$OS_STATUS
event <- ifelse(os_status == "1:DECEASED", 1L, ifelse(os_status == "0:LIVING", 0L, NA_integer_))
valid_surv <- !is.na(os_months) & os_months > 0 & !is.na(event)

n_reproduced <- sum(valid_surv)
events_reproduced <- sum(event[valid_surv] == 1)
censored_reproduced <- sum(event[valid_surv] == 0)
censoring_rate_reproduced <- round(censored_reproduced / n_reproduced * 100, 2)

cat(sprintf("Reproduced from raw: N = %d, Events = %d, Censored = %d, Censoring Rate = %.2f%%\n",
            n_reproduced, events_reproduced, censored_reproduced, censoring_rate_reproduced))

# Assert against stored summary
summary_csv <- read.csv("data/processed/cohort_summary.csv", stringsAsFactors = FALSE)
expected_n <- summary_csv$n[summary_csv$cohort == "Full_Primary_Clinical"]
expected_events <- summary_csv$events[summary_csv$cohort == "Full_Primary_Clinical"]
expected_censored <- summary_csv$censored[summary_csv$cohort == "Full_Primary_Clinical"]
expected_rate <- summary_csv$censoring_rate_pct[summary_csv$cohort == "Full_Primary_Clinical"]

stopifnot("N matches" = n_reproduced == expected_n)
stopifnot("Events match" = events_reproduced == expected_events)
stopifnot("Censored count matches" = censored_reproduced == expected_censored)
stopifnot("Censoring rate matches" = censoring_rate_reproduced == expected_rate)

cat("PASS: Cohort reproduces identically from raw cBioPortal clinical files.\n")
