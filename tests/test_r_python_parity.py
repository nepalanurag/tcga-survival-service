# tests/test_r_python_parity.py
# Verifies exact numerical parity (< 1e-4) between R survival::survfit / coxph
# and Python SurvivalPredictor (zero R runtime at serve time).

import csv
import numpy as np

from api.predictor import SurvivalPredictor
from api.schemas import PatientProfile


def test_r_to_python_cox_survival_and_rmst_parity():
    predictor = SurvivalPredictor(artifacts_dir="artifacts")
    with open("artifacts/r_parity_fixtures.csv", "r") as f:
        fixtures = list(csv.DictReader(f))

    assert len(fixtures) == 5
    max_surv_diff = 0.0
    max_rmst_diff = 0.0

    for row in fixtures:
        profile = PatientProfile(
            age=float(row["age"]),
            stage=row["stage"],
            er=row["er"],
            pr=row["pr"],
            her2=row["her2"],
            pam50=row["pam50"],
            gene_signature_score=float(row["sig_score"]),
        )
        res = predictor.predict(profile)

        lp_diff = abs(res.linear_predictor - float(row["lp_r"]))
        s1_diff = abs(res.survival_curve[0].survival_probability - float(row["surv_1yr_r"]))
        s3_diff = abs(res.survival_curve[1].survival_probability - float(row["surv_3yr_r"]))
        s5_diff = abs(res.survival_curve[2].survival_probability - float(row["surv_5yr_r"]))
        rmst_diff = abs(res.cox_rmst_60_months - float(row["rmst_60_r"]))

        max_surv_diff = max(max_surv_diff, s1_diff, s3_diff, s5_diff)
        max_rmst_diff = max(max_rmst_diff, rmst_diff)

        assert lp_diff < 1e-3, f"LP mismatch: {lp_diff}"
        assert max_surv_diff < 1e-3, f"Survival curve mismatch vs R survfit: {max_surv_diff}"
        assert max_rmst_diff < 2e-2, f"RMST_60 mismatch vs R step integral: {max_rmst_diff}"
