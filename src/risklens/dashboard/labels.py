"""Display names shared by the Power BI loader and the Streamlit application."""

from __future__ import annotations

FINAL = "final_model"

#: Comparison models in display order: Phase 7 name -> dashboard label.
MODEL_LABELS = {
    FINAL: "XGBoost, calibrated (final)",
    "logreg_baseline__full__all__none": "Logistic regression",
    "candidate_model_independent": "XGBoost without grade and rate",
    "logreg_baseline__independent__all__none": "Logistic regression without grade and rate",
    "dummy__full__all__none": "No-skill baseline",
}
FEATURE_LABELS = {
    "sub_grade_num": "LendingClub sub-grade", "acc_open_past_24mths": "Accounts opened, last 24 months",
    "annual_inc": "Annual income", "int_rate": "Interest rate", "loan_to_income": "Loan-to-income ratio",
    "dti_incl_loan": "Debt-to-income including loan", "home_ownership": "Home ownership",
    "term_months": "Loan term", "fico_score": "FICO score",
    "mo_sin_old_rev_tl_op": "Age of oldest revolving account",
    "mths_since_recent_bc": "Months since newest bank card",
    "emp_length_years": "Employment length", "loan_amnt": "Loan amount",
}
