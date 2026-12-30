"""Plain-language names and number formats for model inputs and loan categories."""

from __future__ import annotations

import math

from risklens.dashboard.labels import FEATURE_LABELS as DASHBOARD_LABELS

FEATURE_LABELS: dict[str, str] = {
    **DASHBOARD_LABELS,
    "installment": "Monthly payment", "dti": "Debt-to-income ratio",
    "delinq_2yrs": "Delinquencies, last 2 years", "inq_last_6mths": "Credit inquiries, last 6 months",
    "open_acc": "Open accounts", "pub_rec": "Public records", "revol_util": "Revolving utilization",
    "total_acc": "Total accounts", "collections_12_mths_ex_med": "Collections, last 12 months",
    "acc_now_delinq": "Accounts now delinquent", "bc_util": "Bank card utilization",
    "chargeoff_within_12_mths": "Charge-offs, last 12 months",
    "mo_sin_old_il_acct": "Age of oldest installment account",
    "mo_sin_rcnt_rev_tl_op": "Months since newest revolving account",
    "mo_sin_rcnt_tl": "Months since newest account", "mort_acc": "Mortgage accounts",
    "mths_since_recent_inq": "Months since latest inquiry",
    "num_accts_ever_120_pd": "Accounts ever 120+ days late",
    "num_actv_bc_tl": "Active bank cards", "num_actv_rev_tl": "Active revolving accounts",
    "num_bc_sats": "Bank cards in good standing", "num_bc_tl": "Bank cards, total",
    "num_il_tl": "Installment accounts", "num_op_rev_tl": "Open revolving accounts",
    "num_rev_accts": "Revolving accounts, total",
    "num_rev_tl_bal_gt_0": "Revolving accounts with a balance",
    "num_sats": "Accounts in good standing", "num_tl_120dpd_2m": "Accounts now 120+ days late",
    "num_tl_30dpd": "Accounts now 30 days late",
    "num_tl_90g_dpd_24m": "Accounts 90+ days late, last 24 months",
    "num_tl_op_past_12m": "Accounts opened, last 12 months",
    "pct_tl_nvr_dlq": "Accounts never delinquent", "percent_bc_gt_75": "Bank cards above 75% of limit",
    "pub_rec_bankruptcies": "Bankruptcies", "tax_liens": "Tax liens",
    "installment_to_income": "Payment-to-income ratio",
    "credit_history_months": "Credit history length",
    "revol_bal_to_income": "Revolving balance to income",
    "open_to_total_acc_ratio": "Open share of accounts", "revol_bal": "Revolving balance",
    "tot_coll_amt": "Collection amounts owed", "tot_cur_bal": "Total balance, all accounts",
    "total_rev_hi_lim": "Total revolving limit", "avg_cur_bal": "Average account balance",
    "bc_open_to_buy": "Unused bank card limit", "delinq_amnt": "Past-due amount",
    "tot_hi_cred_lim": "Total credit limit", "total_bal_ex_mort": "Total balance excluding mortgage",
    "total_bc_limit": "Total bank card limit",
    "total_il_high_credit_limit": "Total installment credit limit",
    "high_revol_util_flag": "Utilization 75% or more", "has_recent_inquiry": "Any recent inquiry",
    "many_recent_inquiries_flag": "3+ recent inquiries",
    "ever_delinquent_flag": "Any past delinquency",
    "recent_delinq_flag": "Delinquency in last 12 months",
    "delinq_2yrs_flag": "Delinquency in last 2 years", "public_record_flag": "Any public record",
    "bankruptcy_flag": "Any bankruptcy", "major_derog_flag": "Any 90+ day delinquency on file",
    "verification_status": "Income verification", "purpose": "Loan purpose",
    "initial_list_status": "Initial listing type", "dti_band": "Debt-to-income band",
}

FRACTIONS = {"int_rate", "dti", "revol_util", "bc_util", "pct_tl_nvr_dlq", "percent_bc_gt_75",
             "loan_to_income", "installment_to_income", "dti_incl_loan", "revol_bal_to_income",
             "open_to_total_acc_ratio"}
DOLLARS = {"loan_amnt", "installment", "annual_inc", "revol_bal", "tot_coll_amt", "tot_cur_bal",
           "total_rev_hi_lim", "avg_cur_bal", "bc_open_to_buy", "delinq_amnt", "tot_hi_cred_lim",
           "total_bal_ex_mort", "total_bc_limit", "total_il_high_credit_limit"}
FLAGS = {f for f in FEATURE_LABELS if f.endswith("_flag")} | {"has_recent_inquiry"}

PURPOSE_LABELS = {
    "debt_consolidation": "Debt consolidation", "credit_card": "Credit card refinancing",
    "home_improvement": "Home improvement", "major_purchase": "Major purchase",
    "small_business": "Small business", "medical": "Medical", "car": "Car", "moving": "Moving",
    "vacation": "Vacation", "house": "Home purchase", "renewable_energy": "Renewable energy",
    "wedding": "Wedding", "educational": "Educational", "other": "Other",
}
CATEGORY_LABELS = {
    **PURPOSE_LABELS, "MORTGAGE": "Mortgage", "RENT": "Rent", "OWN": "Own outright",
    "not_verified": "Not verified", "source_verified": "Source verified", "verified": "Verified",
    "Not Verified": "Not verified", "Source Verified": "Source verified", "Verified": "Verified",
    "w": "Whole loan", "f": "Fractional", "dti_lt_10": "Under 10%", "dti_10_20": "10-20%",
    "dti_20_30": "20-30%", "dti_30_plus": "30% or more", "missing": "Not provided",
}


def feature_label(name: str) -> str:
    return FEATURE_LABELS.get(name, name)


def category_label(value: str) -> str:
    return CATEGORY_LABELS.get(value, str(value))


def sub_grade_name(number: float) -> str:
    """LendingClub sub-grade behind its ordinal: 1 -> A1, 35 -> G5."""
    i = round(number) - 1
    return f"{'ABCDEFG'[i // 5]}{i % 5 + 1}"


def format_value(feature: str, value) -> str:
    """A model input (after feature engineering, so ratios are fractions) as text."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "not provided"
    if isinstance(value, str):
        return category_label(value)
    value = float(value)
    if math.isnan(value):
        return "not provided"
    if feature == "sub_grade_num":
        return sub_grade_name(value)
    if feature in FLAGS:
        return "yes" if value else "no"
    if feature == "int_rate":
        return f"{value:.2%}"
    if feature in FRACTIONS:
        return f"{value:.1%}"
    if feature in DOLLARS:
        return f"${value:,.0f}"
    if feature == "credit_history_months":
        return f"{value / 12:.1f} years"
    if feature in ("term_months",) or feature.startswith(("mo_sin", "mths_since")):
        return f"{value:,.0f} months"
    if feature == "emp_length_years":
        return "10+ years" if value >= 10 else "under 1 year" if value < 1 else f"{value:.0f} years"
    return f"{value:,.0f}" if value == round(value) else f"{value:,.1f}"
