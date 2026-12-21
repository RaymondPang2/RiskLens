"""Column layout of the raw LendingClub accepted-loans file and its raw table.

``COLUMN_SPEC`` lists all 151 source columns in file order with the storage
kind used in ``raw.loans``. Kinds were derived from a full profile of the
source file (reports/profiling/raw_profile.json) and then reviewed:

* ``bigint`` / ``integer`` - whole numbers (source text such as ``"3.0"`` is
  converted; values with a fractional part are rejected)
* ``numeric`` - stored as PostgreSQL ``NUMERIC`` from the source text, so
  decimals are preserved exactly; money amounts are always ``numeric``
* ``month_date`` - ``"Mon-YYYY"`` stored as a ``DATE`` on the 1st of the month
* ``text`` - stored verbatim

The DDL in ``sql/schema/01_raw_loans.sql`` must match this mapping; a test
enforces that.
"""

from __future__ import annotations

LOANS_TABLE = "loans"
INT4_MAX = 2_147_483_647

#: PostgreSQL type for each storage kind.
PG_TYPES = {
    "bigint": "BIGINT",
    "integer": "INTEGER",
    "numeric": "NUMERIC",
    "month_date": "DATE",
    "text": "TEXT",
}
COLUMN_SPEC: dict[str, str] = {
    "id": "bigint",
    "member_id": "bigint",
    "loan_amnt": "numeric",
    "funded_amnt": "numeric",
    "funded_amnt_inv": "numeric",
    "term": "text",
    "int_rate": "numeric",
    "installment": "numeric",
    "grade": "text",
    "sub_grade": "text",
    "emp_title": "text",
    "emp_length": "text",
    "home_ownership": "text",
    "annual_inc": "numeric",
    "verification_status": "text",
    "issue_d": "month_date",
    "loan_status": "text",
    "pymnt_plan": "text",
    "url": "text",
    "desc": "text",
    "purpose": "text",
    "title": "text",
    "zip_code": "text",
    "addr_state": "text",
    "dti": "numeric",
    "delinq_2yrs": "integer",
    "earliest_cr_line": "month_date",
    "fico_range_low": "integer",
    "fico_range_high": "integer",
    "inq_last_6mths": "integer",
    "mths_since_last_delinq": "integer",
    "mths_since_last_record": "integer",
    "open_acc": "integer",
    "pub_rec": "integer",
    "revol_bal": "numeric",
    "revol_util": "numeric",
    "total_acc": "integer",
    "initial_list_status": "text",
    "out_prncp": "numeric",
    "out_prncp_inv": "numeric",
    "total_pymnt": "numeric",
    "total_pymnt_inv": "numeric",
    "total_rec_prncp": "numeric",
    "total_rec_int": "numeric",
    "total_rec_late_fee": "numeric",
    "recoveries": "numeric",
    "collection_recovery_fee": "numeric",
    "last_pymnt_d": "month_date",
    "last_pymnt_amnt": "numeric",
    "next_pymnt_d": "month_date",
    "last_credit_pull_d": "month_date",
    "last_fico_range_high": "integer",
    "last_fico_range_low": "integer",
    "collections_12_mths_ex_med": "integer",
    "mths_since_last_major_derog": "integer",
    "policy_code": "integer",
    "application_type": "text",
    "annual_inc_joint": "numeric",
    "dti_joint": "numeric",
    "verification_status_joint": "text",
    "acc_now_delinq": "integer",
    "tot_coll_amt": "numeric",
    "tot_cur_bal": "numeric",
    "open_acc_6m": "integer",
    "open_act_il": "integer",
    "open_il_12m": "integer",
    "open_il_24m": "integer",
    "mths_since_rcnt_il": "integer",
    "total_bal_il": "numeric",
    "il_util": "integer",
    "open_rv_12m": "integer",
    "open_rv_24m": "integer",
    "max_bal_bc": "numeric",
    "all_util": "integer",
    "total_rev_hi_lim": "numeric",
    "inq_fi": "integer",
    "total_cu_tl": "integer",
    "inq_last_12m": "integer",
    "acc_open_past_24mths": "integer",
    "avg_cur_bal": "numeric",
    "bc_open_to_buy": "numeric",
    "bc_util": "numeric",
    "chargeoff_within_12_mths": "integer",
    "delinq_amnt": "numeric",
    "mo_sin_old_il_acct": "integer",
    "mo_sin_old_rev_tl_op": "integer",
    "mo_sin_rcnt_rev_tl_op": "integer",
    "mo_sin_rcnt_tl": "integer",
    "mort_acc": "integer",
    "mths_since_recent_bc": "integer",
    "mths_since_recent_bc_dlq": "integer",
    "mths_since_recent_inq": "integer",
    "mths_since_recent_revol_delinq": "integer",
    "num_accts_ever_120_pd": "integer",
    "num_actv_bc_tl": "integer",
    "num_actv_rev_tl": "integer",
    "num_bc_sats": "integer",
    "num_bc_tl": "integer",
    "num_il_tl": "integer",
    "num_op_rev_tl": "integer",
    "num_rev_accts": "integer",
    "num_rev_tl_bal_gt_0": "integer",
    "num_sats": "integer",
    "num_tl_120dpd_2m": "integer",
    "num_tl_30dpd": "integer",
    "num_tl_90g_dpd_24m": "integer",
    "num_tl_op_past_12m": "integer",
    "pct_tl_nvr_dlq": "numeric",
    "percent_bc_gt_75": "numeric",
    "pub_rec_bankruptcies": "integer",
    "tax_liens": "integer",
    "tot_hi_cred_lim": "numeric",
    "total_bal_ex_mort": "numeric",
    "total_bc_limit": "numeric",
    "total_il_high_credit_limit": "numeric",
    "revol_bal_joint": "numeric",
    "sec_app_fico_range_low": "integer",
    "sec_app_fico_range_high": "integer",
    "sec_app_earliest_cr_line": "month_date",
    "sec_app_inq_last_6mths": "integer",
    "sec_app_mort_acc": "integer",
    "sec_app_open_acc": "integer",
    "sec_app_revol_util": "numeric",
    "sec_app_open_act_il": "integer",
    "sec_app_num_rev_accts": "integer",
    "sec_app_chargeoff_within_12_mths": "integer",
    "sec_app_collections_12_mths_ex_med": "integer",
    "sec_app_mths_since_last_major_derog": "integer",
    "hardship_flag": "text",
    "hardship_type": "text",
    "hardship_reason": "text",
    "hardship_status": "text",
    "deferral_term": "integer",
    "hardship_amount": "numeric",
    "hardship_start_date": "month_date",
    "hardship_end_date": "month_date",
    "payment_plan_start_date": "month_date",
    "hardship_length": "integer",
    "hardship_dpd": "integer",
    "hardship_loan_status": "text",
    "orig_projected_additional_accrued_interest": "numeric",
    "hardship_payoff_balance_amount": "numeric",
    "hardship_last_payment_amount": "numeric",
    "disbursement_method": "text",
    "debt_settlement_flag": "text",
    "debt_settlement_flag_date": "month_date",
    "settlement_status": "text",
    "settlement_date": "month_date",
    "settlement_amount": "numeric",
    "settlement_percentage": "numeric",
    "settlement_term": "integer",
}

#: Fields that must be present for a row to be a loan record (NOT NULL in the table).
REQUIRED_COLUMNS = [
    "id", "loan_amnt", "funded_amnt", "term", "int_rate", "installment",
    "grade", "sub_grade", "issue_d", "loan_status",
]

#: Columns added by the pipeline (not in the source file).
METADATA_COLUMNS = ["source_row_number", "ingestion_run_id", "loaded_at"]


# ---------------------------------------------------------------------------
# Column groups and leakage assessment (used by the data dictionary)
# ---------------------------------------------------------------------------

_GROUPS: dict[str, list[str]] = {
    "identifier": ["id", "member_id", "url"],
    "loan": [
        "loan_amnt", "funded_amnt", "funded_amnt_inv", "term", "int_rate", "installment",
        "grade", "sub_grade", "issue_d", "purpose", "title", "desc",
        "initial_list_status", "application_type", "policy_code", "disbursement_method",
    ],
    "borrower": [
        "emp_title", "emp_length", "home_ownership", "annual_inc", "verification_status",
        "zip_code", "addr_state", "dti", "annual_inc_joint", "dti_joint",
        "verification_status_joint",
    ],
    "outcome": ["loan_status"],
    "payment_performance": [
        "pymnt_plan", "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv",
        "total_rec_prncp", "total_rec_int", "total_rec_late_fee", "recoveries",
        "collection_recovery_fee", "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d",
        "last_credit_pull_d", "last_fico_range_high", "last_fico_range_low",
    ],
    "hardship": [
        "hardship_flag", "hardship_type", "hardship_reason", "hardship_status",
        "deferral_term", "hardship_amount", "hardship_start_date", "hardship_end_date",
        "payment_plan_start_date", "hardship_length", "hardship_dpd",
        "hardship_loan_status", "orig_projected_additional_accrued_interest",
        "hardship_payoff_balance_amount", "hardship_last_payment_amount",
    ],
    "settlement": [
        "debt_settlement_flag", "debt_settlement_flag_date", "settlement_status",
        "settlement_date", "settlement_amount", "settlement_percentage", "settlement_term",
    ],
}
_GROUPS["secondary_applicant"] = [c for c in COLUMN_SPEC if c.startswith("sec_app_")] + [
    "revol_bal_joint"
]
_assigned = {c for cols in _GROUPS.values() for c in cols}
#: Everything else is a credit-bureau attribute reported at application.
_GROUPS["credit_history"] = [c for c in COLUMN_SPEC if c not in _assigned]

COLUMN_GROUP: dict[str, str] = {c: g for g, cols in _GROUPS.items() for c in cols}

#: Leakage risk for modelling default at origination (Phase 3 onward).
#:   target - the outcome itself
#:   high   - only known after the loan is issued; must be excluded from features
#:   review - usable only with care (see LEAKAGE_NOTES)
#:   none   - available at origination
LEAKAGE_NOTES: dict[str, tuple[str, str]] = {
    "loan_status": ("target", "Outcome; the modelling target is derived from it."),
    "issue_d": ("review", ("Origination month. Use for time-based splits, not as a raw "
                "feature: recent vintages are mostly still 'Current'.")),
    "funded_amnt_inv": ("review", ("Investor-funded amount, settled during listing; "
                        "known at issuance but not at application.")),
    "grade": ("review", ("LendingClub's own risk grade at origination. Not leakage, but "
              "it encodes LendingClub's model; compare models with and without it.")),
    "sub_grade": ("review", "As for grade."),
    "int_rate": ("review", "Priced from sub_grade; as for grade."),
    "installment": ("review", "Derived from amount, rate and term; as for grade."),
    "initial_list_status": ("review", "Whole/fractional listing; set by LendingClub."),
    "policy_code": ("none", "Constant (1) in this file; no information."),
    "id": ("none", "Identifier; not a feature."),
    "member_id": ("none", "Identifier; empty in this release."),
    "url": ("none", "Derived from id; not a feature."),
    "desc": ("review", "Free text written by the borrower; present for ~5.6% of loans."),
    "title": ("review", "Free-text loan title; high cardinality."),
    "emp_title": ("review", "Free-text job title; high cardinality."),
    "zip_code": ("review", "First three digits only; potential fair-lending proxy."),
    "addr_state": ("review", "Geography; potential fair-lending proxy."),
}
for _c in (_GROUPS["payment_performance"] + _GROUPS["hardship"] + _GROUPS["settlement"]):
    LEAKAGE_NOTES.setdefault(
        _c, ("high", ("Recorded after origination (payments, hardship, settlement or a "
                     "later credit pull); reveals the outcome."))
    )


def leakage_risk(column: str) -> tuple[str, str]:
    """Return ``(risk, note)`` for a column; defaults to ``("none", "")``."""
    return LEAKAGE_NOTES.get(column, ("none", ""))
