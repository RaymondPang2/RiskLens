"""Column registry: the inclusion/exclusion decision for every source column.

Every one of the 151 columns in ``raw.loans`` gets exactly one decision.
A test enforces full coverage and checks the decisions against the
leakage flags in ``docs/data_dictionary.csv``.

Decisions
---------
``candidate``
    Known at origination. Goes to data-driven screening on the training split
    (dropped there only if mostly missing or constant).
``converted``
    Known at origination, but replaced by a standardized or derived column
    (for example ``term`` -> ``term_months``). The new name is in ``CONVERSIONS``.
``metadata``
    Kept in the processed datasets for segmentation and analysis (Phase 4),
    never a model input.
``excluded``
    Never a model input. ``reason`` says why; ``post_origination`` columns are
    not even read from the database.
"""

from __future__ import annotations

from dataclasses import dataclass

from risklens.ingestion.schema import COLUMN_SPEC

#: Recorded after the loan was issued; reveal the outcome. Never extracted.
POST_ORIGINATION_COLUMNS: tuple[str, ...] = (
    "pymnt_plan", "out_prncp", "out_prncp_inv", "total_pymnt", "total_pymnt_inv",
    "total_rec_prncp", "total_rec_int", "total_rec_late_fee", "recoveries",
    "collection_recovery_fee", "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d",
    "last_credit_pull_d", "last_fico_range_high", "last_fico_range_low",
    "hardship_flag", "hardship_type", "hardship_reason", "hardship_status", "deferral_term",
    "hardship_amount", "hardship_start_date", "hardship_end_date", "payment_plan_start_date",
    "hardship_length", "hardship_dpd", "hardship_loan_status",
    "orig_projected_additional_accrued_interest", "hardship_payoff_balance_amount",
    "hardship_last_payment_amount", "debt_settlement_flag", "debt_settlement_flag_date",
    "settlement_status", "settlement_date", "settlement_amount", "settlement_percentage",
    "settlement_term",
)

#: Other exclusions, with the reason recorded in the feature dictionary.
EXCLUDED_OTHER: dict[str, tuple[str, str]] = {
    # column: (reason category, explanation)
    "id": ("identifier", "Loan identifier; kept as the row key, not a feature."),
    "member_id": ("identifier", "Borrower identifier; empty in this release."),
    "url": ("identifier", "Listing URL derived from id."),
    "loan_status": ("target", "Outcome at the data snapshot; the target is derived from it."),
    "issue_d": ("split_key", ("Origination month; used for maturity filtering and "
                "chronological splits, and to compute credit history length. A raw date "
                "would let the model learn calendar time, which does not generalize.")),
    "funded_amnt_inv": ("not_at_application", ("Amount funded by investors, settled during "
                        "the listing period: reflects investor demand, not known when the "
                        "application is scored.")),
    "funded_amnt": ("redundant", ("Near-duplicate of loan_amnt (equality share is in the "
                    "data quality report); loan_amnt is used.")),
    "desc": ("free_text", "Borrower free text, present for ~6% of loans; NLP is out of scope."),
    "title": ("free_text", "Free-text loan title; overlaps purpose, high cardinality."),
    "emp_title": ("free_text", "Free-text job title; high cardinality, inconsistent spelling."),
    "zip_code": ("fair_lending", ("3-digit ZIP is a geographic proxy for protected "
                 "characteristics; kept out of the model.")),
    "policy_code": ("constant", "Always 1 in this file."),
}

#: Kept in processed datasets for analysis, not model inputs.
METADATA_COLUMNS: dict[str, str] = {
    "grade": "LendingClub grade A-G. Redundant with sub_grade_num (its ordinal refinement); "
             "kept for segmentation.",
    "addr_state": "Borrower state. Geographic fair-lending proxy, so not a model input; "
                  "kept for portfolio analysis.",
}

#: Raw column -> standardized/derived column that replaces it as a model input.
CONVERSIONS: dict[str, str] = {
    "term": "term_months",
    "sub_grade": "sub_grade_num",
    "emp_length": "emp_length_years",
    "fico_range_low": "fico_score",
    "fico_range_high": "fico_score",
    "earliest_cr_line": "credit_history_months",
}

#: Percentages stored as 0-100 in the source; standardized to fractions (0-1).
PERCENT_COLUMNS: tuple[str, ...] = (
    "int_rate", "dti", "revol_util", "bc_util", "pct_tl_nvr_dlq", "percent_bc_gt_75",
    "il_util", "all_util", "dti_joint", "sec_app_revol_util",
)

#: Nominal categorical candidates (one-hot encoded).
CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "home_ownership", "verification_status", "purpose", "initial_list_status",
    "application_type", "verification_status_joint", "disbursement_method",
)

#: Heavy-tailed monetary amounts: log1p-transformed before winsorizing and scaling.
LOG_COLUMNS: tuple[str, ...] = (
    "annual_inc", "revol_bal", "tot_coll_amt", "tot_cur_bal", "total_rev_hi_lim",
    "avg_cur_bal", "bc_open_to_buy", "delinq_amnt", "tot_hi_cred_lim", "total_bal_ex_mort",
    "total_bc_limit", "total_il_high_credit_limit", "total_bal_il", "max_bal_bc",
    "annual_inc_joint", "revol_bal_joint",
)


@dataclass(frozen=True)
class ColumnDecision:
    column: str
    decision: str  # candidate | converted | metadata | excluded
    category: str  # reason category
    reason: str


def column_decisions() -> dict[str, ColumnDecision]:
    """Decision for every source column, in source order."""
    out: dict[str, ColumnDecision] = {}
    for col in COLUMN_SPEC:
        if col in POST_ORIGINATION_COLUMNS:
            d = ColumnDecision(col, "excluded", "post_origination",
                               "Recorded after origination (payments, recoveries, balances, "
                               "hardship, settlement or a later credit pull); target leakage.")
        elif col in EXCLUDED_OTHER:
            cat, why = EXCLUDED_OTHER[col]
            d = ColumnDecision(col, "excluded", cat, why)
        elif col in METADATA_COLUMNS:
            d = ColumnDecision(col, "metadata", "metadata", METADATA_COLUMNS[col])
        elif col in CONVERSIONS:
            d = ColumnDecision(col, "converted", "converted",
                               f"Replaced by `{CONVERSIONS[col]}`.")
        else:
            d = ColumnDecision(col, "candidate", "origination",
                               "Known at application; subject to screening on the training split.")
        out[col] = d
    return out


def excluded_columns() -> list[str]:
    return [c for c, d in column_decisions().items() if d.decision == "excluded"]


def candidate_columns() -> list[str]:
    return [c for c, d in column_decisions().items() if d.decision == "candidate"]


def extract_columns() -> list[str]:
    """Columns read from PostgreSQL: everything except post-origination data,
    free text and empty identifiers. Leakage columns never enter Python."""
    skip = set(POST_ORIGINATION_COLUMNS) | {"member_id", "url", "desc", "title", "emp_title",
                                           "policy_code", "funded_amnt_inv"}
    return [c for c in COLUMN_SPEC if c not in skip]
