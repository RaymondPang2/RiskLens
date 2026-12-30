"""Inputs of the prediction page: fields, fictional profiles, checks, model features.

Values are kept in the *raw* LendingClub units (percent as 0-100, dates and
terms as published), so the Phase 3 code turns them into model features:
``standardize`` then ``engineer_features``, through ``OriginationFeatureBuilder``.
Nothing about features is computed here.

Three rules keep the inputs honest:

* Every value is visible. A profile fills every field with a fictional value;
  nothing is added behind the scenes except the derived fields in ``DERIVED``.
* A blank is either meaningful (``blank`` says what it means, for example "no
  delinquency on file") or is imputed by the model's own training medians,
  which the page lists (see ``scoring.imputed_inputs``).
* Loans outside the validated population are refused, not extrapolated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from risklens.preprocessing.cleaning import EMP_LENGTH_YEARS, SUB_GRADES, implied_installment
from risklens.preprocessing.pipeline import OriginationFeatureBuilder

TERM_MONTHS = 36
#: Scoring date: last month of the test window. Only used to turn the credit
#: history length into the first-credit-line date that the pipeline expects.
REFERENCE_MONTH = pd.Timestamp("2015-09-01")
IMPUTED = "not provided"
NONE_ON_FILE = "none on file"


@dataclass(frozen=True)
class Field:
    name: str
    label: str
    group: str
    unit: str = "count"  # count | usd | percent | months | years | score | choice
    low: float = 0
    high: float | None = None
    step: float = 1
    required: bool = False
    #: What a blank means. IMPUTED: unknown, the model fills in a training median.
    blank: str = IMPUTED
    options: tuple[str, ...] = ()
    help: str = ""


LOAN, BORROWER, CREDIT, USAGE, HISTORY, RECENT, DETAIL = (
    "Loan", "Borrower", "Credit profile", "Credit usage", "Delinquencies and public records",
    "Recent credit activity", "Account details")
GROUPS = (LOAN, BORROWER, CREDIT, USAGE, HISTORY, RECENT, DETAIL)

#: Purposes seen among validation and test loans ("wedding" and "educational" were retired).
PURPOSES = ("debt_consolidation", "credit_card", "home_improvement", "major_purchase",
            "small_business", "medical", "car", "moving", "vacation", "house",
            "renewable_energy", "other")

_F = Field
FIELDS: tuple[Field, ...] = (
    _F("loan_amnt", "Loan amount", LOAN, "usd", 1000, 35_000, 500, True,
       help="LendingClub offered \\$1,000 to \\$35,000 in the period the model was tested on."),
    _F("purpose", "Loan purpose", LOAN, "choice", required=True, options=PURPOSES),
    _F("sub_grade", "LendingClub sub-grade", LOAN, "choice", required=True,
       options=tuple(SUB_GRADES),
       help="LendingClub's own risk rating, A1 (safest) to G5. It is the model's strongest input."),
    _F("int_rate", "Interest rate", LOAN, "percent", 5, 27, 0.25, True,
       help="Annual rate. LendingClub set it from the sub-grade, so the two should agree."),
    _F("initial_list_status", "Initial listing type", LOAN, "choice", required=True,
       options=("w", "f"), help="Whether the loan was first offered whole or in fractions."),
    _F("annual_inc", "Annual income", BORROWER, "usd", 1000, 10_000_000, 1000, True),
    _F("dti", "Debt-to-income ratio", BORROWER, "percent", 0, 40, 0.5, True,
       help="Monthly debt payments divided by monthly income, without mortgage and this loan."),
    _F("emp_length", "Employment length", BORROWER, "choice", options=tuple(EMP_LENGTH_YEARS)),
    _F("home_ownership", "Home ownership", BORROWER, "choice", required=True,
       options=("MORTGAGE", "RENT", "OWN")),
    _F("verification_status", "Income verification", BORROWER, "choice", required=True,
       options=("Not Verified", "Source Verified", "Verified")),
    _F("fico_score", "FICO score", CREDIT, "score", 660, 850, 5, True,
       help="LendingClub approved scores of 660 and above."),
    _F("credit_history_years", "Credit history length", CREDIT, "years", 3, 70, 1, True,
       help="Years since the first credit line was opened."),
    _F("open_acc", "Open accounts", CREDIT, high=100, required=True),
    _F("total_acc", "Total accounts, ever", CREDIT, high=200, required=True),
    _F("mort_acc", "Mortgage accounts", CREDIT, high=50),
    _F("revol_util", "Revolving utilization", USAGE, "percent", 0, 150, 1, True,
       help="Balance as a share of the limit on credit cards and other revolving credit."),
    _F("revol_bal", "Revolving balance", USAGE, "usd", 0, 3_000_000, 500, True),
    _F("total_rev_hi_lim", "Total revolving limit", USAGE, "usd", 0, 10_000_000, 500),
    _F("bc_util", "Bank card utilization", USAGE, "percent", 0, 200, 1),
    _F("percent_bc_gt_75", "Bank cards above 75% of limit", USAGE, "percent", 0, 100, 5),
    _F("total_bc_limit", "Total bank card limit", USAGE, "usd", 0, 5_000_000, 500),
    _F("bc_open_to_buy", "Unused bank card limit", USAGE, "usd", 0, 5_000_000, 500),
    _F("delinq_2yrs", "Delinquencies, last 2 years", HISTORY, high=40, required=True,
       help="Times 30 or more days late in the past two years."),
    _F("mths_since_last_delinq", "Months since last delinquency", HISTORY, "months", 0, 240,
       blank=NONE_ON_FILE),
    _F("mths_since_last_major_derog", "Months since last 90+ day delinquency", HISTORY, "months",
       0, 240, blank=NONE_ON_FILE),
    _F("acc_now_delinq", "Accounts now delinquent", HISTORY, high=20, required=True),
    _F("delinq_amnt", "Past-due amount", HISTORY, "usd", 0, 200_000, 100, True),
    _F("pub_rec", "Public records", HISTORY, high=90, required=True,
       help="Derogatory public records such as judgments, liens and bankruptcies."),
    _F("mths_since_last_record", "Months since last public record", HISTORY, "months", 0, 240,
       blank=NONE_ON_FILE),
    _F("pub_rec_bankruptcies", "Bankruptcies", HISTORY, high=15),
    _F("tax_liens", "Tax liens", HISTORY, high=90),
    _F("collections_12_mths_ex_med", "Collections, last 12 months", HISTORY, high=20),
    _F("chargeoff_within_12_mths", "Charge-offs, last 12 months", HISTORY, high=20),
    _F("tot_coll_amt", "Collection amounts owed", HISTORY, "usd", 0, 1_000_000, 100),
    _F("num_accts_ever_120_pd", "Accounts ever 120+ days late", HISTORY, high=60),
    _F("num_tl_90g_dpd_24m", "Accounts 90+ days late, last 24 months", HISTORY, high=40),
    _F("num_tl_30dpd", "Accounts now 30 days late", HISTORY, high=20),
    _F("num_tl_120dpd_2m", "Accounts now 120+ days late", HISTORY, high=20),
    _F("pct_tl_nvr_dlq", "Accounts never delinquent", HISTORY, "percent", 0, 100, 1),
    _F("inq_last_6mths", "Credit inquiries, last 6 months", RECENT, high=8, required=True),
    _F("mths_since_recent_inq", "Months since latest inquiry", RECENT, "months", 0, 25,
       help="LendingClub's data only look back about two years. A blank is treated as unknown."),
    _F("acc_open_past_24mths", "Accounts opened, last 24 months", RECENT, high=60),
    _F("num_tl_op_past_12m", "Accounts opened, last 12 months", RECENT, high=40),
    _F("mo_sin_rcnt_tl", "Months since newest account", RECENT, "months", 0, 400),
    _F("mo_sin_rcnt_rev_tl_op", "Months since newest revolving account", RECENT, "months", 0, 500),
    _F("mths_since_recent_bc", "Months since newest bank card", RECENT, "months", 0, 700),
    _F("mo_sin_old_rev_tl_op", "Age of oldest revolving account", DETAIL, "months", 0, 900),
    _F("mo_sin_old_il_acct", "Age of oldest installment account", DETAIL, "months", 0, 900),
    _F("num_rev_accts", "Revolving accounts, total", DETAIL, high=150),
    _F("num_op_rev_tl", "Open revolving accounts", DETAIL, high=100),
    _F("num_actv_rev_tl", "Active revolving accounts", DETAIL, high=70),
    _F("num_rev_tl_bal_gt_0", "Revolving accounts with a balance", DETAIL, high=70),
    _F("num_bc_tl", "Bank cards, total", DETAIL, high=100),
    _F("num_bc_sats", "Bank cards in good standing", DETAIL, high=80),
    _F("num_actv_bc_tl", "Active bank cards", DETAIL, high=50),
    _F("num_il_tl", "Installment accounts", DETAIL, high=170),
    _F("num_sats", "Accounts in good standing", DETAIL, high=100),
    _F("tot_cur_bal", "Total balance, all accounts", DETAIL, "usd", 0, 10_000_000, 1000),
    _F("avg_cur_bal", "Average account balance", DETAIL, "usd", 0, 1_000_000, 500),
    _F("tot_hi_cred_lim", "Total credit limit", DETAIL, "usd", 0, 10_000_000, 1000),
    _F("total_bal_ex_mort", "Total balance excluding mortgage", DETAIL, "usd", 0, 5_000_000, 1000),
    _F("total_il_high_credit_limit", "Total installment credit limit", DETAIL, "usd", 0, 5_000_000,
       1000),
)
BY_NAME = {f.name: f for f in FIELDS}
#: Shown first on the page; the other fields sit in expanders.
MAIN_FIELDS = ("loan_amnt", "purpose", "sub_grade", "int_rate", "annual_inc", "dti", "emp_length",
               "home_ownership", "fico_score", "credit_history_years", "revol_util",
               "delinq_2yrs", "inq_last_6mths", "acc_open_past_24mths")
#: Set by the app, not by the user, and shown on the page.
DERIVED = {
    "term": "Fixed at 36 months: no 60-month loan was available to test the model on.",
    "installment": "Computed from amount, rate and term with the standard amortization formula.",
    "earliest_cr_line": "Computed from the credit history length, counted back from September 2015.",
}


def _profile(**values) -> dict:
    if mismatch := set(BY_NAME) ^ set(values):
        raise ValueError(f"profile fields do not match: {sorted(mismatch)}")
    return {f.name: values[f.name] for f in FIELDS}


#: Invented borrowers. A test confirms that none matches a loan in the dataset.
PROFILES: dict[str, dict] = {
    "Established homeowner": _profile(
        loan_amnt=12_000, purpose="credit_card", sub_grade="A4", int_rate=7.5,
        initial_list_status="w", annual_inc=115_000, dti=11.0, emp_length="10+ years",
        home_ownership="MORTGAGE", verification_status="Not Verified", fico_score=755,
        credit_history_years=22, open_acc=11, total_acc=28, mort_acc=2, revol_util=22.0,
        revol_bal=11_000, total_rev_hi_lim=50_000, bc_util=24.0, percent_bc_gt_75=0.0,
        total_bc_limit=40_000, bc_open_to_buy=30_400, delinq_2yrs=0, mths_since_last_delinq=None,
        mths_since_last_major_derog=None, acc_now_delinq=0, delinq_amnt=0, pub_rec=0,
        mths_since_last_record=None, pub_rec_bankruptcies=0, tax_liens=0,
        collections_12_mths_ex_med=0, chargeoff_within_12_mths=0, tot_coll_amt=0,
        num_accts_ever_120_pd=0, num_tl_90g_dpd_24m=0, num_tl_30dpd=0, num_tl_120dpd_2m=0,
        pct_tl_nvr_dlq=100.0, inq_last_6mths=0, mths_since_recent_inq=14, acc_open_past_24mths=2,
        num_tl_op_past_12m=1, mo_sin_rcnt_tl=9, mo_sin_rcnt_rev_tl_op=15, mths_since_recent_bc=15,
        mo_sin_old_rev_tl_op=264, mo_sin_old_il_acct=180, num_rev_accts=16, num_op_rev_tl=8,
        num_actv_rev_tl=4, num_rev_tl_bal_gt_0=4, num_bc_tl=9, num_bc_sats=5, num_actv_bc_tl=3,
        num_il_tl=10, num_sats=11, tot_cur_bal=242_000, avg_cur_bal=22_000,
        tot_hi_cred_lim=330_000, total_bal_ex_mort=32_000, total_il_high_credit_limit=40_000),
    "Mid-career renter": _profile(
        loan_amnt=10_000, purpose="debt_consolidation", sub_grade="C1", int_rate=12.75,
        initial_list_status="f", annual_inc=62_000, dti=18.5, emp_length="6 years",
        home_ownership="RENT", verification_status="Source Verified", fico_score=690,
        credit_history_years=14, open_acc=11, total_acc=23, mort_acc=0, revol_util=55.0,
        revol_bal=12_100, total_rev_hi_lim=22_000, bc_util=64.0, percent_bc_gt_75=50.0,
        total_bc_limit=14_000, bc_open_to_buy=5_000, delinq_2yrs=0, mths_since_last_delinq=41,
        mths_since_last_major_derog=None, acc_now_delinq=0, delinq_amnt=0, pub_rec=0,
        mths_since_last_record=None, pub_rec_bankruptcies=0, tax_liens=0,
        collections_12_mths_ex_med=0, chargeoff_within_12_mths=0, tot_coll_amt=0,
        num_accts_ever_120_pd=0, num_tl_90g_dpd_24m=0, num_tl_30dpd=0, num_tl_120dpd_2m=0,
        pct_tl_nvr_dlq=95.0, inq_last_6mths=1, mths_since_recent_inq=5, acc_open_past_24mths=4,
        num_tl_op_past_12m=2, mo_sin_rcnt_tl=6, mo_sin_rcnt_rev_tl_op=8, mths_since_recent_bc=13,
        mo_sin_old_rev_tl_op=168, mo_sin_old_il_acct=120, num_rev_accts=14, num_op_rev_tl=8,
        num_actv_rev_tl=5, num_rev_tl_bal_gt_0=5, num_bc_tl=7, num_bc_sats=4, num_actv_bc_tl=3,
        num_il_tl=9, num_sats=11, tot_cur_bal=36_300, avg_cur_bal=3_300, tot_hi_cred_lim=52_000,
        total_bal_ex_mort=36_300, total_il_high_credit_limit=30_000),
    "Stretched borrower": _profile(
        loan_amnt=15_000, purpose="small_business", sub_grade="E1", int_rate=18.5,
        initial_list_status="f", annual_inc=38_000, dti=29.0, emp_length="1 year",
        home_ownership="RENT", verification_status="Verified", fico_score=665,
        credit_history_years=8, open_acc=14, total_acc=22, mort_acc=0, revol_util=82.0,
        revol_bal=14_800, total_rev_hi_lim=18_000, bc_util=90.0, percent_bc_gt_75=100.0,
        total_bc_limit=11_000, bc_open_to_buy=1_100, delinq_2yrs=1, mths_since_last_delinq=11,
        mths_since_last_major_derog=None, acc_now_delinq=0, delinq_amnt=0, pub_rec=0,
        mths_since_last_record=None, pub_rec_bankruptcies=0, tax_liens=0,
        collections_12_mths_ex_med=0, chargeoff_within_12_mths=0, tot_coll_amt=0,
        num_accts_ever_120_pd=0, num_tl_90g_dpd_24m=0, num_tl_30dpd=0, num_tl_120dpd_2m=0,
        pct_tl_nvr_dlq=90.0, inq_last_6mths=3, mths_since_recent_inq=1, acc_open_past_24mths=9,
        num_tl_op_past_12m=5, mo_sin_rcnt_tl=2, mo_sin_rcnt_rev_tl_op=2, mths_since_recent_bc=4,
        mo_sin_old_rev_tl_op=96, mo_sin_old_il_acct=70, num_rev_accts=14, num_op_rev_tl=10,
        num_actv_rev_tl=8, num_rev_tl_bal_gt_0=8, num_bc_tl=7, num_bc_sats=5, num_actv_bc_tl=5,
        num_il_tl=8, num_sats=14, tot_cur_bal=40_600, avg_cur_bal=2_900, tot_hi_cred_lim=50_000,
        total_bal_ex_mort=40_600, total_il_high_credit_limit=32_000),
}
DEFAULT_PROFILE = "Mid-career renter"


def is_blank(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def errors(v: dict) -> list[str]:
    """Reasons why these inputs cannot be scored: missing, out of range or impossible."""
    out = []
    for f in FIELDS:
        value = v.get(f.name)
        if is_blank(value):
            if f.required:
                out.append(f"{f.label} is required.")
        elif f.unit == "choice":
            if value not in f.options:
                out.append(f"{f.label}: {value!r} is not a supported value.")
        elif isinstance(value, bool) or not isinstance(value, (int, float, np.number)) \
                or not math.isfinite(value):
            out.append(f"{f.label} must be a number.")
        elif value < f.low or (f.high is not None and value > f.high):
            out.append(f"{f.label} must be between {f.low:,g} and {f.high:,g}, the range "
                       "this app supports.")
    unknown = set(v) - set(BY_NAME)
    if unknown:
        out.append(f"Unknown inputs: {', '.join(sorted(unknown))}.")
    if out:
        return out
    for part, whole in (("open_acc", "total_acc"), ("pub_rec_bankruptcies", "pub_rec"),
                        ("num_op_rev_tl", "num_rev_accts"), ("num_bc_sats", "num_bc_tl"),
                        ("num_tl_op_past_12m", "acc_open_past_24mths"),
                        ("bc_open_to_buy", "total_bc_limit")):
        if not is_blank(v[part]) and not is_blank(v[whole]) and v[part] > v[whole]:
            out.append(f"{BY_NAME[part].label} cannot exceed {BY_NAME[whole].label.lower()}.")
    return out


def warnings(v: dict, ranges: pd.DataFrame, sub_grade_rates: pd.DataFrame) -> list[str]:
    """Inputs that can be scored but are unusual or do not fit together."""
    out = []
    for r in ranges.itertuples():
        value = v.get(r.field)
        if not is_blank(value) and not r.low - 1e-9 <= value <= r.high + 1e-9:
            out.append(f"{BY_NAME[r.field].label} is outside the range of 99% of validation loans "
                       f"({r.low:,g} to {r.high:,g}), so the estimate is less reliable.")
    rate = sub_grade_rates.set_index("sub_grade")["mean_rate_pct"].get(v["sub_grade"])
    if rate is not None and abs(v["int_rate"] - rate) > 2:
        out.append(f"The interest rate does not fit sub-grade {v['sub_grade']}, which averaged "
                   f"{rate:.1f}% in early 2015. The model has seen few such loans.")
    since = v["mths_since_last_delinq"]
    if v["delinq_2yrs"] > 0 and (is_blank(since) or since > 24):
        out.append("There are delinquencies in the last 2 years, but months since the last "
                   "delinquency is blank or above 24.")
    recent = v["mths_since_recent_inq"]
    if v["inq_last_6mths"] > 0 and not is_blank(recent) and recent > 6:
        out.append("There are inquiries in the last 6 months, but the latest inquiry is older.")
    if v["revol_util"] > 0 and v["revol_bal"] == 0:
        out.append("Utilization is above zero but the revolving balance is zero.")
    limit = v["total_rev_hi_lim"]
    if not is_blank(limit) and limit > 0 and abs(100 * v["revol_bal"] / limit - v["revol_util"]) > 15:
        out.append(f"Balance and limit imply {v['revol_bal'] / limit:.0%} utilization, but "
                   f"{v['revol_util']:.0f}% is entered. Adjust them together (Credit usage).")
    oldest = v["mo_sin_old_rev_tl_op"]
    if not is_blank(oldest) and oldest > 12 * v["credit_history_years"] + 12:
        out.append("The oldest revolving account is older than the credit history.")
    return out


def monthly_payment(v: dict) -> float:
    """Amortized payment, rounded *up* to the cent as LendingClub did.

    Rounding up reproduces 99.97% of the recorded validation payments, rounding to the nearest
    cent only 50%. A cent matters: it can move a payment ratio across a tree split.
    """
    exact = float(implied_installment(pd.Series([v["loan_amnt"]]), pd.Series([v["int_rate"] / 100]),
                                      pd.Series([TERM_MONTHS])).iloc[0])
    return math.ceil(exact * 100 - 1e-5) / 100


def raw_application(v: dict) -> pd.DataFrame:
    """The inputs as one row in the raw LendingClub layout."""
    row = {k: (np.nan if is_blank(x) else x) for k, x in v.items()
           if k not in ("fico_score", "credit_history_years")}
    months = round(12 * v["credit_history_years"])
    row |= {"term": f" {TERM_MONTHS} months", "issue_d": REFERENCE_MONTH,
            "earliest_cr_line": REFERENCE_MONTH - pd.DateOffset(months=months),
            "installment": monthly_payment(v),
            "fico_range_low": v["fico_score"], "fico_range_high": v["fico_score"]}
    out = pd.DataFrame([row])
    # The Phase 3 extract holds every number as float32. Matching it matters: a percentage that
    # differs in its last digit can fall on the other side of a tree split.
    numbers = out.select_dtypes("number").columns
    return out.astype({c: "float32" for c in numbers})


def model_features(v: dict) -> pd.DataFrame:
    """Inputs -> engineered model features, with the Phase 3 code. Raises on invalid inputs."""
    problems = errors(v)
    if problems:
        raise ValueError(" ".join(problems))
    return OriginationFeatureBuilder().transform(raw_application(v))
