"""Credit-risk feature engineering.

Every feature here is a deterministic, row-wise function of columns known at
origination (after :func:`risklens.preprocessing.cleaning.standardize`). Nothing
is learned from the data, so applying it before the train/validation/test
split cannot leak information between splits.

``ENGINEERED_FEATURES`` documents each feature: formula, kind, and the
financial / statistical reasoning. The feature dictionary is generated from it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from risklens.preprocessing.target import months_between

DTI_BAND_EDGES = (0.10, 0.20, 0.30)
DTI_BANDS = ("dti_lt_10", "dti_10_20", "dti_20_30", "dti_30_plus")
HIGH_UTILIZATION = 0.75
MANY_INQUIRIES = 3
RECENT_DELINQ_MONTHS = 12


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    kind: str  # numeric | binary | categorical
    inputs: tuple[str, ...]
    formula: str
    rationale: str


ENGINEERED_FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        "loan_to_income", "numeric", ("loan_amnt", "annual_inc"),
        "loan_amnt / annual_inc",
        "Size of the new obligation relative to repayment capacity. The same $20k loan is a "
        "far larger burden on a $40k income than on a $150k one; grade and amount alone do not "
        "capture that. Heavy right tail, so it is winsorized in the pipeline."),
    FeatureSpec(
        "installment_to_income", "numeric", ("installment", "annual_inc"),
        "installment / (annual_inc / 12)",
        "Share of monthly gross income taken by this loan's payment: the payment-shock "
        "measure lenders use for affordability. Unlike loan_to_income it reflects rate and "
        "term, so it differs for 36- and 60-month loans of the same amount."),
    FeatureSpec(
        "dti_incl_loan", "numeric", ("dti", "installment", "annual_inc"),
        "dti + installment_to_income",
        "LendingClub's dti excludes the requested loan. Adding its payment gives the "
        "borrower's debt burden after origination (back-end DTI), which is the burden "
        "they must actually service."),
    FeatureSpec(
        "dti_band", "categorical", ("dti",),
        "dti in [0,10%) / [10,20%) / [20,30%) / [30%+) ; missing -> 'missing'",
        "Fixed underwriting bands (not learned from data). They let linear models capture a "
        "non-linear DTI effect, and match how credit policy and portfolio reports segment "
        "borrowers. The continuous dti is kept alongside for tree models."),
    FeatureSpec(
        "credit_history_months", "numeric", ("earliest_cr_line", "issue_d"),
        "months from earliest_cr_line to issue_d",
        "Length of credit history at application. A longer track record gives more evidence "
        "of repayment behaviour and is a standard bureau-score component; thin files carry "
        "more uncertainty. Measured at issue_d so it uses only information available then."),
    FeatureSpec(
        "revol_bal_to_income", "numeric", ("revol_bal", "annual_inc"),
        "revol_bal / annual_inc",
        "Revolving (mostly credit-card) debt relative to income: a borrower carrying large "
        "card balances relative to earnings has less slack to absorb a new payment. "
        "Complements revol_util, which is relative to limits rather than income."),
    FeatureSpec(
        "high_revol_util_flag", "binary", ("revol_util",),
        f"revol_util >= {HIGH_UTILIZATION:.0%}",
        "Borrowers near their revolving limits are typically liquidity-constrained; risk rises "
        "sharply rather than linearly at high utilization. The threshold matches the bureau "
        "attribute percent_bc_gt_75. Missing utilization -> 0 (no evidence of high use)."),
    FeatureSpec(
        "has_recent_inquiry", "binary", ("inq_last_6mths",),
        "inq_last_6mths > 0",
        "Any hard inquiry in the past 6 months signals active credit seeking, which bureau "
        "scorecards treat as a risk factor (new obligations not yet visible on the file)."),
    FeatureSpec(
        "many_recent_inquiries_flag", "binary", ("inq_last_6mths",),
        f"inq_last_6mths >= {MANY_INQUIRIES}",
        "Several inquiries in a short window often indicate credit shopping under financial "
        "stress or prior declines elsewhere; the effect is concentrated in the tail."),
    FeatureSpec(
        "ever_delinquent_flag", "binary", ("mths_since_last_delinq", "delinq_2yrs"),
        "mths_since_last_delinq is not missing OR delinq_2yrs > 0",
        "Past delinquency is one of the strongest predictors of future delinquency. In the "
        "source, a missing mths_since_last_delinq means no delinquency on file, so the "
        "missingness itself is the signal; this flag makes it explicit."),
    FeatureSpec(
        "recent_delinq_flag", "binary", ("mths_since_last_delinq",),
        f"mths_since_last_delinq <= {RECENT_DELINQ_MONTHS}",
        "A delinquency within the last year is more predictive than an old one; recency "
        "captures whether the borrower's payment problems are ongoing."),
    FeatureSpec(
        "delinq_2yrs_flag", "binary", ("delinq_2yrs",),
        "delinq_2yrs > 0",
        "Any 30+ day delinquency in the past 2 years. The count is very skewed (most are 0), "
        "so a presence flag is a more stable signal than the raw count."),
    FeatureSpec(
        "public_record_flag", "binary", ("pub_rec", "mths_since_last_record"),
        "pub_rec > 0 OR mths_since_last_record is not missing",
        "Derogatory public records (judgments, liens, bankruptcies) indicate a past severe "
        "credit event."),
    FeatureSpec(
        "bankruptcy_flag", "binary", ("pub_rec_bankruptcies",),
        "pub_rec_bankruptcies > 0",
        "A prior bankruptcy is the most severe public record and is assessed separately in "
        "credit policy."),
    FeatureSpec(
        "major_derog_flag", "binary", ("mths_since_last_major_derog",),
        "mths_since_last_major_derog is not missing",
        "Any 90+ day (major derogatory) rating on file. The underlying months-since column is "
        "~75% missing because most borrowers never had one; the flag keeps that information."),
    FeatureSpec(
        "open_to_total_acc_ratio", "numeric", ("open_acc", "total_acc"),
        "open_acc / total_acc",
        "Share of all credit lines that are still open: a high share with a short history "
        "suggests rapid recent credit expansion; a low share suggests a seasoned file."),
)

ENGINEERED_NAMES = tuple(f.name for f in ENGINEERED_FEATURES)


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    num = num.astype("float64")
    den = den.astype("float64")
    return (num / den.where(den > 0)).astype("float32")


def dti_band(dti: pd.Series) -> pd.Series:
    """Fixed DTI bands; dti is a fraction (0.25 = 25%)."""
    edges = [-np.inf, *DTI_BAND_EDGES, np.inf]
    bands = pd.cut(dti.astype("float64"), bins=edges, labels=list(DTI_BANDS), right=False)
    return bands.astype(object).where(dti.notna(), "missing")


def _flag(cond: pd.Series) -> pd.Series:
    return cond.fillna(False).astype("int8")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the engineered features to a standardized frame (returns a new frame)."""
    out = df.copy()
    out["loan_to_income"] = _safe_ratio(out["loan_amnt"], out["annual_inc"])
    out["installment_to_income"] = _safe_ratio(out["installment"], out["annual_inc"] / 12)
    out["dti_incl_loan"] = (out["dti"].astype("float64")
                            + out["installment_to_income"].astype("float64")).astype("float32")
    out["dti_band"] = dti_band(out["dti"])

    hist = months_between(out["earliest_cr_line"], out["issue_d"]).astype("float32")
    out["credit_history_months"] = hist.where(hist >= 0)
    out = out.drop(columns=["earliest_cr_line"])

    out["revol_bal_to_income"] = _safe_ratio(out["revol_bal"], out["annual_inc"])
    out["high_revol_util_flag"] = _flag(out["revol_util"] >= HIGH_UTILIZATION)

    out["has_recent_inquiry"] = _flag(out["inq_last_6mths"] > 0)
    out["many_recent_inquiries_flag"] = _flag(out["inq_last_6mths"] >= MANY_INQUIRIES)

    out["ever_delinquent_flag"] = _flag(out["mths_since_last_delinq"].notna()
                                        | (out["delinq_2yrs"] > 0))
    out["recent_delinq_flag"] = _flag(out["mths_since_last_delinq"] <= RECENT_DELINQ_MONTHS)
    out["delinq_2yrs_flag"] = _flag(out["delinq_2yrs"] > 0)
    out["public_record_flag"] = _flag((out["pub_rec"] > 0)
                                      | out["mths_since_last_record"].notna())
    out["bankruptcy_flag"] = _flag(out["pub_rec_bankruptcies"] > 0)
    out["major_derog_flag"] = _flag(out["mths_since_last_major_derog"].notna())
    out["open_to_total_acc_ratio"] = _safe_ratio(out["open_acc"], out["total_acc"])
    return out
