"""Feature-importance measures to set beside SHAP, and concept groups.

* ``gain``: share of the XGBoost training-loss reduction from splits on the
  feature. Model specific, computed on training data, biased towards features
  with many split points.
* ``permutation``: fall in ROC-AUC when the feature's values are shuffled
  across loans. Model agnostic and tied to performance, but it understates
  features whose information is also in correlated inputs.
* Linear SHAP of the logistic regression: standardized coefficient size.

``CONCEPTS`` groups features that measure the same thing (for example the four
card-utilization fields). Groups are scored jointly, because correlated
features split the credit between them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from risklens.explainability.shap_values import Explanation, _unwrap, source_feature
from risklens.modeling.training import predict_pd

CONCEPTS: dict[str, tuple[str, ...]] = {
    "LendingClub grade and rate": ("sub_grade_num", "int_rate"),
    "Debt-to-income ratio": ("dti", "dti_incl_loan", "dti_band"),
    "Annual income": ("annual_inc",),
    "Loan-to-income ratio": ("loan_to_income", "installment_to_income"),
    "Revolving utilization": ("revol_util", "bc_util", "percent_bc_gt_75",
                              "high_revol_util_flag"),
    "Previous delinquencies": (
        "delinq_2yrs", "delinq_2yrs_flag", "ever_delinquent_flag", "recent_delinq_flag",
        "acc_now_delinq", "delinq_amnt", "num_tl_30dpd", "num_tl_120dpd_2m",
        "num_tl_90g_dpd_24m", "num_accts_ever_120_pd", "pct_tl_nvr_dlq",
        "chargeoff_within_12_mths", "collections_12_mths_ex_med", "major_derog_flag"),
    "Credit history length": ("credit_history_months", "mo_sin_old_il_acct",
                              "mo_sin_old_rev_tl_op"),
    "Loan purpose": ("purpose",),
    "FICO score": ("fico_score",),
    "Loan amount and installment": ("loan_amnt", "installment"),
    "Recent credit seeking": ("acc_open_past_24mths", "num_tl_op_past_12m", "inq_last_6mths",
                              "has_recent_inquiry", "many_recent_inquiries_flag",
                              "mo_sin_rcnt_tl", "mo_sin_rcnt_rev_tl_op", "mths_since_recent_bc",
                              "mths_since_recent_inq"),
    "Employment length": ("emp_length_years",),
    "Home ownership and mortgages": ("home_ownership", "mort_acc"),
    "Loan term": ("term_months",),
}


def gain_importance(pipe) -> pd.Series:
    """Share of total split gain per input feature (XGBoost only)."""
    pre, est = _unwrap(pipe)
    if not isinstance(est, XGBClassifier):
        raise TypeError("gain importance is defined for XGBoost")
    features = [str(f) for f in pre.feature_names_in_]
    gain = pd.Series(est.get_booster().get_score(importance_type="total_gain"), dtype="float64")
    gain.index = [source_feature(c, features) for c in gain.index]
    gain = gain.groupby(level=0).sum().reindex(features, fill_value=0.0)
    return (gain / gain.sum()).sort_values(ascending=False).rename("gain_share")


def permutation_importance(pipe, X: pd.DataFrame, y, groups: dict[str, tuple[str, ...]],
                           n_repeats: int = 3, seed: int = 42) -> pd.DataFrame:
    """Mean fall in ROC-AUC when each group's columns are shuffled together."""
    y = np.asarray(y).astype(int)
    base = roc_auc_score(y, predict_pd(pipe, X))
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(X)) for _ in range(n_repeats)]
    rows = []
    for name, cols in groups.items():
        cols = [c for c in cols if c in X.columns]
        if not cols:
            continue
        drops = []
        for order in orders:
            shuffled = X.copy()
            for c in cols:
                shuffled[c] = X[c].array[order]
            drops.append(base - roc_auc_score(y, predict_pd(pipe, shuffled)))
        rows.append({"name": name, "auc_drop": float(np.mean(drops)),
                     "auc_drop_sd": float(np.std(drops, ddof=1)) if n_repeats > 1 else np.nan})
    out = pd.DataFrame(rows)
    out.attrs["baseline_auc"] = float(base)
    return out.sort_values("auc_drop", ascending=False).reset_index(drop=True)


def concept_shap(ex: Explanation) -> pd.DataFrame:
    """Mean |summed SHAP value| of each concept group, and its share of the
    total over all groups plus the ungrouped features."""
    grouped = {c for cols in CONCEPTS.values() for c in cols}
    rows = {name: ex.values[[c for c in cols if c in ex.values]].sum(axis=1).abs().mean()
            for name, cols in CONCEPTS.items() if any(c in ex.values for c in cols)}
    rest = [c for c in ex.values if c not in grouped]
    if rest:
        rows["Other features"] = ex.values[rest].sum(axis=1).abs().mean()
    out = pd.DataFrame({"concept": list(rows), "mean_abs_shap": list(rows.values())})
    out["share"] = out.mean_abs_shap / out.mean_abs_shap.sum()
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
