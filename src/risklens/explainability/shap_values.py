"""SHAP explanations of the default-probability pipelines.

The model sees 137 encoded columns, but a reader thinks in loan
characteristics. SHAP values are additive, so the values of all columns
derived from one input (its one-hot levels and its missing indicator) are
summed into a single value per *input feature*.

For XGBoost and logistic regression the explained output is the **log-odds**
of default: ``base value + sum(SHAP values) = log-odds``, checked for every
explained loan. For scikit-learn trees it is the probability.

* Trees: exact TreeSHAP. The reference is the training data recorded in the
  trees' node covers (``tree_path_dependent``), or an explicit training
  sample if ``background`` is given (interventional).
* Linear models: ``coefficient x (value - training mean)``; needs ``background``.

SHAP values describe how *the model* uses its inputs. They are not causal
effects: changing a borrower's characteristic need not change their risk by
the SHAP amount. Correlated inputs share credit in ways that depend on the
fitted trees.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from risklens.evaluation.calibration import CalibratedPipeline
from risklens.modeling.imbalance import UnderSampledClassifier

INDICATOR = "missingindicator_"


def source_feature(column: str, features: list[str]) -> str:
    """Input feature behind an encoded column such as ``cat__purpose_car`` or
    ``num__missingindicator_revol_util``."""
    name = column.split("__", 1)[-1].removeprefix(INDICATOR)
    if name in features:
        return name
    matches = [f for f in features if name.startswith(f + "_")]
    if not matches:
        raise ValueError(f"no input feature matches encoded column {column!r}")
    return max(matches, key=len)


@dataclass
class Explanation:
    """SHAP values per loan and input feature, with everything needed to check them."""

    values: pd.DataFrame  # loans x input features
    base_value: float
    output: np.ndarray  # raw model output being explained
    data: pd.DataFrame  # input features of the explained loans
    space: str  # 'log-odds' or 'probability'

    def additivity_error(self) -> float:
        """Largest |base + sum(SHAP) - model output|."""
        return float(np.max(np.abs(self.base_value + self.values.sum(axis=1).to_numpy()
                                   - self.output)))

    def importance(self) -> pd.Series:
        """Mean |SHAP value| per input feature, largest first."""
        return self.values.abs().mean().sort_values(ascending=False).rename("mean_abs_shap")


def _unwrap(pipe):
    inner = pipe.pipeline if isinstance(pipe, CalibratedPipeline) else pipe
    est = inner.named_steps["model"]
    if isinstance(est, UnderSampledClassifier):
        est = est.estimator_
    return inner.named_steps["preprocess"], est


def is_linear(pipe) -> bool:
    """Whether the classifier is a logistic regression (needs a background)."""
    return isinstance(_unwrap(pipe)[1], LogisticRegression)


def explain(pipe, X: pd.DataFrame, background: pd.DataFrame | None = None) -> Explanation:
    """Explain the (uncalibrated) model output for the loans in ``X``.

    ``background`` must be training loans when given.
    """
    pre, est = _unwrap(pipe)
    features = [str(f) for f in pre.feature_names_in_]
    X = X[features]
    M = pre.transform(X)
    bg = None if background is None else pre.transform(background[features])
    # shap silently cuts a plain background frame to 100 rows; the masker keeps all of it
    masker = None if bg is None else shap.maskers.Independent(bg, max_samples=len(bg))
    if isinstance(est, XGBClassifier):
        explainer = shap.TreeExplainer(est) if bg is None else \
            shap.TreeExplainer(est, masker, feature_perturbation="interventional")
        raw, base, space = explainer.shap_values(M), explainer.expected_value, "log-odds"
        output = est.predict(M, output_margin=True)
    elif isinstance(est, LogisticRegression):
        if bg is None:
            raise ValueError("linear models need a training background sample")
        mean = bg.to_numpy(dtype="float64").mean(axis=0)
        coef = est.coef_[0]
        raw = (M.to_numpy(dtype="float64") - mean) * coef
        base, space = float(est.intercept_[0] + coef @ mean), "log-odds"
        output = est.decision_function(M)
    else:  # scikit-learn trees and forests
        explainer = shap.TreeExplainer(est) if bg is None else shap.TreeExplainer(est, masker)
        raw = np.asarray(explainer.shap_values(M))[..., 1]
        base, space = np.ravel(explainer.expected_value)[-1], "probability"
        output = est.predict_proba(M)[:, 1]
    sources = [source_feature(str(c), features) for c in M.columns]
    values = pd.DataFrame(np.asarray(raw, dtype="float64"), columns=sources, index=X.index)
    values = values.T.groupby(level=0).sum().T.reindex(columns=features, fill_value=0.0)
    return Explanation(values, float(np.ravel(base)[0]), np.asarray(output, dtype="float64"),
                       X, space)


def direction_table(ex: Explanation, n_bins: int = 5) -> pd.DataFrame:
    """Mean SHAP value by quantile bin of each numeric feature, and the
    Spearman correlation between the feature value and its SHAP value."""
    rows = []
    for f in ex.values.columns:
        x = ex.data[f]
        if not pd.api.types.is_numeric_dtype(x) or x.nunique() < 2:
            continue
        x = x.astype("float64")
        ok = x.notna()
        bins = pd.qcut(x[ok], n_bins, duplicates="drop")
        g = ex.values.loc[ok, f].groupby(bins, observed=True).mean()
        rho = x[ok].rank().corr(ex.values.loc[ok, f].rank())
        rows.append({"feature": f, "spearman_value_vs_shap": float(rho),
                     "lowest_bin": str(g.index[0]), "mean_shap_lowest_bin": float(g.iloc[0]),
                     "highest_bin": str(g.index[-1]), "mean_shap_highest_bin": float(g.iloc[-1])})
    return pd.DataFrame(rows)


def category_table(ex: Explanation, feature: str) -> pd.DataFrame:
    """Mean SHAP value and loan count per level of a categorical feature."""
    d = pd.DataFrame({"level": ex.data[feature].astype(object), "shap": ex.values[feature]})
    return (d.groupby("level")["shap"].agg(loans="size", mean_shap="mean")
            .sort_values("mean_shap", ascending=False).reset_index())


PROFILE_QUANTILES = {"low": 0.05, "moderate": 0.50, "high": 0.95}


def representative_profiles(pd_values, quantiles=None) -> dict[str, int]:
    """Position of the loan whose PD is nearest each quantile. Chosen from the
    predictions alone, without looking at outcomes; ties go to the first loan."""
    p = np.asarray(pd_values, dtype="float64")
    return {name: int(np.argmin(np.abs(p - np.quantile(p, q))))
            for name, q in (quantiles or PROFILE_QUANTILES).items()}


def contribution_table(ex: Explanation, position: int) -> pd.DataFrame:
    """One loan's contributions, largest first, with the running model output."""
    v = ex.values.iloc[position]
    order = v.abs().sort_values(ascending=False).index
    out = pd.DataFrame({"feature": order, "value": [ex.data.iloc[position][f] for f in order],
                        "shap_value": v[order].to_numpy()})
    out["running_output"] = ex.base_value + out["shap_value"].cumsum()
    return out
