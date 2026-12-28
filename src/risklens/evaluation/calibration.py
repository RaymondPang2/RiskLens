"""Probability calibration: measurement, calibrators and the adoption rule.

**Measurement.** ``calibration_intercept`` is the intercept of a logistic
regression of the outcome on ``logit(p)`` with the slope fixed at 1
(calibration-in-the-large; 0 is ideal, positive means PDs are too low).
``calibration_slope`` comes from the regression with a free slope (1 is ideal,
below 1 means predictions are too spread out, as after overfitting).

**Calibrators** (fitted on validation data only):

* Platt scaling: ``logit(p') = a + b * logit(p)``, two parameters, keeps the ranking.
* Isotonic regression: a monotone step function, flexible, creates ties.
* Prior correction (weighted or undersampled models only): divides the odds by
  the training weight; needs no data beyond the known weight.

**Adoption rule**, written before looking at the results. Calibrators are
fitted on the first half of validation (2015-01 to 02) and assessed on the
second half (2015-03 to 04). A calibrator is adopted only if it lowers the
out-of-time log loss with a paired 95% CI entirely below zero and does not
raise the Brier score. If both qualify, Platt scaling (simpler, rank
preserving) is used unless isotonic beats it by the same test. The adopted
calibrator is then refitted on all of validation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold

from risklens.analytics.metrics import wilson_interval

EPS = 1e-6
ADOPTION_RULE = (
    "Fit on validation months 2015-01 to 02, assess on 2015-03 to 04. Adopt a calibrator only if "
    "the paired 95% CI of the log-loss change is entirely below zero and the Brier score does not "
    "rise; prefer Platt scaling unless isotonic is significantly better by the same test. Refit "
    "the adopted calibrator on all validation loans.")
#: Fixed PD bands used to compare predicted with observed default rates.
PD_BAND_EDGES = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 1.0)
PD_BAND_LABELS = ("0-5%", "5-10%", "10-15%", "15-20%", "20-25%", "25-30%", "30-40%", "40%+")
FIT_LAST_MONTH = pd.Timestamp("2015-02-01")  # calibrators assessed on later months


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype="float64"), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def expit(z) -> np.ndarray:
    return 1 / (1 + np.exp(-np.asarray(z, dtype="float64")))


def _logistic_mle(X: np.ndarray, y: np.ndarray, offset: np.ndarray | float = 0.0,
                  max_iter: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Unpenalized logistic regression by Newton's method: (coefficients, SEs)."""
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        mu = expit(X @ beta + offset)
        hess = X.T @ (X * (mu * (1 - mu))[:, None])
        step = np.linalg.solve(hess, X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    else:
        raise RuntimeError("logistic calibration fit did not converge")
    mu = expit(X @ beta + offset)
    cov = np.linalg.inv(X.T @ (X * (mu * (1 - mu))[:, None]))
    return beta, np.sqrt(np.diag(cov))


def calibration_fit(y, p) -> dict[str, float]:
    """Calibration intercept (slope fixed at 1) and slope, with 95% CIs."""
    y = np.asarray(y).astype("float64")
    z = logit(p)
    out = {}
    (a,), (sa,) = _logistic_mle(np.ones((len(y), 1)), y, z)
    out |= {"calibration_intercept": float(a), "calibration_intercept_ci_low": float(a - 1.96 * sa),
            "calibration_intercept_ci_high": float(a + 1.96 * sa)}
    if np.ptp(z) < 1e-9:  # constant prediction: slope undefined
        return out | dict.fromkeys(("calibration_slope", "calibration_slope_ci_low",
                                    "calibration_slope_ci_high"), np.nan)
    b, s = _logistic_mle(np.column_stack([np.ones(len(y)), z]), y)
    return out | {"calibration_slope": float(b[1]),
                  "calibration_slope_ci_low": float(b[1] - 1.96 * s[1]),
                  "calibration_slope_ci_high": float(b[1] + 1.96 * s[1])}


def reliability_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Predicted vs observed default rate in equal-count bins, with Wilson CIs.

    Tied predictions stay in the same bin, so isotonic outputs may give fewer bins.
    """
    df = pd.DataFrame({"y": np.asarray(y).astype(int), "p": np.asarray(p, dtype="float64")})
    df["bin"] = pd.qcut(df["p"], n_bins, labels=False, duplicates="drop") \
        if df["p"].nunique() > 1 else 0
    return _summarize(df, "bin")


def pd_band_table(y, p) -> pd.DataFrame:
    """Predicted vs observed default rate in the fixed PD bands."""
    df = pd.DataFrame({"y": np.asarray(y).astype(int), "p": np.asarray(p, dtype="float64")})
    df["band"] = pd.cut(df["p"], PD_BAND_EDGES, labels=PD_BAND_LABELS, right=False,
                        include_lowest=True).astype(object)
    df.loc[df["p"] >= 1.0, "band"] = PD_BAND_LABELS[-1]
    df["band"] = pd.Categorical(df["band"], PD_BAND_LABELS, ordered=True)
    return _summarize(df, "band")


def _summarize(df: pd.DataFrame, by: str) -> pd.DataFrame:
    out = df.groupby(by, observed=True).agg(
        loans=("y", "size"), defaults=("y", "sum"), mean_predicted=("p", "mean"),
        observed_rate=("y", "mean")).reset_index()
    out["observed_ci_low"], out["observed_ci_high"] = wilson_interval(out.defaults, out.loans)
    out["gap"] = out.mean_predicted - out.observed_rate
    return out


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    """Loan-weighted mean |predicted - observed| over equal-count bins."""
    t = reliability_table(y, p, n_bins)
    return float((t.loans * t.gap.abs()).sum() / t.loans.sum())


# ------------------------------------------------------------------ calibrators

class IdentityCalibrator:
    name = "none"

    def fit(self, p, y):
        return self

    def transform(self, p):
        return np.asarray(p, dtype="float64")

    def describe(self) -> dict:
        return {}


class PlattCalibrator:
    """logit(p') = intercept + slope * logit(p), fitted by maximum likelihood."""

    name = "platt"

    def fit(self, p, y):
        z = logit(p)
        beta, _ = _logistic_mle(np.column_stack([np.ones(len(z)), z]),
                                np.asarray(y).astype("float64"))
        self.intercept_, self.slope_ = map(float, beta)
        if self.slope_ <= 0:
            raise ValueError("Platt slope is not positive: the scores do not rank defaults")
        return self

    def transform(self, p):
        return expit(self.intercept_ + self.slope_ * logit(p))

    def describe(self) -> dict:
        return {"intercept": self.intercept_, "slope": self.slope_}


class IsotonicCalibrator:
    """Monotone step function; clipped to [0.001, 0.999] so no PD is exactly 0 or 1."""

    name = "isotonic"

    def fit(self, p, y):
        self.model_ = IsotonicRegression(y_min=0.001, y_max=0.999, out_of_bounds="clip")
        self.model_.fit(np.asarray(p, dtype="float64"), np.asarray(y).astype("float64"))
        return self

    def transform(self, p):
        return np.asarray(self.model_.predict(np.asarray(p, dtype="float64")), dtype="float64")

    def describe(self) -> dict:
        return {"steps": len(self.model_.X_thresholds_)}


CALIBRATORS = {"none": IdentityCalibrator, "platt": PlattCalibrator,
               "isotonic": IsotonicCalibrator}


def prior_correction(p, weight: float) -> np.ndarray:
    """Undo a known class weight: odds' = odds / weight.

    ``weight`` is the factor by which defaults were over-represented (n_negative
    / n_positive for 'balanced' weighting and for 1:1 undersampling).
    """
    if weight <= 0:
        raise ValueError("weight must be positive")
    return expit(logit(p) - np.log(weight))


def cross_fitted(name: str, p, y, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    """Calibrated PDs where each loan's calibrator was fitted without that loan."""
    p, y = np.asarray(p, dtype="float64"), np.asarray(y).astype(int)
    out = np.empty(len(p))
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    for tr, te in folds.split(p, y):
        out[te] = CALIBRATORS[name]().fit(p[tr], y[tr]).transform(p[te])
    return out


# ------------------------------------------------------------------ assessment and choice

def _losses(y, p):
    q = np.clip(p, 1e-15, 1 - 1e-15)
    return -(y * np.log(q) + (1 - y) * np.log1p(-q)), (y - p) ** 2


def paired_loss_diff(y, p_new, p_old) -> dict[str, float]:
    """Mean per-loan change in log loss and Brier score (negative = improvement),
    with 95% CIs from the paired per-loan differences."""
    y = np.asarray(y).astype("float64")
    out = {}
    for name, a, b in zip(("log_loss", "brier"), _losses(y, np.asarray(p_new)),
                          _losses(y, np.asarray(p_old))):
        d = a - b
        se = d.std(ddof=1) / np.sqrt(len(d))
        out |= {f"{name}_change": float(d.mean()), f"{name}_change_ci_low": float(d.mean() - 1.96 * se),
                f"{name}_change_ci_high": float(d.mean() + 1.96 * se)}
    return out


def assess_calibrators(p, y, issue_d) -> tuple[pd.DataFrame, dict[str, np.ndarray], np.ndarray]:
    """Fit on validation months up to FIT_LAST_MONTH, assess on the later ones."""
    p, y = np.asarray(p, dtype="float64"), np.asarray(y).astype(int)
    fit = (pd.to_datetime(pd.Series(np.asarray(issue_d))) <= FIT_LAST_MONTH).to_numpy()
    late = ~fit
    if not fit.any() or not late.any():
        raise ValueError("both validation halves are needed")
    preds, rows = {}, []
    for name, cls in CALIBRATORS.items():
        cal = cls().fit(p[fit], y[fit])
        preds[name] = cal.transform(p[late])
    for name, q in preds.items():
        ll, br = _losses(y[late].astype("float64"), q)
        rows.append({"calibrator": name, "fit_loans": int(fit.sum()),
                     "assessment_loans": int(late.sum()), "log_loss": float(ll.mean()),
                     "brier": float(br.mean()), "ece": expected_calibration_error(y[late], q),
                     "mean_predicted": float(q.mean()), "observed_rate": float(y[late].mean()),
                     **calibration_fit(y[late], q), **paired_loss_diff(y[late], q, preds["none"])})
    return pd.DataFrame(rows), preds, late


def choose_calibrator(assessment: pd.DataFrame, p_late: dict[str, np.ndarray], y_late) -> tuple[str, str]:
    """Apply the adoption rule in the module docstring: (name, reason)."""
    t = assessment.set_index("calibrator")
    ok = [c for c in ("platt", "isotonic")
          if t.loc[c, "log_loss_change_ci_high"] < 0 and t.loc[c, "brier_change"] <= 0]
    if not ok:
        return "none", ("no calibrator lowers out-of-time validation log loss with a 95% CI "
                        "below zero, so the raw model probabilities are kept")
    if len(ok) == 1:
        return ok[0], f"only {ok[0]} passes the adoption rule"
    d = paired_loss_diff(y_late, p_late["isotonic"], p_late["platt"])
    if d["log_loss_change_ci_high"] < 0 and d["brier_change"] <= 0:
        return "isotonic", "both pass; isotonic is significantly better than Platt scaling"
    return "platt", "both pass; isotonic is not significantly better than the simpler Platt scaling"


class CalibratedPipeline(ClassifierMixin, BaseEstimator):
    """A fitted model pipeline followed by a fitted calibrator.

    Takes the same engineered feature frame as the pipeline.
    """

    def __init__(self, pipeline=None, calibrator=None):
        self.pipeline = pipeline
        self.calibrator = calibrator

    @property
    def named_steps(self):
        return self.pipeline.named_steps

    @property
    def classes_(self):
        return self.pipeline.classes_

    def __sklearn_is_fitted__(self):
        return True

    def predict_proba(self, X):
        p = self.calibrator.transform(self.pipeline.predict_proba(X)[:, 1])
        return np.column_stack([1 - p, p])
