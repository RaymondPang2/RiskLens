"""Logistic regression for statistical inference (not prediction).

The model estimates *adjusted* associations: the odds ratio of one borrower
characteristic with the others held fixed. Predictors are put on business
units (per 10 percentage points of DTI, per doubling of income, ...) so that
each odds ratio reads directly. Predictive modelling is Phase 6.

Standard errors are clustered by issue month: loans issued in the same month
share economic conditions and underwriting rules, so their outcomes are not
independent, and ordinary standard errors would be too small.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy import stats

TARGET = "default"

#: Source columns of the training split the inference frame reads. All are
#: origination-time fields or Phase 3 features built only from them.
INFERENCE_SOURCE_COLUMNS = (
    "id", "issue_d", TARGET, "grade", "int_rate", "dti", "annual_inc", "revol_util",
    "loan_amnt", "fico_score", "credit_history_months", "inq_last_6mths",
    "emp_length_years", "delinq_2yrs_flag", "public_record_flag", "term_months",
    "purpose", "home_ownership", "verification_status",
)

#: Winsorization quantiles for continuous predictors (as in Phase 3).
CLIP_QUANTILES = (0.005, 0.995)

#: Reference categories: the largest or most natural baseline group.
REFERENCES = {"purpose": "debt_consolidation", "home_ownership": "MORTGAGE",
              "verification_status": "not_verified", "vintage": "2014", "grade": "A"}

#: Predictor -> (business unit, description).
PREDICTOR_UNITS = {
    "dti_10pp": "per +10 pp DTI",
    "log2_income": "per doubling of annual income",
    "revol_util_10pp": "per +10 pp revolving utilization",
    "loan_amnt_10k": "per +$10k loan amount",
    "fico_20": "per +20 FICO points",
    "credit_history_10y": "per +10 years of credit history",
    "inq_6m": "per inquiry in last 6 months",
    "emp_length": "per year of employment",
    "emp_length_missing": "employment length missing",
    "delinq_2yrs_flag": "delinquency in last 2 years (yes vs no)",
    "public_record_flag": "public record (yes vs no)",
    "term_60": "60-month term (vs 36)",
    "int_rate_pp": "per +1 pp interest rate",
}

_BASE_TERMS = (
    "dti_10pp + log2_income + revol_util_10pp + loan_amnt_10k + fico_20"
    " + credit_history_10y + inq_6m + emp_length + emp_length_missing"
    " + delinq_2yrs_flag + public_record_flag + term_60"
    " + C(purpose, Treatment('{purpose}'))"
    " + C(home_ownership, Treatment('{home_ownership}'))"
    " + C(verification_status, Treatment('{verification_status}'))"
    " + C(vintage, Treatment('{vintage}'))"
).format(**REFERENCES)
_GRADE = " + C(grade, Treatment('{grade}'))".format(**REFERENCES)

#: The three nested specifications compared in the report.
MODEL_FORMULAS = {
    "A: borrower characteristics": f"{TARGET} ~ {_BASE_TERMS}",
    "B: A + LendingClub grade": f"{TARGET} ~ {_BASE_TERMS}{_GRADE}",
    "C: A + interest rate": f"{TARGET} ~ {_BASE_TERMS} + int_rate_pp",
}


@dataclass
class ClipBounds:
    """Train-fitted winsorization bounds per column."""

    bounds: dict[str, tuple[float, float]]

    @classmethod
    def fit(cls, df: pd.DataFrame, columns: list[str]) -> ClipBounds:
        lo, hi = CLIP_QUANTILES
        return cls({c: (float(df[c].quantile(lo)), float(df[c].quantile(hi))) for c in columns})

    def apply(self, s: pd.Series) -> pd.Series:
        lo, hi = self.bounds[s.name]
        return s.clip(lo, hi)


def prepare_inference_frame(df: pd.DataFrame,
                            clip: ClipBounds | None = None) -> tuple[pd.DataFrame, dict]:
    """Model frame with predictors on business units, plus an audit of dropped rows.

    Continuous predictors are winsorized at the 0.5/99.5% quantiles of ``df``
    (or of ``clip`` when given). Employment length (4.8% missing in training)
    is median-imputed with a missing indicator; the 0.06% of loans without
    revolving utilization are dropped (complete-case analysis). Issue years
    2007-2009 (6,529 training loans) are pooled into one vintage.
    """
    src = df.loc[df[TARGET].notna(), list(INFERENCE_SOURCE_COLUMNS)].copy()
    cont = ["dti", "annual_inc", "revol_util", "loan_amnt", "fico_score",
            "credit_history_months", "inq_last_6mths", "int_rate"]
    clip = clip or ClipBounds.fit(src, cont)
    c = {col: clip.apply(src[col].astype("float64")) for col in cont}

    out = pd.DataFrame({
        "id": src["id"].to_numpy(),
        TARGET: src[TARGET].astype("int64").to_numpy(),
        "issue_month": src["issue_d"].dt.strftime("%Y-%m").to_numpy(),
        "dti_10pp": (c["dti"] / 0.10).to_numpy(),
        "log2_income": np.log2(c["annual_inc"]).to_numpy(),
        "revol_util_10pp": (c["revol_util"] / 0.10).to_numpy(),
        "loan_amnt_10k": (c["loan_amnt"] / 10_000).to_numpy(),
        "fico_20": (c["fico_score"] / 20).to_numpy(),
        "credit_history_10y": (c["credit_history_months"] / 120).to_numpy(),
        "inq_6m": c["inq_last_6mths"].to_numpy(),
        "emp_length_missing": src["emp_length_years"].isna().astype("int64").to_numpy(),
        "emp_length": src["emp_length_years"].fillna(
            src["emp_length_years"].median()).to_numpy("float64"),
        "delinq_2yrs_flag": src["delinq_2yrs_flag"].astype("int64").to_numpy(),
        "public_record_flag": src["public_record_flag"].astype("int64").to_numpy(),
        "term_60": (src["term_months"] == 60).astype("int64").to_numpy(),
        "int_rate_pp": (c["int_rate"] * 100).to_numpy(),
        "purpose": src["purpose"].astype(str).to_numpy(),
        "home_ownership": src["home_ownership"].astype(str).to_numpy(),
        "verification_status": src["verification_status"].astype(str).to_numpy(),
        "grade": src["grade"].astype(str).to_numpy(),
        "vintage": vintage_label(src["issue_d"]).to_numpy(),
    })
    complete = out.notna().all(axis=1)
    audit = {"input_rows": len(src), "dropped_incomplete": int((~complete).sum()),
             "model_rows": int(complete.sum()), "clip_bounds": clip.bounds}
    return out.loc[complete].reset_index(drop=True), audit


def vintage_label(issue_d: pd.Series) -> pd.Series:
    """Issue year as a string, with 2007-2009 pooled (few loans per year)."""
    year = issue_d.dt.year
    return year.astype(str).where(year >= 2010, "2007-2009")


def fit_logit(frame: pd.DataFrame, formula: str, cluster: str | None = "issue_month"):
    """Fit a logistic regression by maximum likelihood (Newton).

    With ``cluster`` set, the covariance is cluster-robust by that column.
    """
    model = smf.logit(formula, data=frame)
    kw = {}
    if cluster:
        groups = pd.factorize(frame[cluster])[0]
        kw = {"cov_type": "cluster", "cov_kwds": {"groups": groups}}
    return model.fit(disp=0, method="newton", maxiter=100, **kw)


def odds_ratio_table(result, model: str = "") -> pd.DataFrame:
    """Odds ratio, 95% CI and p-value for every non-intercept coefficient."""
    ci = result.conf_int()
    out = pd.DataFrame({
        "term": result.params.index,
        "coef": result.params.to_numpy(),
        "se": result.bse.to_numpy(),
        "odds_ratio": np.exp(result.params.to_numpy()),
        "or_ci_low": np.exp(ci[0].to_numpy()),
        "or_ci_high": np.exp(ci[1].to_numpy()),
        "p_value": result.pvalues.to_numpy(),
    })
    out = out.loc[out["term"] != "Intercept"].reset_index(drop=True)
    out.insert(1, "label", out["term"].map(term_label))
    if model:
        out.insert(0, "model", model)
    return out


def term_label(term: str) -> str:
    """Readable label for a patsy term name."""
    if term in PREDICTOR_UNITS:
        return PREDICTOR_UNITS[term]
    m = re.match(r"C\((\w+), Treatment\('([^']*)'\)\)\[T\.(.+)\]", term)
    if m:
        var, ref, level = m.groups()
        return f"{var}: {level} (vs {ref})"
    return term


def model_comparison(results: dict, base: str | None = None) -> pd.DataFrame:
    """Fit statistics per model and a likelihood-ratio test against ``base``.

    The LR test compares nested models fitted to the same rows; it uses the
    likelihood, so it does not reflect the clustered standard errors.
    """
    rows = []
    base_res = results[base] if base else None
    for name, r in results.items():
        row = {"model": name, "n": int(r.nobs), "parameters": int(r.df_model) + 1,
               "log_likelihood": float(r.llf), "aic": float(r.aic), "bic": float(r.bic),
               "mcfadden_r2": float(r.prsquared)}
        if base_res is not None and name != base:
            lr = 2 * (r.llf - base_res.llf)
            df = r.df_model - base_res.df_model
            row.update({"lr_vs_base": float(lr), "lr_df": int(df),
                        "lr_p": float(stats.chi2.sf(lr, df))})
        rows.append(row)
    return pd.DataFrame(rows)


def design_matrix(frame: pd.DataFrame, formula: str) -> pd.DataFrame:
    """Right-hand-side design matrix (with intercept) of a formula."""
    rhs = formula.split("~", 1)[1]
    return patsy.dmatrix(rhs, frame, return_type="dataframe")


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    """Variance inflation factor of every non-intercept column.

    With an intercept in the model, VIF_j = 1 / (1 - R²_j) equals the j-th
    diagonal element of the inverse correlation matrix of the predictors,
    which is computed here in one step instead of one regression per column.
    """
    cols = [c for c in X.columns if c != "Intercept"]
    corr = np.corrcoef(X[cols].to_numpy("float64"), rowvar=False)
    vif = np.diag(np.linalg.pinv(corr))
    return pd.DataFrame({"column": cols, "label": [term_label(c) for c in cols],
                         "vif": vif}).sort_values("vif", ascending=False,
                                                  ignore_index=True)


def gvif_table(X: pd.DataFrame) -> pd.DataFrame:
    """Generalized VIF per model term (Fox & Monette, 1992).

    A categorical term spans several dummy columns, whose individual VIFs
    depend on the reference level. GVIF = det(R11) det(R22) / det(R) treats
    the term's columns as one block; GVIF^(1/(2 df)) is comparable to
    sqrt(VIF) across terms with different degrees of freedom.
    """
    cols = [c for c in X.columns if c != "Intercept"]
    corr = np.corrcoef(X[cols].to_numpy("float64"), rowvar=False)
    _, logdet_all = np.linalg.slogdet(corr)
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(cols):
        groups.setdefault(re.sub(r"\[T\..*\]$", "", c), []).append(i)
    rows = []
    for term, idx in groups.items():
        rest = [i for i in range(len(cols)) if i not in idx]
        _, ld1 = np.linalg.slogdet(corr[np.ix_(idx, idx)])
        _, ld2 = np.linalg.slogdet(corr[np.ix_(rest, rest)]) if rest else (1, 0.0)
        gvif = float(np.exp(ld1 + ld2 - logdet_all))
        df = len(idx)
        rows.append({"term": term, "df": df, "gvif": gvif,
                     "gvif_adj": gvif ** (1 / (2 * df)),
                     "gvif_adj_squared": gvif ** (1 / df)})
    return pd.DataFrame(rows).sort_values("gvif_adj", ascending=False, ignore_index=True)


def average_marginal_effects(result, terms: list[str] | None = None) -> pd.DataFrame:
    """Average marginal effect on the default probability (percentage-point scale).

    For a 0/1 indicator this is a derivative, not a discrete change; for the
    small effects here the two are close.
    """
    me = result.get_margeff(at="overall", method="dydx")
    f = me.summary_frame()
    f = f.rename(columns={"dy/dx": "ame", "Std. Err.": "se", "Pr(>|z|)": "p_value",
                          "Conf. Int. Low": "ci_low", "Cont. Int. Hi.": "ci_high"})
    f = f.reset_index(names="term")
    if terms:
        f = f.loc[f["term"].isin(terms)]
    f.insert(1, "label", f["term"].map(term_label))
    return f[["term", "label", "ame", "ci_low", "ci_high", "p_value"]].reset_index(drop=True)


@dataclass
class InferenceResults:
    audit: dict
    results: dict
    odds_ratios: pd.DataFrame
    comparison: pd.DataFrame
    vif_base: pd.DataFrame
    gvif_base: pd.DataFrame
    gvif_grade_and_rate: pd.DataFrame
    marginal_effects: pd.DataFrame


def key_odds_ratios(odds_ratios: pd.DataFrame, terms: list[str] | None = None) -> pd.DataFrame:
    """Side-by-side odds ratios (with CIs) of the same terms across models."""
    terms = terms or [t for t in PREDICTOR_UNITS if t != "int_rate_pp"]
    sub = odds_ratios.loc[odds_ratios["term"].isin(terms)].copy()
    sub["or_ci"] = sub.apply(lambda r: f"{r.odds_ratio:.3f} ({r.or_ci_low:.3f}-"
                                       f"{r.or_ci_high:.3f})", axis=1)
    wide = sub.pivot(index=["term", "label"], columns="model", values="or_ci")
    return wide.reindex(terms, level="term").reset_index()


def run_inference(df: pd.DataFrame) -> InferenceResults:
    """Prepare the frame, fit models A-C, and compute VIF, GVIF and marginal effects."""
    frame, audit = prepare_inference_frame(df)
    results = {name: fit_logit(frame, f) for name, f in MODEL_FORMULAS.items()}
    names = list(MODEL_FORMULAS)
    ors = pd.concat([odds_ratio_table(r, name) for name, r in results.items()],
                    ignore_index=True)
    X_base = design_matrix(frame, MODEL_FORMULAS[names[0]])
    X_both = design_matrix(frame, MODEL_FORMULAS[names[1]] + " + int_rate_pp")
    ame = pd.concat([average_marginal_effects(results[n], list(PREDICTOR_UNITS))
                     .assign(model=n) for n in names[:2]], ignore_index=True)
    audit = {**audit, "issue_months": int(frame["issue_month"].nunique())}
    return InferenceResults(
        audit=audit, results=results, odds_ratios=ors,
        comparison=model_comparison(results, base=names[0]),
        vif_base=vif_table(X_base), gvif_base=gvif_table(X_base),
        gvif_grade_and_rate=gvif_table(X_both), marginal_effects=ame)
