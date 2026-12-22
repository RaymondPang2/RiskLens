"""Portfolio metrics in pandas.

These are independent re-implementations of the SQL analytics definitions
(``sql/analytics/``). They are used to validate the SQL results and in the EDA
notebook. Conventions match the SQL layer:

* ``default_flag`` is 1 (Charged Off / Default), 0 (Fully Paid) or missing
  (not eligible). Every default rate uses **only non-missing flags** as the
  denominator, so unresolved loans are never counted as non-defaults.
* Rates and shares are fractions; interest rate and DTI stay in percent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

Z_95 = 1.959964


def wilson_interval(k, n, z: float = Z_95) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for k successes in n trials (NaN where n = 0)."""
    k = np.asarray(k, dtype="float64")
    n = np.asarray(n, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        denom = 1 + z * z / n
        centre = p + z * z / (2 * n)
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        low, high = (centre - half) / denom, (centre + half) / denom
    low = np.where(n > 0, low, np.nan)
    high = np.where(n > 0, high, np.nan)
    return low, high


def default_rate_table(df: pd.DataFrame, by: str | list[str],
                       flag: str = "default_flag") -> pd.DataFrame:
    """Eligible loans, defaults, default rate and 95% Wilson CI per segment.

    Rows with a missing ``flag`` (not eligible) are excluded from numerator
    and denominator.
    """
    by = [by] if isinstance(by, str) else list(by)
    elig = df.loc[df[flag].notna(), by + [flag]]
    out = elig.groupby(by, observed=True, dropna=False)[flag].agg(
        eligible_loans="size", defaults="sum").reset_index()
    out["defaults"] = out["defaults"].astype("int64")
    out["default_rate"] = out["defaults"] / out["eligible_loans"]
    out["default_rate_ci_low"], out["default_rate_ci_high"] = wilson_interval(
        out["defaults"], out["eligible_loans"])
    return out


def grade_adjusted_rate(df: pd.DataFrame, by: str | list[str], strata: str = "grade",
                        flag: str = "default_flag",
                        weights: pd.Series | None = None) -> pd.Series:
    """Directly standardized default rate per segment.

    Each segment's stratum-specific rates are averaged with fixed weights (by
    default the stratum mix of all eligible loans). Strata absent from a
    segment are dropped and the remaining weights renormalized, as in SQL.
    """
    by = [by] if isinstance(by, str) else list(by)
    elig = df.loc[df[flag].notna()]
    if weights is None:
        weights = elig[strata].value_counts(normalize=True)
    cell = elig.groupby(by + [strata], observed=True)[flag].mean().rename("rate").reset_index()
    cell["w"] = cell[strata].map(weights)
    cell["rw"] = cell["rate"] * cell["w"]
    g = cell.groupby(by, observed=True)
    return (g["rw"].sum() / g["w"].sum()).rename("grade_adjusted_default_rate")


def concentration(amounts: pd.Series) -> dict[str, float]:
    """HHI, effective number of segments and top-k shares of a set of amounts."""
    shares = (amounts / amounts.sum()).sort_values(ascending=False)
    hhi = float((shares ** 2).sum())
    return {
        "segments": len(shares),
        "hhi": hhi,
        "effective_segments": 1 / hhi,
        "top1_share": float(shares.iloc[:1].sum()),
        "top3_share": float(shares.iloc[:3].sum()),
        "top5_share": float(shares.iloc[:5].sum()),
        "largest_segment": shares.index[0],
    }


def portfolio_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Headline KPIs; same definitions as ``vw_portfolio_kpis`` / query 01.

    Expects loan-level columns ``loan_amnt``, ``int_rate_pct``, ``dti_pct``
    (invalid values already missing), ``annual_inc``, ``issue_month``,
    ``outcome``, ``out_prncp`` and ``default_flag``.
    """
    elig = df["default_flag"].notna()
    defaults = df["default_flag"] == 1
    k, n = int(defaults.sum()), int(elig.sum())
    low, high = wilson_interval(k, n)
    return {
        "total_loans": len(df),
        "total_originated_amount": float(df["loan_amnt"].sum()),
        "avg_loan_amount": float(df["loan_amnt"].mean()),
        "median_loan_amount": float(df["loan_amnt"].median()),
        "avg_int_rate_pct": float(df["int_rate_pct"].mean()),
        "amount_weighted_int_rate_pct": float((df["int_rate_pct"] * df["loan_amnt"]).sum()
                                              / df["loan_amnt"].sum()),
        "avg_dti_pct": float(df["dti_pct"].mean()),
        "loans_with_valid_dti": int(df["dti_pct"].notna().sum()),
        "avg_annual_inc": float(df["annual_inc"].mean()),
        "median_annual_inc": float(df["annual_inc"].median()),
        "unresolved_loans": int((df["outcome"] == "unresolved").sum()),
        "outstanding_principal": float(df["out_prncp"].sum()),
        "eligible_loans": n,
        "eligible_defaults": k,
        "eligible_default_rate": k / n,
        "eligible_default_rate_ci_low": float(low),
        "eligible_default_rate_ci_high": float(high),
        "eligible_originated_amount": float(df.loc[elig, "loan_amnt"].sum()),
        "eligible_amount_default_rate": float(df.loc[defaults, "loan_amnt"].sum()
                                              / df.loc[elig, "loan_amnt"].sum()),
    }


def rolling_pooled_rate(defaults: pd.Series, loans: pd.Series, window: int) -> pd.Series:
    """Rolling default rate that pools numerators and denominators over the window."""
    return defaults.rolling(window, min_periods=1).sum() / loans.rolling(window,
                                                                         min_periods=1).sum()
