"""Descriptive statistics for credit-risk analysis.

Every function takes a loan-level DataFrame with a binary outcome column
(``default``: 1 = Charged Off/Default, 0 = Fully Paid). Rows with a missing
outcome are dropped from every default-rate denominator, matching the
project rule that unresolved loans are never counted as non-defaults.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from risklens.analytics.metrics import Z_95, wilson_interval

TARGET = "default"
OUTCOME_LABELS = {0: "Fully paid", 1: "Default"}


def describe(values) -> dict[str, float]:
    """Location, spread and shape of one numeric sample (missing values dropped).

    Variance and standard deviation use the sample (n - 1) denominator.
    Kurtosis is excess kurtosis (0 for a normal distribution).
    """
    s = pd.Series(values, dtype="float64")
    x = s.dropna().to_numpy()
    n = x.size
    if n == 0:
        return {"n": 0, "missing": int(s.isna().sum())}
    q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    return {
        "n": int(n),
        "missing": int(s.isna().sum()),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if n > 1 else np.nan,
        "variance": float(x.var(ddof=1)) if n > 1 else np.nan,
        "min": float(x.min()),
        "q1": float(q1),
        "median": float(med),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "max": float(x.max()),
        "skewness": float(stats.skew(x)) if n > 2 else np.nan,
        "excess_kurtosis": float(stats.kurtosis(x)) if n > 3 else np.nan,
    }


def describe_by_outcome(df: pd.DataFrame, columns: list[str],
                        target: str = TARGET) -> pd.DataFrame:
    """:func:`describe` for each column, split by outcome (and overall)."""
    rows = []
    data = df.loc[df[target].notna()]
    for col in columns:
        for label, part in [("All", data)] + [
                (OUTCOME_LABELS[k], data.loc[data[target] == k]) for k in (0, 1)]:
            rows.append({"variable": col, "group": label, **describe(part[col])})
    return pd.DataFrame(rows)


def conditional_default_rates(df: pd.DataFrame, by: str, target: str = TARGET,
                              order: list | None = None) -> pd.DataFrame:
    """P(default | segment) with 95% Wilson interval, share of loans and lift.

    ``lift`` is the segment rate divided by the overall rate of the same
    population; ``share`` is the segment's share of loans with a known outcome.
    """
    data = df.loc[df[target].notna(), [by, target]]
    out = (data.groupby(by, observed=True, dropna=False)[target]
           .agg(loans="size", defaults="sum").reset_index())
    out["defaults"] = out["defaults"].astype("int64")
    out["default_rate"] = out["defaults"] / out["loans"]
    out["ci_low"], out["ci_high"] = wilson_interval(out["defaults"], out["loans"])
    overall = data[target].mean()
    out["share"] = out["loans"] / out["loans"].sum()
    out["lift"] = out["default_rate"] / overall
    if order is not None:
        out = out.set_index(by).reindex([o for o in order if o in set(out[by])]).reset_index()
    return out


def quantile_default_rates(df: pd.DataFrame, column: str, q: int = 10,
                           target: str = TARGET) -> pd.DataFrame:
    """Default rate (Wilson CI) per quantile bin of a numeric column.

    Bins come from ``pd.qcut`` on the non-missing values; tied edges are merged,
    so heavily tied variables can produce fewer than ``q`` bins.
    """
    data = df.loc[df[target].notna() & df[column].notna(), [column, target]]
    bins = pd.qcut(data[column], q=q, duplicates="drop")
    g = data.groupby(bins, observed=True)
    out = g.agg(loans=(target, "size"), defaults=(target, "sum"),
                median_value=(column, "median"), min_value=(column, "min"),
                max_value=(column, "max")).reset_index(drop=True)
    out.insert(0, "bin", range(1, len(out) + 1))
    out["defaults"] = out["defaults"].astype("int64")
    out["default_rate"] = out["defaults"] / out["loans"]
    out["ci_low"], out["ci_high"] = wilson_interval(out["defaults"], out["loans"])
    return out


def pearson_ci(r: float, n: int, z: float = Z_95) -> tuple[float, float]:
    """Fisher-z confidence interval for a Pearson correlation."""
    if n <= 3 or not np.isfinite(r) or abs(r) >= 1:
        return np.nan, np.nan
    zr = np.arctanh(r)
    se = 1 / np.sqrt(n - 3)
    return float(np.tanh(zr - z * se)), float(np.tanh(zr + z * se))


def correlation_with_target(df: pd.DataFrame, columns: list[str],
                            target: str = TARGET) -> pd.DataFrame:
    """Pearson (point-biserial) and Spearman correlation of each column with the outcome.

    With a 0/1 outcome, Pearson r is the point-biserial correlation. Pairwise
    deletion: each row of the result uses the loans where that column is present.
    """
    rows = []
    for col in columns:
        d = df.loc[df[target].notna() & df[col].notna(), [col, target]]
        x, y = d[col].to_numpy("float64"), d[target].to_numpy("float64")
        r, p_r = stats.pearsonr(x, y)
        rho, p_rho = stats.spearmanr(x, y)
        lo, hi = pearson_ci(r, len(d))
        rows.append({"variable": col, "n": len(d), "pearson_r": float(r),
                     "pearson_ci_low": lo, "pearson_ci_high": hi, "pearson_p": float(p_r),
                     "spearman_rho": float(rho), "spearman_p": float(p_rho)})
    return pd.DataFrame(rows)


def correlation_matrix(df: pd.DataFrame, columns: list[str],
                       method: str = "spearman") -> pd.DataFrame:
    """Pairwise-complete correlation matrix (``pearson`` or ``spearman``)."""
    return df[columns].astype("float64").corr(method=method)
