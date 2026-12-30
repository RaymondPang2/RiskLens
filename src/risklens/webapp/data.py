"""Read-only access to everything the app shows: small committed tables, no database.

Metrics come from the committed Phase 4, 5, 6 and 7 result files under
``reports/``. Tables that those phases did not publish are in ``app/data/``,
written by ``scripts/build_app_data.py``. No file here holds a loan record.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from risklens import config
from risklens.dashboard.labels import MODEL_LABELS

APP_DATA_DIR = config.PROJECT_ROOT / "app" / "data"

#: Every table the app reads: name -> path under ``config.APP_ROOT``.
TABLES = {
    "kpis": "reports/analytics/01_portfolio_kpis.csv",
    "monthly": "reports/analytics/04_origination_monthly.csv",
    "exposure": "reports/analytics/16_exposure_by_segment.csv",
    "cube": "app/data/portfolio_cube.csv",
    "risk_bands": "app/data/risk_bands.csv",
    "tests": "reports/statistics/hypothesis_tests.csv",
    "odds_ratios": "reports/statistics/logit_odds_ratios.csv",
    "test_metrics": "reports/evaluation/test_metrics.csv",
    "model_comparison": "reports/evaluation/model_comparison.csv",
    "model_differences": "reports/evaluation/model_differences.csv",
    "reliability": "reports/evaluation/test_reliability.csv",
    "pd_bands": "reports/evaluation/test_pd_bands.csv",
    "segments": "reports/evaluation/test_segments.csv",
    "threshold_table": "reports/evaluation/threshold_table.csv",
    "validation_models": "reports/modeling/validation_metrics.csv",
    "curves": "app/data/model_curves.csv",
    "importance_full": "reports/explainability/shap_importance_full.csv",
    "importance_independent": "reports/explainability/shap_importance_independent.csv",
    "concepts_full": "reports/explainability/shap_concepts_full.csv",
    "concepts_independent": "reports/explainability/shap_concepts_independent.csv",
    "shap_distribution": "app/data/shap_distribution.csv",
    "shap_dependence": "app/data/shap_dependence.csv",
    "input_ranges": "app/data/input_ranges.csv",
    "sub_grade_rates": "app/data/sub_grade_rates.csv",
}


class ArtifactError(RuntimeError):
    """A file the app needs is missing, unreadable or not the verified version."""


def load_table(name: str, root: Path | None = None) -> pd.DataFrame:
    path = Path(root or config.APP_ROOT) / TABLES[name]
    try:
        # "None" is a band label (no delinquencies), so only empty cells are missing
        return pd.read_csv(path, keep_default_na=False, na_values=["", "nan"])
    except FileNotFoundError as e:
        raise ArtifactError(f"The file {TABLES[name]} is missing.") from e
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise ArtifactError(f"The file {TABLES[name]} cannot be read.") from e


def frozen_metrics(root: Path | None = None) -> pd.Series:
    """Phase 7 test metrics at the frozen threshold."""
    return load_table("test_metrics", root).set_index("threshold_name").loc["frozen"]


def comparison(split: str = "test", root: Path | None = None) -> pd.DataFrame:
    """Phase 7 comparison models on one split, in display order, with labels."""
    t = load_table("model_comparison", root)
    t = t[t["split"] == split].set_index("model").loc[list(MODEL_LABELS)].reset_index()
    return t.assign(label=t["model"].map(MODEL_LABELS))


def manifest(root: Path | None = None) -> dict:
    path = Path(root or config.APP_ROOT) / "app" / "data" / "manifest.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as e:
        raise ArtifactError("The file app/data/manifest.json is missing or unreadable.") from e


def is_synthetic(root: Path | None = None) -> bool:
    """True when the installed tables describe invented loans. The data say so themselves, so the
    pages cannot show synthetic numbers without the label."""
    return bool(manifest(root).get("synthetic", False))


def real_results() -> dict | None:
    """Summary metrics of the real-data evaluation, quoted by the synthetic demo."""
    path = config.APP_ROOT / "real_results.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ------------------------------------------------------------------ portfolio cube

CUBE_KEYS = ("issue_year", "grade", "term_months", "purpose")
POOLED = "pooled"


def filter_cube(cube: pd.DataFrame, **selected: list) -> pd.DataFrame:
    """Keep the selected members of each dimension; an empty selection keeps all."""
    for key, members in selected.items():
        if key not in CUBE_KEYS:
            raise KeyError(key)
        if members:
            cube = cube[cube[key].isin(members)]
    return cube


def totals(cube: pd.DataFrame) -> dict[str, float]:
    """KPIs of a filtered cube. Rates are NaN when there is nothing to divide by."""
    s = cube[["loans", "amount", "mature_loans", "defaults"]].sum()
    return {"loans": int(s.loans), "amount": float(s.amount),
            "avg_amount": s.amount / s.loans if s.loans else float("nan"),
            "mature_loans": int(s.mature_loans), "defaults": int(s.defaults),
            "default_rate": s.defaults / s.mature_loans if s.mature_loans else float("nan")}


def by_group(cube: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Loans, amount and the mature-cohort default rate (with Wilson 95% CI) per group."""
    from risklens.analytics.metrics import wilson_interval

    g = cube.groupby(by, sort=True)[["loans", "amount", "mature_loans", "defaults"]].sum()
    g["default_rate"] = (g.defaults / g.mature_loans).where(g.mature_loans > 0)
    g["ci_low"], g["ci_high"] = wilson_interval(g.defaults, g.mature_loans)
    return g.reset_index()
