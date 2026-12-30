"""Target-leakage prevention: post-origination data can never become a model input."""

import json

import numpy as np
import pandas as pd
import pytest
from sqlalchemy.dialects import postgresql

from risklens import config
from risklens.features.engineering import ENGINEERED_FEATURES, engineer_features
from risklens.features.registry import (
    CONVERSIONS,
    POST_ORIGINATION_COLUMNS,
    column_decisions,
    excluded_columns,
    extract_columns,
)
from risklens.features.selection import candidate_features, to_feature_set
from risklens.ingestion.schema import COLUMN_SPEC
from risklens.preprocessing.cleaning import standardize
from risklens.preprocessing.extract import select_sql
from risklens.preprocessing.target import TARGET

DICTIONARY = config.PROJECT_ROOT / "docs" / "data_dictionary.csv"


class _FakeEngine:
    dialect = postgresql.dialect()


def test_registry_covers_every_source_column_once():
    decisions = column_decisions()
    assert list(decisions) == list(COLUMN_SPEC)
    assert {d.decision for d in decisions.values()} <= {"candidate", "converted", "metadata",
                                                         "excluded"}


@pytest.mark.real_results
def test_dictionary_leakage_flags_are_all_excluded():
    dd = pd.read_csv(DICTIONARY)
    flagged = set(dd.loc[dd.leakage_risk.isin(["high", "target"]), "column"])
    assert len(flagged) == 39
    assert flagged <= set(excluded_columns())
    assert set(POST_ORIGINATION_COLUMNS) == set(dd.loc[dd.leakage_risk == "high", "column"])


def test_post_origination_columns_are_never_extracted():
    cols = extract_columns()
    assert not set(cols) & set(POST_ORIGINATION_COLUMNS)
    sql = select_sql(_FakeEngine(), "raw", cols)
    for col in POST_ORIGINATION_COLUMNS:
        assert f'"{col}"' not in sql and f" {col}" not in sql, col


@pytest.mark.parametrize("col", ["total_pymnt", "recoveries", "out_prncp", "last_pymnt_d",
                                 "next_pymnt_d", "last_fico_range_high", "debt_settlement_flag",
                                 "hardship_flag", "loan_status", "funded_amnt_inv"])
def test_named_leakage_columns_excluded(col):
    assert col in excluded_columns()
    assert col not in candidate_features()


def test_candidates_contain_no_excluded_or_target_columns():
    cands = set(candidate_features())
    assert not cands & set(excluded_columns())
    assert TARGET not in cands
    assert "issue_d" not in cands  # calendar time is a split key, not a feature


def test_engineered_inputs_are_origination_time_only():
    allowed_reference = {"issue_d"}  # used only as the "as of" date for credit history
    for spec in ENGINEERED_FEATURES:
        for col in spec.inputs:
            if col in allowed_reference:
                continue
            assert col in COLUMN_SPEC, col
            assert column_decisions()[col].decision in {"candidate", "converted"}, (spec.name, col)


def test_feature_build_runs_without_any_leakage_column():
    """Feature engineering works on the extracted columns alone, so it cannot
    depend on post-origination data."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: ["x"] * 3 if COLUMN_SPEC[c] == "text" else rng.uniform(1, 50, 3)
                       for c in extract_columns()})
    df["term"] = " 36 months"
    df["sub_grade"] = "B2"
    df["emp_length"] = "3 years"
    df["loan_status"] = "Fully Paid"
    for c in ("issue_d", "earliest_cr_line", "sec_app_earliest_cr_line"):
        df[c] = pd.Timestamp("2014-01-01")
    df["earliest_cr_line"] = pd.Timestamp("2004-01-01")
    out = engineer_features(standardize(df))
    assert not set(out.columns) & set(POST_ORIGINATION_COLUMNS)
    fs = to_feature_set([c for c in candidate_features() if c in out])
    assert not set(fs.all) & set(excluded_columns())


def test_converted_columns_are_origination_time():
    for raw in CONVERSIONS:
        assert column_decisions()[raw].decision == "converted"
        assert raw not in POST_ORIGINATION_COLUMNS


def test_saved_feature_set_has_no_leakage():
    path = config.MODEL_DIR / "feature_set.json"
    if not path.exists():
        pytest.skip("run scripts/build_features.py first")
    fs = json.loads(path.read_text(encoding="utf-8"))
    features = {c for group in fs.values() for c in group}
    assert features
    assert not features & set(excluded_columns())
    assert TARGET not in features and "id" not in features and "issue_d" not in features
