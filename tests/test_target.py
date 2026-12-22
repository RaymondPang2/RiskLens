"""Target definition and modelling-population rules."""

import pandas as pd
import pytest

from risklens.preprocessing.target import (
    KNOWN_STATUSES,
    TARGET,
    is_matured,
    map_target,
    merge_funnels,
    months_between,
    parse_term,
    select_population,
)

SNAPSHOT = pd.Timestamp("2019-03-01")


def test_map_target_values():
    s = pd.Series(["Fully Paid", "Charged Off", "Default", "Current", "In Grace Period",
                   "Late (16-30 days)", "Late (31-120 days)",
                   "Does not meet the credit policy. Status:Fully Paid"])
    assert map_target(s).tolist() == [0, 1, 1, pd.NA, pd.NA, pd.NA, pd.NA, pd.NA]


def test_all_statuses_in_data_are_known():
    observed = {"Fully Paid", "Current", "Charged Off", "Late (31-120 days)", "In Grace Period",
                "Late (16-30 days)", "Does not meet the credit policy. Status:Fully Paid",
                "Does not meet the credit policy. Status:Charged Off", "Default"}
    assert observed <= KNOWN_STATUSES


@pytest.mark.parametrize("bad", ["Paid Off", "charged off", None])
def test_unknown_or_missing_status_raises(bad):
    with pytest.raises(ValueError):
        map_target(pd.Series(["Fully Paid", bad]))


def test_parse_term():
    assert parse_term(pd.Series([" 36 months", "60 months", "12 weeks", None])).tolist()[:2] == [36, 60]
    assert parse_term(pd.Series(["12 weeks"])).isna().all()


def test_months_between():
    s = pd.Series(pd.to_datetime(["2015-09-01", "2016-03-01"]))
    assert months_between(s, SNAPSHOT).tolist() == [42, 36]


@pytest.mark.parametrize("issue,term,buffer,expected", [
    ("2015-09-01", 36, 6, True),    # exactly term + buffer
    ("2015-10-01", 36, 6, False),   # one month short
    ("2013-09-01", 60, 6, True),
    ("2013-10-01", 60, 6, False),
    ("2016-03-01", 36, 0, True),    # no buffer: due date equals snapshot
])
def test_is_matured_boundaries(issue, term, buffer, expected):
    r = is_matured(pd.Series(pd.to_datetime([issue])), pd.Series([term]), SNAPSHOT, buffer)
    assert bool(r.iloc[0]) is expected


def _loans():
    return pd.DataFrame({
        "id": [1, 2, 3, 4, 5, 6, 7],
        "issue_d": pd.to_datetime(["2014-01-01", "2014-01-01", "2014-01-01", "2016-06-01",
                                   "2014-01-01", "2010-01-01", "2013-01-01"]),
        "term": [" 36 months"] * 6 + [" 60 months"],
        "loan_status": ["Fully Paid", "Charged Off", "Current", "Fully Paid",
                        "Late (31-120 days)", "Does not meet the credit policy. Status:Fully Paid",
                        "Default"],
    })


def test_select_population_rules_and_funnel():
    out, steps = select_population(_loans(), SNAPSHOT, buffer_months=6)
    assert out["id"].tolist() == [1, 2, 7]
    assert out[TARGET].tolist() == [0, 1, 1]
    assert [(s.rows_before, s.rows_after) for s in steps] == [(7, 6), (6, 5), (5, 3)]
    assert "Current: 1" in steps[2].detail and "Late (31-120 days): 1" in steps[2].detail


def test_immature_resolved_loans_are_excluded():
    """A recent loan that already paid off early must not enter the population:
    keeping it would bias recent cohorts toward early payoffs."""
    out, _ = select_population(_loans(), SNAPSHOT, buffer_months=6)
    assert 4 not in out["id"].tolist()


def test_merge_funnels_sums_chunks():
    df = _loans()
    _, a = select_population(df.iloc[:4], SNAPSHOT)
    _, b = select_population(df.iloc[4:], SNAPSHOT)
    _, whole = select_population(df, SNAPSHOT)
    merged = merge_funnels([a, b])
    assert [(s.rows_before, s.rows_after) for s in merged] == \
           [(s.rows_before, s.rows_after) for s in whole]
    assert merged[2].detail == "Current: 1, Late (31-120 days): 1"
