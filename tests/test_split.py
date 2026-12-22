"""Chronological train / validation / test split."""

import pandas as pd
import pytest

from risklens.preprocessing.split import SplitSpec, assign_split, chronological_split, split_summary
from risklens.preprocessing.target import TARGET


def _loans():
    months = pd.date_range("2013-01-01", "2015-09-01", freq="MS")
    df = pd.DataFrame({"id": range(len(months)), "issue_d": months})
    df[TARGET] = (df.index % 5 == 0).astype("int8")
    df["term_months"] = 36.0
    return df


def test_boundaries_are_inclusive():
    s = pd.Series(pd.to_datetime(["2014-12-01", "2015-01-01", "2015-04-01", "2015-05-01"]))
    assert assign_split(s, SplitSpec("2014-12", "2015-04")).tolist() == \
        ["train", "validation", "validation", "test"]


def test_splits_partition_and_are_time_ordered():
    df = _loans()
    parts = chronological_split(df, SplitSpec("2014-12", "2015-04"))
    ids = [set(p["id"]) for p in parts.values()]
    assert sum(len(i) for i in ids) == len(df)
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert parts["train"].issue_d.max() < parts["validation"].issue_d.min()
    assert parts["validation"].issue_d.max() < parts["test"].issue_d.min()


def test_empty_split_is_an_error():
    with pytest.raises(ValueError, match="test split is empty"):
        chronological_split(_loans(), SplitSpec("2015-06", "2015-09"))


def test_spec_order_validated():
    with pytest.raises(ValueError):
        SplitSpec("2015-04", "2014-12").bounds()


def test_split_summary():
    parts = chronological_split(_loans(), SplitSpec("2014-12", "2015-04"))
    t = split_summary(parts, pd.Timestamp("2019-03-01")).set_index("split")
    assert t.loc["train", "first_issue"] == "2013-01"
    assert t.loc["test", "last_issue"] == "2015-09"
    assert t.loc["test", "min_months_observed"] == 42
    assert t.loc["test", "min_months_after_maturity"] == 6
    assert t["loans"].sum() == len(_loans())
    assert t["share"].sum() == pytest.approx(1)
