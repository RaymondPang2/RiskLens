"""Preprocessing pipeline: learned statistics come from training data only."""

import joblib
import numpy as np
import pandas as pd
import pytest

from risklens.preprocessing.pipeline import (
    FeatureSet,
    OriginationFeatureBuilder,
    Winsorizer,
    build_preprocessor,
    build_scoring_pipeline,
)

FS = FeatureSet(numeric=["x"], log_numeric=["amount"], binary=["flag"],
                categorical=["cat"])


def _data(n, seed, shift=0.0, cats=("a", "b")):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "x": rng.normal(10 + shift, 2, n),
        "amount": rng.lognormal(10 + shift, 1, n),
        "flag": rng.integers(0, 2, n),
        "cat": rng.choice(list(cats), n),
    })
    df.loc[df.sample(frac=0.1, random_state=seed).index, "x"] = np.nan
    return df


def test_winsorizer_learns_from_fit_data_only():
    train = pd.DataFrame({"v": np.arange(1000, dtype=float)})
    w = Winsorizer(0.01, 0.99).fit(train)
    test = pd.DataFrame({"v": [-1e9, 500.0, 1e9, np.nan]})
    out = w.transform(test)
    assert out[0, 0] == pytest.approx(np.quantile(train.v, 0.01))
    assert out[1, 0] == 500
    assert out[2, 0] == pytest.approx(np.quantile(train.v, 0.99))
    assert np.isnan(out[3, 0])
    assert list(w.get_feature_names_out()) == ["v"]


def test_statistics_are_fitted_on_train_only():
    train, test = _data(2000, 1), _data(2000, 2, shift=5.0)
    pre = build_preprocessor(FS).fit(train)
    num = pre.named_transformers_["num"]
    clipped = num.named_steps["winsorize"].transform(train[["x"]])
    assert num.named_steps["impute"].statistics_[0] == pytest.approx(np.nanmedian(clipped))
    # scaler mean is the train mean, far from the shifted test mean
    mean = num.named_steps["scale"].mean_[0]
    assert mean == pytest.approx(np.nanmean(np.where(np.isnan(clipped), np.nanmedian(clipped),
                                                     clipped)), rel=1e-6)
    assert abs(mean - test["x"].mean()) > 4
    # refitting on combined data would change the statistics: guard against that path
    pooled = build_preprocessor(FS).fit(pd.concat([train, test]))
    assert pooled.named_transformers_["num"].named_steps["scale"].mean_[0] != pytest.approx(mean)


def test_transform_output_is_complete_and_named():
    train, test = _data(500, 1), _data(200, 2)
    pre = build_preprocessor(FS).fit(train)
    out = pre.transform(test)
    assert isinstance(out, pd.DataFrame)
    assert not out.isna().any().any()
    assert "num__missingindicator_x" in out.columns
    assert {"cat__cat_a", "cat__cat_b", "bin__flag", "log__amount"} <= set(out.columns)


def test_unseen_category_does_not_fail():
    pre = build_preprocessor(FS).fit(_data(500, 1))
    out = pre.transform(_data(50, 2, cats=("a", "zzz_new")))
    assert len(out) == 50 and not out.isna().any().any()


def test_unscaled_variant_for_tree_models():
    pre = build_preprocessor(FS, scale=False).fit(_data(500, 1))
    assert "scale" not in pre.named_transformers_["num"].named_steps


def test_joblib_roundtrip(tmp_path):
    train, test = _data(500, 1), _data(100, 2)
    pre = build_preprocessor(FS).fit(train)
    joblib.dump(pre, tmp_path / "p.joblib")
    again = joblib.load(tmp_path / "p.joblib")
    pd.testing.assert_frame_equal(pre.transform(test), again.transform(test))


def test_feature_builder_is_stateless():
    b = OriginationFeatureBuilder()
    assert b.fit(pd.DataFrame({"a": [1]})) is b
    assert not [k for k in vars(b) if k.endswith("_")]


def test_scoring_pipeline_matches_two_step_path():
    from tests.test_cleaning import _raw

    rows = pd.DataFrame([_raw(id=i, annual_inc=40000.0 + 1000 * i, revol_bal=5000.0 * i,
                              inq_last_6mths=float(i % 3), delinq_2yrs=0.0, pub_rec=0.0,
                              open_acc=8.0, total_acc=20.0, pub_rec_bankruptcies=0.0,
                              mths_since_last_delinq=np.nan, mths_since_last_record=np.nan,
                              mths_since_last_major_derog=np.nan) for i in range(1, 40)])
    fs = FeatureSet(numeric=["loan_amnt", "loan_to_income", "credit_history_months"],
                    log_numeric=["annual_inc"], binary=["has_recent_inquiry"],
                    categorical=["home_ownership", "dti_band"])
    engineered = OriginationFeatureBuilder().transform(rows)
    pre = build_preprocessor(fs).fit(engineered)
    a = build_scoring_pipeline(pre).transform(rows)
    pd.testing.assert_frame_equal(a, pre.transform(engineered))
