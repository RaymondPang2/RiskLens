"""Phase 3 build: PostgreSQL -> modelling population -> features -> splits -> pipeline.

``run_build`` does the work and returns a :class:`BuildResult` holding every
number the reports need; ``scripts/build_features.py`` writes the outputs.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sqlalchemy import Engine

from risklens.features.engineering import engineer_features
from risklens.features.registry import METADATA_COLUMNS
from risklens.features.selection import candidate_features, screen_features, to_feature_set
from risklens.preprocessing.cleaning import clean_records, standardize
from risklens.preprocessing.extract import snapshot_date, stream_loans
from risklens.preprocessing.pipeline import (
    FeatureSet,
    Winsorizer,
    build_preprocessor,
    build_scoring_pipeline,
)
from risklens.preprocessing.split import SplitSpec, chronological_split, split_summary
from risklens.preprocessing.target import (
    DEFAULT_MATURITY_BUFFER_MONTHS,
    TARGET,
    FunnelStep,
    merge_funnels,
    select_population,
)

logger = logging.getLogger(__name__)

ID_COLUMNS = ["id", "issue_d"]
SCORING_CHECK_ROWS = 2_000
DEFAULT_SPLIT = SplitSpec()


@dataclass
class BuildResult:
    snapshot: pd.Timestamp
    buffer_months: int
    split_spec: SplitSpec
    raw_rows: int
    population_funnel: list[FunnelStep]
    cleaning_funnel: list[FunnelStep]
    value_corrections: dict[str, int]
    splits: dict[str, pd.DataFrame]
    split_table: pd.DataFrame
    candidates: list[str]
    dropped: dict[str, str]
    feature_set: FeatureSet
    preprocessor: ColumnTransformer
    scoring_pipeline: object
    missing_table: pd.DataFrame
    outlier_table: pd.DataFrame
    transformed_shapes: dict[str, tuple[int, int]]
    transformed_nan: dict[str, int]
    scoring_check_max_abs_diff: float
    status_counts: dict[str, int]
    vintage_table: pd.DataFrame
    funded_equals_loan_share: float
    timings: dict[str, float] = field(default_factory=dict)


def _extract_population(engine: Engine, schema: str, snapshot: pd.Timestamp,
                        buffer_months: int, chunksize: int):
    funnels, parts, corrections, raw_sample = [], [], Counter(), []
    status_counts: Counter = Counter()
    raw_rows = 0
    for i, chunk in enumerate(stream_loans(engine, schema, chunksize=chunksize)):
        raw_rows += len(chunk)
        status_counts.update(chunk["loan_status"].value_counts().to_dict())
        pop, steps = select_population(chunk, snapshot, buffer_months)
        funnels.append(steps)
        if sum(len(r) for r in raw_sample) < SCORING_CHECK_ROWS:
            raw_sample.append(pop.head(SCORING_CHECK_ROWS))
        parts.append(standardize(pop, corrections))
        logger.info("chunk %d: %d rows read, %d in population (total read %d)",
                    i, len(chunk), len(pop), raw_rows)
    df = pd.concat(parts, ignore_index=True)
    sample = pd.concat(raw_sample, ignore_index=True)
    return df, merge_funnels(funnels), dict(corrections), raw_rows, dict(status_counts), sample


def _missing_table(splits: dict[str, pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        row = {"feature": col}
        for name, part in splits.items():
            row[f"missing_{name}"] = float(part[col].isna().mean()) if col in part else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _outlier_table(pre: ColumnTransformer, train: pd.DataFrame, fs: FeatureSet) -> pd.DataFrame:
    rows = []
    for name, cols, log in (("num", fs.numeric, False), ("log", fs.log_numeric, True)):
        if not cols:
            continue
        w: Winsorizer = pre.named_transformers_[name].named_steps["winsorize"]
        for j, col in enumerate(cols):
            x = train[col].astype("float64")
            lo, hi = w.lower_[j], w.upper_[j]
            if log:
                lo, hi = np.expm1(lo), np.expm1(hi)
            n = x.notna().sum()
            rows.append({
                "feature": col, "transform": "log1p" if log else "none",
                "train_min": float(x.min()), "clip_low": float(lo), "clip_high": float(hi),
                "train_max": float(x.max()),
                "share_clipped": float(((x < lo) | (x > hi)).sum() / n) if n else 0.0,
            })
    return pd.DataFrame(rows)


def run_build(engine: Engine, schema: str = "raw", split_spec: SplitSpec = DEFAULT_SPLIT,
              buffer_months: int = DEFAULT_MATURITY_BUFFER_MONTHS,
              chunksize: int = 100_000) -> BuildResult:
    timings: dict[str, float] = {}
    t0 = time.perf_counter()

    snapshot = snapshot_date(engine, schema)
    logger.info("snapshot month %s, maturity buffer %d months", f"{snapshot:%Y-%m}",
                buffer_months)
    df, pop_funnel, corrections, raw_rows, status_counts, raw_sample = _extract_population(
        engine, schema, snapshot, buffer_months, chunksize)
    timings["extract_and_standardize"] = time.perf_counter() - t0

    t = time.perf_counter()
    df, clean_funnel = clean_records(df)
    funded_share = float((df["funded_amnt"] == df["loan_amnt"]).mean())
    df = engineer_features(df)
    timings["clean_and_engineer"] = time.perf_counter() - t

    vintage = (df.assign(year=df["issue_d"].dt.year)
               .groupby(["year", "term_months"], observed=True)[TARGET]
               .agg(loans="size", default_rate="mean").reset_index())

    splits = chronological_split(df, split_spec)
    split_table = split_summary(splits, snapshot)

    candidates = candidate_features()
    kept, dropped = screen_features(splits["train"], candidates)
    fs = to_feature_set(kept)
    logger.info("%d candidates, %d kept, %d dropped by screening", len(candidates),
                len(kept), len(dropped))

    t = time.perf_counter()
    pre = build_preprocessor(fs, scale=True)
    pre.fit(splits["train"][fs.all])
    timings["fit_preprocessor"] = time.perf_counter() - t

    shapes, nans = {}, {}
    for name, part in splits.items():
        m = pre.transform(part[fs.all])
        shapes[name] = m.shape
        nans[name] = int(m.isna().sum().sum())
        del m

    scoring = build_scoring_pipeline(pre)
    ids = set(splits["train"]["id"])
    sample = raw_sample[raw_sample["id"].isin(ids)].drop(columns=[TARGET])
    eng_rows = splits["train"].set_index("id").loc[sample["id"], fs.all]
    a = scoring.transform(sample).to_numpy()
    b = pre.transform(eng_rows).to_numpy()
    scoring_diff = float(np.max(np.abs(a - b))) if len(sample) else float("nan")

    missing = _missing_table(splits, [c for c in candidates if c in df])
    outliers = _outlier_table(pre, splits["train"], fs)
    keep_cols = ID_COLUMNS + [TARGET] + list(METADATA_COLUMNS) + fs.all
    splits = {k: v[keep_cols].reset_index(drop=True) for k, v in splits.items()}
    timings["total"] = time.perf_counter() - t0

    return BuildResult(
        snapshot=snapshot, buffer_months=buffer_months, split_spec=split_spec,
        raw_rows=raw_rows, population_funnel=pop_funnel, cleaning_funnel=clean_funnel,
        value_corrections=corrections, splits=splits, split_table=split_table,
        candidates=candidates, dropped=dropped, feature_set=fs, preprocessor=pre,
        scoring_pipeline=scoring, missing_table=missing, outlier_table=outliers,
        transformed_shapes=shapes, transformed_nan=nans,
        scoring_check_max_abs_diff=scoring_diff, status_counts=status_counts,
        vintage_table=vintage, funded_equals_loan_share=funded_share, timings=timings,
    )
