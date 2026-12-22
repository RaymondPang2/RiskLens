"""Phase 3: build the model-ready datasets and preprocessing pipeline.

Usage:
    python scripts/build_features.py [--schema raw] [--train-end 2014-12]
                                     [--validation-end 2015-04] [--buffer-months 6]

Reads raw.loans from PostgreSQL (origination-time columns only) and writes:

* data/processed/{train,validation,test}.parquet - cleaned, engineered features
  with target, id, issue_date and analysis metadata (git-ignored)
* models/preprocessor.joblib - ColumnTransformer fitted on the training split
* models/scoring_pipeline.joblib - raw application columns -> model matrix
* models/feature_set.json, models/preprocessing_metadata.json
* reports/data_quality_report.md, reports/profiling/data_quality.json
* docs/feature_dictionary.md, docs/feature_dictionary.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime

import joblib
import pandas as pd
import sklearn

from risklens import config
from risklens.preprocessing.build import run_build
from risklens.preprocessing.reporting import (
    column_decision_table,
    feature_dictionary,
    write_feature_dictionary,
    write_quality_report,
)
from risklens.preprocessing.split import SplitSpec
from risklens.preprocessing.target import DEFAULT_MATURITY_BUFFER_MONTHS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--schema", default=config.RAW_SCHEMA)
    parser.add_argument("--train-end", default=SplitSpec.train_end)
    parser.add_argument("--validation-end", default=SplitSpec.validation_end)
    parser.add_argument("--buffer-months", type=int, default=DEFAULT_MATURITY_BUFFER_MONTHS)
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()

    config.LOG_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(config.LOG_DIR / "build_features.log", encoding="utf-8")])
    log = logging.getLogger("build_features")

    spec = SplitSpec(args.train_end, args.validation_end)
    r = run_build(config.get_engine(), args.schema, spec, args.buffer_months, args.chunksize)

    root = config.PROJECT_ROOT
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in r.splits.items():
        path = config.PROCESSED_DATA_DIR / f"{name}.parquet"
        part.to_parquet(path, index=False, compression="zstd")
        log.info("wrote %s (%d rows, %.1f MB)", path, len(part), path.stat().st_size / 1e6)

    joblib.dump(r.preprocessor, config.MODEL_DIR / "preprocessor.joblib")
    joblib.dump(r.scoring_pipeline, config.MODEL_DIR / "scoring_pipeline.joblib")
    r.feature_set.to_json(config.MODEL_DIR / "feature_set.json")
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "fitted_on": "train",
        "train_rows": len(r.splits["train"]),
        "snapshot": f"{r.snapshot:%Y-%m-%d}",
        "maturity_buffer_months": r.buffer_months,
        "split_spec": {"train_end": spec.train_end, "validation_end": spec.validation_end},
        "output_columns": r.transformed_shapes["train"][1],
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "random_seed": config.RANDOM_SEED,
    }
    (config.MODEL_DIR / "preprocessing_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")

    dd = pd.read_csv(root / "docs" / "data_dictionary.csv")
    decisions = column_decision_table(r)
    fd = feature_dictionary(r, dd)
    write_feature_dictionary(r, fd, decisions, root / "docs" / "feature_dictionary.md",
                             root / "docs" / "feature_dictionary.csv")
    write_quality_report(r, decisions, root / "reports" / "data_quality_report.md",
                         root / "reports" / "profiling" / "data_quality.json")

    print(r.split_table.to_string(index=False))
    print(f"features: {len(r.feature_set.all)}  matrix columns: "
          f"{r.transformed_shapes['train'][1]}  scoring check diff: "
          f"{r.scoring_check_max_abs_diff:.3g}  total {r.timings['total']:.0f}s")
    ok = all(v == 0 for v in r.transformed_nan.values()) and r.scoring_check_max_abs_diff < 1e-6
    if not ok:
        log.error("pipeline verification failed: %s, diff %s", r.transformed_nan,
                  r.scoring_check_max_abs_diff)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
