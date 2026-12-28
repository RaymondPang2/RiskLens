"""Frozen decisions and guarded access to the held-out test split.

The test split can be read only after every model choice is frozen in
``reports/evaluation/frozen_decisions.json``: the model artifact (by SHA-256),
the calibration strategy, the classification threshold, the comparison
models and the evaluation plan. :func:`load_test_split` re-checks the
artifact hashes, and :func:`write_frozen` refuses to change a decision once
test results exist.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from risklens import config
from risklens.modeling.persistence import file_sha256
from risklens.preprocessing.target import TARGET

EVALUATION_DIR = config.PROJECT_ROOT / "reports" / "evaluation"
FROZEN_FILE = "frozen_decisions.json"
TEST_RESULTS_FILE = "test_metrics.csv"
TEST_WINDOW = (pd.Timestamp("2015-05-01"), pd.Timestamp("2015-09-01"))


def write_frozen(decisions: dict, directory: Path = EVALUATION_DIR) -> dict:
    """Store the decisions. Once test results exist they can only be re-confirmed."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / FROZEN_FILE
    decisions = json.loads(json.dumps(decisions))
    if path.exists() and (directory / TEST_RESULTS_FILE).exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["decisions"] != decisions:
            changed = sorted(k for k in set(old["decisions"]) | set(decisions)
                             if old["decisions"].get(k) != decisions.get(k))
            raise PermissionError(f"test results already exist; frozen decisions cannot change "
                                  f"(differs in {changed})")
        return old
    record = {"frozen_at": datetime.now().isoformat(timespec="seconds"), "decisions": decisions}
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def read_frozen(directory: Path = EVALUATION_DIR) -> dict:
    path = directory / FROZEN_FILE
    if not path.exists():
        raise PermissionError("freeze the model decisions first "
                              "(python scripts/evaluate_model.py --stage freeze)")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_artifacts(frozen: dict, model_dir: Path = config.MODEL_DIR) -> None:
    """Raise if any frozen artifact is missing or has changed."""
    for rel, sha in frozen["decisions"]["artifacts_sha256"].items():
        path = Path(model_dir) / rel
        if not path.exists() or file_sha256(path) != sha:
            raise PermissionError(f"{rel} is missing or differs from the frozen artifact")


def load_test_split(directory: Path = EVALUATION_DIR, data_dir: Path | None = None,
                    model_dir: Path = config.MODEL_DIR) -> pd.DataFrame:
    """The Phase 3 test split, available only after the decisions are frozen."""
    verify_artifacts(read_frozen(directory), model_dir)
    df = pd.read_parquet(Path(data_dir or config.PROCESSED_DATA_DIR) / "test.parquet")
    first, last = TEST_WINDOW
    if df["issue_d"].min() < first or df["issue_d"].max() > last:
        raise ValueError(f"test split contains loans outside {first:%Y-%m} to {last:%Y-%m}")
    if df[TARGET].isna().any():
        raise ValueError("test split contains loans without a final outcome")
    return df
