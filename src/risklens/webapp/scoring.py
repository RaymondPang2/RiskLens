"""Score and explain one fictional borrower with the frozen Phase 7 model.

The model files are used exactly as frozen: their SHA-256 must match
``reports/evaluation/frozen_decisions.json`` before they are opened.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from risklens import config
from risklens.dashboard.labels import FINAL
from risklens.evaluation.calibration import CalibratedPipeline
from risklens.evaluation.holdout import read_frozen
from risklens.explainability.shap_values import Explanation, contribution_table, explain
from risklens.modeling.persistence import file_sha256
from risklens.webapp.borrower import model_features
from risklens.webapp.data import ArtifactError

INDEPENDENT = "candidate_model_independent"
#: Illustrative categories: unions of the fixed Phase 7 PD bands (upper bound excluded).
CATEGORIES = (("Lower", 0.0, 0.10), ("Moderate", 0.10, 0.20), ("Elevated", 0.20, 0.30),
              ("High", 0.30, 1.0))


def frozen_decisions() -> dict:
    try:
        return read_frozen(config.APP_ROOT / "reports" / "evaluation")["decisions"]
    except (PermissionError, ValueError, KeyError) as e:
        raise ArtifactError("reports/evaluation/frozen_decisions.json is missing or unreadable.") \
            from e


def load_frozen_model(name: str = FINAL, model_dir=None):
    """Load ``final_model`` or the independent model after checking its hash."""
    import joblib

    file = f"{name}.joblib"
    expected = frozen_decisions()["artifacts_sha256"].get(file)
    if model_dir is None:
        real = config.APP_ROOT == config.PROJECT_ROOT
        model_dir = config.MODEL_DIR if real else config.APP_ROOT / "models"
    path = model_dir / file
    if expected is None:
        raise ArtifactError(f"{file} is not one of the frozen models.")
    if not path.exists():
        raise ArtifactError(f"The model file models/{file} is not installed.")
    if file_sha256(path) != expected:
        raise ArtifactError(f"models/{file} is not the frozen, evaluated model, so it is not used.")
    try:
        return joblib.load(path)
    except Exception as e:  # unpickling fails in many ways under other package versions
        raise ArtifactError(f"models/{file} cannot be opened with the installed package versions "
                            f"({type(e).__name__}). Install app/requirements.txt.") from e


def feature_names(model) -> list[str]:
    return [str(c) for c in model.named_steps["preprocess"].feature_names_in_]


@dataclass
class Score:
    probability: float  # what the model reports: calibrated for the final model
    uncalibrated: float  # the same loan before Platt scaling
    log_odds: float  # raw model output, which the SHAP values add up to
    base_log_odds: float
    calibrated: bool
    contributions: pd.DataFrame  # feature, value, shap_value, running_output
    features: pd.DataFrame  # the single engineered row


def score(model, inputs: dict) -> Score:
    features = model_features(inputs)
    X = features[feature_names(model)]
    ex: Explanation = explain(model, X)
    if ex.space != "log-odds" or ex.additivity_error() > 1e-3:
        raise ArtifactError("The explanation does not add up to the model output.")
    calibrated = isinstance(model, CalibratedPipeline)
    raw_model = model.pipeline if calibrated else model
    return Score(probability=float(model.predict_proba(X)[0, 1]),
                 uncalibrated=float(raw_model.predict_proba(X)[0, 1]),
                 log_odds=float(ex.output[0]), base_log_odds=ex.base_value, calibrated=calibrated,
                 contributions=contribution_table(ex, 0), features=X)


def risk_category(probability: float) -> str:
    for name, low, high in CATEGORIES:
        if low <= probability < high or (high == 1.0 and probability == 1.0):
            return name
    raise ValueError(f"not a probability: {probability}")


def category_table(pd_bands: pd.DataFrame) -> pd.DataFrame:
    """Test loans and observed default rate in each category, from the Phase 7 PD bands."""
    upper = pd_bands["band"].str.extract(r"(\d+)%")[0].astype(float) / 100
    rows = []
    for name, low, high in CATEGORIES:
        part = pd_bands[(upper > low) & (upper <= high)] if high < 1 else \
            pd_bands[(upper > low) | pd_bands["band"].str.endswith("+")]
        rows.append({"category": name, "low": low, "high": high, "loans": int(part.loans.sum()),
                     "defaults": int(part.defaults.sum()),
                     "observed_rate": part.defaults.sum() / part.loans.sum()})
    return pd.DataFrame(rows)


def imputed_inputs(model, X: pd.DataFrame) -> pd.DataFrame:
    """Model inputs that are blank, with the training median the pipeline uses instead."""
    rows = []
    for name, transformer, columns in model.named_steps["preprocess"].transformers_:
        if name not in ("num", "log"):
            continue
        medians = transformer.named_steps["impute"].statistics_
        for column, median in zip(columns, medians):
            if pd.isna(X[column].iloc[0]):
                rows.append({"feature": column,
                             "median": float(np.expm1(median) if name == "log" else median)})
    return pd.DataFrame(rows, columns=["feature", "median"])
