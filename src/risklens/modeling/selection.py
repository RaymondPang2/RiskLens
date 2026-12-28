"""Candidate-model selection on validation results, by fixed written rules.

1. **Pool.** Configurations trained on all terms (the production population:
   the model must also score 60-month applications). The 36-month-only fits
   are a sensitivity analysis, and the dummy is the benchmark.
2. **Probability gate.** Validation log loss and Brier score must beat the
   no-information dummy (positive skill), and calibration-in-the-large (mean
   predicted PD minus observed validation default rate) must be within
   ``MAX_CALIBRATION_GAP``. This removes models whose probabilities could not
   be used as PDs without recalibration (in practice the weighted and
   undersampled variants).
3. **Discrimination.** Highest validation ROC-AUC among the models that pass.
4. **Ties.** Models within ``AUC_TIE`` of the best ROC-AUC are treated as
   equal; among them the lowest log loss wins.

Accuracy is not a criterion: the dummy classifier is about 85% accurate.
"""

from __future__ import annotations

import pandas as pd

MAX_CALIBRATION_GAP = 0.02
AUC_TIE = 0.001
BENCHMARK = "dummy"


def select_candidate(table: pd.DataFrame,
                     feature_set: str | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """Return (chosen row, pool with gate results), optionally for one feature set."""
    bench = table[(table["model"] == BENCHMARK) & (table["term"] == "all")]
    if len(bench) != 1:
        raise ValueError("exactly one all-terms dummy benchmark row is needed")
    bench = bench.iloc[0]
    pool = table[(table["term"] == "all") & (table["model"] != BENCHMARK)].copy()
    if feature_set is not None:
        pool = pool[pool["feature_set"] == feature_set]
    pool["log_loss_skill"] = 1 - pool["log_loss"] / bench["log_loss"]
    pool["brier_skill"] = 1 - pool["brier"] / bench["brier"]
    pool["calibrated"] = pool["calibration_gap"].abs() <= MAX_CALIBRATION_GAP
    pool["passes_gate"] = ((pool["log_loss_skill"] > 0) & (pool["brier_skill"] > 0)
                           & pool["calibrated"])
    passing = pool[pool["passes_gate"]]
    if passing.empty:
        raise ValueError("no configuration passes the probability gate")
    best_auc = passing["roc_auc"].max()
    contenders = passing[passing["roc_auc"] >= best_auc - AUC_TIE]
    chosen = contenders.sort_values(["log_loss", "roc_auc"], ascending=[True, False]).iloc[0]
    pool["contender"] = pool["config_id"].isin(contenders["config_id"])
    pool["selected"] = pool["config_id"] == chosen["config_id"]
    return chosen, pool.sort_values("roc_auc", ascending=False)
