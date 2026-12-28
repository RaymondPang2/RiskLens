"""Classification-threshold analysis under illustrative loss assumptions.

**Educational exercise, not a lending rule.** Predicted default at
``PD >= threshold`` is called "flagged". The costs below are round assumptions
chosen to show how the preferred threshold depends on economics. They are not
estimated from LendingClub cash flows (which are post-origination data that
this project does not use for modelling).

* Missed default (false negative): ``loss_rate`` x loan amount is lost, net of
  payments received before default and recoveries.
* Flagged good loan (false positive): ``margin_rate`` x loan amount of net
  interest margin is forgone.
* Correct decisions cost nothing, so the total is the regret relative to
  perfect foresight, reported per dollar originated.

If PDs are calibrated and unrelated to loan size, the cost-minimizing
threshold is ``margin / (margin + loss)``.

**Freezing rule**, written before the test split is read: the grid threshold
with the lowest validation cost in the ``base`` scenario.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from risklens.evaluation.metrics import confusion_rates, threshold_metrics

GRID = tuple(np.round(np.arange(0.02, 0.6001, 0.005), 3))


@dataclass(frozen=True)
class Scenario:
    name: str
    loss_rate: float
    margin_rate: float
    description: str

    @property
    def theoretical_threshold(self) -> float:
        return self.margin_rate / (self.margin_rate + self.loss_rate)


SCENARIOS = (
    Scenario("mild", 0.40, 0.12, "Mild losses, high margin: 40% of principal lost per default, "
                                 "12% net margin per good loan"),
    Scenario("base", 0.50, 0.10, "Base case: 50% of principal lost per default, 10% net margin "
                                 "per good loan"),
    Scenario("severe", 0.65, 0.08, "Severe losses, thin margin: 65% of principal lost per "
                                   "default, 8% net margin per good loan"),
)
BASE_SCENARIO = "base"
FREEZING_RULE = ("The grid threshold (2% to 60%, steps of 0.5 points) with the lowest validation "
                 "cost in the base scenario.")


def scenario_cost(y, p, amount, threshold: float, s: Scenario) -> dict[str, float]:
    """Cost of missed defaults and forgone margin per dollar originated."""
    y = np.asarray(y).astype(bool)
    amount = np.asarray(amount, dtype="float64")
    flagged = np.asarray(p) >= threshold
    total = amount.sum()
    fn = s.loss_rate * amount[y & ~flagged].sum() / total
    fp = s.margin_rate * amount[~y & flagged].sum() / total
    return {"missed_default_cost": float(fn), "forgone_margin_cost": float(fp),
            "total_cost": float(fn + fp)}


def threshold_table(y, p, amount, grid=GRID, scenarios=SCENARIOS) -> pd.DataFrame:
    """Classification metrics and scenario costs at every grid threshold."""
    rows = []
    for t in grid:
        m = threshold_metrics(y, p, t)
        rows.append({**m, **confusion_rates(m["tn"], m["fp"], m["fn"], m["tp"]),
                     **{f"cost_{s.name}": scenario_cost(y, p, amount, t, s)["total_cost"]
                        for s in scenarios}})
    return pd.DataFrame(rows)


def scenario_summary(y, p, amount, table: pd.DataFrame, scenarios=SCENARIOS) -> pd.DataFrame:
    """Best grid threshold per scenario against flagging nobody or everybody."""
    rows = []
    for s in scenarios:
        best = table.loc[table[f"cost_{s.name}"].idxmin()]
        none = scenario_cost(y, p, amount, np.inf, s)["total_cost"]
        every = scenario_cost(y, p, amount, -np.inf, s)["total_cost"]
        rows.append({"scenario": s.name, "loss_rate": s.loss_rate, "margin_rate": s.margin_rate,
                     "theoretical_threshold": s.theoretical_threshold,
                     "best_threshold": float(best.threshold),
                     "cost_at_best": float(best[f"cost_{s.name}"]), "cost_flag_none": none,
                     "cost_flag_all": every,
                     "saving_vs_flag_none": 1 - float(best[f"cost_{s.name}"]) / none,
                     "flagged_share": float(best.flagged_share), "recall": float(best.recall),
                     "precision": float(best.precision), "specificity": float(best.specificity),
                     "description": s.description})
    return pd.DataFrame(rows)


def choose_threshold(table: pd.DataFrame, scenario: str = BASE_SCENARIO) -> float:
    """The freezing rule: lowest validation cost in the base scenario."""
    return float(table.loc[table[f"cost_{scenario}"].idxmin(), "threshold"])
