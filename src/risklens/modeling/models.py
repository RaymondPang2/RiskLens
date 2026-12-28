"""Model specifications: estimators, search spaces and documentation.

Every model is a two-step pipeline: the Phase 3 ``ColumnTransformer``
(winsorizing, median imputation with missing indicators, optional scaling,
one-hot encoding) followed by the classifier. Because the preprocessor is a
pipeline step, cross-validation refits it on each training fold, and the
fitted pipeline maps engineered features straight to a default probability.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field

from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from risklens import config
from risklens.modeling.imbalance import STRATEGIES, UnderSampledClassifier, scale_pos_weight
from risklens.preprocessing.pipeline import FeatureSet, build_preprocessor

N_JOBS = os.cpu_count() or 1


@dataclass(frozen=True)
class ModelSpec:
    name: str
    label: str
    make: Callable[[int], object]  # seed -> unfitted estimator
    scale: bool  # standardize numeric inputs (linear models only)
    param_distributions: dict = field(default_factory=dict)
    n_iter: int = 0
    search_n_jobs: int = 1  # parallel CV fits; tree ensembles parallelize internally
    weighting: str = "class_weight"  # how class_weight strategy is applied
    methodology: str = ""
    hyperparameters: str = ""
    advantages: str = ""
    disadvantages: str = ""
    suitability: str = ""


def _logreg(seed: int):
    return LogisticRegression(alpha=1.0, max_iter=3000, solver="lbfgs", random_state=seed)


def _tree(seed: int):
    return DecisionTreeClassifier(random_state=seed)


def _forest(seed: int):
    return RandomForestClassifier(n_estimators=300, n_jobs=N_JOBS, random_state=seed)


def _xgb(seed: int):
    return XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=4,
                         tree_method="hist", objective="binary:logistic",
                         eval_metric="logloss", n_jobs=N_JOBS, random_state=seed)


def _dummy(seed: int):
    return DummyClassifier(strategy="prior")


SPECS: dict[str, ModelSpec] = {
    "dummy": ModelSpec(
        "dummy", "Dummy (prior)", _dummy, scale=False, weighting="none",
        methodology=(
            "Ignores every feature and predicts the training default rate for every loan "
            "(scikit-learn DummyClassifier, strategy='prior'). It is the no-information "
            "benchmark: ROC-AUC is 0.5 by construction, and its log loss and Brier score are "
            "the values any useful model must beat."),
        hyperparameters="None (strategy is fixed at 'prior').",
        advantages="Defines the floor; shows how misleading accuracy is under imbalance "
                   "(it is about 85% accurate while identifying no defaults).",
        disadvantages="No discrimination at all.",
        suitability="Benchmark only."),
    "logreg": ModelSpec(
        "logreg", "Logistic regression", _logreg, scale=True,
        param_distributions={"model__alpha": loguniform(1e-2, 1e4)},
        n_iter=10, search_n_jobs=3,
        methodology=(
            "Models the log-odds of default as a linear function of the standardized inputs "
            "and one-hot categories, fitted by L2-penalized maximum likelihood (lbfgs). The "
            "untuned baseline uses the default penalty (alpha = 1, i.e. C = 1); the tuned "
            "model searches the penalty strength. Non-linear effects enter only through the "
            "Phase 3 engineered features (DTI bands, flags, log amounts, ratios)."),
        hyperparameters="alpha (= 1/C): L2 penalty strength, log-uniform 0.01 to 10,000.",
        advantages=(
            "Transparent coefficients and odds ratios, the industry-standard scorecard form, "
            "stable over time, fast, and well calibrated when unweighted."),
        disadvantages=(
            "Additive and linear in the log-odds: interactions and thresholds must be "
            "engineered by hand; sensitive to correlated inputs for interpretation."),
        suitability=(
            "The regulatory and business benchmark for PD models; every more complex model "
            "has to justify itself against it.")),
    "tree": ModelSpec(
        "tree", "Decision tree", _tree, scale=False,
        param_distributions={
            "model__max_depth": randint(3, 21),
            "model__min_samples_leaf": [20, 50, 100, 200, 500, 1000, 2000, 5000],
            "model__criterion": ["gini", "entropy"],
            "model__max_features": [None, 0.5],
            "model__ccp_alpha": [0.0, 1e-5, 1e-4],
        },
        n_iter=20, search_n_jobs=6,
        methodology=(
            "Recursively splits the training loans on the feature and cut-point that most "
            "reduce impurity (Gini or entropy); a loan's probability is the default rate of "
            "its leaf. Depth, minimum leaf size and cost-complexity pruning control "
            "overfitting."),
        hyperparameters=(
            "max_depth 3-20; min_samples_leaf 20-5,000; criterion gini/entropy; "
            "max_features all or 50%; ccp_alpha 0, 1e-5, 1e-4."),
        advantages=(
            "Captures interactions and thresholds automatically; the rules are readable; "
            "no scaling needed."),
        disadvantages=(
            "High variance (small data changes give a different tree); probabilities take "
            "only as many values as there are leaves; usually the weakest discriminator."),
        suitability=(
            "Useful for policy rules and segmentation; rarely the final PD model on its "
            "own.")),
    "forest": ModelSpec(
        "forest", "Random forest", _forest, scale=False,
        param_distributions={
            "model__n_estimators": [200, 300, 400],
            "model__max_depth": [10, 14, 18, None],
            "model__min_samples_leaf": [10, 25, 50, 100, 200],
            "model__max_features": ["sqrt", 0.15, 0.25],
            "model__max_samples": [0.3, 0.5, 0.7],
        },
        n_iter=8, search_n_jobs=1,
        methodology=(
            "Averages many decision trees, each grown on a bootstrap sample of loans "
            "(max_samples of the training set) and choosing each split from a random subset "
            "of features. Averaging de-correlated trees reduces the variance of a single "
            "tree."),
        hyperparameters=(
            "n_estimators 200-400; max_depth 10/14/18/unlimited; min_samples_leaf 10-200; "
            "max_features sqrt/15%/25%; max_samples 30-70% per tree."),
        advantages=(
            "Robust to outliers and irrelevant features, captures non-linearity and "
            "interactions, little tuning needed, hard to overfit badly."),
        disadvantages=(
            "Large model files and slower scoring; probabilities tend to be pulled towards "
            "the middle (under-confident at the extremes); less transparent."),
        suitability=(
            "A strong non-linear challenger model; calibration should be checked before "
            "its probabilities are used for pricing or provisioning.")),
    "xgboost": ModelSpec(
        "xgboost", "XGBoost", _xgb, scale=False, weighting="scale_pos_weight",
        param_distributions={
            "model__n_estimators": randint(200, 1201),
            "model__learning_rate": loguniform(0.02, 0.2),
            "model__max_depth": randint(2, 8),
            "model__min_child_weight": loguniform(1, 100),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.4, 0.6),
            "model__reg_lambda": loguniform(0.1, 50),
        },
        n_iter=20, search_n_jobs=1,
        methodology=(
            "Gradient-boosted trees: shallow trees are added one at a time, each fitted to "
            "the gradient of the log loss of the current ensemble, with shrinkage "
            "(learning rate), row and column subsampling and L2 regularization of leaf "
            "weights. Histogram-based split finding (tree_method='hist')."),
        hyperparameters=(
            "n_estimators 200-1,200; learning_rate 0.02-0.2 (log); max_depth 2-7; "
            "min_child_weight 1-100 (log); subsample 0.6-1.0; colsample_bytree 0.4-1.0; "
            "reg_lambda 0.1-50 (log)."),
        advantages=(
            "Usually the most accurate model on tabular credit data; optimizes log loss "
            "directly, so unweighted probabilities are close to calibrated; handles "
            "non-linearity and interactions; fast with histogram splits."),
        disadvantages=(
            "Many interacting hyperparameters; can overfit without regularization; needs "
            "post-hoc explanation (SHAP, Phase 7) for adverse-action reasons."),
        suitability=(
            "The standard high-performance challenger for PD models, provided it is "
            "explained and monitored.")),
}

MODEL_NAMES = ("logreg", "tree", "forest", "xgboost")


def build_pipeline(model: str, features: FeatureSet, params: dict | None = None,
                   imbalance: str = "none", y=None, seed: int = config.RANDOM_SEED) -> Pipeline:
    """Unfitted preprocessing + classifier pipeline.

    ``params`` use pipeline names (``model__max_depth``). ``imbalance`` is one
    of :data:`~risklens.modeling.imbalance.STRATEGIES`; ``class_weight`` for
    XGBoost needs ``y`` to compute ``scale_pos_weight``.
    """
    if imbalance not in STRATEGIES:
        raise ValueError(f"unknown imbalance strategy {imbalance!r}")
    spec = SPECS[model]
    pipe = Pipeline([("preprocess", build_preprocessor(features, scale=spec.scale)),
                     ("model", spec.make(seed))])
    if params:
        pipe.set_params(**params)
    if imbalance == "class_weight":
        if spec.weighting == "scale_pos_weight":
            if y is None:
                raise ValueError("y is needed to compute scale_pos_weight")
            pipe.set_params(model__scale_pos_weight=scale_pos_weight(y))
        elif spec.weighting == "class_weight":
            pipe.set_params(model__class_weight="balanced")
        else:
            raise ValueError(f"{model} does not support weighting")
    elif imbalance == "undersample":
        pipe.steps[-1] = ("model", UnderSampledClassifier(pipe.steps[-1][1], ratio=1.0,
                                                          random_state=seed))
    return pipe


def classifier_params(pipe: Pipeline) -> dict:
    """Hyperparameters of the final step (unwrapping undersampling)."""
    est = pipe.named_steps["model"]
    if isinstance(est, UnderSampledClassifier):
        est = est.estimator
    return {k: v for k, v in est.get_params().items() if not callable(v)}
