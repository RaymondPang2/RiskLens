# Model Card: RiskLens Default Probability Model

| | |
|---|---|
| Model | XGBoost classifier with Platt-scaled probabilities (`models/final_model.joblib`, built by `scripts/evaluate_model.py`) |
| Output | Probability that a loan is eventually charged off or defaults, estimated at origination |
| Data | LendingClub accepted loans, public Kaggle dataset ([source and licence](data_source.md)) |
| Status | Educational project. Not validated for, or intended for, real lending decisions |
| Decisions frozen | 2026-12-27, before the test split was read |
| Details | [Performance](../reports/phase7_model_evaluation.md) · [Explainability](../reports/phase7_explainability.md) · [Model development](../reports/phase6_model_development.md) |

## Intended use

**Suitable for:** learning and demonstrating credit-risk modelling, comparing modelling methods, and exploring which origination-time characteristics are associated with default in this portfolio.

**Not suitable for:**

* approving, declining, pricing or limiting credit for real people
* giving applicants reasons for a decision
* scoring applicants in general, or loans from other lenders, countries or periods
* any claim of regulatory compliance, fairness or production readiness

## Method

| Step | Choice |
|---|---|
| Outcome | 1 = Charged Off or Default, 0 = Fully Paid. Only loans whose full term plus 6 months had passed by the 2019-03 snapshot are used |
| Inputs | 76 fields known at origination. Payment, recovery and other later data are excluded and tested for |
| Excluded on purpose | State and ZIP code (fair-lending proxy risk), identifiers, `grade` (its information enters through sub-grade) |
| Training data | 378,587 loans issued 2007-06 to 2014-12, 14.44% default |
| Tuning | Randomized search over three chronological folds inside the training data |
| Selection | Compared with logistic regression, decision tree and random forest on 80,176 validation loans (2015-01 to 04) |
| Calibration | Platt scaling, chosen and fitted on validation loans |
| Class imbalance | No weighting or resampling: neither improved ranking, and both distort probabilities |

**Hyperparameters:** 659 trees, depth 5, learning rate 0.0326, row sampling 0.603, column sampling 0.899, minimum child weight 2.33, L2 penalty 4.48.

## Verified performance

Test split: 114,159 loans issued 2015-05 to 2015-09, 14.83% default, all 36-month, used only for the final evaluation.

| Metric | Value | 95% interval |
|---|---|---|
| ROC-AUC | 0.7082 | 0.7039 to 0.7116 |
| PR-AUC | 0.2888 | 0.2832 to 0.2950 |
| KS | 0.3042 | 0.2978 to 0.3113 |
| Log loss | 0.3842 | 0.3808 to 0.3880 |
| Brier score | 0.1173 | 0.1160 to 0.1186 |
| Mean predicted PD / observed rate | 14.66% / 14.83% | |

For reference, on the same loans: logistic regression baseline ROC-AUC 0.6987, LendingClub's sub-grade alone 0.6810.

**At the illustrative 16.5% threshold:** precision 25.2%, recall 61.9%, specificity 68.1%, accuracy 67.2%. The threshold rests on invented costs (50% loss per default, 10% margin per good loan) and is not a recommended cut-off.

## Main drivers

By share of SHAP importance: LendingClub's sub-grade and interest rate (26%), recent credit seeking (14%), debt-to-income (7%), annual income (7%) and loan-to-income (6%). These describe how the model works. They are not causes of default.

A version without LendingClub's grade and rate reaches a test ROC-AUC of 0.6976.

## Known weaknesses

* **Low-income borrowers.** Below $30k income the ROC-AUC falls to 0.664, default is over-predicted by 1.5 points, and 67.9% of loans that were repaid would be flagged at the illustrative threshold, against 12.8% at $150k or more.
* **Riskiest grades.** Default is under-predicted by 1.9 points in grade E and 9.0 points in grade F (567 loans).
* **60-month loans.** The model accepts them, but neither validation nor test contains any, so that performance is unverified.
* **Moderate discrimination.** Many defaults are not predictable from origination data.

## Bias and ethical considerations

* The data hold only loans LendingClub approved. Rejected applicants are missing, and no correction is attempted.
* The strongest inputs encode LendingClub's past decisions, so any bias in those decisions can carry over.
* Protected characteristics are not in the data. Other inputs may act as proxies for them, and this cannot be tested here.
* Income, home ownership and employment length influence predictions and can be related to protected characteristics.

## Maintenance

There is no monitoring or retraining process. The data end with loans issued in 2015, and the model should be treated as out of date for any later period. Real use would require, at least, recent data, independent validation, fairness testing, legal review and monitoring.

## Reproducing the results

```bash
python scripts/train_models.py      # Phase 6 models
python scripts/evaluate_model.py    # freeze, test and explain
```

The database and Phase 3 datasets must be built first (see the README). Random seed 42. The frozen decisions are locked to the evaluated model files: if retraining gives different files, for example under other package versions, the evaluation script stops instead of overwriting these results. Model files are not committed. Their SHA-256 hashes are in [`frozen_decisions.json`](../reports/evaluation/frozen_decisions.json).
