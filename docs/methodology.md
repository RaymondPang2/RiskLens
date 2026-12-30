# Methodology

How RiskLens turns raw loans into a tested default model. Figures describe the project's real-data work on LendingClub loans.

## 1. Who counts, and what a default is

A loan is a **default** if it ended charged off (or 121+ days late), and not a default if it was fully paid.

The source is a snapshot: a loan issued last year still shows "Current" even if it will fail later. Counting it as repaid would understate risk, and keeping only finished loans would overstate it, because early endings are not typical. RiskLens keeps a loan only if its full term plus six months had passed by the snapshot. That leaves **572,922 of 2,260,668 loans**. Default rates use only these; volume uses all loans.

## 2. Leakage

The file also records what happened after each loan was issued: payments, recoveries, later credit scores. A model that sees them looks excellent and is useless for a new application. A registry gives every one of the 151 columns a decision, the 38 later columns are never read from the database, and tests enforce both. State and ZIP code are left out too, since they can stand in for protected characteristics.

## 3. Features

The model has 76 inputs, of which 16 are engineered: for example loan-to-income, debt-to-income including the new loan, and length of credit history. Extreme values are capped, large amounts are put on a log scale, and missing values get the median plus a marker. Every such number is learned from training data only.

## 4. Splits in time order

| Split | Issued | Loans | Used for |
|---|---|---|---|
| Training | 2007-06 to 2014-12 | 378,587 | Statistics, fitting, tuning |
| Validation | 2015-01 to 2015-04 | 80,176 | Choosing model, calibration and threshold |
| Test | 2015-05 to 2015-09 | 114,159 | One final evaluation |

A random split would let the model learn from loans issued after the ones it is judged on. Cross-validation folds are in time order for the same reason.

## 5. Statistical tests

Seven questions, such as "do borrowers who default have higher debt-to-income ratios?", are answered with 16 tests: Welch's t, Mann-Whitney U, chi-square, two-proportion z, a trend test, and Cochran-Mantel-Haenszel for comparisons within grade and year. Holm's method corrects for running many tests.

With almost 380,000 loans, even trivial differences are statistically significant. A finding is called **material** only if default rates also differ by at least 2 percentage points. All 16 tests are significant; 12 are material. A logistic regression then estimates each association with the other characteristics held fixed.

These are associations in approved loans, not causes.

## 6. Models

Logistic regression, a decision tree, a random forest and XGBoost were tuned on the same time-ordered folds. Each was built twice, with and without LendingClub's own grade and interest rate, to show how much the model leans on the lender's judgement. The rules for picking a winner were written before the results. XGBoost ranked first on validation.

Class weighting and undersampling were tested for the 15% / 85% class imbalance. They did not improve ranking, and they inflated the predicted probabilities, so the final model uses neither.

## 7. Calibration and threshold

A probability is calibrated if, among loans rated 20%, about 20% default. Platt scaling, a two-parameter correction, was fitted on validation loans and passed a rule fixed in advance. The example threshold (flag at 16.5% or more) minimizes cost under **invented** losses and margins. It is an illustration, not a lending rule.

## 8. Final evaluation

Model, calibration and threshold were frozen in a file with the model's hash before the test loans were read.

| Test metric | Final model | Logistic regression |
|---|---|---|
| ROC-AUC (95% interval) | 0.7082 (0.7039 to 0.7116) | 0.6987 |
| PR-AUC | 0.2888 | 0.2772 |
| Log loss | 0.3842 | 0.3897 |
| Brier score | 0.1173 | 0.1187 |

At the example threshold the model finds 61.9% of defaults, and 25.2% of flagged loans default. Average predicted risk is 14.66% against 14.83% observed.

## 9. Explanations

SHAP splits each prediction into one contribution per input, measured in log-odds before calibration. The contributions add up to the model's raw score, which the tests check. They explain the model, not why people default.

## 10. Limitations

* Only approved loans are in the data, so nothing here describes rejected applicants.
* Validation and test contain 36-month loans only. Predictions for 60-month loans are unverified.
* The model ranks less well for incomes below $30,000 and under-predicts risk in grades E and F.
* Its strongest inputs are the lender's own grade and price, so past bias can carry over. The data hold no protected characteristics, so fairness cannot be tested.
* Nine months of 2015 are not evidence about other periods, economies or lenders.
* It has had no legal, regulatory or independent review and must not be used for credit decisions.
