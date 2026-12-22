# Preprocessing and Feature Engineering (Phase 3)

Turns `raw.loans` (PostgreSQL) into leakage-free, chronologically split, model-ready datasets and a reusable scikit-learn preprocessing pipeline.

Code: `src/risklens/preprocessing/` (target, extraction, cleaning, splitting, pipeline, build) and `src/risklens/features/` (column registry, engineering, screening). Entry point: `scripts/build_features.py`.

Generated outputs: [reports/data_quality_report.md](../reports/data_quality_report.md) (all counts) · [docs/feature_dictionary.md](feature_dictionary.md) (every feature and every source-column decision) · [notebooks/03_preprocessing_feature_engineering.ipynb](../notebooks/03_preprocessing_feature_engineering.ipynb) (walkthrough with charts).

## Reproduction

```bash
python scripts/build_features.py          # ~2 min; needs raw.loans from Phase 2
python scripts/make_phase3_notebook.py    # regenerate the notebook source (optional)
jupyter nbconvert --to notebook --execute --inplace notebooks/03_preprocessing_feature_engineering.ipynb
```

Options: `--train-end 2014-12 --validation-end 2015-04 --buffer-months 6`. The build has no random steps, so reruns produce the same datasets.

## Flow

```
raw.loans (2,260,668) ──► stream 100k-row chunks, origination-time columns only
        │                  (post-origination columns are never selected)
        ▼
  target + population rules per chunk ─► standardize() per chunk (types, units, invalid values -> NaN)
        │
        ▼
  record cleaning (duplicates, critical fields, impossible / inconsistent terms)
        │
        ▼
  engineer_features()  (deterministic, row-wise)
        │
        ▼
  chronological split by issue_d ─► train | validation | test
        │
        ▼
  screen candidates on TRAIN ─► fit ColumnTransformer on TRAIN ─► verify on all splits
        │
        ▼
  data/processed/*.parquet · models/preprocessor.joblib · models/scoring_pipeline.joblib · reports
```

## 1. Target definition

| `loan_status` | `default` |
|---|---|
| Fully Paid | 0 |
| Charged Off | 1 |
| Default (121+ days past due, not yet charged off) | 1 |
| Current, In Grace Period, Late (16-30 days), Late (31-120 days) | excluded: unresolved |
| Does not meet the credit policy. Status: Fully Paid / Charged Off | excluded: retired credit policy |

An unknown status raises an error instead of being silently mislabelled.

### Inclusion and exclusion criteria (in order)

1. **Credit policy.** Exclude the 2,749 "Does not meet the credit policy" loans (2007-2010). They were approved under a policy LendingClub later retired, so they are not the population the model will score.
2. **Maturity (selection-bias control).** `loan_status` is a snapshot taken in **2019-03**, the latest month with any recorded payment. Filtering on resolved status alone would bias recent cohorts: a 2017 loan is resolved only if it prepaid or defaulted early, while its future defaults still show `Current`. We keep a loan only if **its full contractual term plus a 6-month buffer** had elapsed by the snapshot. LendingClub charges off at about 150 days past due, so a loan that stops paying near maturity needs about 5 more months to resolve. This keeps 36-month loans issued up to **2015-09** and 60-month loans up to **2013-09**. Every included loan has had its whole life plus the buffer to reach a final status.
3. **Resolution.** Within matured cohorts, 6 loans were still unresolved (Current: 4, Late 31-120: 2) and are excluded. That this count is near zero confirms the buffer is long enough. Without the buffer, the 2016-03 36-month cohort alone would contain 5,746 unresolved loans (13%).

Result: **573,005** loans, default rate 14.6%.

## 2. Data cleaning

Counts for every step are in the data quality report.

**Record-level** (`clean_records`; removed rows are counted):

| Rule | Removed |
|---|---|
| Duplicate loan id | 0 |
| Missing critical field (id, issue date, amount, term, rate, installment) | 0 |
| Impossible terms (amount, installment or rate <= 0; term not 36/60) | 0 |
| Installment more than 5% off the amortization formula for the funded amount, rate and term | 83 |

For the other 572,922 loans the installment matches the formula to within 0.03% (99.9th percentile). The 83 exceptions include a cluster with a 6.00% rate on B- to D-grade loans, which looks like terms changed after origination. Their recorded rate and installment do not describe the loan as it was originated, so they are removed. Final dataset: **572,922** loans.

**Value-level** (`standardize`; row-wise, learns nothing, also used at scoring time):

* Dates: `Mon-YYYY` months to timestamps (first of month).
* Percentages to fractions: `int_rate`, `dti`, `revol_util`, `bc_util`, `pct_tl_nvr_dlq`, `percent_bc_gt_75` and the joint/secondary equivalents (13.56 becomes 0.1356).
* `term` to `term_months`; `sub_grade` to ordinal `sub_grade_num` (A1 = 1 to G5 = 35); `emp_length` to years (0-10); FICO range to its midpoint `fico_score`.
* Categories: text trimmed, blanks become missing; `home_ownership` NONE/ANY become OTHER; verification status and application type use snake_case.
* Invalid values become missing (and are imputed later): `annual_inc <= 0`, `dti` outside 0-100%, `earliest_cr_line` after the issue date, and any negative count or amount. None of these occur in the modelling population. The rules stay in place for new data, as the Phase 2 profile found `dti = -1` and `999` and `annual_inc = 0` in later vintages.

**Outliers.** Extreme but possible values (incomes up to $8.9M, revolving utilization up to 892% after limit cuts) are not deleted, because deletion would discard real borrowers. Inside the pipeline every numeric feature is **winsorized to the 0.5th-99.5th percentiles of the training split**. Sixteen heavy-tailed amounts in the registry are `log1p`-transformed first; 12 of them survive screening. The thresholds and clipped shares per feature are in the report.

## 3. Target leakage prevention

All 151 source columns have exactly one decision in `src/risklens/features/registry.py`. A test checks the registry against the leakage flags of the Phase 2 data dictionary.

| Decision | Columns |
|---|---|
| Excluded: post-origination (payments, recoveries, outstanding principal, last/next payment dates, later credit pulls and FICO, hardship, settlement, `pymnt_plan`) | 38 |
| Excluded: target (`loan_status`), split key (`issue_d`), identifiers (`id`, `member_id`, `url`) | 5 |
| Excluded: not known at application (`funded_amnt_inv`, set by investors during listing) | 1 |
| Excluded: free text (`desc`, `title`, `emp_title`) | 3 |
| Excluded: fair-lending proxy (`zip_code`), redundant (`funded_amnt`), constant (`policy_code`) | 3 |
| Excluded by screening on the training split (> 50% missing or constant) | 37 |
| Metadata only, not a model input (`grade`, `addr_state`) | 2 |
| Model input, converted (`term`, `sub_grade`, `emp_length`, `fico_range_low/high`, `earliest_cr_line`) | 6 |
| Model input, as cleaned | 56 |

Leakage controls:

* **The 38 post-origination columns are never read from PostgreSQL.** The extraction `SELECT` lists only allowed columns. The single exception is one aggregate, `max(last_pymnt_d)`, which dates the snapshot.
* Engineered features use only origination-time inputs. `issue_d` serves only as the as-of date for credit-history length.
* Every learned step (screening, winsorizing quantiles, imputation medians, scaling, category levels) is fitted on the training split only.
* `grade`, `sub_grade` and `int_rate` are legitimate origination-time inputs, but they encode LendingClub's own risk model. `sub_grade_num` and `int_rate` are inputs; `grade` is kept only for segmentation. Phase 6 should compare models with and without them.
* `addr_state` and `zip_code` are geographic and can proxy for protected characteristics, so they are excluded from the model. `addr_state` stays in the datasets for portfolio analysis.

## 4. Engineered features

| Feature | Formula | Reasoning |
|---|---|---|
| `loan_to_income` | loan_amnt / annual_inc | Size of the obligation relative to repayment capacity; the same loan is a much larger burden on a low income. |
| `installment_to_income` | installment / (annual_inc / 12) | Monthly payment shock: share of gross monthly income this loan takes. Reflects rate and term, unlike `loan_to_income`. |
| `dti_incl_loan` | dti + installment_to_income | LendingClub's DTI excludes the new loan; adding its payment gives the debt burden the borrower actually has to service (back-end DTI). |
| `dti_band` | <10%, 10-20%, 20-30%, 30%+, missing | Fixed underwriting bands, not learned from the data. Lets linear models capture non-linear DTI risk and matches how policy and reports segment borrowers. |
| `credit_history_months` | issue_d - earliest_cr_line | Longer history means more evidence of repayment behaviour; thin files carry more uncertainty. Measured at origination. |
| `revol_bal_to_income` | revol_bal / annual_inc | Card debt relative to earnings (utilization is relative to limits, not income). |
| `high_revol_util_flag` | revol_util >= 75% | Risk rises sharply near the limit (liquidity constraint). Same threshold as the bureau attribute `percent_bc_gt_75`. |
| `has_recent_inquiry` | inq_last_6mths > 0 | Active credit seeking; new obligations may not yet show on the file. |
| `many_recent_inquiries_flag` | inq_last_6mths >= 3 | Credit shopping under stress or declines elsewhere; the effect sits in the tail. |
| `ever_delinquent_flag` | mths_since_last_delinq present or delinq_2yrs > 0 | Past delinquency is a leading predictor. Missing months-since means no delinquency on file, so the missingness itself carries information. Both sources are used because 1,287 loans report `delinq_2yrs > 0` with months-since missing. |
| `recent_delinq_flag` | mths_since_last_delinq <= 12 | A recent delinquency points to ongoing payment trouble, not a resolved past one. |
| `delinq_2yrs_flag` | delinq_2yrs > 0 | Presence flag; the count is very skewed. |
| `public_record_flag` | pub_rec > 0 or mths_since_last_record present | Derogatory public records (judgments, liens, bankruptcies). |
| `bankruptcy_flag` | pub_rec_bankruptcies > 0 | The most severe public record; assessed separately in policy. |
| `major_derog_flag` | mths_since_last_major_derog present | Any 90+ day rating on file. Keeps the signal of a column that is 80% missing. |
| `open_to_total_acc_ratio` | open_acc / total_acc | Rapid recent credit expansion versus a seasoned file. |

Ratios with a zero or missing denominator are missing, never infinite. On the training split every ratio feature shows a monotone default-rate gradient across deciles. For example, the `dti_incl_loan` deciles run from 9.4% to 21.1% default (see the notebook). Whether they add information beyond grade is a Phase 5-6 question.

## 5. Preprocessing pipeline

`build_preprocessor(feature_set, scale=True)` builds a `ColumnTransformer` that outputs a pandas DataFrame:

| Group | Columns | Steps |
|---|---|---|
| `num` | 50 numeric | `Winsorizer(0.005, 0.995)` -> `SimpleImputer(median, add_indicator=True)` -> `StandardScaler` |
| `log` | 12 heavy-tailed amounts | `log1p` -> `Winsorizer` -> `SimpleImputer(median, add_indicator=True)` -> `StandardScaler` |
| `bin` | 9 flags | `SimpleImputer(most_frequent)` (flags are never missing) |
| `cat` | 5 categoricals | `SimpleImputer('missing')` -> `OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=0.1%)` |

76 input features become **137 model-matrix columns**, with no missing values in any split after transformation. Use `scale=False` for tree models. Unseen categories at scoring time map to the infrequent column and do not raise an error.

Saved artifacts (git-ignored, rebuilt by the script):

* `models/preprocessor.joblib`: the ColumnTransformer, fitted on the training split; input is the processed parquet columns.
* `models/scoring_pipeline.joblib`: `OriginationFeatureBuilder` (stateless `standardize` + `engineer_features`) followed by the fitted preprocessor; input is raw application fields as stored in `raw.loans`. The build checks that this path gives exactly the same matrix as the two-step path (maximum absolute difference 0).
* `models/feature_set.json`, `models/preprocessing_metadata.json` (snapshot, split bounds, library versions).

## 6. Chronological splits

| Split | Issue months | Loans | Share | Default rate | 60-month share |
|---|---|---|---|---|---|
| Train | 2007-06 to 2014-12 | 378,587 | 66.1% | 14.44% | 11.4% |
| Validation | 2015-01 to 2015-04 | 80,176 | 14.0% | 15.04% | 0.0% |
| Test | 2015-05 to 2015-09 | 114,159 | 19.9% | 14.83% | 0.0% |

* The splits are partitioned by origination month, so no loan appears in two splits and every validation and test loan was originated after every training loan.
* Observation periods are comparable: every loan in every split was observed for at least its full term plus 6 months (minimum months after maturity: 6 / 11 / 6).
* The test split is saved separately and used only for final evaluation in Phase 7. The notebook's feature exploration uses the training split only.

## Known limitations

* **No 60-month loans in validation or test.** No 60-month cohort after 2013-09 has matured, so out-of-time evaluation covers 36-month loans only, and 60-month behaviour is learned from training data. The alternative, labelling immature 60-month loans by their status at the snapshot, would bring back the selection bias described above.
* **Bureau attributes missing before 2012.** About 18% of training loans (2007-2012 vintages) lack most bureau aggregates because LendingClub did not collect them yet. Median imputation with missing indicators keeps these loans usable; validation and test are almost fully populated.
* **Approved loans only.** No reject inference: the model learns default among applicants LendingClub approved.
* **Drift.** The 36-month default rate rises from 12.3% (2013) to 14.9% (2015). Chronological splits expose this drift on purpose.
