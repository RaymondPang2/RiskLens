# RiskLens – Project Status

Tracks progress across all ten phases. Items are marked complete only once they are implemented and verified.

**Legend:** ✅ Complete · 🔄 In progress · ⏳ Not started

| # | Phase | Status |
|---|---|---|
| 1 | GitHub repository and project setup | ✅ Complete |
| 2 | LendingClub dataset acquisition and PostgreSQL ingestion | ✅ Complete |
| 3 | Data preprocessing and feature engineering | ✅ Complete |
| 4 | Advanced SQL analytics and exploratory data analysis | ✅ Complete |
| 5 | Statistical analysis and hypothesis testing | ✅ Complete |
| 6 | Machine learning model development | ✅ Complete |
| 7 | Model evaluation and SHAP explainability | ✅ Complete |
| 8 | Power BI dashboard | ✅ Complete |
| 9 | Streamlit prediction application | ✅ Complete (local, not deployed) |
| 10 | Testing, documentation, and deployment | 🔄 Local work complete; not published or deployed |

---

## Phase 1 – GitHub Repository and Project Setup ✅

- [x] Verify Git and GitHub CLI installation and authentication
- [x] Create local project directory
- [x] Create public GitHub repository and connect the remote
- [x] Set up a modular directory structure (data, notebooks, sql, src, dashboards, app, reports, tests)
- [x] Create a Python virtual environment and `requirements.txt`
- [x] Write README with objectives, architecture, tech stack, and roadmap
- [x] Add `.gitignore` and `.env.example`
- [x] Add an environment-based config module (`src/risklens/config.py`)
- [x] Add smoke tests for the project skeleton (`tests/test_project_setup.py`)
- [x] Make the initial commit and push to GitHub

## Phase 2 – Dataset Acquisition and PostgreSQL Ingestion ✅

- [x] Identify and verify the source: Kaggle `wordsforthewise/lending-club` v3, CC0 on Kaggle; provenance, licence caveat and checksums in `docs/data_source.md`
- [x] Download the full accepted-loans file (2007-06 to 2018-12) into `data/raw/` (git-ignored); `scripts/download_data.py` reproduces and verifies it
- [x] Fetch the official LendingClub data dictionary (`data/external/LCDataDictionary.xlsx`)
- [x] Install PostgreSQL 17.12 locally; create role `risklens_app` (least privilege) and database `risklens` (`scripts/setup_database.py`)
- [x] Connect through `.env` + SQLAlchemy + psycopg2, with no credentials in code
- [x] Profile the full file: 2,260,701 rows × 151 columns, 0 duplicates, 33 non-loan footer rows (`reports/data_profile.md`)
- [x] Generate a data dictionary with descriptions, types, missingness and leakage flags (38 high-risk fields) (`docs/data_dictionary.md`)
- [x] Design a layered schema (`raw`, plus reserved `clean` and `analytics`) with PK, NOT NULL, CHECK and FK constraints and indexes (`sql/schema/`)
- [x] Build a chunked ETL pipeline with COPY bulk load, idempotent upsert, rejected-record capture, run audit and logging (`src/risklens/ingestion/`)
- [x] Load 2,260,668 loans in 735 s; a rerun inserted 0 rows
- [x] Reconcile the database against the source: 8/8 checks pass (`reports/ingestion_validation.md`)
- [x] Add tests: 27 total (unit tests plus PostgreSQL integration tests on an isolated schema)
- [x] Document the schema and ingestion (`docs/database_schema.md`, `docs/ingestion.md`)

**Known limitations**

- `loan_status` is a snapshot at end-2018. 38.9% of loans are still `Current`, so recent vintages have no final outcome. Target definition is a Phase 3 decision.
- Kaggle lists CC0, but the data originates from LendingClub, whose later download terms are not CC0. The data is not redistributed here.
- Load throughput halves as the table grows (default PostgreSQL memory settings). This is acceptable at this size but not tuned.
- Validation is structural. Values such as `dti = 999` or `annual_inc = 0` are loaded as published and flagged for Phase 3.

## Phase 3 – Preprocessing and Feature Engineering ✅

- [x] Verify Phase 2: `raw.loans` holds 2,260,668 loans; 2 successful ingestion runs; 27/27 existing tests pass
- [x] Define the target: `default = 1` for Charged Off or Default, `0` for Fully Paid. Unknown statuses raise an error (`preprocessing/target.py`)
- [x] Control selection bias: keep cohorts whose full term + 6 months had elapsed by the 2019-03 snapshot (36-month to 2015-09, 60-month to 2013-09); exclude the 2,749 "does not meet credit policy" loans and the 6 loans still unresolved after maturity
- [x] Cleaning with counts before and after every step; value standardization (dates, percentages to fractions, term, grade, employment length, FICO, categories); invalid values set to missing; 83 records with an installment inconsistent with their loan terms removed. Final dataset: 572,922 loans
- [x] Outliers kept and winsorized at train-fitted 0.5/99.5% quantiles; heavy-tailed amounts log-transformed
- [x] Leakage prevention: a registry records a decision for all 151 columns; the 38 post-origination columns are never read from PostgreSQL; tests check the registry against the Phase 2 data dictionary
- [x] 16 engineered features (loan-to-income, installment-to-income, DTI including the new loan, DTI bands, credit history length, revolving-balance-to-income, high utilization, inquiry flags, delinquency, public record, bankruptcy and derogatory flags, open-to-total accounts), each with documented reasoning
- [x] Reusable scikit-learn components: `ColumnTransformer` (winsorize, impute + missing indicators, scale, one-hot), custom `Winsorizer`, stateless `OriginationFeatureBuilder`, raw-input scoring pipeline; all fitted on the training split only
- [x] Chronological splits by issue month: train 2007-06 to 2014-12 (378,587; 14.44% default), validation 2015-01 to 2015-04 (80,176; 15.04%), test 2015-05 to 2015-09 (114,159; 14.83%); no overlap, every loan observed for at least term + 6 months
- [x] Outputs: parquet splits in `data/processed/`, `models/preprocessor.joblib`, `models/scoring_pipeline.joblib`, feature dictionary (`docs/feature_dictionary.md`/`.csv`), data quality report (`reports/data_quality_report.md`), decisions document (`docs/preprocessing.md`), executed notebook (`notebooks/03_preprocessing_feature_engineering.ipynb`)
- [x] Tests: 97 in total (70 new) covering target definitions, maturity boundaries, cleaning rules, feature formulas, leakage prevention, train-only fitting, and splits

**Results:** 76 model input features (56 source, 4 converted, 16 engineered), which become 137 model-matrix columns after encoding; 87 of 151 source columns excluded. Full build: about 2 minutes.

**Known limitations**

- Validation and test contain only 36-month loans, because no 60-month cohort after 2013-09 has matured. 60-month behaviour is learned from training data only and cannot be evaluated out of time.
- About 18% of training loans (2007-2012) lack bureau aggregates that LendingClub did not collect yet. They are imputed, with missing indicators.
- Five `mths_since_*` columns are dropped (more than 50% missing). Their main information is kept through delinquency, record and derogatory flags.
- Accepted loans only (no reject inference). `grade`, `sub_grade` and `int_rate` encode LendingClub's own risk model; Phase 6 should compare models with and without them.

## Phase 4 – SQL Analytics and EDA ✅

- [x] Verify Phase 3: 97/97 existing tests pass; `raw.loans` holds 2,260,668 loans
- [x] Build an `analytics` schema (`sql/analytics/ddl/`): Wilson CI functions, reference tables (`dim_state` with Census regions, `dim_purpose`, `dim_band`), the materialized view `loan_base`, and 9 reporting views for Power BI. The build is idempotent and takes about 3 minutes (`scripts/run_analytics.py`)
- [x] Re-implement the Phase 3 population in SQL. `is_eligible` selects exactly the same 572,922 loan ids, and `default_flag` is NULL for unresolved loans, so they are never counted as non-defaults
- [x] 20 analytical queries (`sql/analytics/queries/`) using joins (including non-equi range joins), CTEs, window functions, correlated and scalar subqueries, `CASE`, aggregates with `FILTER`, ranking, rolling averages, `generate_series` calendars, percentage calculations and grade-mix standardization
- [x] Answer the portfolio questions: origination trends, default by purpose, grade, income, DTI and loan amount, 36- vs 60-month loans, vintage cohorts and exposure concentration. Full-portfolio and mature-cohort statistics are kept separate in every query
- [x] EDA notebook (`notebooks/04_sql_analytics_eda.ipynb`, executed): Part A descriptive portfolio analysis from SQL; Part B model-oriented EDA on the **training split only** (validation and test not read). 16 figures in `reports/figures/p4_*.png`
- [x] Business metrics with population, numerator, denominator and method (`docs/business_metrics.md`); analytics layer documentation (`docs/analytics_layer.md`)
- [x] Findings report with evidence, business significance and limitations for 9 findings, plus 6 recommendations (`reports/phase4_findings.md`)
- [x] SQL vs independent pandas validation: 94/94 checks pass (`reports/analytics_validation.md`)
- [x] Tests: 128 in total (31 new), covering bands (and SQL/Python agreement), Wilson intervals (vs statsmodels), denominators, grade adjustment, concentration indices, population flags, query-file rules, and SQL integration on synthetic loans with hand-known outcomes plus production-layer reconciliation

**Key results** (observational; see the findings report)

| Metric | Value |
|---|---|
| Full portfolio | 2,260,668 loans, $34.02 bn originated, average $15,047, average rate 13.09%, average DTI 18.57% |
| Eligible mature cohort | 572,922 loans (25.3%), 83,668 defaults, **14.60%** default rate (95% CI 14.51-14.70%) |
| Default rate by grade | A 5.5% to G 37.1% |
| 60- vs 36-month (same issue months) | 25.2% vs 12.5%; 1.3-1.5 times within every grade |
| 36-month vintages | 9.9% (2010) to 14.9% (2015), also grade-adjusted |
| Concentration | Debt consolidation + credit card refinancing 83.3% of amount; CA 14.1%; top 10 states 59% |

**Known limitations**

- Default rates exist only for 36-month loans issued up to 2015-09 and 60-month loans up to 2013-09: 21.9% of originated amount. Later vintages are described by volume and unresolved share only.
- Accepted loans only. Segment default rates reflect LendingClub's underwriting selection (for example, verified-income loans default more, probably because riskier applications were verified).
- Grade adjustment (direct standardization) controls for grade mix only. Every comparison remains observational; formal tests are left to Phase 5.
- Wilson intervals describe sampling precision, not selection or model uncertainty.
- `out_prncp` (post-origination) is used only to describe snapshot exposure in the analytics layer. The modelling pipeline still never reads it.

## Phase 5 – Statistical Analysis and Hypothesis Testing ✅

- [x] Verify Phase 4: 128/128 existing tests pass, ruff clean, analytics outputs and Phase 3 splits present
- [x] Reusable modules in `src/risklens/statistics/`: `descriptive` (mean, median, variance, SD, quartiles, IQR, skewness, conditional default rates with Wilson CIs, quantile rates, Pearson/Spearman with Fisher-z CIs), `hypothesis` (Welch t, Mann-Whitney U, chi-square, two-proportion z, linear-by-linear trend, Cochran-Mantel-Haenszel, Holm/BH correction, minimum detectable difference), `inference` (logistic regression with issue-month clustered SEs, odds ratios, VIF/GVIF, marginal effects), `research` (the seven research questions)
- [x] Seven research questions answered with 16 primary tests, each with H0/H1, rationale for the test, assumption checks, sample sizes, statistic, p-value, Holm and BH adjusted p-values, effect size with 95% CI, a default-rate gap with 95% CI and a plain-language interpretation; post-hoc families (14 purposes, 6 adjacent grades) corrected within family
- [x] Practical significance separated from statistical significance: materiality threshold of 2 percentage points fixed in advance; detectable difference at training size is 0.32 pp
- [x] Comparable cohorts for the term question: issue months 2010-05 to 2013-09 (both terms issued and matured), plus CMH within 28 grade x issue-year strata
- [x] Logistic regression for inference (statsmodels): three nested models (borrower characteristics; + grade; + interest rate), adjusted odds ratios with 95% CIs, average marginal effects, VIF/GVIF, likelihood-ratio comparison
- [x] Data integrity: training split only (the loader refuses other files and loans after 2014-12); origination-time columns only (tested against the Phase 3 registry); no `addr_state`/`zip_code`; selection bias documented
- [x] Outputs: `reports/statistics/` (32 CSV tables, generated `hypothesis_tests.md`, manifest), written report `reports/phase5_statistical_analysis.md`, executed notebook `notebooks/05_statistical_analysis.ipynb`, 10 figures `reports/figures/p5_*.png`
- [x] Tests: 164 in total (36 new) checking each statistic against hand formulas or SciPy/statsmodels references (Welch df and CI, AUC by brute force, z vs chi-square, Holm/BH values, CMH under confounding, VIF vs statsmodels, logit recovering simulated odds ratios), plus data-integrity tests

**Key results** (training split, 378,587 loans, 14.44% default; associations, not causes)

| Question | Result | Material? |
|---|---|---|
| Q1 DTI | Mean 18.23% vs 16.60% (d = 0.21); top vs bottom quartile +6.56 pp | Yes |
| Q2 Purpose | V = 0.061; small business 24.9% vs car 10.8% | Yes |
| Q3 Grade | 5.57% (A) to 36.93% (G); V = 0.195; trend z = -120.1 | Yes |
| Q4 Income | Geometric mean ratio 0.884 (d = -0.23); top vs bottom quartile -7.68 pp | Yes |
| Q5 Revolving utilization | d = 0.17; top vs bottom quartile +5.55 pp; adjusted OR 0.999 with grade | Univariate only |
| Q6 Delinquency | +0.69 pp (h = 0.02); adjusted OR 0.996 | No |
| Q7 Term | 25.21% vs 12.55% same issue months; MH OR 1.54 within grade x year | Yes |

All 16 primary tests are significant after Holm correction; 12 are material. Adjusted odds ratios (model A): 60-month term 2.25, per doubling of income 0.69, per 10 pp DTI 1.17, per \$10k loan amount 1.26, per 20 FICO points 0.80, per inquiry 1.17. Adding grade raises McFadden R² from 0.0555 to 0.0634 but leaves DTI, income and loan amount effects nearly unchanged.

**Known limitations**

- Accepted loans only: the results describe LendingClub's approved population (DTI capped at 40%, FICO floor), with range restriction and possible reversal of associations (past delinquency). No reject inference.
- Observational: adjusted odds ratios are associations conditional on measured characteristics, not causal effects.
- Training vintages 2007-2014 only; 60-month loans 2010-05 to 2013-09 only.
- Univariate tests treat loans as independent; only the regression clusters by issue month.
- The 2 pp materiality threshold and Cohen's labels are conventions.

## Phase 6 – Machine Learning Model Development ✅

- [x] Guarded data access: modelling code reads train and validation only; `load_split` refuses the test split
- [x] Baselines: dummy classifier and untuned logistic regression
- [x] Logistic regression, decision tree, random forest and XGBoost, tuned by randomized search on three expanding-window chronological folds, each on the full and the independent feature set
- [x] Class-imbalance experiments: none, class weighting and 1:1 undersampling for all four models
- [x] 36-month-only training sensitivity for all four models and both feature sets
- [x] Candidate selection by rules written before the results; paired bootstrap comparisons (500 resamples)
- [x] Saved pipelines with SHA-256 hashes and metadata in `models/` (git-ignored); every one reloads and reproduces its reported validation metrics
- [x] Outputs: `reports/modeling/`, `reports/phase6_model_development.md`, executed `notebooks/06_model_training.ipynb`, 8 figures `reports/figures/p6_*.png`
- [x] Tests: 205 in total (41 new)

**Key results** (validation split, 80,176 loans, 15.04% default)

| Model | ROC-AUC full | ROC-AUC independent | Log loss full |
|---|---|---|---|
| XGBoost (selected) | 0.7005 | 0.6915 | 0.3910 |
| Random forest | 0.6919 | 0.6797 | 0.3943 |
| Logistic regression | 0.6913 | 0.6800 | 0.3952 |
| Decision tree | 0.6710 | 0.6433 | 0.4008 |
| Dummy | 0.5000 | | 0.4236 |

**Run history.** The first full training run (2026-12-26) was cut off by a Windows shutdown during tuning and saved nothing. The complete run is from 2026-12-27. Tuning now checkpoints after each search.

**Known limitations:** accepted loans only; validation holds four months of 36-month loans; searches of 8 to 20 draws; validation metrics are slightly optimistic for the selected model.

## Phase 7 – Model Evaluation and SHAP Explainability ✅

- [x] Verify Phase 6: the full training run had been cut off by a shutdown, so it was rerun and committed before this phase; all 11 saved models reproduce their reported validation metrics
- [x] Freeze model, calibration, threshold, comparison models and evaluation plan on validation data (`reports/evaluation/frozen_decisions.json`); the test loader requires that record and checks model hashes
- [x] Final test evaluation with bootstrap confidence intervals, compared with validation, both logistic baselines, the independent model, the dummy and LendingClub's own sub-grade
- [x] Calibration: Platt and isotonic compared on later validation months; Platt adopted; distortion from weighting and undersampling measured
- [x] Threshold analysis under three illustrative cost scenarios
- [x] Performance by income, loan amount, purpose, grade and issue month; drift (PSI)
- [x] SHAP: global importance, beeswarm, dependence, three individual waterfalls; compared with gain, permutation and logistic regression, for the full and independent models
- [x] Outputs: `reports/phase7_model_evaluation.md`, `reports/phase7_explainability.md`, `docs/model_card.md`, `reports/evaluation/`, `reports/explainability/`, executed `notebooks/07_model_evaluation_explainability.ipynb`, 19 figures `reports/figures/p7_*.png`
- [x] Tests: 243 in total (38 new)

**Key results** (test split, 114,159 loans issued 2015-05 to 2015-09, 14.83% default)

| Metric | Value |
|---|---|
| ROC-AUC (95% CI) | 0.7082 (0.7039 to 0.7116); validation 0.7004 |
| PR-AUC / KS | 0.2888 / 0.3042 |
| Log loss / Brier | 0.3842 / 0.1173 |
| Mean predicted PD vs observed | 14.66% vs 14.83% |
| At PD of 16.5% or more | accuracy 67.2%, precision 25.2%, recall 61.9%, F1 0.358 |
| Gain over logistic regression baseline | +0.0095 ROC-AUC (0.0077 to 0.0114) |

**Known limitations**

- Validation and test contain 36-month loans only: 60-month predictions are unverified.
- Weaker for borrowers below $30k income (ROC-AUC 0.664; 67.9% of repaid loans flagged at the illustrative threshold); under-predicts grades E and F.
- Accepted loans only, nine months of 2015, and inputs that encode LendingClub's past decisions. Fairness cannot be tested with these data.
- The threshold uses assumed costs. No claim of regulatory compliance or production readiness.

## Phase 8 – Power BI Dashboard ✅

- [x] Verify Phases 1-7: 243/243 tests pass, commits are on `origin/main`, and the frozen model reproduces every Phase 7 test metric exactly
- [x] Star schema in SQL (`04_star_schema.sql`): two facts, shared dimensions, date dimension, new borrower bands
- [x] Phase 7 results loaded into PostgreSQL after hash and metric checks (`scripts/load_dashboard_data.py`)
- [x] Power BI project written as text (`dashboards/powerbi/RiskLens.pbip`): 20 tables, 24 relationships, 37 DAX measures, four pages, theme. It parses with Microsoft's model library and validates against Microsoft's report schemas
- [x] Star schema checked against Phase 4, Phase 7 and pandas: 6 population rules and 24 checks pass (`reports/dashboard_validation.md`)
- [x] DAX, data model and setup documentation; privacy and redistribution review
- [x] Tests: 261 in total (18 new)
- [x] Project opened in Power BI Desktop 2.161 and all 2,260,668 loans loaded
- [x] DAX validated in the open model: all 37 measures are covered by 24 checks against Phase 4, Phase 7 and pandas; 24 relationships are active, many-to-one and single-direction, with 0 unmatched fact rows
- [x] Interactions tested in Desktop: five slicers, slicer sync across the first three pages, cross-filtering, drill-down on four charts and tooltips. Filtered cards matched PostgreSQL
- [x] All four pages reviewed; clipped, truncated and over-rounded labels fixed
- [x] Dashboard screenshots added to the README

**Resolved in Phase 10:** three real loans (without ids) appeared in the Phase 7 waterfall charts. They were replaced by invented borrowers, but remain in the Git history.

## Phase 9 – Streamlit Prediction Application ✅

- [x] Verify Phases 1-8: 261/261 existing tests pass, commits are on `origin/main`, the frozen model reproduces every Phase 7 test metric exactly, and `validate_dashboard.py --dax` passes on the open Power BI model (all 37 measures covered, no failed check). The four Power BI pages were reviewed in Phase 8 and not reviewed again
- [x] Correct the Phase 7 explainability report: the published SHAP values use the trees' own training counts as reference, not the 500-loan background (that was the stability check). No value changed
- [x] Six pages in `app/`, logic in `src/risklens/webapp/`: portfolio overview, credit risk analytics, default prediction, model performance, explainable AI, about
- [x] Aggregate tables in `app/data/` (`scripts/build_app_data.py`), at least 10 loans per outcome or amount, reconciled with Phase 4 and Phase 7. The app needs no database and never loads the 2.26M loans
- [x] Predictions from the unchanged, hash-checked Phase 7 model through the Phase 3 feature code; three invented borrower profiles; 36-month loans only; missing values disclosed; no approve or reject advice
- [x] Checked against 400 real validation loans: the same probability for 398, at most 0.0028 apart for the other two (computed payment one cent off)
- [x] Tests: 312 in total (51 new), including automated runs of every page; Ruff clean
- [x] Browser check of all six pages on desktop and phone widths: navigation, filters, resets, tooltips, profiles and invalid inputs. Fixed on the way: truncated labels, clipped axis titles, and an out-of-range input that left the old estimate on screen
- [x] Run from a clean copy with only `app/requirements.txt`, no database driver, `.env` or datasets: all six pages load without errors
- [x] Documentation (`docs/streamlit_app.md`) with a redistribution review, and screenshots in the README

**Example estimates** (invented borrowers, 36-month loans)

| Profile | Final model | Without LendingClub's grade and rate |
|---|---|---|
| Established homeowner | 1.9% | 1.3% |
| Mid-career renter | 15.0% | 11.8% |
| Stretched borrower | 50.6% | 49.3% |

**Open decisions** on real loans in the Git history, model files for a host and LendingClub's terms were taken up in Phase 10: see [the review](docs/privacy_licensing_review.md).

## Phase 10 – Testing, Documentation, and Deployment 🔄

Local work is complete. Publishing and deploying wait for the owner's approval.

- [x] Verify Phases 1-9: 312/312 existing tests passed before any change; `raw.loans` holds 2,260,668 loans and 572,922 are eligible; the frozen model reproduces a test ROC-AUC of 0.7082; the star schema passes its 6 rules and 24 SQL checks. The 37 DAX measures were **not** queried again (Power BI Desktop was closed); the recorded validation from Phases 8 and 9 stands
- [x] Privacy, licensing and security review (`docs/privacy_licensing_review.md`): no credentials, loan file, dataset, `.pbix` or model was ever committed. The right to redistribute the data could not be established
- [x] Three real loans replaced by the invented borrowers in the Phase 7 examples (`evaluate_model.py --stage profiles`). No model, metric or decision changed
- [x] Payment rounding corrected: the app now rounds up to the cent, as LendingClub did. On 80,176 validation loans, 5 estimates still differ instead of 337
- [x] App: model libraries load on demand, so the first page appears in 3.0 s instead of 5.6 s; clearer texts; source link; developer notes removed
- [x] Synthetic demo (`scripts/build_demo.py`, `demo/`): invented loans through the real code, labeled on every page
- [x] Showcase exporter with an allowlist and a scan (`scripts/export_showcase.py`)
- [x] CI workflow: linter, tests and an app smoke test. Its steps pass in clean copies on Windows. **It has not run on GitHub yet**
- [x] Tests: 328 in total (16 new), none skipped; Ruff clean. In a clean environment without data, models or database: 294 pass and 34 skip; in the exported showcase: 267 pass and 48 skip
- [x] Browser check of all six pages in both modes: profiles, filters, reset and refused inputs
- [x] README, architecture, methodology, deployment guide, interview guide with resume bullets
- [x] Empty leftovers removed: `config/`, `src/risklens/utils/`, `.gitkeep` files in folders with content
- [ ] Approve and publish `RiskLens-Showcase`
- [ ] Approve and deploy the public app, then test it in a fresh browser session
- [ ] Decide on this repository. It has been **public** since 2026-12-21, although earlier notes assumed it was private. The three real loans (no ids) remain in its Git history

---

## Change Log

| Date | Phase | Summary |
|---|---|---|
| 2026-12-20 | 1 | Repository scaffold, environment, documentation, and initial commit |
| 2026-12-20 | 2 | Dataset acquisition, PostgreSQL setup, profiling, data dictionary, ETL pipeline, validation |
| 2026-12-21 | 3 | Target definition with maturity filter, cleaning, leakage registry, feature engineering, sklearn pipeline, chronological splits, reports, notebook, tests |
| 2026-12-22 | 4 | Analytics schema and Power BI views, 20 SQL queries, SQL-vs-pandas validation, EDA notebook and figures, business metrics, findings report, tests |
| 2026-12-23 | 5 | Statistics modules, 16 hypothesis tests for 7 research questions with effect sizes and Holm/BH correction, inferential logistic regression with clustered SEs and VIF, notebook, figures, report, tests |
| 2026-12-27 | 6 | Modelling modules, chronological tuning of four model families on two feature sets, imbalance and 36-month experiments, candidate selection, saved pipelines, notebook, figures, report, tests |
| 2026-12-27 | 7 | Frozen decisions, final test evaluation, calibration, threshold and segment analysis, SHAP explainability, reports, model card, notebook, figures, tests |
| 2026-12-28 | 8 | Star schema, Power BI project with 37 DAX measures and four pages, validation against SQL, pandas and Phase 7, documentation, screenshots, tests |
| 2026-12-29 | 9 | Streamlit app with six pages, fictional-borrower predictions with SHAP, privacy-checked aggregates, pinned app requirements, documentation, screenshots, tests; Phase 7 SHAP method text corrected |
| 2026-12-30 | 10 | Privacy and licensing review, synthetic demo, showcase exporter, CI workflow, payment rounding fix, faster first page, fictional Phase 7 examples, final documentation, interview guide, tests |
