# RiskLens – Project Status

Tracks progress across all ten phases. Items are marked complete only once they are implemented and verified.

**Legend:** ✅ Complete · 🔄 In progress · ⏳ Not started

| # | Phase | Status |
|---|---|---|
| 1 | GitHub repository and project setup | ✅ Complete |
| 2 | LendingClub dataset acquisition and PostgreSQL ingestion | ✅ Complete |
| 3 | Data preprocessing and feature engineering | ✅ Complete |
| 4 | Advanced SQL analytics and exploratory data analysis | ⏳ Not started |
| 5 | Statistical analysis and hypothesis testing | ⏳ Not started |
| 6 | Machine learning model development | ⏳ Not started |
| 7 | Model evaluation and SHAP explainability | ⏳ Not started |
| 8 | Power BI dashboard | ⏳ Not started |
| 9 | Streamlit prediction application | ⏳ Not started |
| 10 | Testing, documentation, and deployment | ⏳ Not started |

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

## Phase 4 – SQL Analytics and EDA ⏳

- [ ] Default rates by grade, term, purpose, state, and vintage (CTEs, window functions)
- [ ] Portfolio exposure and concentration analysis
- [ ] EDA notebook with visualizations

## Phase 5 – Statistical Analysis and Hypothesis Testing ⏳

- [ ] Chi-square tests of independence for categorical drivers
- [ ] t-tests / Mann-Whitney U tests for numeric drivers
- [ ] Effect sizes and multiple-comparison correction

## Phase 6 – Machine Learning Model Development ⏳

- [ ] Baseline logistic regression
- [ ] Tree-based models (Random Forest, XGBoost)
- [ ] Class-imbalance handling and hyperparameter tuning
- [ ] Reproducible training pipeline

## Phase 7 – Model Evaluation and SHAP Explainability ⏳

- [ ] ROC-AUC, PR-AUC, KS statistic, calibration
- [ ] Threshold selection based on business cost
- [ ] Global and local SHAP explanations

## Phase 8 – Power BI Dashboard ⏳

- [ ] Portfolio KPIs and default-rate trends
- [ ] Segment drill-downs
- [ ] Model risk-score distribution

## Phase 9 – Streamlit Prediction Application ⏳

- [ ] Loan-application input form
- [ ] Default probability with SHAP explanation
- [ ] Deployment to Streamlit Community Cloud

## Phase 10 – Testing, Documentation, and Deployment ⏳

- [ ] Unit tests for the pipeline modules
- [ ] CI with GitHub Actions
- [ ] Final README with verified results
- [ ] Final deployment

---

## Change Log

| Date | Phase | Summary |
|---|---|---|
| 2026-12-20 | 1 | Repository scaffold, environment, documentation, and initial commit |
| 2026-12-20 | 2 | Dataset acquisition, PostgreSQL setup, profiling, data dictionary, ETL pipeline, validation |
| 2026-12-21 | 3 | Target definition with maturity filter, cleaning, leakage registry, feature engineering, sklearn pipeline, chronological splits, reports, notebook, tests |
