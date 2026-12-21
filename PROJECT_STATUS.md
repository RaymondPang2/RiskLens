# RiskLens – Project Status

Tracks progress across all ten phases. Items are marked complete only once they are implemented and verified.

**Legend:** ✅ Complete · 🔄 In progress · ⏳ Not started

| # | Phase | Status |
|---|---|---|
| 1 | GitHub repository and project setup | ✅ Complete |
| 2 | LendingClub dataset acquisition and PostgreSQL ingestion | ⏳ Not started |
| 3 | Data preprocessing and feature engineering | ⏳ Not started |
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

## Phase 2 – Dataset Acquisition and PostgreSQL Ingestion ⏳

- [ ] Document the data source, license, and download steps
- [ ] Download the LendingClub dataset into `data/raw/` (git-ignored)
- [ ] Profile the raw data (row and column counts, types, missing values)
- [ ] Design the PostgreSQL schema (`sql/schema/`)
- [ ] Build a reproducible ingestion script (`src/risklens/ingestion/`)
- [ ] Validate row counts between the source file and the database

## Phase 3 – Preprocessing and Feature Engineering ⏳

- [ ] Define the target variable (default vs. fully paid)
- [ ] Exclude post-origination (leakage) features
- [ ] Handle missing values, outliers, and type conversions
- [ ] Engineer credit-risk features (for example DTI bands, credit history length, income ratios)
- [ ] Use a time-aware train/test split strategy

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
