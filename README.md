# RiskLens – Credit Risk Analytics & Loan Default Prediction Platform

An end-to-end credit risk analytics platform that uses statistical analysis, machine learning, and business intelligence to predict loan defaults and evaluate portfolio risk.

> **Project status:** 🚧 Phases 1–9 of 10 are complete: project setup, data acquisition and PostgreSQL ingestion, preprocessing and feature engineering, SQL analytics and exploratory data analysis, statistical analysis and hypothesis testing, machine learning model development, final model evaluation with SHAP explainability, a Power BI dashboard, and a Streamlit app that runs locally. See [PROJECT_STATUS.md](PROJECT_STATUS.md) for progress.

---

## Objectives

1. **Predict loan default.** Estimate the probability that a loan will default (charge off) using borrower, loan, and credit-history attributes available at origination.
2. **Find the drivers of credit risk.** Use statistical testing and model explainability (SHAP) to show which factors are associated with default, and how strongly.
3. **Evaluate portfolio risk.** Use SQL analytics to segment the loan portfolio by grade, purpose, term, geography, and vintage, and measure default rates and exposure.
4. **Communicate the findings.** Present results in a Power BI dashboard for portfolio monitoring and a Streamlit app for scoring individual loans.
5. **Engineer the work properly.** Keep the code modular, tested, and reproducible, with configuration in environment variables and no hard-coded credentials.

## Dataset

**LendingClub accepted loans, 2007–2018Q4**, from the Kaggle dataset [`wordsforthewise/lending-club`](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (version 3; listed on Kaggle as CC0 Public Domain). Raw data is **not** committed to this repository. `python scripts/download_data.py` fetches it and verifies its checksum. See [docs/data_source.md](docs/data_source.md) for provenance, licensing and manual download steps.

Verified by profiling the full file ([reports/data_profile.md](reports/data_profile.md)):

| | |
|---|---|
| Loan records | 2,260,668 (plus 33 non-loan summary rows, which are rejected and documented) |
| Columns | 151 |
| Origination range | June 2007 – December 2018 |
| File size | 392.6 MB gzip / 1.68 GB uncompressed |
| Duplicate rows / loan ids | 0 / 0 |
| Loan status at snapshot | Fully Paid 47.6%, Current 38.9%, Charged Off 11.9%, other 1.6% |

Column descriptions, types, missingness and leakage flags for all 151 fields: [docs/data_dictionary.md](docs/data_dictionary.md).

**Leakage note:** Only features known *at loan origination* are used for modeling. The 38 post-origination fields (payments, recoveries, hardship and settlement data, later credit pulls) are never read from the database by the feature pipeline, and tests enforce this ([docs/preprocessing.md](docs/preprocessing.md)).

## Planned Architecture

```
 LendingClub CSV ──► Python ingestion ──► PostgreSQL (raw schema)
                                              │
                                              ▼
                     analytics schema: loan_base (materialized view),
                     reference tables, 20 SQL queries, Power BI views
                                              │
                         ┌────────────────────┼─────────────────────┐
                         ▼                    ▼                     ▼
              Preprocessing & feature   Statistical analysis   Power BI dashboard
                 engineering (pandas)   (SciPy, statsmodels)   (portfolio KPIs)
                         │
                         ▼
             ML models (scikit-learn, XGBoost)
                         │
                         ▼
         Evaluation & SHAP explainability ──► reports/
                         │
                         ▼
              Streamlit prediction app
```

## Tech Stack

| Area | Tools |
|---|---|
| Languages | Python, SQL |
| Database | PostgreSQL, SQLAlchemy, psycopg2 |
| Data processing | pandas, NumPy, PyArrow |
| Statistics | SciPy, statsmodels |
| Machine learning | scikit-learn, XGBoost |
| Explainability | SHAP |
| Visualization | Matplotlib, Seaborn, Plotly |
| Business intelligence | Power BI |
| Application | Streamlit |
| Notebooks | Jupyter |
| Testing and quality | pytest, Ruff |
| Version control | Git, GitHub |

## Repository Structure

```
RiskLens/
├── app/                     # Streamlit app: pages, aggregate tables, pinned requirements
├── config/                  # Configuration files
├── dashboards/powerbi/      # Power BI report files (Phase 8)
├── data/                    # Local only, git-ignored
│   ├── raw/                 #   original, untouched source data
│   ├── interim/             #   intermediate transformations
│   ├── processed/           #   model-ready datasets
│   └── external/            #   third-party reference data
├── docs/                    # Data source, schema, ingestion, data dictionary
├── models/                  # Trained model artifacts (git-ignored)
├── notebooks/               # Jupyter notebooks for EDA and experiments
├── reports/                 # Profiling, validation and findings reports; analytics/ (query results); figures/
├── scripts/                 # Command-line entry points (download, setup, ingest, ...)
├── sql/
│   ├── schema/              # Table DDL (schemas, raw tables, indexes)
│   ├── ingestion/           # Post-load coverage checks
│   └── analytics/           # ddl/ (analytics schema, Power BI views) and queries/ (20 analytical queries)
├── src/risklens/            # Reusable Python package
│   ├── ingestion/           #   source, profiling, validation, ETL pipeline, reconciliation
│   ├── db.py                #   schema-script runner
│   ├── preprocessing/       #   target, extraction, cleaning, splits, sklearn pipeline
│   ├── features/            #   column registry (leakage decisions), engineering, screening
│   ├── analytics/           #   SQL analytics layer runner, bands, metrics, SQL-vs-pandas validation
│   ├── statistics/          #   descriptive stats, hypothesis tests, inferential logistic regression
│   ├── modeling/            #   guarded data loading, chronological CV, tuning, training, selection
│   ├── evaluation/          #   metrics, calibration, thresholds, segments, guarded test access
│   ├── explainability/      #   SHAP values, importance comparison, plots
│   ├── dashboard/           #   Power BI project generator, DAX measures, data loader, validation
│   ├── webapp/              #   Streamlit app logic: inputs, scoring, charts, aggregate builder
│   ├── utils/               #   shared helpers
│   └── config.py            #   environment-based settings
├── tests/                   # pytest test suite
├── .env.example             # Template for local environment variables
├── pyproject.toml
├── requirements.txt
└── PROJECT_STATUS.md
```

## Roadmap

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
| 10 | Testing, documentation, and deployment | ⏳ Not started |

## Dashboard

A four-page Power BI report on a star schema with 37 documented DAX measures. Volume and exposure use the full portfolio, default rates use only loans whose outcome is final, and model results use only the held-out test split. Every measure was compared with the verified SQL, pandas and Phase 7 results ([validation report](reports/dashboard_validation.md)).

**Executive Overview**

![Executive Overview: 2,260,668 loans, $34.0bn originated, 14.6% observed default rate](reports/figures/p8_01_executive_overview.png)

**Credit Risk Analysis**

![Credit Risk Analysis: default rates by grade, income, debt-to-income, issue year, term and purpose](reports/figures/p8_02_credit_risk_analysis.png)

**Borrower Risk Segmentation**

![Borrower Risk Segmentation: borrower bands, and predicted versus observed default by risk band](reports/figures/p8_03_borrower_risk_segmentation.png)

**Machine Learning Performance**

![Machine Learning Performance: ROC-AUC 0.7082, curves, SHAP importance, model comparison and limitations](reports/figures/p8_04_model_performance.png)

## Streamlit App

Six pages for readers without a database or Power BI: portfolio filters, default rates with confidence intervals, a prediction page for fictional borrowers, test results, SHAP explanations and the method. The app scores with the frozen Phase 7 model and otherwise reads small aggregate tables, so it needs no database. It covers 36-month loans only and never recommends approving or rejecting anyone. How it works: [docs/streamlit_app.md](docs/streamlit_app.md).

**Default prediction** (invented borrower)

![Default prediction page: a fictional renter with a 15.0% predicted probability of default, benchmarks and the inputs that raise or lower it](reports/figures/p9_03_default_prediction.png)

**Portfolio overview**

![Portfolio overview page: 2,260,668 loans, $34.02bn originated, filters and originations by year](reports/figures/p9_01_portfolio_overview.png)

**Credit risk analytics**

![Credit risk analytics page: default rates by income, debt-to-income, loan-to-income and utilization with confidence intervals](reports/figures/p9_02_credit_risk_analytics.png)

**Model performance**

![Model performance page: ROC-AUC 0.7082 on 114,159 test loans, compared with simpler models](reports/figures/p9_04_model_performance.png)

**Explainable AI**

![Explainable AI page: SHAP importance and spread by input, with a guide to reading them](reports/figures/p9_05_explainable_ai.png)

**About and methodology**

![About page: objectives, project steps and technology](reports/figures/p9_06_about.png)

## Getting Started

### Prerequisites
- Python 3.10+ (developed on 3.12)
- Git
- PostgreSQL 14+ (developed on 17.12)
- ~4 GB free disk in total: 1.36 GB temporary download, 0.39 GB source file kept, ~1.8 GB database table with indexes
- Power BI Desktop (needed for Phase 8, Windows only)

### Setup

```bash
git clone https://github.com/RaymondPang2/RiskLens.git
cd RiskLens

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .

cp .env.example .env     # then edit .env with your own credentials
```

### Build the raw database

```bash
python scripts/download_data.py        # fetch + verify the dataset (no Kaggle account needed)
python scripts/setup_database.py       # create role, database, schemas, tables
python scripts/profile_data.py         # profile the source file (~3-4 min)
python scripts/build_profile_report.py # profiling report + data dictionary
python scripts/ingest.py               # load raw.loans (~12 min; safe to rerun)
python scripts/validate_ingestion.py   # reconcile database vs source
```

Details: [docs/ingestion.md](docs/ingestion.md) · Schema: [docs/database_schema.md](docs/database_schema.md)

### Build the model-ready datasets

```bash
python scripts/build_features.py       # target, cleaning, features, splits, pipeline (~2 min)
```

Writes `data/processed/{train,validation,test}.parquet`, `models/preprocessor.joblib` and `models/scoring_pipeline.joblib` (all git-ignored), plus the data quality report and feature dictionary. Details: [docs/preprocessing.md](docs/preprocessing.md) · Walkthrough: [notebooks/03_preprocessing_feature_engineering.ipynb](notebooks/03_preprocessing_feature_engineering.ipynb)

### SQL analytics and exploratory analysis

```bash
python scripts/run_analytics.py        # build the analytics schema (~3 min) and run the 20 queries
python scripts/validate_analytics.py   # check every SQL result against an independent pandas calculation
python scripts/make_phase4_notebook.py # regenerate the EDA notebook source (optional)
jupyter nbconvert --to notebook --execute --inplace notebooks/04_sql_analytics_eda.ipynb
```

Analytics layer: [docs/analytics_layer.md](docs/analytics_layer.md) · Metric definitions: [docs/business_metrics.md](docs/business_metrics.md) · Findings: [reports/phase4_findings.md](reports/phase4_findings.md) · Notebook: [notebooks/04_sql_analytics_eda.ipynb](notebooks/04_sql_analytics_eda.ipynb)

### Statistical analysis and hypothesis testing

```bash
python scripts/run_statistics.py       # 16 hypothesis tests + 3 logistic regressions on the training split (~1.5 min)
python scripts/make_phase5_notebook.py # regenerate the notebook source (optional)
jupyter nbconvert --to notebook --execute --inplace notebooks/05_statistical_analysis.ipynb
```

Writes every result table to `reports/statistics/`. Report: [reports/phase5_statistical_analysis.md](reports/phase5_statistical_analysis.md) · Test table: [reports/statistics/hypothesis_tests.md](reports/statistics/hypothesis_tests.md) · Notebook: [notebooks/05_statistical_analysis.ipynb](notebooks/05_statistical_analysis.ipynb)

### Train the models

```bash
python scripts/train_models.py         # tune, train, compare and save (~80 min; resumes if interrupted)
python scripts/make_phase6_notebook.py # regenerate the notebook source (optional)
jupyter nbconvert --to notebook --execute --inplace notebooks/06_model_training.ipynb
```

Writes `reports/modeling/` and `models/` (git-ignored). Report: [reports/phase6_model_development.md](reports/phase6_model_development.md) · All tables: [reports/modeling/model_comparison.md](reports/modeling/model_comparison.md) · Notebook: [notebooks/06_model_training.ipynb](notebooks/06_model_training.ipynb)

### Evaluate and explain the final model

```bash
python scripts/evaluate_model.py       # freeze decisions on validation, evaluate on test, explain (~4 min)
python scripts/make_phase7_notebook.py # regenerate the notebook source (optional)
jupyter nbconvert --to notebook --execute --inplace notebooks/07_model_evaluation_explainability.ipynb
```

Performance: [reports/phase7_model_evaluation.md](reports/phase7_model_evaluation.md) · Explainability: [reports/phase7_explainability.md](reports/phase7_explainability.md) · Model card: [docs/model_card.md](docs/model_card.md) · Notebook: [notebooks/07_model_evaluation_explainability.ipynb](notebooks/07_model_evaluation_explainability.ipynb)

### Power BI dashboard

```bash
python scripts/load_dashboard_data.py  # copy the verified Phase 7 results into PostgreSQL
python scripts/build_dashboard.py      # regenerate the Power BI project (optional)
python scripts/validate_dashboard.py   # star schema vs Phase 4, Phase 7 and pandas (add --dax for the open dashboard)
```

Setup: [dashboards/powerbi/README.md](dashboards/powerbi/README.md) · Data model: [docs/dashboard_data_model.md](docs/dashboard_data_model.md) · Measures: [docs/dax_measures.md](docs/dax_measures.md) · Validation: [reports/dashboard_validation.md](reports/dashboard_validation.md)

### Streamlit app

```bash
streamlit run app/streamlit_app.py --server.address localhost   # then open http://localhost:8501
python scripts/build_app_data.py       # rebuild app/data/ after a change in Phases 3-7 (optional, ~30 s)
```

Run it from the repository root. The aggregate tables are in the repository. The prediction page and the fictional examples also need the two frozen model files in `models/`, which are git-ignored; without them those parts show a message and the rest still works. Details: [docs/streamlit_app.md](docs/streamlit_app.md)

### Run the tests

```bash
pytest
```

The integration tests run the pipeline against a temporary schema in your local PostgreSQL, and are skipped if it is not reachable.

## Results

### Phase 2: data ingestion (verified)

| Measure | Result |
|---|---|
| Loans loaded into `raw.loans` | 2,260,668 |
| Rows rejected (documented in `raw.rejected_records`) | 33 non-loan summary rows |
| Initial load time | 735 s (12.3 min) on a Windows 11 PC with 16 GB RAM |
| Rerun | 0 rows inserted, 2,260,668 skipped (no duplicates) |
| Reconciliation checks | 8 / 8 passed: row counts, primary key, required fields, date range, status distribution, non-null counts for all 151 columns, rerun idempotency |

Full report: [reports/ingestion_validation.md](reports/ingestion_validation.md).

### Phase 3: preprocessing and feature engineering (verified)

**Target:** `default = 1` for Charged Off or Default, `0` for Fully Paid. To avoid selection bias from loans that had not yet resolved, only cohorts whose full term plus 6 months had elapsed by the March 2019 snapshot are kept: 36-month loans issued up to 2015-09, and 60-month loans up to 2013-09.

| Measure | Result |
|---|---|
| Loans read | 2,260,668 |
| Excluded: retired credit policy / immature cohorts / unresolved after maturity | 2,749 / 1,684,908 / 6 |
| Removed in record cleaning (installment inconsistent with loan terms) | 83 |
| Final modelling dataset | 572,922 loans, 14.60% default rate |
| Model input features | 76 (56 source, 4 converted, 16 engineered), giving 137 model-matrix columns after encoding |
| Source columns excluded | 87 of 151: 38 post-origination (leakage), 37 > 50% missing or constant in training, 12 identifier, target, text, proxy or redundant |
| Most-missing kept features (train) | `mths_since_recent_inq` 21.7%, `mo_sin_old_il_acct` 21.0%; bureau aggregates 17.8% (not collected before 2012) |

| Split (by issue month) | Issue months | Loans | Default rate |
|---|---|---|---|
| Train | 2007-06 to 2014-12 | 378,587 (66.1%) | 14.44% |
| Validation | 2015-01 to 2015-04 | 80,176 (14.0%) | 15.04% |
| Test (used once, in Phase 7) | 2015-05 to 2015-09 | 114,159 (19.9%) | 14.83% |

Validation and test contain only 36-month loans, because no later 60-month cohort has matured. Reports: [reports/data_quality_report.md](reports/data_quality_report.md) · [docs/feature_dictionary.md](docs/feature_dictionary.md).

### Phase 4: SQL analytics and exploratory analysis (verified)

The `analytics` schema in PostgreSQL holds a standardized loan-level materialized view (`loan_base`), reference tables (states with Census regions, purposes, fixed bands), Wilson confidence-interval functions and 9 reporting views for Power BI. Twenty query files in `sql/analytics/queries/` use joins, CTEs, window functions, subqueries, `CASE`, ranking, rolling averages and date series. All 94 validation checks pass: every SQL result matches an independent pandas calculation, and the SQL eligible cohort holds exactly the 572,922 loan ids of the Phase 3 modelling dataset ([reports/analytics_validation.md](reports/analytics_validation.md)).

Two populations are always kept apart. The **full portfolio** (all 2,260,668 loans) is used for volume and exposure. The **eligible mature cohort** (572,922 loans whose outcome is final) is used for every default rate. Unresolved loans are never counted as non-defaults.

| KPI | Population | Value |
|---|---|---|
| Loans / originated amount | Full portfolio | 2,260,668 / $34.02 bn |
| Average loan amount / interest rate / DTI | Full portfolio | $15,047 / 13.09% / 18.57% |
| Principal outstanding at snapshot (2019-03) | Loans with a balance | $9.51 bn |
| Historical default rate | Eligible mature cohort | 14.60% (95% CI 14.51–14.70%) |

Selected findings (observational, not causal; details, limitations and recommendations in [reports/phase4_findings.md](reports/phase4_findings.md)):

* Default rate rises from 5.5% (grade A) to 37.1% (grade G).
* Within each grade, 60-month loans default at 1.3–1.5 times the 36-month rate, at nearly the same interest rate. They hold 51% of outstanding principal.
* Default rates fall from 20.5% (income below $30k) to 10.1% ($150k+), and rise from 10.9% (DTI 0–5%) to 22.8% (35%+). Much of both gradients remains after adjusting for grade mix.
* 36-month vintages worsened from 9.9% (2010) to 14.9% (2015), also within grades.
* Debt consolidation and credit card refinancing hold 83% of originated amount; California holds 14%.
* Snapshot shortcuts give 20.0% (resolved loans only) or 8.0% (unresolved counted as repaid) for the 2017 36-month vintage. This is why default rates use mature cohorts only.

### Phase 5: statistical analysis and hypothesis testing (verified)

Seven research questions tested on the **training split only** (378,587 mature loans issued 2007-06 to 2014-12, 14.44% default; validation and test not read). Each of the 16 primary tests (Welch t, Mann-Whitney U, chi-square, two-proportion z, trend, Cochran-Mantel-Haenszel) reports hypotheses, assumption checks, statistic, Holm and Benjamini-Hochberg adjusted p-values, an effect size with 95% CI and a default-rate gap with 95% CI. At this sample size a 0.32-point difference is detectable, so a result counts as **material** only if it is significant after Holm correction and the default-rate gap is at least 2 percentage points.

| Question | Finding (associations, not causes) | Material |
|---|---|---|
| DTI | Defaulters' mean DTI 18.23% vs 16.60% (d = 0.21); top vs bottom quartile +6.56 pp | Yes |
| Purpose | Small business 24.9% vs car 10.8%; overall Cramér's V = 0.061 | Yes |
| Grade | 5.57% (A) to 36.93% (G), monotonic (V = 0.195) | Yes |
| Income | Geometric mean income of defaulters 0.884 times; top vs bottom quartile -7.68 pp | Yes |
| Revolving utilization | Top vs bottom quartile +5.55 pp, but no association once FICO and grade are held fixed | Univariate only |
| Past delinquency | +0.69 pp; adjusted odds ratio 0.996 | No |
| 60- vs 36-month (same issue months) | 25.21% vs 12.55%; Mantel-Haenszel OR 1.54 within grade x issue year | Yes |

An inferential logistic regression (statsmodels, standard errors clustered by issue month, all VIFs below 1.81) gives adjusted odds ratios of 2.25 for a 60-month term, 0.69 per doubling of income, 1.17 per 10 points of DTI, 1.26 per $10k of loan amount, 0.80 per 20 FICO points and 1.17 per recent inquiry. Adding LendingClub's grade or interest rate improves the fit (McFadden R² 0.0555 to 0.0634) but barely changes the DTI, income and loan amount effects. Accepted loans only: see the selection-bias discussion in [reports/phase5_statistical_analysis.md](reports/phase5_statistical_analysis.md).

### Phase 6: machine learning model development (verified)

Models are tuned with chronological cross-validation on the training split and compared on the **validation split** (80,176 36-month loans issued 2015-01 to 2015-04, 15.04% default). "Independent" models do not use LendingClub's interest rate, sub-grade or installment.

| Model (tuned, unweighted) | ROC-AUC, full | Log loss, full | ROC-AUC, independent |
|---|---|---|---|
| XGBoost (selected) | **0.7005** | **0.3910** | 0.6915 |
| Random forest | 0.6919 | 0.3943 | 0.6797 |
| Logistic regression | 0.6913 | 0.3952 | 0.6800 |
| Decision tree | 0.6710 | 0.4008 | 0.6433 |
| Dummy | 0.5000 | 0.4236 | |

XGBoost's advantage over logistic regression is reliable but small (+0.0092 AUC, 95% interval 0.0075 to 0.0111). Class weighting and undersampling do not improve ranking and inflate predicted probabilities to 41–45% on average. Details: [reports/phase6_model_development.md](reports/phase6_model_development.md).

### Phase 7: final evaluation and explainability (verified)

The model, its calibration and the threshold were frozen on validation data before the test split was opened. Test split: **114,159 36-month loans issued 2015-05 to 2015-09, 14.83% default**.

| Model (test split) | ROC-AUC | PR-AUC | KS | Log loss | Brier |
|---|---|---|---|---|---|
| **Final model** (XGBoost, Platt-calibrated) | **0.7082** (95% CI 0.7039–0.7116) | **0.2888** | **0.304** | **0.3842** | **0.1173** |
| XGBoost without LendingClub's grade and rate | 0.6976 | 0.2783 | 0.289 | 0.3885 | 0.1184 |
| Logistic regression baseline | 0.6987 | 0.2772 | 0.290 | 0.3897 | 0.1187 |
| Dummy | 0.5000 | 0.1483 | 0.000 | 0.4198 | 0.1263 |

* **Calibration:** mean predicted PD 14.66% against 14.83% observed; predicted and observed rates agree within 0.6 points in every PD band.
* **Threshold (illustrative, PD of 16.5% or more):** recall 61.9%, precision 25.2%, specificity 68.1%, accuracy 67.2%. It rests on assumed costs and is not a lending rule.
* **Main drivers (SHAP; not causes):** LendingClub's sub-grade and interest rate (26% of importance), recent credit seeking (14%), debt-to-income (7%), income (7%) and loan-to-income (6%).
* **Weak spots:** weaker ranking and more false flags for borrowers below $30k income, under-prediction in grades E and F, and no evidence for 60-month loans.

This is an educational exercise, not a lending decision system.

![Calibration on validation and test](reports/figures/p7_04_calibration_curve.png)

![SHAP importance by loan](reports/figures/p7_14_shap_beeswarm.png)

## Author

**Raymond Pang** · [GitHub @RaymondPang2](https://github.com/RaymondPang2)
