# RiskLens: Credit Risk Analytics and Loan Default Prediction

RiskLens takes 2.26 million historical loans from a raw file to an explained default model: a PostgreSQL warehouse, SQL analytics, hypothesis tests, machine learning, a Power BI report and a Streamlit app.

**Author:** [Raymond Pang](https://github.com/RaymondPang2) · **Live demo:** not deployed yet ([plan](docs/deployment.md)) · **Status:** [PROJECT_STATUS.md](PROJECT_STATUS.md)

![Default prediction page: a fictional renter with a 15.0% predicted probability of default, benchmarks and the inputs that raise or lower it](reports/figures/p9_03_default_prediction.png)

## Business problem

When a loan is issued, how likely is it to go unpaid, and what drives that risk? A lender needs a probability it can trust for pricing and reserves, and a reason it can explain. Two traps make this harder than it looks:

* **Unfinished loans.** A recent loan looks fine until it fails. Default rates here use only loans whose full term plus six months had passed.
* **Hindsight.** The data include payments and later credit scores that would give the answer away. Those 38 columns are never read, and tests enforce it.

## Results at a glance

| | |
|---|---|
| Loans loaded into PostgreSQL | 2,260,668 ($34.02 bn), with 33 non-loan rows rejected and logged |
| Loans with a final outcome, used for modeling | 572,922, of which 14.60% defaulted |
| SQL results checked against independent pandas code | 94 of 94 match |
| Hypothesis tests | 16 for seven questions; all significant after Holm correction, 12 large enough to matter |
| Final model on the held-out test loans | ROC-AUC 0.7082, against 0.6987 for logistic regression |
| Calibration on test | 14.66% predicted, 14.83% observed |
| Power BI | 4 pages, 37 DAX measures, all checked |

## Architecture

```mermaid
flowchart LR
    CSV["Loan file"] --> PG[("PostgreSQL")]
    PG --> SQL["SQL analytics"] --> BI["Power BI"]
    PG --> FE["Features"] --> ST["Statistical tests"]
    FE --> ML["Model selection"] --> TE["One final test, SHAP"] --> APP["Streamlit app"]
    TE --> BI
```

Python 3.12, PostgreSQL 17, pandas, SciPy, statsmodels, scikit-learn, XGBoost, SHAP, Power BI, Streamlit, pytest, Ruff, GitHub Actions. Full diagram and design choices: [docs/architecture.md](docs/architecture.md).

## Dataset

LendingClub accepted loans, June 2007 to December 2018: 2,260,668 loans and 151 columns, from [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club). The loan data and the trained models are not in this repository. Kaggle labels the set CC0, but the uploader chose that label, and the right to redistribute the data could not be established: see [the review](docs/privacy_licensing_review.md). Provenance: [docs/data_source.md](docs/data_source.md) · columns: [docs/data_dictionary.md](docs/data_dictionary.md).

## How it was built

### ETL

The file is checked by size and SHA-256, then loaded in chunks with `COPY` into typed, constrained tables. Rejected rows are kept with a reason, and every run is logged. A second run inserts nothing. All 8 reconciliation checks against the source pass. [Ingestion](docs/ingestion.md) · [validation](reports/ingestion_validation.md)

### PostgreSQL and advanced SQL

One materialized view defines every population rule. [Twenty queries](sql/analytics/queries/) use CTEs, window functions, rolling averages, ranking and standardization. For example, [query 14](sql/analytics/queries/14_vintage_default_rates.sql) holds the grade mix fixed to show that newer loans really were riskier.

* Default rates rise from 5.5% in grade A to 37.1% in grade G.
* Within a grade, 60-month loans default 1.3 to 1.5 times as often as 36-month loans.
* 36-month loans worsened from 9.9% (issued in 2010) to 14.9% (2015).

[Findings](reports/phase4_findings.md) · [metric definitions](docs/business_metrics.md) · [validation](reports/analytics_validation.md)

### Hypothesis testing

Tests ran on the 378,587 training loans. With that many loans even a trivial gap is significant, so a result counts as **material** only if default rates also differ by at least 2 percentage points.

| Question | Finding (associations, not causes) | Material |
|---|---|---|
| Debt-to-income | Defaulters average 18.23%, others 16.60%; top quartile +6.56 points over the bottom | Yes |
| Purpose | Small business 24.9%, car 10.8% | Yes |
| Grade | 5.57% (A) to 36.93% (G) | Yes |
| Income | Top quartile 7.68 points below the bottom | Yes |
| Credit utilization | +5.55 points, but gone once FICO and grade are held fixed | On its own only |
| Past delinquency | +0.69 points | No |
| 60 or 36 months | 25.21% against 12.55%; odds ratio 1.54 within grade and year | Yes |

[Statistical report](reports/phase5_statistical_analysis.md)

### Feature engineering

76 inputs known when the loan was issued, 16 of them engineered, such as loan-to-income and debt-to-income including the new loan. A registry records a decision for all 151 columns. State and ZIP code are left out as possible stand-ins for protected characteristics. Medians, caps and encodings are learned from training loans only. [Preprocessing](docs/preprocessing.md) · [features](docs/feature_dictionary.md)

### Model comparison

Loans are split by issue date: training to December 2014, validation January to April 2015, test May to September 2015. Models were tuned on time-ordered folds and compared on 80,176 validation loans, each with and without LendingClub's own grade and rate.

| Validation ROC-AUC | With grade and rate | Without |
|---|---|---|
| **XGBoost (selected)** | **0.7005** | 0.6915 |
| Random forest | 0.6919 | 0.6797 |
| Logistic regression | 0.6913 | 0.6800 |
| Decision tree | 0.6710 | 0.6433 |

Class weighting and undersampling did not improve ranking and inflated the probabilities, so neither is used. [Model development](reports/phase6_model_development.md)

### Final evaluation

Model, calibration and threshold were frozen before the test loans were opened. The test ran once, on **114,159 loans** of which 14.83% defaulted.

| Model | ROC-AUC | PR-AUC | Log loss | Brier |
|---|---|---|---|---|
| **XGBoost, calibrated** | **0.7082** (95% CI 0.7039 to 0.7116) | **0.2888** | **0.3842** | **0.1173** |
| XGBoost without grade and rate | 0.6976 | 0.2783 | 0.3885 | 0.1184 |
| Logistic regression | 0.6987 | 0.2772 | 0.3897 | 0.1187 |
| No-skill baseline | 0.5000 | 0.1483 | 0.4198 | 0.1263 |

The gain over logistic regression is reliable but small. At an example threshold of 16.5% the model finds 61.9% of defaults, and 25.2% of the loans it flags default (F1 0.358). That threshold rests on invented costs and is not a lending rule. [Evaluation](reports/phase7_model_evaluation.md) · [model card](docs/model_card.md)

### Calibration

Platt scaling, fitted on validation loans, corrects the probabilities. On test, predicted and observed rates agree within 0.6 points in every risk band.

![Calibration on validation and test](reports/figures/p7_04_calibration_curve.png)

### SHAP explanations

LendingClub's grade and rate carry 26% of the importance, followed by recent credit-seeking (14%), debt-to-income (7%), income (7%) and loan-to-income (6%). These describe the model, not the causes of default. [Explainability](reports/phase7_explainability.md)

![SHAP importance by loan](reports/figures/p7_14_shap_beeswarm.png)

## Power BI report

Four pages on a star schema, generated as text files so that they can be reviewed and tested. [Setup](dashboards/powerbi/README.md) · [data model](docs/dashboard_data_model.md) · [measures](docs/dax_measures.md) · [validation](reports/dashboard_validation.md)

![Executive Overview: 2,260,668 loans, $34.0bn originated, 14.6% observed default rate](reports/figures/p8_01_executive_overview.png)

![Credit Risk Analysis: default rates by grade, income, debt-to-income, issue year, term and purpose](reports/figures/p8_02_credit_risk_analysis.png)

[Borrower segmentation](reports/figures/p8_03_borrower_risk_segmentation.png) · [Model performance](reports/figures/p8_04_model_performance.png)

## Streamlit app

Six pages: portfolio filters, default rates, prediction for a fictional borrower, model performance, SHAP explanations and the method. It needs no database, covers 36-month loans only, and never recommends approving or rejecting anyone. A second data set in [demo/](demo/) holds invented loans, so that a public version can run the same code without the real data. [Details](docs/streamlit_app.md)

![Portfolio overview page: 2,260,668 loans, $34.02bn originated, filters and originations by year](reports/figures/p9_01_portfolio_overview.png)

![Model performance page: ROC-AUC 0.7082 on 114,159 test loans, compared with simpler models](reports/figures/p9_04_model_performance.png)

[Credit risk analytics](reports/figures/p9_02_credit_risk_analytics.png) · [Explainable AI](reports/figures/p9_05_explainable_ai.png) · [About](reports/figures/p9_06_about.png)

## Limitations

* Approved loans only. Nothing here describes rejected applicants.
* Tested on 36-month loans from 2015. Other terms, periods and lenders are untested.
* It ranks less well for incomes under $30,000 and under-predicts risk in grades E and F.
* Its strongest inputs are the lender's own grade and rate, so past bias can carry over. The data cannot show whether the model is fair.
* The findings are associations, not causes.
* This is a student project. It must not be used for real credit decisions.

## Reproduce it

**Quick look, no data needed.** The app on invented loans:

```bash
pip install -r app/requirements.txt
# PowerShell: $env:RISKLENS_APP_ROOT = "demo"     macOS or Linux: export RISKLENS_APP_ROOT=demo
streamlit run app/streamlit_app.py --server.address localhost
```

**Tests:**

```bash
pytest -q
ruff check src app scripts tests
```

328 tests pass with the database, data and models in place. Without them, the tests that need them skip themselves. [GitHub Actions](.github/workflows/ci.yml) is set up to run the linter, the tests and a check of all six app pages, with no private data.

<details>
<summary><b>Full rebuild from the source file</b></summary>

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

pip install -r app/requirements.txt -r requirements.txt -e .

cp .env.example .env     # then edit .env with your own credentials
```

#### Build the raw database

```bash
python scripts/download_data.py        # fetch + verify the dataset (no Kaggle account needed)
python scripts/setup_database.py       # create role, database, schemas, tables
python scripts/profile_data.py         # profile the source file (~3-4 min)
python scripts/build_profile_report.py # profiling report + data dictionary
python scripts/ingest.py               # load raw.loans (~12 min; safe to rerun)
python scripts/validate_ingestion.py   # reconcile database vs source
```

Details: [docs/ingestion.md](docs/ingestion.md) · Schema: [docs/database_schema.md](docs/database_schema.md)

#### Build the model-ready datasets

```bash
python scripts/build_features.py       # target, cleaning, features, splits, pipeline (~2 min)
```

Writes `data/processed/{train,validation,test}.parquet`, `models/preprocessor.joblib` and `models/scoring_pipeline.joblib` (all git-ignored), plus the data quality report and feature dictionary. Details: [docs/preprocessing.md](docs/preprocessing.md) · Walkthrough: [notebooks/03_preprocessing_feature_engineering.ipynb](notebooks/03_preprocessing_feature_engineering.ipynb)

#### SQL analytics and exploratory analysis

```bash
python scripts/run_analytics.py        # build the analytics schema (~3 min) and run the 20 queries
python scripts/validate_analytics.py   # check every SQL result against an independent pandas calculation
python scripts/make_phase4_notebook.py # regenerate the EDA notebook source (optional)
jupyter nbconvert --to notebook --execute --inplace notebooks/04_sql_analytics_eda.ipynb
```

Analytics layer: [docs/analytics_layer.md](docs/analytics_layer.md) · Metric definitions: [docs/business_metrics.md](docs/business_metrics.md) · Findings: [reports/phase4_findings.md](reports/phase4_findings.md) · Notebook: [notebooks/04_sql_analytics_eda.ipynb](notebooks/04_sql_analytics_eda.ipynb)

#### Statistical analysis and hypothesis testing

```bash
python scripts/run_statistics.py       # 16 hypothesis tests + 3 logistic regressions on the training split (~1.5 min)
python scripts/make_phase5_notebook.py # regenerate the notebook source (optional)
jupyter nbconvert --to notebook --execute --inplace notebooks/05_statistical_analysis.ipynb
```

Writes every result table to `reports/statistics/`. Report: [reports/phase5_statistical_analysis.md](reports/phase5_statistical_analysis.md) · Test table: [reports/statistics/hypothesis_tests.md](reports/statistics/hypothesis_tests.md) · Notebook: [notebooks/05_statistical_analysis.ipynb](notebooks/05_statistical_analysis.ipynb)

#### Train the models

```bash
python scripts/train_models.py         # tune, train, compare and save (~80 min; resumes if interrupted)
python scripts/make_phase6_notebook.py # regenerate the notebook source (optional)
jupyter nbconvert --to notebook --execute --inplace notebooks/06_model_training.ipynb
```

Writes `reports/modeling/` and `models/` (git-ignored). Report: [reports/phase6_model_development.md](reports/phase6_model_development.md) · All tables: [reports/modeling/model_comparison.md](reports/modeling/model_comparison.md) · Notebook: [notebooks/06_model_training.ipynb](notebooks/06_model_training.ipynb)

#### Evaluate and explain the final model

```bash
python scripts/evaluate_model.py       # freeze decisions on validation, evaluate on test, explain (~4 min)
python scripts/make_phase7_notebook.py # regenerate the notebook source (optional)
jupyter nbconvert --to notebook --execute --inplace notebooks/07_model_evaluation_explainability.ipynb
```

Performance: [reports/phase7_model_evaluation.md](reports/phase7_model_evaluation.md) · Explainability: [reports/phase7_explainability.md](reports/phase7_explainability.md) · Model card: [docs/model_card.md](docs/model_card.md) · Notebook: [notebooks/07_model_evaluation_explainability.ipynb](notebooks/07_model_evaluation_explainability.ipynb)

#### Power BI dashboard

```bash
python scripts/load_dashboard_data.py  # copy the verified Phase 7 results into PostgreSQL
python scripts/build_dashboard.py      # regenerate the Power BI project (optional)
python scripts/validate_dashboard.py   # star schema vs Phase 4, Phase 7 and pandas (add --dax for the open dashboard)
```

Setup: [dashboards/powerbi/README.md](dashboards/powerbi/README.md) · Data model: [docs/dashboard_data_model.md](docs/dashboard_data_model.md) · Measures: [docs/dax_measures.md](docs/dax_measures.md) · Validation: [reports/dashboard_validation.md](reports/dashboard_validation.md)

#### Streamlit app

```bash
streamlit run app/streamlit_app.py --server.address localhost   # then open http://localhost:8501
python scripts/build_app_data.py       # rebuild app/data/ after a change in Phases 3-7 (optional, ~30 s)
```

Run it from the repository root. The aggregate tables are in the repository. The prediction page and the fictional examples also need the two frozen model files in `models/`, which are git-ignored; without them those parts show a message and the rest still works. To see the app without any private file, set `RISKLENS_APP_ROOT=demo` first: it then runs on invented loans. Details: [docs/streamlit_app.md](docs/streamlit_app.md)

</details>

## Repository structure

```
app/                  Streamlit pages, aggregate tables, pinned requirements
dashboards/powerbi/   Power BI project as text files
demo/                 Invented loans and two small demo models for a public app
docs/                 Architecture, methodology, data, schema, deployment, interview notes
notebooks/            Analysis notebooks, generated by scripts
reports/              Results, findings and figures
scripts/              Command-line entry points
sql/                  Schema, analytics layer and 20 queries
src/risklens/         Python package: ingestion, preprocessing, features, analytics, statistics,
                      modeling, evaluation, explainability, dashboard, webapp, demo
tests/                Test suite
```
