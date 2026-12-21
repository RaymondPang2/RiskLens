# RiskLens – Credit Risk Analytics & Loan Default Prediction Platform

An end-to-end credit risk analytics platform that uses statistical analysis, machine learning, and business intelligence to predict loan defaults and evaluate portfolio risk.

> **Project status:** 🚧 Phases 1–2 of 10 are complete: project setup, plus data acquisition and PostgreSQL ingestion. No models have been trained yet. See [PROJECT_STATUS.md](PROJECT_STATUS.md) for progress.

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

**Leakage note:** Only features known *at loan origination* will be used for modeling. The data dictionary flags 38 post-origination fields (payments, recoveries, hardship and settlement data, later credit pulls) that must be excluded to avoid target leakage.

## Planned Architecture

```
 LendingClub CSV ──► Python ingestion ──► PostgreSQL (raw schema)
                                              │
                                              ▼
                              SQL cleaning / analytics views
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
| Visualization | Matplotlib, Seaborn |
| Business intelligence | Power BI |
| Application | Streamlit |
| Notebooks | Jupyter |
| Testing and quality | pytest, Ruff |
| Version control | Git, GitHub |

## Repository Structure

```
RiskLens/
├── app/                     # Streamlit prediction app (Phase 9)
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
├── reports/                 # Profiling and validation reports; figures/
├── scripts/                 # Command-line entry points (download, setup, ingest, ...)
├── sql/
│   ├── schema/              # Table DDL (schemas, raw tables, indexes)
│   ├── ingestion/           # Post-load coverage checks
│   └── analytics/           # Analytical queries (CTEs, window functions)
├── src/risklens/            # Reusable Python package
│   ├── ingestion/           #   source, profiling, validation, ETL pipeline, reconciliation
│   ├── db.py                #   schema-script runner
│   ├── preprocessing/       #   cleaning and type handling
│   ├── features/            #   feature engineering
│   ├── statistics/          #   hypothesis tests
│   ├── modeling/            #   model training
│   ├── evaluation/          #   metrics and validation
│   ├── explainability/      #   SHAP analysis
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
| 3 | Data preprocessing and feature engineering | ⏳ Not started |
| 4 | Advanced SQL analytics and exploratory data analysis | ⏳ Not started |
| 5 | Statistical analysis and hypothesis testing | ⏳ Not started |
| 6 | Machine learning model development | ⏳ Not started |
| 7 | Model evaluation and SHAP explainability | ⏳ Not started |
| 8 | Power BI dashboard | ⏳ Not started |
| 9 | Streamlit prediction application | ⏳ Not started |
| 10 | Testing, documentation, and deployment | ⏳ Not started |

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

No modeling results yet. Model performance metrics, statistical findings, and dashboards will be added once those phases are complete and the numbers can be reproduced.

## Author

**Raymond Pang** · [GitHub @RaymondPang2](https://github.com/RaymondPang2)
