# RiskLens – Credit Risk Analytics & Loan Default Prediction Platform

An end-to-end credit risk analytics platform that uses statistical analysis, machine learning, and business intelligence to predict loan defaults and evaluate portfolio risk.

> **Project status:** 🚧 Phase 1 of 10 (project setup) is complete. No data has been ingested and no models have been trained yet. See [PROJECT_STATUS.md](PROJECT_STATUS.md) for progress.

---

## Objectives

1. **Predict loan default.** Estimate the probability that a loan will default (charge off) using borrower, loan, and credit-history attributes available at origination.
2. **Find the drivers of credit risk.** Use statistical testing and model explainability (SHAP) to show which factors are associated with default, and how strongly.
3. **Evaluate portfolio risk.** Use SQL analytics to segment the loan portfolio by grade, purpose, term, geography, and vintage, and measure default rates and exposure.
4. **Communicate the findings.** Present results in a Power BI dashboard for portfolio monitoring and a Streamlit app for scoring individual loans.
5. **Engineer the work properly.** Keep the code modular, tested, and reproducible, with configuration in environment variables and no hard-coded credentials.

## Dataset (planned)

The project will use the publicly available **LendingClub loan data** (accepted loans, roughly 2007–2018). Acquisition and ingestion are scheduled for Phase 2. Raw data is **not** committed to this repository; instructions for obtaining it will be added in Phase 2.

**Leakage note:** Only features that would be known *at loan origination* will be used for modeling. Post-origination fields (for example payments received or recovery amounts) will be excluded to avoid target leakage.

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
├── docs/                    # Supporting documentation
├── models/                  # Trained model artifacts (git-ignored)
├── notebooks/               # Jupyter notebooks for EDA and experiments
├── reports/figures/         # Generated charts and analysis reports
├── sql/
│   ├── schema/              # Table DDL
│   ├── ingestion/           # Load and cleaning scripts
│   └── analytics/           # Analytical queries (CTEs, window functions)
├── src/risklens/            # Reusable Python package
│   ├── ingestion/           #   data acquisition and DB loading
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
| 2 | LendingClub dataset acquisition and PostgreSQL ingestion | ⏳ Not started |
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
- PostgreSQL 14+ (needed from Phase 2)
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

cp .env.example .env     # then edit .env with your own credentials
```

### Run the tests

```bash
pytest
```

## Results

No results yet. Model performance metrics, statistical findings, and dashboards will be added here once the relevant phases are complete and the numbers can be reproduced.

## Author

**Raymond Pang** · [GitHub @RaymondPang2](https://github.com/RaymondPang2)
