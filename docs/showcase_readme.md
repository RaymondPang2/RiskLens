# RiskLens: Credit Risk Analytics and Loan Default Prediction

RiskLens takes 2.26 million historical loans from a raw file to an explained default model: a PostgreSQL warehouse, SQL analytics, hypothesis tests, machine learning, a Power BI report and a Streamlit app.

**Live demo:** not deployed yet · **Author:** [Raymond Pang](https://github.com/RaymondPang2)

![Default prediction page: a fictional borrower, the estimated probability of default and the reasons for it](reports/figures/p10_03_default_prediction.png)

> **About the data.** The project was built on LendingClub loans. The right to redistribute them could not be established, so this repository contains none of them. The app and everything in `demo/` run on **invented loans**. Results marked "real data" below are summaries of the original work. Not affiliated with LendingClub.

## The problem

A lender wants to know, when a loan is issued, how likely it is to go unpaid, and why. Two traps make this harder than it looks:

* **Unfinished loans.** A recent loan looks fine until it fails. RiskLens computes default rates only from loans whose full term plus six months had passed.
* **Hindsight.** The data include payments and later credit scores. Those 38 columns would give the answer away, so they are never read, and tests enforce it.

## Results on real data

| | |
|---|---|
| Loans loaded into PostgreSQL | 2,260,668, with 33 non-loan rows rejected and logged |
| Loans with a final outcome, used for modeling | 572,922, of which 14.60% defaulted |
| SQL results checked against independent pandas code | 94 of 94 match |
| Hypothesis tests | 16 for seven questions; all significant after Holm correction, 12 large enough to matter |
| Power BI measures checked | 37 of 37 |

**Final test**, run once on 114,159 later loans after every decision was frozen:

| Model | ROC-AUC | PR-AUC | Log loss | Brier |
|---|---|---|---|---|
| **XGBoost, calibrated** | **0.7082** (95% CI 0.7039 to 0.7116) | **0.2888** | **0.3842** | **0.1173** |
| Logistic regression | 0.6987 | 0.2772 | 0.3897 | 0.1187 |
| No-skill baseline | 0.5000 | 0.1483 | 0.4198 | 0.1263 |

The gain over logistic regression is reliable but small. The probabilities are well calibrated: 14.66% predicted on average, 14.83% observed. At an example threshold the model finds 61.9% of defaults, and 25.2% of the loans it flags default.

## How it works

```mermaid
flowchart LR
    CSV["Loan file"] --> PG[("PostgreSQL")]
    PG --> SQL["SQL analytics"] --> BI["Power BI"]
    PG --> FE["Features"] --> ST["Statistical tests"]
    FE --> ML["Model selection"] --> TE["One final test, SHAP"] --> APP["Streamlit app"]
    TE --> BI
```

* **ETL.** Chunked `COPY` load with checksums, constraints, rejected-row logging and an audit trail. Running it twice inserts nothing new.
* **SQL.** A materialized view holds every population rule. Twenty queries use CTEs, window functions, rolling averages and standardization.
* **Statistics.** Welch, Mann-Whitney, chi-square and Cochran-Mantel-Haenszel tests with effect sizes, plus logistic regression with clustered errors.
* **Features.** 76 inputs known at application, 16 of them engineered. Everything learned from data is learned from training loans only.
* **Models.** Four model families tuned on folds in time order, each with and without the lender's own grade and rate.
* **Calibration and SHAP.** Platt scaling fixes the probabilities; SHAP shows what moved each estimate.

More: [architecture](docs/architecture.md) · [methodology and limitations](docs/methodology.md) · [DAX measures](docs/dax_measures.md)

### SQL example

Are newer loans riskier, or is the mix of grades just different? This part of [query 14](sql/analytics/queries/14_vintage_default_rates.sql) holds the grade mix fixed:

```sql
WITH grade_weights AS (
    SELECT term_months, grade,
           count(*)::NUMERIC / sum(count(*)) OVER (PARTITION BY term_months) AS weight
    FROM loan_base
    WHERE is_eligible
    GROUP BY term_months, grade
),
cell AS (
    SELECT issue_year, term_months, grade, avg(default_flag) AS rate
    FROM loan_base
    WHERE is_eligible
    GROUP BY issue_year, term_months, grade
)
SELECT c.issue_year, c.term_months,
       sum(c.rate * w.weight) / sum(w.weight) AS grade_adjusted_default_rate
FROM cell AS c
JOIN grade_weights AS w ON w.term_months = c.term_months AND w.grade = c.grade
GROUP BY c.issue_year, c.term_months;
```

## Power BI report (real data)

A four-page report on a star schema, generated as text files so that it can be reviewed and tested.

![Executive overview page](reports/figures/p8_01_executive_overview.png)

![Credit risk page](reports/figures/p8_02_credit_risk_analysis.png)

[Borrower segmentation](reports/figures/p8_03_borrower_risk_segmentation.png) · [Model performance](reports/figures/p8_04_model_performance.png)

## Streamlit app (synthetic data)

Six pages: portfolio filters, default rates, prediction for a fictional borrower, model performance, SHAP explanations and the method. It needs no database and no account.

![Portfolio overview page](reports/figures/p10_01_portfolio_overview.png)

![Model performance page](reports/figures/p10_04_model_performance.png)

[Credit risk analytics](reports/figures/p10_02_credit_risk_analytics.png) · [Explainable AI](reports/figures/p10_05_explainable_ai.png) · [About](reports/figures/p10_06_about.png)

## Run it

Python 3.12. The app needs nothing else:

```bash
git clone https://github.com/RaymondPang2/RiskLens-Showcase.git
cd RiskLens-Showcase
python -m venv .venv
.venv\Scripts\activate            # macOS or Linux: source .venv/bin/activate
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

For the tests and the synthetic data build:

```bash
pip install -r app/requirements.txt -r requirements.txt -e .
pytest -q                         # tests that need PostgreSQL or the private data skip themselves
python scripts/build_demo.py      # rebuild demo/ from invented loans, under a minute
```

To repeat the real-data work, get the dataset yourself under its own terms, install PostgreSQL, fill in `.env` from `.env.example`, and run `download_data.py`, `setup_database.py`, `ingest.py`, `build_features.py`, `run_analytics.py`, `run_statistics.py`, `train_models.py` and `evaluate_model.py` in `scripts/`.

## Limitations

* Approved loans only. Nothing here describes rejected applicants.
* Tested on 36-month loans from 2015. Other terms, periods and lenders are untested.
* Its strongest inputs are the lender's own grade and rate, so past bias can carry over. The data cannot show whether the model is fair.
* The findings are associations, not causes, and the example threshold rests on invented costs.
* This is a student project. It must not be used for real credit decisions.
