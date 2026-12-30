# Streamlit App

An interactive view of the RiskLens results for people without PostgreSQL or Power BI. The public version runs on invented loans; the same code shows the real results on the author's computer, where those files are kept.

## Run it

From the repository root, with the project environment active:

```bash
streamlit run app/streamlit_app.py --server.address localhost
```

Open http://localhost:8501. `--server.address localhost` keeps the app off your network; Streamlit otherwise listens on every interface.

For the app alone, `pip install -r app/requirements.txt` on Python 3.12 is enough. It pins the versions the models were saved with and contains no database driver.

With the real results, the prediction page and the fictional examples also need two local files:

| File | Used for |
|---|---|
| `models/final_model.joblib` | Final model: XGBoost with Platt calibration |
| `models/candidate_model_independent.joblib` | Comparison model without LendingClub's grade and rate |

Their SHA-256 must match `reports/evaluation/frozen_decisions.json`, otherwise the app refuses to use them. Without them, those parts show a message and everything else works.

## Pages

| Page | Content | Population |
|---|---|---|
| Portfolio overview | Volume, amount and default rate, filtered by year, grade, purpose and term | Full portfolio for volume, mature cohort for default rates |
| Credit risk analytics | Default rates with 95% intervals, patterns within grades, Phase 5 tests and odds ratios | Mature cohort; Phase 5 results use training loans |
| Default prediction | Estimate and SHAP explanation for a fictional borrower | 36-month loans only |
| Model performance | Test metrics, model comparison, ROC, precision-recall, confusion matrix, calibration | Held-out test loans |
| Explainable AI | Importance, spread, dependence, final against independent model | 20,000 validation loans, and fictional borrowers |
| About and methodology | Data, features, method, limits, privacy | |

## How it is built

* `app/streamlit_app.py` sets up navigation; `app/views/` has one file per page.
* `src/risklens/webapp/` holds the logic, which can be tested without Streamlit pages: `borrower.py` (inputs), `scoring.py` (model and SHAP), `data.py` (tables), `charts.py`, `ui.py`.
* Results come from files in `reports/` and `app/data/`, or from their synthetic counterparts in `demo/`. Tables and models are cached, so each file is read once per server.
* The 2.26 million loans are never loaded. Portfolio filters work on a table of 1,300 pre-aggregated groups.

Rebuild `app/data/` after a change in Phases 3 to 7. This needs PostgreSQL and the Phase 3 datasets:

```bash
python scripts/build_app_data.py
```

The script stops if its totals differ from Phase 4, if its SHAP importance differs from Phase 7, or if a table fails the privacy check. It reads test-set results only from the Phase 7 files and never uses them to choose anything.

## Prediction assumptions

* **36 months only.** Validation and test contain no 60-month loans, so the term cannot be changed.
* **Same features as in training.** Inputs go through the Phase 3 feature code.
* **Every value is visible.** A profile fills all fields with invented values, and the page marks which ones the visitor changed.
* **Derived values.** The monthly payment is computed from amount, rate and term. Credit history is counted back from September 2015, the end of the test period.
* **Blank fields.** The page says what a blank means. For events, such as months since a delinquency, it means none on file. Otherwise the pipeline uses the training median, and the page lists each one.
* **Refused inputs.** Missing required values, values outside the supported range and impossible combinations give a reason and no estimate. Unusual values give a warning.
* **Categories** (lower under 10%, moderate 10-20%, elevated 20-30%, high 30% or more) only help reading. They imply no decision, and the app never recommends approving or rejecting anyone.
* **SHAP values** explain the raw score in log-odds, before calibration. They are not percentage points and not causes.

Check against real loans: the monthly payment is the only input the app has to compute. LendingClub rounded it up to the next cent, and since Phase 10 so does the app. Before that it rounded to the nearest cent, which differed from half of the recorded payments. On all 80,176 validation loans:

| Payment rounded | Payments that differ | Estimates that change | Largest change | Loans crossing the 16.5% threshold |
|---|---|---|---|---|
| To the nearest cent (Phase 9) | 39,926 | 337 | 0.63 points | 1 |
| Up to the cent (now) | 23 | 5 | 0.29 points | 0 |

The 23 that remain have recorded payments that the standard formula does not give.

## Privacy

* No loan records, ids or free text. Every outcome or amount in `app/data/` covers at least 10 loans; smaller groups are pooled, and 2007 to 2009 are shown together.
* A minimum of 10 loans lowers the risk of singling someone out. It is not formal anonymization.
* Example borrowers are invented, and a test checks that none matches a real loan.
* No database connection and no credentials. RiskLens does not store what visitors type, and Streamlit usage statistics are off.

## Synthetic demo

This repository has no real tables or models ([why](privacy_licensing_review.md)). After a fresh clone the app reads `demo/`, which has the same layout and is built by `python scripts/build_demo.py` from invented loans. To choose it when the real tables are present too:

```powershell
$env:RISKLENS_APP_ROOT = "demo"; streamlit run app/streamlit_app.py --server.address localhost
```

The demo tables carry a `synthetic` flag. When it is set, every page shows a banner and the texts change to match. The generator (`src/risklens/demo/generate.py`) uses hand-picked round numbers and never reads real loans. The only real figures in the demo are the 11 summary results in `demo/real_results.json`, shown on the About page.

Hosting: [deployment.md](deployment.md).
