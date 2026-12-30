# Streamlit App

An interactive view of the RiskLens results for people without PostgreSQL or Power BI. It runs locally and has not been deployed.

## Run it

From the repository root, with the project environment active:

```bash
streamlit run app/streamlit_app.py --server.address localhost
```

Open http://localhost:8501. `--server.address localhost` keeps the app off your network; Streamlit otherwise listens on every interface.

For the app alone, `pip install -r app/requirements.txt` on Python 3.12 is enough. It pins the versions the models were saved with and contains no database driver.

The prediction page and the fictional examples on the Explainable AI page need two git-ignored files:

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
* Results come from the committed files in `reports/` and from `app/data/`. Tables and models are cached, so each file is read once per server.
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

Check against real loans: 400 validation loans were passed through the app's inputs and compared with the frozen model. For 398 the probability was the same. The other two differ by up to 0.0028, because the computed payment is one cent away from the recorded one and falls on the other side of a tree split.

## Privacy

* No loan records, ids or free text. Every outcome or amount in `app/data/` covers at least 10 loans; smaller groups are pooled, and 2007 to 2009 are shown together.
* A minimum of 10 loans lowers the risk of singling someone out. It is not formal anonymization.
* The three real loans behind the Phase 7 waterfall charts are not used. Example borrowers are invented, and a test checks that none matches a real loan.
* No database connection and no credentials. RiskLens does not store what visitors type, and Streamlit usage statistics are off.

## Before any public deployment

Phase 10 decisions; nothing has been published.

| Item | Status |
|---|---|
| Dataset | Kaggle lists it as CC0, but LendingClub later attached its own terms ([data_source.md](data_source.md)). The app ships aggregates only. Whether those terms affect published aggregates or a model trained on the data has not been legally reviewed. |
| Model files | Not in Git. A deployment has to be given both files. They hold fitted parameters, not loan rows, but publishing them is a separate decision. They are joblib files, which can run code when opened, so load only the hash-checked originals. |
| Git history | `reports/explainability/local_profiles.csv`, figures `p7_16` to `p7_18` and notebook 07 describe three real loans, without ids. Deleting them now would leave them in the history. **Keep the repository private until this is decided.** |
| Hosting | Not tested on a hosting service. The app was run from a clean copy with only `app/requirements.txt` installed, without a database, `.env` or datasets. |
