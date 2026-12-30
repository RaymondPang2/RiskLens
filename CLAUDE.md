# CLAUDE.md

Guidance for working in the RiskLens repository (credit risk analytics and loan default prediction on LendingClub data, built in 10 phases). Progress and verified results: [PROJECT_STATUS.md](PROJECT_STATUS.md).

## Status

Phases 1-9 are complete, and so is Phase 10 except for the app deployment (see PROJECT_STATUS.md). **This repository is public.** Restricted files (detailed real-data tables, notebooks, all real-data charts and screenshots, dictionaries, `docs/interview_prep.md`) exist only on the owner's computer and are git-ignored: [docs/privacy_licensing_review.md](docs/privacy_licensing_review.md). Run `scripts/check_release.py` before every push. Never force-add an ignored file, and never rewrite history, push or change visibility without the owner's explicit approval.

## Environment

* Windows 11. Use the venv interpreter: `.venv/Scripts/python` (Python 3.12, package installed editable from `src/`).
* PostgreSQL 17 on localhost, database `risklens`, role `risklens_app`. Credentials come from `.env` (never hard-code or print them). `risklens.config.get_engine()` returns the engine.
* Data files are git-ignored: `data/raw/` (source CSV), `data/processed/{train,validation,test}.parquet`, everything in `models/` (Phase 6 pipelines in `models/phase6/`, `models/candidate_model*.joblib`; Phase 7 `models/final_model.joblib`, `models/phase7/` predictions). Result tables, reports and notebooks are git-ignored too, so back them up: Git no longer does.

## Commands

```bash
.venv/Scripts/python -m pytest -q                # all tests, ~1.5 min; integration tests need PostgreSQL
.venv/Scripts/ruff check src app scripts tests   # must pass
.venv/Scripts/python scripts/build_features.py   # Phase 3 datasets (~2 min)
.venv/Scripts/python scripts/run_analytics.py    # rebuild analytics schema (~3 min) + run 20 queries
.venv/Scripts/python scripts/run_analytics.py --skip-build
.venv/Scripts/python scripts/validate_analytics.py   # SQL vs pandas, writes reports/analytics_validation.md
.venv/Scripts/python scripts/make_phase4_notebook.py # notebook source is generated, never hand-edited
.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace notebooks/04_sql_analytics_eda.ipynb
.venv/Scripts/python scripts/run_statistics.py      # Phase 5 tests + logit on train only (~1.5 min), writes reports/statistics/
.venv/Scripts/python scripts/make_phase5_notebook.py # then execute notebooks/05_statistical_analysis.ipynb (~2 min)
.venv/Scripts/python scripts/train_models.py        # Phase 6: tune + train + compare + save (~80 min), writes reports/modeling/, models/
.venv/Scripts/python scripts/train_models.py --reuse-params  # skip tuning, reuse reports/modeling/best_params.json
.venv/Scripts/python scripts/train_models.py --quick # smoke run on 10% samples, writes logs/phase6_quick/ only
.venv/Scripts/python scripts/make_phase6_notebook.py # then execute notebooks/06_model_training.ipynb (reads saved models)
.venv/Scripts/python scripts/evaluate_model.py      # Phase 7: freeze, test, explain (~4 min); --stage freeze|test|explain|profiles runs one (test and explain can run in parallel; profiles redraws the invented-borrower examples)
.venv/Scripts/python scripts/make_phase7_notebook.py # then execute notebooks/07_model_evaluation_explainability.ipynb
.venv/Scripts/python scripts/load_dashboard_data.py  # Phase 8: Phase 7 results -> analytics.model_* tables
.venv/Scripts/python scripts/build_dashboard.py      # regenerate dashboards/powerbi/ and docs/dax_measures.md
.venv/Scripts/python scripts/validate_dashboard.py   # star schema vs Phase 4/7 and pandas (~30 s); --dax also checks the model open in Desktop
.venv/Scripts/python scripts/build_app_data.py       # Phase 9: aggregate tables in app/data/ (~30 s, needs PostgreSQL and the datasets)
.venv/Scripts/python -m streamlit run app/streamlit_app.py --server.address localhost  # from the repository root
.venv/Scripts/python scripts/build_demo.py           # Phase 10: synthetic demo in demo/ (~40 s, no database or real data)
.venv/Scripts/python scripts/smoke_test_app.py       # server health + all six pages; RISKLENS_APP_ROOT=demo for the public version
.venv/Scripts/python scripts/check_release.py        # only cleared files in Git; --history checks every commit
```

## Architecture

* `raw` schema: `raw.loans` (2,260,668 loans × 151 columns, as published) plus ingestion audit tables. Never modified in place.
* `analytics` schema (`sql/analytics/ddl/`): `loan_base` materialized view (standardized fields, bands, population flags), `dim_state`/`dim_purpose`/`dim_band`, `wilson_lower/upper()`, and `vw_*` reporting views for Power BI.
* `sql/analytics/queries/NN_name.sql`: one read-only `SELECT` per file. Each header states the question, the population and the techniques used.
* `src/risklens/`: `ingestion/` (Phase 2), `preprocessing/` and `features/` (Phase 3), `analytics/` (Phase 4: `sql.py` runner, `bands.py`, `metrics.py`, `validation.py`), `statistics/` (Phase 5: `descriptive.py`, `hypothesis.py` (tests return `TestResult`), `inference.py` (logit, odds ratios, VIF/GVIF), `research.py` (the seven questions, `run_all`)). `modeling/` (Phase 6: `data.py` guarded loader and feature sets, `cv.py` chronological folds, `models.py` specs and pipelines, `imbalance.py`, `tuning.py`, `training.py`, `selection.py`, `persistence.py`, `experiments.py` the run plan), `evaluation/` (Phase 7: `metrics.py` shared PD metrics, `bootstrap.py`, `calibration.py` with `CalibratedPipeline`, `thresholds.py`, `holdout.py` frozen decisions and the only test loader, `segments.py`, `plots.py`), `explainability/` (`shap_values.py`, `importance.py`, `plots.py`), `dashboard/` (Phase 8: `measures.py` every DAX measure, `semantic_model.py` TMDL, `report.py` pages and theme, `labels.py`, `model_results.py` loader, `validation.py`), `webapp/` (Phase 9: `borrower.py` inputs, fictional profiles and checks, `scoring.py` frozen model and SHAP, `data.py` table access, `build.py` offline aggregates and privacy check, `charts.py`, `ui.py`), `demo/` (Phase 10: `generate.py` invented loans, `build.py` runs them through the real code). `app/` holds only the Streamlit entry point, one file per page in `app/views/`, `app/data/` and the pinned `app/requirements.txt`.

## Rules that must not be broken

* **Two populations.** Full portfolio (all loans) is for volume, pricing and exposure only. Default rates use only the **eligible mature cohort** (`loan_base.is_eligible`, or the Phase 3 datasets): current credit policy, full term + 6 months elapsed by the 2019-03 snapshot, final status known, consistent loan terms. That is 572,922 loans, with 36-month loans issued up to 2015-09 and 60-month up to 2013-09. Unresolved loans (Current, Late, Grace) are excluded, **never counted as non-defaults**. `default_flag` is NULL for them.
* **Leakage.** Only origination-time fields may be model inputs. The 38 post-origination columns (payments, recoveries, `out_prncp`, last FICO, hardship, settlement and others) are never read by the feature pipeline; `src/risklens/features/registry.py` records a decision for every column, and tests enforce it. `out_prncp` appears in the analytics layer only to describe snapshot exposure.
* **The test split has been used** for the one final evaluation (Phase 7). Never use it, or its results, to choose or tune anything. It is read only through `risklens.evaluation.holdout.load_test_split`, which needs `reports/evaluation/frozen_decisions.json` and matching model hashes. `write_frozen` refuses to change a decision while `test_metrics.csv` exists; do not delete either file to get round that. EDA and any fitted step use `train.parquet` only; Phase 6 model selection used `validation.parquet`. Modelling code reads splits only through `risklens.modeling.data.load_split`, which refuses `test`. Splits are chronological by issue month (train to 2014-12, validation 2015-01 to 04, test 2015-05 to 09).
* `grade`, `sub_grade` and `int_rate` encode LendingClub's own risk model. `addr_state` and `zip_code` are excluded from models (fair-lending proxy risk).
* **Reporting.** Quote only numbers produced by code in this repo, and verify every number in the text against the outputs before writing it. Describe segment differences as associations, never causes. State the population and denominator of every rate.

## Conventions and gotchas

* SQL files never name a schema. They run with `search_path = <analytics>, <source>` (`risklens.analytics.sql`, and `risklens.db.apply_schema_scripts` for raw DDL), so tests build the same objects in a throwaway `test_*` schema. Keep new SQL schema-free.
* Run analytics SQL through `risklens.analytics.sql.run_sql`/`run_query`. They execute through the DBAPI cursor without parameters, so `%` in `LIKE` or `to_char` is safe. SQLAlchemy's `exec_driver_sql` breaks on `%`.
* Segmentation bands are defined in `src/risklens/analytics/bands.py` **and** `dim_band`. Change both; a test checks they match.
* A new analytical query needs a pandas counterpart in `analytics/validation.py` (`python_results` + `COMPARISONS`). Rerun `validate_analytics.py` and the integration tests afterwards.
* Avoid correlated subqueries against `loan_base` itself (2.26M rows): correlate against a small pre-aggregated CTE instead (query 13 went from 190 s to 1.5 s).
* Rates and shares are fractions in SQL outputs and parquet; `int_rate_pct` and `dti_pct` in `loan_base` are percentages. Phase 3 parquet stores `int_rate` and `dti` as fractions.
* Charts: static PNGs in `reports/figures/` (prefix `pN_`), using the validated palette in the notebook setup cell (blue `#257de0` = fully paid, orange `#f47230` = default) and percent axes that never round tick labels.
* Phase 5 statistics read data only through `research.load_training_data` (refuses any file but `train.parquet`). New columns must be added to `ANALYSIS_COLUMNS`/`INFERENCE_SOURCE_COLUMNS`; a test checks them against the column registry.
* Significance is not materiality: with ~380k loans everything is significant. Report effect sizes with CIs and the default-rate gap; "material" means Holm-significant and a gap of at least `MATERIAL_RATE_DIFF` (2 pp). Logit SEs are clustered by issue month; never put `grade` and `int_rate` in one model (GVIF ~15).
* `reports/statistics/hypothesis_tests.md` is generated by `scripts/run_statistics.py`; never hand-edit it. Same for `reports/modeling/model_comparison.md` (`scripts/train_models.py`).
* Phase 6 models are pipelines `preprocess` (Phase 3 `build_preprocessor`, refitted per CV fold) + `model`, taking the engineered parquet columns. Feature sets: `full` (Phase 3's 76) and `independent` (drops `int_rate`, `sub_grade_num`, `installment` and anything engineered from them, via `lendingclub_derived`). New model inputs must pass `check_feature_set`.
* Imbalance: weighting/undersampling inflate PDs by construction; compare them on ROC-AUC, not log loss. Undersampling happens only inside `fit` (`UnderSampledClassifier`).
* Threshold metrics use the rank threshold (riskiest train-default-rate share of *training* scores), never a cut-off tuned on validation. Candidate selection rules live in `modeling/selection.py`; do not change them after seeing results.
* Tuning checkpoints each search in `models/phase6/tuning_checkpoints/`, keyed by a fingerprint of the inputs: rerun the same `train_models.py` command to resume an interrupted run.
* The final model is `models/final_model.joblib` (uncalibrated pipeline + Platt scaling). SHAP values explain the log-odds *before* calibration. Retraining can change the model hashes (for example under other package versions), and Phase 7 then refuses to run because the committed decisions are locked.
* The 16.5% threshold rests on invented costs: call it illustrative, never a lending rule.
* PSI in `drift_psi.csv`: use `psi_recorded_*` for real shifts. `psi_*` counts missing as a bin and exceeds 1 for bureau fields not collected before 2012.
* shap silently subsamples a background to 100 rows: pass `shap.maskers.Independent(bg, max_samples=len(bg))`.
* sklearn 1.10 deprecates `LogisticRegression(C=...)`: use `alpha` (= 1/C).
* The Power BI files and `docs/dax_measures.md` are generated: edit `src/risklens/dashboard/`, then run `build_dashboard.py` with Desktop closed. A test compares the files with the generator, and saving in Desktop rewrites them. After a layout change, check every page in Desktop and replace the local `reports/figures/p8_*.png` screenshots. A new measure needs a check in `dashboard/validation.py` (a test enforces it).
* Never commit or share a `.pbix` or the `.pbi/` cache: both embed loan rows. The `model_*` tables in `analytics` are not dropped by a rebuild; every other object is.
* The app must run with `app/requirements.txt` alone: nothing it imports may need SQLAlchemy, psycopg2, statsmodels, PostgreSQL or `data/`. Database code belongs in `webapp/build.py`, which the app never imports.
* `app/data/` is generated by `build_app_data.py`, which refuses any outcome or amount for fewer than 10 loans. Never put a loan row or `local_profiles.csv` in the app.
* App numbers come from the result files through `webapp.data`, never typed into a page (the split table on the About page is the exception). Every input goes through `borrower.model_features`, which casts to float32 like the Phase 3 extract: a last-digit difference can cross a tree split.
* App inputs have no `min_value`/`max_value`: the browser would refuse the value silently and leave the old estimate on screen. `borrower.errors` checks ranges.
* **Invented borrowers only.** Published single-borrower examples (app, Phase 7 waterfalls, `local_profiles.csv`) use `borrower.PROFILES`. Never publish a real loan, even without ids.
* The app's data root is `config.APP_ROOT`: `RISKLENS_APP_ROOT` if set, else the repository if `app/data/manifest.json` exists, else `demo/`. The manifest's `synthetic` flag drives the banner and `ui.say(real, synthetic)`. A sentence about results must be true in both modes.
* `demo/` is generated. Its distributions are hand-picked: never fit or tune them to real data. The only real figures there are the summaries in `demo/real_results.json`.
* `monthly_payment` rounds **up** to the cent, as LendingClub did.
* `webapp/ui.py` imports scoring (xgboost, shap) on demand to keep the first page fast. Do not move it to the top.
* CI and a fresh clone have no database, data, models or real results. Tests that need them must skip: `@pytest.mark.real_results` for checks of real results, `needs_models` for models.
* `validate_dashboard.py` without `--dax` rewrites `reports/dashboard_validation.md` without its DAX section: copy the file first; Git does not track it.
* Commits: one commit per phase, message `Phase N: ...`. Push to `origin main` only when asked.
