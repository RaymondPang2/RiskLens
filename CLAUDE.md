# CLAUDE.md

Guidance for working in the RiskLens repository (credit risk analytics and loan default prediction on LendingClub data, built in 10 phases). Progress and verified results: [PROJECT_STATUS.md](PROJECT_STATUS.md).

## Status

Phases 1-5 are complete: setup, PostgreSQL ingestion, preprocessing and feature engineering, SQL analytics and EDA, statistical analysis and hypothesis testing. Phase 6 (machine learning models) is next. Work on one phase at a time, and do not start modelling before the user asks.

## Environment

* Windows 11. Use the venv interpreter: `.venv/Scripts/python` (Python 3.12, package installed editable from `src/`).
* PostgreSQL 17 on localhost, database `risklens`, role `risklens_app`. Credentials come from `.env` (never hard-code or print them). `risklens.config.get_engine()` returns the engine.
* Data files are git-ignored: `data/raw/` (source CSV), `data/processed/{train,validation,test}.parquet`, `models/*.joblib`.

## Commands

```bash
.venv/Scripts/python -m pytest -q                # 164 tests, ~1 min; integration tests need PostgreSQL
.venv/Scripts/ruff check src scripts tests       # must pass
.venv/Scripts/python scripts/build_features.py   # Phase 3 datasets (~2 min)
.venv/Scripts/python scripts/run_analytics.py    # rebuild analytics schema (~3 min) + run 20 queries
.venv/Scripts/python scripts/run_analytics.py --skip-build
.venv/Scripts/python scripts/validate_analytics.py   # SQL vs pandas, writes reports/analytics_validation.md
.venv/Scripts/python scripts/make_phase4_notebook.py # notebook source is generated, never hand-edited
.venv/Scripts/jupyter nbconvert --to notebook --execute --inplace notebooks/04_sql_analytics_eda.ipynb
.venv/Scripts/python scripts/run_statistics.py      # Phase 5 tests + logit on train only (~1.5 min), writes reports/statistics/
.venv/Scripts/python scripts/make_phase5_notebook.py # then execute notebooks/05_statistical_analysis.ipynb (~2 min)
```

## Architecture

* `raw` schema: `raw.loans` (2,260,668 loans × 151 columns, as published) plus ingestion audit tables. Never modified in place.
* `analytics` schema (`sql/analytics/ddl/`): `loan_base` materialized view (standardized fields, bands, population flags), `dim_state`/`dim_purpose`/`dim_band`, `wilson_lower/upper()`, and `vw_*` reporting views for Power BI.
* `sql/analytics/queries/NN_name.sql`: one read-only `SELECT` per file. Each header states the question, the population and the techniques used.
* `src/risklens/`: `ingestion/` (Phase 2), `preprocessing/` and `features/` (Phase 3), `analytics/` (Phase 4: `sql.py` runner, `bands.py`, `metrics.py`, `validation.py`), `statistics/` (Phase 5: `descriptive.py`, `hypothesis.py` (tests return `TestResult`), `inference.py` (logit, odds ratios, VIF/GVIF), `research.py` (the seven questions, `run_all`)). `modeling/`, `evaluation/` and `explainability/` are empty placeholders for later phases.

## Rules that must not be broken

* **Two populations.** Full portfolio (all loans) is for volume, pricing and exposure only. Default rates use only the **eligible mature cohort** (`loan_base.is_eligible`, or the Phase 3 datasets): current credit policy, full term + 6 months elapsed by the 2019-03 snapshot, final status known, consistent loan terms. That is 572,922 loans, with 36-month loans issued up to 2015-09 and 60-month up to 2013-09. Unresolved loans (Current, Late, Grace) are excluded, **never counted as non-defaults**. `default_flag` is NULL for them.
* **Leakage.** Only origination-time fields may be model inputs. The 38 post-origination columns (payments, recoveries, `out_prncp`, last FICO, hardship, settlement and others) are never read by the feature pipeline; `src/risklens/features/registry.py` records a decision for every column, and tests enforce it. `out_prncp` appears in the analytics layer only to describe snapshot exposure.
* **Test split is untouched** until final evaluation (Phase 7). EDA and any fitted step use `train.parquet` only. Splits are chronological by issue month (train to 2014-12, validation 2015-01 to 04, test 2015-05 to 09).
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
* `reports/statistics/hypothesis_tests.md` is generated by `scripts/run_statistics.py`; never hand-edit it.
* Commits: one commit per phase, message `Phase N: ...`. Push to `origin main` only when asked.
