# SQL Analytics Layer (Phase 4)

The `analytics` schema in PostgreSQL sits on top of `raw.loans`. It holds reference tables, a standardized loan-level materialized view, helper functions and reporting views for SQL analysis and for the Power BI dashboard (Phase 8). Raw data is never modified.

```
raw.loans (2,260,668 loans, 151 columns)
   │
   ▼
analytics.loan_base  (materialized view, one row per loan)
   │   standardized fields · segmentation bands · population flags
   │   (dim_band joined on value ranges)
   ├──► vw_loan_fact, vw_portfolio_kpis, vw_monthly_originations,
   │    vw_vintage_performance, vw_loan_segments ──► vw_segment_default_rates,
   │    vw_segment_exposure, vw_state_summary, vw_population_funnel
   │       (reporting views; dim_state and dim_purpose joined in)
   └──► sql/analytics/queries/*.sql (20 analytical queries)
```

## Build and run

```bash
python scripts/run_analytics.py              # rebuild the analytics schema (~3 min) and run all 20 queries (~1 min)
python scripts/run_analytics.py --skip-build # rerun the queries only
python scripts/validate_analytics.py         # SQL vs independent pandas calculations (~2 min)
```

`run_analytics.py` writes every query result to `reports/analytics/<query>.csv`, with row counts and timings in `reports/analytics/manifest.json`. The build is idempotent: each DDL script drops and recreates its objects, so a rebuild also refreshes `loan_base` after `raw.loans` is reloaded. (`REFRESH MATERIALIZED VIEW analytics.loan_base` refreshes the data only.)

**Portability.** No SQL file names a schema. DDL and queries run with `search_path = analytics, raw` (`risklens.analytics.sql`), so the integration tests build the same layer on synthetic loans in a throwaway schema. To run a query in `psql`:

```sql
SET search_path TO analytics, raw;
\i sql/analytics/queries/06_default_by_grade.sql
```

## Populations

Every object uses one of two populations, and states which:

| Population | Definition | Size | Used for |
|---|---|---|---|
| **Full portfolio** | Every loan in `raw.loans`, issued 2007-06 to 2018-12 | 2,260,668 | Volume, originated amount, pricing, borrower mix, exposure and concentration |
| **Eligible mature cohort** | `loan_base.is_eligible`: (1) not issued under the retired credit policy; (2) full term + 6 months elapsed by the 2019-03 snapshot; (3) final status Fully Paid, Charged Off or Default; (4) installment within 5% of the amortization formula | 572,922 | Every default rate |

The eligible cohort is the Phase 3 modelling population, re-implemented in SQL. Validation confirms that the two select the same 572,922 loan ids. `default_flag` is 1 or 0 only for eligible loans and NULL otherwise, so an unresolved loan can never be counted as a non-default.

## DDL scripts (`sql/analytics/ddl/`, applied in order)

| Script | Objects |
|---|---|
| `00_functions.sql` | `wilson_lower(k, n)`, `wilson_upper(k, n)`: 95% Wilson score interval for a proportion |
| `01_reference_tables.sql` | `dim_state` (51 rows: state, Census region and division), `dim_purpose` (14 rows: label and group), `dim_band` (44 rows: income, DTI, loan amount, loan-to-income, utilization, delinquency and predicted PD bands) |
| `02_loan_base.sql` | Materialized view `loan_base` and its indexes |
| `03_powerbi_views.sql` | Reporting views (below) |
| `04_star_schema.sql` | Star schema and `model_*` result tables for the dashboard (Phase 8, see [dashboard_data_model.md](dashboard_data_model.md)). The `model_*` tables survive a rebuild |

### `loan_base` columns

| Group | Columns |
|---|---|
| Keys and dates | `id`, `issue_month`, `issue_year`, `issue_quarter` (`2015-Q3`), `maturity_month`, `snapshot_month`, `months_since_issue` |
| Loan terms | `term_months` (36/60), `grade`, `sub_grade`, `loan_amnt`, `funded_amnt`, `int_rate_pct`, `installment` |
| Borrower | `purpose`, `addr_state`, `home_ownership` (ANY/NONE become OTHER), `verification_status`, `application_type`, `annual_inc` (NULL if <= 0), `dti_pct` (NULL outside 0-100), `fico_score` (range midpoint), `loan_to_income_pct`, `revol_util_pct`, `delinq_2yrs` |
| Bands | `income_band`, `dti_band`, `loan_amount_band` and their `*_order` sort keys (99 = Missing / invalid) |
| Outcome | `loan_status` (raw), `outcome` (`default`, `fully_paid`, `unresolved`, `policy_excluded`) |
| Population | `is_mature`, `terms_consistent`, `population_status` (first exclusion rule, or `eligible`), `is_eligible`, `default_flag` |
| Exposure | `out_prncp`: outstanding principal at the snapshot. A post-origination field, used only to describe current exposure. It is not a model input, and the Phase 3 feature pipeline never reads it. |

Indexes: unique on `id`; `issue_month`; `is_eligible`.

### Bands

Fixed business conventions, chosen before looking at outcomes and defined once in `src/risklens/analytics/bands.py`. A test checks that `dim_band` matches. Intervals are `[lower, upper)`.

| Band type | Bands |
|---|---|
| Income (USD) | <30k, 30-50k, 50-75k, 75-100k, 100-150k, 150k+ |
| DTI (%) | 0-5, 5-10, 10-15, 15-20, 20-25, 25-30, 30-35, 35+ |
| Loan amount (USD) | <5k, 5-10k, 10-15k, 15-20k, 20-25k, 25-30k, 30k+ |
| Loan-to-income (%), Phase 8 | 0-10, 10-20, 20-30, 30-40, 40-50, 50+ |
| Revolving utilization (%), Phase 8 | 0-20, 20-40, 40-60, 60-80, 80+ |
| Delinquencies in 2 years, Phase 8 | None, 1, 2, 3+ |
| Predicted PD (%), Phase 8 | 0-5, 5-10, 10-15, 15-20, 20-25, 25-30, 30-40, 40+ |

## Reporting views for Power BI (Phase 8)

| View | Grain | Population | Main columns |
|---|---|---|---|
| `vw_loan_fact` | Loan | Full (with `is_eligible`) | All `loan_base` fields plus purpose label/group, state name, Census region/division |
| `vw_portfolio_kpis` | One row | Full + eligible | Headline KPIs (see [business_metrics.md](business_metrics.md)) |
| `vw_monthly_originations` | Issue month × term × grade | Full | Loans, amount, average amount, rate, DTI; `int_rate_x_amount` for weighted averages; eligible loans and defaults |
| `vw_vintage_performance` | Issue year × term × grade | Full + eligible | Originated, immature, unresolved and eligible loans; default rate with 95% CI; `vintage_maturity` (mature / partially mature / immature) |
| `vw_loan_segments` | Loan × dimension | Full | Unpivoted segment membership for 10 dimensions (`CROSS JOIN LATERAL`) |
| `vw_segment_default_rates` | Dimension × segment | Eligible | Eligible loans, defaults, default rate, 95% CI, share, rate relative to the dimension total |
| `vw_segment_exposure` | Dimension × segment | Full | Loans, originated amount and share, rank, outstanding principal and share |
| `vw_state_summary` | State | Full + eligible | Exposure and eligible default rate with Census region and division |
| `vw_population_funnel` | Population status | Full | Loans and amount per exclusion reason |

Segmentation dimensions: grade, term, purpose, income band, DTI band, loan amount band, home ownership, verification status, Census region, state.

**Power BI guidance.** Import `vw_loan_fact` as the fact table. Compute default-rate measures as `SUM(default_flag) / COUNT(default_flag)` (COUNT skips NULLs, so the denominator is eligible loans only), or use `vw_segment_default_rates` directly. Never average `default_flag` over a filter that includes non-eligible loans after replacing NULL with 0. Use the `*_order` columns as sort-by columns for the bands.

## Analytical queries (`sql/analytics/queries/`)

Each file is one read-only `SELECT`. Its header states the business question, the population and the techniques used.

| # | Query | Question | Techniques |
|---|---|---|---|
| 01 | `portfolio_kpis` | Headline KPIs | Aggregates, `FILTER`, `percentile_cont`, scalar subquery |
| 02 | `population_funnel` | How the portfolio reduces to the eligible cohort | `CASE`, running-total window |
| 03 | `status_by_vintage` | Outcome mix and unresolved share by issue year and term | `FILTER`, `CASE`, window percentage |
| 04 | `origination_monthly` | Monthly volume, 3/12-month rolling averages, YoY growth | `generate_series` calendar, `LEFT JOIN`, window frames, `LAG` |
| 05 | `origination_annual` | Annual volume, mix and growth | `LAG`, `RANK`, share of total |
| 06 | `default_by_grade` | Default risk by grade | CTEs, `JOIN` of aggregates, scalar subquery, `RANK`, Wilson CI |
| 07 | `subgrade_rate_vs_default` | Interest rate vs default rate by sub-grade; monotonicity | `LAG`, `CASE` |
| 08 | `default_by_purpose` | Purposes with the highest default rates (observed and grade-adjusted) | Dimension `JOIN`, direct standardization, `DENSE_RANK` |
| 09 | `default_by_income_band` | Income vs default | Band CTEs, grade adjustment, `LAG` |
| 10 | `default_by_dti_band` | DTI vs default | as 09 |
| 11 | `default_by_loan_amount_band` | Loan amount vs default | as 09 |
| 12 | `term_comparison` | 36- vs 60-month loans, overall and in a common issue window | `IN` subquery, `HAVING`, `JOIN`s |
| 13 | `term_by_grade` | Term difference within grade, same issue months | Correlated `EXISTS`, conditional aggregation (pivot) |
| 14 | `vintage_default_rates` | Default rate by vintage and term, observed and grade-adjusted | CTEs, `LAG` over partition, Wilson CI |
| 15 | `vintage_quarterly_rolling` | Quarterly 36-month vintages, rolling 4-quarter pooled rate | `date_trunc`, window frame |
| 16 | `exposure_by_segment` | Exposure by segment with rank and cumulative share | View reuse, `RANK`, running sum |
| 17 | `concentration_indices` | HHI, effective segments, top-k shares by dimension | Derived table, `ROW_NUMBER`, `FILTER`, ordered `array_agg` |
| 18 | `state_exposure` | Geographic exposure and default rates by state and region | Dimension `LEFT JOIN`, partitioned windows, cumulative share |
| 19 | `loan_status_distribution` | Snapshot loan-status mix | Window percentage |
| 20 | `naive_default_rate_bias` | How much the two snapshot shortcuts misstate default rates by vintage | `FILTER`, `CASE`, `NULLIF` |

## Validation

`scripts/validate_analytics.py` recomputes the outputs of 18 queries in pandas without using any SQL from this layer. It also checks that the SQL eligible ids equal those selected by the Phase 3 Python functions. See [reports/analytics_validation.md](../reports/analytics_validation.md). The integration tests (`tests/test_analytics_sql.py`) run every query on synthetic loans with hand-known outcomes.

## Performance notes

Building `loan_base` takes about 3 minutes on the development PC (default PostgreSQL memory settings), mostly reading the 1.8 GB raw table. Each query then takes 0.5-8 s. A first version of query 13 correlated its `EXISTS` subquery with `loan_base` itself and took 190 s. Correlating with a pre-aggregated CTE of eligible (month, term) pairs gives the same result in 1.5 s.
