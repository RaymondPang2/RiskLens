# Dashboard Data Model (Phase 8)

A star schema with two fact tables that share the same dimensions. The SQL is in [`04_star_schema.sql`](../sql/analytics/ddl/04_star_schema.sql) and the Power BI side in [`semantic_model.py`](../src/risklens/dashboard/semantic_model.py). Measures: [dax_measures.md](dax_measures.md). Setup: [dashboards/powerbi/README.md](../dashboards/powerbi/README.md).

```
 Date   Grade   Purpose   State   Term   Income / DTI / Loan Amount /
   │      │        │        │      │     Loan-to-Income / Utilization /
   │      │        │        │      │     Delinquency Band
   └──────┴────────┴───┬────┴──────┴──────────┘
             ┌─────────┴──────────┐
             ▼                    ▼
 Population ─► Loans      Test Predictions ◄─ PD Band
        2,260,668 loans     114,159 loans

 Not related to anything: Model Info, Model Comparison, Model Curves, Feature Importance
```

## Three populations, kept apart

| Population | Loans | Where | Used for |
|---|---|---|---|
| Full portfolio | 2,260,668 | `Loans` | Volume, pricing, exposure |
| Mature cohort | 572,922 | `Loans` where `Population[Is Mature Cohort]` is true | Observed default rates |
| Phase 7 test split | 114,159 | `Test Predictions` | Predicted PD and model performance |

`Loans[Default Flag]` is blank outside the mature cohort. A loan that is still current or late therefore never counts as repaid.

**Originated principal** is what was lent. **Outstanding principal** is what was still owed at the 2019-03 snapshot. They are separate columns, measures and cards.

## Tables

| Table | Source | Rows |
|---|---|---|
| Loans (fact) | `vw_pbi_fact_loan`, built on the Phase 4 `vw_loan_fact` | 2,260,668 |
| Test Predictions (fact) | `vw_pbi_fact_test_score` | 114,159 |
| Date | `vw_pbi_dim_date`, one row per day, 2007 to 2018 | 4,383 |
| Grade | `vw_pbi_dim_grade` (grade and sub-grade) | 35 |
| Purpose, State | `dim_purpose`, `dim_state` (Phase 4) | 14, 51 |
| Term | `vw_pbi_dim_term` | 2 |
| Seven band tables | `vw_pbi_dim_band`, one band type each | 5 to 9 |
| Population | `vw_pbi_dim_population` | 5 |
| Model Info, Model Comparison, Model Curves, Feature Importance | `model_*` tables, loaded from Phase 7 by `scripts/load_dashboard_data.py` | 1, 5, 623, 76 |

## Relationships

There are 24. Each is many-to-one from a fact to a dimension, with single-direction filtering. `Population` filters only `Loans`, and `PD Band` filters only `Test Predictions`. Loans join `Date` on the first day of their issue month, the only date precision in the source.

## Design choices

* **No loan id.** It is the largest column to store, no visual needs it, and leaving it out keeps the model less identifiable. SQL confirms one row per loan, so `COUNTROWS` counts loans.
* **Narrow facts.** Labels live in dimensions and key columns are hidden. Income in dollars is not imported, only its band.
* **Explicit measures only.** Implicit sums are switched off, so nobody can average a flag by accident.
* **Fixed bands.** Loan-to-income, utilization and delinquency bands follow the Phase 4 rule: round edges, stored in both `bands.py` and `dim_band`.
* **Year-over-year growth is blank for 2008,** because 2007 covers only seven months. Phase 4 query 05 reports 324% for that year on the partial base.
* **ROC-AUC, PR-AUC and Brier score are stored results.** They cannot react to slicers, so the model page has none. Precision, recall and F1 are calculated by DAX from the predictions.

## Privacy and redistribution review

Kaggle lists the data as CC0, but it comes from LendingClub, whose later terms are not CC0 ([data_source.md](data_source.md)). The project therefore does not redistribute loan rows.

| Item | Finding |
|---|---|
| Dashboard project files | No loan rows, ids or credentials (tested) |
| `.pbix` exports and `.pbi/` cache | Would contain every loan row. Ignored by Git; do not share |
| Dashboard pages and screenshots | Aggregates only. Viewers can export chart totals, not underlying rows |
| `reports/explainability/local_profiles.csv`, figures `p7_16` to `p7_18`, and their copies in notebook 07 and the Phase 7 report | Showed the model inputs of three real loans, without ids. Phase 10 replaced them with invented borrowers. **The old versions are still in Git history** |
| `p7_14` beeswarm and `p7_15` dependence plots | One unlabelled dot per sampled loan. Low risk, but derived from loan-level data |

The GitHub repository was found to be public in Phase 10 (2026-12-30). The full findings are in [privacy_licensing_review.md](privacy_licensing_review.md).

## Limitations

* Default rates cover 36-month loans issued to 2015-09 and 60-month loans issued to 2013-09. Later loans have volume but no default rate.
* The loans were all approved by LendingClub. Nothing here describes rejected applicants.
* Segment differences are associations, not causes.
* Model results cover 36-month loans from five months of 2015. The high-risk threshold rests on assumed costs and is not a lending rule.
