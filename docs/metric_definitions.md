# Business Intelligence Metrics (Phase 4)

Definitions of every portfolio metric reported in Phase 4 and used by the Power BI dashboard in Phase 8. Each metric states its **population**, **numerator**, **denominator** and **method**, and where it is computed. Values are as of the data snapshot (**2019-03**, the latest month with a recorded payment). Each value below comes from the SQL analytics layer and has been checked against an independent pandas calculation (reports/analytics_validation.md).

## Populations

| Code | Population | Rule | Loans |
|---|---|---|---|
| **FULL** | Full historical portfolio | Every loan in `raw.loans`, issued 2007-06 to 2018-12 | 2,260,668 |
| **ELIG** | Eligible mature cohort | Current credit policy; full term + 6 months elapsed by the snapshot (36-month issued up to 2015-09, 60-month up to 2013-09); final status Fully Paid, Charged Off or Default; installment consistent with loan terms (`loan_base.is_eligible`) | 572,922 |
| **OUT** | Loans with principal outstanding at the snapshot | `out_prncp > 0` | 907,904 |

**Rule for default rates.** A default rate is only ever computed on ELIG. Loans that are still Current, In Grace Period or Late have no final outcome. They are excluded from both numerator and denominator, never counted as non-defaults. (In SQL `default_flag` is NULL for them, and in Power BI `COUNT(default_flag)` gives the right denominator.) Query 20 shows the size of the bias the alternatives would cause.

**Default** = `loan_status` Charged Off or Default (121+ days past due). **Non-default** = Fully Paid.

## Headline KPIs

| Metric | Population | Numerator | Denominator | Method | Value | Source |
|---|---|---|---|---|---|---|
| Number of loans | FULL | count of loans | | count | **2,260,668** | Q01 `total_loans` |
| Total originated amount | FULL | sum of `loan_amnt` | | sum of the requested and approved amount (`funded_amnt` equals it for 99.9% of loans) | **$34.02 bn** ($34,016,115,920) | Q01 |
| Average loan amount | FULL | sum of `loan_amnt` | number of loans | arithmetic mean | **$15,047** (median $12,900) | Q01 |
| Average interest rate | FULL | sum of `int_rate` | number of loans | simple mean of the contractual annual rate | **13.09%** | Q01 |
| Amount-weighted interest rate | FULL | sum of `int_rate × loan_amnt` | sum of `loan_amnt` | weighted mean (the portfolio's average rate per dollar lent) | **13.38%** | Q01 |
| Average debt-to-income ratio | FULL with valid DTI | sum of `dti` | loans with 0 <= DTI <= 100% (2,256,394; 4,274 missing or invalid excluded) | simple mean; DTI excludes the new LendingClub loan | **18.57%** | Q01 |
| Average / median annual income | FULL with income > 0 | sum of `annual_inc` | loans with income > 0 | mean / median of self-reported income | **$78,050 / $65,000** | Q01 |
| Historical default rate (count) | ELIG | defaulted loans (83,668) | eligible loans (572,922) | proportion, 95% Wilson interval | **14.60%** (14.51%-14.70%) | Q01 |
| Historical default rate (amount) | ELIG | `loan_amnt` of defaulted loans | `loan_amnt` of eligible loans | amount-weighted proportion (share of dollars lent that went into loans that defaulted; not a loss rate) | **14.74%** | Q01 |
| Unresolved loans | FULL | loans with status Current, In Grace Period or Late | | count | **912,569** (40.4%) | Q01 |
| Outstanding principal | OUT | sum of `out_prncp` | | sum at snapshot (post-origination field; descriptive only) | **$9.51 bn** | Q01 |
| Eligible share of portfolio | FULL | eligible loans | all loans | proportion | **25.3%** | Q02 |

**Interpreting the default rate.** The historical default rate counts loans whose final status was Charged Off or Default, over each loan's whole life. It is not an annual default rate or a loss rate: it ignores recoveries, timing and the interest received before default.

## Segment metrics

| Metric | Population | Numerator | Denominator | Method | Source |
|---|---|---|---|---|---|
| Segment default rate | ELIG within segment | defaulted loans in segment | eligible loans in segment | proportion with 95% Wilson interval (`wilson_lower/upper`) | Q06-Q14, `vw_segment_default_rates` |
| Relative default rate | ELIG | segment default rate | overall eligible default rate | ratio (1.0 = average) | Q06, `vw_segment_default_rates` |
| Grade-adjusted default rate | ELIG | Σ_g w_g × rate(segment, g) | Σ_g w_g over grades present in the segment | direct standardization; w_g = grade g's share of all eligible loans (for vintages: of eligible loans of the same term). The segment's rate if it had the portfolio's grade mix. | Q08-Q12, Q14 |
| Share of originated amount (concentration by segment) | FULL | `loan_amnt` in segment | `loan_amnt` of all loans | proportion; ranked within dimension | Q16, `vw_segment_exposure` |
| Cumulative share | FULL | sum of shares of the top k segments | | running sum ordered by amount | Q16, Q18 |
| Herfindahl-Hirschman index (HHI) | FULL | Σ (segment share)² | | 1/n for an even spread, 1 for a single segment | Q17 |
| Effective number of segments | FULL | 1 | HHI | number of equal-sized segments with the same HHI | Q17 |
| Top-k share | FULL | amount of the k largest segments | total amount | proportion | Q17 |
| Share of outstanding principal | OUT | `out_prncp` in segment | total `out_prncp` | proportion at snapshot | Q16, Q17 |

Segmentation dimensions: grade, sub-grade, term, purpose (14 values, with labels in `dim_purpose`), income band, DTI band, loan amount band (fixed bands in `dim_band`), home ownership, income verification, state and Census region (`dim_state`).

## Vintage metrics

| Metric | Population | Numerator | Denominator | Method | Source |
|---|---|---|---|---|---|
| Vintage default rate | ELIG, issue year × term | defaults in vintage | eligible loans in vintage | proportion with 95% CI; **terms never pooled** | Q14, `vw_vintage_performance` |
| Vintage coverage | FULL, issue year × term | eligible loans | originated loans | proportion (< 1 for policy-excluded 2007-2010 loans and partial final years) | Q14 |
| Change vs prior vintage | ELIG | rate(year) - rate(year - 1) | | percentage-point difference, same term | Q14 |
| Rolling 4-quarter default rate | ELIG, 36-month, issue quarter | defaults over the current and 3 previous quarters | eligible loans over the same quarters | pooled (loan-weighted) rolling rate | Q15 |
| Vintage maturity | FULL | | | `mature` / `partially mature` / `immature`, depending on whether any loans of the cell are still within term + 6 months | `vw_vintage_performance` |

Vintages from 2016 (36-month) and 2014 (60-month) onward have not matured. They have **no** reported default rate; Q03, Q20 and `vw_vintage_performance` show how much of them is unresolved.

## Origination metrics

| Metric | Population | Method | Source |
|---|---|---|---|
| Monthly loans / amount | FULL | count / sum by `issue_month` over a generated calendar (months with no loans appear as 0) | Q04, `vw_monthly_originations` |
| 3- and 12-month rolling average | FULL | mean over the current and previous 2 or 11 months (window frame) | Q04 |
| Year-over-year growth | FULL | value / value one year earlier - 1 | Q04 (monthly), Q05 (annual) |

2007 covers June-December only; every later year is complete.

## Methodological notes and limitations

* **Snapshot outcomes.** `loan_status` is LendingClub's status at the 2019-03 snapshot. The maturity rule (term + 6 months) leaves only 6 matured loans unresolved, and these are excluded.
* **Accepted loans only.** All rates describe loans LendingClub approved. Rejected applications are not in the data, so segment rates reflect underwriting selection and do not carry over to the applicant population.
* **Observational.** Segment differences are associations. Grade adjustment removes one known source of confounding (risk grade); others remain (income verification, for example, was targeted by LendingClub).
* **Confidence intervals** are 95% Wilson score intervals. They describe sampling precision only, not model or selection uncertainty, and are not hypothesis tests (Phase 5).
* **Joint applications** (120,710 loans, 5.3% of the portfolio) were offered from 2015-10, and 92% were issued in 2017-2018. None are in the eligible cohort. Full-portfolio averages use the primary applicant's income and DTI.
* **Outstanding principal** is a post-origination field. It is used only to describe exposure at the snapshot, never as a model input.
