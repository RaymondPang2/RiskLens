-- Q01. Headline portfolio KPIs.
-- Populations:
--   FULL portfolio (all loans in raw.loans) for volume, size, pricing and DTI;
--   ELIGIBLE mature cohort (loan_base.is_eligible) for the default rate.
-- Denominators: average DTI uses loans with a valid DTI (0-100%); the default
-- rate uses eligible loans only, so unresolved loans are never counted as
-- non-defaults. Techniques: aggregate functions, FILTER, ordered-set aggregate,
-- scalar subquery.
SELECT
    count(*)                                                      AS total_loans,
    sum(loan_amnt)                                                AS total_originated_amount,
    avg(loan_amnt)                                                AS avg_loan_amount,
    percentile_cont(0.5) WITHIN GROUP (ORDER BY loan_amnt)        AS median_loan_amount,
    avg(int_rate_pct)                                             AS avg_int_rate_pct,
    sum(int_rate_pct * loan_amnt) / sum(loan_amnt)                AS amount_weighted_int_rate_pct,
    avg(dti_pct)                                                  AS avg_dti_pct,
    count(dti_pct)                                                AS loans_with_valid_dti,
    avg(annual_inc)                                               AS avg_annual_inc,
    percentile_cont(0.5) WITHIN GROUP (ORDER BY annual_inc)       AS median_annual_inc,
    min(issue_month)                                              AS first_issue_month,
    max(issue_month)                                              AS last_issue_month,
    (SELECT max(snapshot_month) FROM loan_base)                   AS snapshot_month,
    count(*) FILTER (WHERE outcome = 'unresolved')                AS unresolved_loans,
    sum(out_prncp)                                                AS outstanding_principal,
    count(*) FILTER (WHERE is_eligible)                           AS eligible_loans,
    sum(default_flag)                                             AS eligible_defaults,
    avg(default_flag)                                             AS eligible_default_rate,
    wilson_lower(sum(default_flag), count(*) FILTER (WHERE is_eligible)) AS eligible_default_rate_ci_low,
    wilson_upper(sum(default_flag), count(*) FILTER (WHERE is_eligible)) AS eligible_default_rate_ci_high,
    sum(loan_amnt) FILTER (WHERE is_eligible)                     AS eligible_originated_amount,
    sum(loan_amnt) FILTER (WHERE default_flag = 1)
        / sum(loan_amnt) FILTER (WHERE is_eligible)               AS eligible_amount_default_rate
FROM loan_base;
