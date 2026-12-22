-- Q15. Quarterly 36-month vintages with a rolling 4-quarter default rate.
-- Population: ELIGIBLE mature cohort, 36-month loans only (the only term with
-- eligible cohorts in every quarter through 2015-Q3). The rolling rate pools
-- defaults and loans over the current and 3 previous quarters (a loan-weighted
-- rolling average), which smooths small early quarters.
-- Techniques: date functions (date_trunc), window frames, NULLIF.
WITH quarterly AS (
    SELECT
        CAST(date_trunc('quarter', issue_month) AS DATE) AS quarter_start,
        issue_quarter,
        count(*)                                         AS eligible_loans,
        sum(default_flag)                                AS defaults,
        avg(int_rate_pct)                                AS avg_int_rate_pct
    FROM loan_base
    WHERE is_eligible AND term_months = 36
    GROUP BY 1, 2
)
SELECT
    quarter_start,
    issue_quarter,
    eligible_loans,
    defaults,
    defaults::NUMERIC / eligible_loans                                       AS default_rate,
    sum(defaults) OVER w4::NUMERIC / NULLIF(sum(eligible_loans) OVER w4, 0)  AS rolling_4q_default_rate,
    avg(avg_int_rate_pct) OVER w4                                            AS rolling_4q_avg_int_rate_pct,
    count(*) OVER w4                                                         AS quarters_in_window
FROM quarterly
WINDOW w4 AS (ORDER BY quarter_start ROWS BETWEEN 3 PRECEDING AND CURRENT ROW)
ORDER BY quarter_start;
