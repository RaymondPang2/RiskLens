-- Q05. Annual origination volume, mix and growth.
-- Population: FULL portfolio. 2007 covers June-December only (first month of
-- data); every other year is complete. Techniques: aggregates, LAG, RANK,
-- percentage of total via window.
WITH yearly AS (
    SELECT
        issue_year,
        count(DISTINCT issue_month)                       AS months_with_originations,
        count(*)                                          AS loans,
        sum(loan_amnt)                                    AS originated_amount,
        avg(loan_amnt)                                    AS avg_loan_amount,
        avg(int_rate_pct)                                 AS avg_int_rate_pct,
        avg(dti_pct)                                      AS avg_dti_pct,
        avg(CASE WHEN term_months = 60 THEN 1.0 ELSE 0.0 END) AS share_60m,
        avg(CASE WHEN grade IN ('A', 'B') THEN 1.0 ELSE 0.0 END) AS share_grade_ab
    FROM loan_base
    GROUP BY issue_year
)
SELECT
    y.*,
    y.originated_amount / sum(y.originated_amount) OVER ()                 AS share_of_total_amount,
    y.originated_amount / LAG(y.originated_amount) OVER (ORDER BY issue_year) - 1
                                                                           AS amount_yoy_growth,
    y.loans::NUMERIC / LAG(y.loans) OVER (ORDER BY issue_year) - 1         AS loans_yoy_growth,
    RANK() OVER (ORDER BY y.originated_amount DESC)                        AS amount_rank
FROM yearly AS y
ORDER BY issue_year;
