-- Q04. Monthly origination volume with rolling averages.
-- Population: FULL portfolio. A generated calendar of months is LEFT JOINed so
-- that any month without originations would appear as zero rather than be
-- skipped by the rolling windows. Techniques: generate_series (date series),
-- LEFT JOIN, window frames (3- and 12-month rolling averages), running total,
-- LAG for year-over-year change.
WITH calendar AS (
    SELECT CAST(m AS DATE) AS issue_month
    FROM generate_series((SELECT min(issue_month) FROM loan_base),
                         (SELECT max(issue_month) FROM loan_base),
                         INTERVAL '1 month') AS g (m)
),
monthly AS (
    SELECT
        issue_month,
        count(*)                                        AS loans,
        sum(loan_amnt)                                  AS originated_amount,
        count(*) FILTER (WHERE term_months = 60)        AS loans_60m
    FROM loan_base
    GROUP BY issue_month
)
SELECT
    c.issue_month,
    COALESCE(m.loans, 0)                                            AS loans,
    COALESCE(m.originated_amount, 0)                                AS originated_amount,
    COALESCE(m.loans_60m, 0)::NUMERIC / NULLIF(m.loans, 0)          AS share_60m,
    avg(COALESCE(m.loans, 0)) OVER w3                               AS loans_rolling_3m,
    avg(COALESCE(m.loans, 0)) OVER w12                              AS loans_rolling_12m,
    avg(COALESCE(m.originated_amount, 0)) OVER w12                  AS amount_rolling_12m,
    sum(COALESCE(m.originated_amount, 0)) OVER (ORDER BY c.issue_month) AS cumulative_amount,
    COALESCE(m.loans, 0)::NUMERIC
        / NULLIF(LAG(COALESCE(m.loans, 0), 12) OVER (ORDER BY c.issue_month), 0) - 1
                                                                    AS loans_yoy_growth
FROM calendar AS c
LEFT JOIN monthly AS m ON m.issue_month = c.issue_month
WINDOW w3  AS (ORDER BY c.issue_month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW),
       w12 AS (ORDER BY c.issue_month ROWS BETWEEN 11 PRECEDING AND CURRENT ROW)
ORDER BY c.issue_month;
