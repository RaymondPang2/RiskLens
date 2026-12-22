-- Q13. 36- vs 60-month default rates within each grade, same issue window.
-- Population: ELIGIBLE mature cohort, issue months in which both terms have
-- eligible loans (correlated EXISTS subquery). Comparing within grade removes
-- the difference in grade mix between the terms; remaining differences can
-- still reflect other borrower differences (observational).
-- Techniques: CTE, correlated EXISTS subquery, conditional aggregation (pivot).
WITH eligible_months AS (
    SELECT issue_month, term_months
    FROM loan_base
    WHERE is_eligible
    GROUP BY issue_month, term_months
)
SELECT
    lb.grade,
    count(*) FILTER (WHERE lb.term_months = 36)                         AS eligible_loans_36m,
    avg(lb.default_flag) FILTER (WHERE lb.term_months = 36)             AS default_rate_36m,
    count(*) FILTER (WHERE lb.term_months = 60)                         AS eligible_loans_60m,
    avg(lb.default_flag) FILTER (WHERE lb.term_months = 60)             AS default_rate_60m,
    avg(lb.default_flag) FILTER (WHERE lb.term_months = 60)
        - avg(lb.default_flag) FILTER (WHERE lb.term_months = 36)       AS difference_60m_minus_36m,
    avg(lb.default_flag) FILTER (WHERE lb.term_months = 60)
        / NULLIF(avg(lb.default_flag) FILTER (WHERE lb.term_months = 36), 0) AS ratio_60m_to_36m,
    avg(lb.int_rate_pct) FILTER (WHERE lb.term_months = 36)             AS avg_int_rate_pct_36m,
    avg(lb.int_rate_pct) FILTER (WHERE lb.term_months = 60)             AS avg_int_rate_pct_60m
FROM loan_base AS lb
WHERE lb.is_eligible
  AND EXISTS (
        SELECT 1
        FROM eligible_months AS other
        WHERE other.issue_month = lb.issue_month
          AND other.term_months <> lb.term_months
  )
GROUP BY lb.grade
ORDER BY lb.grade;
