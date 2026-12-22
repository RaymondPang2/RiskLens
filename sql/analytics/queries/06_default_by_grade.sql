-- Q06. Default risk by LendingClub credit grade.
-- Populations: FULL portfolio for volume and pricing; ELIGIBLE mature cohort
-- for default rates (denominator: eligible loans in the grade).
-- relative_default_rate = grade rate / overall eligible rate (scalar subquery).
-- Techniques: CTEs, JOIN of two aggregates, scalar subquery, RANK, Wilson CI.
WITH portfolio AS (
    SELECT grade,
           count(*)           AS loans,
           sum(loan_amnt)     AS originated_amount,
           avg(int_rate_pct)  AS avg_int_rate_pct
    FROM loan_base
    GROUP BY grade
),
outcomes AS (
    SELECT grade,
           count(*)           AS eligible_loans,
           sum(default_flag)  AS defaults,
           avg(int_rate_pct)  AS eligible_avg_int_rate_pct
    FROM loan_base
    WHERE is_eligible
    GROUP BY grade
)
SELECT
    p.grade,
    p.loans,
    p.originated_amount,
    p.originated_amount / sum(p.originated_amount) OVER ()     AS share_of_amount,
    p.avg_int_rate_pct,
    o.eligible_loans,
    o.defaults,
    o.defaults::NUMERIC / o.eligible_loans                     AS default_rate,
    wilson_lower(o.defaults, o.eligible_loans)                 AS default_rate_ci_low,
    wilson_upper(o.defaults, o.eligible_loans)                 AS default_rate_ci_high,
    (o.defaults::NUMERIC / o.eligible_loans)
        / (SELECT avg(default_flag) FROM loan_base WHERE is_eligible) AS relative_default_rate,
    o.eligible_avg_int_rate_pct,
    RANK() OVER (ORDER BY o.defaults::NUMERIC / o.eligible_loans DESC) AS risk_rank
FROM portfolio AS p
JOIN outcomes AS o ON o.grade = p.grade
ORDER BY p.grade;
