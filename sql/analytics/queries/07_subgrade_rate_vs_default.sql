-- Q07. Interest rate versus observed default rate by sub-grade.
-- Population: ELIGIBLE mature cohort. Checks whether pricing and observed
-- default risk rise together across the 35 sub-grades. step_change is the
-- change in default rate from the previous (less risky) sub-grade; a negative
-- value is a break in monotonicity. Techniques: LAG, window aggregates, CASE.
WITH sg AS (
    SELECT
        sub_grade,
        grade,
        count(*)            AS eligible_loans,
        sum(default_flag)   AS defaults,
        avg(int_rate_pct)   AS avg_int_rate_pct
    FROM loan_base
    WHERE is_eligible
    GROUP BY sub_grade, grade
)
SELECT
    sub_grade,
    grade,
    eligible_loans,
    defaults,
    defaults::NUMERIC / eligible_loans                             AS default_rate,
    wilson_lower(defaults, eligible_loans)                         AS default_rate_ci_low,
    wilson_upper(defaults, eligible_loans)                         AS default_rate_ci_high,
    avg_int_rate_pct,
    avg_int_rate_pct / 100 - defaults::NUMERIC / eligible_loans    AS rate_minus_default_rate,
    defaults::NUMERIC / eligible_loans
        - LAG(defaults::NUMERIC / eligible_loans) OVER (ORDER BY sub_grade) AS step_change,
    CASE WHEN defaults::NUMERIC / eligible_loans
              < LAG(defaults::NUMERIC / eligible_loans) OVER (ORDER BY sub_grade)
         THEN 'non-monotone' ELSE 'ok' END                         AS monotonicity
FROM sg
ORDER BY sub_grade;
