-- Q14. How have default rates changed across comparable origination cohorts?
-- Population: ELIGIBLE mature cohort, by issue year (vintage) and term. Terms
-- are never pooled, because 60-month loans default more and their share
-- changed over time. coverage = eligible / originated loans of that vintage
-- and term (< 1 for 2007-2010 policy loans and for partial final years:
-- 36-month 2015 covers Jan-Sep, 60-month 2013 covers Jan-Sep).
-- grade_adjusted_default_rate holds the grade mix fixed at the term's overall
-- eligible mix, separating changes in borrower risk mix from changes within
-- grades. Techniques: CTEs, JOINs, LAG, window partition, Wilson CI.
WITH grade_weights AS (
    SELECT term_months, grade,
           count(*)::NUMERIC / sum(count(*)) OVER (PARTITION BY term_months) AS weight
    FROM loan_base
    WHERE is_eligible
    GROUP BY term_months, grade
),
cell AS (
    SELECT issue_year, term_months, grade, avg(default_flag) AS rate
    FROM loan_base
    WHERE is_eligible
    GROUP BY issue_year, term_months, grade
),
adjusted AS (
    SELECT c.issue_year, c.term_months,
           sum(c.rate * w.weight) / sum(w.weight) AS grade_adjusted_default_rate
    FROM cell AS c
    JOIN grade_weights AS w ON w.term_months = c.term_months AND w.grade = c.grade
    GROUP BY c.issue_year, c.term_months
),
vintage AS (
    SELECT
        issue_year,
        term_months,
        count(*)                                        AS originated_loans,
        count(*) FILTER (WHERE is_eligible)             AS eligible_loans,
        sum(default_flag)                               AS defaults,
        min(issue_month) FILTER (WHERE is_eligible)     AS first_eligible_month,
        max(issue_month) FILTER (WHERE is_eligible)     AS last_eligible_month,
        avg(int_rate_pct) FILTER (WHERE is_eligible)    AS avg_int_rate_pct,
        avg(CASE WHEN grade IN ('A', 'B') THEN 1.0 ELSE 0.0 END)
            FILTER (WHERE is_eligible)                  AS share_grade_ab
    FROM loan_base
    GROUP BY issue_year, term_months
)
SELECT
    v.issue_year,
    v.term_months,
    v.originated_loans,
    v.eligible_loans,
    v.eligible_loans::NUMERIC / v.originated_loans                AS coverage,
    v.first_eligible_month,
    v.last_eligible_month,
    v.defaults,
    v.defaults::NUMERIC / v.eligible_loans                         AS default_rate,
    wilson_lower(v.defaults, v.eligible_loans)                     AS default_rate_ci_low,
    wilson_upper(v.defaults, v.eligible_loans)                     AS default_rate_ci_high,
    a.grade_adjusted_default_rate,
    v.defaults::NUMERIC / v.eligible_loans
        - LAG(v.defaults::NUMERIC / v.eligible_loans)
              OVER (PARTITION BY v.term_months ORDER BY v.issue_year) AS change_vs_prior_vintage,
    v.avg_int_rate_pct,
    v.share_grade_ab
FROM vintage AS v
JOIN adjusted AS a ON a.issue_year = v.issue_year AND a.term_months = v.term_months
WHERE v.eligible_loans > 0
ORDER BY v.term_months, v.issue_year;
