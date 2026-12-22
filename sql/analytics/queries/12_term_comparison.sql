-- Q12. How do 36-month and 60-month loans differ?
-- Populations: FULL portfolio for volume, pricing and borrower mix; ELIGIBLE
-- mature cohort for default rates. Because 60-month loans were offered from
-- 2010 and their eligible cohorts end in 2013-09 (36-month: 2015-09), the
-- *_common_window columns restrict both terms to issue months in which both
-- have eligible loans, so the comparison covers the same calendar period.
-- grade_adjusted_default_rate uses the overall eligible grade mix.
-- Techniques: CTEs, IN subquery, HAVING, JOINs, FILTER, CASE, Wilson CI.
WITH common_window AS (
    SELECT issue_month
    FROM loan_base
    WHERE is_eligible
    GROUP BY issue_month
    HAVING count(DISTINCT term_months) = 2
),
grade_weights AS (
    SELECT grade, count(*)::NUMERIC / sum(count(*)) OVER () AS weight
    FROM loan_base
    WHERE is_eligible
    GROUP BY grade
),
adjusted AS (
    SELECT c.term_months, sum(c.rate * w.weight) / sum(w.weight) AS grade_adjusted_default_rate
    FROM (SELECT term_months, grade, avg(default_flag) AS rate
          FROM loan_base WHERE is_eligible GROUP BY term_months, grade) AS c
    JOIN grade_weights AS w ON w.grade = c.grade
    GROUP BY c.term_months
),
portfolio AS (
    SELECT
        term_months,
        count(*)                                                    AS loans,
        sum(loan_amnt)                                              AS originated_amount,
        avg(loan_amnt)                                              AS avg_loan_amount,
        avg(int_rate_pct)                                           AS avg_int_rate_pct,
        avg(installment)                                            AS avg_installment,
        avg(dti_pct)                                                AS avg_dti_pct,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY annual_inc)     AS median_annual_inc,
        avg(CASE WHEN grade IN ('A', 'B') THEN 1.0 ELSE 0.0 END)     AS share_grade_ab,
        avg(CASE WHEN grade IN ('E', 'F', 'G') THEN 1.0 ELSE 0.0 END) AS share_grade_efg,
        min(issue_month)                                            AS first_issue_month,
        max(issue_month) FILTER (WHERE is_eligible)                 AS last_eligible_issue_month,
        count(*) FILTER (WHERE is_eligible)                         AS eligible_loans,
        sum(default_flag)                                           AS defaults,
        count(*) FILTER (WHERE is_eligible
                         AND issue_month IN (SELECT issue_month FROM common_window))
                                                                    AS eligible_loans_common_window,
        sum(default_flag) FILTER (WHERE issue_month IN (SELECT issue_month FROM common_window))
                                                                    AS defaults_common_window
    FROM loan_base
    GROUP BY term_months
)
SELECT
    p.term_months,
    p.loans,
    p.originated_amount,
    p.originated_amount / sum(p.originated_amount) OVER ()   AS share_of_amount,
    p.avg_loan_amount,
    p.avg_int_rate_pct,
    p.avg_installment,
    p.avg_dti_pct,
    p.median_annual_inc,
    p.share_grade_ab,
    p.share_grade_efg,
    p.first_issue_month,
    p.last_eligible_issue_month,
    p.eligible_loans,
    p.defaults,
    p.defaults::NUMERIC / p.eligible_loans                    AS default_rate,
    wilson_lower(p.defaults, p.eligible_loans)                AS default_rate_ci_low,
    wilson_upper(p.defaults, p.eligible_loans)                AS default_rate_ci_high,
    a.grade_adjusted_default_rate,
    (SELECT min(issue_month) FROM common_window)              AS common_window_start,
    (SELECT max(issue_month) FROM common_window)              AS common_window_end,
    p.eligible_loans_common_window,
    p.defaults_common_window::NUMERIC / p.eligible_loans_common_window AS default_rate_common_window
FROM portfolio AS p
JOIN adjusted AS a ON a.term_months = p.term_months
ORDER BY p.term_months;
