-- Q08. Which loan purposes have the highest observed default rates?
-- Population: ELIGIBLE mature cohort (rates); FULL portfolio (volume share).
-- grade_adjusted_default_rate: direct standardization to the overall eligible
-- grade mix (what the purpose's rate would be if its borrowers had the
-- portfolio's grade mix). It separates purpose differences from grade mix; it
-- does not make the comparison causal. Purposes with fewer than 1,000 eligible
-- loans are ranked last (rank NULL) because their rates are imprecise.
-- Techniques: JOIN to dimension table, CTEs, subquery, DENSE_RANK, Wilson CI.
WITH grade_weights AS (
    SELECT grade, count(*)::NUMERIC / sum(count(*)) OVER () AS weight
    FROM loan_base
    WHERE is_eligible
    GROUP BY grade
),
cell AS (
    SELECT purpose, grade, avg(default_flag) AS rate
    FROM loan_base
    WHERE is_eligible
    GROUP BY purpose, grade
),
adjusted AS (
    SELECT c.purpose,
           sum(c.rate * w.weight) / sum(w.weight) AS grade_adjusted_default_rate
    FROM cell AS c
    JOIN grade_weights AS w ON w.grade = c.grade
    GROUP BY c.purpose
),
outcomes AS (
    SELECT purpose,
           count(*)            AS eligible_loans,
           sum(default_flag)   AS defaults,
           avg(int_rate_pct)   AS avg_int_rate_pct,
           avg(CASE WHEN grade IN ('E', 'F', 'G') THEN 1.0 ELSE 0.0 END) AS share_grade_efg
    FROM loan_base
    WHERE is_eligible
    GROUP BY purpose
),
volume AS (
    SELECT purpose, sum(loan_amnt) / (SELECT sum(loan_amnt) FROM loan_base) AS share_of_portfolio_amount
    FROM loan_base
    GROUP BY purpose
)
SELECT
    o.purpose,
    d.purpose_label,
    d.purpose_group,
    o.eligible_loans,
    o.defaults,
    o.defaults::NUMERIC / o.eligible_loans                       AS default_rate,
    wilson_lower(o.defaults, o.eligible_loans)                   AS default_rate_ci_low,
    wilson_upper(o.defaults, o.eligible_loans)                   AS default_rate_ci_high,
    a.grade_adjusted_default_rate,
    o.avg_int_rate_pct,
    o.share_grade_efg,
    v.share_of_portfolio_amount,
    CASE WHEN o.eligible_loans >= 1000 THEN
        DENSE_RANK() OVER (PARTITION BY o.eligible_loans >= 1000
                           ORDER BY o.defaults::NUMERIC / o.eligible_loans DESC)
    END                                                           AS default_rate_rank
FROM outcomes AS o
JOIN dim_purpose AS d ON d.purpose = o.purpose
JOIN adjusted    AS a ON a.purpose = o.purpose
JOIN volume      AS v ON v.purpose = o.purpose
ORDER BY default_rate DESC;
