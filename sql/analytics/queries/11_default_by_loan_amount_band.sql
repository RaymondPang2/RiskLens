-- Q11. Which loan amount categories have the highest default rates?
-- Populations: FULL portfolio for volume (loans, shares); ELIGIBLE mature cohort
-- for default rates (denominator: eligible loans in the band).
-- Amount is the requested loan amount (loan_amnt).
-- grade_adjusted_default_rate standardizes each band to the overall eligible
-- grade mix, to show how much of the gradient remains after grade mix.
-- Observational: neither column shows that loan size causes default.
-- Techniques: CTEs, JOIN, CASE, FILTER, window percentage, LAG, Wilson CI.
WITH grade_weights AS (
    SELECT grade, count(*)::NUMERIC / sum(count(*)) OVER () AS weight
    FROM loan_base
    WHERE is_eligible
    GROUP BY grade
),
cell AS (
    SELECT loan_amount_band, grade, avg(default_flag) AS rate
    FROM loan_base
    WHERE is_eligible
    GROUP BY loan_amount_band, grade
),
adjusted AS (
    SELECT c.loan_amount_band, sum(c.rate * w.weight) / sum(w.weight) AS grade_adjusted_default_rate
    FROM cell AS c
    JOIN grade_weights AS w ON w.grade = c.grade
    GROUP BY c.loan_amount_band
),
banded AS (
    SELECT
        loan_amount_band,
        loan_amount_band_order                                    AS band_order,
        count(*)                                        AS loans,
        sum(loan_amnt)                                  AS originated_amount,
        count(*) FILTER (WHERE is_eligible)             AS eligible_loans,
        sum(default_flag)                               AS defaults,
        avg(int_rate_pct) FILTER (WHERE is_eligible)    AS eligible_avg_int_rate_pct,
        avg(CASE WHEN grade IN ('A', 'B') THEN 1.0 ELSE 0.0 END)
            FILTER (WHERE is_eligible)                  AS eligible_share_grade_ab
    FROM loan_base
    GROUP BY loan_amount_band, loan_amount_band_order
)
SELECT
    b.band_order,
    b.loan_amount_band,
    b.loans,
    b.loans::NUMERIC / sum(b.loans) OVER ()                       AS share_of_loans,
    b.originated_amount / sum(b.originated_amount) OVER ()        AS share_of_amount,
    b.eligible_loans,
    b.defaults,
    b.defaults::NUMERIC / NULLIF(b.eligible_loans, 0)             AS default_rate,
    wilson_lower(b.defaults, b.eligible_loans)                    AS default_rate_ci_low,
    wilson_upper(b.defaults, b.eligible_loans)                    AS default_rate_ci_high,
    a.grade_adjusted_default_rate,
    b.defaults::NUMERIC / NULLIF(b.eligible_loans, 0)
        - LAG(b.defaults::NUMERIC / NULLIF(b.eligible_loans, 0)) OVER (ORDER BY b.band_order)
                                                                  AS change_vs_previous_band,
    b.eligible_avg_int_rate_pct,
    b.eligible_share_grade_ab
FROM banded AS b
LEFT JOIN adjusted AS a ON a.loan_amount_band = b.loan_amount_band
ORDER BY b.band_order;
