-- Q02. From the full portfolio to the eligible mature cohort.
-- Population: FULL portfolio. Each loan is assigned the first rule that
-- excludes it (Phase 3 order). Shows why default rates are computed on only
-- about a quarter of the loans. Techniques: CASE, window functions (running
-- total, share of total).
WITH counts AS (
    SELECT
        population_status,
        CASE population_status
            WHEN 'policy_excluded'           THEN 1
            WHEN 'immature_cohort'           THEN 2
            WHEN 'unresolved_after_maturity' THEN 3
            WHEN 'inconsistent_loan_terms'   THEN 4
            WHEN 'eligible'                  THEN 5
        END                      AS funnel_order,
        count(*)                 AS loans,
        sum(loan_amnt)           AS originated_amount
    FROM loan_base
    GROUP BY population_status
)
SELECT
    funnel_order,
    population_status,
    loans,
    loans::NUMERIC / sum(loans) OVER ()                                AS share_of_portfolio,
    sum(loans) OVER () - COALESCE(sum(loans) OVER (ORDER BY funnel_order
                                          ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0)
                                                                       AS loans_remaining_before_step,
    originated_amount
FROM counts
ORDER BY funnel_order;
