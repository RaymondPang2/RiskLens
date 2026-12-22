-- Q18. Geographic exposure and observed default rates by state and region.
-- Populations: FULL portfolio for exposure; ELIGIBLE mature cohort for default
-- rates. State is not a model input (fair-lending proxy risk, see Phase 3);
-- it is reported here for portfolio monitoring only.
-- Techniques: JOIN to the state dimension, RANK, window partitions by region,
-- cumulative share, Wilson CI.
WITH state AS (
    SELECT
        s.state_code,
        s.state_name,
        s.census_region,
        count(lb.id)                                  AS loans,
        COALESCE(sum(lb.loan_amnt), 0)                AS originated_amount,
        COALESCE(sum(lb.out_prncp), 0)                AS outstanding_principal,
        count(lb.id) FILTER (WHERE lb.is_eligible)    AS eligible_loans,
        COALESCE(sum(lb.default_flag), 0)             AS defaults
    FROM dim_state AS s
    LEFT JOIN loan_base AS lb ON lb.addr_state = s.state_code
    GROUP BY s.state_code, s.state_name, s.census_region
)
SELECT
    state_code,
    state_name,
    census_region,
    loans,
    originated_amount,
    originated_amount / sum(originated_amount) OVER ()                  AS share_of_amount,
    RANK() OVER (ORDER BY originated_amount DESC)                       AS amount_rank,
    sum(originated_amount) OVER (ORDER BY originated_amount DESC, state_code)
        / sum(originated_amount) OVER ()                                AS cumulative_share_of_amount,
    sum(originated_amount) OVER (PARTITION BY census_region)
        / sum(originated_amount) OVER ()                                AS region_share_of_amount,
    outstanding_principal,
    eligible_loans,
    defaults,
    defaults::NUMERIC / NULLIF(eligible_loans, 0)                       AS default_rate,
    wilson_lower(defaults, eligible_loans)                              AS default_rate_ci_low,
    wilson_upper(defaults, eligible_loans)                              AS default_rate_ci_high,
    sum(defaults) OVER (PARTITION BY census_region)::NUMERIC
        / NULLIF(sum(eligible_loans) OVER (PARTITION BY census_region), 0) AS region_default_rate
FROM state
ORDER BY amount_rank;
