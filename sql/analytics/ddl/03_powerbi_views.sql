-- Reporting views for the Power BI dashboard (Phase 8) and ad-hoc analysis.
-- Executed with search_path set to "<analytics schema>, <source schema>".
--
-- Naming: vw_<grain>. Every view states its population:
--   FULL     = full historical portfolio (every loan in raw.loans)
--   ELIGIBLE = eligible mature cohort (loan_base.is_eligible); the only
--              population on which default rates are computed.
-- Rates and shares are fractions in [0, 1]; *_pct columns are percentages.
-- Definitions of every metric: docs/business_metrics.md.

-- ---------------------------------------------------------------------------
-- vw_loan_fact  (grain: loan; FULL, with eligibility flag)
-- Loan-level fact table with dimension labels joined in. Power BI can filter
-- is_eligible = TRUE for default measures and use all rows for volume measures.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_loan_fact AS
SELECT
    lb.id,
    lb.issue_month,
    lb.issue_year,
    lb.issue_quarter,
    lb.term_months,
    lb.grade,
    lb.sub_grade,
    lb.purpose,
    p.purpose_label,
    p.purpose_group,
    lb.addr_state,
    s.state_name,
    s.census_region,
    s.census_division,
    lb.home_ownership,
    lb.verification_status,
    lb.application_type,
    lb.loan_amnt,
    lb.funded_amnt,
    lb.int_rate_pct,
    lb.installment,
    lb.annual_inc,
    lb.dti_pct,
    lb.fico_score,
    lb.income_band,
    lb.income_band_order,
    lb.dti_band,
    lb.dti_band_order,
    lb.loan_amount_band,
    lb.loan_amount_band_order,
    lb.loan_status,
    lb.outcome,
    lb.population_status,
    lb.is_eligible,
    lb.default_flag,
    lb.out_prncp,
    lb.months_since_issue,
    lb.maturity_month,
    lb.loan_to_income_band_order,
    lb.revol_util_band_order,
    lb.delinq_band_order
FROM loan_base AS lb
LEFT JOIN dim_purpose AS p ON p.purpose = lb.purpose
LEFT JOIN dim_state   AS s ON s.state_code = lb.addr_state;

COMMENT ON VIEW vw_loan_fact IS
    'Loan-level fact table (all loans) with purpose and state labels; filter is_eligible for default rates.';

-- ---------------------------------------------------------------------------
-- vw_portfolio_kpis  (grain: one row; FULL and ELIGIBLE columns)
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_portfolio_kpis AS
SELECT
    -- FULL portfolio
    count(*)                                                     AS total_loans,
    sum(loan_amnt)                                               AS total_originated_amount,
    avg(loan_amnt)                                               AS avg_loan_amount,
    percentile_cont(0.5) WITHIN GROUP (ORDER BY loan_amnt)       AS median_loan_amount,
    avg(int_rate_pct)                                            AS avg_int_rate_pct,
    sum(int_rate_pct * loan_amnt) / sum(loan_amnt)               AS amount_weighted_int_rate_pct,
    avg(dti_pct)                                                 AS avg_dti_pct,
    count(dti_pct)                                               AS loans_with_valid_dti,
    min(issue_month)                                             AS first_issue_month,
    max(issue_month)                                             AS last_issue_month,
    max(snapshot_month)                                          AS snapshot_month,
    count(*) FILTER (WHERE outcome = 'unresolved')               AS unresolved_loans,
    sum(out_prncp)                                               AS outstanding_principal,
    -- ELIGIBLE mature cohort
    count(*) FILTER (WHERE is_eligible)                          AS eligible_loans,
    sum(default_flag)                                            AS eligible_defaults,
    avg(default_flag)                                            AS eligible_default_rate,
    sum(loan_amnt) FILTER (WHERE is_eligible)                    AS eligible_originated_amount,
    sum(loan_amnt) FILTER (WHERE default_flag = 1)
        / sum(loan_amnt) FILTER (WHERE is_eligible)              AS eligible_amount_default_rate
FROM loan_base;

COMMENT ON VIEW vw_portfolio_kpis IS 'Headline KPIs; see docs/business_metrics.md for definitions.';

-- ---------------------------------------------------------------------------
-- vw_monthly_originations  (grain: issue month x term x grade; FULL)
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_monthly_originations AS
SELECT
    issue_month,
    issue_year,
    term_months,
    grade,
    count(*)                                        AS loans,
    sum(loan_amnt)                                  AS originated_amount,
    avg(loan_amnt)                                  AS avg_loan_amount,
    avg(int_rate_pct)                               AS avg_int_rate_pct,
    sum(int_rate_pct * loan_amnt)                   AS int_rate_x_amount,  -- for weighted averages
    avg(dti_pct)                                    AS avg_dti_pct,
    count(*) FILTER (WHERE is_eligible)             AS eligible_loans,
    sum(default_flag)                               AS eligible_defaults
FROM loan_base
GROUP BY issue_month, issue_year, term_months, grade;

COMMENT ON VIEW vw_monthly_originations IS
    'Origination volume and pricing by month, term and grade (all loans), with eligible counts.';

-- ---------------------------------------------------------------------------
-- vw_vintage_performance  (grain: issue year x term x grade; FULL + ELIGIBLE)
-- Shows how much of each vintage is eligible, so immature vintages are visible
-- rather than silently reported with a misleading default rate.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_vintage_performance AS
SELECT
    issue_year,
    term_months,
    grade,
    count(*)                                                     AS originated_loans,
    sum(loan_amnt)                                               AS originated_amount,
    count(*) FILTER (WHERE population_status = 'immature_cohort') AS immature_loans,
    count(*) FILTER (WHERE outcome = 'unresolved')               AS unresolved_loans,
    count(*) FILTER (WHERE is_eligible)                          AS eligible_loans,
    sum(default_flag)                                            AS eligible_defaults,
    avg(default_flag)                                            AS eligible_default_rate,
    wilson_lower(sum(default_flag), count(*) FILTER (WHERE is_eligible)) AS default_rate_ci_low,
    wilson_upper(sum(default_flag), count(*) FILTER (WHERE is_eligible)) AS default_rate_ci_high,
    CASE
        WHEN count(*) FILTER (WHERE is_eligible) = 0 THEN 'immature'
        WHEN count(*) FILTER (WHERE population_status = 'immature_cohort') > 0
            THEN 'partially mature'
        ELSE 'mature'
    END                                                          AS vintage_maturity
FROM loan_base
GROUP BY issue_year, term_months, grade;

COMMENT ON VIEW vw_vintage_performance IS
    'Vintage (issue year) x term x grade: volume, maturity and eligible default rate with 95% Wilson CI.';

-- ---------------------------------------------------------------------------
-- Shared unpivot of the segmentation dimensions (one row per loan x dimension).
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_loan_segments AS
SELECT
    lb.id,
    d.dimension,
    d.segment,
    d.segment_order,
    lb.loan_amnt,
    lb.out_prncp,
    lb.int_rate_pct,
    lb.is_eligible,
    lb.default_flag
FROM loan_base AS lb
LEFT JOIN dim_state   AS s ON s.state_code = lb.addr_state
LEFT JOIN dim_purpose AS p ON p.purpose = lb.purpose
CROSS JOIN LATERAL (VALUES
    ('grade',               lb.grade,                    0),
    ('term',                lb.term_months || ' months', lb.term_months),
    ('purpose',             p.purpose_label,             0),
    ('income_band',         lb.income_band,              lb.income_band_order),
    ('dti_band',            lb.dti_band,                 lb.dti_band_order),
    ('loan_amount_band',    lb.loan_amount_band,         lb.loan_amount_band_order),
    ('home_ownership',      lb.home_ownership,           0),
    ('verification_status', lb.verification_status,      0),
    ('census_region',       s.census_region,             0),
    ('state',               lb.addr_state,               0)
) AS d (dimension, segment, segment_order);

COMMENT ON VIEW vw_loan_segments IS
    'Long (unpivoted) loan x segmentation-dimension rows; base for the segment views.';

-- ---------------------------------------------------------------------------
-- vw_segment_default_rates  (grain: dimension x segment; ELIGIBLE)
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_segment_default_rates AS
WITH seg AS (
    SELECT
        dimension,
        segment,
        min(segment_order)          AS segment_order,
        count(*)                    AS eligible_loans,
        sum(default_flag)           AS defaults,
        sum(loan_amnt)              AS eligible_amount,
        avg(int_rate_pct)           AS avg_int_rate_pct
    FROM vw_loan_segments
    WHERE is_eligible
    GROUP BY dimension, segment
)
SELECT
    dimension,
    segment,
    segment_order,
    eligible_loans,
    defaults,
    defaults::NUMERIC / eligible_loans                                 AS default_rate,
    wilson_lower(defaults, eligible_loans)                             AS default_rate_ci_low,
    wilson_upper(defaults, eligible_loans)                             AS default_rate_ci_high,
    eligible_loans::NUMERIC / sum(eligible_loans) OVER (PARTITION BY dimension)
                                                                       AS share_of_eligible_loans,
    (defaults::NUMERIC / eligible_loans)
        / (sum(defaults) OVER (PARTITION BY dimension)::NUMERIC
           / sum(eligible_loans) OVER (PARTITION BY dimension))        AS relative_default_rate,
    avg_int_rate_pct
FROM seg;

COMMENT ON VIEW vw_segment_default_rates IS
    'Eligible mature-cohort default rate by segment for 10 dimensions, with 95% Wilson CI.';

-- ---------------------------------------------------------------------------
-- vw_segment_exposure  (grain: dimension x segment; FULL)
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_segment_exposure AS
WITH seg AS (
    SELECT
        dimension,
        segment,
        min(segment_order)  AS segment_order,
        count(*)            AS loans,
        sum(loan_amnt)      AS originated_amount,
        sum(out_prncp)      AS outstanding_principal
    FROM vw_loan_segments
    GROUP BY dimension, segment
)
SELECT
    dimension,
    segment,
    segment_order,
    loans,
    originated_amount,
    originated_amount / sum(originated_amount) OVER (PARTITION BY dimension) AS share_of_originated_amount,
    RANK() OVER (PARTITION BY dimension ORDER BY originated_amount DESC)     AS amount_rank,
    outstanding_principal,
    outstanding_principal / NULLIF(sum(outstanding_principal) OVER (PARTITION BY dimension), 0)
                                                                            AS share_of_outstanding
FROM seg;

COMMENT ON VIEW vw_segment_exposure IS
    'Originated amount and snapshot outstanding principal by segment (all loans), with shares and ranks.';

-- ---------------------------------------------------------------------------
-- vw_state_summary  (grain: state; FULL exposure + ELIGIBLE default rate)
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_state_summary AS
SELECT
    s.state_code,
    s.state_name,
    s.census_region,
    s.census_division,
    count(lb.id)                                  AS loans,
    COALESCE(sum(lb.loan_amnt), 0)                AS originated_amount,
    COALESCE(sum(lb.out_prncp), 0)                AS outstanding_principal,
    count(lb.id) FILTER (WHERE lb.is_eligible)    AS eligible_loans,
    sum(lb.default_flag)                          AS eligible_defaults,
    avg(lb.default_flag)                          AS eligible_default_rate
FROM dim_state AS s
LEFT JOIN loan_base AS lb ON lb.addr_state = s.state_code
GROUP BY s.state_code, s.state_name, s.census_region, s.census_division;

COMMENT ON VIEW vw_state_summary IS
    'Exposure (all loans) and eligible default rate per state, with Census region and division.';

-- ---------------------------------------------------------------------------
-- vw_population_funnel  (grain: population status; FULL)
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_population_funnel AS
SELECT
    population_status,
    CASE population_status
        WHEN 'policy_excluded'           THEN 1
        WHEN 'immature_cohort'           THEN 2
        WHEN 'unresolved_after_maturity' THEN 3
        WHEN 'inconsistent_loan_terms'   THEN 4
        WHEN 'eligible'                  THEN 5
    END                                                   AS funnel_order,
    count(*)                                              AS loans,
    count(*)::NUMERIC / sum(count(*)) OVER ()             AS share_of_portfolio,
    sum(loan_amnt)                                        AS originated_amount
FROM loan_base
GROUP BY population_status;

COMMENT ON VIEW vw_population_funnel IS
    'How the full portfolio splits into the eligible mature cohort and each exclusion reason.';
