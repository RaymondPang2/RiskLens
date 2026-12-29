-- loan_base: one row per loan in the source table, standardized for analysis.
--
-- Two populations are flagged here and used throughout Phase 4:
--
--   * Full historical portfolio : every loan in raw.loans (2007-06 to 2018-12).
--     Used for volume, exposure, pricing and borrower-mix statistics.
--   * Eligible mature cohort    : is_eligible = TRUE. Used for every default rate.
--     Same rules as the Phase 3 modelling population (risklens.preprocessing):
--       1. not issued under the retired credit policy;
--       2. matured: full term + 6 months elapsed by the data snapshot;
--       3. resolved: Fully Paid, Charged Off or Default (unresolved loans are
--          excluded, never counted as non-defaults);
--       4. valid loan terms: installment within 5% of the amortization formula.
--
-- The snapshot month is the latest month with any recorded payment
-- (max(last_pymnt_d)), as in Phase 3. out_prncp is a post-origination field:
-- it is carried only to describe current exposure and is never a model input.
--
-- Executed with search_path "<analytics schema>, <source schema>".

DROP MATERIALIZED VIEW IF EXISTS loan_base CASCADE;

CREATE MATERIALIZED VIEW loan_base AS
WITH snapshot AS (
    SELECT max(last_pymnt_d) AS snapshot_month
    FROM loans
),
typed AS (
    SELECT
        l.id,
        l.issue_d                                              AS issue_month,
        CAST(EXTRACT(YEAR FROM l.issue_d) AS INTEGER)          AS issue_year,
        to_char(l.issue_d, 'YYYY-"Q"Q')                         AS issue_quarter,
        CAST(regexp_replace(l.term, '\D', '', 'g') AS INTEGER) AS term_months,
        l.grade,
        l.sub_grade,
        l.purpose,
        l.addr_state,
        CASE WHEN l.home_ownership IN ('ANY', 'NONE') THEN 'OTHER'
             ELSE l.home_ownership END                         AS home_ownership,
        l.verification_status,
        l.application_type,
        l.loan_amnt,
        l.funded_amnt,
        l.int_rate                                             AS int_rate_pct,
        l.installment,
        CASE WHEN l.annual_inc > 0 THEN l.annual_inc END        AS annual_inc,
        CASE WHEN l.dti BETWEEN 0 AND 100 THEN l.dti END         AS dti_pct,
        (l.fico_range_low + l.fico_range_high) / 2.0           AS fico_score,
        CASE WHEN l.annual_inc > 0 THEN 100 * l.loan_amnt / l.annual_inc END
                                                               AS loan_to_income_pct,
        CASE WHEN l.revol_util >= 0 THEN l.revol_util END       AS revol_util_pct,
        l.delinq_2yrs,
        l.loan_status,
        CASE
            WHEN l.loan_status IN ('Charged Off', 'Default')   THEN 'default'
            WHEN l.loan_status = 'Fully Paid'                  THEN 'fully_paid'
            WHEN l.loan_status LIKE 'Does not meet the credit policy.%' THEN 'policy_excluded'
            WHEN l.loan_status IN ('Current', 'In Grace Period',
                                   'Late (16-30 days)', 'Late (31-120 days)') THEN 'unresolved'
            ELSE 'unknown'
        END                                                    AS outcome,
        COALESCE(l.out_prncp, 0)                               AS out_prncp,
        s.snapshot_month,
        -- whole months between origination and snapshot (both are month starts)
        CAST(EXTRACT(YEAR FROM age(s.snapshot_month, l.issue_d)) * 12
             + EXTRACT(MONTH FROM age(s.snapshot_month, l.issue_d)) AS INTEGER)
                                                               AS months_since_issue
    FROM loans AS l
    CROSS JOIN snapshot AS s
),
checked AS (
    SELECT
        t.*,
        CAST(t.issue_month + make_interval(months => t.term_months) AS DATE) AS maturity_month,
        t.months_since_issue >= t.term_months + 6                          AS is_mature,
        -- level payment of a fully amortizing loan on the funded amount
        CASE WHEN t.int_rate_pct > 0 AND t.term_months IN (36, 60) THEN
            CAST(t.funded_amnt AS DOUBLE PRECISION) * (CAST(t.int_rate_pct AS DOUBLE PRECISION) / 1200)
            / (1 - power(1 + CAST(t.int_rate_pct AS DOUBLE PRECISION) / 1200, -t.term_months))
        END                                                                AS implied_installment
    FROM typed AS t
),
flagged AS (
    SELECT
        c.*,
        (c.loan_amnt > 0 AND c.installment > 0 AND c.implied_installment IS NOT NULL
         AND abs(CAST(c.installment AS DOUBLE PRECISION) - c.implied_installment)
             / c.implied_installment <= 0.05)                              AS terms_consistent
    FROM checked AS c
)
SELECT
    f.id,
    f.issue_month,
    f.issue_year,
    f.issue_quarter,
    f.term_months,
    f.grade,
    f.sub_grade,
    f.purpose,
    f.addr_state,
    f.home_ownership,
    f.verification_status,
    f.application_type,
    f.loan_amnt,
    f.funded_amnt,
    f.int_rate_pct,
    f.installment,
    f.annual_inc,
    f.dti_pct,
    f.fico_score,
    f.loan_to_income_pct,
    f.revol_util_pct,
    f.delinq_2yrs,
    COALESCE(bi.band_label, 'Missing / invalid') AS income_band,
    COALESCE(bi.band_order, 99)                  AS income_band_order,
    COALESCE(bd.band_label, 'Missing / invalid') AS dti_band,
    COALESCE(bd.band_order, 99)                  AS dti_band_order,
    COALESCE(ba.band_label, 'Missing / invalid') AS loan_amount_band,
    COALESCE(ba.band_order, 99)                  AS loan_amount_band_order,
    COALESCE(bl.band_order, 99)                  AS loan_to_income_band_order,
    COALESCE(bu.band_order, 99)                  AS revol_util_band_order,
    COALESCE(bq.band_order, 99)                  AS delinq_band_order,
    f.loan_status,
    f.outcome,
    f.out_prncp,
    f.snapshot_month,
    f.months_since_issue,
    f.maturity_month,
    f.is_mature,
    f.terms_consistent,
    -- first rule that excludes the loan, in Phase 3 funnel order
    CASE
        WHEN f.outcome = 'policy_excluded'                  THEN 'policy_excluded'
        WHEN NOT f.is_mature                                THEN 'immature_cohort'
        WHEN f.outcome NOT IN ('default', 'fully_paid')     THEN 'unresolved_after_maturity'
        WHEN NOT f.terms_consistent                         THEN 'inconsistent_loan_terms'
        ELSE 'eligible'
    END                                                     AS population_status,
    (f.outcome IN ('default', 'fully_paid') AND f.is_mature AND f.terms_consistent)
                                                            AS is_eligible,
    CASE WHEN f.outcome IN ('default', 'fully_paid') AND f.is_mature AND f.terms_consistent
         THEN CASE WHEN f.outcome = 'default' THEN 1 ELSE 0 END
    END::SMALLINT                                           AS default_flag
FROM flagged AS f
LEFT JOIN dim_band AS bi
       ON bi.band_type = 'income'
      AND f.annual_inc >= bi.lower_bound
      AND (bi.upper_bound IS NULL OR f.annual_inc < bi.upper_bound)
LEFT JOIN dim_band AS bd
       ON bd.band_type = 'dti'
      AND f.dti_pct >= bd.lower_bound
      AND (bd.upper_bound IS NULL OR f.dti_pct < bd.upper_bound)
LEFT JOIN dim_band AS ba
       ON ba.band_type = 'loan_amount'
      AND f.loan_amnt >= ba.lower_bound
      AND (ba.upper_bound IS NULL OR f.loan_amnt < ba.upper_bound)
LEFT JOIN dim_band AS bl
       ON bl.band_type = 'loan_to_income'
      AND f.loan_to_income_pct >= bl.lower_bound
      AND (bl.upper_bound IS NULL OR f.loan_to_income_pct < bl.upper_bound)
LEFT JOIN dim_band AS bu
       ON bu.band_type = 'revol_util'
      AND f.revol_util_pct >= bu.lower_bound
      AND (bu.upper_bound IS NULL OR f.revol_util_pct < bu.upper_bound)
LEFT JOIN dim_band AS bq
       ON bq.band_type = 'delinq_2yrs'
      AND f.delinq_2yrs >= bq.lower_bound
      AND (bq.upper_bound IS NULL OR f.delinq_2yrs < bq.upper_bound);

CREATE UNIQUE INDEX loan_base_id_uidx      ON loan_base (id);
CREATE INDEX        loan_base_issue_idx    ON loan_base (issue_month);
CREATE INDEX        loan_base_eligible_idx ON loan_base (is_eligible);

COMMENT ON MATERIALIZED VIEW loan_base IS
    'One row per loan: standardized fields, segmentation bands and population flags '
    '(full portfolio vs eligible mature cohort). Refresh after reloading raw.loans.';
COMMENT ON COLUMN loan_base.is_eligible IS
    'TRUE for the eligible mature-cohort population used for every default rate.';
COMMENT ON COLUMN loan_base.default_flag IS
    '1 Charged Off/Default, 0 Fully Paid; NULL when not eligible (never 0 for unresolved).';
COMMENT ON COLUMN loan_base.out_prncp IS
    'Outstanding principal at the snapshot (post-origination; descriptive exposure only).';
