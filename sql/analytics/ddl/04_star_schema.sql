-- Star schema for the Power BI semantic model (Phase 8).
-- Executed with search_path set to "<analytics schema>, <source schema>".
--
-- Two fact views share the same dimensions, so model results are never mixed
-- with the historical portfolio:
--   vw_pbi_fact_loan        FULL portfolio, one row per loan. default_flag is
--                           NULL unless the loan is in the eligible mature cohort.
--   vw_pbi_fact_test_score  Phase 7 TEST split only, one row per scored loan.
-- Neither exposes the loan id, state below state level, or income in dollars.
--
-- The model_* tables hold the verified Phase 7 results. They are created empty
-- here and filled by scripts/load_dashboard_data.py. Unlike every other object
-- in this folder they are NOT dropped on rebuild, so a rebuild keeps them.

-- ---------------------------------------------------------------------------
-- Model result tables (loaded from Phase 7 outputs)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS model_test_score (
    loan_id       BIGINT PRIMARY KEY,
    predicted_pd  DOUBLE PRECISION NOT NULL CHECK (predicted_pd BETWEEN 0 AND 1),
    default_flag  SMALLINT NOT NULL CHECK (default_flag IN (0, 1))
);
COMMENT ON TABLE model_test_score IS
    'Frozen final-model PD for each test-split loan (Phase 7). Loan-level: local use only.';

CREATE TABLE IF NOT EXISTS model_info (
    model_label      TEXT PRIMARY KEY,
    pd_threshold     DOUBLE PRECISION NOT NULL,
    test_loans       INTEGER NOT NULL,
    test_first_month DATE NOT NULL,
    test_last_month  DATE NOT NULL,
    roc_auc          DOUBLE PRECISION NOT NULL,
    roc_auc_ci_low   DOUBLE PRECISION NOT NULL,
    roc_auc_ci_high  DOUBLE PRECISION NOT NULL,
    pr_auc           DOUBLE PRECISION NOT NULL,
    ks               DOUBLE PRECISION NOT NULL,
    log_loss         DOUBLE PRECISION NOT NULL,
    brier            DOUBLE PRECISION NOT NULL,
    model_sha256     TEXT NOT NULL
);
COMMENT ON TABLE model_info IS 'One row: frozen final model, illustrative threshold and test metrics.';

CREATE TABLE IF NOT EXISTS model_comparison (
    model_order         INTEGER PRIMARY KEY,
    model_label         TEXT NOT NULL,
    validation_roc_auc  DOUBLE PRECISION,
    test_roc_auc        DOUBLE PRECISION NOT NULL,
    test_roc_auc_ci_low  DOUBLE PRECISION NOT NULL,
    test_roc_auc_ci_high DOUBLE PRECISION NOT NULL,
    test_pr_auc         DOUBLE PRECISION NOT NULL,
    test_ks             DOUBLE PRECISION NOT NULL,
    test_log_loss       DOUBLE PRECISION NOT NULL,
    test_brier          DOUBLE PRECISION NOT NULL
);
COMMENT ON TABLE model_comparison IS 'Phase 7 comparison models on the validation and test splits.';

CREATE TABLE IF NOT EXISTS model_curve (
    curve         TEXT NOT NULL CHECK (curve IN ('roc', 'pr', 'calibration')),
    series        TEXT NOT NULL,
    series_order  INTEGER NOT NULL,
    x             DOUBLE PRECISION NOT NULL,
    y             DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (curve, series, x)
);
COMMENT ON TABLE model_curve IS
    'Test ROC and precision-recall curves on a 1% grid, and calibration by PD decile.';

CREATE TABLE IF NOT EXISTS model_feature_importance (
    importance_rank  INTEGER PRIMARY KEY,
    feature          TEXT NOT NULL,
    feature_label    TEXT NOT NULL,
    mean_abs_shap    DOUBLE PRECISION NOT NULL,
    shap_share       DOUBLE PRECISION NOT NULL
);
COMMENT ON TABLE model_feature_importance IS
    'Global SHAP importance (mean absolute value, log-odds before calibration) per model input.';

-- ---------------------------------------------------------------------------
-- Dimensions (dim_purpose and dim_state from 01_reference_tables.sql are reused)
-- ---------------------------------------------------------------------------

-- Contiguous daily calendar over whole years, as time intelligence requires.
CREATE OR REPLACE VIEW vw_pbi_dim_date AS
SELECT
    CAST(d AS DATE)                              AS date,
    CAST(EXTRACT(YEAR FROM d) AS INTEGER)        AS year,
    to_char(d, '"Q"Q')                           AS quarter,
    to_char(d, 'Mon')                            AS month,
    CAST(EXTRACT(MONTH FROM d) AS INTEGER)       AS month_number,
    CAST(date_trunc('month', d) AS DATE)         AS month_start
FROM generate_series(TIMESTAMP '2007-01-01', TIMESTAMP '2018-12-31', INTERVAL '1 day') AS d;
COMMENT ON VIEW vw_pbi_dim_date IS 'Daily calendar 2007-2018; related to the issue month (first day).';

CREATE OR REPLACE VIEW vw_pbi_dim_grade AS
SELECT
    g.grade || n                                 AS sub_grade,
    g.grade,
    CAST((g.ord - 1) * 5 + n AS INTEGER)         AS sub_grade_order
FROM unnest(ARRAY['A', 'B', 'C', 'D', 'E', 'F', 'G']) WITH ORDINALITY AS g (grade, ord)
CROSS JOIN generate_series(1, 5) AS n;

CREATE OR REPLACE VIEW vw_pbi_dim_term AS
SELECT * FROM (VALUES (36, '36 months'), (60, '60 months')) AS t (term_months, term);

-- Every band type plus a "Missing / invalid" member for loans without a value.
CREATE OR REPLACE VIEW vw_pbi_dim_band AS
SELECT band_type, band_order, band_label FROM dim_band
UNION ALL
SELECT DISTINCT band_type, 99, 'Missing / invalid' FROM dim_band WHERE band_type <> 'predicted_pd';

CREATE OR REPLACE VIEW vw_pbi_dim_population AS
SELECT * FROM (VALUES
    ('eligible',                  1, 'Mature cohort (final outcome)', TRUE),
    ('immature_cohort',           2, 'Too recent to judge',           FALSE),
    ('policy_excluded',           3, 'Retired credit policy',         FALSE),
    ('unresolved_after_maturity', 4, 'Unresolved after maturity',     FALSE),
    ('inconsistent_loan_terms',   5, 'Inconsistent loan terms',       FALSE)
) AS p (population_status, population_order, population, is_mature_cohort);
COMMENT ON VIEW vw_pbi_dim_population IS
    'Which loans may enter a default rate. Only the eligible mature cohort may.';

-- ---------------------------------------------------------------------------
-- Facts
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW vw_pbi_fact_loan AS
SELECT
    issue_month                AS issue_date,
    sub_grade,
    purpose,
    addr_state                 AS state_code,
    term_months,
    income_band_order,
    dti_band_order,
    loan_amount_band_order,
    loan_to_income_band_order,
    revol_util_band_order,
    delinq_band_order,
    population_status,
    outcome,
    loan_amnt                  AS loan_amount,
    int_rate_pct / 100         AS interest_rate,
    dti_pct / 100              AS dti,
    out_prncp                  AS outstanding_principal,
    default_flag
FROM vw_loan_fact;
COMMENT ON VIEW vw_pbi_fact_loan IS
    'FULL portfolio fact (one row per loan, no id). default_flag is NULL outside the mature cohort.';

CREATE OR REPLACE VIEW vw_pbi_fact_test_score AS
SELECT
    f.issue_month              AS issue_date,
    f.sub_grade,
    f.purpose,
    f.addr_state               AS state_code,
    f.term_months,
    f.income_band_order,
    f.dti_band_order,
    f.loan_amount_band_order,
    f.loan_to_income_band_order,
    f.revol_util_band_order,
    f.delinq_band_order,
    b.band_order               AS pd_band_order,
    s.predicted_pd,
    s.default_flag,
    CASE WHEN s.default_flag = 1 THEN 'Defaulted' ELSE 'Fully paid' END  AS actual_outcome,
    CASE WHEN s.predicted_pd >= i.pd_threshold THEN 'Flagged' ELSE 'Not flagged' END
                                                                         AS model_flag
FROM model_test_score AS s
JOIN vw_loan_fact AS f ON f.id = s.loan_id
CROSS JOIN model_info AS i
JOIN dim_band AS b
  ON b.band_type = 'predicted_pd'
 AND s.predicted_pd >= b.lower_bound / 100
 AND (b.upper_bound IS NULL OR s.predicted_pd < b.upper_bound / 100);
COMMENT ON VIEW vw_pbi_fact_test_score IS
    'Phase 7 TEST split fact (one row per scored loan, no id): frozen PD, outcome and PD band.';
