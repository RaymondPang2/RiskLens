-- Coverage checks run against raw.loans after ingestion.
-- These verify the "Observations for later phases" in reports/data_profile.md.
-- Read-only; run with:  psql -d risklens -f sql/ingestion/coverage_checks.sql

-- Joint applications: first/last origination month and count
SELECT min(issue_d) AS first_issue, max(issue_d) AS last_issue, count(*) AS loans
FROM raw.loans
WHERE application_type = 'Joint App';

-- Joint income is populated only for joint applications
SELECT application_type, count(annual_inc_joint) AS with_joint_income
FROM raw.loans
GROUP BY application_type;

-- Newer bureau attributes: first month reported, and missingness before/after
SELECT min(issue_d) AS first_month_with_open_acc_6m
FROM raw.loans
WHERE open_acc_6m IS NOT NULL;

SELECT issue_d >= DATE '2016-01-01' AS from_2016,
       round(100.0 * count(*) FILTER (WHERE open_acc_6m IS NULL) / count(*), 2) AS pct_missing
FROM raw.loans
WHERE issue_d < DATE '2015-12-01' OR issue_d >= DATE '2016-01-01'
GROUP BY 1;

-- Share of loans still Current, by origination year
SELECT extract(year FROM issue_d)::int AS issue_year,
       count(*) AS loans,
       round(100.0 * count(*) FILTER (WHERE loan_status = 'Current') / count(*), 1) AS pct_current
FROM raw.loans
GROUP BY 1
ORDER BY 1;

-- "Does not meet the credit policy" statuses: origination range
SELECT min(issue_d), max(issue_d), count(*)
FROM raw.loans
WHERE loan_status LIKE 'Does not meet the credit policy%';

-- Values to review in Phase 3
SELECT count(*) FILTER (WHERE dti < 0)            AS dti_negative,
       count(*) FILTER (WHERE dti >= 999)         AS dti_999,
       count(*) FILTER (WHERE dti > 100)          AS dti_over_100,
       count(*) FILTER (WHERE annual_inc = 0)     AS income_zero,
       count(*) FILTER (WHERE annual_inc > 5e6)   AS income_over_5m
FROM raw.loans;

-- Borrower free-text description
SELECT round(100.0 * count("desc") / count(*), 2) AS pct_with_desc, max(issue_d) FILTER (WHERE "desc" IS NOT NULL) AS last_with_desc
FROM raw.loans;
