-- Q20. Why unresolved loans must not be treated as non-defaults.
-- Population: FULL portfolio excluding old-credit-policy loans, by issue year
-- and term. Compares three default-rate definitions:
--   resolved_only_rate  = defaults / (defaults + fully paid), ignoring maturity:
--                         biased upward in young vintages (early defaults
--                         resolve before most repayments);
--   as_non_default_rate = defaults / all loans, counting unresolved loans as
--                         non-defaults: biased downward;
--   eligible_rate       = the mature-cohort rate used everywhere in Phase 4
--                         (NULL where no cohort of that vintage has matured).
-- Techniques: FILTER, CASE, NULLIF, percentage calculations.
SELECT
    issue_year,
    term_months,
    count(*)                                                         AS loans,
    avg(CASE WHEN outcome = 'unresolved' THEN 1.0 ELSE 0.0 END)      AS unresolved_share,
    count(*) FILTER (WHERE outcome = 'default')::NUMERIC
        / NULLIF(count(*) FILTER (WHERE outcome IN ('default', 'fully_paid')), 0)
                                                                     AS resolved_only_rate,
    count(*) FILTER (WHERE outcome = 'default')::NUMERIC / count(*)  AS as_non_default_rate,
    avg(default_flag)                                                AS eligible_rate,
    count(*) FILTER (WHERE is_eligible)                              AS eligible_loans
FROM loan_base
WHERE outcome <> 'policy_excluded'
GROUP BY issue_year, term_months
ORDER BY term_months, issue_year;
