-- Q03. Loan outcome mix by origination year and term (snapshot 2019-03).
-- Population: FULL portfolio. Shows how many loans in each vintage are still
-- unresolved at the snapshot, and therefore why recent vintages cannot yield
-- an unbiased default rate: counting their unresolved loans as non-defaults
-- would understate risk. Techniques: CASE, FILTER, window percentage.
SELECT
    issue_year,
    term_months,
    count(*)                                                       AS loans,
    count(*) FILTER (WHERE outcome = 'fully_paid')                 AS fully_paid,
    count(*) FILTER (WHERE outcome = 'default')                    AS defaulted,
    count(*) FILTER (WHERE outcome = 'unresolved')                 AS unresolved,
    count(*) FILTER (WHERE outcome = 'policy_excluded')            AS policy_excluded,
    avg(CASE WHEN outcome = 'unresolved' THEN 1.0 ELSE 0.0 END)    AS unresolved_share,
    avg(CASE WHEN is_mature THEN 1.0 ELSE 0.0 END)                 AS mature_share,
    count(*) FILTER (WHERE is_eligible)                            AS eligible_loans,
    count(*)::NUMERIC / sum(count(*)) OVER (PARTITION BY term_months) AS share_of_term_volume
FROM loan_base
GROUP BY issue_year, term_months
ORDER BY term_months, issue_year;
