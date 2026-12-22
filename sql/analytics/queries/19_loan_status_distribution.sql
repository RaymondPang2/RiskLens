-- Q19. Loan status distribution at the snapshot.
-- Population: FULL portfolio (every loan), by raw loan_status and the analytic
-- outcome it maps to. Percentages use all loans as the denominator; this is a
-- snapshot mix, not a default rate (38.9% of loans were still Current).
-- Techniques: GROUP BY, window percentage, CASE ordering.
SELECT
    loan_status,
    outcome,
    count(*)                                         AS loans,
    count(*)::NUMERIC / sum(count(*)) OVER ()        AS share_of_loans,
    sum(loan_amnt)                                   AS originated_amount,
    sum(out_prncp)                                   AS outstanding_principal
FROM loan_base
GROUP BY loan_status, outcome
ORDER BY CASE outcome WHEN 'fully_paid' THEN 1 WHEN 'default' THEN 2
                      WHEN 'unresolved' THEN 3 ELSE 4 END, loans DESC;
