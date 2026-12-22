-- Q16. Where is loan portfolio exposure concentrated?
-- Population: FULL portfolio. Exposure = originated amount (loan_amnt); also
-- outstanding principal at the 2019-03 snapshot (out_prncp, a descriptive
-- post-origination field). Ten dimensions are unpivoted with CROSS JOIN
-- LATERAL (view vw_loan_segments) and ranked within each dimension.
-- Techniques: view reuse, RANK, cumulative share (running window sum).
SELECT
    dimension,
    segment,
    segment_order,
    loans,
    originated_amount,
    share_of_originated_amount,
    amount_rank,
    sum(share_of_originated_amount) OVER (
        PARTITION BY dimension ORDER BY amount_rank, segment
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)       AS cumulative_share_of_amount,
    outstanding_principal,
    share_of_outstanding
FROM vw_segment_exposure
ORDER BY dimension, amount_rank, segment;
