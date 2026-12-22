-- Q17. Concentration indices by dimension.
-- Population: FULL portfolio (originated amount) and loans outstanding at the
-- snapshot (outstanding principal). Herfindahl-Hirschman index HHI = sum of
-- squared segment shares (1/n = evenly spread, 1 = a single segment);
-- effective_segments = 1 / HHI. Top-k shares are computed with ROW_NUMBER.
-- Techniques: subquery in FROM, window ROW_NUMBER, aggregate FILTER,
-- ordered array_agg.
SELECT
    dimension,
    count(*)                                                        AS segments,
    sum(share_of_originated_amount ^ 2)                             AS hhi_originated,
    1 / sum(share_of_originated_amount ^ 2)                         AS effective_segments_originated,
    sum(share_of_originated_amount) FILTER (WHERE rn <= 1)          AS top1_share_originated,
    sum(share_of_originated_amount) FILTER (WHERE rn <= 3)          AS top3_share_originated,
    sum(share_of_originated_amount) FILTER (WHERE rn <= 5)          AS top5_share_originated,
    (array_agg(segment ORDER BY rn))[1]                             AS largest_segment,
    sum(share_of_outstanding ^ 2)                                   AS hhi_outstanding,
    sum(share_of_outstanding) FILTER (WHERE rn_out <= 3)            AS top3_share_outstanding
FROM (
    SELECT
        e.*,
        ROW_NUMBER() OVER (PARTITION BY dimension ORDER BY originated_amount DESC, segment) AS rn,
        ROW_NUMBER() OVER (PARTITION BY dimension ORDER BY outstanding_principal DESC, segment) AS rn_out
    FROM vw_segment_exposure AS e
) AS ranked
GROUP BY dimension
ORDER BY hhi_originated DESC;
