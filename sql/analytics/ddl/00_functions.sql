-- Helper SQL functions for the analytics layer.
-- Executed with search_path set to "<analytics schema>, <source schema>".
--
-- Wilson score interval for a binomial proportion (95% by default). It stays
-- inside [0, 1] and behaves well for small segments and rates near 0 or 1,
-- unlike the normal approximation. Returns NULL when n = 0.
-- This is a descriptive precision band, not a hypothesis test (Phase 5).

DROP FUNCTION IF EXISTS wilson_lower(NUMERIC, NUMERIC, NUMERIC) CASCADE;
DROP FUNCTION IF EXISTS wilson_upper(NUMERIC, NUMERIC, NUMERIC) CASCADE;

CREATE FUNCTION wilson_lower(k NUMERIC, n NUMERIC, z NUMERIC DEFAULT 1.959964)
RETURNS DOUBLE PRECISION
LANGUAGE sql IMMUTABLE
AS $$
    SELECT CASE WHEN n > 0 THEN CAST(
        ((k / n) + z * z / (2 * n)
         - z * sqrt((k / n) * (1 - k / n) / n + z * z / (4 * n * n)))
        / (1 + z * z / n) AS DOUBLE PRECISION) END
$$;

CREATE FUNCTION wilson_upper(k NUMERIC, n NUMERIC, z NUMERIC DEFAULT 1.959964)
RETURNS DOUBLE PRECISION
LANGUAGE sql IMMUTABLE
AS $$
    SELECT CASE WHEN n > 0 THEN CAST(
        ((k / n) + z * z / (2 * n)
         + z * sqrt((k / n) * (1 - k / n) / n + z * z / (4 * n * n)))
        / (1 + z * z / n) AS DOUBLE PRECISION) END
$$;

COMMENT ON FUNCTION wilson_lower(NUMERIC, NUMERIC, NUMERIC) IS
    'Lower bound of the Wilson score interval for k successes in n trials.';
COMMENT ON FUNCTION wilson_upper(NUMERIC, NUMERIC, NUMERIC) IS
    'Upper bound of the Wilson score interval for k successes in n trials.';
