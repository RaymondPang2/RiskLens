-- RiskLens database layers.
--   raw       : source records as published, plus ingestion audit tables (Phase 2)
--   clean     : cleaned / typed / filtered datasets           (reserved for Phase 3)
--   analytics : views and aggregates for SQL analytics and BI (reserved for Phases 4 and 8)
-- Keeping layers in separate schemas means raw data is never modified in place.

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS clean;
CREATE SCHEMA IF NOT EXISTS analytics;

COMMENT ON SCHEMA raw IS 'Untransformed LendingClub source records and ingestion audit tables';
COMMENT ON SCHEMA clean IS 'Cleaned, model-ready datasets (Phase 3+)';
COMMENT ON SCHEMA analytics IS 'Analytical views and aggregates (Phase 4+)';
