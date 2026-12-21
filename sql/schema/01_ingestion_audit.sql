-- Ingestion audit tables. Executed with search_path set to the target schema
-- (raw by default); see risklens.db.apply_schema_scripts.

CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id                 BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_file            TEXT        NOT NULL,
    source_sha256          CHAR(64)    NOT NULL,
    chunksize              INTEGER     NOT NULL CHECK (chunksize > 0),
    status                 TEXT        NOT NULL
                           CHECK (status IN ('running', 'succeeded', 'failed')),
    started_at             TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at            TIMESTAMPTZ,
    rows_read              BIGINT      NOT NULL DEFAULT 0 CHECK (rows_read >= 0),
    rows_inserted          BIGINT      NOT NULL DEFAULT 0 CHECK (rows_inserted >= 0),
    rows_skipped_existing  BIGINT      NOT NULL DEFAULT 0 CHECK (rows_skipped_existing >= 0),
    rows_rejected          BIGINT      NOT NULL DEFAULT 0 CHECK (rows_rejected >= 0),
    duration_seconds       NUMERIC(10, 1),
    error_message          TEXT
);

COMMENT ON TABLE ingestion_runs IS
    'One row per execution of the ingestion pipeline, with counts and outcome.';

CREATE TABLE IF NOT EXISTS rejected_records (
    source_sha256       CHAR(64) NOT NULL,
    source_row_number  BIGINT   NOT NULL,
    reasons             TEXT[]   NOT NULL,
    raw_record          JSONB    NOT NULL,
    first_run_id        BIGINT   NOT NULL REFERENCES ingestion_runs (run_id),
    last_run_id         BIGINT   NOT NULL REFERENCES ingestion_runs (run_id),
    PRIMARY KEY (source_sha256, source_row_number)
);

COMMENT ON TABLE rejected_records IS
    'Source rows that failed structural validation, with reasons and original values.';
COMMENT ON COLUMN rejected_records.source_row_number IS
    '1-based data-row number in the source file (the header is row 0).';
