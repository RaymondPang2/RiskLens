-- Indexes for the raw loans table.
-- The primary key on id already provides a unique index.
-- These support the validation queries and common filters in later phases.

CREATE INDEX IF NOT EXISTS loans_issue_d_idx      ON loans (issue_d);
CREATE INDEX IF NOT EXISTS loans_loan_status_idx  ON loans (loan_status);
CREATE INDEX IF NOT EXISTS loans_grade_idx        ON loans (grade);
CREATE INDEX IF NOT EXISTS loans_run_idx          ON loans (ingestion_run_id);
CREATE UNIQUE INDEX IF NOT EXISTS loans_source_row_uidx ON loans (source_row_number);
