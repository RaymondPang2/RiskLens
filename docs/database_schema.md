# Database Schema

PostgreSQL 17 database `risklens`, owned by the login role `risklens_app` (no superuser, `CREATEDB` or `CREATEROLE` rights). Connection settings come from `.env` (see `.env.example`), and credentials are never stored in code.

## Layers

| Schema | Purpose | Status |
|---|---|---|
| `raw` | Source records as published, plus ingestion audit tables | Phase 2 (populated) |
| `clean` | Cleaned, typed and filtered model-ready data | Reserved for Phase 3 (empty) |
| `analytics` | Views and aggregates for SQL analytics and Power BI | Reserved for Phases 4 and 8 (empty) |

Raw records are never modified in place. Later phases read from `raw` and write to `clean` or `analytics`.

## SQL scripts (`sql/schema/`)

Applied in filename order by `scripts/setup_database.py` (or `risklens.db.apply_schema_scripts`). All statements are idempotent (`IF NOT EXISTS`).

| Script | Creates |
|---|---|
| `00_create_schemas.sql` | Schemas `raw`, `clean`, `analytics` |
| `01_ingestion_audit.sql` | `ingestion_runs`, `rejected_records` |
| `02_raw_loans.sql` | `loans` |
| `03_raw_indexes.sql` | Secondary indexes on `loans` |

Scripts `01`–`03` contain no schema prefix and run with `search_path` set to the target schema. The same scripts build `raw` in normal use and a throwaway `test_*` schema in the integration tests. To apply them manually with psql:

```bash
psql -d risklens -f sql/schema/00_create_schemas.sql
psql -d risklens -c "SET search_path TO raw" -f sql/schema/01_ingestion_audit.sql \
     -f sql/schema/02_raw_loans.sql -f sql/schema/03_raw_indexes.sql
```

## `raw.loans`

One row per LendingClub loan: all 151 source columns plus 3 pipeline metadata columns.

### Type mapping

Types were chosen from a full profile of the source file and are defined once in `src/risklens/ingestion/schema.py` (a test checks that the DDL matches).

| Source kind | PostgreSQL type | Columns | Conversion |
|---|---|---|---|
| Identifier | `BIGINT` | 2 | `id`, `member_id` |
| Whole number (counts, months, FICO) | `INTEGER` | 68 | `"3.0"` → `3`; fractional or out-of-range values are rejected |
| Decimal or money amount | `NUMERIC` (unconstrained) | 44 | Loaded from the source text, so decimals are preserved exactly |
| `Mon-YYYY` date | `DATE` | 11 | `"Dec-2015"` → `2015-12-01` |
| Text | `TEXT` | 26 | Verbatim (e.g. `term` keeps its leading space) |

The source column `desc` is a reserved word in SQL. It must be quoted as `"desc"` in queries.

### Constraints

| Constraint | Definition |
|---|---|
| `loans_pkey` | `PRIMARY KEY (id)` |
| `NOT NULL` | `id, loan_amnt, funded_amnt, term, int_rate, installment, grade, sub_grade, issue_d, loan_status` (present in every loan record) |
| `loans_loan_amnt_positive` | `CHECK (loan_amnt > 0)` |
| `loans_issue_d_month_start` | `CHECK (issue_d = date_trunc('month', issue_d)::date)` |
| Foreign key | `ingestion_run_id → ingestion_runs(run_id)` |
| `loans_source_row_uidx` | `UNIQUE (source_row_number)`: one database row per source row |

### Indexes

`issue_d`, `loan_status`, `grade`, `ingestion_run_id`, plus the unique indexes on `id` and `source_row_number`.

### Metadata columns

| Column | Meaning |
|---|---|
| `source_row_number` | 1-based data-row number in the source file (header = row 0). This is a record number, not a physical line number, because some `desc` values contain line breaks. |
| `ingestion_run_id` | The run that inserted the row |
| `loaded_at` | Insert timestamp |

## `raw.ingestion_runs`

One row per pipeline execution: source file and SHA-256, chunk size, status (`running` / `succeeded` / `failed`), counts (read, inserted, skipped because already present, rejected), duration and error message.

## `raw.rejected_records`

Source rows that failed validation. Primary key `(source_sha256, source_row_number)`, so reruns update `last_run_id` instead of adding duplicates. Each row stores the list of reasons and the original non-empty values as `JSONB`.

See [data_dictionary.md](data_dictionary.md) for every column's description, type, missingness and leakage risk.
