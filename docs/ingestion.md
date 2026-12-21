# Ingestion Pipeline

Loads `data/raw/accepted_2007_to_2018Q4.csv.gz` into `raw.loans` in PostgreSQL. Code: `src/risklens/ingestion/`. Entry point: `scripts/ingest.py`.

## End-to-end reproduction

```bash
# 0. one-time: Python environment (see README) and PostgreSQL 14+ running locally
cp .env.example .env            # fill in POSTGRES_* and POSTGRES_ADMIN_* values

python scripts/download_data.py        # 1. fetch and verify the source file and dictionary
python scripts/setup_database.py       # 2. create role, database, schemas and tables (idempotent)
python scripts/profile_data.py         # 3. profile the source -> reports/profiling/raw_profile.json
python scripts/build_profile_report.py # 4. -> reports/data_profile.md, docs/data_dictionary.{md,csv}
python scripts/ingest.py               # 5. load raw.loans (safe to rerun)
python scripts/validate_ingestion.py   # 6. reconcile DB vs source -> reports/ingestion_validation.md
```

No step requires code changes. All paths and credentials come from `.env` and `risklens.config`.

## Stages

```
gzip CSV ──► read in chunks (pandas, all values as text)
                │
                ▼
      check header (151 expected columns, in order) ── mismatch ──► run fails, recorded
                │
                ▼
      validate and convert each row ── invalid ──► raw.rejected_records (reasons + original values)
                │                     duplicate id ─┘
                ▼
      COPY chunk into temp staging table
                │
                ▼
      INSERT INTO raw.loans ... ON CONFLICT (id) DO NOTHING
                │
                ▼
      commit chunk, log progress ──► raw.ingestion_runs updated at the end
```

### 1. Extract
`pandas.read_csv(..., dtype=str, keep_default_na=False, na_values=[""], chunksize=50_000)`. Every value is kept as text, and only empty fields count as missing. This stops pandas from silently turning strings like `"NA"` into missing values or changing numeric precision. Memory stays bounded: one chunk at a time.

### 2. Validate and convert (`validation.py`)
This step is structural only, not a cleaning step:

| Rule | Action if violated |
|---|---|
| Header equals the 151 expected columns in order | Run fails (`SchemaMismatchError`) |
| `id` is a positive integer | Row rejected |
| Required fields present (`id, loan_amnt, funded_amnt, term, int_rate, installment, grade, sub_grade, issue_d, loan_status`) | Row rejected |
| `INTEGER` columns: numeric, whole, within int4 range | Row rejected |
| `NUMERIC` columns: finite number | Row rejected |
| `DATE` columns: `Mon-YYYY` | Row rejected |
| `TEXT` columns: no NUL bytes (PostgreSQL cannot store them) | Row rejected |
| `loan_amnt > 0` (mirrors the table's CHECK constraint) | Row rejected |
| `id` already seen earlier in the same file | Row rejected as a duplicate |

Conversions: `"3.0"` → `3` for integers, `"Dec-2015"` → `2015-12-01` for dates. Decimals are passed through as source text, so `NUMERIC` stores them exactly.

### 3. Load (`pipeline.py`)
Each chunk is bulk-loaded with `COPY ... FROM STDIN (FORMAT csv)` into a session temp table. It is then inserted into `raw.loans` with `ON CONFLICT (id) DO NOTHING`, and committed. The counts of inserted rows and rows skipped as already present are taken from the insert's row count.

### 4. Audit and error handling
* Each run inserts a `running` row into `raw.ingestion_runs` and finishes it as `succeeded` or `failed`, with counts, duration and the error message.
* Each chunk is its own transaction. On failure, the current chunk is rolled back, the run is marked `failed`, and the traceback is logged. Chunks already committed stay loaded.
* **Recovery:** rerun `scripts/ingest.py`. Committed rows are skipped by the primary key, and loading continues with the rest.
* Rejected rows are upserted on `(source_sha256, source_row_number)`, so reruns do not duplicate them.
* The source file's size and SHA-256 are verified before loading (`--skip-checksum` to bypass).
* Logs go to the console and to `logs/ingestion_<timestamp>.log` (git-ignored).

## Options

```
python scripts/ingest.py [--chunksize 50000] [--schema raw] [--skip-checksum]
```

## Performance (measured on this project's development machine)

Windows 11, 15.9 GB RAM, PostgreSQL 17.12 with default settings:

| Run | Rows read | Inserted | Skipped (existing) | Rejected | Duration |
|---|---|---|---|---|---|
| 1 (initial load) | 2,260,701 | 2,260,668 | 0 | 33 | 735.4 s (12.3 min) |
| 2 (rerun, idempotency check) | 2,260,701 | 0 | 2,260,668 | 33 (same rows, not duplicated) | 679.8 s (11.3 min) |

Profiling the file (`scripts/profile_data.py`) took 202 s. Validation results: [reports/ingestion_validation.md](../reports/ingestion_validation.md).

Throughput in run 1 fell from about 6,200 to about 3,100 rows/s as the table grew past ~1.5 GB. That is consistent with index maintenance on a table larger than PostgreSQL's default `shared_buffers` (128 MB). Possible optimizations, not needed at this data size: create secondary indexes after the initial load, or raise `shared_buffers` / `max_wal_size`.

## Testing

* `tests/test_validation.py`: conversion and every rejection rule (no database needed).
* `tests/test_schema.py`: the Python column spec and the SQL DDL agree; leakage flags.
* `tests/test_source.py`: size and checksum verification.
* `tests/test_ingestion_pipeline.py`: runs the real pipeline against a throwaway `test_*` schema in PostgreSQL. It checks load counts, rejects, exact value round-trip (including a multi-line `desc`), idempotent rerun, duplicate-id handling, failed-run recording, and the full reconciliation. These tests are skipped if PostgreSQL is not reachable.
