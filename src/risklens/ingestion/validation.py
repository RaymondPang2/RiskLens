"""Structural validation and type conversion for raw LendingClub chunks.

This is intentionally *structural* only: it checks that each record can be
stored faithfully in the typed raw table. It does not clean, impute, filter
or engineer features (that is Phase 3).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from risklens.ingestion.schema import COLUMN_SPEC, INT4_MAX, REQUIRED_COLUMNS
from risklens.ingestion.transform import parse_month_year


class SchemaMismatchError(ValueError):
    """The source header does not match the expected column layout."""


@dataclass
class ValidatedChunk:
    valid: pd.DataFrame  # COPY-ready text values, plus source_row_number
    rejects: list[dict]  # {"source_row_number", "reasons", "raw_record"}


def check_header(columns: list[str]) -> None:
    expected = list(COLUMN_SPEC)
    if list(columns) != expected:
        missing = [c for c in expected if c not in columns]
        extra = [c for c in columns if c not in expected]
        raise SchemaMismatchError(
            f"source columns do not match expected layout; missing={missing[:10]} "
            f"extra={extra[:10]} (count {len(columns)} vs {len(expected)})"
        )


def _record_errors(errors: pd.Series, mask: pd.Series, message: str) -> None:
    """Append ``message`` to the error list of each row where ``mask`` is True."""
    for idx in mask[mask].index:
        errors.at[idx].append(message)


def validate_chunk(chunk: pd.DataFrame, first_source_row: int) -> ValidatedChunk:
    """Validate and convert one chunk read with ``dtype=str``.

    ``first_source_row`` is the 1-based data-row number of the chunk's first
    record (the header is row 0), used for traceability.
    """
    check_header(list(chunk.columns))
    chunk = chunk.reset_index(drop=True)
    out = pd.DataFrame(index=chunk.index)
    errors = pd.Series([[] for _ in range(len(chunk))], index=chunk.index, dtype=object)

    for col in REQUIRED_COLUMNS:
        _record_errors(errors, chunk[col].isna(), f"{col}: required value missing")

    id_ok = chunk["id"].str.fullmatch(r"\d{1,18}", na=False)
    _record_errors(errors, chunk["id"].notna() & ~id_ok, "id: not a positive integer")

    # Mirrors the CHECK constraint loans_loan_amnt_positive.
    amount = pd.to_numeric(chunk["loan_amnt"], errors="coerce")
    _record_errors(errors, amount.notna() & (amount <= 0), "loan_amnt: must be positive")

    for col, kind in COLUMN_SPEC.items():
        s = chunk[col]
        present = s.notna()
        if kind in ("integer", "bigint"):
            nums = pd.to_numeric(s, errors="coerce")
            bad = present & (nums.isna() | (np.mod(nums.fillna(0), 1) != 0))
            if kind == "integer":
                bad |= present & (nums.abs() > INT4_MAX)
            _record_errors(errors, bad, f"{col}: not a valid {kind}")
            out[col] = nums.where(~bad).astype("Int64").astype("string")
        elif kind == "numeric":
            nums = pd.to_numeric(s, errors="coerce")
            bad = present & (nums.isna() | ~np.isfinite(nums.fillna(0)))
            _record_errors(errors, bad, f"{col}: not numeric")
            out[col] = s.where(~bad)  # keep source text: exact decimal preserved
        elif kind == "month_date":
            dates = parse_month_year(s)
            bad = present & dates.isna()
            _record_errors(errors, bad, f"{col}: not a Mon-YYYY date")
            out[col] = dates.dt.strftime("%Y-%m-%d")
        elif kind == "text":
            bad = present & s.str.contains("\x00", regex=False, na=False)
            _record_errors(errors, bad, f"{col}: contains NUL byte")
            out[col] = s
        else:  # pragma: no cover - guarded by schema tests
            raise ValueError(f"unknown kind {kind!r} for {col}")

    line_numbers = pd.Series(np.arange(len(chunk)) + first_source_row, index=chunk.index)
    out["source_row_number"] = line_numbers

    has_error = errors.map(bool)
    rejects = [
        {
            "source_row_number": int(line_numbers.at[i]),
            "reasons": errors.at[i],
            "raw_record": json.dumps(chunk.loc[i].dropna().to_dict()),
        }
        for i in has_error[has_error].index
    ]
    return ValidatedChunk(valid=out.loc[~has_error].copy(), rejects=rejects)
