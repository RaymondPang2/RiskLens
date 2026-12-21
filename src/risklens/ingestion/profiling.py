"""Chunked profiling of the raw LendingClub accepted-loans file.

The file is ~1.7 GB uncompressed, so it is streamed in chunks and statistics
are accumulated incrementally. Every value is read as text (``dtype=str``)
and only empty fields are treated as missing, so the profile describes the
source exactly as published.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from risklens.ingestion.transform import MONTH_YEAR_FORMAT

logger = logging.getLogger(__name__)


@dataclass
class ColumnStats:
    """Running statistics for one column."""

    non_null: int = 0
    numeric: int = 0  # non-null values that parse as numbers
    integral: int = 0  # numeric values with no fractional part
    month_year: int = 0  # non-null values matching e.g. "Dec-2015"
    min_num: float = np.inf
    max_num: float = -np.inf
    max_len: int = 0
    min_date: pd.Timestamp | None = None
    max_date: pd.Timestamp | None = None
    top_values: Counter = field(default_factory=Counter)
    distinct_capped: set = field(default_factory=set)
    distinct_overflow: bool = False

    DISTINCT_CAP = 200

    def update(self, s: pd.Series) -> None:
        s = s.dropna()
        n = len(s)
        if n == 0:
            return
        self.non_null += n
        self.max_len = max(self.max_len, int(s.str.len().max()))

        nums = pd.to_numeric(s, errors="coerce")
        ok = nums.notna()
        self.numeric += int(ok.sum())
        if ok.any():
            v = nums[ok].to_numpy(dtype="float64")
            self.integral += int((np.mod(v, 1) == 0).sum())
            self.min_num = min(self.min_num, float(v.min()))
            self.max_num = max(self.max_num, float(v.max()))

        if not ok.all():
            dates = pd.to_datetime(s[~ok], format=MONTH_YEAR_FORMAT, errors="coerce")
            dok = dates.dropna()
            self.month_year += len(dok)
            if len(dok):
                lo, hi = dok.min(), dok.max()
                self.min_date = lo if self.min_date is None else min(self.min_date, lo)
                self.max_date = hi if self.max_date is None else max(self.max_date, hi)

        if not self.distinct_overflow:
            self.distinct_capped.update(s.unique().tolist())
            if len(self.distinct_capped) > self.DISTINCT_CAP:
                self.distinct_overflow = True
                self.distinct_capped = set()
        if not self.distinct_overflow:
            self.top_values.update(s.value_counts().to_dict())

    def inferred_kind(self) -> str:
        """Infer a storage kind from what was observed."""
        if self.non_null == 0:
            return "empty"
        if self.numeric == self.non_null:
            return "integer" if self.integral == self.numeric else "decimal"
        if self.month_year == self.non_null:
            return "month_year"
        return "text"


def profile_csv(path: Path, chunksize: int = 100_000) -> dict:
    """Stream ``path`` and return a JSON-serialisable profile."""
    start = time.perf_counter()
    stats: dict[str, ColumnStats] = {}
    columns: list[str] = []
    total_rows = 0
    row_hashes: list[np.ndarray] = []
    id_values: list[np.ndarray] = []
    non_numeric_ids: list[dict] = []

    reader = pd.read_csv(
        path, dtype=str, keep_default_na=False, na_values=[""],
        chunksize=chunksize, low_memory=False,
    )
    for i, chunk in enumerate(reader):
        if not columns:
            columns = list(chunk.columns)
            stats = {c: ColumnStats() for c in columns}
        for c in columns:
            stats[c].update(chunk[c])
        row_hashes.append(pd.util.hash_pandas_object(chunk, index=False).to_numpy())
        id_values.append(chunk["id"].to_numpy(dtype=object))
        ids_num = pd.to_numeric(chunk["id"], errors="coerce")
        bad = chunk.loc[ids_num.isna(), ["id"]]
        for idx, val in bad["id"].items():
            non_numeric_ids.append({
                # 1-based data-row number (header is row 0); same as the pipeline's
                # source_row_number. Not a physical line: some fields contain newlines.
                "source_row": int(idx) + 1,
                "id_value": None if pd.isna(val) else str(val)[:200],
                "non_null_fields": int(chunk.loc[idx].notna().sum()),
            })
        total_rows += len(chunk)
        logger.info("profiled chunk %d (%s rows total)", i + 1, f"{total_rows:,}")

    hashes = np.concatenate(row_hashes)
    ids = pd.Series(np.concatenate(id_values))
    status = stats["loan_status"].top_values
    issue = stats["issue_d"]

    profile = {
        "file": str(path.name),
        "file_size_bytes": path.stat().st_size,
        "total_rows": total_rows,
        "total_columns": len(columns),
        "duplicate_full_rows": int(total_rows - len(np.unique(hashes))),
        "duplicate_ids": int(ids.dropna().duplicated().sum()),
        "non_numeric_id_rows": non_numeric_ids,
        "issue_d_min": issue.min_date.strftime("%Y-%m") if issue.min_date is not None else None,
        "issue_d_max": issue.max_date.strftime("%Y-%m") if issue.max_date is not None else None,
        "loan_status_counts": dict(status.most_common()),
        "columns": {},
        "profile_seconds": round(time.perf_counter() - start, 1),
    }
    for c in columns:
        s = stats[c]
        info = {
            "inferred_kind": s.inferred_kind(),
            "non_null": s.non_null,
            "missing_pct": round(100 * (1 - s.non_null / total_rows), 2) if total_rows else None,
            "max_len": s.max_len,
            "n_distinct": None if s.distinct_overflow else len(s.top_values),
        }
        if s.numeric:
            info.update(min=s.min_num, max=s.max_num, numeric_share=round(s.numeric / s.non_null, 6))
        if s.min_date is not None:
            info.update(min_date=s.min_date.strftime("%Y-%m"), max_date=s.max_date.strftime("%Y-%m"))
        if not s.distinct_overflow and s.top_values:
            # Full distribution for low-cardinality columns (<= DISTINCT_CAP values).
            info["value_counts"] = {str(k): int(v) for k, v in s.top_values.most_common()}
        profile["columns"][c] = info
    return profile
