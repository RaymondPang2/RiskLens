"""Source-file integrity checks."""

import pytest

from risklens.ingestion.source import SourceFile, sha256sum, verify_source_file


def test_missing_file_gives_instructions(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        verify_source_file(tmp_path / "nope.csv.gz")


def test_size_and_hash_are_checked(tmp_path):
    f = tmp_path / "x.csv.gz"
    f.write_bytes(b"abc")
    good = SourceFile("x.csv.gz", 3, sha256sum(f))
    assert verify_source_file(f, good) == good.sha256
    with pytest.raises(ValueError, match="size"):
        verify_source_file(f, SourceFile("x.csv.gz", 4, good.sha256))
    with pytest.raises(ValueError, match="SHA-256"):
        verify_source_file(f, SourceFile("x.csv.gz", 3, "0" * 64))
