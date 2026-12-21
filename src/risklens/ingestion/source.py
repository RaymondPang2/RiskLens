"""Provenance, download and integrity checks for the LendingClub source data."""

from __future__ import annotations

import hashlib
import logging
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

KAGGLE_DATASET = "wordsforthewise/lending-club"
KAGGLE_VERSION = 3
KAGGLE_DOWNLOAD_URL = (
    f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET}"
    f"?datasetVersionNumber={KAGGLE_VERSION}"
)
DATA_DICTIONARY_URL = "https://resources.lendingclub.com/LCDataDictionary.xlsx"


@dataclass(frozen=True)
class SourceFile:
    filename: str
    size_bytes: int
    sha256: str


#: Accepted loans 2007-2018Q4, as extracted from Kaggle dataset version 3.
#: Size matches Kaggle's published metadata; hash recorded at first download.
ACCEPTED_FILE = SourceFile(
    filename="accepted_2007_to_2018Q4.csv.gz",
    size_bytes=392_582_231,
    sha256="55c16f75120f897683f02e7aabcf080d0e4a20c4832feb1d592cfa941bd62a2d",
)
ARCHIVE_SHA256 = "b412cf8d26e30a6302cd5665f03d772987368ff15404e6987a5f910a0981da20"
DATA_DICTIONARY_SHA256 = "d39e281c1130c8abadce87250d97d363297e6c5c891fac6f721f076469e7a4bf"


def sha256sum(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def verify_source_file(path: Path, expected: SourceFile = ACCEPTED_FILE) -> str:
    """Check that ``path`` exists and matches the recorded size and SHA-256."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` first "
            "(see docs/data_source.md)."
        )
    size = path.stat().st_size
    if size != expected.size_bytes:
        raise ValueError(f"{path.name}: size {size} != expected {expected.size_bytes}")
    digest = sha256sum(path)
    if digest != expected.sha256:
        raise ValueError(f"{path.name}: SHA-256 {digest} != expected {expected.sha256}")
    logger.info("verified %s (%s bytes, sha256 %s...)", path.name, f"{size:,}", digest[:12])
    return digest


def _download(url: str, dest: Path) -> None:
    logger.info("downloading %s -> %s", url.split("?")[0], dest)
    req = urllib.request.Request(url, headers={"User-Agent": "risklens-data-fetch"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)


def download_accepted_loans(raw_dir: Path, keep_archive: bool = False) -> Path:
    """Download the Kaggle archive and extract only the accepted-loans file."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / ACCEPTED_FILE.filename
    if target.is_file():
        try:
            verify_source_file(target)
            logger.info("source file already present and verified; skipping download")
            return target
        except ValueError:
            logger.warning("existing file failed verification; re-downloading")

    dl_dir = raw_dir / "_download"
    dl_dir.mkdir(exist_ok=True)
    archive = dl_dir / f"lending-club-v{KAGGLE_VERSION}.zip"
    if not archive.is_file() or sha256sum(archive) != ARCHIVE_SHA256:
        _download(KAGGLE_DOWNLOAD_URL, archive)

    with zipfile.ZipFile(archive) as zf, zf.open(ACCEPTED_FILE.filename) as src, \
            open(target, "wb") as out:
        shutil.copyfileobj(src, out, length=1 << 20)
    verify_source_file(target)
    if not keep_archive:
        archive.unlink()
    return target


def download_data_dictionary(external_dir: Path) -> Path:
    external_dir.mkdir(parents=True, exist_ok=True)
    target = external_dir / "LCDataDictionary.xlsx"
    if not target.is_file():
        _download(DATA_DICTIONARY_URL, target)
    digest = sha256sum(target)
    if digest != DATA_DICTIONARY_SHA256:
        logger.warning("data dictionary hash differs from recorded value (%s)", digest[:12])
    return target
