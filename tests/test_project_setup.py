"""Phase 1 smoke tests: verify the project skeleton and configuration load."""

from pathlib import Path

import pytest

from risklens import config

EXPECTED_DIRS = [
    "data/raw",
    "data/processed",
    "notebooks",
    "sql",
    "src/risklens",
    "dashboards",
    "app",
    "reports",
    "tests",
]


def test_project_root_detected():
    assert (config.PROJECT_ROOT / "README.md").is_file()


@pytest.mark.real_results
def test_expected_directories_exist():
    for rel in EXPECTED_DIRS:
        assert (config.PROJECT_ROOT / rel).is_dir(), f"missing directory: {rel}"


def test_database_url_format():
    url = config.get_database_url()
    assert url.drivername == "postgresql+psycopg2"
    assert "***" in str(url) or url.password is None  # password masked when rendered


def test_random_seed_is_int():
    assert isinstance(config.RANDOM_SEED, int)


def test_env_example_present_and_env_ignored():
    root = Path(config.PROJECT_ROOT)
    assert (root / ".env.example").is_file()
    assert ".env" in (root / ".gitignore").read_text(encoding="utf-8")
