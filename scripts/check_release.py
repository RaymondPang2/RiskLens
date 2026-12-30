"""Phase 10: check that Git holds only files cleared for publication.

Usage:
    python scripts/check_release.py            # files tracked now
    python scripts/check_release.py --history  # every version of every file in every commit

Real-data tables, notebooks, models, loan files and LendingClub's column descriptions stay on the
author's computer. The reasons are in docs/privacy_licensing_review.md. CI runs this check.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys

from dotenv import dotenv_values

from risklens import config

#: Must never be tracked. The demo's tables and models hold invented loans only.
FORBIDDEN = re.compile(
    r"(^|/)\.env$|^(data|models|logs)/(?!(.*/)?\.gitkeep$)|^notebooks/.*\.ipynb$|^app/data/"
    r"|^reports/(?!figures/(p8|p10|p7_04)_)(?!.*\.gitkeep$)"
    r"|^docs/(data_dictionary|feature_dictionary|business_metrics|interview_prep)\."
    r"|local_profiles\.csv$|\.(parquet|pbix|abf|pkl|xlsx|gz|zip)$"
    r"|^(?!demo/).*\.(csv|joblib)$", re.IGNORECASE)
SECRETS = re.compile(rb"ghp_\w{20}|github_pat_\w{20}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY")


def git(*args: str, data: bytes | None = None) -> bytes:
    return subprocess.run(["git", *args], cwd=config.PROJECT_ROOT, input=data,
                          capture_output=True, check=True).stdout


def objects(history: bool) -> list[tuple[str, str]]:
    """(object id, path) of every tracked file, or of every file version in every commit."""
    if history:
        lines = git("rev-list", "--objects", "--all").decode().splitlines()
        named = [(i, p) for i, _, p in (x.partition(" ") for x in lines) if p]
        kinds = git("cat-file", "--batch-check=%(objecttype)",
                    data="\n".join(i for i, _ in named).encode()).decode().split()
        found = [x for x, kind in zip(named, kinds, strict=True) if kind == "blob"]  # not folders
        # rev-list names identical files only once, so add every path that a commit touched
        paths = git("log", "--all", "-m", "--name-only", "--no-renames", "--format=").decode()
        return found + [("", p) for p in set(paths.splitlines()) if p]
    lines = git("ls-files", "-s").decode().splitlines()
    return [(x.split()[1], x.partition("\t")[2]) for x in lines]


def contents(ids: list[str]) -> bytes:
    return git("cat-file", "--batch", data="\n".join(dict.fromkeys(ids)).encode())


def problems(files: list[tuple[str, str]]) -> list[str]:
    found = [f"{p}: not cleared for publication" for p in sorted({p for _, p in files})
             if FORBIDDEN.search(p)]
    passwords = [v.encode() for k, v in dotenv_values(config.PROJECT_ROOT / ".env").items()
                 if v and len(v) > 5 and "PASSWORD" in k]
    text = contents([i for i, _ in files if i])
    if SECRETS.search(text) or any(p in text for p in passwords):
        found.append("a file contains something that looks like a credential")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--history", action="store_true", help="check all commits")
    files = objects(parser.parse_args().history)
    if found := problems(files):
        print("NOT CLEAR FOR PUBLICATION:", *found, sep="\n  ")
        return 1
    print(f"{len({p for _, p in files})} paths checked. Nothing to withhold.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
