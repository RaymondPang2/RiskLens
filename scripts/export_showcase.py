"""Phase 10: copy the files cleared for publication into a separate folder.

Usage:
    python scripts/export_showcase.py ../RiskLens-Showcase

Only files on the allowlist below are copied, and only if Git tracks them (or would). The copy is
then scanned, and the script stops on a real result table, model, notebook, credential or data
file. It publishes nothing. See docs/privacy_licensing_review.md.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

from risklens import config

ROOT = config.PROJECT_ROOT
INCLUDE = (
    ".env.example", ".gitattributes", ".gitignore", ".github/", ".streamlit/config.toml",
    "app/logo.svg", "app/requirements.txt", "app/streamlit_app.py", "app/views/", "demo/",
    "dashboards/powerbi/", "docs/architecture.md",
    "docs/dax_measures.md", "docs/methodology.md", "pyproject.toml", "reports/figures/p8_",
    "reports/figures/p10_", "requirements.txt", "scripts/", "sql/", "src/", "tests/")
EXCLUDE = (
    "scripts/make_phase",  # notebooks are not published, so neither are their generators
    "scripts/export_showcase.py")
RENAME = {"docs/showcase_readme.md": "README.md"}
#: Anything matching these must never be in the showcase, whatever the allowlist says.
FORBIDDEN = re.compile(
    r"(^|/)\.env$|^(data|models|notebooks|logs)/|^app/data/|\.(ipynb|parquet|pbix|abf|pkl|xlsx|gz|zip)$"
    r"|^reports/(?!figures/p(8|10)_)|local_profiles|data_dictionary|interview|resume", re.IGNORECASE)
SECRETS = re.compile(r"ghp_\w{20}|github_pat_|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY")


def tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                         cwd=ROOT, capture_output=True, text=True, check=True)
    return sorted(set(out.stdout.splitlines()))


def selected() -> dict[str, str]:
    """Source path -> path in the showcase."""
    files = {f: f for f in tracked() if f.startswith(INCLUDE) and not f.startswith(EXCLUDE)
             and (ROOT / f).exists()}
    return files | RENAME


def env_secrets() -> list[str]:
    from dotenv import dotenv_values

    return [v for k, v in dotenv_values(ROOT / ".env").items()
            if v and len(v) > 5 and "PASSWORD" in k]


def problems(folder: Path, names: list[str]) -> list[str]:
    secrets, found = env_secrets(), []
    for name in names:
        if FORBIDDEN.search(name):
            found.append(f"{name}: forbidden path")
        if name.endswith(".joblib") and not name.startswith("demo/models/"):
            found.append(f"{name}: model file outside the demo")
        text = (folder / name).read_bytes().decode("utf-8", errors="ignore")
        if SECRETS.search(text) or any(s in text for s in secrets):
            found.append(f"{name}: looks like a credential")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", type=Path)
    target = parser.parse_args().target.resolve()
    if target == ROOT or ROOT in target.parents:
        parser.error("choose a folder outside the repository")
    marker = target / ".risklens-showcase"
    if target.exists() and any(target.iterdir()) and not marker.exists():
        parser.error(f"{target} is not empty and was not made by this script")
    if target.exists():  # keep .git, replace everything else
        for item in target.iterdir():
            if item.name != ".git":
                shutil.rmtree(item) if item.is_dir() else item.unlink()
    files = selected()
    for source, name in files.items():
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / source, target / name)
    marker.write_text("Made by scripts/export_showcase.py in the private repository.\n",
                      encoding="utf-8")
    if found := problems(target, list(files.values())):
        print("NOT CLEAR FOR PUBLICATION:", *found, sep="\n  ")
        return 1
    size = sum((target / n).stat().st_size for n in files.values())
    print(f"{len(files)} files, {size / 1e6:.1f} MB in {target}. Scan found nothing to withhold.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
