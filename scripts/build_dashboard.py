"""Phase 8: write the Power BI project files and the DAX documentation (~2 s).

    python scripts/build_dashboard.py

Writes dashboards/powerbi/RiskLens.{pbip,Report,SemanticModel} and
docs/dax_measures.md. Close the project in Power BI Desktop first: this
replaces the text definition, so edits saved from Desktop are overwritten
unless they are also made in src/risklens/dashboard/.
"""

from __future__ import annotations

import shutil

from risklens import config
from risklens.dashboard import docs, report, semantic_model

OUT = config.PROJECT_ROOT / "dashboards" / "powerbi"


def main() -> None:
    # drop generated definitions so removed tables or visuals do not linger; .pbi (local cache) stays
    for item in (report.NAME + ".Report", report.NAME + ".SemanticModel"):
        shutil.rmtree(OUT / item / "definition", ignore_errors=True)
    n = len(semantic_model.write(OUT)) + len(report.write(OUT))
    path = config.PROJECT_ROOT / "docs" / "dax_measures.md"
    path.write_text(docs.dax_markdown(), encoding="utf-8", newline="\n")
    print(f"wrote {n} project files to {OUT} and {path.name}")


if __name__ == "__main__":
    main()
