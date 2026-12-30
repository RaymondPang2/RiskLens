# Architecture

```mermaid
flowchart TD
    CSV["LendingClub loans 2007-2018<br/>2,260,668 loans, 151 columns"] -->|"chunked COPY, idempotent upsert,<br/>rejects and run audit"| RAW[("PostgreSQL<br/>raw schema")]
    RAW --> SQL["Analytics schema<br/>materialized view, 20 queries,<br/>star schema"]
    RAW -->|"origination-time columns only"| FE["Preprocessing and features<br/>572,922 mature loans, 76 inputs"]
    SQL --> BI["Power BI<br/>4 pages, 37 DAX measures"]
    SQL <-->|"94 checks"| PD["Independent pandas results"]
    FE --> SPLIT["Splits by issue month<br/>train, validation, test"]
    SPLIT --> STAT["Statistics<br/>16 tests, logistic regression"]
    SPLIT --> ML["Model selection<br/>4 model families, time-ordered CV"]
    ML --> FREEZE["Frozen decisions<br/>model, calibration, threshold, hashes"]
    FREEZE --> TEST["One test evaluation<br/>and SHAP"]
    TEST --> BI
    TEST --> APP["Streamlit app<br/>small tables, no database"]
    GEN["Synthetic loan generator<br/>hand-picked distributions"] -->|"same feature, model<br/>and evaluation code"| DEMO["demo/<br/>tables and demo models"]
    DEMO --> PUB["Public app"]
```

| Layer | Code | Main design choice |
|---|---|---|
| Ingestion | `src/risklens/ingestion/` | The source file is checked by size and SHA-256. Bad rows are stored with a reason, never dropped silently. A rerun inserts nothing. |
| SQL analytics | `sql/`, `src/risklens/analytics/` | One materialized view defines every population rule, so all queries share it. SQL files name no schema, so tests build the same objects in a throwaway one. |
| Features | `src/risklens/preprocessing/`, `features/` | A registry records a decision for each of the 151 columns. The 38 columns recorded after a loan was issued are never read. |
| Statistics | `src/risklens/statistics/` | Reads the training split only. Results are judged by effect size as well as p-value. |
| Modeling | `src/risklens/modeling/` | The loader refuses the test split. Preprocessing sits inside the pipeline, so it is refitted in every fold. |
| Evaluation | `src/risklens/evaluation/` | The test split opens only when the frozen decisions exist and the model hashes match. |
| Power BI | `src/risklens/dashboard/`, `dashboards/powerbi/` | The report is generated as text files, so it can be reviewed and tested like code. |
| App | `app/`, `src/risklens/webapp/` | Pages only lay out results. Logic is in the package and tested without a browser. |
| Demo | `src/risklens/demo/` | Invented loans go through the real pipeline, so the public app runs the project's own code without its data. |

`RISKLENS_APP_ROOT` selects the app's data. Without it, the app uses the real result tables if they are present and `demo/` if not. The demo tables carry a `synthetic` flag, and every page shows a banner when it is set.
