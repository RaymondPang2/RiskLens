# Privacy, Licensing and Release Review

Reviewed 2026-12-30, before any public release of the showcase or app. This is a careful reading by a non-lawyer, not legal advice.

**Conclusion.** The right to redistribute LendingClub's data could not be established. The public showcase therefore uses invented loans and models trained on them, and quotes only summary results of the real-data work. **Nothing has been published yet.** The owner decides on the list under [Proposed public release](#proposed-public-release).

## The existing repository is public

The brief for Phase 10 calls `RaymondPang2/RiskLens` private. GitHub reports it as **public**, and it opens without signing in. It has been public since it was created on 2026-12-21. When checked it had no forks and no stars. GitHub counted 30 clones by 20 sources on the first day, which is typical of automated scanners, but who they were cannot be known.

What that exposes:

| Item | Exposed? |
|---|---|
| Passwords, tokens, `.env` | No. Neither database password occurs anywhere in the history |
| Raw loan file, datasets, `.pbix`, trained models | No. None was ever committed |
| Three real loans (76 model inputs each, no ids) | **Yes**: `local_profiles.csv`, figures `p7_16` to `p7_18`, notebook 07 and the Phase 7 explainability report, in commits from Phase 7 on |
| Aggregate result tables, charts and notebooks from real loans | Yes |
| Column descriptions taken from LendingClub's data dictionary | Yes, in `docs/data_dictionary.*` |

The owner was told and chose to leave the visibility unchanged for now. Phase 10 replaces the three real loans with invented borrowers in the current files, but **they stay in the Git history**. Removing them would mean rewriting history, which has not been done.

## Licensing evidence

| Source | What it says |
|---|---|
| [Kaggle dataset](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (version 3) | Licence field: "CC0: Public Domain", chosen by the uploader, not by LendingClub |
| The uploader's description | "LendingClub now has a scary 'TOS' popup when downloading the data" and "Worst case, they will ask me/Kaggle to take it down from here" |
| [Happen Bank terms of use](https://www.happen.com/legal/terms-of-use), updated December 2026. LendingClub took this name in June 2026 | Content may not be "modified, copied, distributed, framed, reproduced, republished", nor put in "any other database or compilation". Personal or internal use is allowed; other use needs written permission |
| LendingClub's old download page | No longer available, so the terms that applied to the files in 2019 could not be read |

A person can only place in the public domain what is theirs to give, so the CC0 label does not settle the matter. Whether these site terms bind someone who got the file from Kaggle is a legal question this review cannot answer.

## Item by item

| Item | Assessment | Public? |
|---|---|---|
| Loan records, processed datasets, predictions per loan | Real people's credit data, restricted source | **No** |
| Trained real model | Holds fitted parameters, not loan rows, but is derived from the restricted data | **No** |
| Detailed aggregate tables, notebooks | Low privacy risk (groups of 10 or more), but a substantial derived compilation | **No** |
| LendingClub's data dictionary text | LendingClub's own wording | **No** |
| Summary results (ROC-AUC, counts, test outcomes) | Facts the project measured. Common practice in published work on this dataset | Proposed |
| Power BI screenshots | Aggregates only, no loan or group under 10 visible as a record. Images of real-data results, so more than a summary | Proposed: **your decision** |
| Source code, SQL, DAX, tests | Written for this project | Proposed |
| Synthetic loans and demo models | Invented with hand-picked numbers, not fitted to real loans | Proposed |

Synthetic data made by fitting a generator to real loans could leak real records. This generator never reads the data, so it cannot.

## Proposed public release

`scripts/export_showcase.py` copies an allowlist into a separate folder and stops if it finds a result table, notebook, model, data file or credential.

| Included | Left out |
|---|---|
| `src/`, `sql/`, `app/`, `scripts/`, `tests/`, CI | Git history of this repository |
| `demo/`: synthetic tables, two demo models, one file with 11 summary figures | `reports/` tables and reports, `app/data/`, `models/`, `data/`, `notebooks/` |
| Power BI project files and four dashboard screenshots | Data and feature dictionaries, model card, interview notes |
| Screenshots of the app on synthetic data | Screenshots of the app on real data |
| New README, architecture and methodology | Any single real loan |

No licence file is included. Without one, others may read the code but have no permission to reuse it. Adding a licence is the owner's choice.

## Decisions for the owner

1. Approve publishing the showcase repository with the contents above.
2. Keep or drop the four Power BI screenshots.
3. Approve the public app on Streamlit Community Cloud ([deployment.md](deployment.md)).
4. Decide on the existing public repository. Making it private is recommended and can be undone. Pushing Phase 10 to it before that would publish these notes too.
