# Privacy and Data Rights

Reviewed 2026-12-30. This is a careful reading by a non-lawyer, not legal advice.

**In short.** RiskLens was built on LendingClub loans, but the right to republish them could not be established. This repository therefore contains the code, the documentation and summary results. The public app runs on invented loans.

## What the sources say

| Source | Terms |
|---|---|
| [Kaggle dataset](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (version 3) | Licence field: "CC0: Public Domain", chosen by the uploader, not by LendingClub |
| The uploader's description | "LendingClub now has a scary 'TOS' popup when downloading the data" |
| [Happen Bank terms of use](https://www.happen.com/legal/terms-of-use), updated December 2026. LendingClub took this name in June 2026 | Content may not be "modified, copied, distributed, framed, reproduced, republished", nor put in "any other database or compilation". Other use needs written permission |
| LendingClub's old download page | No longer available, so the terms that applied in 2019 could not be read |

A person can only place in the public domain what is theirs to give, so the CC0 label does not settle the matter.

## What is published

| Item | Published | Reason |
|---|---|---|
| Source code, SQL, DAX, tests, documentation | Yes | Written for this project |
| Summary results: counts, default rates, test outcomes, model metrics | Yes | Findings the project measured |
| Four Power BI screenshots and one calibration chart | Yes | Images of results. No loan can be read from them |
| Synthetic loans, tables and models in `demo/` | Yes | Invented with hand-picked numbers, never fitted to real loans |
| Loan records, prepared datasets, predictions per loan | **No** | Real people's credit data |
| Model trained on real loans | **No** | Derived from the restricted data |
| Detailed result tables, notebooks and other charts | **No** | Together, a substantial compilation derived from the data |
| Data and feature dictionaries | **No** | They quote LendingClub's own column descriptions |

`scripts/check_release.py` enforces this list, and CI runs it on every push. Anyone who obtains the dataset under its own terms can produce the withheld files with the scripts.

## Privacy

* No passwords, tokens or loan files were ever committed.
* Example borrowers in the app and the documents are invented. A test checks that none matches a real loan.
* Synthetic data made by fitting a generator to real loans could leak records. This generator never reads the data.
* The app stores nothing that visitors type, and needs no account, database or secret.
