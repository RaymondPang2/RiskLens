# Data Source: LendingClub Accepted Loans, 2007–2018Q4

## Provenance

| Item | Value |
|---|---|
| Dataset | [All Lending Club loan data](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (`wordsforthewise/lending-club`) |
| Publisher on Kaggle | Nathan George |
| Version used | 3 (last updated 2019-04-10) |
| Licence (as stated on Kaggle) | CC0: Public Domain |
| Original source | LendingClub's public loan-statistics downloads (LoanStats files), combined by the publisher. Build code: <https://github.com/nateGeorge/preprocess_lending_club_data> |
| File used | `accepted_2007_to_2018Q4.csv.gz` (accepted loans only; the rejected-applications file in the same archive is not used) |
| Coverage | Loans issued 2007-06 to 2018-12 (verified by profiling) |
| Data dictionary | `LCDataDictionary.xlsx` from <https://resources.lendingclub.com/LCDataDictionary.xlsx> (LoanStats sheet) |

Metadata above was read from Kaggle's public dataset API (`/api/v1/datasets/view/wordsforthewise/lending-club`).

### Licensing caveat

Kaggle lists the dataset as CC0, a label chosen by the uploader. The uploader also notes that LendingClub later added terms of use to its own download page, and LendingClub (renamed Happen Bank in June 2026) no longer publishes these files. Its current site terms do not allow republishing. The right to redistribute could not be established: see [privacy_licensing_review.md](privacy_licensing_review.md). This project uses the data for non-commercial, educational analysis and does **not** redistribute it: raw files are git-ignored and must be downloaded by each user.

## Integrity

| File | Bytes | SHA-256 |
|---|---|---|
| `lending-club-v3.zip` (Kaggle archive) | 1,356,507,910 | `b412cf8d26e30a6302cd5665f03d772987368ff15404e6987a5f910a0981da20` |
| `accepted_2007_to_2018Q4.csv.gz` | 392,582,231 | `55c16f75120f897683f02e7aabcf080d0e4a20c4832feb1d592cfa941bd62a2d` |
| `LCDataDictionary.xlsx` | 23,582 | `d39e281c1130c8abadce87250d97d363297e6c5c891fac6f721f076469e7a4bf` |

The size of the accepted-loans file matches Kaggle's published file metadata exactly. The pipeline refuses to load a file whose size or SHA-256 differs (`risklens.ingestion.source.verify_source_file`).

## Acquisition

Kaggle currently serves this public dataset without authentication, so no account is needed:

```bash
python scripts/download_data.py
```

This downloads the archive (~1.36 GB), extracts only the accepted-loans file to `data/raw/`, verifies it, deletes the archive, and fetches the data dictionary to `data/external/`. It skips work already done.

### If the download requires authentication

If Kaggle starts requiring sign-in for this dataset:

1. Sign in at <https://www.kaggle.com>, open **Settings → API → Create New Token**, and save `kaggle.json` to `%USERPROFILE%\.kaggle\` (Windows) or `~/.kaggle/` (macOS/Linux).
2. `pip install kaggle`
3. `kaggle datasets download wordsforthewise/lending-club -f accepted_2007_to_2018Q4.csv.gz -p data/raw`
4. Run `python scripts/download_data.py` to verify the file and fetch the dictionary.

Or download it manually from the dataset page and place `accepted_2007_to_2018Q4.csv.gz` in `data/raw/`.

## Known characteristics of the file

See [reports/data_profile.md](../reports/data_profile.md) for the full profile. In short:

* 2,260,701 data rows, of which 2,260,668 are loans and 33 are summary footer lines from LendingClub's original quarterly files.
* 151 columns. `member_id` is empty in this release.
* No duplicate rows or duplicate loan ids.
* `loan_status` is the status at the end-2018 snapshot. Loans issued in later years are mostly still `Current`.
