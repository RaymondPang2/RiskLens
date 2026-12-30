# Deployment

**Status: not deployed yet.**

## Choice: Streamlit Community Cloud

| | Streamlit Community Cloud | Render (free) | Render (paid) |
|---|---|---|---|
| Price | Free | Free | $7 a month for 512 MB, $25 for 2 GB |
| Memory | 690 MB guaranteed, up to 2.7 GB | 512 MB | 512 MB or 2 GB |
| CPU | 0.078 to 2 cores | 0.1 core | under 1 core, or 1 core |
| Sleeps after | 12 hours without visitors | 15 minutes without visitors | does not sleep |
| Waking up | Visitor presses a button | About a minute | not needed |
| Visitor account | Not needed for a public app | Not needed | Not needed |
| Setup | Choose repository, file and Python version | Web service with a start command | the same |

Limits were read from the hosts' documentation on 2026-12-30: [Streamlit limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app), [Streamlit sharing](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app), [Render free tier](https://render.com/docs/free), [Render pricing](https://render.com/pricing). Streamlit's limits date from February 2024 and may change.

Render's free plan leaves little room above the memory this app uses, and a recruiter would often meet a one-minute wait. Streamlit's sleep is much less frequent, but it does happen: open the link before sharing it with someone.

Measured on the public configuration, on the development PC with only `app/requirements.txt` installed:

| | |
|---|---|
| Tables and models in `demo/` | 0.5 MB, of which the two models are under 0.1 MB |
| Peak memory after visiting all six pages | 365 MB |
| First page after a server start | 3.0 s (5.6 s before the model libraries were loaded on demand) |
| Prediction page, first visit | 4.3 s, then about 1 s |

A free host has a much slower CPU, so expect longer first loads there.

## What gets deployed

This repository. It holds no real result tables and no real model, so the app uses `demo/`: invented loans, two small demo models and a banner on every page. There are no secrets to configure, and no database.

The host installs `app/requirements.txt`, which sits beside the entry file and pins the versions the demo models were saved with.

## Steps

1. Sign in at <https://share.streamlit.io> with GitHub and choose **Create app**.
2. Repository `RaymondPang2/RiskLens`, branch `main`, main file `app/streamlit_app.py`.
3. Under **Advanced settings**, choose **Python 3.12**. The default can be newer, and the pinned packages were tested on 3.12.
4. Open the public address in a private window without signing in. Check all six pages, the filters and the three borrower profiles.

To run on Render instead: build command `pip install -r app/requirements.txt`, start command `streamlit run app/streamlit_app.py --server.port $PORT --server.address 0.0.0.0`, with `PYTHON_VERSION` set to a 3.12 release.
