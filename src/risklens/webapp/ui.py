"""Streamlit helpers shared by the pages: cached loading, page frame, number formats."""

from __future__ import annotations

import functools
import logging
import math
from typing import TYPE_CHECKING

import pandas as pd
import streamlit as st

from risklens import config
from risklens.webapp import data
from risklens.webapp.data import ArtifactError

if TYPE_CHECKING:  # scikit-learn, XGBoost and SHAP load slowly: only the pages that score need them
    from risklens.webapp import scoring

log = logging.getLogger(__name__)
REPO_URL = "https://github.com/RaymondPang2/RiskLens"
SHOWCASE_URL = "https://github.com/RaymondPang2/RiskLens-Showcase"
DISCLAIMER = ("Educational project on historical LendingClub loans (2007-2018). Not a lending "
              "decision system, and not advice.")
DEMO_DISCLAIMER = ("Educational demo on invented loans. Not a lending decision system, and not "
                   "advice. Not affiliated with LendingClub.")
ABOUT_BANNER = ("**Synthetic demo.** The other pages show invented loans. The figures under "
                "**Results on the real data** come from the project's evaluation on historical loans.")
DEMO_BANNER = ("**Synthetic demo.** Every loan, borrower, rate and model score on this page is "
               "invented. The project's own code produced them, but they say nothing about real "
               "borrowers. Results on the real data are on the **About** page.")
CSS = """
<style>
.block-container {padding-top: 2.6rem; padding-bottom: 3rem; max-width: 1240px;}
h1 {font-size: 2rem !important; font-weight: 700 !important; color: #0f1f3d; padding-bottom: 0 !important;}
h2 {font-size: 1.3rem !important; font-weight: 650 !important; color: #0f1f3d;}
h3 {font-size: 1.05rem !important; font-weight: 650 !important; color: #0f1f3d;}
[data-testid="stMetric"] {background: #ffffff; border-top: 3px solid #0d9488 !important;}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {white-space: normal !important; overflow: visible !important;}
[data-testid="stMetricValue"] {font-size: 1.5rem; font-weight: 650; color: #0f1f3d;}
[data-testid="stSidebarNav"] a span {font-size: .98rem;}
.population {display: inline-block; font-size: .82rem; font-weight: 600; border-radius: 1rem;
  padding: .1rem .7rem; margin-bottom: .3rem;}
.population.full {background: #e3eaf4; color: #1b3157;}
.population.mature {background: #d8efec; color: #0a5c55;}
.population.test {background: #fbe5da; color: #8a3513;}
</style>
"""
POPULATIONS = {
    "full": "Full portfolio: every loan",
    "mature": "Mature cohort: final outcome known",
    "test": "Held-out test loans",
}


# ------------------------------------------------------------------ cached files

@st.cache_data(show_spinner="Loading data...")
def table(name: str) -> pd.DataFrame:
    return data.load_table(name)


@st.cache_data(show_spinner=False)
def manifest() -> dict:
    return data.manifest()


@st.cache_data(show_spinner=False)
def decisions() -> dict:
    from risklens.webapp import scoring

    return scoring.frozen_decisions()


@st.cache_resource(show_spinner="Loading the model...")
def model(name: str):
    """The frozen pipeline, loaded once per server and never modified."""
    from risklens.webapp import scoring

    return scoring.load_frozen_model(name)


@st.cache_data(show_spinner="Scoring...", max_entries=200)
def score(name: str, inputs: dict) -> scoring.Score:
    from risklens.webapp import scoring

    return scoring.score(model(name), inputs)


def demo() -> bool:
    """True when the app shows invented loans instead of the LendingClub results."""
    return data.is_synthetic()


def say(real: str, synthetic: str) -> str:
    """The sentence that fits the installed data."""
    return synthetic if demo() else real


# ------------------------------------------------------------------ page frame

def page(title: str, intro: str, banner: str = DEMO_BANNER):
    """Decorator: header and footer around a page, and a plain message if a file is missing."""
    def decorate(body):
        @functools.wraps(body)
        def run():
            st.markdown(CSS, unsafe_allow_html=True)
            st.title(title)
            st.markdown(intro)
            synthetic = False
            try:
                synthetic = demo()
                if synthetic:
                    st.warning(banner, icon=":material/science:")
                body()
            except ArtifactError as e:
                log.exception("artifact problem on page %s", title)
                st.error(f"This part of the page cannot be shown. {e}", icon=":material/error:")
                st.caption("The setup steps are in docs/streamlit_app.md. The other pages still "
                           "work.")
            st.divider()
            st.caption(DEMO_DISCLAIMER if synthetic else DISCLAIMER)
        return run
    return decorate


def population(kind: str, extra: str = "") -> None:
    """Badge that says which loans the figures below describe."""
    text = POPULATIONS[kind] + (f" ({extra})" if extra else "")
    st.markdown(f'<span class="population {kind}">{text}</span>', unsafe_allow_html=True)


def kpis(items: list[tuple[str, str, str]]) -> None:
    """Row of KPI cards: (label, value, help)."""
    for column, (label, value, text) in zip(st.columns(len(items)), items):
        column.metric(label, value, help=text, border=True, height="stretch")


def show(fig, key: str, alt: str) -> None:
    st.plotly_chart(fig, key=key, theme=None, alt=alt,
                    config={"displayModeBar": False, "responsive": True})


def details(label: str, frame: pd.DataFrame, formats: dict | None = None) -> None:
    """The numbers behind a chart, in an expander."""
    with st.expander(label, icon=":material/table:"):
        st.dataframe(frame, hide_index=True, column_config=formats)


# ------------------------------------------------------------------ formats

def number(x) -> str:
    return "n/a" if x is None or math.isnan(x) else f"{x:,.0f}"


def percent(x, digits: int = 1) -> str:
    return "n/a" if x is None or math.isnan(x) else f"{x:.{digits}%}"


def money(x) -> str:
    if x is None or math.isnan(x):
        return "n/a"
    for size, suffix in ((1e9, "bn"), (1e6, "m")):
        if abs(x) >= size:
            return f"${x / size:,.2f}{suffix}"
    return f"${x:,.0f}"


PERCENT = st.column_config.NumberColumn(format="percent")
COUNT = st.column_config.NumberColumn(format="localized")


def tagline() -> str:
    """Sidebar text. The sidebar is outside the page frame, so it must not fail on missing files."""
    try:
        return say("Credit risk analytics and default prediction on 2.26 million LendingClub loans.",
                   "Credit risk analytics and default prediction. **Synthetic demo data.**")
    except ArtifactError:
        return "Credit risk analytics and default prediction."


def repo_url() -> str:
    try:
        return say(REPO_URL, SHOWCASE_URL)
    except ArtifactError:
        return REPO_URL


def docs(*entries: tuple[str, str]) -> list[str]:
    """Repository links to the documents that this copy of the project contains."""
    return [f"[{label}]({repo_url()}/blob/main/{path})" for path, label in entries
            if (config.PROJECT_ROOT / path).exists()]
