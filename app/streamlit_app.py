"""RiskLens Streamlit application.

Run from the repository root:  streamlit run app/streamlit_app.py
The logic is in src/risklens/webapp/; the pages in app/views/ only lay it out.
"""

import sys
from importlib.util import find_spec
from pathlib import Path

import streamlit as st

if find_spec("risklens") is None:  # deployment without `pip install -e .`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

st.set_page_config(page_title="RiskLens", page_icon=":material/query_stats:", layout="wide",
                   initial_sidebar_state="auto")

PAGES = {
    "Portfolio": [
        st.Page("views/portfolio.py", title="Portfolio overview", icon=":material/monitoring:",
                default=True),
        st.Page("views/risk.py", title="Credit risk analytics", icon=":material/analytics:"),
    ],
    "Model": [
        st.Page("views/prediction.py", title="Default prediction", icon=":material/calculate:"),
        st.Page("views/performance.py", title="Model performance", icon=":material/speed:"),
        st.Page("views/explainability.py", title="Explainable AI", icon=":material/psychology:"),
    ],
    "Project": [
        st.Page("views/about.py", title="About and methodology", icon=":material/info:"),
    ],
}
from risklens.webapp import ui

navigation = st.navigation(PAGES)
st.logo(str(Path(__file__).with_name("logo.svg")), size="large")
with st.sidebar:
    st.caption(ui.tagline())
    st.markdown(f"[Source code]({ui.repo_url()})")
navigation.run()
