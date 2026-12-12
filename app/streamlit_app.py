"""SafetyLens dashboard (skeleton). Run: python -m streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from safetylens.paths import DATA_PROCESSED  # noqa: E402

st.set_page_config(page_title="SafetyLens", layout="wide")
st.title("SafetyLens – Industrial Safety Intelligence")
st.caption("Academic prototype built on open OSHA data. Not a deployed or certified safety system.")

tabs = st.tabs(["Incident Explorer", "HIRA Assistant", "Auto-Coder",
                "Risk Matrix & Trends", "PPE Checker", "Model Performance", "Reports"])

with tabs[0]:
    path = DATA_PROCESSED / "sir.parquet"
    if not path.exists():
        st.info("No data yet. Download the SIR file into data/raw/sir/ and run "
                "`python scripts/inspect_data.py`.")
    else:
        df = pd.read_parquet(path)
        st.metric("Severe injury records loaded", f"{len(df):,}")
        query = st.text_input("Search narratives (keyword)")
        text_cols = [c for c in df.columns if "narrative" in c]
        view = df
        if query and text_cols:
            view = df[df[text_cols[0]].str.contains(query, case=False, na=False)]
            st.write(f"{len(view):,} matching records")
        st.dataframe(view.head(500), use_container_width=True)

for i, phase in zip(range(1, 7), ["6–8", "6–8", "8", "6–8", "9", "8"]):
    with tabs[i]:
        st.write(f"Built in Phase {phase}.")
