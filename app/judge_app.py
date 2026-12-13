"""Simple judging screen for the HIRA evaluation (O4).

Run:  python -m streamlit run app/judge_app.py
Shows one task + one past incident at a time; click 2 / 1 / 0. Every click is saved straight
to reports/hira_judgements.csv, so you can close the browser and continue later.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

FILE = Path(__file__).resolve().parents[1] / "reports" / "hira_judgements.csv"

st.set_page_config(page_title="HIRA judging", layout="centered")
df = pd.read_csv(FILE, dtype={"relevance": "string"})
todo = df.index[df["relevance"].isna() | (df["relevance"].str.strip() == "")]
done = len(df) - len(todo)
st.progress(done / len(df), text=f"{done} of {len(df)} judged")

if len(todo) == 0:
    st.success("All done! Close this tab, stop the app with Ctrl+C in the terminal, "
               "then run:  python scripts/hira_eval.py score")
    st.stop()

i = todo[0]
row = df.loc[i]
st.caption("TASK (what someone is planning to do)")
st.subheader(row["query"])
st.caption("PAST INCIDENT (from OSHA records)")
st.info(row["narrative"])
st.write("**Would this past incident help write the risk assessment for this task?**")


def write(frame: pd.DataFrame) -> None:
    try:
        frame.to_csv(FILE, index=False)
    except PermissionError:
        st.session_state["locked"] = True


def save(score: str) -> None:
    df.loc[i, "relevance"] = score
    write(df)


if st.session_state.pop("locked", False):
    st.error("Could not save: the file is open in another program (usually Excel). "
             "Close Excel completely, then click your answer again.")


c2, c1, c0 = st.columns(3)
c2.button("2 – Yes: same job, same way of getting hurt", on_click=save, args=("2",), use_container_width=True)
c1.button("1 – Partly: similar job or related hazard", on_click=save, args=("1",), use_container_width=True)
c0.button("0 – No: not useful for this task", on_click=save, args=("0",), use_container_width=True)

if done:
    last = df.index[df["relevance"].notna() & (df["relevance"].str.strip() != "")][-1]
    if st.button("↩ Undo last answer"):
        df.loc[last, "relevance"] = pd.NA
        write(df)
        st.rerun()
st.caption("Unsure between two answers? Choose the lower one.")
