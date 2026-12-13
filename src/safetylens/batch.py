"""Code and search a user's own incident reports (CSV / Excel), used by the dashboard's "Your Reports" tab.

Everything runs in memory in the user's session; nothing is written to disk.
The models were trained on OSHA severe-injury narratives: on another organisation's reports they must be
checked against a hand-coded sample before anyone relies on them.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from safetylens.coder import REVIEW_THRESHOLD
from safetylens.oiics import EVENT_DIVISIONS

MAX_ROWS = 20_000
MIN_WORDS = 20  # Phase 9: very short reports are coded with misplaced confidence → always reviewed


def read_reports(data: bytes, filename: str) -> pd.DataFrame:
    """Read an uploaded CSV or Excel file into a data frame (all columns as text)."""
    name = filename.lower()
    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(data), dtype=str)
    elif name.endswith(".csv"):
        try:
            df = pd.read_csv(io.BytesIO(data), dtype=str, encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(data), dtype=str, encoding="latin-1")
    else:
        raise ValueError("Upload a .csv or .xlsx file")
    if len(df) > MAX_ROWS:
        raise ValueError(f"{len(df):,} rows – the online demo accepts up to {MAX_ROWS:,}. Split the file.")
    return df


def guess_text_column(df: pd.DataFrame) -> str:
    """Column with the longest average text – usually the narrative."""
    lengths = {c: df[c].dropna().astype(str).str.len().mean() for c in df.columns}
    return max(lengths, key=lambda c: (lengths[c] if pd.notna(lengths[c]) else 0))


def code_reports(df: pd.DataFrame, text_col: str, pipe, bert_proba_fn=None) -> pd.DataFrame:
    """Add predicted event division, confidence and a review flag (with reason) to each report.

    pipe: TF-IDF pipeline (always). bert_proba_fn: optional texts -> probabilities in pipe.classes_ order;
    when given, DistilBERT's prediction is used and TF-IDF is kept for comparison.
    """
    out = df.copy()
    texts = out[text_col].fillna("").astype(str).str.strip()
    empty = texts.str.len() == 0
    classes = np.array(pipe.classes_)
    p_tf = pipe.predict_proba(texts.where(~empty, "none").tolist())
    out["tfidf_division"] = classes[p_tf.argmax(1)]
    p = p_tf
    model = "TF-IDF"
    if bert_proba_fn is not None:
        p = bert_proba_fn(texts.where(~empty, "none").tolist())
        model = "DistilBERT"
    out["predicted_division"] = classes[p.argmax(1)]
    out["predicted_event"] = out["predicted_division"].map(EVENT_DIVISIONS)
    out["confidence"] = p.max(1).round(3)
    out["words"] = texts.str.split().str.len().fillna(0).astype(int)
    reasons = np.select(
        [empty, out["words"] < MIN_WORDS, out["confidence"] < REVIEW_THRESHOLD],
        ["empty narrative", f"short report (< {MIN_WORDS} words)", f"confidence < {REVIEW_THRESHOLD}"],
        default="")
    out["review"] = np.where(reasons == "", "auto-code (audit sample)", "send to human")
    out["review_reason"] = reasons
    out["model"] = model
    out.loc[empty, ["predicted_division", "predicted_event", "tfidf_division"]] = None
    return out


def search_own(texts: pd.Series, query: str, k: int = 10) -> pd.DataFrame:
    """Keyword (TF-IDF) search within the uploaded reports. Returns row index, score, text."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    t = texts.fillna("").astype(str)
    if not query.strip() or t.str.len().sum() == 0:
        return pd.DataFrame(columns=["row", "score", "text"])
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    m = vec.fit_transform(t)
    s = (m @ vec.transform([query]).T).toarray().ravel()
    top = np.argsort(-s)[:k]
    top = top[s[top] > 0]
    return pd.DataFrame({"row": t.index[top], "score": s[top].round(3), "text": t.iloc[top].values})
