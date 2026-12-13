import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from safetylens.batch import code_reports, guess_text_column, read_reports, search_own  # noqa: E402

TRAIN = ["worker fell from ladder roof scaffold height"] * 5 + ["hand caught in conveyor pulley machine crushed"] * 5


@pytest.fixture(scope="module")
def pipe():
    p = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(C=100, max_iter=500))])
    return p.fit(TRAIN, ["4"] * 5 + ["6"] * 5)


def test_read_csv_and_excel(tmp_path):
    df = pd.DataFrame({"id": ["1", "2"], "what happened": ["Fell from ladder", "Hand caught"]})
    assert read_reports(df.to_csv(index=False).encode("utf-8-sig"), "r.csv").shape == (2, 2)
    df.to_excel(tmp_path / "r.xlsx", index=False)
    assert read_reports((tmp_path / "r.xlsx").read_bytes(), "R.XLSX").shape == (2, 2)
    with pytest.raises(ValueError):
        read_reports(b"x", "r.pdf")


def test_guess_text_column():
    df = pd.DataFrame({"id": ["1", "2"], "dept": ["Kiln", "Pack"], "desc": ["a long description here", "another long one"]})
    assert guess_text_column(df) == "desc"


def test_code_reports_flags(pipe):
    long_fall = "The worker fell from the ladder while working at height on the roof scaffold " * 2
    df = pd.DataFrame({"desc": [long_fall, "hand caught in conveyor", "", None]})
    out = code_reports(df, "desc", pipe)
    assert out.loc[0, "predicted_division"] == "4"
    assert out.loc[1, "review_reason"].startswith("short report")
    assert out.loc[2, "review_reason"] == "empty narrative" and out.loc[3, "review_reason"] == "empty narrative"
    assert pd.isna(out.loc[2, "predicted_event"])
    assert set(out["review"]) <= {"send to human", "auto-code (audit sample)"}
    # optional second model in the same class order
    out2 = code_reports(df, "desc", pipe, bert_proba_fn=lambda t: np.tile([0.05, 0.95], (len(t), 1)))
    assert out2.loc[0, "predicted_division"] == "6" and out2.loc[0, "tfidf_division"] == "4"
    assert out2["model"].iloc[0] == "DistilBERT"


def test_search_own():
    t = pd.Series(["conveyor belt cleaning finger caught", "fell from ladder", "conveyor jam cleared"], index=[10, 11, 12])
    hits = search_own(t, "conveyor cleaning")
    assert hits["row"].iloc[0] == 10 and 11 not in set(hits["row"])
    assert search_own(t, "  ").empty
