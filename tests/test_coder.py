import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from safetylens.coder import explain_tfidf, load_bert, predict_tfidf  # noqa: E402


def _pipe():
    texts = ["fell from ladder", "fell off roof", "hand caught in conveyor", "finger caught in press",
             "forklift struck worker", "truck ran over worker"] * 5
    y = ["4", "4", "6", "6", "2", "2"] * 5
    return Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression(max_iter=500))]).fit(texts, y)


def test_predict_and_explain():
    p = _pipe()
    out = predict_tfidf(p, "worker fell from a ladder")
    assert out.iloc[0]["division"] == "4" and abs(out["probability"].sum() - 1) < 1e-9
    assert out.iloc[0]["name"].startswith("Falls")
    ex = explain_tfidf(p, "worker fell from a ladder", "4")
    assert set(ex["term"]) & {"fell", "ladder"} and (ex["contribution"] > 0).all()


def test_load_bert_missing_dir():
    assert load_bert(Path("does/not/exist")) is None
