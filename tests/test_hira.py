import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

from safetylens.hira import HiraRetriever, build_corpus, rrf  # noqa: E402


def _sir():
    texts = ["Employee fell from a ladder while painting the wall",
             "Employee fell from a ladder while painting the wall",   # duplicate narrative
             "Worker's hand was caught in the conveyor belt pulley while clearing a jam",
             "Forklift struck a pedestrian in the warehouse aisle",
             "Employee was burned by caustic soda when a flange leaked during maintenance"]
    return pd.DataFrame({"upa": range(5), "event_date": ["1/1/2020", "2/1/2021", "3/1/2020", "4/1/2020", "5/1/2020"],
                         "primary_naics": [236220, 236220, 327310, 493110, 325180], "final_narrative": texts,
                         "event": [4331, 4331, 6411, 2611, 5321], "event_title": "x", "nature_title": "n",
                         "part_of_body_title": "p", "source_title": "s", "hospitalized": 1, "amputation": [0, 0, 1, 0, 0]})


def test_corpus_dedup_and_fields():
    c = build_corpus(_sir())
    assert len(c) == 4 and c["year"].min() == 2020
    assert set(c["event_name"]) >= {"Falls, slips, trips"}


def test_rrf_order():
    ids, _ = rrf([np.array([1, 2, 3]), np.array([2, 1, 4])])
    assert set(ids[:2]) == {1, 2} and ids[-1] in (3, 4)


def test_search_methods_and_summary():
    c = build_corpus(_sir())
    vec = TfidfVectorizer().fit(c["text"])
    mat = vec.transform(c["text"])
    # toy encoder: normalised tf-idf vectors as "embeddings"
    enc = lambda texts: (lambda m: m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9))(  # noqa: E731
        vec.transform(texts).toarray().astype(np.float32))
    r = HiraRetriever(corpus=c, vectorizer=vec, tfidf_matrix=mat, embeddings=enc(c["text"].tolist()), encoder=enc)
    for m in ("tfidf", "dense", "hybrid"):
        hits = r.search("hand caught in conveyor while clearing jam", m, k=2, depth=4)
        assert "conveyor" in hits.iloc[0]["text"]
    hits = r.search("ladder fall", "tfidf", k=3, depth=4, sector="Construction")
    assert (hits["sector"] == "Construction").all()
    s = r.summarise(r.search("conveyor", "hybrid", k=4, depth=4))
    assert s["n_similar_reports"] == 4 and abs(s["amputation_%"] - 25.0) < 1e-9


def test_summary_merges_title_spelling_variants():
    hits = pd.DataFrame({"event_name": "x", "nature_title": "n", "part_title": "p",
                         "source_title": ["Forklift, platform truck-powered", " Forklift, platform truck powered",
                                          "Forklift, platform truck-powered", "Ladder"],
                         "hospitalized": True, "amputation": False, "text": "t"})
    src = HiraRetriever.summarise(hits)["sources"]
    assert src[0] == {"name": "Forklift, platform truck-powered", "share_%": 75.0}


def test_summary_merges_comma_variants():
    hits = pd.DataFrame({"event_name": "x", "nature_title": "n", "part_title": "p",
                         "source_title": ["Machinery, unspecified", "Machinery unspecified",
                                          "Machinery, unspecified", "Ladder"],
                         "hospitalized": True, "amputation": False, "text": "t"})
    src = HiraRetriever.summarise(hits)["sources"]
    assert src[0] == {"name": "Machinery, unspecified", "share_%": 75.0}
