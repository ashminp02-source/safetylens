"""HIRA retrieval assistant (objective O4): find past OSHA severe-injury reports similar to a task.

Three retrievers over the same corpus (SIR narratives):
  tfidf  – keyword baseline (TF-IDF cosine)
  dense  – sentence embeddings (default all-MiniLM-L6-v2) + FAISS inner-product index
  hybrid – reciprocal-rank fusion (RRF) of the two
`summarise()` turns the top hits into a HIRA starting point: event types, injuries, body parts,
sources, hospitalisation/amputation shares and example narratives. It suggests what to look at;
it does not perform hazard identification or risk assessment.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from safetylens.data_prep import normalise_text
from safetylens.io import parse_dates
from safetylens.oiics import EVENT_DIVISIONS, sector_of, truncate

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RRF_K = 60


def build_corpus(sir: pd.DataFrame) -> pd.DataFrame:
    """SIR rows -> retrieval corpus (one row per distinct narrative, earliest report kept)."""
    df = pd.DataFrame({
        "upa": sir["upa"],
        "date": parse_dates(sir["event_date"]),
        "sector": sector_of(sir["primary_naics"]),
        "text": sir["final_narrative"].astype("string").str.strip(),
        "event_div": truncate(sir["event"], 1),
        "event_title": sir.get("event_title"),
        "nature_title": sir.get("nature_title"),
        "part_title": sir.get("part_of_body_title"),
        "source_title": sir.get("source_title"),
        "hospitalized": pd.to_numeric(sir.get("hospitalized"), errors="coerce").fillna(0) > 0,
        "amputation": pd.to_numeric(sir.get("amputation"), errors="coerce").fillna(0) > 0,
    })
    df = df[df["text"].str.len().fillna(0) >= 20].copy()
    df["year"] = df["date"].dt.year
    df["event_name"] = df["event_div"].map(EVENT_DIVISIONS).fillna("Unknown")
    df["text_key"] = df["text"].map(normalise_text)
    df = df.sort_values("date").drop_duplicates("text_key").reset_index(drop=True)
    return df


def rrf(rankings: list[np.ndarray], k: int = RRF_K) -> tuple[np.ndarray, np.ndarray]:
    """Reciprocal-rank fusion of several ranked id lists -> (ids, scores), best first."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            score[int(doc)] = score.get(int(doc), 0.0) + 1.0 / (k + rank + 1)
    ids = np.array(sorted(score, key=score.get, reverse=True))
    return ids, np.array([score[i] for i in ids])


@dataclass
class HiraRetriever:
    corpus: pd.DataFrame
    vectorizer: object = None          # fitted TfidfVectorizer
    tfidf_matrix: object = None        # sparse, L2-normalised rows
    embeddings: np.ndarray | None = None
    encoder: Callable[[list[str]], np.ndarray] | None = None   # texts -> L2-normalised vectors
    _index: object = field(default=None, repr=False)

    # ---------------------------------------------------------------- retrievers
    def _tfidf(self, query: str, depth: int) -> tuple[np.ndarray, np.ndarray]:
        q = self.vectorizer.transform([query])
        sims = (self.tfidf_matrix @ q.T).toarray().ravel()
        top = np.argpartition(-sims, min(depth, len(sims) - 1))[:depth]
        top = top[np.argsort(-sims[top])]
        return top, sims[top]

    def _dense(self, query: str, depth: int) -> tuple[np.ndarray, np.ndarray]:
        q = np.asarray(self.encoder([query]), dtype=np.float32)
        if self._index is None:
            try:
                import faiss
                self._index = faiss.IndexFlatIP(self.embeddings.shape[1])
                self._index.add(np.ascontiguousarray(self.embeddings, dtype=np.float32))
            except ImportError:
                self._index = "numpy"
        if self._index == "numpy":
            sims = self.embeddings @ q[0]
            top = np.argpartition(-sims, min(depth, len(sims) - 1))[:depth]
            top = top[np.argsort(-sims[top])]
            return top, sims[top]
        scores, ids = self._index.search(q, depth)
        return ids[0], scores[0]

    def search(self, query: str, method: str = "hybrid", k: int = 5, depth: int = 100,
               sector: str | None = None) -> pd.DataFrame:
        """Top-k corpus rows for a free-text task/hazard description."""
        pool = depth if sector is None else depth * 20  # over-fetch when filtering
        if method == "tfidf":
            ids, scores = self._tfidf(query, pool)
        elif method == "dense":
            ids, scores = self._dense(query, pool)
        elif method == "hybrid":
            ids, scores = rrf([self._tfidf(query, pool)[0], self._dense(query, pool)[0]])
        else:
            raise ValueError(f"unknown method {method}")
        hits = self.corpus.iloc[ids].assign(score=scores, method=method)
        if sector:
            hits = hits[hits["sector"] == sector]
        return hits.head(k).reset_index().rename(columns={"index": "doc_id"})

    # ---------------------------------------------------------------- HIRA starter
    @staticmethod
    def summarise(hits: pd.DataFrame, n_examples: int = 5) -> dict:
        def top(col, n=3):
            # OSHA titles vary in spacing/hyphens/commas for the same code ("truck-powered" vs " truck powered",
            # "Machinery, unspecified" vs "Machinery unspecified"):
            # count by a normalised key, display the most common spelling.
            s = hits[col].dropna().astype(str).str.strip()
            key = s.str.lower().str.replace(r"[^0-9a-z]+", " ", regex=True).str.strip()
            label = s.groupby(key).agg(lambda x: x.value_counts().index[0])
            vc = key.value_counts()
            return [{"name": label[i], "share_%": round(100 * v / len(hits), 1)} for i, v in vc.head(n).items()]
        return {
            "n_similar_reports": int(len(hits)),
            "event_types": top("event_name", 4),
            "injuries": top("nature_title"),
            "body_parts": top("part_title"),
            "sources": top("source_title"),
            "hospitalised_%": round(100 * float(hits["hospitalized"].mean()), 1) if len(hits) else None,
            "amputation_%": round(100 * float(hits["amputation"].mean()), 1) if len(hits) else None,
            "examples": hits["text"].head(n_examples).tolist(),
        }


def sentence_encoder(model_name: str = DEFAULT_MODEL, device: str | None = None,
                     batch_size: int = 128) -> Callable[[list[str]], np.ndarray]:
    """Wrap a sentence-transformers model as texts -> L2-normalised float32 vectors."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device=device)

    def encode(texts: list[str]) -> np.ndarray:
        return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=len(texts) > 1000).astype(np.float32)
    return encode


def load_retriever(tag: str = "", dense: bool = True, device: str | None = None) -> HiraRetriever:
    """Load the artefacts written by scripts/build_hira_index.py."""
    import json

    import joblib

    from safetylens.paths import DATA_PROCESSED, MODELS
    sfx = f"_{tag}" if tag else ""
    corpus = pd.read_parquet(DATA_PROCESSED / "hira_corpus.parquet")
    tf = joblib.load(MODELS / "hira_tfidf.joblib")
    r = HiraRetriever(corpus=corpus, vectorizer=tf["vectorizer"], tfidf_matrix=tf["matrix"])
    if dense:
        meta = json.loads((MODELS / f"hira_emb{sfx}.json").read_text())
        r.embeddings = np.load(MODELS / f"hira_emb{sfx}.npy")
        r.encoder = sentence_encoder(meta["model"], device=device)
    return r
