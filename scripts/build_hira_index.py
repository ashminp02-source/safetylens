"""O4 step 1: build the HIRA retrieval corpus, TF-IDF index and sentence-embedding index.

Usage:
  python scripts/build_hira_index.py                     # default model all-MiniLM-L6-v2 (~3-6 min on GPU)
  python scripts/build_hira_index.py --model BAAI/bge-small-en-v1.5 --tag bge
Outputs (not committed, regenerate any time):
  data/processed/hira_corpus.parquet, models/hira_tfidf.joblib, models/hira_emb{_tag}.npy,
  models/hira_emb{_tag}.json (model name, shape, timing)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

from safetylens.hira import DEFAULT_MODEL, build_corpus, sentence_encoder  # noqa: E402
from safetylens.paths import DATA_PROCESSED, MODELS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=DEFAULT_MODEL)
ap.add_argument("--tag", default="")
ap.add_argument("--skip-dense", action="store_true", help="TF-IDF only (no download / GPU)")
args = ap.parse_args()
sfx = f"_{args.tag}" if args.tag else ""

sir = pd.read_parquet(DATA_PROCESSED / "sir.parquet")
corpus = build_corpus(sir)
corpus.to_parquet(DATA_PROCESSED / "hira_corpus.parquet", index=False)
print(f"Corpus: {len(sir):,} SIR rows -> {len(corpus):,} distinct narratives")

MODELS.mkdir(exist_ok=True)
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.5, sublinear_tf=True, stop_words="english")
mat = vec.fit_transform(corpus["text"])
joblib.dump({"vectorizer": vec, "matrix": mat}, MODELS / "hira_tfidf.joblib")
print(f"TF-IDF: {mat.shape[1]:,} features")

if not args.skip_dense:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = sentence_encoder(args.model, device=device)
    t0 = time.time()
    emb = enc(corpus["text"].tolist())
    minutes = (time.time() - t0) / 60
    np.save(MODELS / f"hira_emb{sfx}.npy", emb)
    (MODELS / f"hira_emb{sfx}.json").write_text(json.dumps(
        {"model": args.model, "shape": list(emb.shape), "device": device, "minutes": round(minutes, 1)}, indent=2))
    print(f"Embeddings: {emb.shape} with {args.model} on {device} in {minutes:.1f} min")
print("Done.")
