"""Phase 9: speed, memory and size of each component on the machine it is run on.

Answers "could this run on an ordinary plant PC?" with measured numbers, not estimates.
Timings are wall-clock medians over real test narratives / HIRA queries; the first calls are
discarded as warm-up.

Usage:
  python scripts/benchmark.py                 # everything available (GPU used if present)
  python scripts/benchmark.py --skip-bert --skip-dense
Outputs:
  reports/benchmark.md, reports/benchmark.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from safetylens.coder import load_bert, predict_bert_batch  # noqa: E402
from safetylens.paths import DATA_PROCESSED, MODELS, REPORTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--n-single", type=int, default=200, help="reports timed one at a time")
ap.add_argument("--n-batch", type=int, default=5000, help="reports timed as a batch")
ap.add_argument("--tfidf", default="tfidf_lr_event_div_harmonised.joblib")
ap.add_argument("--bert-dir", default="distilbert_harmonised")
ap.add_argument("--skip-bert", action="store_true")
ap.add_argument("--skip-dense", action="store_true", help="HIRA: TF-IDF retrieval only")
args = ap.parse_args()


def rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 2**20
    except ImportError:
        return None


def size_mb(p: Path) -> float | None:
    if not p.exists():
        return None
    if p.is_file():
        return p.stat().st_size / 2**20
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**20


def time_single(fn, items, warmup=5):
    for it in items[:warmup]:
        fn(it)
    ts = []
    for it in items:
        t0 = time.perf_counter()
        fn(it)
        ts.append(1000 * (time.perf_counter() - t0))
    return {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)), "n": len(ts)}


def time_batch(fn, items):
    fn(items[:50])
    t0 = time.perf_counter()
    fn(items)
    s = time.perf_counter() - t0
    return {"reports_per_s": len(items) / s, "seconds": s, "n": len(items)}


env = {"python": platform.python_version(), "os": f"{platform.system()} {platform.release()}",
       "cpu": platform.processor() or platform.machine(), "cpu_count": os.cpu_count()}
try:
    import torch
    env["torch"] = torch.__version__
    env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
except ImportError:
    torch = None
    env["gpu"] = None

df = pd.read_parquet(DATA_PROCESSED / "sir_clean.parquet", columns=["split", "text"])
pool = df.loc[df["split"] == "test", "text"]
texts = pool.sample(n=min(args.n_batch, len(pool)), random_state=0).tolist()
single = texts[:args.n_single]
res = {"environment": env, "rss_start_mb": rss_mb()}

# ------------------------------------------------------------------ TF-IDF auto-coder
tf = joblib.load(MODELS / args.tfidf)
res["tfidf_coder"] = {"size_mb": size_mb(MODELS / args.tfidf), "device": "cpu",
                      "single": time_single(lambda t: tf.predict_proba([t]), single),
                      "batch": time_batch(lambda ts: tf.predict_proba(ts), texts),
                      "rss_after_load_mb": rss_mb()}
print("TF-IDF done")

# ------------------------------------------------------------------ DistilBERT auto-coder
if not args.skip_bert and torch is not None and (MODELS / args.bert_dir).exists():
    res["distilbert_coder"] = {"size_mb": size_mb(MODELS / args.bert_dir)}
    bundle = load_bert(MODELS / args.bert_dir)
    devices = ["cuda", "cpu"] if bundle[2] == "cuda" else ["cpu"]
    for dev in devices:
        tok, model, _ = bundle
        model = model.to(dev)
        b = (tok, model, dev)
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        n_single = args.n_single if dev == "cuda" else min(args.n_single, 100)
        n_batch = len(texts) if dev == "cuda" else min(len(texts), 1000)
        r = {"single": time_single(lambda t: predict_bert_batch(b, [t]), single[:n_single]),
             "batch": time_batch(lambda ts: predict_bert_batch(b, ts, batch_size=64), texts[:n_batch])}
        if dev == "cuda":
            r["peak_gpu_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
        r["rss_mb"] = rss_mb()
        res["distilbert_coder"][dev] = r
        print(f"DistilBERT {dev} done")
    bundle = None

# ------------------------------------------------------------------ HIRA retrieval
q = pd.read_csv(ROOT / "data" / ("hira_queries.csv" if (ROOT / "data" / "hira_queries.csv").exists()
                                 else "hira_queries_draft.csv"))
queries = q["query"].astype(str).tolist()
try:
    from safetylens.hira import load_retriever
    dense = not args.skip_dense
    try:
        hr = load_retriever("", dense=dense)
    except Exception as e:  # sentence-transformers or embeddings missing
        print(f"Dense retriever unavailable ({e}); TF-IDF retrieval only.")
        dense, hr = False, load_retriever("", dense=False)
    res["hira"] = {"corpus_reports": int(len(hr.corpus)),
                   "index_size_mb": {"tfidf": size_mb(MODELS / "hira_tfidf.joblib"),
                                     "embeddings": size_mb(MODELS / "hira_emb.npy")}}
    for m in (["tfidf", "dense", "hybrid"] if dense else ["tfidf"]):
        res["hira"][m] = time_single(lambda s: hr.search(s, method=m, k=50), queries, warmup=3)
    res["hira"]["rss_mb"] = rss_mb()
    print("HIRA done")
except (FileNotFoundError, OSError) as e:
    print(f"HIRA index missing ({e}) – run scripts/build_hira_index.py")

(REPORTS / "benchmark.json").write_text(json.dumps(res, indent=2))


def f(x, nd=1):
    return "–" if x is None else f"{x:.{nd}f}"


lines = [f"# Phase 9 – Speed, memory and size\n",
         f"Machine: {env['os']}, CPU {env['cpu']} ({env['cpu_count']} logical cores), GPU {env['gpu'] or 'none'}, "
         f"Python {env['python']}" + (f", PyTorch {env['torch']}" if env.get("torch") else "") + ".\n",
         "Wall-clock times on this machine; other machines will differ. Single = one report at a time "
         "(dashboard use); batch = many reports at once (back-office recoding).\n",
         "| Component | Device | Size on disk | Single: median (p95) | Batch throughput | Peak GPU memory |",
         "|---|---|---|---|---|---|"]
t = res["tfidf_coder"]
lines.append(f"| Auto-coder TF-IDF + LR | CPU | {f(t['size_mb'])} MB | {f(t['single']['median_ms'], 2)} ms "
             f"({f(t['single']['p95_ms'], 2)}) | {t['batch']['reports_per_s']:,.0f} reports/s | – |")
if "distilbert_coder" in res:
    d = res["distilbert_coder"]
    for dev in ("cuda", "cpu"):
        if dev in d:
            r = d[dev]
            lines.append(f"| Auto-coder DistilBERT | {dev.upper() if dev == 'cpu' else 'GPU'} | {f(d['size_mb'])} MB | "
                         f"{f(r['single']['median_ms'])} ms ({f(r['single']['p95_ms'])}) | "
                         f"{r['batch']['reports_per_s']:,.0f} reports/s | "
                         + (f"{r['peak_gpu_mem_mb']:.0f} MB |" if r.get("peak_gpu_mem_mb") else "– |"))
if "hira" in res:
    h = res["hira"]
    for m in ("tfidf", "dense", "hybrid"):
        if m in h:
            sz = h["index_size_mb"]["tfidf"] if m == "tfidf" else h["index_size_mb"]["embeddings"]
            lines.append(f"| HIRA search ({m}, top 50 of {h['corpus_reports']:,}) | "
                         f"{'CPU' if m == 'tfidf' else 'encoder: GPU/CPU'} | {f(sz)} MB | "
                         f"{f(h[m]['median_ms'])} ms ({f(h[m]['p95_ms'])}) | – | – |")
mem = [x for x in [res.get("rss_start_mb"), t.get("rss_after_load_mb"), res.get("hira", {}).get("rss_mb")] if x]
if mem:
    lines.append(f"\nProcess memory (RSS): {f(mem[0], 0)} MB after loading data → {f(max(mem), 0)} MB peak "
                 "measured (includes the test data frame).")
else:
    lines.append("\nProcess memory not measured (`pip install psutil` to enable).")
md = "\n".join(lines) + "\n"
(REPORTS / "benchmark.md").write_text(md, encoding="utf-8")
print(md)
