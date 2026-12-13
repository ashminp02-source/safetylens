"""O4 evaluation with blinded human relevance judgements.

Step 1 – pool:  python scripts/hira_eval.py pool
   Reads data/hira_queries.csv (query_id, sector, query). For each query takes the top-5 of every
   method, removes duplicates, shuffles, and writes reports/hira_judgements.csv WITHOUT method names
   (method mapping in reports/hira_pool_map.csv – do not open it while judging).
Step 2 – you fill `relevance` in reports/hira_judgements.csv:
   2 = same task and same hazard mechanism (directly useful for this HIRA)
   1 = related hazard or similar work (somewhat useful)
   0 = not useful
Step 3 – score:  python scripts/hira_eval.py score
   Precision@5 (relevance >= 1), nDCG@5 (graded), MRR (first relevance >= 1), per method,
   with 95% bootstrap CIs over queries and a paired comparison against the TF-IDF baseline.
   Writes reports/hira_eval.md and .json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from safetylens.paths import ROOT, REPORTS  # noqa: E402

METHODS = ["tfidf", "dense", "hybrid"]
K = 5
QUERIES = ROOT / "data" / "hira_queries.csv"
JUDGE = REPORTS / "hira_judgements.csv"
POOL_MAP = REPORTS / "hira_pool_map.csv"

ap = argparse.ArgumentParser()
ap.add_argument("step", choices=["pool", "score"])
ap.add_argument("--tag", default="")
ap.add_argument("--n-boot", type=int, default=2000)
ap.add_argument("--judge", default="human", choices=["human", "llm"],
                help="llm = reports/hira_judgements_llm.csv (AI-assisted labels; agreement with human rows reported)")
args = ap.parse_args()


if args.step == "pool":
    from safetylens.hira import load_retriever
    q = pd.read_csv(QUERIES)
    if JUDGE.exists() and pd.read_csv(JUDGE)["relevance"].notna().any():
        sys.exit(f"{JUDGE} already has judgements – move it away before re-pooling.")
    r = load_retriever(args.tag)
    rows, mapping = [], []
    rng = np.random.default_rng(0)
    for qr in q.itertuples():
        pool = {}
        for m in METHODS:
            hits = r.search(qr.query, m, k=K)
            for rank, h in enumerate(hits.itertuples(), 1):
                pool.setdefault(h.doc_id, h.text)
                mapping.append({"query_id": qr.query_id, "method": m, "rank": rank, "doc_id": h.doc_id})
        docs = list(pool.items())
        rng.shuffle(docs)
        rows += [{"query_id": qr.query_id, "query": qr.query, "doc_id": d, "narrative": t, "relevance": ""}
                 for d, t in docs]
    pd.DataFrame(rows).to_csv(JUDGE, index=False)
    pd.DataFrame(mapping).to_csv(POOL_MAP, index=False)
    print(f"{len(q)} queries -> {len(rows)} narratives to judge in {JUDGE}")
    sys.exit(0)

# ---------------------------------------------------------------- score
SFX = "" if args.judge == "human" else "_llm"
j = pd.read_csv(JUDGE if args.judge == "human" else REPORTS / "hira_judgements_llm.csv")
agreement = None
if args.judge == "llm":
    from sklearn.metrics import cohen_kappa_score, confusion_matrix
    val = REPORTS / "hira_validation.csv"   # random 2 per query, judged by the human with the 2-question rule
    hum_src = val if val.exists() and pd.read_csv(val)["relevance"].notna().any() else JUDGE
    print(f"Human labels for agreement: {hum_src.name}")
    hum = pd.read_csv(hum_src).set_index(["query_id", "doc_id"])["relevance"]
    both = j.set_index(["query_id", "doc_id"])["relevance"].to_frame("llm").join(hum.rename("human")).dropna()
    if len(both):
        a, b = both["human"].astype(int), both["llm"].astype(int)
        agreement = {"human_file": hum_src.name, "n_rows": int(len(both)), "exact_%": round(100 * float((a == b).mean()), 1),
                     "within_1_%": round(100 * float(((a - b).abs() <= 1).mean()), 1),
                     "binary_relevant_agree_%": round(100 * float(((a >= 1) == (b >= 1)).mean()), 1),
                     "weighted_kappa": float(cohen_kappa_score(a, b, weights="linear", labels=[0, 1, 2])),
                     "confusion_human_rows_llm_cols": confusion_matrix(a, b, labels=[0, 1, 2]).tolist(),
                     "mean_human": float(a.mean()), "mean_llm": float(b.mean())}
j["relevance"] = pd.to_numeric(j["relevance"], errors="coerce")
# Only queries whose pooled results are ALL judged are scored (no guessing for unjudged rows)
complete = j.groupby("query_id")["relevance"].apply(lambda s: s.notna().all())
missing = int(j["relevance"].isna().sum())
j = j[j["query_id"].isin(complete[complete].index)].copy()
print(f"Scoring {int(complete.sum())} of {len(complete)} queries (fully judged); "
      f"{missing} rows still unjudged are ignored.")
if complete.sum() == 0:
    sys.exit("No fully judged query yet.")
j["relevance"] = j["relevance"].clip(0, 2).astype(int)
rel = j.set_index(["query_id", "doc_id"])["relevance"]
mp = pd.read_csv(POOL_MAP)
mp = mp[mp["query_id"].isin(j["query_id"].unique())]
mp["rel"] = [rel.get((a, b), 0) for a, b in zip(mp["query_id"], mp["doc_id"])]
# Ideal ranking per query = best K judgements across the whole pool (all methods)
ideal = j.groupby("query_id")["relevance"].apply(lambda s: sorted(s, reverse=True)[:K])


def dcg(rs):
    return sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(rs))


per_q = []
for (qid, m), g in mp.sort_values("rank").groupby(["query_id", "method"]):
    rs = g["rel"].tolist()[:K]
    idcg = dcg(ideal[qid])
    first = next((i + 1 for i, r in enumerate(rs) if r >= 1), None)
    per_q.append({"query_id": qid, "method": m, "p@5": float(np.mean([r >= 1 for r in rs])) if rs else 0.0,
                  "ndcg@5": dcg(rs) / idcg if idcg > 0 else 0.0, "mrr": 1 / first if first else 0.0})
pq = pd.DataFrame(per_q)
queries = pq["query_id"].unique()
rng = np.random.default_rng(0)
boot_idx = [rng.choice(len(queries), len(queries)) for _ in range(args.n_boot)]
res = {}
wide = {met: pq.pivot(index="query_id", columns="method", values=met).reindex(queries) for met in ["p@5", "ndcg@5", "mrr"]}
for m in METHODS:
    res[m] = {}
    for met, w in wide.items():
        v = w[m].to_numpy()
        bs = [v[i].mean() for i in boot_idx]
        res[m][met] = {"mean": float(v.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        if m != "tfidf":
            d = v - w["tfidf"].to_numpy()
            bd = [d[i].mean() for i in boot_idx]
            res[m][met]["delta_vs_tfidf"] = float(d.mean())
            res[m][met]["delta_ci95"] = [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]

(REPORTS / f"hira_eval{SFX}.json").write_text(json.dumps({"judge": args.judge, "agreement_with_human": agreement,"n_queries": int(len(queries)), "results": res,
                                                     "unjudged_rows": int(missing),
                                                     "queries_total": int(len(complete))}, indent=2))
title = ("blinded human judgements" if args.judge == "human" else
         "AI-assisted judgements (Claude) – not human-validated")
L = [f"# O4 – HIRA retrieval evaluation ({title})", "",
     f"{len(queries)} of {len(complete)} queries fully judged; top-{K} per method pooled and judged without method labels "
     "(2 = same task & mechanism, 1 = related, 0 = not useful). 95% CIs: bootstrap over queries.", "",
     "| Method | Precision@5 | nDCG@5 | MRR |", "|---|---|---|---|"]
for m in METHODS:
    L.append(f"| {m} | " + " | ".join(
        f"{res[m][met]['mean']:.3f} ({res[m][met]['ci95'][0]:.3f}–{res[m][met]['ci95'][1]:.3f})"
        for met in ["p@5", "ndcg@5", "mrr"]) + " |")
L += ["", "Paired difference vs TF-IDF (same queries):", ""]
for m in ("dense", "hybrid"):
    L.append(f"- {m}: " + "; ".join(
        f"{met} {res[m][met]['delta_vs_tfidf']:+.3f} ({res[m][met]['delta_ci95'][0]:+.3f} to {res[m][met]['delta_ci95'][1]:+.3f})"
        for met in ["p@5", "ndcg@5", "mrr"]))
if agreement:
    L += ["", f"## Agreement of AI labels with human labels (n = {agreement['n_rows']} rows judged by both, {agreement['human_file']})", "",
          f"- Exact agreement {agreement['exact_%']}%; within one grade {agreement['within_1_%']}%; "
          f"relevant (≥1) vs not {agreement['binary_relevant_agree_%']}%; linear-weighted κ = {agreement['weighted_kappa']:.2f}.",
          f"- Mean grade: human {agreement['mean_human']:.2f}, AI {agreement['mean_llm']:.2f}.",
          f"- Confusion (rows = human 0/1/2, cols = AI 0/1/2): {agreement['confusion_human_rows_llm_cols']}",
          "- The AI judge saw only the query and narrative text (not the method mapping, not the human labels)."]
    if agreement["confusion_human_rows_llm_cols"] and sum(1 for r in agreement["confusion_human_rows_llm_cols"] if sum(r)) <= 1:
        L += ["- **The human labels gave the same grade to every row, so they do not discriminate and cannot "
              "validate the AI labels.** The AI-judged results above are therefore unvalidated."]
judge_note = ("one human judge (the author)" if args.judge == "human" else
              "a single AI judge, not validated by a discriminating human judgement (see above)")
L += ["", f"Caveats: {judge_note}; pooled judgements (documents no method retrieved are unjudged); "
      "queries are task descriptions drafted with AI assistance and reviewed by the author (data/hira_queries.csv), "
      "not sampled from real HIRA worksheets."]
(REPORTS / f"hira_eval{SFX}.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
