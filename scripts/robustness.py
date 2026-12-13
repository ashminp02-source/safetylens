"""Phase 9: robustness of the incident auto-coder to realistic input changes.

Part A – perturbed test set. A random sample of the 2024-25 test set is re-scored after each change
(typos, terse reports, lower case without punctuation, British/Indian vocabulary). Reported per model:
macro-F1 and accuracy, change vs the clean text with a paired bootstrap 95% CI, share of predictions
that flip, and the auto-code share/accuracy at the 0.9 review threshold.

Part B – challenge set (data/challenge_set.csv, 30 short narratives written for this test: Indian
plant context, negations, very short and informal reports, OIICS multi-event precedence rules).
Expected codes were drafted with AI assistance from OIICS rules and reviewed by the author (no changes).
It is a qualitative probe, not a benchmark: 30 items give a very wide confidence interval.

Nothing here is used to change or select a model.

Usage:
  python scripts/robustness.py                 # TF-IDF + DistilBERT (GPU if available)
  python scripts/robustness.py --skip-bert     # TF-IDF only
Outputs:
  reports/robustness.md, reports/robustness.json, reports/challenge_set_predictions.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from safetylens import perturb  # noqa: E402
from safetylens.coder import REVIEW_THRESHOLD, load_bert, predict_bert_batch  # noqa: E402
from safetylens.oiics import EVENT_DIVISIONS  # noqa: E402
from safetylens.paths import DATA_PROCESSED, MODELS, REPORTS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=5000, help="test-set sample size")
ap.add_argument("--label", default="label_h")
ap.add_argument("--tfidf", default="tfidf_lr_event_div_harmonised.joblib")
ap.add_argument("--bert-dir", default="distilbert_harmonised")
ap.add_argument("--skip-bert", action="store_true")
ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()


def fast_macro_f1(y: np.ndarray, p: np.ndarray, k: int) -> float:
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)
    present = cm.sum(1) > 0
    return float(f1[present].mean())


def paired_delta(y, p0, p1, k, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(y)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        d.append(fast_macro_f1(y[i], p1[i], k) - fast_macro_f1(y[i], p0[i], k))
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


# ------------------------------------------------------------------ data and models
df = pd.read_parquet(DATA_PROCESSED / "sir_clean.parquet")
test = df[df["split"] == "test"].sample(n=min(args.n, (df["split"] == "test").sum()), random_state=args.seed)
test = test.reset_index(drop=True)
tfidf = joblib.load(MODELS / args.tfidf)
labels = list(tfidf.classes_)
lab = np.array(labels)
k = len(labels)
y = pd.Series(test[args.label]).map({c: i for i, c in enumerate(labels)}).to_numpy()

models = {"TF-IDF + LR": lambda texts: tfidf.predict_proba(texts)}
if not args.skip_bert:
    bundle = load_bert(MODELS / args.bert_dir)
    if bundle is None:
        print("DistilBERT not available (model folder or torch missing) – TF-IDF only.")
    else:
        models["DistilBERT"] = lambda texts: predict_bert_batch(bundle, list(texts))
        print(f"DistilBERT on {bundle[2]}")

def _stable(t: str) -> int:
    """Per-text seed that is the same in every run (str hash() is salted per process)."""
    return int(hashlib.md5(t.encode("utf-8")).hexdigest()[:8], 16)


variants = {
    "clean": lambda t: t,
    "typos 5% of words": lambda t: perturb.typos(t, 0.05, seed=_stable(t)),
    "typos 15% of words": lambda t: perturb.typos(t, 0.15, seed=_stable(t)),
    "first 12 words only": lambda t: perturb.truncate_words(t, 12),
    "first sentence only": perturb.first_sentence,
    "lower case, no punctuation": perturb.lower_no_punct,
    "British/Indian vocabulary": perturb.regional,
}
texts = {v: test["text"].map(f).tolist() for v, f in variants.items()}
regional_mask = test["text"].map(perturb.regional_hits).to_numpy() > 0
mean_words = {v: float(np.mean([len(t.split()) for t in ts])) for v, ts in texts.items()}

# ------------------------------------------------------------------ Part A
results, rows = {}, []
for m, fn in models.items():
    t0 = time.time()
    proba = {v: fn(ts) for v, ts in texts.items()}
    pred = {v: p.argmax(1) for v, p in proba.items()}
    conf = {v: p.max(1) for v, p in proba.items()}
    results[m] = {}
    for v in variants:
        auto = conf[v] >= REVIEW_THRESHOLD
        r = {"macro_f1": fast_macro_f1(y, pred[v], k), "accuracy": float((pred[v] == y).mean()),
             "flip_vs_clean_%": float(100 * (pred[v] != pred["clean"]).mean()),
             "auto_coded_%": float(100 * auto.mean()),
             "auto_accuracy_%": float(100 * (pred[v][auto] == y[auto]).mean()) if auto.any() else None,
             "mean_words": mean_words[v]}
        r["delta_macro_f1"] = r["macro_f1"] - fast_macro_f1(y, pred["clean"], k)
        r["delta_ci95"] = [0.0, 0.0] if v == "clean" else paired_delta(y, pred["clean"], pred[v], k,
                                                                     args.n_boot, args.seed)
        if v == "British/Indian vocabulary":
            sub = regional_mask
            r["n_changed"] = int(sub.sum())
            r["subset_accuracy_clean"] = float((pred["clean"][sub] == y[sub]).mean()) if sub.any() else None
            r["subset_accuracy_changed"] = float((pred[v][sub] == y[sub]).mean()) if sub.any() else None
            r["subset_flip_%"] = float(100 * (pred[v][sub] != pred["clean"][sub]).mean()) if sub.any() else None
        results[m][v] = r
        rows.append({"model": m, "variant": v, **{kk: vv for kk, vv in r.items() if kk != "delta_ci95"},
                     "delta_lo": r["delta_ci95"][0], "delta_hi": r["delta_ci95"][1]})
    print(f"{m}: {time.time() - t0:.0f} s for {len(variants)} variants × {len(test)} reports")

# ------------------------------------------------------------------ Part B
ch = pd.read_csv(ROOT / "data" / "challenge_set.csv", dtype={"expected_div": str})
for m, fn in models.items():
    p = fn(ch["text"].tolist())
    ch[f"{m} pred"] = lab[p.argmax(1)]
    ch[f"{m} conf"] = p.max(1).round(3)
    ch[f"{m} correct"] = ch[f"{m} pred"] == ch["expected_div"]
ch.to_csv(REPORTS / "challenge_set_predictions.csv", index=False)
challenge = {m: {"correct": int(ch[f"{m} correct"].sum()), "n": len(ch),
                 "by_kind": ch.groupby("kind")[f"{m} correct"].agg(["sum", "count"]).astype(int)
                 .apply(lambda r: f"{r['sum']}/{r['count']}", axis=1).to_dict(),
                 "wrong_but_confident_ge_0.9": int((~ch[f"{m} correct"] & (ch[f"{m} conf"] >= REVIEW_THRESHOLD)).sum())}
             for m in models}

# ------------------------------------------------------------------ outputs
out = {"n_test_sample": len(test), "seed": args.seed, "review_threshold": REVIEW_THRESHOLD,
       "perturbations": results, "challenge_set": challenge,
       "note": "Challenge-set expected codes drafted with AI assistance from OIICS rules; reviewed by the author (no changes)."}
(REPORTS / "robustness.json").write_text(json.dumps(out, indent=2))

tab = pd.DataFrame(rows)
fmt = []
for m in models:
    fmt.append(f"\n### {m}\n\n| Variant | Words (mean) | Macro-F1 | Δ vs clean (95% CI) | Accuracy | Flipped | "
               f"Auto-coded ≥ {REVIEW_THRESHOLD} (acc.) |\n|---|---|---|---|---|---|---|")
    for _, r in tab[tab["model"] == m].iterrows():
        d = "–" if r["variant"] == "clean" else f"{r['delta_macro_f1']:+.3f} ({r['delta_lo']:+.3f} to {r['delta_hi']:+.3f})"
        aa = f"{r['auto_accuracy_%']:.1f}%" if pd.notna(r["auto_accuracy_%"]) else "–"
        fmt.append(f"| {r['variant']} | {r['mean_words']:.0f} | {r['macro_f1']:.3f} | {d} | {r['accuracy']:.3f} | "
                   f"{r['flip_vs_clean_%']:.1f}% | {r['auto_coded_%']:.1f}% ({aa}) |")
    rr = results[m]["British/Indian vocabulary"]
    if rr.get("n_changed"):
        fmt.append(f"\nBritish/Indian vocabulary, only the {rr['n_changed']} reports that contained a replaced term: "
                   f"accuracy {rr['subset_accuracy_clean']:.3f} → {rr['subset_accuracy_changed']:.3f}, "
                   f"{rr['subset_flip_%']:.1f}% of predictions changed.")

chl = ["\n| Model | Correct | " + " | ".join(sorted(ch["kind"].unique())) + " | Wrong with conf ≥ 0.9 |",
       "|---|---|" + "---|" * ch["kind"].nunique() + "---|"]
for m, c in challenge.items():
    chl.append(f"| {m} | {c['correct']}/{c['n']} | " + " | ".join(c["by_kind"][kd] for kd in sorted(c["by_kind"]))
               + f" | {c['wrong_but_confident_ge_0.9']} |")
wrong = ch[~ch[[f"{m} correct" for m in models]].all(axis=1)]
wl = ["\n| ID | Kind | Narrative | Expected | " + " | ".join(models) + " |", "|---|---|---|---|" + "---|" * len(models)]
for _, r in wrong.iterrows():
    wl.append(f"| {r['id']} | {r['kind']} | {r['text']} | {r['expected_div']} | "
              + " | ".join(f"{r[f'{m} pred']} ({r[f'{m} conf']:.2f})" for m in models) + " |")

md = f"""# Phase 9 – Robustness of the incident auto-coder

Random sample of {len(test):,} reports from the 2024–25 test set (seed {args.seed}); the same reports are
re-scored after each change. Paired bootstrap ({args.n_boot} resamples) for the change in macro-F1.
"Flipped" = share of reports whose predicted class differs from the prediction on the clean text.
Models were not retrained or tuned for this test.

## A. Perturbed test reports
{chr(10).join(fmt)}

Notes
- Typos: each word longer than 3 letters is changed with the given probability (swap, drop or double a letter).
- Truncation imitates terse reports; the labels still come from the full OSHA narrative, so some
  truncated texts no longer contain the information needed – a drop is expected.
- Vocabulary list (`src/safetylens/perturb.py`) was chosen by the author; it is not a validated dialect model.

## B. Challenge set (30 hand-written narratives)

Expected codes drafted with AI assistance from OIICS rules and reviewed by the author (accepted without changes). 30 items are a
qualitative probe only – a 95% CI on 30 items is roughly ±15 percentage points.
{chr(10).join(chl)}

Items at least one model got wrong (division codes: {", ".join(f"{c} = {EVENT_DIVISIONS[c].split(' ')[0].rstrip(',')}" for c in labels)}):
{chr(10).join(wl) if len(wrong) else "_none_"}

Full predictions: `reports/challenge_set_predictions.csv`.
"""
(REPORTS / "robustness.md").write_text(md, encoding="utf-8")
print(md)
