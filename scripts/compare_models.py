"""Phase 7: paired comparison of the selected TF-IDF model and DistilBERT on the same 2024-25 test set.

Both models were selected on 2023 validation before this script exists; nothing here is tuned.
It answers: is DistilBERT's gain real (paired bootstrap + McNemar), which confusions it fixes,
how the two compare per sector, and how often they agree (a cheap "send to human" signal).

Needs (all produced by earlier steps, none committed for the model files):
  data/processed/sir_clean.parquet
  models/tfidf_lr_event_div_harmonised.joblib
  reports/distilbert_harmonised_test_proba.npy

Usage:
  python scripts/compare_models.py
Outputs:
  reports/model_comparison.md, reports/model_comparison.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

from safetylens.evaluate import macro_f1  # noqa: E402
from safetylens.oiics import EVENT_DIVISIONS  # noqa: E402
from safetylens.paths import DATA_PROCESSED, MODELS, REPORTS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--label", default="label_h")
ap.add_argument("--tfidf", default="tfidf_lr_event_div_harmonised.joblib")
ap.add_argument("--bert-proba", default="distilbert_harmonised_test_proba.npy")
ap.add_argument("--n-boot", type=int, default=1000)
args = ap.parse_args()

df = pd.read_parquet(DATA_PROCESSED / "sir_clean.parquet")
labels = sorted(df[args.label].unique())
test = df[df["split"] == "test"].reset_index(drop=True)  # same order as train_distilbert.py
y = test[args.label].to_numpy()
short = {k: EVENT_DIVISIONS[k].split(" ")[0].rstrip(",") for k in labels}  # Violence, Transportation, ...

tfidf = joblib.load(MODELS / args.tfidf)
if list(tfidf.classes_) != labels:
    sys.exit(f"TF-IDF classes {list(tfidf.classes_)} differ from {labels}")
p_tf = tfidf.predict_proba(test["text"])
p_bt = np.load(REPORTS / args.bert_proba)
if p_bt.shape != p_tf.shape:
    sys.exit(f"DistilBERT proba shape {p_bt.shape} != {p_tf.shape}: was it run with --label {args.label}?")
lab = np.array(labels)
pred = {"TF-IDF + LR": lab[p_tf.argmax(1)], "DistilBERT": lab[p_bt.argmax(1)]}
conf = {"TF-IDF + LR": p_tf.max(1), "DistilBERT": p_bt.max(1)}
a, b = pred["TF-IDF + LR"], pred["DistilBERT"]

# Sanity check against the numbers each training script reported
summary = {k: {"macro_f1": macro_f1(y, v), "accuracy": float((y == v).mean())} for k, v in pred.items()}

# 1. Paired bootstrap of the macro-F1 difference (same resampled reports for both models)
rng = np.random.default_rng(0)
n = len(y)
diffs = []
for _ in range(args.n_boot):
    idx = rng.integers(0, n, n)
    diffs.append(macro_f1(y[idx], b[idx]) - macro_f1(y[idx], a[idx]))
diffs = np.array(diffs)
paired = {"delta_macro_f1": summary["DistilBERT"]["macro_f1"] - summary["TF-IDF + LR"]["macro_f1"],
          "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
          "share_of_resamples_bert_better": float((diffs > 0).mean())}

# 2. McNemar (exact): reports only one model gets right
ca, cb = a == y, b == y
only_tf, only_bt = int((ca & ~cb).sum()), int((~ca & cb).sum())
mcnemar = {"tfidf_right_bert_wrong": only_tf, "bert_right_tfidf_wrong": only_bt,
           "both_wrong": int((~ca & ~cb).sum()), "both_right": int((ca & cb).sum()),
           "p_value": float(binomtest(only_bt, only_tf + only_bt, 0.5).pvalue) if only_tf + only_bt else 1.0}

# 3. Confusion pairs: largest off-diagonal cells, both models
cm = {k: confusion_matrix(y, v, labels=labels) for k, v in pred.items()}
pairs = []
for i, t in enumerate(labels):
    for j, p in enumerate(labels):
        if i != j:
            pairs.append({"true": short[t], "predicted": short[p],
                          "tfidf": int(cm["TF-IDF + LR"][i, j]), "bert": int(cm["DistilBERT"][i, j])})
pairs = sorted(pairs, key=lambda r: -r["tfidf"])[:12]

# 4. Per-sector macro-F1
sectors = []
for sec, idx in test.groupby("sector").indices.items():
    sectors.append({"sector": sec, "n": len(idx),
                    "tfidf": round(macro_f1(y[idx], a[idx]), 4), "bert": round(macro_f1(y[idx], b[idx]), 4)})
sectors = sorted(sectors, key=lambda r: -r["n"])

# 5. Agreement as a review signal
agree = a == b
agreement = {"agree_%": round(100 * agree.mean(), 1),
             "accuracy_when_agree_%": round(100 * ca[agree].mean(), 1),
             "bert_accuracy_when_disagree_%": round(100 * cb[~agree].mean(), 1) if (~agree).any() else None,
             "tfidf_accuracy_when_disagree_%": round(100 * ca[~agree].mean(), 1) if (~agree).any() else None}
# Policy compared at equal review workload: auto-code if both agree, else send to a human
review_share = 1 - agree.mean()
thr = np.quantile(conf["DistilBERT"], review_share)  # BERT confidence cut sending the same share to review
keep = conf["DistilBERT"] > thr
agreement["policy_equal_workload"] = {
    "review_%": round(100 * review_share, 1),
    "agree_rule_auto_accuracy_%": round(100 * ca[agree].mean(), 1),
    "bert_confidence_rule_auto_accuracy_%": round(100 * cb[keep].mean(), 1)}

out = {"summary": summary, "paired_bootstrap": paired, "mcnemar": mcnemar, "confusion_pairs": pairs,
       "per_sector": sectors, "agreement": agreement, "n_test": int(n)}
(REPORTS / "model_comparison.json").write_text(json.dumps(out, indent=2))

L = ["# Model comparison – TF-IDF + LR vs DistilBERT (same 2024–25 test set, harmonised labels)", "",
     f"n = {n:,}. Both models were selected on 2023 validation; this comparison tunes nothing.", "",
     "| Model | Macro-F1 | Accuracy |", "|---|---|---|"]
L += [f"| {k} | {v['macro_f1']:.3f} | {v['accuracy']:.3f} |" for k, v in summary.items()]
L += ["", "## Is the gain real?", "",
      f"- Paired bootstrap ({args.n_boot} resamples): Δ macro-F1 = {paired['delta_macro_f1']:+.3f} "
      f"(95% CI {paired['ci95'][0]:+.3f} to {paired['ci95'][1]:+.3f}); DistilBERT better in "
      f"{100 * paired['share_of_resamples_bert_better']:.1f}% of resamples.",
      f"- McNemar (exact): DistilBERT right & TF-IDF wrong = {only_bt}, TF-IDF right & DistilBERT wrong = "
      f"{only_tf}, p = {mcnemar['p_value']:.2g}. Both wrong = {mcnemar['both_wrong']}.",
      "", "## Largest confusions (true → predicted), counts", "",
      "| True | Predicted | TF-IDF | DistilBERT | Change |", "|---|---|---|---|---|"]
L += [f"| {r['true']} | {r['predicted']} | {r['tfidf']} | {r['bert']} | {r['bert'] - r['tfidf']:+d} |" for r in pairs]
L += ["", "## Per sector (macro-F1)", "", "| Sector | n | TF-IDF | DistilBERT |", "|---|---|---|---|"]
L += [f"| {r['sector']} | {r['n']:,} | {r['tfidf']:.3f} | {r['bert']:.3f} |" for r in sectors]
pol = agreement["policy_equal_workload"]
L += ["", "Small sectors have wide uncertainty; treat their differences as indicative only.", "",
      "## Agreement as a human-review signal", "",
      f"- Models agree on {agreement['agree_%']}% of reports; accuracy on those {agreement['accuracy_when_agree_%']}%.",
      f"- On disagreements: DistilBERT right {agreement['bert_accuracy_when_disagree_%']}%, "
      f"TF-IDF right {agreement['tfidf_accuracy_when_disagree_%']}%.",
      f"- Same review workload ({pol['review_%']}% sent to a human): 'auto-code only if both agree' → "
      f"{pol['agree_rule_auto_accuracy_%']}% accuracy on the rest; 'DistilBERT confidence cut' → "
      f"{pol['bert_confidence_rule_auto_accuracy_%']}%.",
      "", "Note: accuracy is measured against OSHA's codes, which are themselves human judgements, "
      "not ground truth."]
(REPORTS / "model_comparison.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
print("\nSaved reports/model_comparison.md and .json")
