"""Phase 6 step 2: baseline auto-coders for OIICS event division.

Models (all CPU):
  1. majority class           – the floor any model must beat
  2. keyword rules            – what a safety officer could write by hand
  3. TF-IDF + logistic regression (C tuned on the 2023 validation year)

Usage:
  python scripts/train_baseline.py                       # Phase 6 baseline (original OSHA labels)
  python scripts/train_baseline.py --label label_h --c-grid 2 8 32 64 --tag harmonised
      # Phase 7: animal codes harmonised to the 2024+ convention, wider C search
Writes reports/baseline{_tag}_metrics.json, reports/baseline{_tag}_report.md,
       reports/figures/cm_tfidf_lr{_tag}.png, reports/baseline{_tag}_errors_sample.csv,
       models/tfidf_lr_event_div{_tag}.joblib
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from safetylens.evaluate import evaluate, expected_calibration_error, macro_f1  # noqa: E402
from safetylens.oiics import EVENT_DIVISIONS  # noqa: E402
from safetylens.paths import DATA_PROCESSED, MODELS, REPORTS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--label", default="label", choices=["label", "label_h"],
                help="label = original OSHA division; label_h = animal codes harmonised to 2024+ convention")
ap.add_argument("--c-grid", type=float, nargs="+", default=[0.5, 2.0, 8.0])
ap.add_argument("--class-weight", default="balanced", choices=["balanced", "none"])
ap.add_argument("--tag", default="", help="suffix for output files, e.g. harmonised")
args = ap.parse_args()
sfx = f"_{args.tag}" if args.tag else ""

df = pd.read_parquet(DATA_PROCESSED / "sir_clean.parquet")
if args.label not in df:
    sys.exit(f"Column {args.label} missing – rerun scripts/prepare_data.py first.")
df["label"] = df[args.label]
train, val, test = (df[df["split"] == s] for s in ("train", "val", "test"))
labels = sorted(df["label"].unique())
names = {k: v for k, v in EVENT_DIVISIONS.items() if k in labels}
print(f"train {len(train):,} | val {len(val):,} | test {len(test):,} | classes {labels}")

results, predictions = {}, {}

# 1. Majority class
majority = train["label"].mode()[0]
predictions["majority"] = np.full(len(test), majority)

# 2. Keyword rules (checked in order; first match wins; else majority)
RULES = [
    ("3", r"\b(fire|explosion|exploded|flash ?fire|ignited|blast)\b"),
    ("5", r"\b(electrocut\w*|electric(al)? shock|shocked|arc flash|chemical|ammonia|chlorine|inhal\w*|heat (stroke|exhaustion|illness)|exposed to|fumes?|caustic|acid)\b"),
    ("2", r"\b(forklift|vehicle|truck|car|tractor|collision|collided|rolled over|rollover|backed over|run over|crash\w*|struck by a (car|vehicle|truck))\b"),
    ("4", r"\b(fell|falls?|fallen|slipped|tripped|ladder|roof|scaffold\w*)\b"),
    ("1", r"\b(assault\w*|attacked|bitten|bit|dog|patient|inmate|punched|kicked by|cow|horse|bull)\b"),
    ("7", r"\b(lifting|lifted|strain\w*|pulled a muscle|overexert\w*|twisted)\b"),
    ("6", r"\b(caught|struck|amputat\w*|crush\w*|pinned|pinch\w*|machine|saw|press|conveyor|roller|blade|lacerat\w*)\b"),
]


def rule_predict(texts):
    out = []
    for t in texts.str.lower():
        for lab, pat in RULES:
            if lab in labels and re.search(pat, t):
                out.append(lab)
                break
        else:
            out.append(majority)
    return np.array(out)


predictions["keyword_rules"] = rule_predict(test["text"])

# 3. TF-IDF + logistic regression, C chosen on validation macro-F1
best = None
for C in args.c_grid:
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True, max_features=300_000)),
        ("clf", LogisticRegression(C=C, max_iter=2000, class_weight=None if args.class_weight == "none" else "balanced")),
    ])
    t0 = time.time()
    pipe.fit(train["text"], train["label"])
    f1 = macro_f1(val["label"], pipe.predict(val["text"]))
    print(f"  C={C:<4} validation macro-F1 = {f1:.4f}  ({time.time() - t0:.0f}s)")
    if best is None or f1 > best[1]:
        best = (C, f1, pipe)
C, val_f1, model = best
edge = " (edge of grid – consider widening)" if C in (min(args.c_grid), max(args.c_grid)) and len(args.c_grid) > 1 else ""
print(f"Selected C={C}{edge} (validation macro-F1 {val_f1:.4f}); evaluated once on the untouched test set.")
t0 = time.time()
proba = model.predict_proba(test["text"])
infer_ms = 1000 * (time.time() - t0) / len(test)
classes = model.classes_
predictions["tfidf_logreg"] = classes[proba.argmax(axis=1)]

# Evaluate all on the test set
for name, pred in predictions.items():
    results[name] = evaluate(test["label"].to_numpy(), pred, labels, names)
results["tfidf_logreg"]["ece"] = expected_calibration_error(test["label"], proba, classes)
results["tfidf_logreg"]["inference_ms_per_report"] = infer_ms
results["tfidf_logreg"]["chosen_C"] = C
results["tfidf_logreg"]["val_macro_f1"] = val_f1

# Confidence threshold analysis: share sent to human review vs accuracy of the rest
conf = proba.max(axis=1)
correct = predictions["tfidf_logreg"] == test["label"].to_numpy()
abstain = [{"threshold": t, "auto_coded_%": round(100 * (conf >= t).mean(), 1),
            "accuracy_auto_coded_%": round(100 * correct[conf >= t].mean(), 1) if (conf >= t).any() else None}
           for t in (0.0, 0.5, 0.7, 0.8, 0.9)]
results["tfidf_logreg"]["abstention"] = abstain

# Slice: test records whose narrative does not mention animals/insects (unaffected by the 2024 coding change)
if "animal_text" in test:
    m = ~test["animal_text"].to_numpy()
    results["tfidf_logreg"]["macro_f1_excl_animal_codes"] = macro_f1(test["label"].to_numpy()[m], predictions["tfidf_logreg"][m])
    results["tfidf_logreg"]["n_excl_animal_codes"] = int(m.sum())

# Per-sector macro-F1 for the TF-IDF model
sector_rows = []
for sec, g in test.assign(pred=predictions["tfidf_logreg"]).groupby("sector"):
    sector_rows.append({"sector": sec, "n": len(g), "macro_f1": round(macro_f1(g["label"], g["pred"]), 4),
                        "accuracy": round(float((g["label"] == g["pred"]).mean()), 4)})
results["tfidf_logreg"]["per_sector"] = sector_rows

# Explainability: top words per class
vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
vocab = np.array(vec.get_feature_names_out())
top_words = {names.get(c, c): vocab[np.argsort(clf.coef_[i])[::-1][:12]].tolist() for i, c in enumerate(clf.classes_)}

# Save artefacts
MODELS.mkdir(exist_ok=True)
(REPORTS / "figures").mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODELS / f"tfidf_lr_event_div{sfx}.joblib")

cm = results["tfidf_logreg"]["confusion_matrix"]
cm_norm = cm.div(cm.sum(axis=1), axis=0).fillna(0)
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(cm_norm.values, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(cm)), [c[:28] for c in cm.columns], rotation=45, ha="right")
ax.set_yticks(range(len(cm)), [c[:28] for c in cm.index])
for i in range(len(cm)):
    for j in range(len(cm)):
        ax.text(j, i, f"{cm.values[i, j]}", ha="center", va="center", fontsize=7,
                color="white" if cm_norm.values[i, j] > 0.5 else "black")
ax.set_xlabel("Predicted")
ax.set_ylabel("True (OSHA code)")
ax.set_title("TF-IDF + LR – test set (2024–2025), row-normalised colour, counts shown")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(REPORTS / "figures" / f"cm_tfidf_lr{sfx}.png", dpi=150)

errors = test.assign(pred=predictions["tfidf_logreg"], confidence=conf)[~correct]
errors = errors.assign(true_name=errors["label"].map(names), pred_name=errors["pred"].map(names))
errors.sample(min(200, len(errors)), random_state=0)[
    ["upa", "sector", "true_name", "pred_name", "confidence", "text"]].to_csv(REPORTS / f"baseline{sfx}_errors_sample.csv", index=False)

serialisable = {m: {k: v for k, v in r.items() if k != "confusion_matrix"} for m, r in results.items()}
serialisable["top_words"] = top_words
(REPORTS / f"baseline{sfx}_metrics.json").write_text(json.dumps(serialisable, indent=2))

# Markdown report
lines = [f"# TF-IDF baselines – labels: {args.label}, C grid: {args.c_grid}, class weight: {args.class_weight}", "",
         f"Test set: SIR reports dated 2024–2025, n = {len(test):,}. Train: ≤ 2022 (n = {len(train):,}); "
         f"validation: 2023 (n = {len(val):,}).", "",
         "| Model | Macro-F1 (95% CI) | Weighted-F1 | Accuracy |", "|---|---|---|---|"]
for m, r in results.items():
    lo, hi = r["macro_f1_ci95"]
    lines.append(f"| {m} | {r['macro_f1']:.3f} ({lo:.3f}–{hi:.3f}) | {r['weighted_f1']:.3f} | {r['accuracy']:.3f} |")
r = results["tfidf_logreg"]
lines += ["", f"TF-IDF + LR: C = {C}, expected calibration error = {r['ece']:.3f}, "
          f"inference = {infer_ms:.3f} ms/report (CPU). Validation macro-F1 {val_f1:.3f}.",
          f"Macro-F1 on test records whose narrative does not mention animals/insects: {r.get('macro_f1_excl_animal_codes', float('nan')):.3f} "
          f"(n = {r.get('n_excl_animal_codes', 0):,}).", "", "## Per-class (TF-IDF + LR)", "",
          "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
for cls, v in r["per_class"].items():
    lines.append(f"| {cls} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1-score']:.3f} | {int(v['support'])} |")
lines += ["", "## Confidence threshold (human review of the rest)", "",
          "| Threshold | Auto-coded % | Accuracy of auto-coded % |", "|---|---|---|"]
lines += [f"| {a['threshold']} | {a['auto_coded_%']} | {a['accuracy_auto_coded_%']} |" for a in abstain]
lines += ["", "## Per sector", "", "| Sector | n | Macro-F1 | Accuracy |", "|---|---|---|---|"]
lines += [f"| {s['sector']} | {s['n']} | {s['macro_f1']:.3f} | {s['accuracy']:.3f} |" for s in sector_rows]
lines += ["", "## Top words per class (TF-IDF + LR)", ""]
lines += [f"- **{c}**: {', '.join(w)}" for c, w in top_words.items()]
lines += ["", f"![confusion matrix](figures/cm_tfidf_lr{sfx}.png)", "",
          f"Error sample for manual review: `reports/baseline{sfx}_errors_sample.csv`."]
(REPORTS / f"baseline{sfx}_report.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[:12]))
print(f"\nSaved: reports/baseline{sfx}_report.md (+ metrics JSON, confusion matrix, error sample, model)")
