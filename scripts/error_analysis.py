"""Phase 6 step 3: targeted error review sheet for the TF-IDF + LR baseline.

Picks the most frequent confusion pairs on the test set and samples examples of each,
with the words that pushed the model towards its (wrong) answer.

Usage: python scripts/error_analysis.py [--pairs 6] [--per-pair 15]
Writes reports/error_review.csv  (open in Excel; fill the last three columns)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from safetylens.oiics import EVENT_DIVISIONS  # noqa: E402
from safetylens.paths import DATA_PROCESSED, MODELS, REPORTS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", type=int, default=6)
ap.add_argument("--per-pair", type=int, default=15)
args = ap.parse_args()

df = pd.read_parquet(DATA_PROCESSED / "sir_clean.parquet")
test = df[df["split"] == "test"].reset_index(drop=True)
model = joblib.load(MODELS / "tfidf_lr_event_div.joblib")
vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
classes = list(clf.classes_)
vocab = np.array(vec.get_feature_names_out())

X = vec.transform(test["text"])
proba = clf.predict_proba(X)
test["pred"] = np.array(classes)[proba.argmax(axis=1)]
test["confidence"] = proba.max(axis=1).round(3)
test["p_true_label"] = proba[np.arange(len(test)), [classes.index(c) for c in test["label"]]].round(3)

wrong = test[test["pred"] != test["label"]]
pairs = wrong.groupby(["label", "pred"]).size().sort_values(ascending=False).head(args.pairs)
print("Most frequent confusions (true -> predicted):")
for (t, p), n in pairs.items():
    print(f"  {n:>4}  {EVENT_DIVISIONS[t]}  ->  {EVENT_DIVISIONS[p]}")


def evidence(i: int, cls: str, k: int = 6) -> str:
    """Words in this narrative that most increase the score of class `cls` (tf-idf × coefficient)."""
    row = X[i]
    contrib = row.multiply(clf.coef_[classes.index(cls)]).toarray().ravel()
    idx = np.argsort(contrib)[::-1][:k]
    return ", ".join(f"{vocab[j]} ({contrib[j]:+.2f})" for j in idx if contrib[j] > 0)


rows = []
for (t, p), n in pairs.items():
    sample = wrong[(wrong["label"] == t) & (wrong["pred"] == p)].sample(
        min(args.per_pair, n), random_state=0)
    for i, r in sample.iterrows():
        rows.append({
            "pair": f"{EVENT_DIVISIONS[t]} -> {EVENT_DIVISIONS[p]}",
            "pair_count_in_test": n,
            "upa": r["upa"], "date": r["date"].date() if pd.notna(r["date"]) else "",
            "sector": r["sector"], "osha_event_code": r["event"],
            "osha_label": EVENT_DIVISIONS[t], "model_label": EVENT_DIVISIONS[p],
            "model_confidence": r["confidence"], "prob_of_osha_label": r["p_true_label"],
            "words_for_model_label": evidence(i, p), "words_for_osha_label": evidence(i, t),
            "narrative": r["text"],
            "reviewer_verdict": "", "reviewer_correct_division": "", "reviewer_notes": "",
        })

out = pd.DataFrame(rows)
REPORTS.mkdir(exist_ok=True)
out.to_csv(REPORTS / "error_review.csv", index=False, encoding="utf-8-sig")

# Drift check: share of each division by year (does OSHA coding shift over time?)
by_year = pd.crosstab(df["year"], df["label"].map(EVENT_DIVISIONS), normalize="index").mul(100).round(1)
by_year.to_csv(REPORTS / "label_share_by_year.csv")
print("\nShare of each event division by year (%) – look for sudden jumps (possible coding changes):")
print(by_year.to_string())
# Targeted drift check: animal/insect narratives – which division did OSHA code them to, each year?
animal = df["text"].str.contains(r"\b(?:bit|bitten|bite|bites|stung|sting|dog|dogs|snake|rattlesnake|bee|bees|wasp|horse|cow|cat)\b",
                                 case=False, regex=True)
animal_tab = pd.crosstab(df.loc[animal, "year"], df.loc[animal, "label"].map(EVENT_DIVISIONS))
animal_tab.to_csv(REPORTS / "animal_narratives_by_year.csv")
print("\nNarratives mentioning bites/stings/animals – OSHA event division by year (counts):")
print(animal_tab.to_string())
top_codes = (df[animal].groupby(["year", "event"]).size().rename("n").reset_index()
             .sort_values(["year", "n"], ascending=[True, False]).groupby("year").head(3))
print("\nTop 3 OSHA event codes for those narratives, per year:")
print(top_codes.to_string(index=False))

print(f"\nSaved: reports/error_review.csv ({len(out)} rows), reports/label_share_by_year.csv, reports/animal_narratives_by_year.csv")
print("Verdict codes: A = model wrong | B = OSHA code arguable / boundary case | "
      "C = narrative too vague to decide | D = looks like a coding-rule change")
