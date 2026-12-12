"""Objective O3: apply the SIR-trained coders to ITA case-detail narratives (2023-24 filings).

Reference = OSHA's `event_code_pred` division, harmonised like label_h. That column is itself an
OSHA-provided *predicted* code, so every number here is agreement between two automated coders
(Cohen's kappa), not accuracy. Nothing is tuned on ITA data: the models are used exactly as selected
on SIR 2023 validation.

TF-IDF scores every eligible case (CPU, minutes). DistilBERT scores a simple random sample
(--sample, default 50,000; ~10-15 min per text variant on a GTX 1650 Ti).
Two text variants are compared: `what_happened` only, and what_happened + before_incident + object.

Usage:
  python scripts/transfer_ita.py                 # both models
  python scripts/transfer_ita.py --skip-bert     # TF-IDF only (no GPU needed)
Outputs:
  reports/transfer_ita.md, reports/transfer_ita.json, reports/transfer_ita_disagreements.csv,
  reports/figures/cm_ita_<model>.png
"""
from __future__ import annotations

import argparse
import json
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
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix  # noqa: E402

from safetylens.data_prep import ITA_TEXT_FULL, prepare_ita  # noqa: E402
from safetylens.evaluate import bootstrap_ci  # noqa: E402
from safetylens.oiics import EVENT_DIVISIONS  # noqa: E402
from safetylens.paths import DATA_PROCESSED, MODELS, REPORTS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sample", type=int, default=50_000)
ap.add_argument("--skip-bert", action="store_true")
ap.add_argument("--tfidf", default="tfidf_lr_event_div_harmonised.joblib")
ap.add_argument("--bert-dir", default="distilbert_harmonised")
ap.add_argument("--eval-batch-size", type=int, default=128)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

# ---------------------------------------------------------------- data
need = ["id", "establishment_id", "case_number", "date_of_incident", "naics_code", "incident_outcome",
        "type_of_incident", "event_code_pred", *ITA_TEXT_FULL]
raw = pd.read_parquet(DATA_PROCESSED / "ita_case.parquet", columns=need)
ita, log = prepare_ita(raw)
del raw

# Same incident text already seen in SIR training data -> excluded (it would inflate agreement)
sir = pd.read_parquet(DATA_PROCESSED / "sir_clean.parquet", columns=["text", "split", "label_h"])
from safetylens.data_prep import normalise_text  # noqa: E402
train_keys = set(sir.loc[sir["split"] == "train", "text"].map(normalise_text))
seen = ita["text_key"].isin(train_keys)
log["excluded_text_in_sir_train"] = int(seen.sum())
ita = ita[~seen].reset_index(drop=True)
log["eligible_cases"] = len(ita)
print("Preparation:", json.dumps(log, indent=1))

labels = sorted(sir["label_h"].unique())
names = {k: EVENT_DIVISIONS[k] for k in labels}
short = {k: v.split(" ")[0].rstrip(",") for k, v in names.items()}
sample = ita.sample(n=min(args.sample, len(ita)), random_state=args.seed).reset_index(drop=True)


def fast_kappa(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Cohen's kappa on integer-coded labels (same result as sklearn, fast enough to bootstrap 1.5M cases)."""
    cm = np.bincount(a * k + b, minlength=k * k).reshape(k, k).astype(float)
    n = cm.sum()
    po, pe = np.trace(cm) / n, (cm.sum(0) @ cm.sum(1)) / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else 0.0


def kappa_block(ref, pred, conf=None) -> dict:
    ref, pred = np.asarray(ref), np.asarray(pred)
    idx = {c: i for i, c in enumerate(labels)}
    ri, pi = np.vectorize(idx.get)(ref), np.vectorize(idx.get)(pred)
    k = fast_kappa(ri, pi, len(labels))
    lo, hi = bootstrap_ci(ri, pi, lambda a, b: fast_kappa(a, b, len(labels)), n_boot=300)
    rep = classification_report(ref, pred, labels=labels, output_dict=True, zero_division=0)
    out = {"n": int(len(ref)), "kappa": float(k), "kappa_ci95": [lo, hi],
           "agreement": float((ref == pred).mean()),
           "per_class": {short[c]: {"agree_with_ref_precision": round(rep[c]["precision"], 3),
                                    "agree_with_ref_recall": round(rep[c]["recall"], 3),
                                    "ref_share_%": round(100 * float((ref == c).mean()), 1),
                                    "model_share_%": round(100 * float((pred == c).mean()), 1)} for c in labels}}
    if conf is not None:
        bins = [(0, .5), (.5, .7), (.7, .9), (.9, 1.01)]
        out["agreement_by_confidence"] = [
            {"confidence": f"{a:.1f}–{min(b, 1):.1f}", "share_%": round(100 * float(m.mean()), 1),
             "agreement_%": round(100 * float((ref[m] == pred[m]).mean()), 1) if m.any() else None}
            for a, b in bins for m in [(conf >= a) & (conf < b)]]
    return out


def save_cm(ref, pred, title, fname):
    cm = confusion_matrix(ref, pred, labels=labels)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(labels)), [short[c] for c in labels], rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), [short[c] for c in labels])
    ax.set_xlabel("Model (SIR-trained)")
    ax.set_ylabel("OSHA predicted code (event_code_pred)")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    (REPORTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORTS / "figures" / fname, dpi=130)
    plt.close(fig)


results: dict = {"preparation": log, "sample_n": len(sample)}
lab = np.array(labels)

# ---------------------------------------------------------------- TF-IDF
tfidf = joblib.load(MODELS / args.tfidf)
assert list(tfidf.classes_) == labels, (list(tfidf.classes_), labels)
t0 = time.time()
p_all = tfidf.predict_proba(ita["text"])
print(f"TF-IDF scored {len(ita):,} cases in {time.time() - t0:.0f} s")
ita["tfidf_pred"], ita["tfidf_conf"] = lab[p_all.argmax(1)], p_all.max(1)
results["tfidf_all_cases_what_happened"] = kappa_block(ita["ref_h"], ita["tfidf_pred"], ita["tfidf_conf"].to_numpy())
results["tfidf_all_cases_what_happened"]["per_sector"] = [
    {"sector": s, "n": len(g), "kappa": round(cohen_kappa_score(g["ref_h"], g["tfidf_pred"], labels=labels), 3)}
    for s, g in sorted(ita.groupby("sector"), key=lambda kv: -len(kv[1]))]
results["tfidf_all_cases_what_happened"]["per_year"] = [
    {"year": int(y), "n": len(g), "kappa": round(cohen_kappa_score(g["ref_h"], g["tfidf_pred"], labels=labels), 3)}
    for y, g in ita.dropna(subset=["year"]).groupby("year") if len(g) >= 1000]
save_cm(ita["ref_h"], ita["tfidf_pred"], "TF-IDF + LR on ITA narratives (all eligible cases)", "cm_ita_tfidf.png")

sample = sample.merge(ita[["id", "tfidf_pred", "tfidf_conf"]], on="id", how="left")
for variant in ("text", "text_full"):
    p = tfidf.predict_proba(sample[variant])
    results[f"tfidf_sample_{variant}"] = kappa_block(sample["ref_h"], lab[p.argmax(1)], p.max(1))

# ---------------------------------------------------------------- DistilBERT
if not args.skip_bert:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bdir = MODELS / args.bert_dir
    tok = AutoTokenizer.from_pretrained(bdir)
    model = AutoModelForSequenceClassification.from_pretrained(bdir).to(device).eval()

    @torch.no_grad()
    def bert_proba(texts: list[str]) -> np.ndarray:
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), len(labels)), dtype=np.float32)
        for start in range(0, len(order), args.eval_batch_size):
            ids = order[start:start + args.eval_batch_size]
            enc = tok([texts[i] for i in ids], truncation=True, max_length=128, padding=True,
                      return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**enc).logits
            out[ids] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            if start // args.eval_batch_size % 50 == 0:
                print(f"  DistilBERT {start:,}/{len(texts):,}")
        return out

    for variant in ("text", "text_full"):
        t0 = time.time()
        p = bert_proba(sample[variant].tolist())
        print(f"DistilBERT ({variant}) scored {len(sample):,} in {(time.time() - t0) / 60:.1f} min on {device}")
        results[f"bert_sample_{variant}"] = kappa_block(sample["ref_h"], lab[p.argmax(1)], p.max(1))
        if variant == "text":
            sample["bert_pred"], sample["bert_conf"] = lab[p.argmax(1)], p.max(1)
            save_cm(sample["ref_h"], sample["bert_pred"], f"DistilBERT on ITA narratives (random sample, n={len(sample):,})",
                    "cm_ita_distilbert.png")
    results["tfidf_vs_bert_sample_kappa"] = float(cohen_kappa_score(sample["tfidf_pred"], sample["bert_pred"], labels=labels))

# ---------------------------------------------------------------- disagreements for manual review
model_col = "bert_pred" if "bert_pred" in sample else "tfidf_pred"
conf_col = model_col.replace("pred", "conf")
dis = sample[sample[model_col] != sample["ref_h"]].copy()
dis = dis.sort_values(conf_col, ascending=False).groupby(["ref_h", model_col]).head(10).head(200)
dis = dis.assign(ref_name=dis["ref_h"].map(short), model_name=dis[model_col].map(short),
                 reviewer_verdict="", reviewer_notes="")
dis[["id", "year", "sector", "text", "event_code_pred", "ref_name", "model_name", conf_col,
     "reviewer_verdict", "reviewer_notes"]].to_csv(REPORTS / "transfer_ita_disagreements.csv", index=False)

(REPORTS / "transfer_ita.json").write_text(json.dumps(results, indent=2))

# ---------------------------------------------------------------- report
def row(name, r):
    return f"| {name} | {r['n']:,} | {r['kappa']:.3f} ({r['kappa_ci95'][0]:.3f}–{r['kappa_ci95'][1]:.3f}) | {100 * r['agreement']:.1f}% |"


L = ["# O3 – Transfer of SIR-trained coders to ITA case narratives", "",
     "Reference: OSHA `event_code_pred` division (harmonised: animal major group 13 → division 6). "
     "It is an OSHA-provided **predicted** code, so these are agreement figures between two automated coders, "
     "not accuracy. No tuning on ITA data.", "",
     "## Preparation", "", "| Step | Cases |", "|---|---|"]
L += [f"| {k} | {v:,} |" for k, v in log.items()]
L += ["", "## Agreement with OSHA's predicted code", "",
      "| Model / text | n | Cohen's κ (95% CI) | Raw agreement |", "|---|---|---|---|",
      row("TF-IDF, what_happened, all eligible cases", results["tfidf_all_cases_what_happened"]),
      row("TF-IDF, what_happened, sample", results["tfidf_sample_text"]),
      row("TF-IDF, + before_incident + object, sample", results["tfidf_sample_text_full"])]
if "bert_sample_text" in results:
    L += [row("DistilBERT, what_happened, sample", results["bert_sample_text"]),
          row("DistilBERT, + before_incident + object, sample", results["bert_sample_text_full"]),
          "", f"TF-IDF vs DistilBERT on the sample: κ = {results['tfidf_vs_bert_sample_kappa']:.3f}."]
main = results.get("bert_sample_text", results["tfidf_sample_text"])
L += ["", f"## Per class ({'DistilBERT' if 'bert_sample_text' in results else 'TF-IDF'}, what_happened, sample)", "",
      "| Division | Share in reference | Share in model | Model agrees with ref (precision) | Ref recovered (recall) |",
      "|---|---|---|---|---|"]
L += [f"| {c} | {v['ref_share_%']}% | {v['model_share_%']}% | {v['agree_with_ref_precision']:.3f} | {v['agree_with_ref_recall']:.3f} |"
      for c, v in main["per_class"].items()]
L += ["", "## Agreement by model confidence", "", "| Confidence | Share of cases | Agreement |", "|---|---|---|"]
L += [f"| {b['confidence']} | {b['share_%']}% | {'–' if b['agreement_%'] is None else str(b['agreement_%']) + '%'} |"
      for b in main["agreement_by_confidence"]]
L += ["", "## TF-IDF per sector (all eligible cases)", "", "| Sector | n | κ |", "|---|---|---|"]
L += [f"| {r['sector']} | {r['n']:,} | {r['kappa']:.3f} |" for r in results["tfidf_all_cases_what_happened"]["per_sector"]]
L += ["", "TF-IDF per filing year: " + ", ".join(
      f"{r['year']}: κ {r['kappa']:.3f} (n {r['n']:,})" for r in results["tfidf_all_cases_what_happened"]["per_year"]),
      "", "Interpretation notes:",
      "- SIR covers only severe injuries (hospitalisation/amputation/eye loss); ITA covers all recordable cases, "
      "so class shares differ strongly (e.g. overexertion). Disagreement mixes model error, reference error and "
      "domain shift; `reports/transfer_ita_disagreements.csv` is for manual review of which.",
      "- κ is chance-corrected agreement; common rule-of-thumb bands (Landis & Koch) are descriptive only."]
(REPORTS / "transfer_ita.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
print("\nSaved reports/transfer_ita.md, .json, transfer_ita_disagreements.csv, figures/cm_ita_*.png")
