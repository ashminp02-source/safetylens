"""Incident auto-coder used by the dashboard: TF-IDF (always, CPU) and DistilBERT (optional)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from safetylens.oiics import EVENT_DIVISIONS

REVIEW_THRESHOLD = 0.9  # below this confidence the report is flagged for human coding (Phase 7 analysis)


def predict_tfidf(pipe, text: str) -> pd.DataFrame:
    """Class probabilities, best first, with OIICS division names."""
    p = pipe.predict_proba([text])[0]
    out = pd.DataFrame({"division": pipe.classes_, "probability": p})
    out["name"] = out["division"].map(EVENT_DIVISIONS)
    return out.sort_values("probability", ascending=False).reset_index(drop=True)


def explain_tfidf(pipe, text: str, division: str, k: int = 8) -> pd.DataFrame:
    """Words/phrases in this text that push towards `division` (tf-idf weight x class coefficient)."""
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = vec.transform([text])
    ci = list(clf.classes_).index(division)
    idx = x.indices
    contrib = x.data * clf.coef_[ci, idx]
    vocab = vec.get_feature_names_out()
    order = np.argsort(-contrib)[:k]
    return pd.DataFrame({"term": vocab[idx[order]], "contribution": contrib[order]}).query("contribution > 0")


def load_bert(model_dir: Path):
    """(tokenizer, model, device) or None if the model or torch is unavailable."""
    if not Path(model_dir).exists():
        return None
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        return None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    return tok, model, device


def predict_bert(bundle, text: str, classes: list[str]) -> pd.DataFrame:
    import torch
    tok, model, device = bundle
    with torch.no_grad():
        enc = tok([text], truncation=True, max_length=128, return_tensors="pt").to(device)
        p = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy()[0]
    out = pd.DataFrame({"division": classes, "probability": p})
    out["name"] = out["division"].map(EVENT_DIVISIONS)
    return out.sort_values("probability", ascending=False).reset_index(drop=True)


def predict_bert_batch(bundle, texts: list[str], batch_size: int = 64, max_length: int = 128) -> np.ndarray:
    """Class probabilities (n x classes, model's label order) for many texts."""
    import torch
    tok, model, device = bundle
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(list(texts[i:i + batch_size]), truncation=True, max_length=max_length,
                      padding=True, return_tensors="pt").to(device)
            out.append(torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.config.num_labels))
