"""Phase 7: fine-tune DistilBERT for OIICS event division and compare with TF-IDF + LR.

Same data, labels and time split as the TF-IDF runs; the epoch is chosen on 2023 validation
macro-F1 and the 2024–25 test set is evaluated once, with the selected checkpoint.

GPU (GTX 1650 Ti, 4 GB): fp16, max 128 tokens, batch 16 fits comfortably.
Quick check first (a few minutes):
  python scripts/train_distilbert.py --max-train 3000 --epochs 1 --tag smoke
Full run (measured on a GTX 1650 Ti: about 75–80 min of training per epoch on 78,575 reports;
on CPU it is impractically slow):
  python scripts/train_distilbert.py --label label_h --epochs 2 --tag harmonised

Writes reports/distilbert{_tag}_metrics.json, reports/distilbert{_tag}_report.md,
       reports/figures/cm_distilbert{_tag}.png, models/distilbert{_tag}/ (not committed)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup  # noqa: E402

from safetylens.evaluate import evaluate, expected_calibration_error, macro_f1  # noqa: E402
from safetylens.oiics import EVENT_DIVISIONS  # noqa: E402
from safetylens.paths import DATA_PROCESSED, MODELS, REPORTS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="distilbert-base-uncased", help="Hugging Face model name or local folder")
ap.add_argument("--label", default="label_h", choices=["label", "label_h"])
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--eval-batch-size", type=int, default=128)
ap.add_argument("--grad-accum", type=int, default=2, help="effective batch = batch-size × grad-accum")
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--max-len", type=int, default=128)
ap.add_argument("--max-train", type=int, default=0, help="subsample training set (0 = all) for quick checks")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--tag", default="")
args = ap.parse_args()
sfx = f"_{args.tag}" if args.tag else ""

torch.manual_seed(args.seed)
np.random.seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"
print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else
                             " – no GPU visible to PyTorch; this will be very slow"))

df = pd.read_parquet(DATA_PROCESSED / "sir_clean.parquet")
df["y"] = df[args.label]
labels = sorted(df["y"].unique())
lab2id = {lab: i for i, lab in enumerate(labels)}
names = {k: v for k, v in EVENT_DIVISIONS.items() if k in labels}
train, val, test = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
if args.max_train:
    train = train.sample(min(args.max_train, len(train)), random_state=args.seed).reset_index(drop=True)
print(f"train {len(train):,} | val {len(val):,} | test {len(test):,}")

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(
    args.model, num_labels=len(labels), id2label={i: names[lab] for lab, i in lab2id.items()},
    label2id={names[lab]: i for lab, i in lab2id.items()},
    ignore_mismatched_sizes=True).to(device)  # new 7-class head even if the checkpoint had another one


def batches(frame: pd.DataFrame, shuffle: bool):
    texts, ys = frame["text"].tolist(), frame["y"].map(lab2id).tolist()
    idx = list(range(len(texts)))

    def collate(ids):
        enc = tok([texts[i] for i in ids], truncation=True, max_length=args.max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([ys[i] for i in ids])
        return enc
    return DataLoader(idx, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def predict(frame: pd.DataFrame) -> np.ndarray:
    """Probabilities in the original row order. Rows are scored in length-sorted batches
    (less padding = much faster); sorting does not change any prediction."""
    model.eval()
    texts = frame["text"].tolist()
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), len(labels)), dtype=np.float32)
    for start in range(0, len(order), args.eval_batch_size):
        ids = order[start:start + args.eval_batch_size]
        enc = tok([texts[i] for i in ids], truncation=True, max_length=args.max_len, padding=True,
                  return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(**enc).logits
        out[ids] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    return out


train_dl = batches(train, shuffle=True)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
steps = args.epochs * ((len(train_dl) + args.grad_accum - 1) // args.grad_accum)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
save_dir = MODELS / f"distilbert{sfx}"
history, best_f1 = [], -1.0

for epoch in range(1, args.epochs + 1):
    model.train()
    t0, running = time.time(), 0.0
    for step, b in enumerate(train_dl, 1):
        b = {k: v.to(device) for k, v in b.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            loss = model(**b).loss / args.grad_accum
        scaler.scale(loss).backward()
        running += loss.item() * args.grad_accum
        if step % args.grad_accum == 0 or step == len(train_dl):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
        if step % 500 == 0:
            print(f"  epoch {epoch} step {step}/{len(train_dl)} loss {running / step:.4f} "
                  f"({(time.time() - t0) / step * (len(train_dl) - step) / 60:.0f} min left in epoch)", flush=True)
    vp = predict(val)
    vf1 = macro_f1(val["y"], np.array(labels)[vp.argmax(1)])
    history.append({"epoch": epoch, "train_loss": running / len(train_dl), "val_macro_f1": vf1,
                    "minutes": (time.time() - t0) / 60})
    print(f"Epoch {epoch}: train loss {running / len(train_dl):.4f} | validation macro-F1 {vf1:.4f} | "
          f"{(time.time() - t0) / 60:.1f} min")
    if vf1 > best_f1:
        best_f1, best_epoch = vf1, epoch
        model.save_pretrained(save_dir)
        tok.save_pretrained(save_dir)

print(f"Selected epoch {best_epoch} (validation macro-F1 {best_f1:.4f}); evaluating once on the test set.")
model = AutoModelForSequenceClassification.from_pretrained(save_dir).to(device)
t0 = time.time()
proba = predict(test)
infer_ms = 1000 * (time.time() - t0) / len(test)
pred = np.array(labels)[proba.argmax(1)]
y = test["y"].to_numpy()
res = evaluate(y, pred, labels, names)
res.update({"ece": expected_calibration_error(y, proba, labels), "inference_ms_per_report": infer_ms,
            "device": device, "selected_epoch": best_epoch, "val_macro_f1": best_f1, "history": history,
            "args": vars(args)})
if "animal_text" in test:
    m = ~test["animal_text"].to_numpy()
    res["macro_f1_excl_animal_text"] = macro_f1(y[m], pred[m])
conf = proba.max(1)
correct = pred == y
res["abstention"] = [{"threshold": t, "auto_coded_%": round(100 * (conf >= t).mean(), 1),
                      "accuracy_auto_coded_%": round(100 * correct[conf >= t].mean(), 1) if (conf >= t).any() else None}
                     for t in (0.0, 0.5, 0.7, 0.8, 0.9)]
np.save(REPORTS / f"distilbert{sfx}_test_proba.npy", proba.astype(np.float32))

cm = res.pop("confusion_matrix")
cm_norm = cm.div(cm.sum(axis=1), axis=0).fillna(0)
(REPORTS / "figures").mkdir(parents=True, exist_ok=True)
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
ax.set_title(f"DistilBERT ({args.label}) – test set 2024–2025")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig(REPORTS / "figures" / f"cm_distilbert{sfx}.png", dpi=150)

(REPORTS / f"distilbert{sfx}_metrics.json").write_text(json.dumps(res, indent=2, default=float))
lo, hi = res["macro_f1_ci95"]
lines = [f"# DistilBERT – labels: {args.label}", "",
         f"Train n = {len(train):,} (≤ 2022), validation n = {len(val):,} (2023), test n = {len(test):,} (2024–25). "
         f"Device: {device}. Selected epoch {best_epoch} of {args.epochs} on validation.", "",
         "| Metric | Value |", "|---|---|",
         f"| Macro-F1 (95% CI) | {res['macro_f1']:.3f} ({lo:.3f}–{hi:.3f}) |",
         f"| Weighted-F1 | {res['weighted_f1']:.3f} |", f"| Accuracy | {res['accuracy']:.3f} |",
         f"| Expected calibration error | {res['ece']:.3f} |",
         f"| Macro-F1 without animal narratives | {res.get('macro_f1_excl_animal_text', float('nan')):.3f} |",
         f"| Inference | {infer_ms:.2f} ms/report ({device}) |", "",
         "## Per class", "", "| Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|"]
lines += [f"| {c} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1-score']:.3f} | {int(v['support'])} |"
          for c, v in res["per_class"].items()]
lines += ["", "## Training history", "", "| Epoch | Train loss | Validation macro-F1 | Minutes |", "|---|---|---|---|"]
lines += [f"| {h['epoch']} | {h['train_loss']:.4f} | {h['val_macro_f1']:.4f} | {h['minutes']:.1f} |" for h in history]
lines += ["", "## Confidence threshold", "", "| Threshold | Auto-coded % | Accuracy of auto-coded % |", "|---|---|---|"]
lines += [f"| {a['threshold']} | {a['auto_coded_%']} | {a['accuracy_auto_coded_%']} |" for a in res["abstention"]]
lines += ["", f"![confusion matrix](figures/cm_distilbert{sfx}.png)"]
(REPORTS / f"distilbert{sfx}_report.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[:12]))
print(f"\nSaved: reports/distilbert{sfx}_report.md, metrics JSON, confusion matrix; model in {save_dir}")
