"""Evaluation helpers: metrics with bootstrap confidence intervals, calibration, confusion matrix."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def bootstrap_ci(y_true, y_pred, metric, n_boot: int = 500, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval for a metric(y_true, y_pred)."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    vals = [metric(y_true[idx], y_pred[idx]) for idx in (rng.integers(0, n, n) for _ in range(n_boot))]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def expected_calibration_error(y_true, proba: np.ndarray, classes, n_bins: int = 10) -> float:
    """Top-label ECE: gap between confidence and accuracy, averaged over confidence bins."""
    conf = proba.max(axis=1)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    correct = pred == np.asarray(y_true)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def evaluate(y_true, y_pred, labels, names: dict | None = None, n_boot: int = 500) -> dict:
    """Headline metrics with CIs, per-class report and confusion matrix."""
    lo, hi = bootstrap_ci(y_true, y_pred, macro_f1, n_boot=n_boot)
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = [names.get(lab, lab) if names else lab for lab in labels]
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": macro_f1(y_true, y_pred),
        "macro_f1_ci95": [lo, hi],
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {disp[i]: {k: round(float(report[lab][k]), 4) for k in ("precision", "recall", "f1-score", "support")}
                      for i, lab in enumerate(labels)},
        "confusion_matrix": pd.DataFrame(cm, index=disp, columns=disp),
    }
