"""Deterministic text perturbations for robustness testing of the incident auto-coder (Phase 9).

Each function takes one narrative and returns a changed copy. They imitate realistic input problems,
not adversarial attacks: typing errors, very short reports, no punctuation/case, and British/Indian
English vocabulary that is rare in US OSHA narratives.
"""
from __future__ import annotations

import re

import numpy as np

# US term -> British/Indian English term often seen in Indian plant reports. Whole words, case-insensitive.
# Chosen by the author for vocabulary shift; not a validated dialect model.
REGIONAL_SUBSTITUTIONS = {
    "employee": "worker", "employees": "workers", "coworker": "co-worker", "co-worker": "fellow worker",
    "truck": "lorry", "trucks": "lorries", "dump truck": "dumper", "pickup truck": "pickup vehicle",
    "trailer": "trolley", "forklift": "fork lift", "elevator": "lift", "wrench": "spanner",
    "gasoline": "petrol", "gas can": "petrol can", "sidewalk": "footpath", "parking lot": "parking area",
    "flashlight": "torch", "labor": "labour", "laborer": "labourer", "lumber": "timber",
    "aluminum": "aluminium", "hospitalized": "admitted to hospital", "hospitalization": "admission to hospital",
    "jackhammer": "breaker", "faucet": "tap", "curb": "kerb", "tire": "tyre", "tires": "tyres",
}
_REGIONAL_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, REGIONAL_SUBSTITUTIONS), key=len, reverse=True))
                          + r")\b", flags=re.IGNORECASE)


def typos(text: str, rate: float = 0.1, seed: int = 0) -> str:
    """Each word longer than 3 letters gets, with probability `rate`, one of: swap two adjacent
    letters, drop a letter, or double a letter."""
    rng = np.random.default_rng(seed)
    out = []
    for w in text.split(" "):
        if len(w) > 3 and w.isalpha() and rng.random() < rate:
            i = int(rng.integers(1, len(w) - 1))
            op = int(rng.integers(3))
            if op == 0:
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif op == 1:
                w = w[:i] + w[i + 1:]
            else:
                w = w[:i] + w[i] + w[i:]
        out.append(w)
    return " ".join(out)


def truncate_words(text: str, n: int = 12) -> str:
    """Keep only the first n words – a terse report."""
    return " ".join(text.split()[:n])


def first_sentence(text: str) -> str:
    m = re.match(r"(.+?[.!?])(\s|$)", text.strip())
    return m.group(1) if m else text.strip()


def lower_no_punct(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def regional(text: str) -> str:
    """Replace US terms with British/Indian English equivalents (see REGIONAL_SUBSTITUTIONS)."""
    return _REGIONAL_RE.sub(lambda m: REGIONAL_SUBSTITUTIONS[m.group(0).lower()], text)


def regional_hits(text: str) -> int:
    return len(_REGIONAL_RE.findall(text))
