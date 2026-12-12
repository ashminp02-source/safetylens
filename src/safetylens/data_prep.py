"""Cleaning and labelling of the Severe Injury Reports for model training (Phase 6)."""
from __future__ import annotations

import re

import pandas as pd

from safetylens.io import parse_dates
from safetylens.oiics import EVENT_DIVISIONS, sector_of, truncate

# Time-based split fixed in Phase 2 (docs/phase2_problem_statement.md §5).
TRAIN_END_YEAR = 2022
VAL_YEAR = 2023


def normalise_text(text: str) -> str:
    """Key for detecting duplicate narratives: lower case, collapsed whitespace and punctuation."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def prepare_sir(sir: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return cleaned SIR records with labels and a train/val/test split, plus an exclusion log."""
    log: dict[str, int] = {"raw_records": len(sir)}
    df = sir.copy()
    df["date"] = parse_dates(df["event_date"])
    df["year"] = df["date"].dt.year
    df["text"] = df["final_narrative"].astype("string").str.strip()
    df["event_div"] = truncate(df["event"], 1)
    df["event_mg"] = truncate(df["event"], 2)
    df["sector"] = sector_of(df["primary_naics"])

    steps = [
        ("no_date", df["date"].isna()),
        ("empty_narrative", df["text"].isna() | (df["text"].str.len() == 0)),
        ("no_event_code", df["event_div"].isna()),
        ("nonclassifiable_event", df["event_div"] == "9"),
        ("unknown_division", ~df["event_div"].isin(list(EVENT_DIVISIONS))),
    ]
    keep = pd.Series(True, index=df.index)
    for name, mask in steps:
        removed = keep & mask.fillna(False)
        log[f"excluded_{name}"] = int(removed.sum())
        keep &= ~mask.fillna(False)
    df = df[keep].copy()

    # Identical narratives go to one split: the split of their earliest occurrence.
    df["text_key"] = df["text"].map(normalise_text)
    first_year = df.groupby("text_key")["year"].transform("min")
    df["split"] = "test"
    df.loc[first_year <= VAL_YEAR, "split"] = "val"
    df.loc[first_year <= TRAIN_END_YEAR, "split"] = "train"
    log["duplicate_narrative_groups"] = int((df["text_key"].duplicated(keep=False)).sum())

    df["label"] = df["event_div"].astype(str)
    df["label_name"] = df["label"].map(EVENT_DIVISIONS)
    log["final_records"] = len(df)
    for split, n in df["split"].value_counts().items():
        log[f"split_{split}"] = int(n)
    cols = ["upa", "date", "year", "sector", "primary_naics", "text", "event", "event_div",
            "event_mg", "label", "label_name", "hospitalized", "amputation", "split"]
    return df[[c for c in cols if c in df.columns]].reset_index(drop=True), log
