"""Cleaning and labelling of the Severe Injury Reports for model training (Phase 6)."""
from __future__ import annotations

import re

import pandas as pd

from safetylens.io import parse_dates
from safetylens.oiics import EVENT_DIVISIONS, sector_of, truncate

# OIICS event major group 13 = animal and insect related incidents (division 1 before 2024).
# From 2024 OSHA codes these narratives in division 6 (codes 621x, 653) – confirmed in
# reports/animal_narratives_by_year.csv (division-1 animal narratives: 71 in 2023 -> 4 in 2024).
ANIMAL_MAJOR_GROUP = "13"
HARMONISED_DIVISION = "6"
ANIMAL_TEXT = (r"\b(?:bit|bitten|bite|bites|stung|sting|dog|dogs|snake|rattlesnake|bee|bees|wasp|"
               r"hornet|spider|horse|cow|bull|cat)\b")

# Time-based split fixed in Phase 2 (docs/phase2_problem_statement.md §5).
TRAIN_END_YEAR = 2022
VAL_YEAR = 2023


def harmonised_division(codes: pd.Series) -> pd.Series:
    """OIICS event code -> division, with animal major group 13 moved to division 6.

    Missing codes stay <NA>. (A bare `div.where(mg != "13", "6")` turns missing codes into "6",
    because the comparison is <NA> and `where` treats <NA> as False.)
    """
    div, mg = truncate(codes, 1), truncate(codes, 2)
    return div.mask((mg == ANIMAL_MAJOR_GROUP).fillna(False), HARMONISED_DIVISION)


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
    # Harmonised label: old animal/insect codes moved to the 2024+ convention (division 6).
    animal = df["event_mg"] == ANIMAL_MAJOR_GROUP
    df["label_h"] = df["label"].where(~animal, HARMONISED_DIVISION)
    df["animal_code"] = animal
    df["animal_text"] = df["text"].str.contains(ANIMAL_TEXT, case=False, regex=True).fillna(False)
    log["harmonised_animal_codes"] = int(animal.sum())
    for y, n in df.loc[animal, "year"].value_counts().sort_index().items():
        log[f"animal_major_group_13_in_{int(y)}"] = int(n)
    log["final_records"] = len(df)
    for split, n in df["split"].value_counts().items():
        log[f"split_{split}"] = int(n)
    cols = ["upa", "date", "year", "sector", "primary_naics", "text", "event", "event_div",
            "event_mg", "label", "label_name", "label_h", "animal_code", "animal_text", "hospitalized", "amputation", "split"]
    return df[[c for c in cols if c in df.columns]].reset_index(drop=True), log


# ITA case detail (Phase 7 transfer, objective O3). Narrative fields as named after normalise_column.
ITA_TEXT_PRIMARY = ["new_nar_what_happened"]
ITA_TEXT_FULL = ["new_nar_what_happened", "new_nar_before_incident", "new_nar_object_substance"]


def prepare_ita(ita: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """ITA cases with OSHA's predicted event division as reference label (harmonised like label_h).

    The `event_code_pred` column is an OSHA-provided predicted code (provenance to be confirmed in the
    data dictionary), so agreement with it is coder-vs-coder agreement, not accuracy.
    """
    log: dict[str, int] = {"raw_cases": len(ita)}
    df = ita.copy()
    df["date"] = parse_dates(df["date_of_incident"])
    df["year"] = df["date"].dt.year
    join = lambda cols: (df[cols].astype("string").fillna("")  # noqa: E731
                         .agg(" ".join, axis=1).str.replace(r"\s+", " ", regex=True).str.strip())
    df["text"] = join(ITA_TEXT_PRIMARY)
    df["text_full"] = join(ITA_TEXT_FULL)
    df["ref_div"] = truncate(df["event_code_pred"], 1)
    df["sector"] = sector_of(df["naics_code"])

    steps = [
        ("empty_narrative", df["text"].str.len().fillna(0) < 10),
        ("no_predicted_event", df["ref_div"].isna()),
        ("nonclassifiable_event", df["ref_div"] == "9"),
        ("unknown_division", ~df["ref_div"].isin(list(EVENT_DIVISIONS))),
        ("duplicate_case", df.duplicated(["establishment_id", "case_number", "text"])),
    ]
    keep = pd.Series(True, index=df.index)
    for name, mask in steps:
        mask = mask.fillna(False).astype(bool)
        log[f"excluded_{name}"] = int((keep & mask).sum())
        keep &= ~mask
    df = df[keep].copy()
    df["ref_h"] = harmonised_division(df["event_code_pred"]).astype(str)
    df["text_key"] = df["text"].map(normalise_text)
    log["final_cases"] = len(df)
    cols = ["id", "year", "sector", "naics_code", "incident_outcome", "type_of_incident",
            "text", "text_full", "text_key", "event_code_pred", "ref_div", "ref_h"]
    return df[[c for c in cols if c in df.columns]].reset_index(drop=True), log
